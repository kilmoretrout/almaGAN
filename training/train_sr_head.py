#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone Style-Modulated AdaIN Super-Resolution Head Trainer (512 -> 1024 or 2048)
for a Pre-Trained Frozen CGS-GAN Checkpoint (`cgs_checkpoint_pose_expr.pt`).

Trains a lightweight, zero-init residual `CGSAdaINSRHead` conditioned on CGS-GAN's
512-D `w` latent + 512x512 RGB, `detail_normal_delta`, and `opacity` using:
  1. Paired real-photo self-supervision (downsampled HR dataset -> SR -> HR ground truth)
     with L1 + multi-scale high-frequency Laplacian/gradient loss.
  2. Unpaired adversarial detail refinement on frozen `G_ema` outputs via a spectral-norm
     HR Patch Discriminator (`SRPatchDiscriminator`) + 512 downsample consistency lock.

Optimized for a single RTX 3090 (24 GB VRAM) with native `bfloat16` AMP, lazy R1
regularization (`r1_interval=16`), optional gradient checkpointing (`--grad_checkpoint`),
and gradient accumulation (`--grad_accum`).

Example usage (512 -> 1024 on RTX 3090):
    python almaGAN/train_cgs_sr_head.py \
        --cgs_ckpt almaGAN/cgs_output/cgs_checkpoint_pose_expr.pt \
        --data_dir /path/to/ffhq_1024 \
        --target_res 1024 \
        --batch_size 8 \
        --epochs 40

Example usage (512 -> 2048 on RTX 3090):
    python almaGAN/train_cgs_sr_head.py \
        --cgs_ckpt almaGAN/cgs_output/cgs_checkpoint_pose_expr.pt \
        --data_dir /path/to/hr_faces_2048 \
        --target_res 2048 \
        --batch_size 4 \
        --grad_accum 2 \
        --grad_checkpoint \
        --epochs 40
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader, Dataset
from torch.utils.checkpoint import checkpoint as grad_ckpt

# Allow importing `almagan` whether run from repo root or `almaGAN/training/`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from almagan.inference import CGSFaceModel  # noqa: E402


# ==============================================================================
# 1. STYLE-MODULATED AdaIN SUPER-RESOLUTION HEAD (512 -> 1024 / 2048)
# ==============================================================================

class AdaINResBlock(nn.Module):
    """Style-modulated residual block with per-pixel stochastic noise injection."""

    def __init__(self, in_ch: int, out_ch: int, w_dim: int = 512) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

        self.norm1 = nn.InstanceNorm2d(out_ch, affine=False, eps=1e-5)
        self.norm2 = nn.InstanceNorm2d(out_ch, affine=False, eps=1e-5)

        self.style1 = nn.Linear(w_dim, out_ch * 2)
        self.style2 = nn.Linear(w_dim, out_ch * 2)
        # Identity initialization for AdaIN affine modulation (gamma=1, beta=0)
        for st in (self.style1, self.style2):
            nn.init.zeros_(st.weight)
            nn.init.zeros_(st.bias)
            with torch.no_grad():
                st.bias[:out_ch].fill_(1.0)

        self.noise_scale1 = nn.Parameter(torch.zeros(1, out_ch, 1, 1))
        self.noise_scale2 = nn.Parameter(torch.zeros(1, out_ch, 1, 1))
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def _adain(self, x: torch.Tensor, norm: nn.InstanceNorm2d, style_fc: nn.Linear, w: torch.Tensor) -> torch.Tensor:
        sb = style_fc(w).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = sb.chunk(2, dim=1)
        return norm(x) * gamma + beta

    def forward(self, x: torch.Tensor, w: torch.Tensor, noise_mode: str = "random") -> torch.Tensor:
        h = self.conv1(x)
        if noise_mode == "random":
            h = h + self.noise_scale1 * torch.randn((h.shape[0], 1, h.shape[2], h.shape[3]), device=h.device, dtype=h.dtype)
        h = self.act(self._adain(h, self.norm1, self.style1, w))

        h = self.conv2(h)
        if noise_mode == "random":
            h = h + self.noise_scale2 * torch.randn((h.shape[0], 1, h.shape[2], h.shape[3]), device=h.device, dtype=h.dtype)
        h = self.act(self._adain(h, self.norm2, self.style2, w))
        return (self.skip(x) + h) * 0.70710678


class CGSAdaINSRHead(nn.Module):
    """
    Standalone Style-Modulated 512 -> 1024 (or 512 -> 2048) Super-Resolution Head.

    Inputs:
      - `rgb_512`: `(B, 3, H, W)` in `[0, 1]`
      - `w`: `(B, w_dim)` CGS-GAN style latent (defaults to cached `w_avg` if None)
      - `dn_512`: optional `(B, 2, H, W)` tangent-space detail normal delta
      - `opacity_512`: optional `(B, 1, H, W)` foreground opacity in `[0, 1]`

    Outputs:
      - `rgb_hr`: `(B, 3, target_res, target_res)` in `[0, 1]`
      - `dn_hr`: `(B, 2, target_res, target_res)` in `[-0.65, 0.65]`
    """

    def __init__(
        self,
        w_dim: int = 512,
        base_ch: int = 64,
        target_res: int = 1024,
        use_grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if target_res not in (1024, 2048):
            raise ValueError(f"target_res must be 1024 or 2048, got {target_res}")
        self.w_dim = int(w_dim)
        self.base_ch = int(base_ch)
        self.target_res = int(target_res)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)

        # Cached canonical w_avg from the CGS-GAN checkpoint (used when w is omitted)
        self.register_buffer("w_avg", torch.zeros(1, self.w_dim, dtype=torch.float32))

        # 6 input channels: rgb (3) + detail_normal_delta (2) + opacity (1)
        self.in_conv = nn.Sequential(
            nn.Conv2d(6, self.base_ch, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # 512x512 feature extraction
        self.pre1 = AdaINResBlock(self.base_ch, self.base_ch, self.w_dim)
        self.pre2 = AdaINResBlock(self.base_ch, self.base_ch, self.w_dim)

        # Stage 1: 512 -> 1024
        self.up1024_1 = AdaINResBlock(self.base_ch, self.base_ch, self.w_dim)
        self.up1024_2 = AdaINResBlock(self.base_ch, self.base_ch, self.w_dim)

        # Optional Stage 2: 1024 -> 2048 (tapered channels to stay lean on 24 GB VRAM)
        if self.target_res == 2048:
            c_2048 = max(24, self.base_ch // 2)
            self.up2048_1 = AdaINResBlock(self.base_ch, c_2048, self.w_dim)
            self.up2048_2 = AdaINResBlock(c_2048, c_2048, self.w_dim)
            out_ch = c_2048
        else:
            self.up2048_1 = None
            self.up2048_2 = None
            out_ch = self.base_ch

        # Zero-initialized residual heads: Epoch 0 starts identically to clean bicubic upsampling
        self.to_rgb_res = nn.Conv2d(out_ch, 3, kernel_size=3, padding=1)
        self.to_dn_res = nn.Conv2d(out_ch, 2, kernel_size=3, padding=1)
        nn.init.zeros_(self.to_rgb_res.weight)
        nn.init.zeros_(self.to_rgb_res.bias)
        nn.init.zeros_(self.to_dn_res.weight)
        nn.init.zeros_(self.to_dn_res.bias)

    def _run_block(self, block: AdaINResBlock, x: torch.Tensor, w: torch.Tensor, noise_mode: str) -> torch.Tensor:
        if self.use_grad_checkpoint and self.training and x.requires_grad:
            return grad_ckpt(lambda a, b: block(a, b, noise_mode=noise_mode), x, w, use_reentrant=False)
        return block(x, w, noise_mode=noise_mode)

    def forward(
        self,
        rgb_512: torch.Tensor,
        w: Optional[torch.Tensor] = None,
        dn_512: Optional[torch.Tensor] = None,
        opacity_512: Optional[torch.Tensor] = None,
        noise_mode: str = "const",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = rgb_512.shape
        if w is None:
            w_in = self.w_avg.to(device=rgb_512.device, dtype=rgb_512.dtype).expand(B, -1)
        else:
            w_in = w.to(device=rgb_512.device, dtype=rgb_512.dtype)
            if w_in.ndim == 1:
                w_in = w_in.unsqueeze(0).expand(B, -1)

        if dn_512 is None:
            dn_in = torch.zeros((B, 2, H, W), device=rgb_512.device, dtype=rgb_512.dtype)
        else:
            dn_in = dn_512.to(device=rgb_512.device, dtype=rgb_512.dtype)

        if opacity_512 is None:
            op_in = torch.ones((B, 1, H, W), device=rgb_512.device, dtype=rgb_512.dtype)
        else:
            op_in = opacity_512.to(device=rgb_512.device, dtype=rgb_512.dtype)

        x_in = torch.cat([rgb_512 * 2.0 - 1.0, dn_in, op_in], dim=1)
        h = self.in_conv(x_in)
        h = self._run_block(self.pre1, h, w_in, noise_mode)
        h = self._run_block(self.pre2, h, w_in, noise_mode)

        # 512 -> 1024
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self._run_block(self.up1024_1, h, w_in, noise_mode)
        h = self._run_block(self.up1024_2, h, w_in, noise_mode)

        # Optional 1024 -> 2048
        if self.up2048_1 is not None and self.up2048_2 is not None:
            h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
            h = self._run_block(self.up2048_1, h, w_in, noise_mode)
            h = self._run_block(self.up2048_2, h, w_in, noise_mode)

        rgb_base = F.interpolate(rgb_512, size=(h.shape[2], h.shape[3]), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        dn_base = F.interpolate(dn_in, size=(h.shape[2], h.shape[3]), mode="bicubic", align_corners=False)

        rgb_res = 0.35 * torch.tanh(self.to_rgb_res(h))
        dn_res = 0.25 * torch.tanh(self.to_dn_res(h))

        rgb_hr = (rgb_base + rgb_res).clamp(0.0, 1.0)
        dn_hr = (dn_base + dn_res).clamp(-0.65, 0.65)
        return rgb_hr, dn_hr


# ==============================================================================
# 2. SPECTRAL-NORM HR PATCH DISCRIMINATOR
# ==============================================================================

class _DiscResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = spectral_norm(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
        self.conv2 = spectral_norm(nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=2, padding=1))
        self.skip = spectral_norm(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False))
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv1(x))
        h = self.act(self.conv2(h))
        s = self.skip(F.avg_pool2d(x, kernel_size=2, stride=2))
        return (h + s) * 0.70710678


class SRPatchDiscriminator(nn.Module):
    """
    Spectral-norm residual PatchGAN discriminator operating on HR crops
    (default 512x512 crops from 1024x1024 or 2048x2048 faces).
    """

    def __init__(self, in_channels: int = 3, base_ch: int = 48) -> None:
        super().__init__()
        c1 = base_ch
        c2 = min(512, base_ch * 2)
        c3 = min(512, base_ch * 4)
        c4 = min(512, base_ch * 6)
        c5 = min(512, base_ch * 8)

        self.from_rgb = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.b1 = _DiscResBlock(c1, c2)  # /2
        self.b2 = _DiscResBlock(c2, c3)  # /4
        self.b3 = _DiscResBlock(c3, c4)  # /8
        self.b4 = _DiscResBlock(c4, c5)  # /16
        self.b5 = _DiscResBlock(c5, c5)  # /32
        self.head = nn.Sequential(
            spectral_norm(nn.Conv2d(c5, c5, kernel_size=3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(c5, 1, kernel_size=1)),
        )

    def forward(self, x_rgb_01: torch.Tensor) -> torch.Tensor:
        x = x_rgb_01 * 2.0 - 1.0
        h = self.from_rgb(x)
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)
        h = self.b4(h)
        h = self.b5(h)
        return self.head(h)


# ==============================================================================
# 3. HIGH-RES FACE DATASET & MULTI-SCALE HIGH-FREQUENCY LOSSES
# ==============================================================================

_IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class HRFaceDataset(Dataset):
    """Loads HR face images at `target_res x target_res` (with random horizontal flip)."""

    def __init__(self, data_dir: str, target_res: int = 1024, augment: bool = True) -> None:
        root = Path(data_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
        self.paths: List[Path] = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _IMG_EXTS
        )
        if not self.paths:
            raise RuntimeError(f"No images found under {data_dir}")
        self.target_res = int(target_res)
        self.augment = bool(augment)

        # Quick resolution sanity check on the first image
        with Image.open(self.paths[0]) as im0:
            w0, h0 = im0.size
        if min(w0, h0) < self.target_res:
            print(
                f"[CGS-SR][WARN] First dataset image is {w0}x{h0}, smaller than target_res={self.target_res}. "
                f"For true {self.target_res}px pores/lashes, use >= {self.target_res}px source photos."
            )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        p = self.paths[idx]
        with Image.open(p) as im:
            im = im.convert("RGB")
            w, h = im.size
            if w != h:
                s = min(w, h)
                left = (w - s) // 2
                top = (h - s) // 2
                im = im.crop((left, top, left + s, top + s))
            if im.size[0] != self.target_res:
                im = im.resize((self.target_res, self.target_res), Image.Resampling.LANCZOS)
            if self.augment and random.random() < 0.5:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            arr = np.asarray(im, dtype=np.float32) / 255.0
        return torch.from_numpy(arr.transpose(2, 0, 1))


def _gaussian_blur_bchw(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.05:
        return x
    rad = max(1, int(math.ceil(2.5 * sigma)))
    coords = torch.arange(-rad, rad + 1, device=x.device, dtype=x.dtype)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = k1 / k1.sum()
    C = x.shape[1]
    kh = k1.view(1, 1, 1, -1).expand(C, 1, 1, -1)
    kv = k1.view(1, 1, -1, 1).expand(C, 1, -1, 1)
    x = F.pad(x, (rad, rad, rad, rad), mode="reflect")
    x = F.conv2d(x, kh, groups=C)
    x = F.conv2d(x, kv, groups=C)
    return x


def _high_freq_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Multi-scale Sobel gradient + Laplacian high-frequency L1 loss for crisp pores & lashes."""
    p_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    p_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    t_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    t_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
    grad_l1 = F.l1_loss(p_dx, t_dx) + F.l1_loss(p_dy, t_dy)

    p_hp = pred - F.avg_pool2d(F.pad(pred, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
    t_hp = target - F.avg_pool2d(F.pad(target, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
    lap_l1 = F.l1_loss(p_hp, t_hp)
    return grad_l1 + 1.5 * lap_l1


def _sample_foreground_crops(img: torch.Tensor, crop_size: int, num_crops: int = 2) -> torch.Tensor:
    """
    Samples `num_crops` random `crop_size x crop_size` crops per image biased toward
    the central facial region `[0.10..0.90]` so the discriminator focuses on face details.
    """
    B, C, H, W = img.shape
    if crop_size >= H:
        return img
    margin_y = int(H * 0.08)
    margin_x = int(W * 0.08)
    max_y = max(margin_y + 1, H - crop_size - margin_y)
    max_x = max(margin_x + 1, W - crop_size - margin_x)
    crops = []
    for _ in range(num_crops):
        for b in range(B):
            y0 = random.randint(margin_y, max_y) if max_y > margin_y else 0
            x0 = random.randint(margin_x, max_x) if max_x > margin_x else 0
            crops.append(img[b : b + 1, :, y0 : y0 + crop_size, x0 : x0 + crop_size])
    return torch.cat(crops, dim=0)


@torch.no_grad()
def _save_preview_grid(
    sr_ema: CGSAdaINSRHead,
    cgs_model: CGSFaceModel,
    fixed_z: torch.Tensor,
    out_path: Path,
    epoch: int,
) -> None:
    """Saves a side-by-side preview: Bicubic 512->HR vs SR Head HR + 256px zoomed eye/nose crops."""
    sr_ema.eval()
    B = fixed_z.shape[0]
    cgs_out = cgs_model.generate(z=fixed_z, truncation_psi=0.7)
    rgb_512 = cgs_out["rgb"].float().clamp(0.0, 1.0)
    dn_512 = cgs_out["detail_normal_delta"].float()
    op_512 = cgs_out["opacity"].float()
    w = cgs_out["w"].float()

    sr_hr, _ = sr_ema(rgb_512, w=w, dn_512=dn_512, opacity_512=op_512, noise_mode="const")
    bic_hr = F.interpolate(rgb_512, size=(sr_hr.shape[2], sr_hr.shape[3]), mode="bicubic", align_corners=False).clamp(0.0, 1.0)

    tile = 384
    H_hr = sr_hr.shape[2]
    crop_sz = min(256, H_hr // 2)
    cy0 = int(H_hr * 0.34)
    cx0 = int(H_hr * 0.36)

    canvas = Image.new("RGB", (tile * 4, tile * B + 28), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (10, 6),
        f"CGS AdaIN SR Head ({H_hr}px) | Epoch {epoch:04d} | Cols: Bicubic Full | SR Full | Bicubic Zoom | SR Zoom",
        fill=(220, 226, 234),
    )

    for i in range(B):
        b_full = (bic_hr[i].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        s_full = (sr_hr[i].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        b_crop = b_full[cy0 : cy0 + crop_sz, cx0 : cx0 + crop_sz]
        s_crop = s_full[cy0 : cy0 + crop_sz, cx0 : cx0 + crop_sz]

        row_y = 28 + i * tile
        for col_idx, arr in enumerate((b_full, s_full, b_crop, s_crop)):
            pil = Image.fromarray(arr, mode="RGB").resize((tile, tile), Image.Resampling.NEAREST if col_idx >= 2 else Image.Resampling.LANCZOS)
            canvas.paste(pil, (col_idx * tile, row_y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))


# ==============================================================================
# 4. MAIN TRAINING LOOP
# ==============================================================================

def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and (not args.no_amp)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)

    print(
        f"[CGS-SR] Device: {device} | AMP: {amp_dtype if use_amp else 'fp32'} | "
        f"Target Res: {args.target_res}x{args.target_res} | Base Ch: {args.base_ch}"
    )

    # 1. Load frozen pre-trained 512x512 CGS-GAN generator (`G_ema`)
    cgs_model = CGSFaceModel(checkpoint_path=args.cgs_ckpt, device=str(device))
    for p in cgs_model.G.parameters():
        p.requires_grad_(False)
    cgs_model.G.eval()
    w_dim = int(cgs_model.w_dim)
    z_dim = int(cgs_model.z_dim)

    # 2. Build HR dataset
    dataset = HRFaceDataset(args.data_dir, target_res=args.target_res, augment=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=min(4, args.num_workers),
        pin_memory=(device.type == "cuda"),
    )

    # 3. Build AdaIN SR Head, EMA copy, and Patch Discriminator
    sr = CGSAdaINSRHead(
        w_dim=w_dim,
        base_ch=args.base_ch,
        target_res=args.target_res,
        use_grad_checkpoint=args.grad_checkpoint,
    ).to(device)
    with torch.no_grad():
        sr.w_avg.copy_(cgs_model.G.w_avg.view(1, w_dim).to(device))
    sr_ema = copy.deepcopy(sr).eval()
    for p in sr_ema.parameters():
        p.requires_grad_(False)

    disc = SRPatchDiscriminator(in_channels=3, base_ch=args.d_base_ch).to(device)

    opt_sr = torch.optim.Adam(sr.parameters(), lr=args.lr_g, betas=(0.0, 0.99))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr_d, betas=(0.0, 0.99))
    scaler_sr = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"cgs_sr_head_{args.target_res}.pt"

    start_epoch = 1
    global_step = 0
    if args.resume and Path(args.resume).is_file():
        print(f"[CGS-SR] Resuming from {args.resume} ...")
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        sr.load_state_dict(ck["sr_state_dict"], strict=True)
        sr_ema.load_state_dict(ck.get("sr_ema_state_dict", ck["sr_state_dict"]), strict=True)
        if "d_state_dict" in ck:
            disc.load_state_dict(ck["d_state_dict"], strict=True)
        if "opt_sr" in ck:
            opt_sr.load_state_dict(ck["opt_sr"])
        if "opt_d" in ck:
            opt_d.load_state_dict(ck["opt_d"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        global_step = int(ck.get("global_step", 0))

    rng_fixed = torch.Generator(device=device).manual_seed(42)
    fixed_z = torch.randn((4, z_dim), generator=rng_fixed, device=device, dtype=torch.float32)

    r1_interval = 16
    ema_beta = 0.995
    accum = max(1, int(args.grad_accum))

    print(
        f"[CGS-SR] Dataset: {len(dataset)} images | Batch: {args.batch_size} x {accum} accum | "
        f"Crop: {args.crop_size}px x {args.num_crops} | Epochs: {start_epoch}..{args.epochs}"
    )

    for epoch in range(start_epoch, args.epochs + 1):
        sr.train()
        disc.train()
        t_ep = time.time()
        loss_g_sum = 0.0
        loss_d_sum = 0.0
        loss_pair_sum = 0.0
        loss_cons_sum = 0.0
        n_steps = 0

        # Smooth adversarial warmup over the first 2 epochs so paired supervision establishes clean texture first
        adv_ramp = min(1.0, max(0.0, (epoch - 1) / 2.0)) if epoch <= 2 else 1.0
        if epoch == 1:
            adv_ramp = 0.15

        opt_d.zero_grad(set_to_none=True)
        opt_sr.zero_grad(set_to_none=True)

        for step_idx, hr_real in enumerate(loader):
            hr_real = hr_real.to(device, non_blocking=True)
            B = hr_real.shape[0]

            # Sample synthetic 512 faces from frozen G_ema
            with torch.no_grad():
                z = torch.randn((B, z_dim), device=device, dtype=torch.float32)
                cgs_out = cgs_model.generate(z=z, truncation_psi=0.85)
                rgb_512 = cgs_out["rgb"].float().clamp(0.0, 1.0)
                dn_512 = cgs_out["detail_normal_delta"].float()
                op_512 = cgs_out["opacity"].float()
                w_syn = cgs_out["w"].float()

                # Paired real-photo degradation: downsample HR real to 512 with slight randomized CGS-like blur
                lr_real = F.interpolate(hr_real, size=(512, 512), mode="area")
                blur_sig = random.uniform(0.25, 0.95)
                lr_real = _gaussian_blur_bchw(lr_real, blur_sig).clamp(0.0, 1.0)

            # ------------------------------------------------------------------
            # A. Discriminator step (HR real crops vs SR fake crops)
            # ------------------------------------------------------------------
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                with torch.no_grad():
                    fake_hr_d, _ = sr(rgb_512, w=w_syn, dn_512=dn_512, opacity_512=op_512, noise_mode="random")
                real_crops = _sample_foreground_crops(hr_real, args.crop_size, num_crops=args.num_crops)
                fake_crops = _sample_foreground_crops(fake_hr_d.detach(), args.crop_size, num_crops=args.num_crops)

                real_logits = disc(real_crops)
                fake_logits = disc(fake_crops)
                d_loss = F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()

            # Lazy R1 regularization on real crops (computed in fp32 outside autocast)
            if args.r1_gamma > 0.0 and (global_step % r1_interval == 0):
                with torch.amp.autocast(device.type, enabled=False):
                    rc_r1 = real_crops.detach().float().requires_grad_(True)
                    r_log_r1 = disc(rc_r1)
                    grads = torch.autograd.grad(
                        outputs=r_log_r1.sum(), inputs=rc_r1, create_graph=True, only_inputs=True
                    )[0]
                    r1_pen = grads.pow(2).reshape(rc_r1.shape[0], -1).sum(dim=1).mean()
                    d_loss = d_loss + (0.5 * float(args.r1_gamma) * r1_interval) * r1_pen

            scaler_d.scale(d_loss / accum).backward()
            if (step_idx + 1) % accum == 0 or (step_idx + 1) == len(loader):
                scaler_d.step(opt_d)
                scaler_d.update()
                opt_d.zero_grad(set_to_none=True)

            # ------------------------------------------------------------------
            # B. SR Head step (Paired real L1+HF + Unpaired G_ema Adv + Consistency)
            # ------------------------------------------------------------------
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                # 1) Paired real-photo self-supervision
                pred_hr_real, _ = sr(lr_real, w=None, dn_512=None, opacity_512=None, noise_mode="random")
                pair_l1 = F.l1_loss(pred_hr_real, hr_real)
                pair_hf = _high_freq_loss(pred_hr_real, hr_real)
                loss_pair = args.lambda_pair * (pair_l1 + 0.5 * pair_hf)

                # 2) Unpaired frozen G_ema SR + downsample consistency + adversarial detail
                fake_hr, fake_dn_hr = sr(rgb_512, w=w_syn, dn_512=dn_512, opacity_512=op_512, noise_mode="random")
                fake_down = F.interpolate(fake_hr, size=(512, 512), mode="area")
                dn_down = F.interpolate(fake_dn_hr, size=(512, 512), mode="area")
                fg_w = (op_512 > 0.35).to(fake_down.dtype)
                denom = fg_w.sum().clamp_min(1.0) * 3.0
                cons_rgb = (torch.abs(fake_down - rgb_512) * fg_w).sum() / denom
                cons_dn = F.l1_loss(dn_down, dn_512)
                loss_cons = args.lambda_cons * (cons_rgb + 0.25 * cons_dn)

                fake_crops_g = _sample_foreground_crops(fake_hr, args.crop_size, num_crops=args.num_crops)
                g_adv = F.softplus(-disc(fake_crops_g)).mean()
                loss_g = loss_pair + loss_cons + (args.lambda_adv * adv_ramp) * g_adv

            scaler_sr.scale(loss_g / accum).backward()
            if (step_idx + 1) % accum == 0 or (step_idx + 1) == len(loader):
                scaler_sr.step(opt_sr)
                scaler_sr.update()
                opt_sr.zero_grad(set_to_none=True)

                # EMA update
                with torch.no_grad():
                    for p_ema, p in zip(sr_ema.parameters(), sr.parameters()):
                        p_ema.lerp_(p, 1.0 - ema_beta)

            loss_g_sum += float(g_adv.item())
            loss_d_sum += float(d_loss.item())
            loss_pair_sum += float(loss_pair.item())
            loss_cons_sum += float(loss_cons.item())
            n_steps += 1
            global_step += 1

        dt = time.time() - t_ep
        print(
            f"[CGS-SR] Epoch {epoch:03d}/{args.epochs:03d} ({dt:.1f}s) | "
            f"Pair={loss_pair_sum / max(1, n_steps):.4f} | Cons={loss_cons_sum / max(1, n_steps):.4f} | "
            f"G_adv={loss_g_sum / max(1, n_steps):.4f} | D={loss_d_sum / max(1, n_steps):.4f}"
        )

        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(
                {
                    "arch": "cgs_adain_sr_head",
                    "w_dim": w_dim,
                    "base_ch": args.base_ch,
                    "target_res": args.target_res,
                    "epoch": epoch,
                    "global_step": global_step,
                    "sr_state_dict": sr.state_dict(),
                    "sr_ema_state_dict": sr_ema.state_dict(),
                    "d_state_dict": disc.state_dict(),
                    "opt_sr": opt_sr.state_dict(),
                    "opt_d": opt_d.state_dict(),
                },
                str(ckpt_path),
            )
            _save_preview_grid(sr_ema, cgs_model, fixed_z, out_dir / "sr_preview_latest.png", epoch)
            print(f"[CGS-SR] Saved checkpoint -> {ckpt_path} & preview -> {out_dir / 'sr_preview_latest.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 512 -> 1024/2048 AdaIN SR Head from frozen CGS-GAN.")
    parser.add_argument("--cgs_ckpt", type=str, default="almaGAN/cgs_output/cgs_checkpoint_pose_expr.pt")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory of HR face photos (>= target_res)")
    parser.add_argument("--output_dir", type=str, default="almaGAN/cgs_output")
    parser.add_argument("--target_res", type=int, default=1024, choices=[1024, 2048])
    parser.add_argument("--base_ch", type=int, default=64, help="Base channels for AdaIN SR Head (default 64)")
    parser.add_argument("--d_base_ch", type=int, default=48, help="Base channels for Patch Discriminator")
    parser.add_argument("--crop_size", type=int, default=512, help="HR patch crop size for D_sr (default 512)")
    parser.add_argument("--num_crops", type=int, default=2, help="HR crops per image per step")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--grad_checkpoint", action="store_true", help="Enable gradient checkpointing (recommended for 2048)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr_g", type=float, default=1.5e-4)
    parser.add_argument("--lr_d", type=float, default=2.0e-4)
    parser.add_argument("--r1_gamma", type=float, default=2.0)
    parser.add_argument("--lambda_pair", type=float, default=8.0, help="Weight for paired real-photo L1+HF loss")
    parser.add_argument("--lambda_cons", type=float, default=6.0, help="Weight for 512 downsample consistency loss")
    parser.add_argument("--lambda_adv", type=float, default=0.15, help="Weight for adversarial patch detail loss")
    parser.add_argument("--save_every", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
