#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pre-Warp Face Super-Resolution (Approach 3) for CGS-GAN -> SOMA-X 2048x2048 UV Baking.

Upscales CGS-GAN's canonical 512x512 de-lit facial albedo (and synthesizes matching
high-frequency tangent-space `detail_normal_delta` micro-gradients) BEFORE warping
into SOMA-X's 2048x2048 UDIM tile-0 UV layout.

Supported backends (auto-selected in priority order):
  1. Pure-PyTorch Real-ESRGAN (`RealESRGAN_x2plus.pth`, `realesr-general-x4v3.pth`,
     or `RealESRGAN_x4plus.pth`) — zero external `basicsr`/`realesrgan` dependencies.
  2. ONNX Runtime (`face_sr.onnx`), if `onnxruntime` and a model are present.
  3. Edge-preserving Lanczos 2x + halo-free detail enhancement fallback (always available).

To download the official lightweight Real-ESRGAN weights into `almaGAN/cgs_output/`:
    python3 almaGAN/face_superres.py --download
"""

from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except Exception:
    cv2 = None
    _HAS_CV2 = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except Exception:
    torch = None
    nn = None
    F = None
    _HAS_TORCH = False

try:
    import onnxruntime as ort  # type: ignore
    _HAS_ORT = True
except Exception:
    ort = None
    _HAS_ORT = False


MODEL_URLS: Dict[str, str] = {
    "RealESRGAN_x2plus.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
    ),
    "realesr-general-x4v3.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
    ),
    "RealESRGAN_x4plus.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
    ),
}

DEFAULT_SEARCH_NAMES = (
    "cgs_sr_head_2048.pt",
    "cgs_sr_head_1024.pt",
    "RealESRGAN_x2plus.pth",
    "realesr-general-x4v3.pth",
    "RealESRGAN_x4plus.pth",
    "face_sr.onnx",
)


# ==============================================================================
# 1. SELF-CONTAINED PYTORCH REAL-ESRGAN ARCHITECTURES (NO `basicsr` REQUIRED)
# ==============================================================================

if _HAS_TORCH:

    class _ResidualDenseBlock(nn.Module):
        def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
            super().__init__()
            self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
            self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class _RRDB(nn.Module):
        def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
            super().__init__()
            self.rdb1 = _ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb2 = _ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb3 = _ResidualDenseBlock(num_feat, num_grow_ch)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.rdb1(x)
            out = self.rdb2(out)
            out = self.rdb3(out)
            return out * 0.2 + x

    class _RRDBNet(nn.Module):
        """Matches RealESRGAN_x2plus.pth (scale=2, pixel_unshuffle) and RealESRGAN_x4plus.pth (scale=4)."""

        def __init__(
            self,
            num_in_ch: int = 3,
            num_out_ch: int = 3,
            scale: int = 2,
            num_feat: int = 64,
            num_block: int = 23,
            num_grow_ch: int = 32,
        ):
            super().__init__()
            self.scale = scale
            in_ch = num_in_ch * 4 if scale == 2 else num_in_ch
            self.conv_first = nn.Conv2d(in_ch, num_feat, 3, 1, 1)
            self.body = nn.Sequential(*[_RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
            self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.scale == 2:
                feat = F.pixel_unshuffle(x, 2)
            else:
                feat = x
            feat = self.conv_first(feat)
            body_feat = self.conv_body(self.body(feat))
            feat = feat + body_feat
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
            return self.conv_last(self.lrelu(self.conv_hr(feat)))

    class _SRVGGNetCompact(nn.Module):
        """Matches realesr-general-x4v3.pth (compact 4x VGG-style SR with PixelShuffle)."""

        def __init__(
            self,
            num_in_ch: int = 3,
            num_out_ch: int = 3,
            num_feat: int = 64,
            num_conv: int = 32,
            upscale: int = 4,
        ):
            super().__init__()
            self.upscale = upscale
            layers = [nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            for _ in range(num_conv):
                layers.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
                layers.append(nn.PReLU(num_parameters=num_feat))
            layers.append(nn.Conv2d(num_feat, num_out_ch * (upscale * upscale), 3, 1, 1))
            self.body = nn.ModuleList(layers)
            self.upsampler = nn.PixelShuffle(upscale)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = x
            for layer in self.body:
                out = layer(out)
            out = self.upsampler(out)
            base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
            return out + base


# ==============================================================================
# 2. UNIFIED PRE-WARP FACE SUPER-RESOLVER
# ==============================================================================

def _blur_hw_np(arr: np.ndarray, sigma: float) -> np.ndarray:
    if _HAS_CV2:
        k = max(3, int(round(sigma * 6.0)) | 1)
        return cv2.GaussianBlur(arr.astype(np.float32), (k, k), float(sigma)).astype(np.float32)
    pil = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L")
    pil = pil.filter(ImageFilter.GaussianBlur(radius=float(sigma)))
    return np.asarray(pil, dtype=np.float32) / 255.0


def _resize_hwc_lanczos(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        pil = Image.fromarray(u8, mode="L").resize((out_w, out_h), Image.Resampling.LANCZOS)
        return np.asarray(pil, dtype=np.float32) / 255.0
    pil = Image.fromarray(u8, mode="RGB").resize((out_w, out_h), Image.Resampling.LANCZOS)
    return np.asarray(pil, dtype=np.float32) / 255.0


class FaceSuperResolver:
    """
    Upscales CGS-GAN's 512x512 de-lit albedo to 1024x1024 (or 2048x2048) and
    derives matching high-frequency `detail_normal_delta` micro-gradients.
    """

    def __init__(
        self,
        search_dirs: Optional[Tuple[str, ...]] = None,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        target_cgs_res: int = 1024,
    ) -> None:
        self.target_cgs_res = int(target_cgs_res)
        self.backend = "edge_lanczos"
        self.model_path: Optional[str] = None
        self._torch_model = None
        self._cgs_sr_model = None
        self._torch_device = None
        self._use_fp16 = False
        self._ort_session = None

        found = self._locate_weights(search_dirs=search_dirs, weights_path=weights_path)
        if found is not None:
            self._load_weights(found, device=device)

    @staticmethod
    def _locate_weights(
        search_dirs: Optional[Tuple[str, ...]] = None,
        weights_path: Optional[str] = None,
    ) -> Optional[str]:
        if weights_path and os.path.isfile(weights_path):
            return weights_path
        here = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.dirname(here)
        dirs = list(search_dirs) if search_dirs else []
        dirs.extend(
            [
                os.path.join(repo_root, "cgs_output"),
                os.path.join(here, "cgs_output"),
                os.path.join(os.path.dirname(repo_root), "character_creator", "assets", "cgs_output"),
            ]
        )
        for d in dirs:
            if not d or not os.path.isdir(d):
                continue
            for name in DEFAULT_SEARCH_NAMES:
                cand = os.path.join(d, name)
                if os.path.isfile(cand):
                    return cand
        return None

    def _load_weights(self, path: str, device: Optional[str] = None) -> None:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".onnx" and _HAS_ORT:
            try:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self._ort_session = ort.InferenceSession(path, providers=providers)
                self.backend = "onnx"
                self.model_path = path
                return
            except Exception:
                self._ort_session = None

        if ext in (".pth", ".pt") and _HAS_TORCH:
            try:
                dev_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
                dev = torch.device(dev_str)
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict) and ckpt.get("arch") == "cgs_adain_sr_head":
                    from training.train_sr_head import CGSAdaINSRHead

                    t_res = int(ckpt.get("target_res", 1024))
                    model = CGSAdaINSRHead(
                        w_dim=int(ckpt.get("w_dim", 512)),
                        base_ch=int(ckpt.get("base_ch", 64)),
                        target_res=t_res,
                        use_grad_checkpoint=False,
                    )
                    sd_sr = ckpt.get("sr_ema_state_dict") or ckpt["sr_state_dict"]
                    model.load_state_dict(sd_sr, strict=True)
                    model.eval().to(dev)
                    self._use_fp16 = dev.type == "cuda"
                    if self._use_fp16:
                        model = model.half()
                    self._cgs_sr_model = model
                    self._torch_device = dev
                    self.target_cgs_res = t_res
                    self.backend = f"cgs_adain_sr_{t_res}"
                    self.model_path = path
                    return

                if isinstance(ckpt, dict):
                    sd = ckpt.get("params_ema") or ckpt.get("params") or ckpt.get("state_dict") or ckpt
                else:
                    return

                # Detect architecture from state_dict keys
                if "conv_first.weight" in sd and "body.0.rdb1.conv1.weight" in sd:
                    in_ch = int(sd["conv_first.weight"].shape[1])
                    num_feat = int(sd["conv_first.weight"].shape[0])
                    num_grow = int(sd["body.0.rdb1.conv1.weight"].shape[0])
                    block_ids = {int(k.split(".")[1]) for k in sd if k.startswith("body.") and k.split(".")[1].isdigit()}
                    num_block = (max(block_ids) + 1) if block_ids else 23
                    scale = 2 if in_ch == 12 else 4
                    model = _RRDBNet(
                        num_in_ch=3,
                        num_out_ch=3,
                        scale=scale,
                        num_feat=num_feat,
                        num_block=num_block,
                        num_grow_ch=num_grow,
                    )
                    model.load_state_dict(sd, strict=True)
                    model.eval().to(dev)
                    self._use_fp16 = dev.type == "cuda"
                    if self._use_fp16:
                        model = model.half()
                    self._torch_model = model
                    self._torch_device = dev
                    self.backend = f"realesrgan_rrdb_x{scale}"
                    self.model_path = path
                    return

                if "body.0.weight" in sd and "body.1.weight" in sd:
                    num_feat = int(sd["body.0.weight"].shape[0])
                    layer_ids = sorted(
                        {int(k.split(".")[1]) for k in sd if k.startswith("body.") and k.split(".")[1].isdigit()}
                    )
                    last_id = layer_ids[-1]
                    out_ch_last = int(sd[f"body.{last_id}.weight"].shape[0])
                    upscale = int(round((out_ch_last / 3.0) ** 0.5))
                    num_conv = max(1, (last_id - 2) // 2)
                    model = _SRVGGNetCompact(
                        num_in_ch=3,
                        num_out_ch=3,
                        num_feat=num_feat,
                        num_conv=num_conv,
                        upscale=upscale,
                    )
                    model.load_state_dict(sd, strict=True)
                    model.eval().to(dev)
                    self._use_fp16 = dev.type == "cuda"
                    if self._use_fp16:
                        model = model.half()
                    self._torch_model = model
                    self._torch_device = dev
                    self.backend = f"realesrgan_compact_x{upscale}"
                    self.model_path = path
                    return
            except Exception:
                self._torch_model = None

    @property
    def has_neural_sr(self) -> bool:
        return self._cgs_sr_model is not None or self._torch_model is not None or self._ort_session is not None

    def upscale_rgb_np(self, rgb_hwc: np.ndarray, target_res: Optional[int] = None) -> np.ndarray:
        """
        Upscales a float32 `(H, W, 3)` RGB image in `[0, 1]` to `(out_res, out_res, 3)`.
        """
        out_res = int(target_res or self.target_cgs_res)
        rgb = np.clip(rgb_hwc.astype(np.float32), 0.0, 1.0)

        if self._torch_model is not None and _HAS_TORCH:
            with torch.no_grad():
                x = torch.from_numpy(rgb.transpose(2, 0, 1)[None]).to(self._torch_device)
                if self._use_fp16:
                    x = x.half()
                y = self._torch_model(x).float().clamp(0.0, 1.0)
                if y.shape[-1] != out_res or y.shape[-2] != out_res:
                    y = F.interpolate(y, size=(out_res, out_res), mode="bicubic", align_corners=False, antialias=True)
                    y = y.clamp(0.0, 1.0)
                return y[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)

        if self._ort_session is not None:
            inp_name = self._ort_session.get_inputs()[0].name
            x = rgb.transpose(2, 0, 1)[None].astype(np.float32)
            y = self._ort_session.run(None, {inp_name: x})[0]
            y_hwc = np.clip(y[0].transpose(1, 2, 0), 0.0, 1.0).astype(np.float32)
            if y_hwc.shape[0] != out_res or y_hwc.shape[1] != out_res:
                y_hwc = _resize_hwc_lanczos(y_hwc, out_res, out_res)
            return y_hwc

        # Edge-preserving Lanczos 2x + halo-free multi-scale detail boost fallback
        up = _resize_hwc_lanczos(rgb, out_res, out_res)
        lum = 0.299 * up[:, :, 0] + 0.587 * up[:, :, 1] + 0.114 * up[:, :, 2]
        blur_fine = _blur_hw_np(lum, sigma=1.1)
        blur_mid = _blur_hw_np(lum, sigma=2.6)
        hp = 0.65 * (lum - blur_fine) + 0.35 * (blur_fine - blur_mid)
        # Soft-clip high-pass delta to prevent ringing/halos on high-contrast edges
        hp_clamped = np.tanh(hp * 10.0) * 0.055
        enhanced = np.clip(up + hp_clamped[:, :, None], 0.0, 1.0)
        return enhanced.astype(np.float32)

    def upscale_rgb_and_detail_normal_np(
        self,
        rgb_bchw: np.ndarray,
        dn_bchw: np.ndarray,
        opacity_b1hw: np.ndarray,
        target_res: Optional[int] = None,
        micro_normal_gain: float = 0.32,
        w_latent: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Upscales `rgb_bchw` `(1, 3, H, W)` via SR and synthesizes matching high-res
        `detail_normal_delta` `(1, 2, out_res, out_res)` by combining the upsampled CGS
        `detail_normal_delta` with Sobel micro-gradients from the super-resolved albedo.
        """
        out_res = int(target_res or self.target_cgs_res)
        if self._cgs_sr_model is not None and _HAS_TORCH:
            with torch.no_grad():
                dev = self._torch_device
                rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_bchw, dtype=np.float32)).to(dev)
                dn_t = torch.from_numpy(np.ascontiguousarray(dn_bchw, dtype=np.float32)).to(dev)
                op_t = torch.from_numpy(np.ascontiguousarray(opacity_b1hw, dtype=np.float32)).to(dev)
                w_t = (
                    torch.from_numpy(np.ascontiguousarray(w_latent, dtype=np.float32)).to(dev)
                    if w_latent is not None
                    else None
                )
                if self._use_fp16:
                    rgb_t = rgb_t.half()
                    dn_t = dn_t.half()
                    op_t = op_t.half()
                    if w_t is not None:
                        w_t = w_t.half()
                sr_rgb_t, sr_dn_t = self._cgs_sr_model(rgb_t, w=w_t, dn_512=dn_t, opacity_512=op_t, noise_mode="const")
                sr_rgb_t = sr_rgb_t.float().clamp(0.0, 1.0)
                sr_dn_t = sr_dn_t.float().clamp(-0.65, 0.65)
                if sr_rgb_t.shape[-1] != out_res:
                    sr_rgb_t = F.interpolate(sr_rgb_t, size=(out_res, out_res), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
                    sr_dn_t = F.interpolate(sr_dn_t, size=(out_res, out_res), mode="bicubic", align_corners=False).clamp(-0.65, 0.65)
                return (
                    sr_rgb_t.cpu().numpy().astype(np.float32),
                    sr_dn_t.cpu().numpy().astype(np.float32),
                )

        rgb_hwc = rgb_bchw[0].transpose(1, 2, 0)
        sr_hwc = self.upscale_rgb_np(rgb_hwc, target_res=out_res)

        # Upsample CGS detail_normal_delta (2 channels, signed in ~[-0.5, 0.5])
        dn0 = dn_bchw[0]  # (2, H, W)
        if _HAS_CV2:
            dn_up_0 = cv2.resize(dn0[0].astype(np.float32), (out_res, out_res), interpolation=cv2.INTER_CUBIC)
            dn_up_1 = cv2.resize(dn0[1].astype(np.float32), (out_res, out_res), interpolation=cv2.INTER_CUBIC)
            op_up = cv2.resize(opacity_b1hw[0, 0].astype(np.float32), (out_res, out_res), interpolation=cv2.INTER_LINEAR)
        else:
            def _resize_signed(ch: np.ndarray) -> np.ndarray:
                pil = Image.fromarray(ch.astype(np.float32), mode="F").resize((out_res, out_res), Image.Resampling.BICUBIC)
                return np.asarray(pil, dtype=np.float32)
            dn_up_0 = _resize_signed(dn0[0])
            dn_up_1 = _resize_signed(dn0[1])
            op_up = np.asarray(
                Image.fromarray(opacity_b1hw[0, 0].astype(np.float32), mode="F").resize(
                    (out_res, out_res), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )

        # Extract high-pass luminance micro-gradients from the super-resolved albedo
        lum = 0.299 * sr_hwc[:, :, 0] + 0.587 * sr_hwc[:, :, 1] + 0.114 * sr_hwc[:, :, 2]
        hp = lum - _blur_hw_np(lum, sigma=2.2)
        gx = np.gradient(hp, axis=1).astype(np.float32)
        gy = np.gradient(hp, axis=0).astype(np.float32)
        # Normalize micro-gradient RMS to a subtle, physically plausible bump scale
        g_rms = float(np.sqrt(0.5 * (np.mean(gx * gx) + np.mean(gy * gy)) + 1e-8))
        gate = np.clip((op_up - 0.55) / 0.30, 0.0, 1.0)
        scale_g = float(micro_normal_gain) * 0.042 / max(g_rms, 1e-4)

        dn_out_0 = np.clip(dn_up_0 - gx * scale_g * gate, -0.65, 0.65)
        dn_out_1 = np.clip(dn_up_1 + gy * scale_g * gate, -0.65, 0.65)

        sr_bchw = sr_hwc.transpose(2, 0, 1)[None, :, :, :].astype(np.float32)
        dn_out_bchw = np.stack([dn_out_0, dn_out_1], axis=0)[None, :, :, :].astype(np.float32)
        return sr_bchw, dn_out_bchw


def download_weights(model_name: str = "RealESRGAN_x2plus.pth", out_dir: Optional[str] = None) -> Path:
    if model_name not in MODEL_URLS:
        raise ValueError(f"Unknown model {model_name}. Choose from: {list(MODEL_URLS.keys())}")
    target_dir = Path(out_dir) if out_dir else (Path(__file__).resolve().parent / "cgs_output")
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / model_name
    url = MODEL_URLS[model_name]
    print(f"[FaceSR] Downloading {model_name} -> {dest} ...")
    urllib.request.urlretrieve(url, str(dest))
    print(f"[FaceSR] Saved {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-warp Face Super-Resolution helper for SOMA-X 2K UV.")
    parser.add_argument("--download", action="store_true", help="Download official Real-ESRGAN weights.")
    parser.add_argument(
        "--model",
        type=str,
        default="RealESRGAN_x2plus.pth",
        choices=list(MODEL_URLS.keys()),
        help="Weight file to download.",
    )
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (default: almaGAN/cgs_output).")
    args = parser.parse_args()

    if args.download:
        download_weights(model_name=args.model, out_dir=args.out_dir)
    else:
        sr = FaceSuperResolver()
        print(f"[FaceSR] Active backend: {sr.backend} (weights={sr.model_path})")


if __name__ == "__main__":
    main()
