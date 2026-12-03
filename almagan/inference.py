#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone CGS-GAN Face Inference Loader.

Loads the trained EMA generator (`G_ema`) from `cgs_output/cgs_checkpoint.pt`
and produces canonical 512x512 face geometry (`mu_xyz`, `xyz_delta`, `opacity`)
and PBR appearance maps (`rgb`, `detail_normal_delta`, `specular_uv`, `roughness_uv`).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_uniform_canonical_grid_np(res: int) -> Tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = (xx / float(res - 1)) * 2.0 - 1.0
    v_can = (yy / float(res - 1)) * 2.0 - 1.0

    r_canvas = np.sqrt((u / 0.85) ** 2 + (v_can / 0.88) ** 2)
    core_window = np.clip((0.76 - r_canvas) / 0.16, 0.0, 1.0) * 5.0
    base_opacity_logit = (np.clip((1.0 - r_canvas) * 4.5, -3.5, 2.5) + core_window).astype(np.float32)

    z_flat = np.full((res, res), 0.34, dtype=np.float32)
    grid_uvz = np.stack([u, v_can, z_flat], axis=0).astype(np.float32)
    return grid_uvz, base_opacity_logit[None, ...]


def default_studio_sh_np() -> np.ndarray:
    sh = np.zeros((9, 3), dtype=np.float32)
    sh[0, :] = 0.84
    sh[1, :] = 0.14
    sh[2, :] = 0.14
    sh[3, :] = -0.10
    sh[6, :] = 0.03
    return sh


class EqualizedLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, lr_mul: float = 1.0):
        super().__init__()
        self.scale = (1.0 / math.sqrt(in_dim)) * lr_mul
        self.lr_mul = lr_mul
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (self.weight * self.scale).to(dtype=x.dtype)
        b = (self.bias * self.lr_mul).to(dtype=x.dtype)
        return F.linear(x, w, b)


class AdaINConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, w_dim: int, upsample: bool = True):
        super().__init__()
        self.upsample = upsample
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, padding_mode="replicate")
        self.norm = nn.InstanceNorm2d(out_ch, affine=False, eps=1e-5)
        self.style = EqualizedLinear(w_dim, out_ch * 2, lr_mul=1.0)
        self.noise_scale = nn.Parameter(torch.full((1, out_ch, 1, 1), 0.008))

        k1d = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float32)
        self.register_buffer("aa_3x3", torch.outer(k1d, k1d).view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor, w: torch.Tensor, noise_mode: str = "const") -> torch.Tensor:
        if self.upsample:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            c_in = x.shape[1]
            x = F.conv2d(x, self.aa_3x3.to(dtype=x.dtype).expand(c_in, 1, 3, 3), padding=1, groups=c_in)

        x = self.conv(x)

        ch_ms = torch.mean(x * x, dim=(2, 3), keepdim=True)
        lay_ms = torch.mean(ch_ms, dim=1, keepdim=True)
        x = x * torch.rsqrt(0.70 * ch_ms + 0.30 * lay_ms + 1e-4)

        style_ab = self.style(w.to(dtype=x.dtype)).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = style_ab.chunk(2, dim=1)
        x = x * (1.0 + 0.45 * torch.tanh(gamma)) + 0.35 * torch.tanh(beta)

        if noise_mode == "random":
            noise = torch.randn(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
            x = x + noise * torch.clamp(self.noise_scale.to(dtype=x.dtype), -0.02, 0.02)
        elif noise_mode == "const":
            h_n, w_n = x.shape[2], x.shape[3]
            g_rng = torch.Generator(device=x.device)
            g_rng.manual_seed(1337 + h_n * 31)
            noise = torch.randn((1, 1, h_n, w_n), generator=g_rng, device=x.device, dtype=torch.float32).to(dtype=x.dtype)
            x = x + noise * torch.clamp(self.noise_scale.to(dtype=x.dtype), -0.02, 0.02)

        return F.leaky_relu(x, 0.2, inplace=False)


class CGSGenerator(nn.Module):
    def __init__(
        self,
        z_dim: int = 128,
        w_dim: int = 128,
        img_res: int = 512,
        base_ch: int = 64,
        map_depth: int = 3,
    ):
        super().__init__()
        self.z_dim = z_dim
        self.w_dim = w_dim
        self.img_res = img_res
        self.base_ch = int(base_ch)
        self.map_depth = max(2, int(map_depth))

        self.c_root = max(32, self.base_ch * 2)
        self.c_mid = max(24, self.base_ch)
        self.c_pyr = max(16, (self.base_ch * 3) // 4)

        self.register_buffer("studio_sh", torch.from_numpy(default_studio_sh_np()).unsqueeze(0))

        self.map_fc1 = EqualizedLinear(z_dim, w_dim, lr_mul=1.0)
        self.map_fc2 = EqualizedLinear(w_dim, w_dim, lr_mul=1.0)
        self.map_fc3 = EqualizedLinear(w_dim, w_dim, lr_mul=1.0)
        self.map_extra = nn.ModuleList(
            [EqualizedLinear(w_dim, w_dim, lr_mul=1.0) for _ in range(max(0, self.map_depth - 3))]
        )
        self.pose_embed = EqualizedLinear(12, w_dim, lr_mul=1.0)
        self.expr_embed = EqualizedLinear(4, w_dim, lr_mul=1.0)
        nn.init.zeros_(self.expr_embed.weight)
        nn.init.zeros_(self.expr_embed.bias)
        self.register_buffer("w_avg", torch.zeros(w_dim, dtype=torch.float32))

        self.const_input = nn.Parameter(torch.randn(1, self.c_root, 8, 8) * 0.10)
        self.z_to_spatial = EqualizedLinear(w_dim, self.c_root * 8 * 8, lr_mul=1.0)

        self.block16 = AdaINConvBlock(self.c_root, self.c_root, w_dim, upsample=True)
        self.block32 = AdaINConvBlock(self.c_root, self.c_mid, w_dim, upsample=True)
        self.block64 = AdaINConvBlock(self.c_mid, self.c_pyr, w_dim, upsample=True)
        self.block128 = AdaINConvBlock(self.c_pyr, self.c_pyr, w_dim, upsample=True)
        self.block256 = AdaINConvBlock(self.c_pyr, self.c_pyr, w_dim, upsample=True)
        self.block512 = AdaINConvBlock(self.c_pyr, self.c_pyr, w_dim, upsample=True)

        self.gaussian_head = nn.Conv2d(self.c_pyr, 8, kernel_size=3, padding=1)
        self.to_gauss_128 = nn.Conv2d(self.c_pyr, 8, kernel_size=3, padding=1)
        self.to_gauss_256 = nn.Conv2d(self.c_pyr, 8, kernel_size=3, padding=1)
        self.to_gauss_512 = nn.Conv2d(self.c_pyr, 8, kernel_size=3, padding=1)

        self.register_buffer("alpha_128", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("alpha_256", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("alpha_512", torch.tensor(1.0, dtype=torch.float32))

        grid_uvz_np, base_logit_np = build_uniform_canonical_grid_np(img_res)
        self.register_buffer("scaffold_xyz", torch.from_numpy(grid_uvz_np).unsqueeze(0))
        self.register_buffer("base_opacity_logit", torch.from_numpy(base_logit_np).unsqueeze(0))
        self.register_buffer("mean_z_16_ema", torch.zeros((1, 1, 16, 16), dtype=torch.float32))
        self.register_buffer(
            "init_rgb_logit",
            torch.tensor([0.15, -0.08, -0.22], dtype=torch.float32).view(1, 3, 1, 1),
        )

        k1d = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float32)
        self.register_buffer("smooth_3x3", torch.outer(k1d, k1d).view(1, 1, 3, 3))

        k5_1d = torch.tensor([0.0625, 0.25, 0.375, 0.25, 0.0625], dtype=torch.float32)
        self.register_buffer("smooth_5x5", torch.outer(k5_1d, k5_1d).view(1, 1, 5, 5))

    def mapping(
        self,
        z: torch.Tensor,
        pose_matrix: Optional[torch.Tensor] = None,
        pose_cond_gate: float = 0.0,
        expr_vec: Optional[torch.Tensor] = None,
        expr_cond_gate: float = 0.0,
        truncation_psi: float = 1.0,
    ) -> torch.Tensor:
        z_f32 = z.float()
        h = F.leaky_relu(self.map_fc1(z_f32), 0.2, inplace=False)
        if self.map_depth >= 3:
            h = F.leaky_relu(self.map_fc2(h), 0.2, inplace=False)
        for extra_fc in self.map_extra:
            h = h + 0.35 * F.leaky_relu(extra_fc(h), 0.2, inplace=False)
        if self.w_dim <= z_f32.shape[1]:
            z_skip = z_f32[:, : self.w_dim]
        else:
            reps = (self.w_dim + z_f32.shape[1] - 1) // z_f32.shape[1]
            z_skip = z_f32.repeat(1, reps)[:, : self.w_dim]
        w = z_skip + 0.45 * torch.tanh(self.map_fc3(h))

        if pose_matrix is not None and pose_cond_gate > 0.0:
            p_flat = pose_matrix[:, :3, :4].reshape(-1, 12).to(device=w.device, dtype=w.dtype)
            w = w + float(pose_cond_gate) * 0.25 * torch.tanh(self.pose_embed(p_flat))

        if expr_vec is not None and expr_cond_gate > 0.0:
            e_in = expr_vec.to(device=w.device, dtype=w.dtype)
            w = w + float(expr_cond_gate) * 0.28 * torch.tanh(self.expr_embed(e_in))

        if truncation_psi < 1.0:
            w_avg_cast = self.w_avg.to(dtype=w.dtype).unsqueeze(0)
            w = torch.lerp(w_avg_cast, w, float(truncation_psi))
        return w.float()

    @torch.no_grad()
    def forward(
        self,
        z: torch.Tensor,
        pose_matrix: Optional[torch.Tensor] = None,
        pose_cond_gate: float = 0.0,
        expr_vec: Optional[torch.Tensor] = None,
        expr_cond_gate: float = 0.0,
        truncation_psi: float = 0.7,
        noise_mode: str = "const",
    ) -> Dict[str, torch.Tensor]:
        w = self.mapping(
            z,
            pose_matrix=pose_matrix,
            pose_cond_gate=pose_cond_gate,
            expr_vec=expr_vec,
            expr_cond_gate=expr_cond_gate,
            truncation_psi=truncation_psi,
        )
        return self.forward_w(w, noise_mode=noise_mode)

    @torch.no_grad()
    def forward_w(
        self,
        w: torch.Tensor,
        noise_mode: str = "const",
    ) -> Dict[str, torch.Tensor]:
        B = w.shape[0]
        spatial_root = self.z_to_spatial(w).view(B, self.c_root, 8, 8)
        x_raw = self.const_input.expand(B, -1, -1, -1) + 0.75 * torch.tanh(spatial_root)
        x_sym = 0.5 * (x_raw + torch.flip(x_raw, dims=[3]))
        x = 0.75 * x_sym + 0.25 * x_raw

        x16_raw = self.block16(x, w, noise_mode=noise_mode)
        x16_sym = 0.5 * (x16_raw + torch.flip(x16_raw, dims=[3]))
        x16 = 0.60 * x16_sym + 0.40 * x16_raw
        x32 = self.block32(x16, w, noise_mode=noise_mode)
        x32_skip = F.interpolate(x32[:, : self.c_pyr], scale_factor=2.0, mode="bilinear", align_corners=False)
        x64 = 0.35 * x32_skip + 0.65 * self.block64(x32, w, noise_mode=noise_mode)

        feat = x64
        raw = self.gaussian_head(x64).float()

        if self.img_res >= 128 and float(self.alpha_128.item()) > 0.0:
            a128 = float(self.alpha_128.item())
            x64_up = F.interpolate(x64, scale_factor=2.0, mode="bilinear", align_corners=False)
            b128 = self.block128(x64, w, noise_mode=noise_mode)
            x128_res = b128 - b128.mean(dim=(2, 3), keepdim=True)
            feat = (1.0 - 0.35 * a128) * x64_up + (0.35 * a128) * b128
            raw_up = F.interpolate(raw, scale_factor=2.0, mode="bilinear", align_corners=False)
            res_128 = self.to_gauss_128(b128).float() + 0.25 * self.gaussian_head(x128_res).float()
            raw = raw_up + a128 * res_128

        if self.img_res >= 256 and float(self.alpha_256.item()) > 0.0:
            a256 = float(self.alpha_256.item())
            x128_up = F.interpolate(feat, scale_factor=2.0, mode="bilinear", align_corners=False)
            b256 = self.block256(feat, w, noise_mode=noise_mode)
            b256_hp = b256 - b256.mean(dim=(2, 3), keepdim=True)
            feat = (1.0 - 0.30 * a256) * x128_up + (0.30 * a256) * b256
            raw_up = F.interpolate(raw, scale_factor=2.0, mode="bilinear", align_corners=False)
            res_256 = self.to_gauss_256(b256).float() + 0.20 * self.gaussian_head(b256_hp).float()
            raw = raw_up + a256 * res_256

        if raw.shape[-1] != self.img_res:
            raw = F.interpolate(raw, size=(self.img_res, self.img_res), mode="bilinear", align_corners=False)

        rim_gate = torch.clamp((4.0 - self.base_opacity_logit.float()) / 2.5, 0.0, 1.0)
        op_delta = 4.5 * torch.tanh(raw[:, 6:7] * 0.50) * rim_gate
        opacity_raw = torch.sigmoid(self.base_opacity_logit.float() + op_delta)
        opacity = F.conv2d(opacity_raw, self.smooth_3x3.float(), padding=1)

        rgb_logits = self.init_rgb_logit.float() + 2.4 * torch.tanh(raw[:, 0:3] * 0.45)
        rgb_raw = torch.sigmoid(rgb_logits) * 0.94 + 0.02
        rgb_smooth = F.conv2d(rgb_raw, self.smooth_3x3.float().expand(3, 1, 3, 3), padding=1, groups=3)
        rgb_unmasked = 0.85 * rgb_raw + 0.15 * rgb_smooth

        fg_inner = (opacity > 0.35).float()
        fg_mean_col = (rgb_unmasked * fg_inner).sum(dim=(2, 3), keepdim=True) / torch.clamp(
            fg_inner.sum(dim=(2, 3), keepdim=True), min=1.0
        )
        op_feather = torch.clamp(opacity * 2.5, 0.0, 1.0)
        rgb = rgb_unmasked * op_feather + fg_mean_col * (1.0 - op_feather)

        raw_z = raw[:, 3:4]
        p8_z = F.adaptive_avg_pool2d(raw_z, (8, 8))
        p16_z = F.adaptive_avg_pool2d(raw_z, (16, 16))
        p32_z = F.adaptive_avg_pool2d(raw_z, (32, 32))
        p64_z = F.adaptive_avg_pool2d(raw_z, (64, 64))

        p8_up16_z = F.interpolate(p8_z, size=(16, 16), mode="bilinear", align_corners=False)
        p16_up32_z = F.interpolate(p16_z, size=(32, 32), mode="bilinear", align_corners=False)
        p32_up64_z = F.interpolate(p32_z, size=(64, 64), mode="bilinear", align_corners=False)

        g8_z = 0.160 * torch.tanh(p8_z * 0.35)
        g16_z_raw = F.interpolate(g8_z, size=(16, 16), mode="bilinear", align_corners=False) + 0.065 * torch.tanh(
            (p16_z - p8_up16_z) * 0.35
        )
        g16_z_sym = 0.5 * (g16_z_raw + torch.flip(g16_z_raw, dims=[3]))
        g16_z = 0.80 * g16_z_sym + 0.20 * g16_z_raw

        g32_z = F.interpolate(g16_z, size=(32, 32), mode="bilinear", align_corners=False) + 0.018 * torch.tanh(
            (p32_z - p16_up32_z) * 0.35
        )
        g64_z = F.interpolate(g32_z, size=(64, 64), mode="bilinear", align_corners=False) + 0.007 * torch.tanh(
            (p64_z - p32_up64_z) * 0.35
        )

        k5_z = self.smooth_5x5.float()
        smooth_z = F.conv2d(g64_z, k5_z, padding=2)
        while smooth_z.shape[-1] < self.img_res:
            next_sz = min(self.img_res, smooth_z.shape[-1] * 2)
            smooth_z = F.interpolate(smooth_z, size=(next_sz, next_sz), mode="bilinear", align_corners=False)
            smooth_z = F.conv2d(smooth_z, k5_z, padding=2)
        z_delta_raw = F.conv2d(smooth_z, self.smooth_3x3.float(), padding=1)

        fg_z_mean = (z_delta_raw * fg_inner).sum(dim=(2, 3), keepdim=True) / torch.clamp(
            fg_inner.sum(dim=(2, 3), keepdim=True), min=1.0
        )
        z_centered = z_delta_raw - fg_z_mean
        zeros_uv = torch.zeros((B, 2, self.img_res, self.img_res), device=raw.device, dtype=torch.float32)
        xyz_delta = torch.cat([zeros_uv, z_centered], dim=1)
        mu_xyz = self.scaffold_xyz.float() + xyz_delta

        raw_h_fine = raw[:, 4:5]
        low_h_fine = F.interpolate(
            F.adaptive_avg_pool2d(raw_h_fine, (16, 16)),
            size=(self.img_res, self.img_res),
            mode="bilinear",
            align_corners=False,
        )
        z_fine_pot = F.conv2d(raw_h_fine - low_h_fine, self.smooth_3x3.float(), padding=1)
        dzf_du = F.pad(z_fine_pot[:, :, :, 2:] - z_fine_pot[:, :, :, :-2], (1, 1, 0, 0), mode="replicate")
        dzf_dv = F.pad(z_fine_pot[:, :, 2:, :] - z_fine_pot[:, :, :-2, :], (0, 0, 1, 1), mode="replicate")
        curl_free_grad = torch.cat([-dzf_du, dzf_dv], dim=1)

        raw_n_uv = raw[:, 4:6]
        low_n_uv = F.interpolate(
            F.adaptive_avg_pool2d(raw_n_uv, (16, 16)),
            size=(self.img_res, self.img_res),
            mode="bilinear",
            align_corners=False,
        )
        hp_n_uv = F.conv2d(raw_n_uv - low_n_uv, self.smooth_3x3.float().expand(2, 1, 3, 3), padding=1, groups=2)
        detail_normal_delta = 0.26 * torch.tanh(0.65 * curl_free_grad + 0.35 * hp_n_uv) * op_feather

        raw_spec_ch = raw[:, 7:8]
        specular_raw = (0.012 + 0.010 * torch.tanh(raw_spec_ch * 0.40)) * op_feather
        specular_uv = F.conv2d(specular_raw, self.smooth_3x3.float(), padding=1)
        roughness_uv = torch.clamp(0.88 - 16.0 * specular_uv, 0.22, 0.90)

        return {
            "w": w,
            "mu_xyz": mu_xyz,
            "xyz_delta": xyz_delta,
            "rgb": rgb,
            "fg_mean_col": fg_mean_col.squeeze(-1).squeeze(-1),
            "opacity": opacity,
            "detail_normal_delta": detail_normal_delta,
            "specular_uv": specular_uv,
            "roughness_uv": roughness_uv,
        }


class CGSFaceModel:
    """High-level wrapper around trained CGSGenerator for SOMA-X head synthesis."""

    def __init__(
        self,
        checkpoint_path: str = "cgs_output/cgs_checkpoint.pt",
        device: Optional[str] = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sd = ckpt["G_ema"] if "G_ema" in ckpt else ckpt["G"]

        w_dim = int(sd["w_avg"].shape[0])
        z_dim = int(sd["map_fc1.weight"].shape[1])
        base_ch = int(sd["const_input"].shape[1]) // 2
        extra_indices = {
            int(k.split(".")[1])
            for k in sd.keys()
            if k.startswith("map_extra.") and k.endswith(".weight")
        }
        map_depth = 3 + len(extra_indices)
        img_res = int(sd["scaffold_xyz"].shape[-1])

        self.G = CGSGenerator(
            z_dim=z_dim,
            w_dim=w_dim,
            img_res=img_res,
            base_ch=base_ch,
            map_depth=map_depth,
        ).to(self.device)
        # strict=False keeps legacy checkpoints (without expr_embed) 100% compatible
        self.G.load_state_dict(sd, strict=False)
        self.G.eval()

        self.z_dim = z_dim
        self.w_dim = w_dim
        self.img_res = img_res
        self.pose_cond = bool(ckpt.get("pose_cond", False))
        self.expr_cond = bool(ckpt.get("expr_cond", False))

        # Canonical frontal neutral conditioning tensors (yaw=0, pitch=0, roll=0, tz=-70; expr=0)
        can_pose = torch.eye(4, device=self.device, dtype=torch.float32).unsqueeze(0)
        can_pose[:, 2, 3] = -70.0
        self.canonical_pose = can_pose
        self.canonical_expr = torch.zeros((1, 4), device=self.device, dtype=torch.float32)

        # Cache canonical mean output (at w_avg, i.e., truncation_psi=0.0)
        z_zero = torch.zeros((1, self.z_dim), device=self.device, dtype=torch.float32)
        self.mean_out = self.G(
            z_zero,
            pose_matrix=self.canonical_pose,
            pose_cond_gate=1.0 if self.pose_cond else 0.0,
            expr_vec=self.canonical_expr,
            expr_cond_gate=1.0 if self.expr_cond else 0.0,
            truncation_psi=0.0,
            noise_mode="const",
        )

    @torch.no_grad()
    def generate(
        self,
        seed: Optional[int] = None,
        z: Optional[torch.Tensor] = None,
        truncation_psi: float = 0.7,
        pose_matrix: Optional[torch.Tensor] = None,
        expr_vec: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if z is None:
            rng = torch.Generator(device=self.device)
            if seed is not None:
                rng.manual_seed(int(seed))
            z = torch.randn((1, self.z_dim), generator=rng, device=self.device, dtype=torch.float32)
        else:
            z = z.to(device=self.device, dtype=torch.float32)
            if z.ndim == 1:
                z = z.unsqueeze(0)

        B = z.shape[0]
        p_in = pose_matrix.to(device=self.device, dtype=torch.float32) if pose_matrix is not None else self.canonical_pose.expand(B, -1, -1)
        e_in = expr_vec.to(device=self.device, dtype=torch.float32) if expr_vec is not None else self.canonical_expr.expand(B, -1)

        out = self.G(
            z,
            pose_matrix=p_in,
            pose_cond_gate=1.0 if (self.pose_cond or pose_matrix is not None) else 0.0,
            expr_vec=e_in,
            expr_cond_gate=1.0 if (self.expr_cond or expr_vec is not None) else 0.0,
            truncation_psi=truncation_psi,
            noise_mode="const",
        )
        out["delta_mu_xyz"] = out["mu_xyz"] - self.mean_out["mu_xyz"]
        return out
