#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2026 SOMA-X + CGS-GAN Character Creator Contributors
# SPDX-License-Identifier: Apache-2.0

"""
Unified SOMA-X Head Shaping, PBR Texture Baking & MakeHuman Eyeball Alignment Module
backed by CGS-GAN (`cgs_output/cgs_checkpoint.pt`).

Supports:
  - Native PyTorch GPU/CPU execution when `torch` is available.
  - 100% exact pure-NumPy BLAS fallback (loading `cgs_checkpoint.pt` directly via `zipfile`)
    and pure-NumPy image filtering when `torch` or `cv2` is unavailable in the GUI venv.
  - Dynamic left/right MakeHuman eyeball alignment tracking shaped SOMA eye sockets.
  - Face skin tone extraction (`mean_skin_rgb`) for seamless head-to-body skin matching.
"""

from __future__ import annotations

import io
import math
import os
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional, Tuple, Union
import zipfile

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

try:
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


# ==============================================================================
# 1. CROSS-ENVIRONMENT IMAGE & TENSOR UTILITIES (CV2 / PURE-NUMPY FALLBACKS)
# ==============================================================================

def _gaussian_blur_np(arr: np.ndarray, ksize: Tuple[int, int], sigma: float) -> np.ndarray:
    """Separable 2D Gaussian blur matching cv2.GaussianBlur(..., BORDER_REFLECT_101)."""
    if HAS_CV2:
        return cv2.GaussianBlur(arr.astype(np.float32), ksize, sigma)
    if sigma <= 0.0:
        sigma = 0.3 * ((ksize[0] - 1) * 0.5 - 1) + 0.8
    rx = max(1, ksize[0] // 2)
    ry = max(1, ksize[1] // 2)
    kx = np.exp(-0.5 * (np.arange(-rx, rx + 1, dtype=np.float32) / float(sigma)) ** 2)
    kx /= kx.sum()
    ky = np.exp(-0.5 * (np.arange(-ry, ry + 1, dtype=np.float32) / float(sigma)) ** 2)
    ky /= ky.sum()

    src = np.asarray(arr, dtype=np.float32)
    is_2d = src.ndim == 2
    if is_2d:
        src = src[:, :, None]
    H, W, C = src.shape
    pad_x = np.pad(src, ((0, 0), (rx, rx), (0, 0)), mode="reflect")
    tmp = np.zeros_like(src)
    for i, w in enumerate(kx):
        tmp += w * pad_x[:, i : i + W, :]
    pad_y = np.pad(tmp, ((ry, ry), (0, 0), (0, 0)), mode="reflect")
    out = np.zeros_like(src)
    for i, w in enumerate(ky):
        out += w * pad_y[i : i + H, :, :]
    return out[:, :, 0] if is_2d else out


def _dilate_ellipse_5x5_np(mask_arr: np.ndarray) -> np.ndarray:
    """5x5 elliptical dilation matching cv2.dilate with MORPH_ELLIPSE (5, 5)."""
    if HAS_CV2:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        return cv2.dilate(mask_arr, k)
    src = np.asarray(mask_arr)
    H, W = src.shape[:2]
    pad = np.pad(src, ((2, 2), (2, 2)), mode="edge")
    out = np.zeros_like(src)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if abs(dy) == 2 and abs(dx) == 2:
                continue
            out = np.maximum(out, pad[2 + dy : 2 + dy + H, 2 + dx : 2 + dx + W])
    return out


def _erode_box_np(arr_hw: np.ndarray, radius: int = 3) -> np.ndarray:
    """Separable 2D minimum filter of size `(2*radius+1) x (2*radius+1)`."""
    H, W = arr_hw.shape
    pad_x = np.pad(arr_hw, ((0, 0), (radius, radius)), mode="edge")
    tmp = arr_hw.copy()
    for dx in range(-radius, radius + 1):
        tmp = np.minimum(tmp, pad_x[:, radius + dx : radius + dx + W])
    pad_y = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    out = tmp.copy()
    for dy in range(-radius, radius + 1):
        out = np.minimum(out, pad_y[radius + dy : radius + dy + H, :])
    return out


def _erode_box_7x7_np(arr_hw: np.ndarray) -> np.ndarray:
    """7x7 minimum filter matching -F.max_pool2d(-x, kernel_size=7, stride=1, padding=3)."""
    return _erode_box_np(arr_hw, radius=3)


def _inpaint_mask_np(rgb_f32: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """Inpaint small masked regions (teeth/sclera) from surrounding lip/eyelid pixels."""
    if not np.any(mask_bool):
        return rgb_f32
    u8_mask = _dilate_ellipse_5x5_np(mask_bool.astype(np.uint8))
    if u8_mask.sum() <= 10:
        return rgb_f32
    if HAS_CV2:
        u8_rgb = np.clip(rgb_f32 * 255.0, 0, 255).astype(np.uint8)
        cleaned = cv2.inpaint(u8_rgb, u8_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        return cleaned.astype(np.float32) / 255.0
    # Pure NumPy normalized Gaussian diffusion inpainting
    valid = (1.0 - (u8_mask > 0).astype(np.float32))
    num = _gaussian_blur_np(rgb_f32 * valid[:, :, None], (21, 21), 6.0)
    den = _gaussian_blur_np(valid, (21, 21), 6.0)[:, :, None]
    filled = np.where(den > 1e-4, num / np.maximum(den, 1e-4), rgb_f32)
    return np.where((u8_mask > 0)[:, :, None], filled, rgb_f32)


def _upsample_2x_hwc_np(arr: np.ndarray) -> np.ndarray:
    """Fast 2x bilinear upsample for (H, W) or (H, W, C) float32 arrays."""
    is_2d = arr.ndim == 2
    src = arr[:, :, None] if is_2d else arr
    H, W, C = src.shape
    H2, W2 = H * 2, W * 2
    gy = np.clip((np.arange(H2, dtype=np.float32) + 0.5) * 0.5 - 0.5, 0.0, H - 1.0)
    gx = np.clip((np.arange(W2, dtype=np.float32) + 0.5) * 0.5 - 0.5, 0.0, W - 1.0)
    y0 = np.floor(gy).astype(np.int32)
    x0 = np.floor(gx).astype(np.int32)
    y1 = np.minimum(y0 + 1, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)
    wy = (gy - y0)[:, None, None]
    wx = (gx - x0)[None, :, None]
    tmp = (1.0 - wy) * src[y0, :, :] + wy * src[y1, :, :]
    out = (1.0 - wx) * tmp[:, x0, :] + wx * tmp[:, x1, :]
    return out[:, :, 0] if is_2d else out


def _laplacian_pyramid_blend_np(
    fg_hwc: np.ndarray,
    bg_hwc: np.ndarray,
    mask_hw: np.ndarray,
    levels: int = 5,
) -> np.ndarray:
    """
    Multi-band Laplacian pyramid blend (default 5 levels) of `fg_hwc` onto `bg_hwc`
    using `mask_hw` in [0, 1]. Eliminates boundary halos and color steps at the face rim
    while preserving crisp interior facial detail and seamless high-frequency texture.
    """
    gp_fg = [fg_hwc.astype(np.float32)]
    gp_bg = [bg_hwc.astype(np.float32)]
    gp_m = [np.clip(mask_hw.astype(np.float32), 0.0, 1.0)]

    for _ in range(levels - 1):
        if gp_fg[-1].shape[0] < 16 or gp_fg[-1].shape[1] < 16:
            break
        gp_fg.append(_gaussian_blur_np(gp_fg[-1], (5, 5), 1.2)[::2, ::2])
        gp_bg.append(_gaussian_blur_np(gp_bg[-1], (5, 5), 1.2)[::2, ::2])
        gp_m.append(_gaussian_blur_np(gp_m[-1], (5, 5), 1.2)[::2, ::2])

    n_lvls = len(gp_fg)
    m_top = gp_m[-1][:, :, None]
    recon = gp_fg[-1] * m_top + gp_bg[-1] * (1.0 - m_top)

    for lvl in range(n_lvls - 2, -1, -1):
        H_l, W_l = gp_fg[lvl].shape[:2]
        up_fg = _upsample_2x_hwc_np(gp_fg[lvl + 1])[:H_l, :W_l]
        up_bg = _upsample_2x_hwc_np(gp_bg[lvl + 1])[:H_l, :W_l]
        lap_fg = gp_fg[lvl] - up_fg
        lap_bg = gp_bg[lvl] - up_bg
        m_l = gp_m[lvl][:, :, None]
        lap_blend = lap_fg * m_l + lap_bg * (1.0 - m_l)
        recon = _upsample_2x_hwc_np(recon)[:H_l, :W_l] + lap_blend

    return np.clip(recon, 0.0, 1.0).astype(np.float32)


def _harmonic_outward_bleed_np(
    img: np.ndarray,
    valid_mask: np.ndarray,
    far_anchor: Union[float, np.ndarray],
    levels: int = 4,
    iters_per_level: int = 28,
    far_pull: float = 0.0025,
) -> np.ndarray:
    """
    Boundary-locked multi-grid 2D harmonic diffusion (`Delta I = 0` outside `valid_mask`).
    Leaves 100% of pixels inside `valid_mask` untouched while bleeding exact boundary values
    and slopes seamlessly outward across the scalp, temples, and neck, relaxing gently
    toward `far_anchor` only far from the face boundary.
    """
    was_2d = img.ndim == 2
    arr = img[:, :, None].astype(np.float32) if was_2d else img.astype(np.float32)
    C = arr.shape[2]
    anchor = np.asarray(far_anchor, dtype=np.float32).reshape(1, 1, C)
    mask_0 = valid_mask.astype(bool)

    # Build coarse-to-fine pyramid of `(arr, mask)`
    pyr_img = [arr]
    pyr_msk = [mask_0]
    for _ in range(levels - 1):
        H_p, W_p = pyr_img[-1].shape[:2]
        if H_p <= 64 or W_p <= 64:
            break
        nh, nw = H_p // 2, W_p // 2
        m_f = _resize_arr_np(pyr_msk[-1].astype(np.float32), nh, nw, bicubic=False)
        # Normalized downsample so boundary colors aren't contaminated by outside pixels
        im_w = _resize_arr_np(pyr_img[-1] * pyr_msk[-1].astype(np.float32)[:, :, None], nh, nw, bicubic=False)
        if im_w.ndim == 2:
            im_w = im_w[:, :, None]
        m_b = m_f > 0.35
        im_d = np.where(m_b[:, :, None], im_w / np.maximum(m_f[:, :, None], 1e-4), anchor)
        pyr_img.append(im_d.astype(np.float32))
        pyr_msk.append(m_b)

    # Initialize coarsest level with `far_anchor` outside `valid_mask`
    u = np.where(pyr_msk[-1][:, :, None], pyr_img[-1], anchor).astype(np.float32)

    for lvl in range(len(pyr_img) - 1, -1, -1):
        m_l = pyr_msk[lvl]
        im_l = pyr_img[lvl]
        H_l, W_l = m_l.shape
        if u.shape[0] != H_l or u.shape[1] != W_l:
            u = _resize_arr_np(u, H_l, W_l, bicubic=False)
            if u.ndim == 2:
                u = u[:, :, None]
        u = np.where(m_l[:, :, None], im_l, u)

        n_it = 48 if lvl == len(pyr_img) - 1 else iters_per_level
        pull = float(far_pull) * (4.0 if lvl == len(pyr_img) - 1 else (1.5 if lvl >= 2 else 0.0))
        inv_mask = (~m_l)[:, :, None]

        for _ in range(n_it):
            up = np.empty_like(u)
            up[0] = u[0]
            up[1:] = u[:-1]
            dn = np.empty_like(u)
            dn[-1] = u[-1]
            dn[:-1] = u[1:]
            lt = np.empty_like(u)
            lt[:, 0] = u[:, 0]
            lt[:, 1:] = u[:, :-1]
            rt = np.empty_like(u)
            rt[:, -1] = u[:, -1]
            rt[:, :-1] = u[:, 1:]
            avg = 0.25 * (up + dn + lt + rt)
            if pull > 0.0:
                avg = (1.0 - pull) * avg + pull * anchor
            u = np.where(inv_mask, avg, im_l)

    return u[:, :, 0] if was_2d else u


def _mirror_hf_outward_np(
    hf_hwc: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mirrors high-frequency facial pore/grain residual `hf_hwc` smoothly outward across the
    boundary of `valid_mask` using Euclidean distance-transform reflection.
    Returns `(hf_mirrored_hwc, dist_from_boundary_hw)`.
    """
    H, W = valid_mask.shape
    try:
        from scipy.ndimage import distance_transform_edt  # type: ignore

        dist, inds = distance_transform_edt(~valid_mask, return_distances=True, return_indices=True)
        by = inds[0]
        bx = inds[1]
        yy, xx = np.mgrid[0:H, 0:W]
        my = np.clip(2 * by - yy, 0, H - 1)
        mx = np.clip(2 * bx - xx, 0, W - 1)
        # Keep reflected sample strictly inside `valid_mask` (fallback to nearest boundary pixel)
        in_ok = valid_mask[my, mx]
        sy = np.where(in_ok, my, by)
        sx = np.where(in_ok, mx, bx)
        hf_out = hf_hwc[sy, sx].astype(np.float32)
        return hf_out, dist.astype(np.float32)
    except Exception:
        # Pure-NumPy fallback if scipy is unavailable
        dist = np.where(valid_mask, 0.0, 999.0).astype(np.float32)
        return np.zeros_like(hf_hwc, dtype=np.float32), dist


def _load_tiled_head_skin_stencils(
    tex_res: int = 512,
    tile_repeat: int = 3,
    stencil_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, np.ndarray]:
    """
    Loads (or deterministically synthesizes) tileable skin micro-texture stencils
    (`pores`, `mottling`, `roughness`) and tiles them across SOMA UDIM tile-0 so
    albedo micro-grain, tangent detail normals, and roughness/specular breakup
    continue seamlessly beyond the CGS-GAN face boundary.
    """
    candidates: List[Path] = []
    if stencil_dir is not None:
        candidates.append(Path(stencil_dir))
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here / "assets" / "skin_stencils",
            here.parent / "soma_cloth" / "assets" / "skin_stencils",
        ]
    )

    pores_raw = mottle_raw = rough_raw = None
    for cand in candidates:
        p_p = cand / "skin_pores_stencil.png"
        p_m = cand / "skin_mottling_stencil.png"
        p_r = cand / "skin_roughness_stencil.png"
        if p_p.exists() and p_m.exists() and p_r.exists():
            pores_raw = np.asarray(Image.open(p_p).convert("L"), dtype=np.float32) / 255.0
            mottle_raw = np.asarray(Image.open(p_m).convert("RGB"), dtype=np.float32) / 255.0
            rough_raw = np.asarray(Image.open(p_r).convert("L"), dtype=np.float32) / 255.0
            break

    if pores_raw is None or mottle_raw is None or rough_raw is None:
        # Lightweight deterministic tileable fallback if skin_stencils/ is absent
        rng = np.random.default_rng(20261123)
        base_sz = 256
        fine = rng.standard_normal((base_sz, base_sz)).astype(np.float32)
        pores_raw = np.clip(0.5 + 0.14 * _gaussian_blur_np(fine, (5, 5), 1.0), 0.0, 1.0)
        m_ch = []
        for _ in range(3):
            c_n = rng.standard_normal((base_sz, base_sz)).astype(np.float32)
            m_ch.append(np.clip(0.5 + 0.18 * _gaussian_blur_np(c_n, (21, 21), 6.0), 0.0, 1.0))
        mottle_raw = np.stack(m_ch, axis=-1).astype(np.float32)
        r_n = rng.standard_normal((base_sz, base_sz)).astype(np.float32)
        rough_raw = np.clip(0.5 + 0.16 * _gaussian_blur_np(r_n, (15, 15), 4.0), 0.0, 1.0)

    def _tile_to_res(arr: np.ndarray, rep: int) -> np.ndarray:
        if arr.ndim == 2:
            tiled = np.tile(arr, (rep, rep))
            pil = Image.fromarray(np.clip(tiled * 255.0, 0, 255).astype(np.uint8), mode="L")
            return np.asarray(pil.resize((tex_res, tex_res), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        tiled = np.tile(arr, (rep, rep, 1))
        pil = Image.fromarray(np.clip(tiled * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        return np.asarray(pil.resize((tex_res, tex_res), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    pores_t = _tile_to_res(pores_raw, tile_repeat)
    mottle_t = _tile_to_res(mottle_raw, max(2, tile_repeat - 1))
    rough_t = _tile_to_res(rough_raw, tile_repeat)

    # Derive zero-mean tangent-space detail normal deltas from tiled pore gradients
    dp_du = np.gradient(pores_t, axis=1).astype(np.float32)
    dp_dv = np.gradient(pores_t, axis=0).astype(np.float32)
    dn_proc = np.stack([-dp_du, dp_dv], axis=0)[None, :, :, :]  # (1, 2, H, W)
    dn_rms = float(np.sqrt(np.mean(dn_proc ** 2) + 1e-8))
    dn_proc_unit = (dn_proc / max(dn_rms, 1e-5)).astype(np.float32)

    return {
        "pores": pores_t,
        "mottling": mottle_t,
        "roughness": rough_t,
        "dn_proc_unit": dn_proc_unit,
    }


def _resize_arr_np(arr: np.ndarray, out_h: int, out_w: int, bicubic: bool = False) -> np.ndarray:
    """Resizes a float32 (H, W) or (H, W, C) array to (out_h, out_w[, C])."""
    if arr.shape[0] == out_h and arr.shape[1] == out_w:
        return arr.astype(np.float32)
    if HAS_CV2:
        interp = cv2.INTER_CUBIC if bicubic else cv2.INTER_LINEAR
        return cv2.resize(arr.astype(np.float32), (out_w, out_h), interpolation=interp).astype(np.float32)
    resample = Image.Resampling.BICUBIC if bicubic else Image.Resampling.BILINEAR
    if arr.ndim == 2:
        pil = Image.fromarray(arr.astype(np.float32), mode="F").resize((out_w, out_h), resample)
        return np.asarray(pil, dtype=np.float32)
    chans = [
        np.asarray(Image.fromarray(arr[:, :, c].astype(np.float32), mode="F").resize((out_w, out_h), resample), dtype=np.float32)
        for c in range(arr.shape[2])
    ]
    return np.stack(chans, axis=-1).astype(np.float32)


def _catmull_rom_weights(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cubic Catmull-Rom (a=-0.5) weights for fractional coordinate `t` in [0, 1]."""
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t3 + t2 - 0.5 * t
    w1 = 1.5 * t3 - 2.5 * t2 + 1.0
    w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
    w3 = 0.5 * t3 - 0.5 * t2
    return w0, w1, w2, w3


def _grid_sample_np(
    img_bchw: np.ndarray,
    grid_bhw2: np.ndarray,
    padding_mode: str = "border",
    mode: str = "bilinear",
) -> np.ndarray:
    """
    Grid sample matching `F.grid_sample(..., align_corners=True)`.
    Supports `mode="bilinear"` and `mode="bicubic"` (SIMD `cv2.remap` when OpenCV is
    available, or vectorized Catmull-Rom bicubic in pure NumPy).
    `img_bchw`: (1, C, H_in, W_in), `grid_bhw2`: (1, H_out, W_out, 2) in [-1, 1].
    """
    _, C, H_in, W_in = img_bchw.shape
    gx = ((grid_bhw2[0, :, :, 0] + 1.0) * 0.5 * (W_in - 1)).astype(np.float32)
    gy = ((grid_bhw2[0, :, :, 1] + 1.0) * 0.5 * (H_in - 1)).astype(np.float32)

    if HAS_CV2:
        interp = cv2.INTER_CUBIC if mode == "bicubic" else cv2.INTER_LINEAR
        bmode = cv2.BORDER_CONSTANT if padding_mode == "zeros" else cv2.BORDER_REPLICATE
        im_hwc = np.ascontiguousarray(img_bchw[0].transpose(1, 2, 0), dtype=np.float32)
        warped = cv2.remap(im_hwc, gx, gy, interpolation=interp, borderMode=bmode, borderValue=0.0)
        if warped.ndim == 2:
            warped = warped[:, :, None]
        return warped.transpose(2, 0, 1)[None, :, :, :].astype(np.float32)

    if padding_mode == "zeros":
        in_bounds = (gx >= 0.0) & (gx <= W_in - 1) & (gy >= 0.0) & (gy <= H_in - 1)
    else:
        in_bounds = None

    gx_c = np.clip(gx, 0.0, W_in - 1.0)
    gy_c = np.clip(gy, 0.0, H_in - 1.0)
    x0 = np.floor(gx_c).astype(np.int32)
    y0 = np.floor(gy_c).astype(np.int32)
    im = img_bchw[0]

    if mode == "bicubic":
        tx = (gx_c - x0)[None, :, :]
        ty = (gy_c - y0)[None, :, :]
        wx = _catmull_rom_weights(tx)
        wy = _catmull_rom_weights(ty)
        xs = [np.clip(x0 + d, 0, W_in - 1) for d in (-1, 0, 1, 2)]
        ys = [np.clip(y0 + d, 0, H_in - 1) for d in (-1, 0, 1, 2)]
        out = np.zeros((C, gx.shape[0], gx.shape[1]), dtype=np.float32)
        for j in range(4):
            row_acc = np.zeros_like(out)
            yj = ys[j]
            for i in range(4):
                row_acc += wx[i] * im[:, yj, xs[i]]
            out += wy[j] * row_acc
    else:
        x1 = np.minimum(x0 + 1, W_in - 1)
        y1 = np.minimum(y0 + 1, H_in - 1)
        wx = (gx_c - x0)[None, :, :]
        wy = (gy_c - y0)[None, :, :]
        out = (
            im[:, y0, x0] * (1.0 - wx) * (1.0 - wy)
            + im[:, y0, x1] * wx * (1.0 - wy)
            + im[:, y1, x0] * (1.0 - wx) * wy
            + im[:, y1, x1] * wx * wy
        )

    if in_bounds is not None:
        out = out * in_bounds[None, :, :].astype(np.float32)
    return out[None, :, :, :].astype(np.float32)


def _resolve_reg_cache_path(reg_cache_path: Union[str, Path], tex_res: int) -> Path:
    """Maps `soma_cgs_registration.npz` -> `soma_cgs_registration_2048.npz` when `tex_res != 512`."""
    p = Path(reg_cache_path)
    if int(tex_res) == 512 or f"_{int(tex_res)}" in p.stem:
        return p
    return p.with_name(f"{p.stem}_{int(tex_res)}{p.suffix}")


def _rasterize_soma_uv_tile0_np(
    verts_3d: np.ndarray,
    uv_coords: np.ndarray,
    tri_v_idx: np.ndarray,
    tri_uv_idx: np.ndarray,
    tex_res: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rasterizes SOMA UDIM tile-0 triangles to a per-texel 3D rest-pose position map."""
    pos_map = np.zeros((tex_res, tex_res, 3), dtype=np.float32)
    valid_mask = np.zeros((tex_res, tex_res), dtype=bool)
    t_uv = uv_coords[tri_uv_idx]
    in_tile0 = (
        (t_uv[:, :, 0].min(axis=1) >= 0.0)
        & (t_uv[:, :, 0].max(axis=1) <= 1.0)
        & (t_uv[:, :, 1].min(axis=1) >= 0.0)
        & (t_uv[:, :, 1].max(axis=1) <= 1.0)
    )
    scale = float(tex_res - 1)
    for ti in np.where(in_tile0)[0]:
        uv0, uv1, uv2 = t_uv[ti]
        x0, y0 = uv0[0] * scale, (1.0 - uv0[1]) * scale
        x1, y1 = uv1[0] * scale, (1.0 - uv1[1]) * scale
        x2, y2 = uv2[0] * scale, (1.0 - uv2[1]) * scale

        min_x = max(0, int(np.floor(min(x0, x1, x2))))
        max_x = min(tex_res - 1, int(np.ceil(max(x0, x1, x2))))
        min_y = max(0, int(np.floor(min(y0, y1, y2))))
        max_y = min(tex_res - 1, int(np.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue

        px = np.arange(min_x, max_x + 1, dtype=np.float32)[None, :]
        py = np.arange(min_y, max_y + 1, dtype=np.float32)[:, None]
        w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
        w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        v0, v1, v2 = verts_3d[tri_v_idx[ti]]
        interp_pos = (
            w0[inside, None] * v0[None, :]
            + w1[inside, None] * v1[None, :]
            + w2[inside, None] * v2[None, :]
        )
        ys, xs = np.where(inside)
        pos_map[min_y + ys, min_x + xs] = interp_pos
        valid_mask[min_y + ys, min_x + xs] = True
    return pos_map, valid_mask


def _rasterize_segment_uv_mask_np(
    uv_coords: np.ndarray,
    tri_v_idx: np.ndarray,
    tri_uv_idx: np.ndarray,
    segment_verts: set,
    tex_res: int = 2048,
) -> np.ndarray:
    """Fast UDIM tile-0 boolean mask rasterization for triangles touching `segment_verts`."""
    t_uv = uv_coords[tri_uv_idx]
    in_tile0 = (
        (t_uv[:, :, 0].min(axis=1) >= 0.0)
        & (t_uv[:, :, 0].max(axis=1) <= 1.0)
        & (t_uv[:, :, 1].min(axis=1) >= 0.0)
        & (t_uv[:, :, 1].max(axis=1) <= 1.0)
    )
    seg_arr = np.array(list(segment_verts), dtype=np.int32)
    touches_seg = np.any(np.isin(tri_v_idx, seg_arr), axis=1)
    scale = float(tex_res - 1)

    if HAS_CV2:
        u8 = np.zeros((tex_res, tex_res), dtype=np.uint8)
        for ti in np.where(in_tile0 & touches_seg)[0]:
            uv0, uv1, uv2 = t_uv[ti]
            pts = np.array(
                [
                    [uv0[0] * scale, (1.0 - uv0[1]) * scale],
                    [uv1[0] * scale, (1.0 - uv1[1]) * scale],
                    [uv2[0] * scale, (1.0 - uv2[1]) * scale],
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(u8, pts, 1)
        return u8 > 0

    pil = Image.new("L", (tex_res, tex_res), 0)
    draw = ImageDraw.Draw(pil)
    for ti in np.where(in_tile0 & touches_seg)[0]:
        uv0, uv1, uv2 = t_uv[ti]
        pts = [
            (float(uv0[0] * scale), float((1.0 - uv0[1]) * scale)),
            (float(uv1[0] * scale), float((1.0 - uv1[1]) * scale)),
            (float(uv2[0] * scale), float((1.0 - uv2[1]) * scale)),
        ]
        draw.polygon(pts, fill=1)
    return np.asarray(pil, dtype=np.uint8) > 0


# ==============================================================================
# 2. PURE-NUMPY CGS-GAN CHECKPOINT LOADER & INFERENCE ENGINE (FALLBACK)
# ==============================================================================

_PT_DTYPE_MAP = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "DoubleStorage": np.float64,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


def load_cgs_state_dict_np(checkpoint_path: Union[str, Path]) -> Dict[str, np.ndarray]:
    """Reads `G_ema` weights from `cgs_checkpoint.pt` without requiring PyTorch."""
    with zipfile.ZipFile(checkpoint_path, "r") as zf:
        prefix = zf.namelist()[0].split("/")[0]
        storages: Dict[str, np.ndarray] = {}

        def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
            numel = int(np.prod(size)) if len(size) > 0 else 1
            arr = storage[storage_offset : storage_offset + numel]
            return arr.reshape(size).copy()

        class _PtUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if name in _PT_DTYPE_MAP:
                    return _PT_DTYPE_MAP[name]
                return super().find_class(module, name)

            def persistent_load(self, pid):
                _, stype, key, _, _ = pid
                if key not in storages:
                    raw = zf.read(f"{prefix}/data/{key}")
                    storages[key] = np.frombuffer(raw, dtype=stype)
                return storages[key]

        ckpt = _PtUnpickler(io.BytesIO(zf.read(f"{prefix}/data.pkl"))).load()
    sd = ckpt["G_ema"] if "G_ema" in ckpt else ckpt["G"]
    out = {k: np.asarray(v, dtype=np.float32) for k, v in sd.items()}
    if "z_rand_fixed_16" in ckpt:
        out["__z_rand_fixed_16__"] = np.asarray(ckpt["z_rand_fixed_16"], dtype=np.float32)
    return out


def _upsample_2x_bilinear_np(x_bchw: np.ndarray) -> np.ndarray:
    """Exact 2x bilinear upsample matching `F.interpolate(..., scale_factor=2.0, align_corners=False)`."""
    B, C, H, W = x_bchw.shape
    H2, W2 = H * 2, W * 2
    gy = np.clip((np.arange(H2, dtype=np.float32) + 0.5) * 0.5 - 0.5, 0.0, H - 1.0)
    gx = np.clip((np.arange(W2, dtype=np.float32) + 0.5) * 0.5 - 0.5, 0.0, W - 1.0)
    y0 = np.floor(gy).astype(np.int32)
    x0 = np.floor(gx).astype(np.int32)
    y1 = np.minimum(y0 + 1, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)
    wy = (gy - y0)[None, None, :, None]
    wx = (gx - x0)[None, None, None, :]

    tmp = (1.0 - wy) * x_bchw[:, :, y0, :] + wy * x_bchw[:, :, y1, :]
    out = (1.0 - wx) * tmp[:, :, :, x0] + wx * tmp[:, :, :, x1]
    return out.astype(np.float32)


def _conv2d_3x3_replicate_np(x_bchw: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Fast 2D BLAS sgemm 3x3 conv2d with replicate padding."""
    B, C_in, H, W = x_bchw.shape
    C_out = weight.shape[0]
    pad = np.pad(x_bchw[0], ((0, 0), (1, 1), (1, 1)), mode="edge")
    out_2d = np.broadcast_to(bias[:, None], (C_out, H * W)).copy()
    for ky in range(3):
        for kx in range(3):
            w_tap = np.ascontiguousarray(weight[:, :, ky, kx], dtype=np.float32)  # (C_out, C_in)
            patch = np.ascontiguousarray(pad[:, ky : ky + H, kx : kx + W], dtype=np.float32).reshape(C_in, H * W)
            out_2d += w_tap @ patch
    return out_2d.reshape(1, C_out, H, W)


def _depthwise_smooth_np(x_bchw: np.ndarray, kernel_2d: np.ndarray, pad_mode: str = "constant") -> np.ndarray:
    """Separable 1D+1D depthwise 2D convolution for symmetric 3x3 or 5x5 smoothing kernels."""
    B, C, H, W = x_bchw.shape
    kH, kW = kernel_2d.shape
    py, px = kH // 2, kW // 2
    # All CGS smoothing kernels (aa_3x3, smooth_3x3, smooth_5x5) are outer products of 1D kernels
    k1d_y = kernel_2d[:, px] / max(float(np.sqrt(kernel_2d[py, px])), 1e-6)
    k1d_x = kernel_2d[py, :] / max(float(np.sqrt(kernel_2d[py, px])), 1e-6)
    pad_x = np.pad(x_bchw, ((0, 0), (0, 0), (0, 0), (px, px)), mode=pad_mode)
    tmp = np.zeros_like(x_bchw)
    for kx in range(kW):
        tmp += float(k1d_x[kx]) * pad_x[:, :, :, kx : kx + W]
    pad_y = np.pad(tmp, ((0, 0), (0, 0), (py, py), (0, 0)), mode=pad_mode)
    out = np.zeros_like(x_bchw)
    for ky in range(kH):
        out += float(k1d_y[ky]) * pad_y[:, :, ky : ky + H, :]
    return out


def _avg_pool2d_np(x_bchw: np.ndarray, target_hw: int) -> np.ndarray:
    B, C, H, W = x_bchw.shape
    sh = H // target_hw
    sw = W // target_hw
    return x_bchw.reshape(B, C, target_hw, sh, target_hw, sw).mean(axis=(3, 5))


class NumpyCGSFaceModel:
    """
    Pure-NumPy BLAS implementation of `CGSFaceModel` (`cgs_inference.py`) that executes
    the trained `G_ema` generator weights from `cgs_checkpoint.pt` identically when PyTorch
    is not installed in the active Python environment.
    """

    def __init__(self, checkpoint_path: Union[str, Path]):
        self.sd = load_cgs_state_dict_np(checkpoint_path)
        self.w_dim = int(self.sd["w_avg"].shape[0])
        self.z_dim = int(self.sd["map_fc1.weight"].shape[1])
        self.base_ch = int(self.sd["const_input"].shape[1]) // 2
        self.c_root = max(32, self.base_ch * 2)
        self.c_mid = max(24, self.base_ch)
        self.c_pyr = max(16, (self.base_ch * 3) // 4)
        self.img_res = int(self.sd["scaffold_xyz"].shape[-1])
        extra_indices = {
            int(k.split(".")[1])
            for k in self.sd.keys()
            if k.startswith("map_extra.") and k.endswith(".weight")
        }
        self.map_depth = 3 + len(extra_indices)
        # Auto-detect whether this checkpoint was trained with pose + 4D expression conditioning
        self.has_expr_cond = (
            "expr_embed.weight" in self.sd
            and float(np.abs(self.sd["expr_embed.weight"]).sum()) > 1e-4
        )
        self.has_pose_cond = self.has_expr_cond and ("pose_embed.weight" in self.sd)
        # Canonical frontal pose (I, tz=-70.0) flattened to (1, 12) and neutral 4D expr (1, 4)
        p_can = np.eye(4, dtype=np.float32)
        p_can[2, 3] = -70.0
        self._canonical_pose_12 = p_can[:3, :4].reshape(1, 12)
        self._canonical_expr_4 = np.zeros((1, 4), dtype=np.float32)

        z_zero = np.zeros((1, self.z_dim), dtype=np.float32)
        self.mean_out = self._forward(z_zero, truncation_psi=0.0)

    def _eq_linear(self, x: np.ndarray, prefix: str) -> np.ndarray:
        w = self.sd[f"{prefix}.weight"]
        b = self.sd[f"{prefix}.bias"]
        scale = 1.0 / math.sqrt(w.shape[1])
        return x @ (w * scale).T + b[None, :]

    @staticmethod
    def _leaky_relu(x: np.ndarray, slope: float = 0.2) -> np.ndarray:
        return np.where(x >= 0.0, x, x * slope)

    def _adain_block(self, x: np.ndarray, w: np.ndarray, name: str) -> np.ndarray:
        x = _upsample_2x_bilinear_np(x)
        aa = self.sd[f"{name}.aa_3x3"][0, 0]
        x = _depthwise_smooth_np(x, aa, pad_mode="constant")
        x = _conv2d_3x3_replicate_np(x, self.sd[f"{name}.conv.weight"], self.sd[f"{name}.conv.bias"])

        ch_ms = np.mean(x * x, axis=(2, 3), keepdims=True)
        lay_ms = np.mean(ch_ms, axis=1, keepdims=True)
        x = x * (1.0 / np.sqrt(0.70 * ch_ms + 0.30 * lay_ms + 1e-4))

        style_ab = self._eq_linear(w, f"{name}.style")[:, :, None, None]
        gamma, beta = np.split(style_ab, 2, axis=1)
        x = x * (1.0 + 0.45 * np.tanh(gamma)) + 0.35 * np.tanh(beta)

        #Deterministic const spatial noise matching seed (1337 + H * 31)
        h_n, w_n = x.shape[2], x.shape[3]
        rng = np.random.default_rng(1337 + h_n * 31)
        noise = rng.standard_normal((1, 1, h_n, w_n)).astype(np.float32)
        n_scale = np.clip(self.sd[f"{name}.noise_scale"], -0.02, 0.02)
        x = x + noise * n_scale
        return self._leaky_relu(x, 0.2)

    def _mapping(self, z: np.ndarray, truncation_psi: float = 0.7) -> np.ndarray:
        h = self._leaky_relu(self._eq_linear(z, "map_fc1"), 0.2)
        if self.map_depth >= 3:
            h = self._leaky_relu(self._eq_linear(h, "map_fc2"), 0.2)
        for idx in range(max(0, self.map_depth - 3)):
            h = h + 0.35 * self._leaky_relu(self._eq_linear(h, f"map_extra.{idx}"), 0.2)
        if self.w_dim <= z.shape[1]:
            z_skip = z[:, : self.w_dim]
        else:
            reps = (self.w_dim + z.shape[1] - 1) // z.shape[1]
            z_skip = np.tile(z, (1, reps))[:, : self.w_dim]
        w = z_skip + 0.45 * np.tanh(self._eq_linear(h, "map_fc3"))
        if self.has_pose_cond:
            p_in = np.repeat(self._canonical_pose_12, w.shape[0], axis=0)
            w = w + 0.25 * np.tanh(self._eq_linear(p_in, "pose_embed"))
        if self.has_expr_cond:
            e_in = np.repeat(self._canonical_expr_4, w.shape[0], axis=0)
            w = w + 0.28 * np.tanh(self._eq_linear(e_in, "expr_embed"))
        if truncation_psi < 1.0:
            w_avg = self.sd["w_avg"][None, :]
            w = w_avg + float(truncation_psi) * (w - w_avg)
        return w.astype(np.float32)

    def _forward(self, z: np.ndarray, truncation_psi: float = 0.7) -> Dict[str, np.ndarray]:
        w = self._mapping(z, truncation_psi=truncation_psi)
        return self.forward_w(w)

    def forward_w(self, w: np.ndarray) -> Dict[str, np.ndarray]:
        B = w.shape[0]
        spatial_root = self._eq_linear(w, "z_to_spatial").reshape(B, self.c_root, 8, 8)
        x_raw = self.sd["const_input"] + 0.75 * np.tanh(spatial_root)
        x_sym = 0.5 * (x_raw + x_raw[:, :, :, ::-1])
        x = 0.75 * x_sym + 0.25 * x_raw

        x16_raw = self._adain_block(x, w, "block16")
        x16_sym = 0.5 * (x16_raw + x16_raw[:, :, :, ::-1])
        x16 = 0.60 * x16_sym + 0.40 * x16_raw
        x32 = self._adain_block(x16, w, "block32")
        x32_skip = _upsample_2x_bilinear_np(x32[:, : self.c_pyr])
        x64 = 0.35 * x32_skip + 0.65 * self._adain_block(x32, w, "block64")

        feat = x64
        raw = _conv2d_3x3_replicate_np(x64, self.sd["gaussian_head.weight"], self.sd["gaussian_head.bias"])

        a128 = float(self.sd["alpha_128"])
        if self.img_res >= 128 and a128 > 0.0:
            x64_up = _upsample_2x_bilinear_np(x64)
            b128 = self._adain_block(x64, w, "block128")
            x128_res = b128 - b128.mean(axis=(2, 3), keepdims=True)
            feat = (1.0 - 0.35 * a128) * x64_up + (0.35 * a128) * b128
            raw_up = _upsample_2x_bilinear_np(raw)
            res_128 = _conv2d_3x3_replicate_np(b128, self.sd["to_gauss_128.weight"], self.sd["to_gauss_128.bias"]) + (
                0.25 * _conv2d_3x3_replicate_np(x128_res, self.sd["gaussian_head.weight"], self.sd["gaussian_head.bias"])
            )
            raw = raw_up + a128 * res_128

        a256 = float(self.sd["alpha_256"])
        if self.img_res >= 256 and a256 > 0.0:
            x128_up = _upsample_2x_bilinear_np(feat)
            b256 = self._adain_block(feat, w, "block256")
            b256_hp = b256 - b256.mean(axis=(2, 3), keepdims=True)
            feat = (1.0 - 0.30 * a256) * x128_up + (0.30 * a256) * b256
            raw_up = _upsample_2x_bilinear_np(raw)
            res_256 = _conv2d_3x3_replicate_np(b256, self.sd["to_gauss_256.weight"], self.sd["to_gauss_256.bias"]) + (
                0.20 * _conv2d_3x3_replicate_np(b256_hp, self.sd["gaussian_head.weight"], self.sd["gaussian_head.bias"])
            )
            raw = raw_up + a256 * res_256

        while raw.shape[-1] < self.img_res:
            raw = _upsample_2x_bilinear_np(raw)

        k3 = self.sd["smooth_3x3"][0, 0]
        k5 = self.sd["smooth_5x5"][0, 0]

        base_op_logit = self.sd["base_opacity_logit"]
        rim_gate = np.clip((4.0 - base_op_logit) / 2.5, 0.0, 1.0)
        op_delta = 4.5 * np.tanh(raw[:, 6:7] * 0.50) * rim_gate
        opacity_raw = 1.0 / (1.0 + np.exp(-np.clip(base_op_logit + op_delta, -30.0, 30.0)))
        opacity = _depthwise_smooth_np(opacity_raw, k3)

        rgb_logits = self.sd["init_rgb_logit"] + 2.4 * np.tanh(raw[:, 0:3] * 0.45)
        rgb_raw = (1.0 / (1.0 + np.exp(-np.clip(rgb_logits, -30.0, 30.0)))) * 0.94 + 0.02
        rgb_smooth = _depthwise_smooth_np(rgb_raw, k3)
        rgb_unmasked = 0.85 * rgb_raw + 0.15 * rgb_smooth

        fg_inner = (opacity > 0.35).astype(np.float32)
        fg_mean_col = (rgb_unmasked * fg_inner).sum(axis=(2, 3), keepdims=True) / np.maximum(
            fg_inner.sum(axis=(2, 3), keepdims=True), 1.0
        )
        op_feather = np.clip(opacity * 2.5, 0.0, 1.0)
        rgb = rgb_unmasked * op_feather + fg_mean_col * (1.0 - op_feather)

        raw_z = raw[:, 3:4]
        p8_z = _avg_pool2d_np(raw_z, 8)
        p16_z = _avg_pool2d_np(raw_z, 16)
        p32_z = _avg_pool2d_np(raw_z, 32)
        p64_z = _avg_pool2d_np(raw_z, 64)

        p8_up16_z = _upsample_2x_bilinear_np(p8_z)
        p16_up32_z = _upsample_2x_bilinear_np(p16_z)
        p32_up64_z = _upsample_2x_bilinear_np(p32_z)

        g8_z = 0.160 * np.tanh(p8_z * 0.35)
        g16_z_raw = _upsample_2x_bilinear_np(g8_z) + 0.065 * np.tanh((p16_z - p8_up16_z) * 0.35)
        g16_z_sym = 0.5 * (g16_z_raw + g16_z_raw[:, :, :, ::-1])
        g16_z = 0.80 * g16_z_sym + 0.20 * g16_z_raw

        g32_z = _upsample_2x_bilinear_np(g16_z) + 0.018 * np.tanh((p32_z - p16_up32_z) * 0.35)
        g64_z = _upsample_2x_bilinear_np(g32_z) + 0.007 * np.tanh((p64_z - p32_up64_z) * 0.35)

        smooth_z = _depthwise_smooth_np(g64_z, k5)
        while smooth_z.shape[-1] < self.img_res:
            smooth_z = _upsample_2x_bilinear_np(smooth_z)
            smooth_z = _depthwise_smooth_np(smooth_z, k5)
        z_delta_raw = _depthwise_smooth_np(smooth_z, k3)

        fg_z_mean = (z_delta_raw * fg_inner).sum(axis=(2, 3), keepdims=True) / np.maximum(
            fg_inner.sum(axis=(2, 3), keepdims=True), 1.0
        )
        z_centered = z_delta_raw - fg_z_mean
        zeros_uv = np.zeros((B, 2, self.img_res, self.img_res), dtype=np.float32)
        xyz_delta = np.concatenate([zeros_uv, z_centered], axis=1)
        mu_xyz = self.sd["scaffold_xyz"] + xyz_delta

        raw_h_fine = raw[:, 4:5]
        low_h_fine = _avg_pool2d_np(raw_h_fine, 16)
        while low_h_fine.shape[-1] < self.img_res:
            low_h_fine = _upsample_2x_bilinear_np(low_h_fine)
        z_fine_pot = _depthwise_smooth_np(raw_h_fine - low_h_fine, k3)
        dzf_du = np.pad(z_fine_pot[:, :, :, 2:] - z_fine_pot[:, :, :, :-2], ((0, 0), (0, 0), (0, 0), (1, 1)), mode="edge")
        dzf_dv = np.pad(z_fine_pot[:, :, 2:, :] - z_fine_pot[:, :, :-2, :], ((0, 0), (0, 0), (1, 1), (0, 0)), mode="edge")
        curl_free_grad = np.concatenate([-dzf_du, dzf_dv], axis=1)

        raw_n_uv = raw[:, 4:6]
        low_n_uv = _avg_pool2d_np(raw_n_uv, 16)
        while low_n_uv.shape[-1] < self.img_res:
            low_n_uv = _upsample_2x_bilinear_np(low_n_uv)
        hp_n_uv = _depthwise_smooth_np(raw_n_uv - low_n_uv, k3)
        detail_normal_delta = 0.26 * np.tanh(0.65 * curl_free_grad + 0.35 * hp_n_uv) * op_feather

        raw_spec_ch = raw[:, 7:8]
        specular_raw = (0.012 + 0.010 * np.tanh(raw_spec_ch * 0.40)) * op_feather
        specular_uv = _depthwise_smooth_np(specular_raw, k3)
        roughness_uv = np.clip(0.88 - 16.0 * specular_uv, 0.22, 0.90)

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

    def generate(
        self,
        seed: Optional[int] = None,
        z: Optional[np.ndarray] = None,
        truncation_psi: float = 0.7,
        w_neutralizer: Optional[Any] = None,
        neutralize_strength: float = 0.85,
    ) -> Dict[str, np.ndarray]:
        if z is None:
            fixed_16 = self.sd.get("__z_rand_fixed_16__")
            preset_map = {11: 0, 23: 1, 42: 2, 77: 3, 101: 4, 128: 5, 202: 6, 256: 7, 314: 8, 512: 9}
            if fixed_16 is not None and seed in preset_map:
                z = fixed_16[preset_map[int(seed)] : preset_map[int(seed)] + 1].copy()
            else:
                rng = np.random.default_rng(int(seed) if seed is not None else None)
                z = rng.standard_normal((1, self.z_dim)).astype(np.float32)
                z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6) * math.sqrt(float(self.z_dim))
        else:
            z = np.asarray(z, dtype=np.float32)
            if z.ndim == 1:
                z = z[None, :]
        w = self._mapping(z, truncation_psi=truncation_psi)
        if w_neutralizer is not None and truncation_psi > 0.01:
            w = w_neutralizer.neutralize_w(w, strength=neutralize_strength)
        out = self.forward_w(w)
        out["delta_mu_xyz"] = out["mu_xyz"] - self.mean_out["mu_xyz"]
        return out


# ==============================================================================
# 3. UNIFIED SOMAHeadAPI (TORCH OR NUMPY BACKEND) & MAKEHUMAN EYES
# ==============================================================================

EYE_COLOR_PRESETS: List[Tuple[str, Tuple[float, float, float]]] = [
    ("Brown (Native)", (1.00, 1.00, 1.00)),
    ("Dark Brown", (0.28, 0.16, 0.10)),
    ("Blue", (0.26, 0.40, 0.56)),
    ("Green", (0.28, 0.42, 0.28)),
    ("Hazel", (0.44, 0.37, 0.20)),
    ("Amber", (0.56, 0.34, 0.14)),
    ("Steel Gray", (0.38, 0.43, 0.48)),
]

PRESET_FACE_SEEDS: List[Tuple[int, float, str]] = [
    (0, 0.0, "Canonical Mean"),
    (11, 0.7, "Seed 11"),
    (23, 0.7, "Seed 23"),
    (42, 0.7, "Seed 42"),
    (77, 0.7, "Seed 77"),
    (101, 0.7, "Seed 101"),
    (128, 0.7, "Seed 128"),
    (202, 0.7, "Seed 202"),
    (256, 0.7, "Seed 256"),
    (314, 0.7, "Seed 314"),
    (512, 0.7, "Seed 512"),
]


class UnifiedSOMAHeadAPI:
    """
    SOMA-X Head Shaping & PBR Texture Baking API backed by CGS-GAN.
    Uses PyTorch (`almaGAN/cgs_inference.py`) when available, or falls back to
    `NumpyCGSFaceModel` transparently.
    """

    def __init__(
        self,
        soma_npz_path: Union[str, Path],
        cgs_ckpt_path: Union[str, Path],
        reg_cache_path: Union[str, Path],
        tex_res: int = 2048,
    ):
        self.tex_res = int(tex_res)
        self.use_torch = HAS_TORCH

        if self.use_torch:
            import sys
            alma_dir = str(Path(cgs_ckpt_path).resolve().parent.parent)
            if alma_dir not in sys.path:
                sys.path.insert(0, alma_dir)
            from almagan.inference import CGSFaceModel  # type: ignore
            self.cgs_torch = CGSFaceModel(checkpoint_path=str(cgs_ckpt_path))
            self.cgs_np = None
            mean_out_raw = self.cgs_torch.mean_out
            self.mean_out = {k: v.detach().cpu().numpy() for k, v in mean_out_raw.items()}
            self.w_avg = self.cgs_torch.G.w_avg.detach().cpu().numpy()
            self.w_dim = self.cgs_torch.w_dim
            self.z_dim = self.cgs_torch.z_dim
        else:
            self.cgs_torch = None
            self.cgs_np = NumpyCGSFaceModel(checkpoint_path=cgs_ckpt_path)
            self.mean_out = self.cgs_np.mean_out
            self.w_avg = self.cgs_np.sd["w_avg"]
            self.w_dim = self.cgs_np.w_dim
            self.z_dim = self.cgs_np.z_dim

        soma = np.load(str(soma_npz_path), allow_pickle=True)
        self.soma_mean = soma["mean"].astype(np.float32)  # (18056, 3) in cm
        self.shapedirs = soma["shapedirs"].astype(np.float32).reshape(-1, len(self.soma_mean), 3)  # (128, 18056, 3)
        self.eigenvalues = soma["eigenvalues"].astype(np.float32)
        self.triangles = soma["triangles"].astype(np.int32)  # (36108, 3)

        self.uv_coords = soma["uv_coord_st"].astype(np.float32)
        fvi_quad = soma["face_vert_indices"].astype(np.int32).reshape(-1, 4)
        uv_quad = soma["uv_indices_st"].astype(np.int32).reshape(-1, 4)
        tris_paired = self.triangles.reshape(-1, 2, 3)
        tri_uv_paired = np.zeros_like(tris_paired)
        for k in range(2):
            for c in range(3):
                v_target = tris_paired[:, k, c : c + 1]
                match_idx = np.argmax(fvi_quad == v_target, axis=1)
                tri_uv_paired[:, k, c] = uv_quad[np.arange(len(fvi_quad)), match_idx]
        self.tri_uv_indices = tri_uv_paired.reshape(-1, 3)

        self.segment_head = soma["segment_head"].astype(np.int32)
        self.segment_eye_bags = set(soma["segment_eye_bags"].astype(np.int32).tolist())
        self.segment_mouth_bag = set(soma["segment_mouth_bag"].astype(np.int32).tolist())
        self.eye_bag_indices = np.array(sorted(self.segment_eye_bags), dtype=np.int32)
        self.left_eye_bag_indices = self.eye_bag_indices[self.soma_mean[self.eye_bag_indices, 0] > 0.0]
        self.right_eye_bag_indices = self.eye_bag_indices[self.soma_mean[self.eye_bag_indices, 0] < 0.0]

        head_vert_mask = self.soma_mean[:, 1] > 140.0
        self.head_tri_mask = np.all(head_vert_mask[self.triangles], axis=1)
        self.head_triangles = self.triangles[self.head_tri_mask]
        self.head_tri_uv_indices = self.tri_uv_indices[self.head_tri_mask]

        import sys
        alma_dir = str(Path(cgs_ckpt_path).resolve().parent.parent)
        if alma_dir not in sys.path:
            sys.path.insert(0, alma_dir)
        from almagan.alignment import (
            DenseFaceLandmarkDetector,
            WLatentNeutralizer,
            close_open_mouth_in_cgs_rgb,
            compute_dense_flow_to_mean_grid,
            extract_cgs_13_anchors,
            extract_soma_13_anchors,
            fit_similarity_2d,
            solve_dense_tps_grid,
            solve_static_soma_to_mean_tps,
        )
        from almagan.superres import FaceSuperResolver

        self._solve_dense_tps_grid = solve_dense_tps_grid
        self._compute_dense_flow_to_mean_grid = compute_dense_flow_to_mean_grid
        self._fit_similarity_2d = fit_similarity_2d
        self._extract_soma_13_anchors = extract_soma_13_anchors
        self._extract_cgs_13_anchors = extract_cgs_13_anchors
        self._solve_static_soma_to_mean_tps = solve_static_soma_to_mean_tps
        self._close_open_mouth_in_cgs_rgb = close_open_mouth_in_cgs_rgb

        self.landmark_detector = DenseFaceLandmarkDetector()
        self.mean_analysis = self.landmark_detector.analyze(self.mean_out)
        self.mean_cgs_landmarks = self.mean_analysis["landmarks_4"]
        self.mean_contour_pts = self._detect_contour_anchors(self.mean_out, self.mean_cgs_landmarks)

        resolved_reg_path = _resolve_reg_cache_path(
            Path(reg_cache_path).with_name(f"{Path(reg_cache_path).stem}_{Path(cgs_ckpt_path).stem}.npz"),
            self.tex_res,
        )
        reg = None
        if resolved_reg_path.is_file():
            cand_reg = np.load(str(resolved_reg_path))
            if (
                "tex_res" in cand_reg
                and int(cand_reg["tex_res"]) == self.tex_res
                and "reg_version" in cand_reg
                and int(cand_reg["reg_version"]) == 8
                and "has_dense_mean" in cand_reg
                and bool(cand_reg["has_dense_mean"]) == bool(self.mean_analysis["has_dense"])
            ):
                reg = cand_reg
        if reg is None:
            reg = self._build_and_save_registration(resolved_reg_path)

        self.scale_x = float(reg["scale_x"])
        self.scale_y = float(reg["scale_y"])
        self.scale_xy = 0.5 * (self.scale_x + self.scale_y)
        self.vert_cgs_grid = reg["vert_cgs_grid"].astype(np.float32)  # (1, 1, N, 2)
        self.vert_blend_w = reg["vert_blend_w"].astype(np.float32)    # (N, 1)
        self.uv_cgs_grid = reg["uv_cgs_grid"].astype(np.float32)      # (1, H, W, 2)
        self.uv_blend_w = reg["uv_blend_w"].astype(np.float32)        # (1, 1, H, W)
        self.uv_valid_mask = reg["uv_valid_mask"].astype(bool)        # (H, W)
        self.uv_eye_mask = reg["uv_eye_mask"].astype(np.float32)      # (1, 1, H, W)
        self.uv_mouth_mask = reg["uv_mouth_mask"].astype(np.float32)  # (1, 1, H, W)
        self.uv_nostril_mask = reg["uv_nostril_mask"].astype(np.float32)        # (1, 1, H, W)
        self.uv_nose_front_mask = reg["uv_nose_front_mask"].astype(np.float32)  # (1, 1, H, W)

        # Precompute 512x512 working-res registration maps for fast QC & low-frequency mask/extrapolation ops
        if self.tex_res > 512:
            gx512 = _resize_arr_np(self.uv_cgs_grid[0, :, :, 0], 512, 512, bicubic=False)
            gy512 = _resize_arr_np(self.uv_cgs_grid[0, :, :, 1], 512, 512, bicubic=False)
            self._uv_cgs_grid_512 = np.stack([gx512, gy512], axis=-1)[None, :, :, :].astype(np.float32)
            self._uv_blend_w_512 = _resize_arr_np(self.uv_blend_w[0, 0], 512, 512)[None, None, :, :]
            self._uv_eye_mask_512 = _resize_arr_np(self.uv_eye_mask[0, 0], 512, 512)[None, None, :, :]
            self._uv_mouth_mask_512 = _resize_arr_np(self.uv_mouth_mask[0, 0], 512, 512)[None, None, :, :]
        else:
            self._uv_cgs_grid_512 = self.uv_cgs_grid
            self._uv_blend_w_512 = self.uv_blend_w
            self._uv_eye_mask_512 = self.uv_eye_mask
            self._uv_mouth_mask_512 = self.uv_mouth_mask

        stencil_rep = 4 if self.tex_res >= 2048 else 3
        self._head_stencils = _load_tiled_head_skin_stencils(tex_res=self.tex_res, tile_repeat=stencil_rep)

        reg_dir = Path(reg_cache_path).resolve().parent
        neut_path = reg_dir / "soma_cgs_w_neutralizer.npz"
        self.w_neutralizer = WLatentNeutralizer.load(neut_path)
        self.face_sr = FaceSuperResolver(search_dirs=(str(reg_dir),), target_cgs_res=1024)

    def _build_and_save_registration(self, reg_cache_path: Path) -> np.lib.npyio.NpzFile:
        """Builds & caches the SOMA UDIM-0 <-> CGS-GAN registration at `self.tex_res`."""
        mean_v = self.soma_mean
        cand = np.where((mean_v[:, 1] > 148.0) & (np.abs(mean_v[:, 0]) < 1.5))[0]
        nose_soma = mean_v[cand[np.argmax(mean_v[cand, 2])]]

        eb_v = mean_v[list(self.segment_eye_bags)]
        eye_l_soma = eb_v[eb_v[:, 0] > 0].mean(axis=0)
        eye_r_soma = eb_v[eb_v[:, 0] < 0].mean(axis=0)

        mb_v = mean_v[list(self.segment_mouth_bag)]
        mouth_soma = mb_v[mb_v[:, 2] > 10.0].mean(axis=0)

        mu_mean = self.mean_out["mu_xyz"][0]
        op_mean = self.mean_out["opacity"][0, 0]
        rgb_mean = self.mean_out["rgb"][0].transpose(1, 2, 0)
        lum_mean = rgb_mean.mean(axis=2)
        u_grid, v_grid, z_grid = mu_mean[0], mu_mean[1], mu_mean[2]

        fg = op_mean > 0.5
        c_mask = fg & (np.abs(u_grid) < 0.15)
        r_n, c_n = np.unravel_index(np.argmax(np.where(c_mask, z_grid, -1e9)), z_grid.shape)
        nose_cgs = np.array([u_grid[r_n, c_n], v_grid[r_n, c_n]], dtype=np.float32)

        def find_dark_center(mask: np.ndarray, pct: float) -> np.ndarray:
            thresh = np.percentile(lum_mean[mask], pct)
            dark = mask & (lum_mean <= thresh)
            return np.array([u_grid[dark].mean(), v_grid[dark].mean()], dtype=np.float32)

        eye_r_cgs = find_dark_center((v_grid > -0.45) & (v_grid < -0.05) & (u_grid > -0.50) & (u_grid < -0.12), 5.0)
        eye_l_cgs = find_dark_center((v_grid > -0.45) & (v_grid < -0.05) & (u_grid > 0.12) & (u_grid < 0.50), 5.0)
        mouth_cgs = find_dark_center((v_grid > 0.15) & (v_grid < 0.50) & (np.abs(u_grid) < 0.22), 8.0)

        soma_pts = np.stack([eye_l_soma[:2], eye_r_soma[:2], nose_soma[:2], mouth_soma[:2]], axis=0)
        cgs_pts = np.stack([eye_l_cgs, eye_r_cgs, nose_cgs, mouth_cgs], axis=0)
        scale_x, tx = [float(x) for x in np.linalg.lstsq(np.stack([soma_pts[:, 0], np.ones(4, dtype=np.float32)], axis=1), cgs_pts[:, 0], rcond=None)[0]]
        scale_y, ty = [float(x) for x in np.linalg.lstsq(np.stack([-soma_pts[:, 1], np.ones(4, dtype=np.float32)], axis=1), cgs_pts[:, 1], rcond=None)[0]]

        # Static 13-point 3D-to-2D eyelid/nose/lip-rim TPS correction eliminating baseline eye/mouth offset
        soma_13_xy = self._extract_soma_13_anchors(
            mean_v, self.triangles, self.segment_eye_bags, self.segment_mouth_bag
        )
        soma_13_cgs = np.stack(
            [scale_x * soma_13_xy[:, 0] + tx, -scale_y * soma_13_xy[:, 1] + ty], axis=-1
        ).astype(np.float32)
        mean_13_cgs = self._extract_cgs_13_anchors(self.mean_analysis, self.mean_contour_pts)
        static_disp_grid, _ = self._solve_static_soma_to_mean_tps(soma_13_cgs, mean_13_cgs, grid_res=64)

        op_cgs_b1hw = op_mean[None, None, :, :].astype(np.float32)
        vert_cgs_lin = np.stack([scale_x * mean_v[:, 0] + tx, -scale_y * mean_v[:, 1] + ty], axis=-1).astype(np.float32)[None, None, :, :]
        vert_disp = _grid_sample_np(static_disp_grid, vert_cgs_lin, padding_mode="border").transpose(0, 2, 3, 1)
        vert_cgs_grid_np = (vert_cgs_lin + vert_disp).astype(np.float32)
        op_vert = _grid_sample_np(op_cgs_b1hw, vert_cgs_grid_np, padding_mode="zeros").reshape(-1)

        z_gate = np.clip((mean_v[:, 2] - 2.5) / 4.5, 0.0, 1.0)
        y_gate = np.clip((mean_v[:, 1] - 143.0) / 2.5, 0.0, 1.0)
        op_gate = np.clip((op_vert - 0.15) / 0.65, 0.0, 1.0)
        vert_blend = (z_gate * y_gate * op_gate).astype(np.float32)
        for _ in range(4):
            nb_sum = np.zeros_like(vert_blend)
            nb_cnt = np.zeros_like(vert_blend)
            for a, b_i in [(0, 1), (1, 2), (2, 0)]:
                np.add.at(nb_sum, self.triangles[:, a], vert_blend[self.triangles[:, b_i]])
                np.add.at(nb_cnt, self.triangles[:, a], 1.0)
                np.add.at(nb_sum, self.triangles[:, b_i], vert_blend[self.triangles[:, a]])
                np.add.at(nb_cnt, self.triangles[:, b_i], 1.0)
            vert_blend = 0.5 * vert_blend + 0.5 * (nb_sum / np.maximum(nb_cnt, 1.0))
        for vi in self.segment_eye_bags | self.segment_mouth_bag:
            vert_blend[vi] = 0.0
        vert_blend_w_np = vert_blend[:, None]

        pos_map, uv_valid = _rasterize_soma_uv_tile0_np(
            mean_v, self.uv_coords, self.triangles, self.tri_uv_indices, tex_res=self.tex_res
        )
        uv_cgs_lin = np.stack(
            [scale_x * pos_map[:, :, 0] + tx, -scale_y * pos_map[:, :, 1] + ty], axis=-1
        ).astype(np.float32)[None, :, :, :]
        uv_disp = _grid_sample_np(static_disp_grid, uv_cgs_lin, padding_mode="border").transpose(0, 2, 3, 1)
        uv_cgs_grid_np = (uv_cgs_lin + uv_disp).astype(np.float32)
        op_uv = _grid_sample_np(op_cgs_b1hw, uv_cgs_grid_np, padding_mode="zeros")[0, 0]

        z_uv_gate = np.clip((pos_map[:, :, 2] - 2.0) / 4.5, 0.0, 1.0)
        y_uv_gate = np.clip((pos_map[:, :, 1] - 143.0) / 2.5, 0.0, 1.0)
        op_uv_gate = np.clip((op_uv - 0.15) / 0.65, 0.0, 1.0)
        uv_blend_raw = (z_uv_gate * y_uv_gate * op_uv_gate * uv_valid.astype(np.float32)).astype(np.float32)

        # Compute smooth blend blur at 512 working res and upsample to tex_res for exact scale-invariance & speed
        if self.tex_res > 512:
            uv_blend_512 = _gaussian_blur_np(_resize_arr_np(uv_blend_raw, 512, 512), (15, 15), 4.0)
            uv_blend_np = _resize_arr_np(uv_blend_512, self.tex_res, self.tex_res)[None, None, :, :]
        else:
            uv_blend_np = _gaussian_blur_np(uv_blend_raw, (15, 15), 4.0)[None, None, :, :]

        eye_raw = _rasterize_segment_uv_mask_np(
            self.uv_coords, self.triangles, self.tri_uv_indices, self.segment_eye_bags, tex_res=self.tex_res
        ).astype(np.float32)
        mouth_raw = _rasterize_segment_uv_mask_np(
            self.uv_coords, self.triangles, self.tri_uv_indices, self.segment_mouth_bag, tex_res=self.tex_res
        ).astype(np.float32)
        # Tight inner-cavity eye/mouth masks (no aggressive outward blur that erodes lashes/lip borders)
        if self.tex_res > 512:
            e512 = _gaussian_blur_np(_resize_arr_np(eye_raw, 512, 512), (3, 3), 0.7)
            m512 = _gaussian_blur_np(_resize_arr_np(mouth_raw, 512, 512), (3, 3), 0.7)
            eye_mask_np = _resize_arr_np(e512, self.tex_res, self.tex_res)[None, None, :, :]
            mouth_mask_np = _resize_arr_np(m512, self.tex_res, self.tex_res)[None, None, :, :]
        else:
            eye_mask_np = _gaussian_blur_np(eye_raw, (3, 3), 0.7)[None, None, :, :]
            mouth_mask_np = _gaussian_blur_np(mouth_raw, (3, 3), 0.7)[None, None, :, :]

        # 3D-normal-gated nostril cavity & front-nose-tip UV masks so 2D painted nostrils never
        # stamp onto SOMA-X's front-facing nose tip (preventing doubled nostrils).
        e1 = mean_v[self.triangles[:, 1]] - mean_v[self.triangles[:, 0]]
        e2 = mean_v[self.triangles[:, 2]] - mean_v[self.triangles[:, 0]]
        fn = np.cross(e1, e2)
        vn = np.zeros_like(mean_v, dtype=np.float32)
        for k in range(3):
            np.add.at(vn, self.triangles[:, k], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

        in_nose_box = (
            (np.abs(mean_v[:, 0]) < 1.72)
            & (mean_v[:, 1] > 153.05)
            & (mean_v[:, 1] < 154.50)
            & (mean_v[:, 2] > 11.80)
        )
        nostril_cav_set = set(
            int(i) for i in np.where(
                in_nose_box
                & (np.abs(mean_v[:, 0]) > 0.22)
                & (np.abs(mean_v[:, 0]) < 1.05)
                & (vn[:, 1] < -0.35)
                & (vn[:, 2] < 0.02)
            )[0]
        )
        nose_front_set = set(
            int(i) for i in np.where(
                in_nose_box
                & (mean_v[:, 2] > 12.40)
                & (vn[:, 1] > -0.55)
                & (vn[:, 2] > 0.22)
            )[0]
        )
        nostril_raw = _rasterize_segment_uv_mask_np(
            self.uv_coords, self.triangles, self.tri_uv_indices, nostril_cav_set, tex_res=self.tex_res
        ).astype(np.float32)
        nose_front_raw = _rasterize_segment_uv_mask_np(
            self.uv_coords, self.triangles, self.tri_uv_indices, nose_front_set, tex_res=self.tex_res
        ).astype(np.float32)
        if self.tex_res > 512:
            nc512 = _gaussian_blur_np(_resize_arr_np(nostril_raw, 512, 512), (5, 5), 1.1)
            nf512 = _gaussian_blur_np(_resize_arr_np(nose_front_raw, 512, 512), (7, 7), 1.8)
            nostril_mask_np = np.clip(_resize_arr_np(nc512, self.tex_res, self.tex_res), 0.0, 1.0)[None, None, :, :]
            nose_front_mask_np = np.clip(_resize_arr_np(nf512, self.tex_res, self.tex_res), 0.0, 1.0)[None, None, :, :]
        else:
            nostril_mask_np = np.clip(_gaussian_blur_np(nostril_raw, (5, 5), 1.1), 0.0, 1.0)[None, None, :, :]
            nose_front_mask_np = np.clip(_gaussian_blur_np(nose_front_raw, (7, 7), 1.8), 0.0, 1.0)[None, None, :, :]

        reg_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(reg_cache_path),
            reg_version=np.int32(8),
            has_dense_mean=np.bool_(self.mean_analysis["has_dense"]),
            tex_res=np.int32(self.tex_res),
            scale_x=np.float32(scale_x),
            scale_y=np.float32(scale_y),
            vert_cgs_grid=vert_cgs_grid_np,
            vert_blend_w=vert_blend_w_np,
            uv_cgs_grid=uv_cgs_grid_np,
            uv_blend_w=uv_blend_np.astype(np.float32),
            uv_valid_mask=uv_valid,
            uv_eye_mask=eye_mask_np.astype(np.float32),
            uv_mouth_mask=mouth_mask_np.astype(np.float32),
            uv_nostril_mask=nostril_mask_np.astype(np.float32),
            uv_nose_front_mask=nose_front_mask_np.astype(np.float32),
        )
        return np.load(str(reg_cache_path))

    def _generate_cgs(
        self,
        seed: Optional[int] = None,
        z: Optional[np.ndarray] = None,
        truncation_psi: float = 0.7,
        neutralize_w: bool = True,
        neutralize_strength: float = 0.85,
    ) -> Dict[str, np.ndarray]:
        # Skip legacy unconditional w_neutralizer when the checkpoint has native pose+expr conditioning
        is_native_cond = (
            (self.use_torch and self.cgs_torch is not None and bool(getattr(self.cgs_torch, "expr_cond", False)))
            or (self.cgs_np is not None and bool(getattr(self.cgs_np, "has_expr_cond", False)))
        )
        neut = None if is_native_cond else (self.w_neutralizer if (neutralize_w and float(neutralize_strength) > 0.0) else None)
        if self.use_torch and self.cgs_torch is not None:
            if z is None:
                rng = torch.Generator(device=self.cgs_torch.device)
                if seed is not None:
                    rng.manual_seed(int(seed))
                z_t = torch.randn((1, self.cgs_torch.z_dim), generator=rng, device=self.cgs_torch.device, dtype=torch.float32)
            else:
                z_t = torch.from_numpy(np.asarray(z, dtype=np.float32)).to(self.cgs_torch.device)
                if z_t.ndim == 1:
                    z_t = z_t.unsqueeze(0)
            with torch.no_grad():
                B = z_t.shape[0]
                p_gate = 1.0 if bool(getattr(self.cgs_torch, "pose_cond", False)) else 0.0
                e_gate = 1.0 if bool(getattr(self.cgs_torch, "expr_cond", False)) else 0.0
                w_t = self.cgs_torch.G.mapping(
                    z_t,
                    pose_matrix=self.cgs_torch.canonical_pose.expand(B, -1, -1),
                    pose_cond_gate=p_gate,
                    expr_vec=self.cgs_torch.canonical_expr.expand(B, -1),
                    expr_cond_gate=e_gate,
                    truncation_psi=truncation_psi,
                )
                if neut is not None and truncation_psi > 0.01:
                    w_np = neut.neutralize_w(w_t.detach().cpu().numpy(), strength=float(neutralize_strength))
                    w_t = torch.from_numpy(w_np).to(device=w_t.device, dtype=w_t.dtype)
                out_t = self.cgs_torch.G.forward_w(w_t, noise_mode="const")
                out_t["w"] = w_t
                out_t["delta_mu_xyz"] = out_t["mu_xyz"] - self.cgs_torch.mean_out["mu_xyz"]
            return {k: v.detach().cpu().numpy() for k, v in out_t.items()}
        assert self.cgs_np is not None
        return self.cgs_np.generate(
            seed=seed,
            z=z,
            truncation_psi=truncation_psi,
            w_neutralizer=neut,
            neutralize_strength=float(neutralize_strength),
        )

    @staticmethod
    def _detect_cgs_landmarks(cgs_out: Dict[str, np.ndarray]) -> np.ndarray:
        mu = cgs_out["mu_xyz"][0]
        op = cgs_out["opacity"][0, 0]
        rgb = cgs_out["rgb"][0].transpose(1, 2, 0)
        lum = rgb.mean(axis=2)
        u_g, v_g, z_g = mu[0], mu[1], mu[2]

        def dark_center(mask: np.ndarray, pct: float) -> np.ndarray:
            vals = lum[mask]
            if len(vals) == 0:
                return np.array([0.0, 0.0], dtype=np.float32)
            thresh = np.percentile(vals, pct)
            dark = mask & (lum <= thresh)
            return np.array([u_g[dark].mean(), v_g[dark].mean()], dtype=np.float32)

        eye_l = dark_center((v_g > -0.48) & (v_g < -0.02) & (u_g > 0.10) & (u_g < 0.55) & (op > 0.5), 5.0)
        eye_r = dark_center((v_g > -0.48) & (v_g < -0.02) & (u_g > -0.55) & (u_g < -0.10) & (op > 0.5), 5.0)
        mouth = dark_center((v_g > 0.12) & (v_g < 0.52) & (np.abs(u_g) < 0.25) & (op > 0.5), 8.0)

        n_mask = (op > 0.5) & (np.abs(u_g) < 0.20) & (v_g > -0.18) & (v_g < 0.22)
        z_smooth = _gaussian_blur_np(z_g.astype(np.float32), (15, 15), 4.0)
        r_n, c_n = np.unravel_index(np.argmax(np.where(n_mask, z_smooth, -1e9)), z_g.shape)
        nose = np.array([u_g[r_n, c_n], v_g[r_n, c_n]], dtype=np.float32)
        return np.stack([eye_l, eye_r, nose, mouth], axis=0).astype(np.float32)

    @staticmethod
    def _detect_contour_anchors(cgs_out: Dict[str, np.ndarray], landmarks_4: np.ndarray) -> np.ndarray:
        rgb = cgs_out["rgb"][0].transpose(1, 2, 0)
        mu = cgs_out["mu_xyz"][0]
        u_g, v_g = mu[0], mu[1]
        lum = rgb.mean(axis=2)
        redness = rgb[:, :, 0] - 0.5 * (rgb[:, :, 1] + rgb[:, :, 2])
        eye_l, eye_r, _, mouth = landmarks_4

        cheek_roi = (np.abs(u_g) > 0.25) & (np.abs(u_g) < 0.50) & (v_g > 0.0) & (v_g < 0.30)
        base_red = float(np.median(redness[cheek_roi])) if cheek_roi.sum() > 20 else 0.05

        m_roi = (np.abs(u_g - mouth[0]) < 0.22) & (np.abs(v_g - mouth[1]) < 0.11)
        slit_roi = (np.abs(u_g - mouth[0]) < 0.15) & (np.abs(v_g - mouth[1]) < 0.055)
        lip_mask = (m_roi & ((redness - base_red) > 0.045)) | (slit_roi & (lum < 0.24))

        if lip_mask.sum() > 30:
            us_m, vs_m = u_g[lip_mask], v_g[lip_mask]
            u_l_val = float(np.percentile(us_m, 97))
            u_r_val = float(np.percentile(us_m, 3))
            c_l_m = lip_mask & (np.abs(u_g - u_l_val) < 0.04)
            c_r_m = lip_mask & (np.abs(u_g - u_r_val) < 0.04)
            v_l_val = float(np.median(v_g[c_l_m])) if c_l_m.sum() > 3 else float(mouth[1])
            v_r_val = float(np.median(v_g[c_r_m])) if c_r_m.sum() > 3 else float(mouth[1])
            # Keep mouth corners bilaterally level so shadow asymmetry never skews the 3D mouth
            v_corner = 0.5 * (v_l_val + v_r_val)
            mid_u = 0.5 * (u_l_val + u_r_val)
            m_l = np.array([u_l_val, v_corner], dtype=np.float32)
            m_r = np.array([u_r_val, v_corner], dtype=np.float32)
            m_top = np.array([mid_u, float(np.percentile(vs_m, 4))], dtype=np.float32)
            m_bot = np.array([mid_u, float(np.percentile(vs_m, 96))], dtype=np.float32)
        else:
            m_l = mouth + np.array([0.16, 0.0], dtype=np.float32)
            m_r = mouth + np.array([-0.16, 0.0], dtype=np.float32)
            m_top = mouth + np.array([0.0, -0.06], dtype=np.float32)
            m_bot = mouth + np.array([0.0, 0.06], dtype=np.float32)

        def eye_anchors(ec: np.ndarray):
            e_roi = (np.abs(u_g - ec[0]) < 0.14) & (np.abs(v_g - ec[1]) < 0.07)
            e_dark = e_roi & (lum < np.percentile(lum[e_roi], 30) if e_roi.sum() > 20 else True)
            if e_dark.sum() > 15:
                us_e, vs_e = u_g[e_dark], v_g[e_dark]
                return (
                    np.array([np.percentile(us_e, 95), ec[1]], dtype=np.float32),
                    np.array([np.percentile(us_e, 5), ec[1]], dtype=np.float32),
                    np.array([ec[0], np.percentile(vs_e, 5)], dtype=np.float32),
                    np.array([ec[0], np.percentile(vs_e, 95)], dtype=np.float32),
                )
            return (
                ec + np.array([0.10, 0.0], dtype=np.float32),
                ec + np.array([-0.10, 0.0], dtype=np.float32),
                ec + np.array([0.0, -0.04], dtype=np.float32),
                ec + np.array([0.0, 0.04], dtype=np.float32),
            )

        el_o, el_i, el_t, el_b = eye_anchors(eye_l)
        er_o, er_i, er_t, er_b = eye_anchors(eye_r)
        return np.stack([m_l, m_r, m_top, m_bot, el_o, el_i, el_t, el_b, er_o, er_i, er_t, er_b], axis=0)

    def _compute_tps_canonical_grid(
        self,
        grid: np.ndarray,
        cgs_out: Dict[str, np.ndarray],
        analysis: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        info = analysis if analysis is not None else self.landmark_detector.analyze(cgs_out)
        if info["has_dense"] and self.mean_analysis["has_dense"]:
            disp_grid, s, R_c, t_c, _min_det, _rmse = self._solve_dense_tps_grid(
                self.mean_analysis["control_pts"],
                info["control_pts"],
                grid_res=64,
                tps_reg=0.012,
                max_delta=0.095,
            )
            A = (s * R_c).T
            grid_sim = grid @ A + t_c.reshape(1, 1, 1, 2)
            samp_disp = _grid_sample_np(disp_grid, grid, padding_mode="border").transpose(0, 2, 3, 1)
            return (grid_sim + samp_disp @ A).astype(np.float32)

        # Fallback when MediaPipe FaceMesh is unavailable:
        # 4-DOF Procrustes similarity + diffeomorphic coarse-to-fine dense optical flow to `mean_out`
        src_4 = self.mean_cgs_landmarks
        dst_4 = info["landmarks_4"]
        s, R_c, t_c, _rmse = self._fit_similarity_2d(src_4, dst_4)
        A = (s * R_c).T
        grid_sim = grid @ A + t_c.reshape(1, 1, 1, 2)
        disp_grid, _min_det = self._compute_dense_flow_to_mean_grid(self.mean_out, cgs_out, grid_res=64)
        samp_disp = _grid_sample_np(disp_grid, grid, padding_mode="border").transpose(0, 2, 3, 1)
        return (grid_sim + samp_disp @ A).astype(np.float32)

    def _estimate_seed_xy_proportions(
        self, cgs_out: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        v_bands = np.array([-0.65, -0.45, -0.25, -0.05, 0.15, 0.35, 0.55, 0.72], dtype=np.float32)

        def measure_profile(u_g: np.ndarray, v_g: np.ndarray, op: np.ndarray):
            fg_m = op > 0.55
            widths = np.ones(len(v_bands), dtype=np.float32)
            for idx_b, vc in enumerate(v_bands):
                band = fg_m & (np.abs(v_g - vc) < 0.12)
                if band.sum() > 30:
                    widths[idx_b] = float(np.percentile(u_g[band], 98) - np.percentile(u_g[band], 2))
            face_h = float(np.percentile(v_g[fg_m], 98) - np.percentile(v_g[fg_m], 2)) if fg_m.sum() > 50 else 1.4
            chin_v = float(np.percentile(v_g[fg_m], 98)) if fg_m.sum() > 50 else 0.8
            return widths, face_h, chin_v

        if not hasattr(self, "_mean_profile"):
            mu_m = self.mean_out["mu_xyz"][0]
            op_m = self.mean_out["opacity"][0, 0]
            self._mean_profile = measure_profile(mu_m[0], mu_m[1], op_m)
        m_widths, m_h, m_chin = self._mean_profile

        src_4 = self.mean_cgs_landmarks
        dst_4 = self._detect_cgs_landmarks(cgs_out)
        src_c = src_4.mean(axis=0, keepdims=True)
        dst_c = dst_4.mean(axis=0, keepdims=True)
        H_mat = (src_4 - src_c).T @ (dst_4 - dst_c)
        U, _, Vt = np.linalg.svd(H_mat)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        s = float(np.clip(np.trace(R.T @ H_mat) / max(float(np.sum((src_4 - src_c) ** 2)), 1e-6), 0.88, 1.15))
        angle = float(np.clip(np.arctan2(R[1, 0], R[0, 0]), np.radians(-12.0), np.radians(12.0)))
        ca, sa = np.cos(angle), np.sin(angle)
        R_c = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
        t_c = np.clip((dst_c[0] - s * (R_c @ src_c[0])).astype(np.float32), -0.14, 0.14)

        mu_s = cgs_out["mu_xyz"][0]
        op_s = cgs_out["opacity"][0, 0]
        uv_s = np.stack([mu_s[0], mu_s[1]], axis=-1)
        uv_in_mean = ((uv_s - t_c.reshape(1, 1, 2)) / s) @ R_c

        s_widths, s_h, s_chin = measure_profile(uv_in_mean[:, :, 0], uv_in_mean[:, :, 1], op_s)
        width_ratios = np.clip(s_widths / np.maximum(m_widths, 0.15), 0.92, 1.12).astype(np.float32)
        w_pad = np.pad(width_ratios, 1, mode="edge")
        width_ratios = (0.25 * w_pad[:-2] + 0.50 * w_pad[1:-1] + 0.25 * w_pad[2:]).astype(np.float32)
        height_ratio = float(np.clip(s_h / max(m_h, 1e-4), 0.93, 1.09))
        chin_shift_cm = float(np.clip(-(s_chin - m_chin) / self.scale_y, -0.75, 0.75))
        return v_bands, width_ratios, height_ratio, chin_shift_cm

    def evaluate_replicate(
        self,
        cgs_out: Dict[str, np.ndarray],
        analysis: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        info = analysis if analysis is not None else self.landmark_detector.analyze(cgs_out)
        op = cgs_out["opacity"][0, 0]
        mu = cgs_out["mu_xyz"][0]
        fg = op > 0.5
        u_bal = float(np.abs(mu[0][fg].mean())) if fg.any() else 1.0

        dst_4 = info["landmarks_4"]
        src_4 = self.mean_cgs_landmarks
        s, R_c, t_c, procrustes_err = self._fit_similarity_2d(src_4, dst_4)
        eye_asym = float(abs(dst_4[0, 0] + dst_4[1, 0]) + abs(dst_4[0, 1] - dst_4[1, 1]))
        roll_deg = float(info["roll_deg"])
        yaw_asym = float(info["yaw_asym"])
        mouth_open = float(info["mouth_open_ratio"])

        if info["has_dense"] and self.mean_analysis["has_dense"]:
            _disp, s, _R, _t, min_det, procrustes_err = self._solve_dense_tps_grid(
                self.mean_analysis["control_pts"],
                info["control_pts"],
                grid_res=64,
                tps_reg=0.025,
                max_delta=0.085,
            )
        else:
            _disp, min_det = self._compute_dense_flow_to_mean_grid(self.mean_out, cgs_out, grid_res=64)

        uv_grid = self._compute_tps_canonical_grid(self._uv_cgs_grid_512, cgs_out, analysis=info)
        op_warped = _grid_sample_np(cgs_out["opacity"], uv_grid, padding_mode="zeros")
        excl = np.clip(self._uv_eye_mask_512 + self._uv_mouth_mask_512, 0.0, 1.0)
        face_roi = (self._uv_blend_w_512 > 0.5) & (excl < 0.2)
        coverage = float((op_warped[face_roi] > 0.60).astype(np.float32).mean()) if face_roi.sum() > 0 else 0.0

        w_dist = float(np.linalg.norm(cgs_out["w"][0] - self.w_avg) / np.sqrt(self.w_dim))
        passed = (
            coverage >= 0.80
            and u_bal < 0.09
            and eye_asym < 0.12
            and abs(roll_deg) < 9.5
            and abs(yaw_asym) < 0.16
            and mouth_open < 0.13
            and 0.86 <= s <= 1.15
            and procrustes_err < 0.06
            and min_det >= 0.25
        )
        # Composite quality score for picking the best candidate if resampling
        score = (
            coverage
            - 1.8 * max(0.0, mouth_open - 0.08)
            - 1.2 * abs(yaw_asym)
            - 0.025 * abs(roll_deg)
            - 2.0 * procrustes_err
        )
        return {
            "passed": bool(passed),
            "score": float(score),
            "coverage": coverage,
            "u_balance": u_bal,
            "eye_asym": eye_asym,
            "roll_deg": roll_deg,
            "yaw_asym": yaw_asym,
            "mouth_open_ratio": mouth_open,
            "tps_min_det": float(min_det),
            "scale": s,
            "procrustes_err": procrustes_err,
            "w_dist": w_dist,
            "has_dense_landmarks": bool(info["has_dense"]),
        }

    def shape_head(
        self,
        cgs_out: Dict[str, np.ndarray],
        shape_strength: float = 1.0,
        fit_soma_pca: bool = True,
        pca_reg: float = 1.5,
        canonicalize: bool = True,
        analysis: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        v_grid = (
            self._compute_tps_canonical_grid(self.vert_cgs_grid, cgs_out, analysis=analysis)
            if canonicalize
            else self.vert_cgs_grid
        )
        delta_z_cgs = cgs_out["delta_mu_xyz"][:, 2:3]
        samp_dz = _grid_sample_np(delta_z_cgs, v_grid, padding_mode="zeros").reshape(-1, 1)
        dz_np = ((samp_dz / self.scale_xy) * self.vert_blend_w * float(shape_strength)).reshape(-1)

        v_bands, width_ratios, height_r, chin_dy = self._estimate_seed_xy_proportions(cgs_out)
        width_ratios = 1.0 + (width_ratios - 1.0) * float(shape_strength)
        height_r = 1.0 + (height_r - 1.0) * float(shape_strength)
        chin_dy = chin_dy * float(shape_strength)

        mean_v = self.soma_mean
        head_gate = np.clip((mean_v[:, 1] - 140.0) / 6.0, 0.0, 1.0)
        v_soma_can = self.vert_cgs_grid[0, 0, :, 1]
        w_ratio_per_v = np.interp(v_soma_can, v_bands, width_ratios).astype(np.float32)

        z_xy_gate = np.clip((mean_v[:, 2] + 2.0) / 6.0, 0.0, 1.0)
        jaw_w = np.clip((158.0 - mean_v[:, 1]) / 7.0, 0.0, 1.0) * head_gate

        dx_target = mean_v[:, 0] * (w_ratio_per_v - 1.0) * head_gate * z_xy_gate
        dy_target = (mean_v[:, 1] - 157.5) * (height_r - 1.0) * head_gate * z_xy_gate + jaw_w * chin_dy * z_xy_gate

        # Local 3D nose-width & nose-length adaptation so SOMA's sculpted nostrils match each seed's nose
        if analysis is not None and analysis.get("has_dense", False) and self.mean_analysis.get("has_dense", False):
            mc = self.mean_analysis["control_pts"]
            sc_p = analysis["control_pts"]
            m_ala_w = max(abs(float(mc[15, 0]) - float(mc[16, 0])), 0.08)
            s_ala_w = abs(float(sc_p[15, 0]) - float(sc_p[16, 0]))
            nose_w_ratio = float(np.clip(s_ala_w / m_ala_w, 0.85, 1.18))
            m_n_len = max(abs(float(mc[14, 1]) - float(mc[13, 1])), 0.12)
            s_n_len = abs(float(sc_p[14, 1]) - float(sc_p[13, 1]))
            nose_l_ratio = float(np.clip(s_n_len / m_n_len, 0.88, 1.14))

            nose_w_g = np.exp(
                -(
                    (mean_v[:, 0] / 2.2) ** 2
                    + ((mean_v[:, 1] - 154.0) / 2.2) ** 2
                    + ((mean_v[:, 2] - 13.4) / 2.4) ** 2
                )
            ).astype(np.float32) * float(shape_strength)
            dx_target += mean_v[:, 0] * (nose_w_ratio - 1.0) * nose_w_g * 0.75
            dy_target += (mean_v[:, 1] - 157.8) * (nose_l_ratio - 1.0) * nose_w_g * 0.65

        verts = mean_v.copy()
        verts[:, 0] += dx_target
        verts[:, 1] += dy_target
        verts[:, 2] += dz_np

        if fit_soma_pca:
            w_np = self.vert_blend_w.reshape(-1)
            jaw_fit = (mean_v[:, 1] > 142.5) & (mean_v[:, 2] > -2.0)
            active = (w_np > 0.20) | jaw_fit
            if active.sum() > 30:
                Ax = 2.0 * self.shapedirs[:, active, 0].T
                Ay = 2.0 * self.shapedirs[:, active, 1].T
                Az = self.shapedirs[:, active, 2].T
                A = np.concatenate([Ax, Ay, Az], axis=0)
                b = np.concatenate([2.0 * dx_target[active], 2.0 * dy_target[active], dz_np[active]], axis=0)
                AtA = A.T @ A + float(pca_reg) * np.eye(A.shape[1], dtype=np.float32)
                beta = np.linalg.solve(AtA, A.T @ b)
                pca_disp = np.tensordot(beta, self.shapedirs, axes=(0, 0))

                verts = mean_v + pca_disp * head_gate[:, None]
                res_x = dx_target - pca_disp[:, 0] * head_gate
                res_y = dy_target - pca_disp[:, 1] * head_gate
                res_z = dz_np - pca_disp[:, 2] * head_gate

                xy_res_gate = np.clip((mean_v[:, 2] + 4.0) / 10.0, 0.0, 1.0) * head_gate
                rx_g = res_x * xy_res_gate
                ry_g = res_y * xy_res_gate
                for _ in range(3):
                    sx_nb = np.zeros_like(rx_g)
                    sy_nb = np.zeros_like(ry_g)
                    cnt_nb = np.zeros_like(rx_g)
                    for a, b_i in [(0, 1), (1, 2), (2, 0)]:
                        np.add.at(sx_nb, self.triangles[:, a], rx_g[self.triangles[:, b_i]])
                        np.add.at(sy_nb, self.triangles[:, a], ry_g[self.triangles[:, b_i]])
                        np.add.at(cnt_nb, self.triangles[:, a], 1.0)
                        np.add.at(sx_nb, self.triangles[:, b_i], rx_g[self.triangles[:, a]])
                        np.add.at(sy_nb, self.triangles[:, b_i], ry_g[self.triangles[:, a]])
                        np.add.at(cnt_nb, self.triangles[:, b_i], 1.0)
                    rx_g = 0.5 * rx_g + 0.5 * (sx_nb / np.maximum(cnt_nb, 1.0))
                    ry_g = 0.5 * ry_g + 0.5 * (sy_nb / np.maximum(cnt_nb, 1.0))

                # Eye-socket safety guard: attenuate residual XYZ pull on immediate eyelid rim so
                # SOMA's 3D eyelids stay flush around the MakeHuman eyeballs with zero gap/clipping
                if not hasattr(self, "_eye_rim_z_gate"):
                    n_v = len(mean_v)
                    eye_m = np.zeros(n_v, dtype=np.float32)
                    eye_m[self.eye_bag_indices] = 1.0
                    # Dilate 2 vertex rings around eye opening
                    for _ in range(2):
                        nxt = eye_m.copy()
                        for a, b_i in [(0, 1), (1, 2), (2, 0)]:
                            np.maximum.at(nxt, self.triangles[:, a], eye_m[self.triangles[:, b_i]] * 0.65)
                            np.maximum.at(nxt, self.triangles[:, b_i], eye_m[self.triangles[:, a]] * 0.65)
                        eye_m = nxt
                    self._eye_rim_z_gate = np.clip(1.0 - eye_m, 0.15, 1.0).astype(np.float32)

                # Smooth & soft-clamp residual Z so SOMA's PCA basis carries macro profile shape
                # without steep Z bulges on brows/cheeks/lips that stretch the orthographic albedo
                rz_g = res_z * (w_np > 0.05) * self._eye_rim_z_gate
                for _ in range(3):
                    sz_nb = np.zeros_like(rz_g)
                    cnt_z = np.zeros_like(rz_g)
                    for a, b_i in [(0, 1), (1, 2), (2, 0)]:
                        np.add.at(sz_nb, self.triangles[:, a], rz_g[self.triangles[:, b_i]])
                        np.add.at(cnt_z, self.triangles[:, a], 1.0)
                        np.add.at(sz_nb, self.triangles[:, b_i], rz_g[self.triangles[:, a]])
                        np.add.at(cnt_z, self.triangles[:, b_i], 1.0)
                    rz_g = 0.5 * rz_g + 0.5 * (sz_nb / np.maximum(cnt_z, 1.0))
                rz_g = np.tanh(rz_g / 0.55) * 0.55

                verts[:, 0] += rx_g * self._eye_rim_z_gate
                verts[:, 1] += ry_g * self._eye_rim_z_gate
                verts[:, 2] += rz_g

        return verts

    def _suppress_teeth_and_sclera(
        self,
        cgs_out: Dict[str, np.ndarray],
        analysis: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        info = analysis if analysis is not None else self.landmark_detector.analyze(cgs_out)
        rgb_np = cgs_out["rgb"][0].transpose(1, 2, 0).copy()
        mu = cgs_out["mu_xyz"][0]
        u_g, v_g = mu[0], mu[1]
        H, W = rgb_np.shape[:2]

        # Step 1 + 2: Geometric mouth-closure pinch warp + relative lip-guided teeth replacement
        rgb_np, _ = self._close_open_mouth_in_cgs_rgb(rgb_np, mu, info)

        # Suppress sclera/iris inside eye openings (exact MediaPipe polygon when available)
        if info.get("eye_opening_mask") is not None:
            eye_mask = info["eye_opening_mask"]
        else:
            lm4 = info["landmarks_4"]
            eye_l, eye_r = lm4[0], lm4[1]
            cmax = rgb_np.max(axis=2)
            cmin = rgb_np.min(axis=2)
            sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
            lum = rgb_np.mean(axis=2)
            eye_mask = np.zeros((H, W), dtype=bool)
            for ec in (eye_l, eye_r):
                e_roi = (np.abs(u_g - ec[0]) < 0.11) & (np.abs(v_g - ec[1]) < 0.048)
                eye_mask |= e_roi & (((lum > 0.44) & (sat < 0.24)) | (lum < 0.20))

        cleaned = _inpaint_mask_np(rgb_np, eye_mask)
        return cleaned.transpose(2, 0, 1)[None, :, :, :].astype(np.float32)

    def _delight_cgs_albedo(
        self,
        cgs_out: Dict[str, np.ndarray],
        clean_rgb_bchw: np.ndarray,
        delight_strength: float = 0.62,
        bilateral_strength: float = 0.25,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Removes baked-in directional lighting & specular hotspots from CGS-GAN's `rgb` map:
          1. 3D Normal-Guided 9-Band Spherical Harmonics (SH) De-Lighting:
             Fits a low-frequency 9-band SH irradiance model to clean facial skin pixels
             using surface normals derived from `cgs_out['mu_xyz']`, then divides out the
             directional shading ratio `S(N) / c_0`.
          2. Bilateral Low-Frequency Illumination Equalization:
             Symmetrizes low-frequency skin luminance across the vertical midline to
             eliminate side key-light gradients while preserving asymmetric pores/moles.
          3. Specular Highlight Despecularization:
             Detects bright, low-saturation specular spikes on skin, pulls their albedo
             back toward local diffuse skin luminance, and returns `spec_boost` so the
             removed specular energy enriches `specular_uv` / `roughness_uv`.
        """
        rgb = clean_rgb_bchw[0].transpose(1, 2, 0).astype(np.float32).copy()  # (H, W, 3)
        H, W = rgb.shape[:2]
        mu = cgs_out["mu_xyz"][0]  # (3, H, W)
        op = cgs_out["opacity"][0, 0]  # (H, W)
        u_g, v_g, z_g = mu[0], mu[1], mu[2]

        # 1. Compute smooth 3D surface normals from canonical `mu_xyz`
        z_smooth = _gaussian_blur_np(z_g.astype(np.float32), (11, 11), 3.0)
        dz_du = np.gradient(z_smooth, axis=1) * (W / 4.0)
        dz_dv = np.gradient(z_smooth, axis=0) * (H / 4.0)
        nx = -dz_du
        ny = dz_dv
        nz = np.ones_like(z_smooth, dtype=np.float32)
        n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
        nx, ny, nz = nx / n_len, ny / n_len, nz / n_len

        # Build clean facial skin mask (excluding eyes/brows, mouth/lips, hair, and shadows)
        lm4 = self._detect_cgs_landmarks(cgs_out)
        eye_l, eye_r, _, mouth = lm4
        feat_excl = np.zeros((H, W), dtype=bool)
        for ec in (eye_l, eye_r):
            # Exclude eyes + eyebrows above eyes
            feat_excl |= (np.abs(u_g - ec[0]) < 0.17) & (v_g > ec[1] - 0.14) & (v_g < ec[1] + 0.08)
        feat_excl |= (np.abs(u_g - mouth[0]) < 0.24) & (np.abs(v_g - mouth[1]) < 0.12)

        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        fg_core = (op > 0.78) & (~feat_excl)
        if fg_core.sum() > 200:
            lo_l, hi_l = np.quantile(lum[fg_core], 0.22), np.quantile(lum[fg_core], 0.90)
            skin_m = fg_core & (lum >= lo_l) & (lum <= hi_l)
        else:
            skin_m = fg_core

        fg_gate = np.clip((op - 0.45) / 0.35, 0.0, 1.0)
        feat_soft = _gaussian_blur_np(feat_excl.astype(np.float32), (21, 21), 6.0)
        skin_soft = fg_gate * (1.0 - 0.55 * feat_soft)

        # 2. Fit 9-band SH irradiance to clean skin luminance & divide out directional shading
        if skin_m.sum() > 120:
            nx_v, ny_v, nz_v = nx[skin_m], ny[skin_m], nz[skin_m]
            Y_v = np.stack(
                [
                    np.ones_like(nx_v),
                    ny_v,
                    nz_v,
                    nx_v,
                    nx_v * ny_v,
                    ny_v * nz_v,
                    0.5 * (3.0 * nz_v * nz_v - 1.0),
                    nx_v * nz_v,
                    0.5 * (nx_v * nx_v - ny_v * ny_v),
                ],
                axis=1,
            ).astype(np.float64)
            y_lum = lum[skin_m].astype(np.float64)
            mean_l = max(float(np.mean(y_lum)), 0.15)
            prior = np.zeros(9, dtype=np.float64)
            prior[0] = mean_l
            reg_diag = np.array([1e-3, 18.0, 18.0, 14.0, 48.0, 48.0, 48.0, 48.0, 48.0], dtype=np.float64)
            try:
                coeffs = np.linalg.solve(Y_v.T @ Y_v + np.diag(reg_diag), Y_v.T @ y_lum + reg_diag * prior)
                Y_all = np.stack(
                    [
                        np.ones_like(nx),
                        ny,
                        nz,
                        nx,
                        nx * ny,
                        ny * nz,
                        0.5 * (3.0 * nz * nz - 1.0),
                        nx * nz,
                        0.5 * (nx * nx - ny * ny),
                    ],
                    axis=-1,
                ).astype(np.float32)
                sh_est = np.tensordot(Y_all, coeffs.astype(np.float32), axes=([-1], [0]))
                dc = max(float(coeffs[0]), 0.18)
                shade_ratio = np.clip(sh_est / dc, 0.72, 1.38)
                inv_shade = 1.0 / (1.0 + float(delight_strength) * (shade_ratio - 1.0) * skin_soft)
                rgb = np.clip(rgb * inv_shade[:, :, None], 0.0, 1.0)
            except np.linalg.LinAlgError:
                pass

        # 3. Bilateral low-frequency illumination equalization (strips side key-light gradients)
        if bilateral_strength > 0.0:
            lum_d = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            low_lum = _gaussian_blur_np(lum_d, (41, 41), 12.0)
            sym_low = 0.5 * (low_lum + low_lum[:, ::-1])
            bilat_ratio = np.clip(sym_low / np.maximum(low_lum, 0.08), 0.80, 1.25)
            bilat_gain = 1.0 + float(bilateral_strength) * (bilat_ratio - 1.0) * skin_soft
            rgb = np.clip(rgb * bilat_gain[:, :, None], 0.0, 1.0)

        # 4. Specular highlight despecularization (moves baked white shine from albedo to PBR specular)
        lum_s = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        cmax = rgb.max(axis=2)
        cmin = rgb.min(axis=2)
        sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
        loc_lum = _gaussian_blur_np(lum_s, (29, 29), 8.0)
        loc_sat = _gaussian_blur_np(sat, (29, 29), 8.0)

        excess_lum = np.maximum(0.0, (lum_s - loc_lum) - 0.055)
        desat_drop = np.clip((loc_sat - sat - 0.015) / 0.10, 0.0, 1.0)
        spec_w = np.clip(excess_lum * 6.0, 0.0, 1.0) * desat_drop * skin_soft
        spec_w = _gaussian_blur_np(spec_w.astype(np.float32), (7, 7), 1.8)

        if float(spec_w.max()) > 1e-3:
            target_lum = loc_lum + 0.025
            scale_s = np.clip(target_lum / np.maximum(lum_s, 0.08), 0.72, 1.0)
            rgb = np.clip(rgb * (1.0 - spec_w[:, :, None] * (1.0 - scale_s[:, :, None])), 0.0, 1.0)

        spec_boost = (spec_w * 0.014)[None, None, :, :].astype(np.float32)
        return rgb.transpose(2, 0, 1)[None, :, :, :].astype(np.float32), spec_boost

    def color_head(
        self,
        cgs_out: Dict[str, np.ndarray],
        canonicalize: bool = True,
        analysis: Optional[Dict[str, Any]] = None,
        use_superres: bool = True,
    ) -> Dict[str, Any]:
        info = analysis if analysis is not None else self.landmark_detector.analyze(cgs_out)
        uv_grid = (
            self._compute_tps_canonical_grid(self.uv_cgs_grid, cgs_out, analysis=info)
            if canonicalize
            else self.uv_cgs_grid
        )

        clean_rgb = self._suppress_teeth_and_sclera(cgs_out, analysis=info)
        delit_rgb, spec_boost_cgs = self._delight_cgs_albedo(cgs_out, clean_rgb)

        # Approach 3: Pre-warp super-resolution (512 -> 1024/2048 in CGS space) + micro-normal synthesis
        if use_superres and self.tex_res > 512:
            sr_res = min(self.tex_res, max(1024, int(getattr(self.face_sr, "target_cgs_res", 1024))))
            src_rgb, src_dn = self.face_sr.upscale_rgb_and_detail_normal_np(
                delit_rgb,
                cgs_out["detail_normal_delta"],
                cgs_out["opacity"],
                target_res=sr_res,
                w_latent=cgs_out.get("w"),
            )
        else:
            src_rgb = delit_rgb
            src_dn = cgs_out["detail_normal_delta"]

        # Approach 1: Bicubic UV warp into native tex_res (e.g., 2048x2048) for albedo & detail normals
        warp_mode = "bicubic" if self.tex_res > 512 else "bilinear"
        albedo_face = np.clip(_grid_sample_np(src_rgb, uv_grid, padding_mode="border", mode=warp_mode), 0.0, 1.0)
        dn_face = _grid_sample_np(src_dn, uv_grid, padding_mode="border", mode=warp_mode)
        op_face = _grid_sample_np(cgs_out["opacity"], uv_grid, padding_mode="border", mode="bilinear")
        rough_face = _grid_sample_np(cgs_out["roughness_uv"], uv_grid, padding_mode="border", mode="bilinear")
        spec_face = _grid_sample_np(cgs_out["specular_uv"], uv_grid, padding_mode="border", mode="bilinear")
        spec_boost = _grid_sample_np(spec_boost_cgs, uv_grid, padding_mode="zeros", mode="bilinear")

        # Transfer removed baked highlight energy into PBR specular & lower roughness
        spec_face = np.clip(spec_face + spec_boost, 0.002, 0.042)
        rough_face = np.clip(rough_face - spec_boost * 12.0, 0.22, 0.90)

        # Landmark-anchored anatomical face roughness & specular priors (wet lips, oily T-zone, matte brows)
        if info.get("has_dense", False) and info.get("control_pts") is not None:
            pts_c = info["control_pts"]  # (28, 2) in CGS [-1, 1]^2
            u_g = cgs_out["mu_xyz"][0, 0]
            v_g = cgs_out["mu_xyz"][0, 1]
            # Nose tip (12), bridge (13), subnasale (14) -> oily T-zone
            nose_u, nose_v = float(pts_c[12, 0]), float(pts_c[12, 1])
            bridge_v = float(pts_c[13, 1])
            t_zone = np.exp(-(((u_g - nose_u) / 0.11) ** 2 + ((v_g - 0.5 * (nose_v + bridge_v)) / 0.22) ** 2))
            forehead = np.exp(-(((u_g - nose_u) / 0.34) ** 2 + ((v_g - (bridge_v - 0.28)) / 0.16) ** 2))
            # Cheekbones below outer eyes (0=left outer, 4=right outer)
            cheek_l = np.exp(-(((u_g - float(pts_c[0, 0])) / 0.18) ** 2 + ((v_g - (float(pts_c[0, 1]) + 0.16)) / 0.14) ** 2))
            cheek_r = np.exp(-(((u_g - float(pts_c[4, 0])) / 0.18) ** 2 + ((v_g - (float(pts_c[4, 1]) + 0.16)) / 0.14) ** 2))
            # Lips (17=L corner, 18=R corner, 19=top center, 22=bot center) -> wet glossy vermilion
            lip_u = 0.5 * (float(pts_c[17, 0]) + float(pts_c[18, 0]))
            lip_v = 0.5 * (float(pts_c[19, 1]) + float(pts_c[22, 1]))
            lip_w = max(0.5 * abs(float(pts_c[17, 0]) - float(pts_c[18, 0])), 0.10)
            lip_h = max(0.5 * abs(float(pts_c[22, 1]) - float(pts_c[19, 1])), 0.045)
            lip_zone = np.exp(-(((u_g - lip_u) / (lip_w * 1.10)) ** 2 + ((v_g - lip_v) / (lip_h * 1.15)) ** 2))
            # Brows (8,9=L brow, 10,11=R brow) -> matte hair
            brow_l = np.exp(-(((u_g - float(pts_c[9, 0])) / 0.15) ** 2 + ((v_g - float(pts_c[9, 1])) / 0.055) ** 2))
            brow_r = np.exp(-(((u_g - float(pts_c[11, 0])) / 0.15) ** 2 + ((v_g - float(pts_c[11, 1])) / 0.055) ** 2))
            brow_zone = np.clip(brow_l + brow_r, 0.0, 1.0)

            oily_zone = np.clip(0.85 * t_zone + 0.55 * forehead + 0.45 * (cheek_l + cheek_r), 0.0, 1.0)
            rough_prior_cgs = np.clip(
                0.56 - 0.18 * oily_zone - 0.30 * lip_zone + 0.28 * brow_zone,
                0.18,
                0.88,
            )[None, None, :, :].astype(np.float32)
            spec_prior_cgs = np.clip(
                0.015 + 0.014 * oily_zone + 0.020 * lip_zone - 0.010 * brow_zone,
                0.003,
                0.042,
            )[None, None, :, :].astype(np.float32)

            rp_uv = _grid_sample_np(rough_prior_cgs, uv_grid, padding_mode="border", mode="bilinear")
            sp_uv = _grid_sample_np(spec_prior_cgs, uv_grid, padding_mode="border", mode="bilinear")
            rough_face = np.clip(0.45 * rough_face + 0.55 * rp_uv, 0.18, 0.90)
            spec_face = np.clip(0.45 * spec_face + 0.55 * sp_uv, 0.003, 0.042)

        # Compute low-frequency erosions, feathering, and normalized-convolution extrapolation at 512x512
        # working resolution so UV spatial radii are 100% scale-invariant at 2048x2048 (and ~50x faster).
        H_out = self.tex_res
        alb_face_np = albedo_face[0].transpose(1, 2, 0).copy()

        # 3D-normal-gated nostril de-doubling: erase any dark 2D painted nostril blobs that
        # orthographically leaked onto SOMA's front-facing outer nose tip / alar wing skin
        # BEFORE 2K meso-normal extraction (so neither dark blobs nor fake normal craters appear).
        nf_m = self.uv_nose_front_mask[0, 0]
        nf_core = nf_m > 0.35
        if int(nf_core.sum()) > 60:
            nf_lum = (0.299 * alb_face_np[:, :, 0] + 0.587 * alb_face_np[:, :, 1] + 0.114 * alb_face_np[:, :, 2]).astype(np.float32)
            # Clean nose-tip skin reference from the upper-brighter half of the front nose tip (never dark nostrils)
            ref_thresh = float(np.quantile(nf_lum[nf_core], 0.65))
            ref_mask = nf_core & (nf_lum >= ref_thresh)
            nose_ref_rgb = alb_face_np[ref_mask].mean(axis=0).astype(np.float32)
            nose_ref_lum = max(float(0.299 * nose_ref_rgb[0] + 0.587 * nose_ref_rgb[1] + 0.114 * nose_ref_rgb[2]), 0.12)
            rel_lum = nf_lum / nose_ref_lum
            dark_blob = np.clip((0.84 - rel_lum) / 0.24, 0.0, 1.0) * nf_m
            if float(dark_blob.max()) > 0.02:
                dark_blob = _gaussian_blur_np(dark_blob.astype(np.float32), (9, 9), 2.2 if H_out >= 1024 else 1.1)
                dark_w = np.clip(dark_blob * nf_m * 1.15, 0.0, 1.0)
                clean_fill = np.clip(nose_ref_rgb.reshape(1, 1, 3) * 0.93, 0.0, 1.0)
                alb_face_np = alb_face_np * (1.0 - dark_w[:, :, None]) + clean_fill * dark_w[:, :, None]
                dn_face = dn_face * (1.0 - 0.85 * dark_w[None, None, :, :])

        if H_out > 512:
            op_512 = _resize_arr_np(op_face[0, 0], 512, 512)
            alb_512 = _resize_arr_np(alb_face_np, 512, 512)
            uv_blend_512 = self._uv_blend_w_512[0, 0]
            excl_512 = np.clip(self._uv_eye_mask_512[0, 0] + self._uv_mouth_mask_512[0, 0], 0.0, 1.0)
            rough_512 = _resize_arr_np(rough_face[0, 0], 512, 512)
            spec_512 = _resize_arr_np(spec_face[0, 0], 512, 512)
            dn0_512 = _resize_arr_np(dn_face[0, 0], 512, 512)
            dn1_512 = _resize_arr_np(dn_face[0, 1], 512, 512)
        else:
            op_512 = op_face[0, 0]
            alb_512 = alb_face_np
            uv_blend_512 = self.uv_blend_w[0, 0]
            excl_512 = np.clip(self.uv_eye_mask[0, 0] + self.uv_mouth_mask[0, 0], 0.0, 1.0)
            rough_512 = rough_face[0, 0]
            spec_512 = spec_face[0, 0]
            dn0_512 = dn_face[0, 0]
            dn1_512 = dn_face[0, 1]

        # Minimal 4px silhouette trim (only steps off CGS-GAN's black background AA edge; zero inward face erosion)
        op_eroded_512 = _erode_box_np(op_512, radius=4)

        # Sample clean interior facial skin (cheeks, forehead, nose bridge) for tone & PBR stats
        skin_int_512 = (op_eroded_512 > 0.88) & (uv_blend_512 > 0.55) & (excl_512 < 0.05)
        if skin_int_512.sum() > 50:
            ring_rgb = alb_512[skin_int_512]
            lum = ring_rgb.mean(axis=1)
            lo, hi = np.quantile(lum, 0.40), np.quantile(lum, 0.82)
            mid_mask = (lum >= lo) & (lum <= hi)
            mean_skin_vec = ring_rgb[mid_mask].mean(axis=0).astype(np.float32)

            cheek_rough_med = float(np.median(rough_512[skin_int_512]))
            cheek_spec_med = float(np.median(spec_512[skin_int_512]))
            cheek_dn_x = dn0_512[skin_int_512]
            cheek_dn_y = dn1_512[skin_int_512]
            cheek_dn_rms = float(np.sqrt(0.5 * (np.mean(cheek_dn_x ** 2) + np.mean(cheek_dn_y ** 2)) + 1e-8))
        else:
            mean_skin_vec = cgs_out["fg_mean_col"][0].astype(np.float32)
            cheek_rough_med = 0.72
            cheek_spec_med = 0.012
            cheek_dn_rms = 0.055
        mean_skin = mean_skin_vec.reshape(1, 3, 1, 1)

        # Hairline shadow / fringe guard strictly on the outermost rim so outward diffusion
        # always launches from clean forehead/temple skin (never from stray dark hair/bangs pixels)
        face_lum_512 = 0.299 * alb_512[:, :, 0] + 0.587 * alb_512[:, :, 1] + 0.114 * alb_512[:, :, 2]
        mean_skin_lum = max(float(0.299 * mean_skin_vec[0] + 0.587 * mean_skin_vec[1] + 0.114 * mean_skin_vec[2]), 0.15)
        core_protect_512 = np.clip((uv_blend_512 - 0.72) / 0.22, 0.0, 1.0)
        rim_lum_ok_512 = np.clip((face_lum_512 / mean_skin_lum - 0.78) / 0.15, 0.0, 1.0)
        rim_gate_512 = np.maximum(core_protect_512, rim_lum_ok_512)

        raw_valid_512 = ((op_eroded_512 > 0.85) & (uv_blend_512 > 0.42) & (rim_gate_512 > 0.50)).astype(np.float32)
        # Smooth out 1-2px jagged hairline pinholes so the Dirichlet boundary is a clean contour
        valid_face_512 = _gaussian_blur_np(raw_valid_512, (7, 7), 1.8) > 0.50

        # Stage 1: Exact boundary-locked multi-grid harmonic outward diffusion (zero inward erosion!)
        bg_harmonic_512 = _harmonic_outward_bleed_np(
            alb_512,
            valid_face_512,
            far_anchor=mean_skin_vec,
            levels=4,
            iters_per_level=28,
            far_pull=0.0025,
        )

        # Stage 2: Outward high-frequency pore / grain mirror-bleed across a 26px collar
        # (clamped to +/-2.2*hf_std so fine pores mirror cleanly while stray hair-edge strands never reflect)
        high_face_512 = (alb_512 - _gaussian_blur_np(alb_512, (15, 15), 4.0)) * (1.0 - excl_512[:, :, None])
        hf_std = float(np.std(high_face_512[skin_int_512])) if skin_int_512.sum() > 50 else 0.018
        pore_gain = float(np.clip(hf_std * 1.45, 0.012, 0.048))
        mottle_gain = float(np.clip(hf_std * 1.20, 0.010, 0.036))

        hf_clamped_512 = np.clip(high_face_512, -2.2 * hf_std, 2.2 * hf_std)
        hf_mirror_512, dist_512 = _mirror_hf_outward_np(hf_clamped_512, valid_face_512)
        collar_w_512 = 0.55 * np.clip(1.0 - dist_512 / 26.0, 0.0, 1.0) * (1.0 - valid_face_512.astype(np.float32))
        isic_w_512 = np.clip((dist_512 - 4.0) / 28.0, 0.0, 1.0)
        # Tight 2px anti-aliasing transition strictly on the boundary (keeps 100% of interior face untouched!)
        w_inside_512 = _gaussian_blur_np(valid_face_512.astype(np.float32), (7, 7), 1.6)

        # Upsample harmonic bleed, HF mirror collar, and ISIC transition mask to native tex_res (2048x2048)
        excl_mask = np.clip(self.uv_eye_mask + self.uv_mouth_mask, 0.0, 1.0)
        if H_out > 512:
            w_inside_np = np.clip(_resize_arr_np(w_inside_512, H_out, H_out, bicubic=False), 0.0, 1.0)
            bg_harmonic_np = np.clip(_resize_arr_np(bg_harmonic_512, H_out, H_out, bicubic=False), 0.0, 1.0)
            hf_collar_np = _resize_arr_np(hf_mirror_512 * collar_w_512[:, :, None], H_out, H_out, bicubic=False)
            isic_w_np = np.clip(_resize_arr_np(isic_w_512, H_out, H_out, bicubic=False), 0.0, 1.0)
            dist_norm_np = np.clip(_resize_arr_np(dist_512 / 36.0, H_out, H_out, bicubic=False), 0.0, 2.0)
        else:
            w_inside_np = w_inside_512
            bg_harmonic_np = bg_harmonic_512
            hf_collar_np = hf_mirror_512 * collar_w_512[:, :, None]
            isic_w_np = isic_w_512
            dist_norm_np = np.clip(dist_512 / 36.0, 0.0, 2.0)
        w = w_inside_np[None, None, :, :] * (1.0 - excl_mask)

        stencils = self._head_stencils
        pores_centered = (stencils["pores"] - 0.5)[:, :, None]
        mottle_centered = stencils["mottling"] - 0.5
        # Outward scalp/neck: exact harmonic color + mirrored real facial pores near boundary -> ISIC pores further out
        bg_outward_np = np.clip(
            bg_harmonic_np * (1.0 + isic_w_np[:, :, None] * (pore_gain * 2.2 * pores_centered + mottle_gain * 2.0 * mottle_centered))
            + hf_collar_np,
            0.0,
            1.0,
        )
        # Composite 100% crisp 2K face inside valid domain with seamless outward-bled scalp/neck (zero core_w snap!)
        w_np = w[0, 0][:, :, None]
        albedo_np = np.clip(w_np * alb_face_np + (1.0 - w_np) * bg_outward_np, 0.0, 1.0)
        albedo = albedo_np.transpose(2, 0, 1)[None, :, :, :]

        mouth_tone = mean_skin * 0.35 + np.array([0.22, 0.08, 0.08], dtype=np.float32).reshape(1, 3, 1, 1) * 0.65
        albedo = albedo * (1.0 - self.uv_mouth_mask) + mouth_tone * self.uv_mouth_mask
        # Clean subtle recessed shadow strictly inside SOMA's deep 3D nostril tubes (vn_z < 0.02)
        nostril_tone = mean_skin * 0.42 + np.array([0.08, 0.03, 0.03], dtype=np.float32).reshape(1, 3, 1, 1) * 0.58
        albedo = albedo * (1.0 - 0.58 * self.uv_nostril_mask) + nostril_tone * (0.58 * self.uv_nostril_mask)
        dn_face = dn_face * (1.0 - self.uv_nostril_mask)
        # Upper-lash-line contact AO only (shifted upward in UV so it grounds the upper lid without
        # darkening the lower eyelid / tear trough!)
        eye_m2d = self.uv_eye_mask[0, 0]
        shift_up = max(2, int(round(H_out * 0.0035)))
        eye_upper_src = np.roll(eye_m2d, -shift_up, axis=0)
        eye_upper_halo = _gaussian_blur_np(eye_upper_src, (13, 13), 3.2 if H_out >= 1024 else 1.6)
        eyelid_ao = np.clip(1.0 - 0.18 * np.clip(eye_upper_halo - eye_m2d, 0.0, 1.0), 0.82, 1.0)[None, None, :, :]
        albedo = albedo * eyelid_ao
        albedo = albedo * (1.0 - self.uv_eye_mask) + mean_skin * 0.92 * self.uv_eye_mask

        # 3-Scale Reoriented Normal Mapping (RNM):
        #   1) Macro: CGS-GAN warped `dn_face`
        #   2) Meso: 2K photometric luminance high-pass gradients (brow hairs, lip vertical lines, nostril rim, pores)
        #   3) Micro: real CC-0 ISIC skin pore normal stencil (attenuated gently inside face)
        def _rnm_blend(n1_b3hw: np.ndarray, n2_b3hw: np.ndarray) -> np.ndarray:
            t_x, t_y, t_z = n1_b3hw[:, 0:1], n1_b3hw[:, 1:2], n1_b3hw[:, 2:3] + 1.0
            u_x, u_y, u_z = -n2_b3hw[:, 0:1], -n2_b3hw[:, 1:2], n2_b3hw[:, 2:3]
            dot_tu = t_x * u_x + t_y * u_y + t_z * u_z
            inv_tz = 1.0 / np.maximum(t_z, 1e-4)
            rx = t_x * (dot_tu * inv_tz) - u_x
            ry = t_y * (dot_tu * inv_tz) - u_y
            rz = t_z * (dot_tu * inv_tz) - u_z
            r_len = np.sqrt(rx * rx + ry * ry + rz * rz + 1e-8)
            return np.concatenate([rx / r_len, ry / r_len, rz / r_len], axis=1)

        # Stage 3: Build 2K meso photometric detail normal from the ALREADY-BLED seamless albedo
        # (guarantees zero luminance cliff and zero 3D normal-map ridge along the face boundary!)
        lum_2k = (0.299 * albedo_np[:, :, 0] + 0.587 * albedo_np[:, :, 1] + 0.114 * albedo_np[:, :, 2]).astype(np.float32)
        meso_hp = lum_2k - _gaussian_blur_np(lum_2k, (15, 15), 3.5 if H_out >= 1024 else 1.8)
        gy_m, gx_m = np.gradient(meso_hp)
        meso_gain = 1.65 if H_out >= 1024 else 1.15
        mx_n = np.clip(-gx_m * meso_gain, -0.28, 0.28)
        my_n = np.clip(gy_m * meso_gain, -0.28, 0.28)
        mz_n = np.sqrt(np.maximum(1.0 - (mx_n * mx_n + my_n * my_n), 0.20))
        n_meso = np.stack([mx_n, my_n, mz_n], axis=0)[None, :, :, :].astype(np.float32)

        # Outward harmonic bleed for macro detail normals, roughness, and specular (exact C1 continuity)
        dn_512_hw2 = np.stack([dn0_512, dn1_512], axis=-1)
        dn_bleed_512 = _harmonic_outward_bleed_np(
            dn_512_hw2, valid_face_512, far_anchor=np.array([0.0, 0.0], dtype=np.float32), levels=4, iters_per_level=20, far_pull=0.008
        )
        rough_bleed_512 = _harmonic_outward_bleed_np(
            rough_512, valid_face_512, far_anchor=cheek_rough_med, levels=4, iters_per_level=24, far_pull=0.003
        )
        spec_bleed_512 = _harmonic_outward_bleed_np(
            spec_512, valid_face_512, far_anchor=cheek_spec_med, levels=4, iters_per_level=24, far_pull=0.003
        )
        if H_out > 512:
            dn_bleed_0 = _resize_arr_np(dn_bleed_512[:, :, 0], H_out, H_out, bicubic=False)
            dn_bleed_1 = _resize_arr_np(dn_bleed_512[:, :, 1], H_out, H_out, bicubic=False)
            dn_bleed_np = np.stack([dn_bleed_0, dn_bleed_1], axis=0)[None, :, :, :].astype(np.float32)
            rough_bg_base = _resize_arr_np(rough_bleed_512, H_out, H_out, bicubic=False)[None, None, :, :]
            spec_bg_base = _resize_arr_np(spec_bleed_512, H_out, H_out, bicubic=False)[None, None, :, :]
        else:
            dn_bleed_np = dn_bleed_512.transpose(2, 0, 1)[None, :, :, :].astype(np.float32)
            rough_bg_base = rough_bleed_512[None, None, :, :]
            spec_bg_base = spec_bleed_512[None, None, :, :]

        # Macro CGS tangent normal + smooth outward bleed into RMS-matched ISIC scalp pores
        dn_proc_rms = float(np.clip(cheek_dn_rms * 0.72, 0.018, 0.065))
        dn_proc = stencils["dn_proc_unit"] * dn_proc_rms
        isic_w_b = isic_w_np[None, None, :, :]
        dn_outward = dn_bleed_np * (1.0 - isic_w_b) + dn_proc * isic_w_b
        dn_macro = (dn_face * w + dn_outward * (1.0 - w)) * (1.0 - excl_mask)
        nz_macro = np.sqrt(np.maximum(1.0 - (dn_macro[:, 0:1] ** 2 + dn_macro[:, 1:2] ** 2), 0.05))
        n_macro = np.concatenate([dn_macro, nz_macro], axis=1)
        n_macro /= np.maximum(np.linalg.norm(n_macro, axis=1, keepdims=True), 1e-6)

        # Micro ISIC pore normal blended subtly inside face interior
        dn_micro_in = stencils["dn_proc_unit"] * (dn_proc_rms * 0.42) * w * (1.0 - excl_mask)
        nz_micro_in = np.sqrt(np.maximum(1.0 - (dn_micro_in[:, 0:1] ** 2 + dn_micro_in[:, 1:2] ** 2), 0.20))
        n_micro = np.concatenate([dn_micro_in, nz_micro_in], axis=1)

        # Carry meso normal seamlessly across the outward collar (excluding eyes/mouth cavities)
        meso_w = np.clip(1.0 - dist_norm_np, 0.0, 1.0)[None, None, :, :] * (1.0 - excl_mask)
        n_meso_g = np.concatenate([n_meso[:, 0:2] * meso_w, np.sqrt(np.maximum(1.0 - np.sum((n_meso[:, 0:2] * meso_w) ** 2, axis=1, keepdims=True), 0.20))], axis=1)
        normal_tan = _rnm_blend(_rnm_blend(n_macro, n_meso_g), n_micro)

        # Outward-bled roughness & specular with subtle ISIC micro-breakup ramping in past the collar
        rough_breakup = (stencils["roughness"] - 0.5)[None, None, :, :] * isic_w_b
        rough_bg = np.clip(rough_bg_base + 0.14 * rough_breakup, 0.24, 0.90)
        spec_bg = np.clip(spec_bg_base * (1.0 - 0.35 * rough_breakup), 0.004, 0.036)

        roughness = rough_face * w + rough_bg * (1.0 - w)
        specular = spec_face * w + spec_bg * (1.0 - w)

        def to_u8_rgb(t: np.ndarray) -> np.ndarray:
            arr = t[0].transpose(1, 2, 0)
            return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)

        def to_u8_gray(t: np.ndarray) -> np.ndarray:
            arr = t[0, 0]
            return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)

        return {
            "albedo_u8": to_u8_rgb(albedo),
            "normal_u8": to_u8_rgb(0.5 + 0.5 * normal_tan),
            "roughness_u8": to_u8_gray(roughness),
            "specular_u8": to_u8_gray(np.clip(specular / 0.042, 0.0, 1.0)),
            "mean_skin_rgb": mean_skin_vec,
            "uv_blend_mask_u8": to_u8_gray(w),
        }

    def generate_head(
        self,
        seed: Optional[int] = 42,
        z: Optional[np.ndarray] = None,
        truncation_psi: float = 0.7,
        shape_strength: float = 0.95,
        fit_soma_pca: bool = True,
        canonicalize: bool = True,
        filter_bad_replicates: bool = True,
        max_resample: int = 8,
        neutralize_pose: bool = True,
        neutralize_strength: float = 0.85,
        use_superres: bool = True,
    ) -> Dict[str, Any]:
        if not hasattr(self, "_cgs_cache"):
            self._cgs_cache: Dict[
                Tuple[Optional[int], float, bool, bool, float, bool],
                Tuple[Dict[str, np.ndarray], Dict[str, Any], Optional[int], Dict[str, Any], Dict[str, Any]],
            ] = {}
        cgs_key = (
            int(seed) if seed is not None else None,
            round(float(truncation_psi), 3),
            bool(filter_bad_replicates),
            bool(neutralize_pose),
            round(float(neutralize_strength), 2),
            bool(use_superres),
        )
        if z is None and cgs_key in self._cgs_cache:
            best_cgs, best_q, used_seed, textures, best_info = self._cgs_cache[cgs_key]
        else:
            best_cgs = None
            best_q = None
            best_info = None
            used_seed = seed
            eff_max = max_resample if self.use_torch else min(max_resample, 3)
            n_tries = max(1, int(eff_max)) if (filter_bad_replicates and z is None and truncation_psi > 0.01) else 1

            for attempt in range(n_tries):
                cur_seed = (int(seed) + attempt * 1009) if seed is not None else None
                # Gently pull later retries slightly closer to w_avg so an extreme outlier never slips through
                cur_psi = truncation_psi * (0.90 if attempt >= 3 else 1.0)
                cgs_out = self._generate_cgs(
                    seed=cur_seed,
                    z=z,
                    truncation_psi=cur_psi,
                    neutralize_w=neutralize_pose,
                    neutralize_strength=neutralize_strength,
                )
                info = self.landmark_detector.analyze(cgs_out)
                q = self.evaluate_replicate(cgs_out, analysis=info)
                if best_q is None or q["score"] > best_q["score"]:
                    best_cgs = cgs_out
                    best_q = q
                    best_info = info
                    used_seed = cur_seed
                if not filter_bad_replicates or q["passed"]:
                    break

            assert best_cgs is not None
            textures = self.color_head(best_cgs, canonicalize=canonicalize, analysis=best_info, use_superres=use_superres)
            if z is None:
                if len(self._cgs_cache) >= 24:
                    self._cgs_cache.pop(next(iter(self._cgs_cache)))
                self._cgs_cache[cgs_key] = (best_cgs, best_q, used_seed, textures, best_info)

        verts_cm = self.shape_head(
            best_cgs,
            shape_strength=shape_strength,
            fit_soma_pca=fit_soma_pca,
            canonicalize=canonicalize,
            analysis=best_info,
        )
        return {
            "vertices_cm": verts_cm,
            "delta_vertices_m": ((verts_cm - self.soma_mean) * 0.01).astype(np.float32),
            "triangles": self.triangles,
            "head_triangles": self.head_triangles,
            "uv_coords": self.uv_coords,
            "tri_uv_indices": self.tri_uv_indices,
            "head_tri_uv_indices": self.head_tri_uv_indices,
            "textures": textures,
            "cgs_out": best_cgs,
            "quality": best_q,
            "used_seed": used_seed,
        }


class MakeHumanEyesModel:
    """
    Loads MakeHuman `low-poly.obj` eyeballs and aligns the left and right eyeballs
    independently to the shaped character's 3D eye socket centers (`segment_eye_bags`).
    """

    def __init__(
        self,
        obj_path: Union[str, Path],
        tex_path: Union[str, Path],
        scale_m: float = 0.095,
    ):
        verts: List[List[float]] = []
        uvs: List[List[float]] = []
        faces_v: List[int] = []
        faces_uv: List[int] = []

        with open(obj_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if parts[0] == "v":
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif parts[0] == "vt":
                    uvs.append([float(parts[1]), float(parts[2])])
                elif parts[0] == "f":
                    poly_v, poly_uv = [], []
                    for tok in parts[1:]:
                        idx_parts = tok.split("/")
                        vi = int(idx_parts[0]) - 1
                        ti = int(idx_parts[1]) - 1 if len(idx_parts) > 1 and idx_parts[1] else 0
                        poly_v.append(vi)
                        poly_uv.append(ti)
                    for k in range(1, len(poly_v) - 1):
                        faces_v.extend([poly_v[0], poly_v[k], poly_v[k + 1]])
                        faces_uv.extend([poly_uv[0], poly_uv[k], poly_uv[k + 1]])

        v_arr = np.array(verts, dtype=np.float32) * float(scale_m)
        uv_arr = np.array(uvs, dtype=np.float32)

        # Correct MakeHuman's built-in lateral divergence (kappa angle ~4.5 deg) on v_arr
        # before building corners so both corneal apices/irises aim straight along +Z
        for side_sign in (1.0, -1.0):
            m_side = (v_arr[:, 0] * side_sign) > 0.0
            c_side = 0.5 * (v_arr[m_side].min(axis=0) + v_arr[m_side].max(axis=0))
            ang = math.radians(-4.5 * side_sign)
            ca, sa = math.cos(ang), math.sin(ang)
            R_y = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float32)
            v_arr[m_side] = (v_arr[m_side] - c_side) @ R_y.T + c_side

        corner_pos = v_arr[faces_v]
        corner_uv = uv_arr[faces_uv]

        tris = np.array(faces_v, dtype=np.int32).reshape(-1, 3)
        v0 = v_arr[tris[:, 0]]
        v1 = v_arr[tris[:, 1]]
        v2 = v_arr[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        vn = np.zeros_like(v_arr)
        np.add.at(vn, tris[:, 0], fn)
        np.add.at(vn, tris[:, 1], fn)
        np.add.at(vn, tris[:, 2], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

        self.base_corner_pos = corner_pos
        self.corner_normals = vn[faces_v]
        self.corner_uv = corner_uv
        self.left_mask = corner_pos[:, 0] > 0.0
        self.right_mask = ~self.left_mask
        l_pts = corner_pos[self.left_mask]
        r_pts = corner_pos[self.right_mask]
        self.left_center = 0.5 * (l_pts.min(axis=0) + l_pts.max(axis=0))
        self.right_center = 0.5 * (r_pts.min(axis=0) + r_pts.max(axis=0))
        self.left_x_span = float(l_pts[:, 0].max() - l_pts[:, 0].min())
        self.right_x_span = float(r_pts[:, 0].max() - r_pts[:, 0].min())
        self.left_z_half = 0.5 * float(l_pts[:, 2].max() - l_pts[:, 2].min())
        self.right_z_half = 0.5 * float(r_pts[:, 2].max() - r_pts[:, 2].min())

        self.eye_texture_u8 = np.asarray(Image.open(tex_path).convert("RGB"), dtype=np.uint8)

    def get_aligned_eyeballs(
        self,
        body_vertices_m: np.ndarray,
        left_eye_bag_idx: np.ndarray,
        right_eye_bag_idx: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Aligns and dynamically scales the left and right MakeHuman eyeballs directly to
        the shaped character's 3D eyelid rim openings so the sclera fills both inner and
        outer corners flush with zero socket gap on every replicate.
        Returns `(corner_positions_m, corner_normals, corner_uvs)`.
        """
        pos = self.base_corner_pos.copy()
        for mask, idx, base_c, base_w, base_zh, side_sign in (
            (self.left_mask, left_eye_bag_idx, self.left_center, self.left_x_span, self.left_z_half, 1.0),
            (self.right_mask, right_eye_bag_idx, self.right_center, self.right_x_span, self.right_z_half, -1.0),
        ):
            eb = body_vertices_m[idx]
            z_max = float(eb[:, 2].max())
            # Isolate the front eyelid rim opening (excluding the deep recessed back pouch)
            rim = eb[eb[:, 2] >= z_max - 0.0115]
            if len(rim) < 6:
                rim = eb
            rim_cx = 0.5 * float(rim[:, 0].min() + rim[:, 0].max())
            rim_cy = 0.5 * float(rim[:, 1].min() + rim[:, 1].max())
            rim_w = max(float(rim[:, 0].max() - rim[:, 0].min()), 0.018)

            # Dynamically scale eyeball diameter to ~1.18x eyelid opening width so sclera fills corners
            s_eye = float(np.clip((rim_w * 1.18) / max(base_w, 1e-4), 0.96, 1.24))
            # Seat corneal apex flush (~0.6 mm behind front-most eyelid margin)
            target_z = (z_max - 0.0006) - (base_zh * s_eye)
            target_c = np.array([rim_cx - 0.0004 * side_sign, rim_cy, target_z], dtype=np.float32)

            pos[mask] = (pos[mask] - base_c) * s_eye + target_c

        return pos, self.corner_normals, self.corner_uv
