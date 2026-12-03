#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modular CGS-GAN + AdaIN Super-Resolution Visualization & Latent-Space Scroll Tool.

Lives inside `almaGAN/` and operates directly on:
  - Pre-trained CGS-GAN weights (default: `almaGAN/cgs_output/cgs_checkpoint_pose_expr.pt`)
  - Trained AdaIN SR Head weights (auto-detects `cgs_sr_head_2048.pt` or `cgs_sr_head_1024.pt`)

Modes (`--mode`):
  - `grid`   : Renders canonical-pose, neutral-expression identities as:
                 1) A native-resolution SR gallery (`vis_sr_gallery_<res>_<ts>.png`)
                 2) A side-by-side Bicubic vs. SR + zoomed pore comparison (`vis_sr_compare_<res>_<ts>.png`)
  - `scroll` : Smoothly scrolls through `w` latent space in a seamless closed loop at
               canonical frontal pose & neutral expression, exporting MP4 and/or GIF
               (plus optional `--live` interactive window).
  - `both`   : Runs both `grid` and `scroll` (default).

Example usage:
    python almaGAN/visualize_cgs_sr.py --mode both --psi 0.7
    python almaGAN/visualize_cgs_sr.py --mode scroll --side_by_side --num_anchors 8 --steps_per_anchor 20
    python almaGAN/visualize_cgs_sr.py --mode scroll --live
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except Exception:
    cv2 = None
    _HAS_CV2 = False

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from almagan.inference import CGSFaceModel  # noqa: E402
from training.train_sr_head import CGSAdaINSRHead  # noqa: E402


# ==============================================================================
# 1. MODEL LOADING & SINGLE-FRAME SR SYNTHESIS
# ==============================================================================

def _resolve_sr_ckpt(sr_ckpt: str, out_dir: Path) -> Path:
    if sr_ckpt:
        p = Path(sr_ckpt)
        if not p.is_file():
            raise FileNotFoundError(f"SR checkpoint not found: {p}")
        return p
    for name in ("cgs_sr_head_2048.pt", "cgs_sr_head_1024.pt"):
        cand = out_dir / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"No cgs_sr_head_2048.pt or cgs_sr_head_1024.pt found in {out_dir}. Pass --sr_ckpt explicitly."
    )


def load_cgs_and_sr(
    cgs_ckpt: str,
    sr_ckpt: str,
    device: torch.device,
) -> Tuple[CGSFaceModel, CGSAdaINSRHead, int]:
    cgs = CGSFaceModel(checkpoint_path=cgs_ckpt, device=str(device))
    sr_path = _resolve_sr_ckpt(sr_ckpt, Path(cgs_ckpt).resolve().parent)
    ck = torch.load(str(sr_path), map_location="cpu", weights_only=False)
    target_res = int(ck.get("target_res", 1024))
    sr = CGSAdaINSRHead(
        w_dim=int(ck.get("w_dim", cgs.w_dim)),
        base_ch=int(ck.get("base_ch", 64)),
        target_res=target_res,
        use_grad_checkpoint=False,
    )
    sd = ck.get("sr_ema_state_dict") or ck["sr_state_dict"]
    sr.load_state_dict(sd, strict=True)
    sr.eval().to(device)
    print(
        f"[VisSR] Loaded CGS ({cgs.img_res}px, pose_cond={cgs.pose_cond}, expr_cond={cgs.expr_cond}) "
        f"+ AdaIN SR Head ({sr_path.name}, target_res={target_res}, epoch={ck.get('epoch', '?')}) on {device}"
    )
    return cgs, sr, target_res


@torch.no_grad()
def map_canonical_w(
    cgs: CGSFaceModel,
    z: torch.Tensor,
    truncation_psi: float = 0.7,
) -> torch.Tensor:
    """Maps `z` `(B, z_dim)` to `w` `(B, w_dim)` locked at canonical frontal pose & neutral expression."""
    B = z.shape[0]
    p_can = cgs.canonical_pose.expand(B, -1, -1)
    e_can = cgs.canonical_expr.expand(B, -1)
    return cgs.G.mapping(
        z,
        pose_matrix=p_can,
        pose_cond_gate=1.0 if cgs.pose_cond else 0.0,
        expr_vec=e_can,
        expr_cond_gate=1.0 if cgs.expr_cond else 0.0,
        truncation_psi=truncation_psi,
    )


def _rnm_blend_np(n1_hw3: np.ndarray, n2_hw3: np.ndarray) -> np.ndarray:
    """Reoriented Normal Mapping (RNM) fusion of two unit normal maps `(H, W, 3)`."""
    tx, ty, tz = n1_hw3[:, :, 0:1], n1_hw3[:, :, 1:2], n1_hw3[:, :, 2:3] + 1.0
    ux, uy, uz = -n2_hw3[:, :, 0:1], -n2_hw3[:, :, 1:2], n2_hw3[:, :, 2:3]
    dot_tu = tx * ux + ty * uy + tz * uz
    inv_tz = 1.0 / np.maximum(tz, 1e-4)
    rx = tx * (dot_tu * inv_tz) - ux
    ry = ty * (dot_tu * inv_tz) - uy
    rz = tz * (dot_tu * inv_tz) - uz
    r_len = np.sqrt(rx * rx + ry * ry + rz * rz + 1e-8)
    return np.concatenate([rx / r_len, ry / r_len, rz / r_len], axis=-1).astype(np.float32)


@torch.no_grad()
def render_from_w(
    cgs: CGSFaceModel,
    sr: CGSAdaINSRHead,
    w: torch.Tensor,
    use_amp: bool = True,
    bg_rgb: Tuple[float, float, float] = (0.06, 0.07, 0.09),
    return_normal: bool = False,
) -> Tuple[np.ndarray, ...]:
    """
    Generates a single `(1, w_dim)` face at canonical pose/expression and runs the AdaIN SR Head.
    Returns `(bicubic_u8_hwc, sr_u8_hwc)` (or `(bicubic_u8_hwc, sr_u8_hwc, normal_u8_hwc)`
    when `return_normal=True`) at `sr.target_res x sr.target_res`.
    """
    dev = w.device
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(use_amp and dev.type == "cuda")):
        out = cgs.G.forward_w(w, noise_mode="const")
        rgb_512 = out["rgb"].float().clamp(0.0, 1.0)
        dn_512 = out["detail_normal_delta"].float()
        op_512 = out["opacity"].float().clamp(0.0, 1.0)
        sr_hr, dn_hr = sr(rgb_512, w=w.float(), dn_512=dn_512, opacity_512=op_512, noise_mode="const")

    H_hr = sr_hr.shape[2]
    bic_hr = F.interpolate(rgb_512, size=(H_hr, H_hr), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    op_hr = F.interpolate(op_512, size=(H_hr, H_hr), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    bg = torch.tensor(bg_rgb, device=dev, dtype=torch.float32).view(1, 3, 1, 1)

    bic_comp = (bic_hr * op_hr + bg * (1.0 - op_hr))[0].permute(1, 2, 0).cpu().numpy()
    sr_comp = (sr_hr.float() * op_hr + bg * (1.0 - op_hr))[0].permute(1, 2, 0).cpu().numpy()
    bic_u8 = np.clip(np.round(bic_comp * 255.0), 0, 255).astype(np.uint8)
    sr_u8 = np.clip(np.round(sr_comp * 255.0), 0, 255).astype(np.uint8)
    if not return_normal:
        return bic_u8, sr_u8

    # Build crisp 1024/2048px 3D normal map: macro Gaussian surface normal + RNM super-resolved detail normal + meso pores
    mu = out["mu_xyz"][0].float()  # (3, 512, 512)
    du = mu[:, :, 2:] - mu[:, :, :-2]
    dv = mu[:, 2:, :] - mu[:, :-2, :]
    du = F.pad(du, (1, 1, 0, 0), mode="replicate")
    dv = F.pad(dv, (0, 0, 1, 1), mode="replicate")
    # Outward face normal pointing +Z toward camera (mu_y increases downward in CGS UV)
    n_macro_512 = torch.cross(du, dv, dim=0)
    if float(n_macro_512[2].mean().item()) < 0.0:
        n_macro_512 = -n_macro_512
    n_macro_512 = F.normalize(n_macro_512, dim=0, eps=1e-6).unsqueeze(0)
    n_macro_hr = F.normalize(
        F.interpolate(n_macro_512, size=(H_hr, H_hr), mode="bilinear", align_corners=False), dim=1, eps=1e-6
    )[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)

    dn_np = dn_hr[0].float().permute(1, 2, 0).cpu().numpy().astype(np.float32)
    dx_d = np.clip(dn_np[:, :, 0] * 1.35, -0.55, 0.55)
    dy_d = np.clip(dn_np[:, :, 1] * 1.35, -0.55, 0.55)
    dz_d = np.sqrt(np.maximum(1.0 - (dx_d * dx_d + dy_d * dy_d), 0.20))
    n_det = np.stack([dx_d, dy_d, dz_d], axis=-1).astype(np.float32)

    # Photometric pore meso-normal from super-resolved albedo
    sr_np = sr_hr[0].float().permute(1, 2, 0).cpu().numpy().astype(np.float32)
    lum = 0.299 * sr_np[:, :, 0] + 0.587 * sr_np[:, :, 1] + 0.114 * sr_np[:, :, 2]
    if _HAS_CV2:
        lum_blur = cv2.GaussianBlur(lum, (11, 11), 2.5)
    else:
        lum_blur = lum
    hp = lum - lum_blur
    gy_m, gx_m = np.gradient(hp)
    mx = np.clip(-gx_m * 2.2, -0.32, 0.32)
    my = np.clip(gy_m * 2.2, -0.32, 0.32)
    mz = np.sqrt(np.maximum(1.0 - (mx * mx + my * my), 0.25))
    n_meso = np.stack([mx, my, mz], axis=-1).astype(np.float32)

    n_fused = _rnm_blend_np(_rnm_blend_np(n_macro_hr, n_det), n_meso)
    n_rgb = np.clip(0.5 + 0.5 * n_fused, 0.0, 1.0)
    op_np = op_hr[0, 0].cpu().numpy()[:, :, None]
    bg_np = np.array(bg_rgb, dtype=np.float32).reshape(1, 1, 3)
    norm_comp = n_rgb * op_np + bg_np * (1.0 - op_np)
    norm_u8 = np.clip(np.round(norm_comp * 255.0), 0, 255).astype(np.uint8)
    return bic_u8, sr_u8, norm_u8


# ==============================================================================
# 2. STATIC SR GALLERY & BICUBIC-VS-SR COMPARISON GRID
# ==============================================================================

def render_sr_grids(
    cgs: CGSFaceModel,
    sr: CGSAdaINSRHead,
    target_res: int,
    out_dir: Path,
    count: int = 4,
    seed: int = 20261202,
    psi: float = 0.7,
    ts: str = "",
) -> Tuple[Path, Path]:
    dev = next(sr.parameters()).device
    rng = torch.Generator(device=dev).manual_seed(int(seed))
    z_all = torch.randn((count, cgs.z_dim), generator=rng, device=dev, dtype=torch.float32)
    w_all = map_canonical_w(cgs, z_all, truncation_psi=psi)

    bic_list: List[np.ndarray] = []
    sr_list: List[np.ndarray] = []
    t0 = time.time()
    for i in range(count):
        b_u8, s_u8 = render_from_w(cgs, sr, w_all[i : i + 1])
        bic_list.append(b_u8)
        sr_list.append(s_u8)

    # 1) Pure native-res SR gallery (2x2 for 4, 4xN otherwise)
    cols = 2 if count == 4 else min(4, count)
    rows = (count + cols - 1) // cols
    tile_gal = min(target_res, 1024)
    gallery = Image.new("RGB", (cols * tile_gal, rows * tile_gal), (15, 18, 23))
    for i, s_u8 in enumerate(sr_list):
        r, c = divmod(i, cols)
        im = Image.fromarray(s_u8, mode="RGB")
        if im.size[0] != tile_gal:
            im = im.resize((tile_gal, tile_gal), Image.Resampling.LANCZOS)
        gallery.paste(im, (c * tile_gal, r * tile_gal))
    gal_path = out_dir / f"vis_sr_gallery_{target_res}_{ts}.png"
    gallery.save(str(gal_path))

    # 2) Side-by-side Bicubic vs SR + zoomed eye/nose/pore crops
    tile_cmp = 384
    crop_sz = min(256, target_res // 3)
    cy0 = int(target_res * 0.34)
    cx0 = int(target_res * 0.37)
    cmp_img = Image.new("RGB", (tile_cmp * 4, tile_cmp * count + 30), (15, 18, 23))
    draw = ImageDraw.Draw(cmp_img)
    draw.text(
        (12, 8),
        f"CGS-GAN + AdaIN SR ({target_res}px, Canonical Pose & Neutral Expr, psi={psi:.2f}) | "
        f"Bicubic Full | SR Full | Bicubic Zoom | SR Zoom",
        fill=(225, 232, 240),
    )
    for i in range(count):
        b_u8, s_u8 = bic_list[i], sr_list[i]
        b_crop = b_u8[cy0 : cy0 + crop_sz, cx0 : cx0 + crop_sz]
        s_crop = s_u8[cy0 : cy0 + crop_sz, cx0 : cx0 + crop_sz]
        row_y = 30 + i * tile_cmp
        for col_idx, arr in enumerate((b_u8, s_u8, b_crop, s_crop)):
            resamp = Image.Resampling.NEAREST if col_idx >= 2 else Image.Resampling.LANCZOS
            pil = Image.fromarray(arr, mode="RGB").resize((tile_cmp, tile_cmp), resamp)
            cmp_img.paste(pil, (col_idx * tile_cmp, row_y))
    cmp_path = out_dir / f"vis_sr_compare_{target_res}_{ts}.png"
    cmp_img.save(str(cmp_path))

    print(f"[VisSR] Saved {count}-face grids ({time.time() - t0:.1f}s):\n  Gallery: {gal_path}\n  Compare: {cmp_path}")
    return gal_path, cmp_path


# ==============================================================================
# 3. SMOOTH CLOSED-LOOP LATENT-SPACE SCROLL (CANONICAL POSE & EXPRESSION)
# ==============================================================================

def _build_closed_w_path(
    cgs: CGSFaceModel,
    num_anchors: int,
    steps_per_anchor: int,
    seed: int,
    psi: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Samples `num_anchors` identities at canonical pose/expression and creates a smooth
    cosine-eased closed-loop path in `w`-space (`w_0 -> w_1 -> ... -> w_{K-1} -> w_0`).
    """
    rng = torch.Generator(device=device).manual_seed(int(seed))
    z_anchors = torch.randn((num_anchors, cgs.z_dim), generator=rng, device=device, dtype=torch.float32)
    w_anchors = map_canonical_w(cgs, z_anchors, truncation_psi=psi)  # (K, w_dim)

    w_frames: List[torch.Tensor] = []
    for k in range(num_anchors):
        w0 = w_anchors[k : k + 1]
        w1 = w_anchors[(k + 1) % num_anchors : (k + 1) % num_anchors + 1]
        for s in range(steps_per_anchor):
            t_lin = float(s) / float(steps_per_anchor)
            # Cosine ease-in-out for smooth, natural dwell near each anchor identity
            t_ease = 0.5 * (1.0 - math.cos(math.pi * t_lin))
            w_frames.append(torch.lerp(w0, w1, t_ease))
    return torch.cat(w_frames, dim=0)


def render_latent_scroll(
    cgs: CGSFaceModel,
    sr: CGSAdaINSRHead,
    target_res: int,
    out_dir: Path,
    num_anchors: int = 6,
    steps_per_anchor: int = 16,
    fps: int = 24,
    seed: int = 20261202,
    psi: float = 0.7,
    side_by_side: bool = False,
    wipe_normal: bool = False,
    video_res: int = 768,
    save_gif: bool = True,
    live: bool = False,
    ts: str = "",
) -> Tuple[Optional[Path], Optional[Path]]:
    dev = next(sr.parameters()).device
    w_path = _build_closed_w_path(cgs, num_anchors, steps_per_anchor, seed, psi, dev)
    n_frames = w_path.shape[0]
    out_w = (video_res * 2) if (side_by_side and not wipe_normal) else video_res
    out_h = video_res
    file_tag = "wipe_normal" if wipe_normal else "latent_scroll"

    mp4_path: Optional[Path] = None
    writer = None
    if _HAS_CV2 and not live:
        mp4_path = out_dir / f"vis_sr_{file_tag}_{target_res}_{ts}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(mp4_path), fourcc, float(fps), (out_w, out_h))

    gif_frames: List[Image.Image] = []
    gif_res = min(512, video_res)
    gif_w = (gif_res * 2) if (side_by_side and not wipe_normal) else gif_res

    mode_label = (
        f"RGB <-> 3D Normal Wipe {target_res}px"
        if wipe_normal
        else ("Bicubic | SR" if side_by_side else f"SR {target_res}px")
    )
    print(f"[VisSR] Scrolling {n_frames} frames ({num_anchors} anchors x {steps_per_anchor} steps @ {fps}fps, {mode_label})...")
    t0 = time.time()

    idx = 0
    paused = False
    while True:
        if wipe_normal:
            b_u8, s_u8, n_u8 = render_from_w(cgs, sr, w_path[idx : idx + 1], return_normal=True)
            s_pil = Image.fromarray(s_u8, mode="RGB").resize((video_res, video_res), Image.Resampling.LANCZOS)
            n_pil = Image.fromarray(n_u8, mode="RGB").resize((video_res, video_res), Image.Resampling.LANCZOS)
            s_arr = np.asarray(s_pil, dtype=np.uint8)
            n_arr = np.asarray(n_pil, dtype=np.uint8)
            # Smooth sinusoidal wipe sweeping cleanly across the face (2 full cycles per loop)
            phase = 2.0 * math.pi * 2.0 * (float(idx) / float(max(1, n_frames)))
            wipe_frac = 0.50 + 0.36 * math.sin(phase)
            x_wipe = int(round(wipe_frac * video_res))
            comp = s_arr.copy()
            comp[:, x_wipe:] = n_arr[:, x_wipe:]
            # Crisp 2px wipe divider line
            x0 = max(0, x_wipe - 1)
            x1 = min(video_res, x_wipe + 1)
            comp[:, x0:x1] = np.array([235, 245, 255], dtype=np.uint8)
            frame_pil = Image.fromarray(comp, mode="RGB")
            d = ImageDraw.Draw(frame_pil)
            d.text((12, 10), f"AdaIN SR {target_res}px RGB", fill=(230, 238, 248))
            d.text((video_res - 185, 10), f"{target_res}px 3D Normal Map", fill=(195, 195, 255))
        elif side_by_side:
            b_u8, s_u8 = render_from_w(cgs, sr, w_path[idx : idx + 1])
            b_pil = Image.fromarray(b_u8, mode="RGB").resize((video_res, video_res), Image.Resampling.LANCZOS)
            s_pil = Image.fromarray(s_u8, mode="RGB").resize((video_res, video_res), Image.Resampling.LANCZOS)
            frame_pil = Image.new("RGB", (out_w, out_h), (15, 18, 23))
            frame_pil.paste(b_pil, (0, 0))
            frame_pil.paste(s_pil, (video_res, 0))
            d = ImageDraw.Draw(frame_pil)
            d.text((12, 10), "Bicubic 512 -> HR", fill=(220, 225, 235))
            d.text((video_res + 12, 10), f"AdaIN SR {target_res}px (Canonical)", fill=(160, 240, 190))
        else:
            b_u8, s_u8 = render_from_w(cgs, sr, w_path[idx : idx + 1])
            frame_pil = Image.fromarray(s_u8, mode="RGB")
            if frame_pil.size[0] != video_res:
                frame_pil = frame_pil.resize((video_res, video_res), Image.Resampling.LANCZOS)
            d = ImageDraw.Draw(frame_pil)
            d.text(
                (12, 10),
                f"CGS-GAN + AdaIN SR {target_res}px | Frame {idx + 1:03d}/{n_frames:03d}",
                fill=(220, 228, 238),
            )

        frame_np = np.asarray(frame_pil, dtype=np.uint8)

        if live and _HAS_CV2:
            cv2.imshow("CGS-GAN + AdaIN SR Latent Scroll (Space=Pause, A/D=Step, Q=Quit)", frame_np[:, :, ::-1])
            key = cv2.waitKey(max(1, int(1000 / max(1, fps)))) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            elif key == ord("d"):
                idx = (idx + 1) % n_frames
            elif key == ord("a"):
                idx = (idx - 1) % n_frames
            elif not paused:
                idx = (idx + 1) % n_frames
            continue

        if writer is not None:
            writer.write(frame_np[:, :, ::-1])
        if save_gif and (idx % 2 == 0):
            gif_frames.append(frame_pil.resize((gif_w, gif_res), Image.Resampling.LANCZOS))

        idx += 1
        if idx % 20 == 0 or idx == n_frames:
            print(f"  [{idx:03d}/{n_frames:03d}] elapsed {time.time() - t0:.1f}s")
        if idx >= n_frames:
            break

    if live and _HAS_CV2:
        cv2.destroyAllWindows()
        return None, None

    if writer is not None:
        writer.release()

    gif_path: Optional[Path] = None
    if save_gif and gif_frames:
        gif_path = out_dir / f"vis_sr_{file_tag}_{target_res}_{ts}.gif"
        gif_frames[0].save(
            str(gif_path),
            save_all=True,
            append_images=gif_frames[1:],
            duration=int(1000 / max(1, fps // 2)),
            loop=0,
            optimize=False,
        )

    print(
        f"[VisSR] Latent scroll finished ({time.time() - t0:.1f}s):\n"
        f"  MP4: {mp4_path}\n  GIF: {gif_path}"
    )
    return mp4_path, gif_path


# ==============================================================================
# 4. CLI ENTRYPOINT
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize CGS-GAN + AdaIN SR Head & latent-space scrolling.")
    parser.add_argument("--cgs_ckpt", type=str, default="almaGAN/cgs_output/cgs_checkpoint_pose_expr.pt")
    parser.add_argument("--sr_ckpt", type=str, default="", help="Optional explicit SR checkpoint path.")
    parser.add_argument("--out_dir", type=str, default="almaGAN/cgs_output/vis_sr")
    parser.add_argument("--mode", type=str, default="both", choices=["grid", "scroll", "wipe", "both"])
    parser.add_argument("--count", type=int, default=4, help="Number of faces in static grid mode.")
    parser.add_argument("--num_anchors", type=int, default=6, help="Number of anchor identities in scroll mode.")
    parser.add_argument("--steps_per_anchor", type=int, default=16, help="Interpolation steps between anchors.")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--video_res", type=int, default=768, help="Output height (pixels) for scroll MP4.")
    parser.add_argument("--side_by_side", action="store_true", help="Show Bicubic | SR side-by-side in scroll mode.")
    parser.add_argument("--wipe_normal", action="store_true", help="Animate a vertical RGB <-> 3D Normal wipe.")
    parser.add_argument("--no_gif", action="store_true", help="Skip animated GIF export (MP4 only).")
    parser.add_argument("--live", action="store_true", help="Open interactive OpenCV window for live latent scrolling.")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--psi", type=float, default=0.7)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")

    cgs, sr, target_res = load_cgs_and_sr(args.cgs_ckpt, args.sr_ckpt, device)

    if args.mode in ("grid", "both"):
        render_sr_grids(
            cgs, sr, target_res, out_dir,
            count=args.count, seed=args.seed, psi=args.psi, ts=ts,
        )

    if args.mode in ("scroll", "wipe", "both"):
        render_latent_scroll(
            cgs, sr, target_res, out_dir,
            num_anchors=args.num_anchors,
            steps_per_anchor=args.steps_per_anchor,
            fps=args.fps,
            seed=args.seed,
            psi=args.psi,
            side_by_side=args.side_by_side,
            wipe_normal=(args.wipe_normal or args.mode == "wipe"),
            video_res=args.video_res,
            save_gif=(not args.no_gif),
            live=args.live,
            ts=ts,
        )


if __name__ == "__main__":
    main()
