#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CGS-GAN: 3D Consistent Gaussian Splatting GAN for High-Resolution Human Heads
==============================================================================
Pure Adversarial Multi-View 3D Gaussian Architecture (No VAE / No Encoder) with:
  1. Decoupled Coarse Mesh (`mu_xyz`) + High-Frequency Tangent Detail-Normal UV Map:
       - Keeps the ray-marching 3D geometry (`mu_xyz`) locked to a smooth 8x8 control
         grid so silhouettes and 3D depth never self-intersect or crumple.
       - Extracts a bounded, zero-mean high-frequency tangent-space normal perturbation
         (`detail_normal_delta`, max tilt ~2.6 deg) from the high-pass band of `raw[:, 3:5]`
         plus fine albedo micro-relief, applying it strictly to Spherical Harmonics +
         Blinn-Phong shading and exporting full-res tangent & object-space Normal UV PNGs.
  2. Spatially Varying T-Zone Specular & PBR Roughness UV Maps (`specular_uv`, `roughness_uv`):
       - Anchors specular reflectance to an anatomical T-zone prior (wet cornea/tear film,
         glossy lip vermilion, nose bridge/tip, forehead T-zone; matte cheeks/jaw) and
         modulates both specular intensity and Blinn-Phong shininess exponent per texel.
  3. Automatic Full-Resolution PBR UV Map & Registered `.obj` Mesh Exporter:
       - Exports `albedo_uv.png`, `normal_tangent_uv.png`, `normal_object_uv.png`,
         `specular_uv.png`, `roughness_uv.png`, `opacity_uv.png`, and a UV-mapped
         `canonical_head_mesh.obj` into `<output_dir>/pbr_uv_maps/` at native `tex_res`
         (256x256 or 512x512), while keeping 100% checkpoint compatibility.
  4. Monotonic `LeakyReLU(0.2)`, Per-Channel RMS & Outlier-Safe Pose Balancing:
       - Eliminates `SiLU` level-set contour rings and prevents extreme pitch/yaw outliers
         from corrupting frontal latent codes `z`.
"""

from __future__ import annotations

import argparse
import base64
import zlib
import copy
import io
import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils import spectral_norm
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ==============================================================================
# 1. POSE PARSING, FOREGROUND MASK EXTRACTION, 3D SCAFFOLD & NUMPY SH LIGHTING
# ==============================================================================

MODEL_SIZE_PRESETS: Dict[str, Dict[str, int]] = {
    "tiny":   {"base_ch": 32,  "d_base_ch": 32,  "z_dim": 64,  "w_dim": 64,  "map_depth": 2},
    "small":  {"base_ch": 48,  "d_base_ch": 48,  "z_dim": 96,  "w_dim": 96,  "map_depth": 3},
    "base":   {"base_ch": 64,  "d_base_ch": 64,  "z_dim": 128, "w_dim": 128, "map_depth": 3},
    "large":  {"base_ch": 96,  "d_base_ch": 96,  "z_dim": 192, "w_dim": 192, "map_depth": 4},
    "xlarge": {"base_ch": 128, "d_base_ch": 128, "z_dim": 256, "w_dim": 256, "map_depth": 6},
}


def resolve_model_capacity_args(args: argparse.Namespace) -> argparse.Namespace:
    preset_name = getattr(args, "model_size", "base").lower().strip()
    preset = MODEL_SIZE_PRESETS.get(preset_name, MODEL_SIZE_PRESETS["base"])

    base_ch = args.base_ch if getattr(args, "base_ch", 0) > 0 else preset["base_ch"]
    d_base_ch = args.d_base_ch if getattr(args, "d_base_ch", 0) > 0 else preset["d_base_ch"]
    z_dim = args.z_dim if getattr(args, "z_dim", 0) > 0 else preset["z_dim"]
    w_dim = args.w_dim if getattr(args, "w_dim", 0) > 0 else preset["w_dim"]
    map_depth = args.map_depth if getattr(args, "map_depth", 0) > 0 else preset["map_depth"]

    width_mult = float(getattr(args, "width_mult", 1.0))
    if abs(width_mult - 1.0) > 1e-4:
        base_ch = max(16, int(round((base_ch * width_mult) / 8.0) * 8))
        d_base_ch = max(16, int(round((d_base_ch * width_mult) / 8.0) * 8))

    args.base_ch = int(base_ch)
    args.d_base_ch = int(d_base_ch)
    args.z_dim = int(z_dim)
    args.w_dim = int(w_dim)
    args.map_depth = max(2, int(map_depth))
    return args


CANONICAL_NEUTRAL_EXPR: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


@dataclass
class PoseMeta:
    matrix_4x4: np.ndarray
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    source_image: str = ""
    crop_box: Tuple[int, int, int] = (256, 256, 256)
    expr_4d: Tuple[float, float, float, float] = CANONICAL_NEUTRAL_EXPR
    has_expr: bool = False


def rotation_matrix_to_euler_deg(R: np.ndarray) -> Tuple[float, float, float]:
    sy = math.sqrt(float(R[0, 0] ** 2 + R[1, 0] ** 2))
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(-R[2, 0]), sy)
        roll = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        pitch = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        yaw = math.atan2(float(-R[2, 0]), sy)
        roll = 0.0
    return (
        float(np.clip(math.degrees(yaw), -75.0, 75.0)),
        float(np.clip(math.degrees(pitch), -60.0, 60.0)),
        float(np.clip(math.degrees(roll), -60.0, 60.0)),
    )


def euler_deg_to_pose_matrix(
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    tx: float = 0.0,
    ty: float = 0.0,
    tz: float = -70.0,
) -> np.ndarray:
    yr = math.radians(float(yaw_deg))
    pr = math.radians(float(pitch_deg))
    rr = math.radians(float(roll_deg))
    cy, sy = math.cos(yr), math.sin(yr)
    cp, sp = math.cos(pr), math.sin(pr)
    cr, sr = math.cos(rr), math.sin(rr)

    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = Rz @ Ry @ Rx
    M[0, 3] = float(tx)
    M[1, 3] = float(ty)
    M[2, 3] = float(tz)
    return M


def mirror_pose_matrix_3d(M: np.ndarray) -> np.ndarray:
    S = np.diag([-1.0, 1.0, 1.0]).astype(np.float32)
    M_out = M.copy().astype(np.float32)
    M_out[:3, :3] = S @ M_out[:3, :3] @ S
    M_out[0, 3] = -M_out[0, 3]
    return M_out


def rotate_pose_matrix_inplane_3d(M: np.ndarray, delta_roll_deg: float) -> np.ndarray:
    rad = math.radians(float(delta_roll_deg))
    c, s = math.cos(rad), math.sin(rad)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    M_out = M.copy().astype(np.float32)
    M_out[:3, :3] = Rz @ M_out[:3, :3]
    return M_out


def parse_pose_txt(txt_path: Optional[str]) -> Optional[PoseMeta]:
    if not txt_path or not os.path.exists(txt_path):
        return None
    try:
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip()]
        if len(lines) < 4:
            return None
        rows = []
        for i in range(4):
            parts = [float(x) for x in lines[i].replace(",", " ").split()]
            if len(parts) != 4:
                return None
            rows.append(parts)
        mat = np.array(rows, dtype=np.float32)
        R = mat[:3, :3].copy()
        for c in range(3):
            norm = float(np.linalg.norm(R[:, c]))
            if norm > 1e-6:
                R[:, c] /= norm
        yaw, pitch, roll = rotation_matrix_to_euler_deg(R)
        src_img = lines[4] if len(lines) >= 5 else ""
        crop_box = (256, 256, 256)
        if len(lines) >= 6:
            cparts = [int(float(x)) for x in lines[5].replace(",", " ").split()]
            if len(cparts) >= 3:
                crop_box = (cparts[0], cparts[1], cparts[2])
        expr_4d = CANONICAL_NEUTRAL_EXPR
        has_expr = False
        if len(lines) >= 7 and lines[6].lower().startswith("expr:"):
            eparts = [float(x) for x in lines[6].split(":", 1)[1].replace(",", " ").split()]
            if len(eparts) >= 4:
                expr_4d = (eparts[0], eparts[1], eparts[2], eparts[3])
                has_expr = True
        return PoseMeta(mat, yaw, pitch, roll, src_img, crop_box, expr_4d=expr_4d, has_expr=has_expr)
    except Exception:
        return None


def estimate_pose_from_mask_and_rgb(img_u8: np.ndarray, fg_mask: np.ndarray, name: str = "") -> PoseMeta:
    ys, xs = np.where(fg_mask > 0.35)
    if len(xs) < 32:
        return PoseMeta(euler_deg_to_pose_matrix(0.0, 0.0, 0.0), 0.0, 0.0, 0.0, name)
    h, w = fg_mask.shape
    cx = float(np.mean(xs)) / float(w) - 0.5
    cy = float(np.mean(ys)) / float(h) - 0.5
    yaw = float(np.clip(-cx * 42.0, -25.0, 25.0))
    pitch = float(np.clip(cy * 32.0, -20.0, 20.0))
    return PoseMeta(euler_deg_to_pose_matrix(yaw, pitch, 0.0), yaw, pitch, 0.0, name)


def save_pose_txt(txt_path: str, pose_meta: PoseMeta) -> None:
    """Writes a 7-line pose + expression .txt file compatible with `parse_pose_txt`."""
    mat = pose_meta.matrix_4x4
    lines = [
        f"{mat[r, 0]:.6f} {mat[r, 1]:.6f} {mat[r, 2]:.6f} {mat[r, 3]:.6f}"
        for r in range(4)
    ]
    lines.append(pose_meta.source_image or os.path.basename(txt_path))
    cb = pose_meta.crop_box
    lines.append(f"{cb[0]},{cb[1]},{cb[2]}")
    e = pose_meta.expr_4d
    lines.append(f"expr: {e[0]:.5f},{e[1]:.5f},{e[2]:.5f},{e[3]:.5f}")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def estimate_expr_with_mediapipe_landmarks(lms) -> Tuple[float, float, float, float]:
    """
    Computes a scale-invariant 4D expression vector centered at canonical neutral `(0, 0, 0, 0)`:
      [0] mouth_open  (0 = closed lips, >0.5 = open mouth / teeth visible)
      [1] smile_width (0 = neutral mouth width, >0.5 = wide smile)
      [2] eye_open    (0 = naturally open eyes, < -0.8 = squinted/closed)
      [3] brow_height (0 = relaxed brows, >0.5 = raised brows)
    """
    def p2(idx: int) -> np.ndarray:
        lm = lms[idx]
        return np.array([float(lm.x), float(lm.y)], dtype=np.float32)

    iod = max(float(np.linalg.norm(p2(263) - p2(33))), 1e-4)
    mouth_h = float(np.linalg.norm(p2(13) - p2(14))) / iod
    mouth_w = float(np.linalg.norm(p2(61) - p2(291))) / iod
    eye_h = 0.5 * (float(np.linalg.norm(p2(159) - p2(145))) + float(np.linalg.norm(p2(386) - p2(374)))) / iod
    brow_h = 0.5 * (float(np.linalg.norm(p2(105) - p2(159))) + float(np.linalg.norm(p2(334) - p2(386)))) / iod

    m_open = float(np.clip((mouth_h - 0.040) / 0.140, -1.0, 2.5))
    smile = float(np.clip((mouth_w - 0.580) / 0.120, -1.5, 2.0))
    eye_o = float(np.clip((eye_h - 0.155) / 0.045, -2.0, 1.5))
    brow = float(np.clip((brow_h - 0.165) / 0.055, -1.5, 1.5))
    return (m_open, smile, eye_o, brow)


def estimate_pose_with_mediapipe_landmarks(lms, img_name: str = "", crop_res: int = 256) -> PoseMeta:
    def pt3(idx: int) -> np.ndarray:
        lm = lms[idx]
        return np.array([float(lm.x), -float(lm.y), -float(lm.z)], dtype=np.float32)

    vx = 0.60 * (pt3(263) - pt3(33)) + 0.40 * (pt3(454) - pt3(234))
    ux = vx / max(1e-6, float(np.linalg.norm(vx)))

    vy_raw = 0.55 * (pt3(10) - pt3(152)) + 0.45 * (pt3(168) - pt3(152))
    vy = vy_raw - float(np.dot(vy_raw, ux)) * ux
    uy = vy / max(1e-6, float(np.linalg.norm(vy)))

    uz = np.cross(ux, uy)
    uz = uz / max(1e-6, float(np.linalg.norm(uz)))
    uy = np.cross(uz, ux)

    R = np.column_stack([ux, uy, uz]).astype(np.float32)
    yaw, pitch, roll = rotation_matrix_to_euler_deg(R)
    mat = euler_deg_to_pose_matrix(yaw, pitch, roll)
    expr_4d = estimate_expr_with_mediapipe_landmarks(lms)
    return PoseMeta(mat, yaw, pitch, roll, img_name, (crop_res, crop_res, crop_res), expr_4d=expr_4d, has_expr=True)


def ensure_mediapipe_pose_txt_files(
    img_paths: List[str],
    txt_map: Dict[str, str],
    require_expr: bool = False,
) -> None:
    missing_paths: List[str] = []
    for p in img_paths:
        direct_txt = os.path.splitext(p)[0] + ".txt"
        stem = os.path.splitext(os.path.basename(p))[0]
        cand_txt = direct_txt if os.path.exists(direct_txt) else txt_map.get(stem)
        if not cand_txt or not os.path.exists(cand_txt):
            missing_paths.append(p)
        elif require_expr:
            pm = parse_pose_txt(cand_txt)
            if pm is None or not pm.has_expr:
                missing_paths.append(p)

    if not missing_paths:
        return

    mp_tasks_landmarker = None
    mp_face_mesh = None
    mp_mod = None
    try:
        import mediapipe as mp
        mp_mod = mp
        # 1. Prefer modern MediaPipe Tasks FaceLandmarker using `face_landmarker.task` (cwd or repo)
        task_candidates = [
            os.path.abspath("face_landmarker.task"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task"),
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "face_landmarker.task"),
        ]
        task_path = next((tc for tc in task_candidates if os.path.isfile(tc)), None)
        if task_path is not None and hasattr(mp, "tasks"):
            try:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision
                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=task_path),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=0.20,
                    min_face_presence_confidence=0.20,
                    min_tracking_confidence=0.20,
                )
                mp_tasks_landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
                print(f"[PoseCache] Using MediaPipe Tasks FaceLandmarker: {task_path}")
            except Exception as exc_t:
                print(f"[PoseCache][DEBUG] MediaPipe Tasks FaceLandmarker init failed ({task_path}): {exc_t!r}")
        else:
            print(
                f"[PoseCache][DEBUG] face_landmarker.task not found or mp.tasks unavailable "
                f"(checked: {task_candidates}, mp_version={getattr(mp, '__version__', 'unknown')})"
            )

        # 2. Secondary fallback: legacy mp.solutions.face_mesh
        if mp_tasks_landmarker is None:
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
                mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.20,
                )
                print("[PoseCache] Using legacy mediapipe.solutions.face_mesh.FaceMesh")
            else:
                print(
                    f"[PoseCache][DEBUG] Neither FaceLandmarker nor mp.solutions.face_mesh is active "
                    f"(mediapipe {getattr(mp, '__version__', 'unknown')}); will use geometric fallback!"
                )
    except Exception as exc:
        print(f"[PoseCache][DEBUG] MediaPipe import failed ({exc!r}); falling back to geometric estimator.")

    n_mp, n_fb = 0, 0
    debug_err_printed = 0
    print(f"[PoseCache] Generating {len(missing_paths)} missing pose/expr .txt files (one-time MediaPipe pass)...")
    for idx_m, p in enumerate(missing_paths):
        direct_txt = os.path.splitext(p)[0] + ".txt"
        try:
            pil_img = Image.open(p).convert("RGB")
            img_u8 = np.ascontiguousarray(np.asarray(pil_img, dtype=np.uint8))
        except Exception as exc_img:
            if debug_err_printed < 5:
                print(f"[PoseCache][DEBUG] Failed to open {p}: {exc_img!r}")
                debug_err_printed += 1
            continue

        pose_meta: Optional[PoseMeta] = None
        if mp_tasks_landmarker is not None and mp_mod is not None:
            try:
                mp_img = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=img_u8)
                res_t = mp_tasks_landmarker.detect(mp_img)
                if not getattr(res_t, "face_landmarks", None):
                    pad = max(16, img_u8.shape[0] // 4)
                    padded = np.ascontiguousarray(
                        cv2.copyMakeBorder(img_u8, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(118, 112, 108))
                    )
                    mp_pad = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=padded)
                    res_t = mp_tasks_landmarker.detect(mp_pad)
                if getattr(res_t, "face_landmarks", None):
                    pose_meta = estimate_pose_with_mediapipe_landmarks(
                        res_t.face_landmarks[0],
                        img_name=os.path.basename(p),
                        crop_res=img_u8.shape[0],
                    )
                    n_mp += 1
                elif debug_err_printed < 5:
                    print(f"[PoseCache][DEBUG] FaceLandmarker found 0 faces in {os.path.basename(p)}")
                    debug_err_printed += 1
            except Exception as exc_det:
                if debug_err_printed < 5:
                    print(f"[PoseCache][DEBUG] FaceLandmarker error on {os.path.basename(p)}: {exc_det!r}")
                    debug_err_printed += 1
        elif mp_face_mesh is not None:
            try:
                res_mp = mp_face_mesh.process(img_u8)
                if not getattr(res_mp, "multi_face_landmarks", None):
                    pad = max(16, img_u8.shape[0] // 4)
                    padded = cv2.copyMakeBorder(
                        img_u8, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(118, 112, 108)
                    )
                    res_mp = mp_face_mesh.process(padded)
                if getattr(res_mp, "multi_face_landmarks", None):
                    pose_meta = estimate_pose_with_mediapipe_landmarks(
                        res_mp.multi_face_landmarks[0].landmark,
                        img_name=os.path.basename(p),
                        crop_res=img_u8.shape[0],
                    )
                    n_mp += 1
            except Exception as exc_det:
                if debug_err_printed < 5:
                    print(f"[PoseCache][DEBUG] FaceMesh error on {os.path.basename(p)}: {exc_det!r}")
                    debug_err_printed += 1

        if pose_meta is None:
            fg_mask = extract_fg_mask_np(img_u8)
            pose_meta = estimate_pose_from_mask_and_rgb(img_u8, fg_mask, os.path.basename(p))
            n_fb += 1

        try:
            save_pose_txt(direct_txt, pose_meta)
        except Exception as exc_sv:
            if debug_err_printed < 5:
                print(f"[PoseCache][DEBUG] Failed saving {direct_txt}: {exc_sv!r}")
                debug_err_printed += 1

        if (idx_m + 1) % 500 == 0:
            print(f"[PoseCache] Progress: {idx_m + 1}/{len(missing_paths)} (MediaPipe={n_mp}, fallback={n_fb})")

    if mp_tasks_landmarker is not None:
        try:
            mp_tasks_landmarker.close()
        except Exception:
            pass
    if mp_face_mesh is not None:
        try:
            mp_face_mesh.close()
        except Exception:
            pass
    print(f"[PoseCache] Saved {n_mp + n_fb} .txt files ({n_mp} via MediaPipe FaceMesh, {n_fb} via fallback).")


def extract_fg_mask_np(img_u8: np.ndarray) -> np.ndarray:
    max_c = np.max(img_u8, axis=2)
    raw_mask = (max_c > 8).astype(np.uint8) * 255
    if np.mean(raw_mask > 0) > 0.94:
        corners = np.concatenate(
            [
                img_u8[-6:, :6].reshape(-1, 3),
                img_u8[-6:, -6:].reshape(-1, 3),
            ],
            axis=0,
        ).astype(np.float32)
        if float(np.std(corners)) < 12.0:
            bg_col = np.median(corners, axis=0).reshape(1, 1, 3)
            diff = np.linalg.norm(img_u8.astype(np.float32) - bg_col, axis=2)
            raw_mask = (diff > 14.0).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    raw_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(raw_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_cnt = max(contours, key=cv2.contourArea)
        filled_mask = np.zeros_like(raw_mask)
        cv2.drawContours(filled_mask, [largest_cnt], -1, 255, thickness=cv2.FILLED)
        raw_mask = filled_mask
    return cv2.GaussianBlur(raw_mask.astype(np.float32) / 255.0, (3, 3), sigmaX=0.8)


def build_uniform_canonical_grid_np(res: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Builds a completely flat, scaffold-free canonical coordinate grid `(u, v_can, z_ref = 0.34)`
    with zero presupposed facial geometry or anatomical shape priors, plus a soft radial
    canvas window logit so initial foreground opacity starts inside the [-1, 1]^2 frame.
    """
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = (xx / float(res - 1)) * 2.0 - 1.0
    v_can = (yy / float(res - 1)) * 2.0 - 1.0

    r_canvas = np.sqrt((u / 0.85) ** 2 + (v_can / 0.88) ** 2)
    core_window = np.clip((0.76 - r_canvas) / 0.16, 0.0, 1.0) * 5.0
    base_opacity_logit = (np.clip((1.0 - r_canvas) * 4.5, -3.5, 2.5) + core_window).astype(np.float32)

    z_flat = np.full((res, res), 0.34, dtype=np.float32)
    grid_uvz = np.stack([u, v_can, z_flat], axis=0).astype(np.float32)
    return grid_uvz, base_opacity_logit[None, ...]


def build_canonical_head_scaffold_np(res: int) -> Tuple[np.ndarray, np.ndarray]:
    """Backwards-compatible alias returning the flat scaffold-free canonical grid."""
    return build_uniform_canonical_grid_np(res)


def default_studio_sh_np() -> np.ndarray:
    sh = np.zeros((9, 3), dtype=np.float32)
    sh[0, :] = 0.84   # Ambient DC fill
    sh[1, :] = 0.14   # +Y overhead studio key light (illuminates forehead, brow, nose bridge, upper cheeks)
    sh[2, :] = 0.14   # +Z frontal fill light
    sh[3, :] = -0.10  # Slight directional key light from viewer-left
    sh[6, :] = 0.03
    return sh


def estimate_sh_coeffs_np(
    fg_rgb_chw: np.ndarray,
    mask_hw: np.ndarray,
    scaffold_xyz: np.ndarray,
    pose_mat: np.ndarray,
) -> np.ndarray:
    _, H, W = fg_rgb_chw.shape
    R = pose_mat[:3, :3]
    z_can = scaffold_xyz[2]
    dz_du = np.gradient(z_can, axis=1) * (W / 4.0)
    dz_dv = np.gradient(z_can, axis=0) * (H / 4.0)
    nx_c, ny_c, nz_c = -dz_du, dz_dv, np.ones_like(z_can)
    n_len = np.sqrt(nx_c ** 2 + ny_c ** 2 + nz_c ** 2) + 1e-6
    nx_c, ny_c, nz_c = nx_c / n_len, ny_c / n_len, nz_c / n_len

    nx = R[0, 0] * nx_c + R[0, 1] * ny_c + R[0, 2] * nz_c
    ny = R[1, 0] * nx_c + R[1, 1] * ny_c + R[1, 2] * nz_c
    nz = R[2, 0] * nx_c + R[2, 1] * ny_c + R[2, 2] * nz_c

    valid = mask_hw > 0.55
    if np.sum(valid) < 64:
        return default_studio_sh_np()

    nx_v, ny_v, nz_v = nx[valid], ny[valid], nz[valid]
    Y = np.stack(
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
    ).astype(np.float32)

    rgb_v = fg_rgb_chw[:, valid].T
    mean_col = np.maximum(0.20, np.mean(rgb_v, axis=0, keepdims=True))
    rel_shading = np.clip(rgb_v / mean_col, 0.55, 1.45)

    sh_prior = default_studio_sh_np()
    reg_diag = np.array([20.0, 35.0, 35.0, 25.0, 80.0, 80.0, 80.0, 80.0, 80.0], dtype=np.float32)
    YtY = Y.T @ Y + np.diag(reg_diag)
    YtB = Y.T @ rel_shading + reg_diag[:, None] * sh_prior
    try:
        sh = np.linalg.solve(YtY, YtB).astype(np.float32)
    except np.linalg.LinAlgError:
        sh = sh_prior

    for b in range(1, 9):
        mono = float(np.mean(sh[b]))
        sh[b] = 0.85 * mono + 0.15 * sh[b]
    sh[0] = np.clip(sh[0], 0.78, 0.96)
    sh[1:4] = np.clip(sh[1:4], -0.25, 0.25)
    sh[4:9] = np.clip(sh[4:9], -0.08, 0.08)
    return sh


# ==============================================================================
# 2. PURE NEURAL CGS-GAN DATASET, SH LIGHTING, GENERATOR & DISCRIMINATOR
# ==============================================================================

if TORCH_AVAILABLE:

    def apply_cgs_blur_warmup(x: torch.Tensor, sigma: float) -> torch.Tensor:
        """
        CGS-GAN / EG3D Initial Gaussian Blur Schedule:
        Applies a differentiable separable 2D Gaussian blur with standard deviation `sigma`
        to both real and fake images before Discriminator evaluation.
        """
        if sigma <= 0.12:
            return x
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            B, C, H, W = xf.shape
            radius = max(1, min(7, int(math.ceil(3.0 * sigma))))
            coords = torch.arange(-radius, radius + 1, device=xf.device, dtype=torch.float32)
            k1d = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
            k1d = k1d / k1d.sum()
            kh = k1d.view(1, 1, 1, -1).expand(C, 1, 1, -1)
            kv = k1d.view(1, 1, -1, 1).expand(C, 1, -1, 1)
            out = F.pad(xf, (radius, radius, radius, radius), mode="replicate")
            out = F.conv2d(out, kh, padding=0, groups=C)
            out = F.conv2d(out, kv, padding=0, groups=C)
            return out


    def evaluate_sh_basis_torch(n_world: torch.Tensor) -> torch.Tensor:
        nx = n_world[:, 0:1].float()
        ny = n_world[:, 1:2].float()
        nz = n_world[:, 2:3].float()
        ones = torch.ones_like(nx)
        return torch.cat(
            [
                ones,
                ny,
                nz,
                nx,
                nx * ny,
                ny * nz,
                0.5 * (3.0 * nz * nz - 1.0),
                nx * nz,
                0.5 * (nx * nx - ny * ny),
            ],
            dim=1,
        )


    def compute_sh_shading_torch(
        n_world: torch.Tensor,
        sh_coeffs: torch.Tensor,
        specular_strength: float = 0.012,
        specular_map: Optional[torch.Tensor] = None,
        roughness_map: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluates 9-band Spherical Harmonics diffuse irradiance + spatially varying
        Blinn-Phong specular reflectance driven by `specular_map` and `roughness_map`.
        """
        Y = evaluate_sh_basis_torch(n_world)
        raw_shade = torch.einsum("bkhw,bkc->bchw", Y, sh_coeffs.float())
        shading_rgb = 1.0 + 0.34 * torch.tanh((raw_shade - 1.0) / 0.34)

        l_x = sh_coeffs[:, 3, :].mean(dim=-1, keepdim=True)
        l_y = sh_coeffs[:, 1, :].mean(dim=-1, keepdim=True)
        l_z = torch.clamp(sh_coeffs[:, 2, :].mean(dim=-1, keepdim=True), min=0.15)
        l_dir = F.normalize(torch.cat([l_x, l_y, l_z], dim=-1), dim=-1, eps=1e-5)

        v_dir = torch.tensor([0.0, 0.0, 1.0], device=n_world.device, dtype=torch.float32).unsqueeze(0)
        h_dir = F.normalize(l_dir + v_dir, dim=-1, eps=1e-5).view(-1, 3, 1, 1)
        n_dot_h = torch.clamp(torch.sum(n_world.float() * h_dir, dim=1, keepdim=True), min=1e-5)

        if specular_map is not None:
            k_spec = specular_map.float()
            if roughness_map is not None:
                shininess = 48.0 + 80.0 * (1.0 - roughness_map.float())
            else:
                shininess = 64.0
            spec = k_spec * torch.pow(n_dot_h, shininess)
        else:
            spec = float(specular_strength) * (n_dot_h ** 64)
        return shading_rgb, spec


    class CGSFaceDataset(Dataset):
        def __init__(
            self,
            data_dir: str,
            img_res: int = 128,
            augment: bool = True,
            rot_deg: float = 6.0,
            color_aug: bool = True,
            require_expr: bool = False,
        ):
            super().__init__()
            self.img_res = img_res
            self.augment = augment
            self.rot_deg = rot_deg
            self.color_aug = color_aug

            paths: List[str] = []
            txt_map: Dict[str, str] = {}
            for root, _, files in os.walk(data_dir):
                for fn in files:
                    lower = fn.lower()
                    full_p = os.path.join(root, fn)
                    stem = os.path.splitext(fn)[0]
                    if lower.endswith((".png", ".jpg", ".jpeg")):
                        paths.append(full_p)
                    elif lower.endswith(".txt"):
                        txt_map[stem] = full_p

            self.img_paths = sorted(paths)
            if not self.img_paths:
                raise FileNotFoundError(f"No images found in {data_dir}")

            ensure_mediapipe_pose_txt_files(self.img_paths, txt_map, require_expr=require_expr)

            self.poses: List[Optional[PoseMeta]] = []
            for p in self.img_paths:
                direct_txt = os.path.splitext(p)[0] + ".txt"
                stem = os.path.splitext(os.path.basename(p))[0]
                cand_txt = direct_txt if os.path.exists(direct_txt) else txt_map.get(stem)
                self.poses.append(parse_pose_txt(cand_txt))

            self.sampling_weights = self._compute_kde_pose_weights()

        def _compute_kde_pose_weights(self) -> np.ndarray:
            N = len(self.img_paths)
            if N <= 1:
                return np.ones(max(1, N), dtype=np.float64)
            valid_angles = [[p.yaw_deg, p.pitch_deg] for p in self.poses if p is not None]
            if len(valid_angles) < max(2, N // 4):
                return np.ones(N, dtype=np.float64)
            angles = np.array(
                [[p.yaw_deg, p.pitch_deg] if p is not None else [0.0, 0.0] for p in self.poses],
                dtype=np.float64,
            )
            diff = angles[:, None, :] - angles[None, :, :]
            dist_sq = np.sum(diff * diff, axis=-1)
            kde = np.mean(np.exp(-0.5 * dist_sq / (12.0 ** 2)), axis=-1)
            w_mild = (kde + 0.15) ** (-0.18)
            w_mild = np.clip(w_mild / np.mean(w_mild), 0.75, 1.30)

            abs_yaw = np.abs(angles[:, 0])
            abs_pitch = np.abs(angles[:, 1])
            excess_pitch = np.maximum(0.0, abs_pitch - 15.0)
            excess_yaw = np.maximum(0.0, abs_yaw - 20.0)
            outlier_taper = np.exp(-0.5 * (excess_pitch / 7.0) ** 2 - 0.5 * (excess_yaw / 10.0) ** 2)

            w = w_mild * np.clip(outlier_taper, 0.12, 1.0)
            return np.clip(w / np.mean(w), 0.15, 1.50)

        def build_sampler(self, num_samples: Optional[int] = None) -> WeightedRandomSampler:
            return WeightedRandomSampler(
                weights=torch.as_tensor(self.sampling_weights, dtype=torch.double),
                num_samples=num_samples or len(self.img_paths),
                replacement=True,
            )

        def __len__(self) -> int:
            return len(self.img_paths)

        def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
            img_path = self.img_paths[idx]
            pil_img = Image.open(img_path).convert("RGB")
            if pil_img.size != (self.img_res, self.img_res):
                pil_img = pil_img.resize((self.img_res, self.img_res), Image.Resampling.LANCZOS)
            img_u8 = np.asarray(pil_img, dtype=np.uint8)
            fg_mask = extract_fg_mask_np(img_u8)

            pose = self.poses[idx]
            if pose is None:
                pose = estimate_pose_from_mask_and_rgb(img_u8, fg_mask, os.path.basename(img_path))
                self.poses[idx] = pose

            M_res = euler_deg_to_pose_matrix(pose.yaw_deg * 0.45, pose.pitch_deg * 0.45, pose.roll_deg * 0.18)
            yaw_v, pitch_v, roll_v = pose.yaw_deg, pose.pitch_deg, pose.roll_deg

            if self.augment:
                if random.random() < 0.5:
                    img_u8 = np.ascontiguousarray(img_u8[:, ::-1, :])
                    fg_mask = np.ascontiguousarray(fg_mask[:, ::-1])
                    M_res = mirror_pose_matrix_3d(M_res)
                    yaw_v = -yaw_v
                    roll_v = -roll_v

                if self.rot_deg > 0.0 and random.random() < 0.35:
                    delta_roll = random.uniform(-self.rot_deg, self.rot_deg)
                    cx, cy = self.img_res * 0.5, self.img_res * 0.5
                    aff = cv2.getRotationMatrix2D((cx, cy), delta_roll, 1.0)
                    img_u8 = cv2.warpAffine(
                        img_u8,
                        aff,
                        (self.img_res, self.img_res),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(0, 0, 0),
                    )
                    fg_mask = cv2.warpAffine(
                        fg_mask,
                        aff,
                        (self.img_res, self.img_res),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0.0,
                    )
                    M_res = rotate_pose_matrix_inplane_3d(M_res, delta_roll * 0.45)
                    roll_v += delta_roll

            fg_rgb = (img_u8.astype(np.float32) / 255.0).transpose(2, 0, 1)

            if self.augment and self.color_aug and random.random() < 0.50:
                gamma = random.uniform(0.96, 1.04)
                wb = np.array(
                    [random.uniform(0.98, 1.02), random.uniform(0.985, 1.015), random.uniform(0.98, 1.02)],
                    dtype=np.float32,
                ).reshape(3, 1, 1)
                fg_rgb = np.clip((fg_rgb ** gamma) * wb, 0.0, 1.0)

            m3 = fg_mask[None, ...]
            fg_rgb_clean = fg_rgb * m3

            return {
                "rgb": torch.from_numpy(fg_rgb_clean),
                "fg_rgb": torch.from_numpy(fg_rgb_clean),
                "mask": torch.from_numpy(m3),
                "pose": torch.from_numpy(M_res),
                "expr": torch.tensor(pose.expr_4d, dtype=torch.float32),
                "yaw_pitch": torch.tensor([yaw_v, pitch_v], dtype=torch.float32),
            }


    class CGSDiffAugment(nn.Module):
        def __init__(self, init_p: float = 0.15, ada_target: float = 0.35):
            super().__init__()
            self.p = float(init_p)
            self.ada_target = float(ada_target)
            self.last_rt = 0.0

        def update_ada_p(self, d_real_logits: torch.Tensor) -> float:
            with torch.no_grad():
                r_t = 2.0 * torch.sigmoid(d_real_logits.detach()).mean().item() - 1.0
                self.last_rt = float(r_t)
                delta = 0.008 * (r_t - self.ada_target)
                self.p = float(max(0.0, min(0.45, self.p + delta)))
            return self.p

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.p <= 0.0:
                return x
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                out = x.float()
                B, C, H, W = out.shape
                dev = out.device

                do_geom = (torch.rand(B, device=dev) < self.p).float()
                if do_geom.sum() > 0:
                    angles = (torch.rand(B, device=dev) * 2.0 - 1.0) * math.radians(7.5) * do_geom
                    scales = 1.0 + ((torch.rand(B, device=dev) * 2.0 - 1.0) * 0.06) * do_geom
                    tx = (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.035 * do_geom
                    ty = (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.035 * do_geom
                    ca = torch.cos(angles) / scales
                    sa = torch.sin(angles) / scales
                    theta = torch.zeros((B, 2, 3), device=dev, dtype=torch.float32)
                    theta[:, 0, 0] = ca
                    theta[:, 0, 1] = -sa
                    theta[:, 0, 2] = tx
                    theta[:, 1, 0] = sa
                    theta[:, 1, 1] = ca
                    theta[:, 1, 2] = ty
                    grid = F.affine_grid(theta, size=out.size(), align_corners=False)
                    out = F.grid_sample(out, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

                do_col = (torch.rand(B, 1, 1, 1, device=dev) < (self.p * 0.50)).float()
                if do_col.sum() > 0:
                    fg_gate = (out.max(dim=1, keepdim=True)[0] > 0.02).float()
                    bright = ((torch.rand(B, 1, 1, 1, device=dev) * 2.0 - 1.0) * 0.05) * do_col
                    contrast = 1.0 + ((torch.rand(B, 1, 1, 1, device=dev) * 2.0 - 1.0) * 0.10) * do_col
                    mean_spatial = (out * fg_gate).sum(dim=(1, 2, 3), keepdim=True) / torch.clamp(
                        fg_gate.sum(dim=(1, 2, 3), keepdim=True) * 3.0, min=1.0
                    )
                    out_col = ((out - mean_spatial) * contrast + mean_spatial + bright) * fg_gate
                    out = torch.clamp(out_col, 0.0, 1.0)

                return out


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

        def forward(self, x: torch.Tensor, w: torch.Tensor, noise_mode: str = "random") -> torch.Tensor:
            if self.upsample:
                x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
                C_in = x.shape[1]
                x = F.conv2d(x, self.aa_3x3.to(dtype=x.dtype).expand(C_in, 1, 3, 3), padding=1, groups=C_in)

            x = self.conv(x)

            ch_ms = torch.mean(x * x, dim=(2, 3), keepdim=True)
            lay_ms = torch.mean(ch_ms, dim=1, keepdim=True)
            x = x * torch.rsqrt(0.70 * ch_ms + 0.30 * lay_ms + 1e-4)

            style_ab = self.style(w.to(dtype=x.dtype)).unsqueeze(-1).unsqueeze(-1)
            gamma, beta = style_ab.chunk(2, dim=1)
            x = x * (1.0 + 0.45 * torch.tanh(gamma)) + 0.35 * torch.tanh(beta)

            # Inject spatial noise AFTER RMS normalization & style modulation so micro-texture is never normalized away:
            if noise_mode == "random":
                noise = torch.randn(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
                x = x + noise * torch.clamp(self.noise_scale.to(dtype=x.dtype), -0.02, 0.02)
            elif noise_mode == "const":
                H_n, W_n = x.shape[2], x.shape[3]
                g_rng = torch.Generator(device=x.device)
                g_rng.manual_seed(1337 + H_n * 31)
                noise = torch.randn((1, 1, H_n, W_n), generator=g_rng, device=x.device, dtype=torch.float32).to(dtype=x.dtype)
                x = x + noise * torch.clamp(self.noise_scale.to(dtype=x.dtype), -0.02, 0.02)

            return F.leaky_relu(x, 0.2, inplace=False)


    class CGSGenerator(nn.Module):
        def __init__(
            self,
            z_dim: int = 128,
            w_dim: int = 128,
            img_res: int = 128,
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
            # Zero-initialized 4D expression conditioning (mouth_open, smile, eye_open, brow)
            # so `--resume` from unconditional checkpoints starts with zero perturbation.
            self.expr_embed = EqualizedLinear(4, w_dim, lr_mul=1.0)
            nn.init.zeros_(self.expr_embed.weight)
            nn.init.zeros_(self.expr_embed.bias)
            self.register_buffer("w_avg", torch.zeros(w_dim, dtype=torch.float32))

            self.const_input = nn.Parameter(torch.randn(1, self.c_root, 8, 8) * 0.10)
            self.z_to_spatial = EqualizedLinear(w_dim, self.c_root * 8 * 8, lr_mul=1.0)

            self.block16 = AdaINConvBlock(self.c_root, self.c_root, w_dim, upsample=True)   # 16x16
            self.block32 = AdaINConvBlock(self.c_root, self.c_mid, w_dim, upsample=True)    # 32x32
            self.block64 = AdaINConvBlock(self.c_mid, self.c_pyr, w_dim, upsample=True)     # 64x64
            self.block128 = AdaINConvBlock(self.c_pyr, self.c_pyr, w_dim, upsample=True)    # 128x128
            self.block256 = AdaINConvBlock(self.c_pyr, self.c_pyr, w_dim, upsample=True)    # 256x256
            self.block512 = AdaINConvBlock(self.c_pyr, self.c_pyr, w_dim, upsample=True)    # 512x512

            self.gaussian_head = nn.Conv2d(self.c_pyr, 8, kernel_size=3, padding=1)
            nn.init.normal_(self.gaussian_head.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.gaussian_head.bias)
            # Zero-initialized residual skip heads following GGHead Section 3.2 (Eq. 4) so Epoch 0 has zero high-freq posterization:
            self.to_gauss_128 = nn.Conv2d(self.c_pyr, 8, kernel_size=3, padding=1)
            self.to_gauss_256 = nn.Conv2d(self.c_pyr, 8, kernel_size=3, padding=1)
            self.to_gauss_512 = nn.Conv2d(self.c_pyr, 8, kernel_size=3, padding=1)
            for hd in (self.to_gauss_128, self.to_gauss_256, self.to_gauss_512):
                nn.init.zeros_(hd.weight)
                nn.init.zeros_(hd.bias)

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
            k2d = torch.outer(k1d, k1d).view(1, 1, 3, 3)
            self.register_buffer("smooth_3x3", k2d)

            k5_1d = torch.tensor([0.0625, 0.25, 0.375, 0.25, 0.0625], dtype=torch.float32)
            self.register_buffer("smooth_5x5", torch.outer(k5_1d, k5_1d).view(1, 1, 5, 5))

        def estimate_sh_lighting(
            self,
            real_fg_rgb: torch.Tensor,
            real_mask: torch.Tensor,
            pose_matrix: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            with torch.amp.autocast(device_type=real_fg_rgb.device.type, enabled=False):
                fg = real_fg_rgb.float()
                msk = real_mask.float()
                B = fg.shape[0]

                # Fixed analytical convex hemisphere normal field so z_can fluctuations never create a feedback loop in SH lighting:
                uv_16 = F.adaptive_avg_pool2d(self.scaffold_xyz[:, 0:2].float().expand(B, -1, -1, -1), (16, 16))
                nx_est = 0.35 * uv_16[:, 0:1]
                ny_est = -0.35 * uv_16[:, 1:2]
                n_can_16 = F.normalize(torch.cat([nx_est, ny_est, torch.ones_like(nx_est)], dim=1), dim=1, eps=1e-6)

                if pose_matrix is not None:
                    R = pose_matrix[:, :3, :3].float()
                    n_w_16 = torch.bmm(R, n_can_16.view(B, 3, 256)).view(B, 3, 16, 16)
                else:
                    n_w_16 = n_can_16

                fg_16 = F.adaptive_avg_pool2d(fg, (16, 16))
                msk_16 = (F.adaptive_avg_pool2d(msk, (16, 16)) > 0.45).float()
                w_sum = torch.clamp(msk_16.sum(dim=(2, 3), keepdim=True), min=1.0)

                mean_col = torch.clamp((fg_16 * msk_16).sum(dim=(2, 3), keepdim=True) / w_sum, min=0.20)
                rel_lum = torch.clamp((fg_16 / mean_col) * msk_16 + (1.0 - msk_16), 0.60, 1.40)

                Y_16 = evaluate_sh_basis_torch(n_w_16)
                centered_lum = (rel_lum - 1.0) * msk_16

                studio_base = self.studio_sh.float().expand(B, -1, -1)
                dc_corr = (centered_lum.sum(dim=(2, 3)) / w_sum.squeeze(-1).squeeze(-1)) * 0.15
                band_list = [torch.clamp(0.86 + dc_corr, 0.78, 0.96)]

                for b_idx in (1, 2, 3):
                    yb = Y_16[:, b_idx : b_idx + 1] * msk_16
                    yb_var = torch.clamp((yb * yb).sum(dim=(2, 3)), min=1.0)
                    proj_b = (centered_lum * yb).sum(dim=(2, 3)) / yb_var
                    mono_b = proj_b.mean(dim=-1, keepdim=True)
                    band_list.append(studio_base[:, b_idx, :] + 0.55 * (0.85 * mono_b + 0.15 * proj_b))

                for b_idx in range(4, 9):
                    yb = Y_16[:, b_idx : b_idx + 1] * msk_16
                    yb_var = torch.clamp((yb * yb).sum(dim=(2, 3)), min=1.5)
                    proj_b = (centered_lum * yb).sum(dim=(2, 3)) / yb_var
                    mono_b = proj_b.mean(dim=-1, keepdim=True)
                    band_list.append(studio_base[:, b_idx, :] + 0.25 * mono_b)

                sh_raw = torch.stack(band_list, dim=1)
                sh_0 = torch.clamp(sh_raw[:, 0:1, :], 0.78, 0.96)
                sh_1_4 = torch.clamp(sh_raw[:, 1:4, :], -0.26, 0.26)
                sh_4_9 = torch.clamp(sh_raw[:, 4:9, :], -0.08, 0.08)
                return torch.cat([sh_0, sh_1_4, sh_4_9], dim=1)

        def mapping(
            self,
            z: torch.Tensor,
            pose_matrix: Optional[torch.Tensor] = None,
            pose_cond_gate: float = 0.0,
            expr_vec: Optional[torch.Tensor] = None,
            expr_cond_gate: float = 0.0,
            truncation_psi: float = 1.0,
            update_ema: bool = False,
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
                p_flat = pose_matrix[:, :3, :4].reshape(-1, 12).to(dtype=w.dtype)
                w = w + float(pose_cond_gate) * 0.25 * torch.tanh(self.pose_embed(p_flat))

            if expr_vec is not None and expr_cond_gate > 0.0:
                e_in = expr_vec.to(device=w.device, dtype=w.dtype)
                w = w + float(expr_cond_gate) * 0.28 * torch.tanh(self.expr_embed(e_in))

            if update_ema and self.training:
                with torch.no_grad():
                    w_mean_f32 = w.detach().mean(dim=0).to(dtype=self.w_avg.dtype)
                    self.w_avg.copy_(torch.lerp(self.w_avg, w_mean_f32, 0.001))

            if truncation_psi < 1.0:
                w_avg_cast = self.w_avg.to(dtype=w.dtype).unsqueeze(0)
                w = torch.lerp(w_avg_cast, w, float(truncation_psi))
            return w.float()

        def forward(
            self,
            z: torch.Tensor,
            pose_matrix: Optional[torch.Tensor] = None,
            pose_cond_gate: float = 0.0,
            expr_vec: Optional[torch.Tensor] = None,
            expr_cond_gate: float = 0.0,
            truncation_psi: float = 1.0,
            update_ema: bool = False,
            noise_mode: str = "random",
            return_debug: bool = False,
        ) -> Dict[str, torch.Tensor]:
            B = z.shape[0]
            w = self.mapping(
                z,
                pose_matrix=pose_matrix,
                pose_cond_gate=pose_cond_gate,
                expr_vec=expr_vec,
                expr_cond_gate=expr_cond_gate,
                truncation_psi=truncation_psi,
                update_ema=update_ema,
            )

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

            # StyleGAN2 / GGHead Multi-Resolution Output Skip Hierarchy (`to_gauss_64 -> 128 -> 256 -> 512`):
            # Each high-resolution block adds un-blurred residual details directly to `raw`!
            feat = x64
            x128_res = torch.zeros_like(x64)
            raw = self.gaussian_head(x64).float()

            skip_l2 = torch.zeros((B,), device=x64.device, dtype=torch.float32)
            if self.img_res >= 128 and float(self.alpha_128.item()) > 0.0:
                a128 = float(self.alpha_128.item())
                x64_up = F.interpolate(x64, scale_factor=2.0, mode="bilinear", align_corners=False)
                b128 = self.block128(x64, w, noise_mode=noise_mode)
                x128_res = b128 - b128.mean(dim=(2, 3), keepdim=True)
                feat = (1.0 - 0.35 * a128) * x64_up + (0.35 * a128) * b128
                raw_up = F.interpolate(raw, scale_factor=2.0, mode="bilinear", align_corners=False)
                res_128 = self.to_gauss_128(b128).float() + 0.25 * self.gaussian_head(x128_res).float()
                raw = raw_up + a128 * res_128
                skip_l2 = skip_l2 + torch.mean(res_128 ** 2, dim=(1, 2, 3))

            if self.img_res >= 256 and float(self.alpha_256.item()) > 0.0:
                a256 = float(self.alpha_256.item())
                x128_up = F.interpolate(feat, scale_factor=2.0, mode="bilinear", align_corners=False)
                b256 = self.block256(feat, w, noise_mode=noise_mode)
                b256_hp = b256 - b256.mean(dim=(2, 3), keepdim=True)
                feat = (1.0 - 0.30 * a256) * x128_up + (0.30 * a256) * b256
                raw_up = F.interpolate(raw, scale_factor=2.0, mode="bilinear", align_corners=False)
                res_256 = self.to_gauss_256(b256).float() + 0.20 * self.gaussian_head(b256_hp).float()
                raw = raw_up + a256 * res_256
                skip_l2 = skip_l2 + torch.mean(res_256 ** 2, dim=(1, 2, 3))

            # Per GGHead Section 3.2 & 3.5: Generator predicts UV maps M at 256x256 resolution, and when rendering
            # at 512x512 (262k Gaussians), we sample M at 512x512 via bilinear GridSample/interpolation (saving 4x VRAM!):
            if raw.shape[-1] != self.img_res:
                raw = F.interpolate(raw, size=(self.img_res, self.img_res), mode="bilinear", align_corners=False)

            # 1. Foreground Opacity UV Mask (`opacity`, channel 6)
            rim_gate = torch.clamp((4.0 - self.base_opacity_logit.float()) / 2.5, 0.0, 1.0)
            op_delta = 4.5 * torch.tanh(raw[:, 6:7] * 0.50) * rim_gate
            opacity_raw = torch.sigmoid(self.base_opacity_logit.float() + op_delta)
            opacity = F.conv2d(opacity_raw, self.smooth_3x3.float(), padding=1)

            # 2. Intrinsic Albedo UV Map (`rgb`, channels 0:3) with gentle 15% 3x3 anti-aliasing
            rgb_logits = self.init_rgb_logit.float() + 2.4 * torch.tanh(raw[:, 0:3] * 0.45)
            rgb_raw = torch.sigmoid(rgb_logits) * 0.94 + 0.02
            rgb_smooth = F.conv2d(rgb_raw, self.smooth_3x3.float().expand(3, 1, 3, 3), padding=1, groups=3)
            rgb_unmasked = 0.85 * rgb_raw + 0.15 * rgb_smooth

            fg_inner = (opacity.detach() > 0.35).float()
            fg_mean_col = (rgb_unmasked.detach() * fg_inner).sum(dim=(2, 3), keepdim=True) / torch.clamp(
                fg_inner.sum(dim=(2, 3), keepdim=True), min=1.0
            )
            op_feather = torch.clamp(opacity.detach() * 2.5, 0.0, 1.0)
            rgb = rgb_unmasked * op_feather + fg_mean_col * (1.0 - op_feather)

            # 3. Multi-Octave 8x8 -> 16x16 -> 32x32 -> 64x64 3D Heightfield (`raw[:, 3:4]`) Stabilized by UV TV Loss:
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
            z_16_smooth = F.conv2d(g16_z, k5_z, padding=2)
            smooth_z = F.conv2d(g64_z, k5_z, padding=2)
            # Octave-by-octave bilinear + 5x5 B-spline subdivision (64 -> 128 -> 256 -> 512) removes 8x8 normal grid facets
            # with strictly positive filter weights (zero bicubic ringing!):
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
            xyz_32 = F.interpolate(z_16_smooth, size=(32, 32), mode="bilinear", align_corners=False)

            if update_ema and self.training:
                with torch.no_grad():
                    z16_batch = F.adaptive_avg_pool2d(z_centered.detach(), (16, 16)).mean(dim=0, keepdim=True)
                    self.mean_z_16_ema.copy_(torch.lerp(self.mean_z_16_ema, z16_batch.to(dtype=self.mean_z_16_ema.dtype), 0.002))

            # 4. GGHead-Style High-Definition Multi-Scale Detail Normals (`raw[:, 4:6]` + Curl-Free Fine Heightfield):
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

            # 5. Dedicated 1-Channel Specular & Roughness UV Maps (`raw[:, 7:8]`), anchored around 0.012 skin baseline
            raw_spec_ch = raw[:, 7:8]
            specular_raw = (0.012 + 0.010 * torch.tanh(raw_spec_ch * 0.40)) * op_feather
            specular_uv = F.conv2d(specular_raw, self.smooth_3x3.float(), padding=1)
            roughness_uv = torch.clamp(0.88 - 16.0 * specular_uv, 0.22, 0.90)

            scale = torch.ones_like(specular_uv)

            out_dict = {
                "w": w,
                "mu_xyz": mu_xyz,
                "xyz_delta": xyz_delta,
                "xyz_32": xyz_32,
                "raw_spec_ch": raw_spec_ch,
                "rgb": rgb,
                "opacity": opacity,
                "scale": scale,
                "detail_normal_delta": detail_normal_delta,
                "specular_uv": specular_uv,
                "roughness_uv": roughness_uv,
                "skip_l2": skip_l2,
            }
            if return_debug:
                out_dict["debug_x16"] = x16.detach()
                out_dict["debug_x32"] = x32.detach()
                out_dict["debug_x64"] = x64.detach()
                out_dict["debug_x128_res"] = x128_res.detach()
                out_dict["debug_raw_rgb"] = raw[:, 0:3].detach()
            return out_dict


    def load_generator_cross_resolution(
        G: CGSGenerator,
        ckpt_state: Dict[str, torch.Tensor],
        device: torch.device,
    ) -> Tuple[int, int]:
        target_res = G.img_res
        ckpt_res = target_res
        for probe_k in ("scaffold_xyz", "base_opacity_logit", "mean_rgb_buf"):
            if probe_k in ckpt_state and ckpt_state[probe_k].ndim == 4:
                ckpt_res = int(ckpt_state[probe_k].shape[-1])
                break

        model_dict = G.state_dict()
        spatial_buffer_keys = {
            "scaffold_xyz",
            "base_opacity_logit",
            "base_specular_map",
            "soma_pca_basis",
            "mean_z_16_ema",
            "oval_mask",
            "mean_rgb_buf",
            "unit_eigenfaces_buf",
            "sigma_k_buf",
            "scaled_eigenfaces_buf",
            "xyz_basis_buf",
            "smooth_3x3",
            "smooth_5x5",
            "init_rgb_logit",
            "enc_orth_proj",
            "studio_sh",
        }

        compatible_dict: Dict[str, torch.Tensor] = {}
        for k, v in ckpt_state.items():
            if k in spatial_buffer_keys or k not in model_dict:
                continue
            target_t = model_dict[k]
            if v.shape == target_t.shape:
                compatible_dict[k] = v.to(device=device, dtype=target_t.dtype)
            elif v.ndim == target_t.ndim:
                out_t = target_t.clone()
                slices = tuple(slice(0, min(int(sv), int(st))) for sv, st in zip(v.shape, out_t.shape))
                out_t[slices] = v[slices].to(device=device, dtype=target_t.dtype)
                compatible_dict[k] = out_t

        G.load_state_dict(compatible_dict, strict=False)

        if ckpt_res < target_res:
            if ckpt_res <= 64 and target_res >= 128:
                G.alpha_128.fill_(0.50)
            if ckpt_res <= 128 and target_res >= 256:
                G.alpha_256.fill_(0.50)
            if ckpt_res <= 256 and target_res >= 512:
                G.alpha_512.fill_(0.50)
        else:
            if target_res >= 128:
                G.alpha_128.fill_(1.0)
            if target_res >= 256:
                G.alpha_256.fill_(1.0)
            if target_res >= 512:
                G.alpha_512.fill_(1.0)

        return ckpt_res, target_res


    class CGSGaussianRenderer(nn.Module):
        def __init__(self, img_res: int = 128):
            super().__init__()
            self.img_res = img_res
            self.d_cam = 2.60
            self.z_ref = 0.34

            yy, xx = torch.meshgrid(
                torch.linspace(-1.0, 1.0, img_res, dtype=torch.float32),
                torch.linspace(-1.0, 1.0, img_res, dtype=torch.float32),
                indexing="ij",
            )
            self.register_buffer("grid_x", xx)
            self.register_buffer("grid_y", yy)

            k1d = torch.tensor([0.0625, 0.25, 0.375, 0.25, 0.0625], dtype=torch.float32)
            k2d = torch.outer(k1d, k1d).view(1, 1, 5, 5)
            self.register_buffer("splat_kernel", k2d)
            self.register_buffer("default_sh", torch.from_numpy(default_studio_sh_np()).unsqueeze(0))

        def forward(
            self,
            gaussians: Dict[str, torch.Tensor],
            pose_matrix: torch.Tensor,
            bg_rgb: torch.Tensor,
            sh_coeffs: Optional[torch.Tensor] = None,
            specular_strength: float = 0.012,
        ) -> Dict[str, torch.Tensor]:
            with torch.amp.autocast(device_type=pose_matrix.device.type, enabled=False):
                mu_xyz = gaussians["mu_xyz"].float()
                xyz_delta = gaussians["xyz_delta"].float()
                albedo_rgb = gaussians["rgb"].float()
                opacity = gaussians["opacity"].float()
                scale = gaussians["scale"].float()
                detail_n_delta = gaussians.get("detail_normal_delta", None)
                specular_uv = gaussians.get("specular_uv", None)
                roughness_uv = gaussians.get("roughness_uv", None)
                pose_f32 = pose_matrix.float()
                bg_f32 = bg_rgb.float()
                B, _, H, W = albedo_rgb.shape

                # 1. Coarse Mesh Normal (`n_mesh_can`) from smooth 8x8 `z_can`
                z_can = mu_xyz[:, 2:3]
                dz_du = F.pad(z_can[:, :, :, 2:] - z_can[:, :, :, :-2], (1, 1, 0, 0), mode="replicate") * (W / 4.0)
                dz_dv = F.pad(z_can[:, :, 2:, :] - z_can[:, :, :-2, :], (0, 0, 1, 1), mode="replicate") * (H / 4.0)
                n_mesh_can = F.normalize(torch.cat([-dz_du, dz_dv, torch.ones_like(dz_du)], dim=1), dim=1, eps=1e-6)

                # 2. Combined Shading Normal (`n_can` = coarse mesh normal + decoupled high-freq detail normal)
                if detail_n_delta is not None:
                    dn = detail_n_delta.float()
                    n_can = F.normalize(
                        torch.cat(
                            [
                                n_mesh_can[:, 0:1] + dn[:, 0:1],
                                n_mesh_can[:, 1:2] + dn[:, 1:2],
                                n_mesh_can[:, 2:3],
                            ],
                            dim=1,
                        ),
                        dim=1,
                        eps=1e-6,
                    )
                    n_tangent_uv = F.normalize(
                        torch.cat([dn[:, 0:1], dn[:, 1:2], torch.ones_like(dn[:, 0:1])], dim=1), dim=1, eps=1e-6
                    )
                else:
                    n_can = n_mesh_can
                    n_tangent_uv = torch.cat(
                        [torch.zeros_like(z_can), torch.zeros_like(z_can), torch.ones_like(z_can)], dim=1
                    )

                R = pose_f32[:, :3, :3]
                n_world = torch.bmm(R, n_can.view(B, 3, H * W)).view(B, 3, H, W)

                active_sh = (
                    sh_coeffs.float()
                    if sh_coeffs is not None
                    else self.default_sh.float().expand(B, -1, -1)
                )
                shading_map, spec_map_raw = compute_sh_shading_torch(
                    n_world,
                    active_sh,
                    specular_strength=specular_strength,
                    specular_map=specular_uv,
                    roughness_map=roughness_uv,
                )
                # Dark-cavity occlusion gate prevents additive specular wash-out inside pupils, nostrils, and open mouth:
                albedo_lum = albedo_rgb.mean(dim=1, keepdim=True)
                cavity_gate = torch.clamp((albedo_lum - 0.08) * 3.5, 0.0, 1.0)
                spec_map = spec_map_raw * cavity_gate
                shaded_rgb = torch.clamp(albedo_rgb * shading_map + spec_map, 0.0, 1.0)

                if W >= 128:
                    splatted_can = shaded_rgb
                else:
                    kernel_f32 = self.splat_kernel.float().expand(3, 1, 5, 5)
                    splat_blur = F.conv2d(shaded_rgb, kernel_f32, padding=2, groups=3)
                    blend_w = torch.clamp((scale - 1.0) * 0.25 + 0.10, 0.0, 0.28)
                    splatted_can = shaded_rgb * (1.0 - blend_w) + splat_blur * blend_w

                u_scr = self.grid_x.float().unsqueeze(0).expand(B, -1, -1)
                v_scr = self.grid_y.float().unsqueeze(0).expand(B, -1, -1)

                R00, R01, R02 = R[:, 0, 0].view(B, 1, 1), R[:, 0, 1].view(B, 1, 1), R[:, 0, 2].view(B, 1, 1)
                R10, R11, R12 = R[:, 1, 0].view(B, 1, 1), R[:, 1, 1].view(B, 1, 1), R[:, 1, 2].view(B, 1, 1)
                R20, R21, R22 = R[:, 2, 0].view(B, 1, 1), R[:, 2, 1].view(B, 1, 1), R[:, 2, 2].view(B, 1, 1)

                q = (R02 * u_scr + R12 * v_scr) / (self.d_cam - self.z_ref)
                raw_denom = R22 - q
                denom = torch.where(
                    raw_denom >= 0.0,
                    torch.clamp(raw_denom, min=0.22),
                    torch.clamp(raw_denom, max=-0.22),
                )

                r2_init = torch.clamp(u_scr * u_scr + v_scr * v_scr, 0.0, 1.5)
                z_surf = 0.34 * torch.sqrt(torch.clamp(1.0 - 0.50 * r2_init, min=0.0))

                # 3-step under-relaxed ray-surface intersection (prevents fold oscillations on 32x32 / 64x64 relief):
                for _ in range(3):
                    z_rot = torch.clamp((z_surf - q * self.d_cam) / denom, -0.95, 0.95)
                    inv_persp = (self.d_cam - z_rot) / (self.d_cam - self.z_ref)
                    x_rot = u_scr * inv_persp
                    y_rot = v_scr * inv_persp
                    u_can = R00 * x_rot + R10 * y_rot + R20 * z_rot
                    v_can = R01 * x_rot + R11 * y_rot + R21 * z_rot
                    grid_iter = torch.stack([u_can, v_can], dim=-1).float()
                    z_sampled = F.grid_sample(
                        z_can, grid_iter, mode="bilinear", padding_mode="border", align_corners=True
                    ).squeeze(1)
                    z_surf = 0.65 * z_sampled + 0.35 * z_surf

                sample_grid = torch.stack([u_can, v_can], dim=-1).float()

                # GGHead Section 3.4.4 (Eq. 9-13): Rendered Screen-Space UV Total Variation & Non-Folding Regularization
                du_dx = (u_can[:, :, 1:] - u_can[:, :, :-1]) * (float(W - 1) / 2.0)
                dv_dy = (v_can[:, 1:, :] - v_can[:, :-1, :]) * (float(H - 1) / 2.0)
                du_dy = (u_can[:, 1:, :] - u_can[:, :-1, :]) * (float(H - 1) / 2.0)
                dv_dx = (v_can[:, :, 1:] - v_can[:, :, :-1]) * (float(W - 1) / 2.0)
                uv_tv_loss = (
                    F.relu(0.25 - du_dx).mean()
                    + F.relu(0.25 - dv_dy).mean()
                    + 0.10 * (du_dx[:, :-1, :] - du_dx[:, 1:, :]).abs().mean()
                    + 0.10 * (dv_dy[:, :, :-1] - dv_dy[:, :, 1:]).abs().mean()
                    + 0.05 * du_dy.abs().mean()
                    + 0.05 * dv_dx.abs().mean()
                )

                # Premultiply shaded foreground by opacity and sample with padding_mode="zeros" to prevent chin border drips:
                premult_can = (splatted_can * opacity).float()
                warped_premult = F.grid_sample(
                    premult_can, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True
                )
                alpha = F.grid_sample(
                    opacity.float(), sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True
                )
                fg_rgb = warped_premult / torch.clamp(alpha, min=1e-4)

                rendered_rgb = warped_premult + bg_f32 * (1.0 - alpha)
                return {
                    "rendered_rgb": rendered_rgb,
                    "fg_rgb": fg_rgb,
                    "alpha": alpha,
                    "shading_map": shading_map,
                    "spec_map": spec_map,
                    "normal_world": n_world,
                    "normal_object_uv": n_can,
                    "normal_tangent_uv": n_tangent_uv,
                    "uv_tv_loss": uv_tv_loss,
                }


    class CGSDiscriminator(nn.Module):
        def __init__(self, in_channels: int = 3, base_ch: int = 64, img_res: int = 128):
            super().__init__()
            self.base_ch = int(base_ch)
            self.img_res = int(img_res)
            c1 = max(16, self.base_ch // 2)
            c2 = max(32, self.base_ch)
            c3 = max(64, self.base_ch * 2)
            c4 = max(64, self.base_ch * 2)

            layers = []
            if self.img_res >= 512:
                layers.extend([
                    spectral_norm(nn.Conv2d(in_channels, c1 // 2, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                    spectral_norm(nn.Conv2d(c1 // 2, c1, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                    spectral_norm(nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                    spectral_norm(nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                    spectral_norm(nn.Conv2d(c3, c4, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                    spectral_norm(nn.Conv2d(c4, c4, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                ])
            elif self.img_res >= 256:
                layers.extend([
                    spectral_norm(nn.Conv2d(in_channels, c1, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                    spectral_norm(nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                    spectral_norm(nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                    spectral_norm(nn.Conv2d(c3, c4, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                    spectral_norm(nn.Conv2d(c4, c4, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                ])
            else:
                layers.extend([
                    spectral_norm(nn.Conv2d(in_channels, c1, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                    spectral_norm(nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                    spectral_norm(nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                    spectral_norm(nn.Conv2d(c3, c4, kernel_size=4, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=False),
                ])

            layers.append(nn.AdaptiveAvgPool2d((4, 4)))
            self.conv = nn.Sequential(*layers)

            self.feat_proj = spectral_norm(nn.Linear((c4 + 1) * 16, c4))
            self.pose_embed = spectral_norm(nn.Linear(12, c4))
            self.expr_embed = spectral_norm(nn.Linear(4, c4))
            # NOTE: spectral_norm divides by sigma = ||W||_2 with no eps; never zero-init weight_orig!
            nn.init.normal_(self.expr_embed.weight_orig, mean=0.0, std=1e-2)
            nn.init.zeros_(self.expr_embed.bias)
            self.expr_scale = nn.Parameter(torch.zeros(1))
            self.out_head = spectral_norm(nn.Linear(c4, 1))
            k1d = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float32)
            self.register_buffer("aa_3x3", torch.outer(k1d, k1d).view(1, 1, 3, 3))

        @staticmethod
        def minibatch_stddev_layer(feat: torch.Tensor) -> torch.Tensor:
            B, _, H, W = feat.shape
            if B <= 1:
                std_map = torch.zeros((B, 1, H, W), device=feat.device, dtype=feat.dtype)
            else:
                feat_struct = feat - feat.mean(dim=(2, 3), keepdim=True)
                std_struct = torch.sqrt(torch.var(feat_struct, dim=0, unbiased=False) + 1e-6).mean(dim=0, keepdim=True)
                std_raw = torch.sqrt(torch.var(feat, dim=0, unbiased=False) + 1e-6).mean().view(1, 1, 1, 1)
                std_map = (0.75 * std_struct.unsqueeze(0) + 0.25 * std_raw).expand(B, 1, H, W)
            return torch.cat([feat, std_map], dim=1)

        def forward(
            self,
            img_rgb: torch.Tensor,
            pose_matrix: torch.Tensor,
            pose_cond_gate: float = 1.0,
            expr_vec: Optional[torch.Tensor] = None,
            expr_cond_gate: float = 0.0,
            return_features: bool = False,
        ):
            x = img_rgb.float()
            feat = self.conv(x)
            feat_mb = self.minibatch_stddev_layer(feat).flatten(1)
            h = F.leaky_relu(self.feat_proj(feat_mb), 0.2, inplace=False)
            out = self.out_head(h)
            if pose_cond_gate > 0.0:
                p_in = pose_matrix[:, :3, :4].reshape(-1, 12).to(dtype=h.dtype)
                p = F.leaky_relu(self.pose_embed(p_in), 0.2, inplace=False)
                out = out + float(pose_cond_gate) * torch.sum(h * p, dim=-1, keepdim=True) * 0.25
            if expr_vec is not None and expr_cond_gate > 0.0:
                e_in = expr_vec.to(device=h.device, dtype=h.dtype)
                e_f = F.leaky_relu(self.expr_embed(e_in), 0.2, inplace=False)
                scale_e = torch.tanh(self.expr_scale.to(dtype=h.dtype))
                out = out + float(expr_cond_gate) * scale_e * torch.sum(h * e_f, dim=-1, keepdim=True) * 0.25
            if return_features:
                return out.float(), feat.float()
            return out.float()


# ==============================================================================
# 3. VISUALIZATION ROUTINES & PBR UV MAP / REGISTERED OBJ MESH EXPORTER
# ==============================================================================

def export_pbr_uv_maps_and_obj(
    pbr_dir: str,
    prefix: str,
    albedo_chw: np.ndarray,
    normal_tangent_chw: np.ndarray,
    normal_object_chw: np.ndarray,
    specular_hw: np.ndarray,
    roughness_hw: np.ndarray,
    opacity_hw: np.ndarray,
    mu_xyz_chw: np.ndarray,
    mesh_grid_res: int = 64,
) -> Dict[str, str]:
    """
    Saves full-resolution (e.g. 256x256 or 512x512) PBR UV texture maps as PNGs
    plus a UV-mapped `.obj` head mesh sampled at `mesh_grid_res x mesh_grid_res`:
      - `<prefix>_albedo_uv.png`:         sRGB diffuse color UV map
      - `<prefix>_normal_tangent_uv.png`: OpenGL/Blender tangent-space normal map (0.5 + 0.5*n)
      - `<prefix>_normal_object_uv.png`:  Object-space normal map (coarse mesh + detail normal)
      - `<prefix>_specular_uv.png`:       Normalized specular intensity map
      - `<prefix>_roughness_uv.png`:      PBR roughness map
      - `<prefix>_opacity_uv.png`:        Foreground silhouette alpha map
      - `<prefix>_head_mesh.obj`:         Registered triangle mesh with `v`, `vt`, `vn`, `f`
    """
    os.makedirs(pbr_dir, exist_ok=True)

    def save_rgb_png(chw: np.ndarray, fn: str) -> str:
        p = os.path.join(pbr_dir, fn)
        u8 = np.clip(np.round(chw.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8, mode="RGB").save(p, format="PNG", optimize=True)
        return p

    def save_gray_png(hw: np.ndarray, fn: str) -> str:
        p = os.path.join(pbr_dir, fn)
        u8 = np.clip(np.round(hw * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8, mode="L").save(p, format="PNG", optimize=True)
        return p

    albedo_path = save_rgb_png(albedo_chw, f"{prefix}_albedo_uv.png")
    ntan_path = save_rgb_png(np.clip(0.5 + 0.5 * normal_tangent_chw, 0.0, 1.0), f"{prefix}_normal_tangent_uv.png")
    nobj_path = save_rgb_png(np.clip(0.5 + 0.5 * normal_object_chw, 0.0, 1.0), f"{prefix}_normal_object_uv.png")
    spec_norm = np.clip(specular_hw / 0.042, 0.0, 1.0)
    spec_path = save_gray_png(spec_norm, f"{prefix}_specular_uv.png")
    rough_path = save_gray_png(np.clip(roughness_hw, 0.0, 1.0), f"{prefix}_roughness_uv.png")
    opac_path = save_gray_png(np.clip(opacity_hw, 0.0, 1.0), f"{prefix}_opacity_uv.png")

    # Export registered UV-mapped triangle mesh (.obj) at `mesh_grid_res x mesh_grid_res`
    G_res = max(16, int(mesh_grid_res))
    xyz_hwc = mu_xyz_chw.transpose(1, 2, 0)
    nrm_hwc = normal_object_chw.transpose(1, 2, 0)
    msk_hw = opacity_hw
    if xyz_hwc.shape[0] != G_res:
        xyz_g = cv2.resize(xyz_hwc, (G_res, G_res), interpolation=cv2.INTER_LINEAR)
        nrm_g = cv2.resize(nrm_hwc, (G_res, G_res), interpolation=cv2.INTER_LINEAR)
        msk_g = cv2.resize(msk_hw, (G_res, G_res), interpolation=cv2.INTER_LINEAR)
    else:
        xyz_g, nrm_g, msk_g = xyz_hwc, nrm_hwc, msk_hw

    obj_path = os.path.join(pbr_dir, f"{prefix}_head_mesh.obj")
    obj_lines = [
        f"# CGS-GAN Registered 3DMM Head Mesh ({G_res}x{G_res} UV Grid)",
        f"# Albedo UV: {os.path.basename(albedo_path)}",
        f"# Normal UV: {os.path.basename(ntan_path)}",
        f"# Roughness UV: {os.path.basename(rough_path)}",
    ]
    for r in range(G_res):
        v_uv = 1.0 - float(r) / float(G_res - 1)
        for c in range(G_res):
            u_uv = float(c) / float(G_res - 1)
            vx, vy, vz = float(xyz_g[r, c, 0]), float(-xyz_g[r, c, 1]), float(xyz_g[r, c, 2])
            nx, ny, nz = float(nrm_g[r, c, 0]), float(nrm_g[r, c, 1]), float(nrm_g[r, c, 2])
            obj_lines.append(f"v {vx:.5f} {vy:.5f} {vz:.5f}")
            obj_lines.append(f"vt {u_uv:.5f} {v_uv:.5f}")
            obj_lines.append(f"vn {nx:.5f} {ny:.5f} {nz:.5f}")

    for r in range(G_res - 1):
        for c in range(G_res - 1):
            if (
                msk_g[r, c] < 0.20
                and msk_g[r + 1, c] < 0.20
                and msk_g[r, c + 1] < 0.20
                and msk_g[r + 1, c + 1] < 0.20
            ):
                continue
            i00 = r * G_res + c + 1
            i01 = r * G_res + (c + 1) + 1
            i10 = (r + 1) * G_res + c + 1
            i11 = (r + 1) * G_res + (c + 1) + 1
            obj_lines.append(f"f {i00}/{i00}/{i00} {i10}/{i10}/{i10} {i11}/{i11}/{i11}")
            obj_lines.append(f"f {i00}/{i00}/{i00} {i11}/{i11}/{i11} {i01}/{i01}/{i01}")

    with open(obj_path, "w", encoding="utf-8") as f:
        f.write("\n".join(obj_lines) + "\n")

    return {
        "albedo_uv": albedo_path,
        "normal_tangent_uv": ntan_path,
        "normal_object_uv": nobj_path,
        "specular_uv": spec_path,
        "roughness_uv": rough_path,
        "opacity_uv": opac_path,
        "head_mesh_obj": obj_path,
    }


def add_tile_caption(img_u8: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    H, W, _ = img_u8.shape
    header_h = max(28, int(round(H * 0.16)))
    canvas = np.zeros((H + header_h, W, 3), dtype=np.uint8)
    canvas[:header_h, :, :] = (16, 22, 35)
    canvas[header_h:, :, :] = img_u8
    scale1 = max(0.35, min(0.65, H / 380.0))
    scale2 = max(0.30, min(0.55, H / 440.0))
    cv2.putText(canvas, title, (7, int(header_h * 0.45)), cv2.FONT_HERSHEY_SIMPLEX, scale1, (226, 232, 240), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(canvas, subtitle, (7, int(header_h * 0.85)), cv2.FONT_HERSHEY_SIMPLEX, scale2, (56, 189, 248), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (W - 1, H + header_h - 1), (45, 55, 72), 1)
    return canvas


def save_side_by_side_4x4_random_vs_real_grid(
    rand_viz_dir: str,
    epoch: int,
    real_16_rgb_list: List[np.ndarray],
    real_16_labels: List[str],
    rand_16_rgb_list: List[np.ndarray],
    mode_tag: str = "Unconditioned",
    loss_tag: str = "",
    target_res: int = 128,
) -> str:
    os.makedirs(rand_viz_dir, exist_ok=True)
    tile_sz = min(512, max(128, int(target_res)))

    def to_u8(chw: np.ndarray) -> np.ndarray:
        hwc = np.clip(np.round(chw.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        if hwc.shape[0] != tile_sz or hwc.shape[1] != tile_sz:
            hwc = cv2.resize(hwc, (tile_sz, tile_sz), interpolation=cv2.INTER_AREA)
        return hwc

    real_rows = []
    rand_rows = []
    for r in range(4):
        r_row = []
        g_row = []
        for c in range(4):
            idx = r * 4 + c
            r_tile = add_tile_caption(
                to_u8(real_16_rgb_list[idx % len(real_16_rgb_list)]),
                f"Real #{idx + 1:02d}",
                real_16_labels[idx % len(real_16_labels)],
            )
            g_tile = add_tile_caption(
                to_u8(rand_16_rgb_list[idx % len(rand_16_rgb_list)]),
                f"Random z[{idx:02d}]",
                f"Ep {epoch:04d} (Pure N(0,I))",
            )
            r_row.append(r_tile)
            g_row.append(g_tile)
        real_rows.append(np.hstack(r_row))
        rand_rows.append(np.hstack(g_row))

    left_4x4 = np.vstack(real_rows)
    right_4x4 = np.vstack(rand_rows)

    gutter_w = max(16, int(round(tile_sz * 0.15)))
    gutter = np.full((left_4x4.shape[0], gutter_w, 3), (11, 15, 25), dtype=np.uint8)
    cv2.line(gutter, (gutter_w // 2, 0), (gutter_w // 2, left_4x4.shape[0] - 1), (56, 189, 248), 2)

    body = np.hstack([left_4x4, gutter, right_4x4])
    banner_h = max(36, int(round(tile_sz * 0.25)))
    banner = np.full((banner_h, body.shape[1], 3), (11, 15, 25), dtype=np.uint8)
    scale_b = max(0.44, min(0.75, tile_sz / 250.0))
    left_title = "REAL DATASET SAMPLES (4x4 GRID)"
    right_title = f"PURE FIXED RANDOM SAMPLE z ~ N(0, I) (4x4, UNCORRELATED) | Ep {epoch:04d} ({mode_tag}) {loss_tag}"
    cv2.putText(banner, left_title, (14, int(banner_h * 0.65)), cv2.FONT_HERSHEY_SIMPLEX, scale_b, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.putText(
        banner,
        right_title,
        (left_4x4.shape[1] + gutter_w + 14, int(banner_h * 0.65)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale_b * 0.92,
        (56, 189, 248),
        1,
        cv2.LINE_AA,
    )
    cv2.line(banner, (0, banner_h - 1), (body.shape[1] - 1, banner_h - 1), (45, 55, 72), 1)

    full_canvas = np.vstack([banner, body])
    out_path = os.path.join(rand_viz_dir, f"epoch_{epoch:04d}_random_vs_real_4x4.png")
    Image.fromarray(full_canvas, mode="RGB").save(out_path, format="PNG", optimize=True)
    return out_path


def save_debug_layer_decomposition_grid(
    rand_viz_dir: str,
    epoch: int,
    g_out_dbg: Dict[str, "torch.Tensor"],
    ren_dbg: Dict[str, "torch.Tensor"],
    target_res: int = 128,
) -> str:
    os.makedirs(rand_viz_dir, exist_ok=True)
    sample_indices = [0, 1, 6, 12]
    rows_img = []
    tile_sz = min(256, max(128, int(target_res)))

    def feat_to_u8(feat_t: "torch.Tensor", idx: int) -> np.ndarray:
        arr = feat_t[idx, :3].detach().cpu().float().numpy()
        if arr.shape[0] < 3:
            arr = np.repeat(arr, 3, axis=0)[:3]
        for c in range(3):
            mn, mx = float(np.percentile(arr[c], 2)), float(np.percentile(arr[c], 98))
            arr[c] = np.clip((arr[c] - mn) / max(1e-5, mx - mn), 0.0, 1.0)
        hwc = np.clip(np.round(arr.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        if hwc.shape[0] != tile_sz or hwc.shape[1] != tile_sz:
            hwc = cv2.resize(hwc, (tile_sz, tile_sz), interpolation=cv2.INTER_NEAREST)
        return hwc

    def rgb_to_u8(rgb_t: "torch.Tensor", idx: int) -> np.ndarray:
        arr = np.clip(rgb_t[idx].detach().cpu().float().numpy(), 0.0, 1.0)
        if arr.shape[0] == 1:
            arr = np.repeat(arr, 3, axis=0)
        hwc = np.clip(np.round(arr.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        if hwc.shape[0] != tile_sz or hwc.shape[1] != tile_sz:
            hwc = cv2.resize(hwc, (tile_sz, tile_sz), interpolation=cv2.INTER_AREA)
        return hwc

    # High-contrast visualization for 4. Normal UV (2.2x XY slope gain inside foreground mask),
    # 5. Specular UV (auto-ranged inside mask), and 6. SH + Specular (rendered under 45-deg raking studio key light)
    op_dbg = g_out_dbg["opacity"].detach().float()
    fg_gate_dbg = (op_dbg > 0.15).float()

    n_obj = ren_dbg["normal_object_uv"].detach().float()
    n_boost = F.normalize(
        torch.cat([n_obj[:, 0:1] * 1.8, n_obj[:, 1:2] * 1.8, n_obj[:, 2:3]], dim=1), dim=1, eps=1e-6
    )
    n_obj_vis = torch.clamp(0.5 + 0.5 * n_boost, 0.0, 1.0) * fg_gate_dbg

    # Plot the ACTUAL `shading_map + spec_map` applied to `Final Render` (centered at neutral 1.0 with 2.5x gain)
    # and the physical Specular UV map ([0.002, 0.022] -> [0, 1]) without artificial percentile stretching:
    actual_sh_spec = ren_dbg["shading_map"].detach().float() + 3.0 * ren_dbg["spec_map"].detach().float()
    sh_vis = torch.clamp(0.5 + (actual_sh_spec - 1.0) * 2.5, 0.0, 1.0) * fg_gate_dbg
    spec_uv_vis = torch.clamp((g_out_dbg["specular_uv"].detach().float() - 0.002) / 0.020, 0.0, 1.0) * fg_gate_dbg

    for s_idx in sample_indices:
        b_idx = s_idx % g_out_dbg["rgb"].shape[0]
        c1 = add_tile_caption(feat_to_u8(g_out_dbg["debug_x64"], b_idx), f"z[{b_idx:02d}] 1. block64", "64x64 Smooth Base")
        c2 = add_tile_caption(feat_to_u8(g_out_dbg["debug_x128_res"], b_idx), f"z[{b_idx:02d}] 2. block128", "128x128 LeakyReLU")
        c3 = add_tile_caption(rgb_to_u8(g_out_dbg["rgb"], b_idx), f"z[{b_idx:02d}] 3. Albedo UV", f"Unshaded {target_res}px")
        c4 = add_tile_caption(rgb_to_u8(n_obj_vis, b_idx), f"z[{b_idx:02d}] 4. Normal UV", "2.2x XY Gain (+Y Up)")
        c5 = add_tile_caption(rgb_to_u8(spec_uv_vis, b_idx), f"z[{b_idx:02d}] 5. Specular UV", "Physical Gloss [0.002..0.022]")
        c6 = add_tile_caption(rgb_to_u8(sh_vis, b_idx), f"z[{b_idx:02d}] 6. SH + Specular", "Actual Applied Shading")
        c7 = add_tile_caption(rgb_to_u8(ren_dbg["rendered_rgb"], b_idx), f"z[{b_idx:02d}] 7. Final Render", f"Ep {epoch:04d}")
        rows_img.append(np.hstack([c1, c2, c3, c4, c5, c6, c7]))

    grid = np.vstack(rows_img)
    out_path = os.path.join(rand_viz_dir, f"epoch_{epoch:04d}_debug_layers.png")
    Image.fromarray(grid, mode="RGB").save(out_path, format="PNG", optimize=True)
    return out_path


# ==============================================================================
# 4. PORTABLE WEIGHTS EXPORTER FOR THREE.JS VISUALIZER (`cgs_face_weights.json`)
# ==============================================================================

def quantize_chw_to_b64_png(arr_chw: np.ndarray, is_signed: bool = False) -> Tuple[str, float, float]:
    hwc = arr_chw.transpose(1, 2, 0)
    if not is_signed:
        u8 = np.clip(np.round(hwc * 255.0), 0, 255).astype(np.uint8)
        mn, mx = 0.0, 1.0
    else:
        mn, mx = float(np.min(hwc)), float(np.max(hwc))
        span = max(1e-6, mx - mn)
        u8 = np.clip(np.round(((hwc - mn) / span) * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(buf, format="PNG", optimize=True)
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}", round(mn, 6), round(mx, 6)


def export_cgs_weights_for_threejs(
    out_json_path: str,
    mean_rgb_chw: np.ndarray,
    basis_rgb_kchw: np.ndarray,
    oval_mask_hw: np.ndarray,
    real_gallery_chw: List[np.ndarray],
    real_labels: List[str],
    gen_fixed_gallery_chw: List[np.ndarray],
    training_meta: Dict,
    sh_priors_list: Optional[List[Dict]] = None,
    pbr_uv_b64_dict: Optional[Dict[str, str]] = None,
) -> Dict:
    _, H, W = mean_rgb_chw.shape
    mean_b64, _, _ = quantize_chw_to_b64_png(mean_rgb_chw, is_signed=False)

    modes_encoded = []
    for k in range(min(16, basis_rgb_kchw.shape[0])):
        b64, mn, mx = quantize_chw_to_b64_png(basis_rgb_kchw[k], is_signed=True)
        modes_encoded.append({"mode_index": k, "min": mn, "max": mx, "png_b64": b64})

    mask_u8 = np.clip(np.round(oval_mask_hw * 255.0), 0, 255).astype(np.uint8)
    mask_3ch = np.stack([mask_u8, mask_u8, mask_u8], axis=-1)
    mbuf = io.BytesIO()
    Image.fromarray(mask_3ch, mode="RGB").save(mbuf, format="PNG", optimize=True)
    uv_mask_b64 = f"data:image/png;base64,{base64.b64encode(mbuf.getvalue()).decode('ascii')}"

    real_samples_b64 = []
    for i, chw in enumerate(real_gallery_chw[:6]):
        b64, _, _ = quantize_chw_to_b64_png(chw, is_signed=False)
        real_samples_b64.append({"index": i, "label": real_labels[i], "png_b64": b64})

    gen_samples_b64 = []
    for i, chw in enumerate(gen_fixed_gallery_chw[:6]):
        b64, _, _ = quantize_chw_to_b64_png(chw, is_signed=False)
        gen_samples_b64.append({"index": i, "label": f"z_rand[{i}]", "png_b64": b64})

    default_sh_priors = [
        {
            "sample_id": "00001.png",
            "source_image": "studio_default",
            "euler_deg": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
            "pose_matrix": euler_deg_to_pose_matrix(0.0, 0.0, 0.0).tolist(),
            "sh_coeffs_9x3": np.round(default_studio_sh_np(), 4).tolist(),
        }
    ]

    payload = {
        "schema_version": "6.8-pure-cgs-gan-gghead-anti-aliased-normals-milestone-saves",
        "architecture": {
            "framework": "Pure CGS-GAN (Decoupled Detail-Normal UV + Spatially Varying Specular/Roughness UV + LeakyReLU)",
            "pose_conditioned_generator": bool(training_meta.get("pose_cond", False)),
            "multi_view_regularized": bool(training_meta.get("multiview_reg", True)),
            "spherical_harmonics_lighting": True,
            "pbr_uv_maps_exported": True,
            "eye_and_inner_mouth_masked": False,
            "latent_dim": int(training_meta.get("z_dim", 128)),
            "num_shape_modes": 16,
            "num_tex_modes": int(basis_rgb_kchw.shape[0]),
            "grid_res": 64,
            "tex_res": H,
            "num_vertices": 4096,
            "num_faces_all": 7938,
            "num_faces_masked": 7938,
        },
        "training_summary": training_meta,
        "masking_config": {
            "enabled_by_default": False,
            "left_eye_center": [-0.31, 0.23],
            "right_eye_center": [0.31, 0.23],
            "eye_radii": [0.122, 0.058],
            "inner_mouth_center": [0.0, -0.455],
            "inner_mouth_radii": [0.175, 0.046],
            "uv_mask_packed_b64": uv_mask_b64,
        },
        "cgs_gallery": {
            "real_samples": real_samples_b64,
            "fixed_latent_samples": gen_samples_b64,
        },
        "canonical_uv_decoder": {
            "mean_albedo_b64": mean_b64,
            "pbr_uv_maps_b64": pbr_uv_b64_dict or {},
            "spatial_basis_modes": modes_encoded,
        },
        "sh_lighting_priors": sh_priors_list if sh_priors_list else default_sh_priors,
        "latent_Preset_anchors": [
            {
                "name": "Canonical Mean (w_avg)",
                "description": "Unconditioned CGS-GAN intrinsic albedo mean (psi = 0.0)",
                "z_shape": [0.0] * 16,
                "z_tex": [0.0] * int(basis_rgb_kchw.shape[0]),
            },
            {
                "name": "Fixed Random z_rand[0]",
                "description": "Primary tracked pure random CGS-GAN sample #0",
                "z_shape": [-0.35, 0.45, 0.30, 0.25, 0.40, 0.15, -0.10, 0.20] + [0.0] * 8,
                "z_tex": [-0.65, 0.45, 0.35, 0.20, 0.30, 0.15, -0.10, 0.20]
                + [0.0] * max(0, int(basis_rgb_kchw.shape[0]) - 8),
            },
            {
                "name": "Fixed Random z_rand[1]",
                "description": "Secondary tracked pure random CGS-GAN sample #1",
                "z_shape": [0.45, -0.30, 0.40, -0.20, 0.25, 0.35, 0.15, -0.15] + [0.0] * 8,
                "z_tex": [0.65, -0.35, 0.40, -0.20, 0.25, 0.35, 0.15, -0.15]
                + [0.0] * max(0, int(basis_rgb_kchw.shape[0]) - 8),
            },
        ],
    }

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


# ==============================================================================
# 5. MAIN PURE CGS-GAN TRAINING ROUTINE (PBR UV MAPS + NATIVE RESOLUTION)
# ==============================================================================

def sample_random_cgs_poses(batch_size: int, device: "torch.device", steep: bool = False) -> "torch.Tensor":
    M = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(batch_size, 1, 1)
    M[:, 2, 3] = -70.0
    for b in range(batch_size):
        if steep:
            yaw = math.radians(random.choice([-1.0, 1.0]) * random.uniform(18.0, 35.0))
            pitch = math.radians(random.uniform(-14.0, 14.0))
        else:
            yaw = math.radians(random.gauss(0.0, 9.0))
            pitch = math.radians(random.gauss(0.0, 6.0))
        roll = math.radians(random.gauss(0.0, 2.5))
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)
        R_y = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], device=device, dtype=torch.float32)
        R_x = torch.tensor([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], device=device, dtype=torch.float32)
        R_z = torch.tensor([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32)
        M[b, :3, :3] = R_z @ R_y @ R_x
    return M


def sample_random_sh_lighting(real_sh_batch: torch.Tensor) -> torch.Tensor:
    B = real_sh_batch.shape[0]
    dev = real_sh_batch.device
    sh_perm = torch.roll(real_sh_batch.detach(), shifts=1, dims=0)
    mix = torch.rand(B, 1, 1, device=dev, dtype=torch.float32) * 0.45
    sh_out = (1.0 - mix) * real_sh_batch.detach() + mix * sh_perm

    flip_x = (torch.rand(B, 1, 1, device=dev) < 0.5).float() * 2.0 - 1.0
    ones = torch.ones((B, 1, 1), device=dev, dtype=torch.float32)
    flip_mask = torch.cat([ones, ones, ones, flip_x, flip_x, ones, ones, flip_x, ones], dim=1)
    sh_out = sh_out * flip_mask

    # Inject true directional X/Y/Z studio key-light perturbations so View 1 and View 2 force 3D normal shading:
    delta_sh = torch.zeros_like(sh_out)
    delta_sh[:, 1:2, :] = (torch.rand(B, 1, 1, device=dev, dtype=torch.float32) * 2.0 - 1.0) * 0.18  # Y (top/bottom)
    delta_sh[:, 2:3, :] = (torch.rand(B, 1, 1, device=dev, dtype=torch.float32) * 2.0 - 1.0) * 0.08  # Z (frontal fill)
    delta_sh[:, 3:4, :] = (torch.rand(B, 1, 1, device=dev, dtype=torch.float32) * 2.0 - 1.0) * 0.22  # X (left/right raking)
    delta_sh[:, 4:5, :] = delta_sh[:, 1:2, :] * delta_sh[:, 3:4, :] * 0.50
    delta_sh[:, 7:8, :] = delta_sh[:, 3:4, :] * 0.25
    sh_pert = sh_out + delta_sh
    sh_0 = torch.clamp(sh_pert[:, 0:1, :], 0.76, 0.96)
    sh_1_4 = torch.clamp(sh_pert[:, 1:4, :], -0.32, 0.32)
    sh_4_9 = torch.clamp(sh_pert[:, 4:9, :], -0.12, 0.12)
    return torch.cat([sh_0, sh_1_4, sh_4_9], dim=1)


def compute_spatial_variance_hinge_loss(
    z: torch.Tensor,
    fake_albedo: torch.Tensor,
    real_fg_rgb: torch.Tensor,
    real_mask: torch.Tensor,
) -> torch.Tensor:
    if z.shape[0] < 2:
        return torch.tensor(0.0, device=z.device, dtype=torch.float32)

    m8 = (F.adaptive_avg_pool2d(real_mask, (8, 8)) > 0.4).float().mean(dim=0, keepdim=True)
    fake_8 = F.adaptive_avg_pool2d(fake_albedo, (8, 8))
    real_8 = F.adaptive_avg_pool2d(real_fg_rgb, (8, 8)).detach()

    fake_std = torch.sqrt(torch.var(fake_8, dim=0, unbiased=False, keepdim=True) + 1e-5)
    real_std = torch.sqrt(torch.var(real_8, dim=0, unbiased=False, keepdim=True) + 1e-5)
    hinge_std = (F.relu(real_std * 0.90 - fake_std) * m8).mean()

    f8_struct = (fake_8 - fake_8.mean(dim=(2, 3), keepdim=True)) * m8
    r8_struct = (real_8 - real_8.mean(dim=(2, 3), keepdim=True)) * m8
    target_struct_diff = torch.mean(torch.abs(r8_struct - torch.roll(r8_struct, shifts=1, dims=0))).detach()

    z_rev = torch.roll(z, shifts=1, dims=0)
    f_rev = torch.roll(f8_struct, shifts=1, dims=0)
    dz = torch.mean(torch.abs(z - z_rev), dim=1).clamp(min=0.4, max=2.0)
    df = torch.mean(torch.abs(f8_struct - f_rev), dim=(1, 2, 3))
    mode_seek = F.relu(target_struct_diff * 0.85 - (df / dz)).mean()

    return hinge_std + 0.50 * mode_seek


def sample_orthogonal_fixed_latents_torch(
    num_samples: int, z_dim: int, device: "torch.device", seed: int = 42
) -> "torch.Tensor":
    g_rng = torch.Generator(device=device)
    g_rng.manual_seed(int(seed))
    raw = torch.randn((z_dim, num_samples), generator=g_rng, device=device, dtype=torch.float32)
    q_mat, _ = torch.linalg.qr(raw, mode="reduced")
    z_fixed = (q_mat.T * math.sqrt(float(z_dim))).contiguous()
    return z_fixed


def train_cgs_gan(args: argparse.Namespace) -> Dict:
    args = resolve_model_capacity_args(args)
    if not TORCH_AVAILABLE:
        return bootstrap_cgs_gan_fallback(args)

    output_dir = os.path.abspath(args.output_dir)
    rand_viz_dir = (
        os.path.abspath(args.rand_viz_dir)
        if getattr(args, "rand_viz_dir", "")
        else (os.path.abspath(args.viz_dir) if args.viz_dir else os.path.join(output_dir, "visualizations_random_4x4"))
    )
    snap_dir = os.path.join(output_dir, "weights_snapshots")
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    pbr_dir = os.path.join(output_dir, "pbr_uv_maps")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(rand_viz_dir, exist_ok=True)
    os.makedirs(snap_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(pbr_dir, exist_ok=True)

    weights_json_path = (
        os.path.abspath(args.out_weights) if args.out_weights else os.path.join(output_dir, "cgs_face_weights.json")
    )
    ckpt_path = (
        os.path.abspath(args.checkpoint) if args.checkpoint else os.path.join(output_dir, "cgs_checkpoint.pt")
    )

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    g_pose_cond_gate = 1.0 if args.pose_cond else 0.0
    d_pose_cond_gate = 1.0
    g_expr_cond_gate = 1.0 if getattr(args, "expr_cond", False) else 0.0
    d_expr_cond_gate = 1.0 if getattr(args, "expr_cond", False) else 0.0
    cond_dropout = float(np.clip(getattr(args, "cond_dropout", 0.15), 0.0, 0.5))
    mode_tag = "+".join(
        [t for t, en in (("Pose", args.pose_cond), ("Expr", getattr(args, "expr_cond", False))) if en]
    ) or "Pure-CGS-GAN"

    dataset = CGSFaceDataset(
        args.data_dir,
        img_res=args.tex_res,
        augment=True,
        rot_deg=args.rot_deg,
        color_aug=not args.no_color_aug,
        require_expr=bool(getattr(args, "expr_cond", False)),
    )
    steps_per_epoch = max(10, len(dataset) // max(1, args.batch_size))
    sampler = dataset.build_sampler(num_samples=steps_per_epoch * args.batch_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=min(4, args.num_workers) if len(dataset) > 16 else 0,
        pin_memory=(device.type == "cuda"),
    )

    G = CGSGenerator(
        z_dim=args.z_dim,
        w_dim=args.w_dim,
        img_res=args.tex_res,
        base_ch=args.base_ch,
        map_depth=args.map_depth,
    ).to(device)
    renderer = CGSGaussianRenderer(img_res=args.tex_res).to(device)
    D = CGSDiscriminator(in_channels=3, base_ch=args.d_base_ch, img_res=args.tex_res).to(device)
    diff_aug = CGSDiffAugment(init_p=args.aug_prob, ada_target=0.35).to(device)

    eval_dataset = CGSFaceDataset(args.data_dir, img_res=args.tex_res, augment=False)
    studio_bg = np.array([0.0, 0.0, 0.0], dtype=np.float32).reshape(3, 1, 1)

    real_16_rgb: List[np.ndarray] = []
    real_16_labels: List[str] = []
    real_6_fg_t: List[torch.Tensor] = []
    real_6_mask_t: List[torch.Tensor] = []
    real_6_pose_t: List[torch.Tensor] = []
    stride_16 = max(1, len(eval_dataset) // 16)
    for i in range(16):
        item16 = eval_dataset[(i * stride_16) % len(eval_dataset)]
        fg16 = item16["fg_rgb"].numpy()
        msk16 = item16["mask"].numpy()
        comp16 = fg16 * msk16 + studio_bg * (1.0 - msk16)
        real_16_rgb.append(comp16)
        yp16 = item16["yaw_pitch"].numpy()
        real_16_labels.append(f"Y{yp16[0]:+.0f} P{yp16[1]:+.0f}")
        if i < 6:
            real_6_fg_t.append(item16["fg_rgb"])
            real_6_mask_t.append(item16["mask"])
            real_6_pose_t.append(item16["pose"])

    real_6_fg = torch.stack(real_6_fg_t, dim=0).to(device, dtype=torch.float32)
    real_6_mask = torch.stack(real_6_mask_t, dim=0).to(device, dtype=torch.float32)
    real_6_pose = torch.stack(real_6_pose_t, dim=0).to(device, dtype=torch.float32)

    G_ema = copy.deepcopy(G).eval().requires_grad_(False)
    z_rand_fixed_16 = sample_orthogonal_fixed_latents_torch(16, args.z_dim, device, seed=777)

    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr_g, betas=(0.0, 0.99))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr_d * 0.5, betas=(0.0, 0.99))

    start_epoch = 0
    resumed_from_res = args.tex_res
    is_resumed_run = False
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        ckpt_res, target_res = load_generator_cross_resolution(G, ckpt["G"], device)
        load_generator_cross_resolution(G_ema, ckpt.get("G_ema", ckpt["G"]), device)
        resumed_from_res = ckpt_res
        is_resumed_run = True

        d_model_dict = D.state_dict()
        d_compat = {}
        ckpt_d = ckpt.get("D", {})
        for k, v in ckpt_d.items():
            target_k = k
            if k not in d_model_dict and k.endswith(".weight") and (k + "_orig") in d_model_dict:
                target_k = k + "_orig"
            if target_k not in d_model_dict:
                continue
            target_t = d_model_dict[target_k]
            if v.shape == target_t.shape:
                d_compat[target_k] = v.to(device, dtype=target_t.dtype)
            elif v.ndim == target_t.ndim:
                out_t = target_t.clone()
                slices = tuple(slice(0, min(int(sv), int(st))) for sv, st in zip(v.shape, out_t.shape))
                out_t[slices] = v[slices].to(device, dtype=target_t.dtype)
                d_compat[target_k] = out_t
        D.load_state_dict(d_compat, strict=False)

        def _try_load_opt_state(opt: torch.optim.Optimizer, sd: Optional[dict], target_lr: float, label: str) -> None:
            if not sd or "param_groups" not in sd:
                return
            try:
                cur_params = [p for pg in opt.param_groups for p in pg["params"]]
                ckpt_pids = [pid for pg in sd["param_groups"] for pid in pg["params"]]
                if len(cur_params) != len(ckpt_pids):
                    print(
                        f"[CGS-GAN] Skipping {label} momentum load (param count changed: "
                        f"ckpt={len(ckpt_pids)} vs current={len(cur_params)}); starting fresh Adam state."
                    )
                    return
                st_map = sd.get("state", {})
                for p, pid in zip(cur_params, ckpt_pids):
                    p_st = st_map.get(pid)
                    if p_st and "exp_avg" in p_st and tuple(p_st["exp_avg"].shape) != tuple(p.shape):
                        print(f"[CGS-GAN] Skipping {label} momentum load (shape mismatch); starting fresh Adam state.")
                        return
                opt.load_state_dict(sd)
                for pg in opt.param_groups:
                    pg["lr"] = target_lr
            except Exception as exc_opt:
                print(f"[CGS-GAN] Skipping {label} momentum load ({exc_opt}); starting fresh Adam state.")

        if ckpt_res == target_res:
            _try_load_opt_state(opt_G, ckpt.get("opt_G"), args.lr_g, "opt_G")
            _try_load_opt_state(opt_D, ckpt.get("opt_D"), args.lr_d * 0.5, "opt_D")

        if "z_rand_fixed_16" in ckpt and ckpt["z_rand_fixed_16"].shape == z_rand_fixed_16.shape:
            z_rand_fixed_16.copy_(ckpt["z_rand_fixed_16"].to(device, dtype=torch.float32))
        start_epoch = int(ckpt.get("epoch", 0))
        print(
            f"[CGS-GAN] Cross-Res Resumed from {args.resume}: "
            f"{ckpt_res}x{ckpt_res} -> {target_res}x{target_res} "
            f"(start_epoch={start_epoch}, alpha_128={G.alpha_128.item():.2f}, alpha_256={G.alpha_256.item():.2f})"
        )

    active_blur_init_sigma = (
        0.0 if (is_resumed_run and not getattr(args, "force_blur_on_resume", False)) else float(args.blur_init_sigma)
    )

    scaler_D = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_G = torch.amp.GradScaler("cuda", enabled=use_amp)

    g_params = sum(p.numel() for p in G.parameters())
    d_params = sum(p.numel() for p in D.parameters())
    total_params = g_params + d_params
    param_mb = (
        sum(p.numel() * p.element_size() for p in G.parameters())
        + sum(p.numel() * p.element_size() for p in D.parameters())
    ) / (1024 ** 2)
    print(
        f"[CGS-GAN] Dataset: {len(dataset)} images | Res: {args.tex_res}x{args.tex_res} | Mode: {mode_tag}\n"
        f"          Capacity: model_size={args.model_size} (base_ch={args.base_ch}, d_base_ch={args.d_base_ch}, "
        f"z_dim={args.z_dim}, w_dim={args.w_dim}, map_depth={args.map_depth})\n"
        f"          Params:   G={g_params:,} | D={d_params:,} | Total={total_params:,} ({param_mb:.2f} MB)\n"
        f"          PBR UVs:  Albedo + Tangent/Object Normal + T-Zone Specular/Roughness + OBJ Mesh -> {pbr_dir}\n"
        f"          Stabilizers: Blur Warmup (sigma0={active_blur_init_sigma:.1f}, fade={args.blur_fade_kimg:.0f} kimg) | "
        f"Lazy R1 (gamma={args.r1_gamma:.2f}) | True ADA r_t (p_init={diff_aug.p:.2f}, target=0.35, cap=0.45)"
    )

    frontal_pose_16 = (
        torch.from_numpy(euler_deg_to_pose_matrix(0.0, 0.0, 0.0))
        .to(device, dtype=torch.float32)
        .unsqueeze(0)
        .expand(16, -1, -1)
    )
    bg_viz_16 = torch.zeros((16, 3, 1, 1), device=device, dtype=torch.float32)

    def evaluate_and_export(curr_epoch: int, g_loss_v: float, d_loss_v: float) -> Dict:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        G_ema.eval()
        with torch.no_grad():
            anchor_sh = G_ema.estimate_sh_lighting(real_6_fg, real_6_mask, pose_matrix=real_6_pose)

            # Evaluate 16 fixed random latents in micro-batches of 4 and offload to CPU immediately (saves >8 GB VRAM at 512px!):
            g_chunks: List[Dict[str, torch.Tensor]] = []
            r_chunks: List[Dict[str, torch.Tensor]] = []
            for c_start in range(0, 16, 4):
                c_end = min(16, c_start + 4)
                gc = G_ema(
                    z_rand_fixed_16[c_start:c_end],
                    pose_matrix=frontal_pose_16[c_start:c_end],
                    pose_cond_gate=g_pose_cond_gate,
                    truncation_psi=0.95,
                    noise_mode="const",
                    return_debug=True,
                )
                rc = renderer(gc, frontal_pose_16[c_start:c_end], bg_viz_16[c_start:c_end], sh_coeffs=None)
                g_chunks.append({k: v.detach().cpu() for k, v in gc.items() if isinstance(v, torch.Tensor) and v.ndim >= 1})
                r_chunks.append({k: v.detach().cpu() for k, v in rc.items() if isinstance(v, torch.Tensor) and v.ndim >= 3})
                del gc, rc

            g_out_rand_16 = {k: torch.cat([ch[k] for ch in g_chunks], dim=0) for k in g_chunks[0].keys()}
            ren_rand_dict = {k: torch.cat([ch[k] for ch in r_chunks], dim=0) for k in r_chunks[0].keys()}
            del g_chunks, r_chunks
            ren_rand_16 = ren_rand_dict["rendered_rgb"].numpy()

            z_zero = torch.zeros((1, args.z_dim), device=device, dtype=torch.float32)
            g_mean_gpu = G_ema(z_zero, pose_matrix=frontal_pose_16[0:1], truncation_psi=0.0, noise_mode="none")
            ren_mean_gpu = renderer(g_mean_gpu, frontal_pose_16[0:1], bg_viz_16[0:1], sh_coeffs=None)
            g_mean = {k: v.detach().cpu() for k, v in g_mean_gpu.items() if isinstance(v, torch.Tensor)}
            ren_mean_dict = {k: v.detach().cpu() for k, v in ren_mean_gpu.items() if isinstance(v, torch.Tensor) and v.ndim >= 3}
            del g_mean_gpu, ren_mean_gpu
            mean_rgb_np = g_mean["rgb"][0].numpy()
            learned_mask_np = g_mean["opacity"][0, 0].numpy()

            # Export full-resolution PBR UV maps + registered .obj mesh for Canonical Mean and Sample z[00]
            export_pbr_uv_maps_and_obj(
                pbr_dir=pbr_dir,
                prefix="canonical_mean",
                albedo_chw=mean_rgb_np,
                normal_tangent_chw=ren_mean_dict["normal_tangent_uv"][0].numpy(),
                normal_object_chw=ren_mean_dict["normal_object_uv"][0].numpy(),
                specular_hw=g_mean["specular_uv"][0, 0].numpy(),
                roughness_hw=g_mean["roughness_uv"][0, 0].numpy(),
                opacity_hw=learned_mask_np,
                mu_xyz_chw=g_mean["mu_xyz"][0].numpy(),
                mesh_grid_res=64,
            )
            export_pbr_uv_maps_and_obj(
                pbr_dir=pbr_dir,
                prefix="sample_z00",
                albedo_chw=g_out_rand_16["rgb"][0].numpy(),
                normal_tangent_chw=ren_rand_dict["normal_tangent_uv"][0].numpy(),
                normal_object_chw=ren_rand_dict["normal_object_uv"][0].numpy(),
                specular_hw=g_out_rand_16["specular_uv"][0, 0].numpy(),
                roughness_hw=g_out_rand_16["roughness_uv"][0, 0].numpy(),
                opacity_hw=g_out_rand_16["opacity"][0, 0].numpy(),
                mu_xyz_chw=g_out_rand_16["mu_xyz"][0].numpy(),
                mesh_grid_res=64,
            )

            ntan_b64, _, _ = quantize_chw_to_b64_png(
                np.clip(0.5 + 0.5 * ren_mean_dict["normal_tangent_uv"][0].numpy(), 0.0, 1.0), is_signed=False
            )
            nobj_b64, _, _ = quantize_chw_to_b64_png(
                np.clip(0.5 + 0.5 * ren_mean_dict["normal_object_uv"][0].numpy(), 0.0, 1.0), is_signed=False
            )
            spec_3ch = np.repeat(np.clip(g_mean["specular_uv"][0].numpy() / 0.042, 0.0, 1.0), 3, axis=0)
            rough_3ch = np.repeat(np.clip(g_mean["roughness_uv"][0].numpy(), 0.0, 1.0), 3, axis=0)
            spec_b64, _, _ = quantize_chw_to_b64_png(spec_3ch, is_signed=False)
            rough_b64, _, _ = quantize_chw_to_b64_png(rough_3ch, is_signed=False)
            pbr_b64_dict = {
                "normal_tangent_uv_b64": ntan_b64,
                "normal_object_uv_b64": nobj_b64,
                "specular_uv_b64": spec_b64,
                "roughness_uv_b64": rough_b64,
            }

            num_export_modes = min(16, args.z_dim)
            z_probes = torch.zeros((num_export_modes, args.z_dim), device=device, dtype=torch.float32)
            for k in range(num_export_modes):
                z_probes[k, k] = 1.5
            mode_rgb_chunks = []
            for m_start in range(0, num_export_modes, 4):
                m_end = min(num_export_modes, m_start + 4)
                gm = G_ema(
                    z_probes[m_start:m_end],
                    pose_matrix=frontal_pose_16[0 : m_end - m_start],
                    truncation_psi=1.0,
                    noise_mode="none",
                )
                mode_rgb_chunks.append(gm["rgb"].detach().cpu())
                del gm
            modes_rgb_cpu = torch.cat(mode_rgb_chunks, dim=0)
            basis_np = (modes_rgb_cpu - g_mean["rgb"]).numpy()
            del modes_rgb_cpu, mode_rgb_chunks

            sh_priors_export = []
            anchor_sh_np = anchor_sh.cpu().numpy()
            for i in range(6):
                sh_priors_export.append(
                    {
                        "sample_id": f"sample_{i + 1:02d}.png",
                        "source_image": f"real_sample_{i + 1}",
                        "euler_deg": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
                        "pose_matrix": real_6_pose[i].cpu().numpy().round(4).tolist(),
                        "sh_coeffs_9x3": np.round(anchor_sh_np[i], 4).tolist(),
                    }
                )

        loss_str = f"G={g_loss_v:.3f} D={d_loss_v:.3f}" if curr_epoch > 0 else "Init Epoch 0"
        rand_viz_path = save_side_by_side_4x4_random_vs_real_grid(
            rand_viz_dir=rand_viz_dir,
            epoch=curr_epoch,
            real_16_rgb_list=real_16_rgb,
            real_16_labels=real_16_labels,
            rand_16_rgb_list=[ren_rand_16[i] for i in range(16)],
            mode_tag=f"{args.tex_res}px {mode_tag}",
            loss_tag=loss_str,
            target_res=args.tex_res,
        )
        dbg_viz_path = save_debug_layer_decomposition_grid(
            rand_viz_dir=rand_viz_dir,
            epoch=curr_epoch,
            g_out_dbg=g_out_rand_16,
            ren_dbg=ren_rand_dict,
            target_res=args.tex_res,
        )

        vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0
        meta = {
            "epoch": curr_epoch,
            "num_images": len(dataset),
            "tex_res": args.tex_res,
            "resumed_from_res": resumed_from_res,
            "alpha_128": round(float(G_ema.alpha_128.item()), 3),
            "alpha_256": round(float(G_ema.alpha_256.item()), 3),
            "alpha_512": round(float(G_ema.alpha_512.item()), 3),
            "mode": mode_tag,
            "pose_cond": bool(args.pose_cond),
            "multiview_reg": bool(args.multiview_reg),
            "sh_lighting": True,
            "ada_p": round(diff_aug.p, 3),
            "ada_rt": round(diff_aug.last_rt, 3),
            "g_loss": round(g_loss_v, 4),
            "d_loss": round(d_loss_v, 4),
            "peak_vram_mb": vram_mb,
            "z_dim": args.z_dim,
        }
        payload = export_cgs_weights_for_threejs(
            out_json_path=weights_json_path,
            mean_rgb_chw=mean_rgb_np,
            basis_rgb_kchw=basis_np,
            oval_mask_hw=learned_mask_np,
            real_gallery_chw=real_16_rgb[:6],
            real_labels=real_16_labels[:6],
            gen_fixed_gallery_chw=[ren_rand_16[i] for i in range(6)],
            training_meta=meta,
            sh_priors_list=sh_priors_export,
            pbr_uv_b64_dict=pbr_b64_dict,
        )
        ckpt_dict = {
            "G": G.state_dict(),
            "G_ema": G_ema.state_dict(),
            "D": D.state_dict(),
            "opt_G": opt_G.state_dict(),
            "opt_D": opt_D.state_dict(),
            "z_rand_fixed_16": z_rand_fixed_16,
            "tex_res": args.tex_res,
            "epoch": curr_epoch,
            "pose_cond": bool(args.pose_cond),
            "expr_cond": bool(getattr(args, "expr_cond", False)),
        }
        torch.save(ckpt_dict, ckpt_path)
        save_every_n = max(1, int(getattr(args, "save_every", 25)))
        if curr_epoch > 0 and (curr_epoch % save_every_n == 0 or curr_epoch == start_epoch + args.epochs):
            ms_ckpt_path = os.path.join(ckpt_dir, f"cgs_checkpoint_ep{curr_epoch:04d}.pt")
            ms_json_path = os.path.join(ckpt_dir, f"cgs_face_weights_ep{curr_epoch:04d}.json")
            torch.save(ckpt_dict, ms_ckpt_path)
            with open(ms_json_path, "w", encoding="utf-8") as mf:
                json.dump(payload, mf, indent=2)
            export_pbr_uv_maps_and_obj(
                pbr_dir=pbr_dir,
                prefix=f"ep{curr_epoch:04d}_canonical_mean",
                albedo_chw=mean_rgb_np,
                normal_tangent_chw=ren_mean_dict["normal_tangent_uv"][0].numpy(),
                normal_object_chw=ren_mean_dict["normal_object_uv"][0].numpy(),
                specular_hw=g_mean["specular_uv"][0, 0].numpy(),
                roughness_hw=g_mean["roughness_uv"][0, 0].numpy(),
                opacity_hw=learned_mask_np,
                mu_xyz_chw=g_mean["mu_xyz"][0].numpy(),
                mesh_grid_res=64,
            )
            print(f"[CGS-GAN] Saved milestone checkpoint -> {ms_ckpt_path} & {ms_json_path}")
        print(
            f"[CGS-GAN] Saved epoch {curr_epoch:04d} ({args.tex_res}x{args.tex_res}) "
            f"4x4 Random vs Real -> {rand_viz_path} | Debug Layers -> {dbg_viz_path}"
        )
        del g_out_rand_16, ren_rand_dict, g_mean, ren_mean_dict
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return payload

    final_payload = evaluate_and_export(start_epoch, 0.0, 0.0)
    history: List[Dict] = []

    r1_interval = 16
    last_r1_val = 0.0
    stage_seen_images = 0
    fade_images = max(1.0, float(args.blur_fade_kimg) * 1000.0)
    res_r1_scale = max(1.0, (float(args.tex_res) / 256.0) ** 1.5)
    feat_real_mean_ema: Optional[torch.Tensor] = None
    feat_real_std_ema: Optional[torch.Tensor] = None

    for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
        t_ep = time.time()
        g_accum, d_accum, n_steps = 0.0, 0.0, 0

        ep_rel = epoch - start_epoch
        total_ep = max(1, args.epochs)
        prog_frac = min(1.0, max(0.0, float(ep_rel) / float(total_ep)))
        # Cosine LR decay after 15% of training down to 25% of base LR to prevent late-epoch blow-up:
        if prog_frac <= 0.15:
            lr_mult = 1.0
        else:
            cos_t = (prog_frac - 0.15) / 0.85
            lr_mult = 0.25 + 0.75 * (0.5 * (1.0 + math.cos(math.pi * cos_t)))
        for pg in opt_G.param_groups:
            pg["lr"] = args.lr_g * lr_mult
        for pg in opt_D.param_groups:
            pg["lr"] = (args.lr_d * 0.5) * lr_mult
        if args.prog_grow:
            prog_t = float(ep_rel) / float(total_ep)
            a128 = min(1.0, max(0.0, (prog_t - 0.10) / 0.30)) if args.tex_res >= 128 else 0.0
            a256 = min(1.0, max(0.0, (prog_t - 0.35) / 0.30)) if args.tex_res >= 256 else 0.0
            a512 = min(1.0, max(0.0, (prog_t - 0.65) / 0.30)) if args.tex_res >= 512 else 0.0
            G.alpha_128.fill_(a128)
            G.alpha_256.fill_(a256)
            G.alpha_512.fill_(a512)
        elif resumed_from_res < args.tex_res:
            fade = min(1.0, 0.25 + 0.75 * (float(ep_rel) / float(min(15, total_ep))))
            if resumed_from_res <= 64 and args.tex_res >= 128:
                G.alpha_128.fill_(fade)
            if resumed_from_res <= 128 and args.tex_res >= 256:
                G.alpha_256.fill_(fade)
            if resumed_from_res <= 256 and args.tex_res >= 512:
                G.alpha_512.fill_(fade)

        curr_blur_sigma = 0.0
        for step_idx, batch in enumerate(loader):
            real_fg_rgb = batch["fg_rgb"].to(device, dtype=torch.float32)
            real_mask = batch["mask"].to(device, dtype=torch.float32)
            real_pose = batch["pose"].to(device, dtype=torch.float32)
            real_expr = batch["expr"].to(device, dtype=torch.float32)
            B = real_fg_rgb.shape[0]
            stage_seen_images += B

            # Conditioning dropout keeps identity `z` disentangled from pose/expression
            step_g_pose_gate = 0.0 if (g_pose_cond_gate > 0.0 and random.random() < cond_dropout) else g_pose_cond_gate
            step_g_expr_gate = 0.0 if (g_expr_cond_gate > 0.0 and random.random() < cond_dropout) else g_expr_cond_gate

            if active_blur_init_sigma > 0.0:
                blur_prog = min(1.0, float(stage_seen_images) / fade_images)
                curr_blur_sigma = active_blur_init_sigma * (1.0 - blur_prog) * (float(args.tex_res) / 128.0)
            else:
                curr_blur_sigma = 0.0

            if args.random_bg:
                bg_rgb = torch.rand(B, 3, 1, 1, device=device, dtype=torch.float32)
                bg_fake_1 = torch.rand(B, 3, 1, 1, device=device, dtype=torch.float32)
                bg_fake_2 = torch.rand(B, 3, 1, 1, device=device, dtype=torch.float32)
            else:
                bg_rgb = torch.zeros((B, 3, 1, 1), device=device, dtype=torch.float32)
                bg_fake_1 = torch.zeros((B, 3, 1, 1), device=device, dtype=torch.float32)
                bg_fake_2 = torch.zeros((B, 3, 1, 1), device=device, dtype=torch.float32)

            real_posed_comp = real_fg_rgb * real_mask + bg_rgb * (1.0 - real_mask)

            # 1. Discriminator Step
            opt_D.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                with torch.no_grad():
                    real_sh_d = G.estimate_sh_lighting(real_fg_rgb, real_mask, pose_matrix=real_pose)
                    rand_sh_d = sample_random_sh_lighting(real_sh_d)
                    z_pure_d = F.normalize(
                        torch.randn(B, args.z_dim, device=device, dtype=torch.float32), dim=1
                    ) * math.sqrt(float(args.z_dim))
                    g_rand_d = G(
                        z_pure_d,
                        pose_matrix=real_pose,
                        pose_cond_gate=step_g_pose_gate,
                        expr_vec=real_expr,
                        expr_cond_gate=step_g_expr_gate,
                        update_ema=False,
                    )
                    fake_ren = renderer(g_rand_d, real_pose, bg_fake_1, sh_coeffs=rand_sh_d)

                real_blurred_d = apply_cgs_blur_warmup(real_posed_comp, curr_blur_sigma)
                fake_blurred_d = apply_cgs_blur_warmup(fake_ren["rendered_rgb"].detach(), curr_blur_sigma)

                real_aug = diff_aug(real_blurred_d)
                fake_aug = diff_aug(fake_blurred_d)
                d_real = D(real_aug, real_pose, pose_cond_gate=d_pose_cond_gate, expr_vec=real_expr, expr_cond_gate=d_expr_cond_gate)
                d_fake = D(fake_aug, real_pose, pose_cond_gate=d_pose_cond_gate, expr_vec=real_expr, expr_cond_gate=d_expr_cond_gate)
                d_adv_loss = F.softplus(-d_real).mean() + F.softplus(d_fake).mean()
                d_loss = d_adv_loss

            # Lazy R1 Gradient Penalty in FP32 (normalized by spatial pixel count so 512x512 R1 never chokes high-freq D filters!)
            if args.r1_gamma > 0.0 and step_idx % r1_interval == 0:
                with torch.amp.autocast(device.type, enabled=False):
                    real_r1_in = real_blurred_d.detach().float().requires_grad_(True)
                    d_real_r1 = D(
                        real_r1_in,
                        real_pose.float(),
                        pose_cond_gate=d_pose_cond_gate,
                        expr_vec=real_expr.float(),
                        expr_cond_gate=d_expr_cond_gate,
                    )
                    grad_real = torch.autograd.grad(
                        outputs=d_real_r1.sum(),
                        inputs=real_r1_in,
                        create_graph=True,
                        only_inputs=True,
                    )[0]
                    # Resolution-invariant R1 (scaled to 64x64 reference pixel count = 12,288):
                    r1_penalty = grad_real.pow(2).mean(dim=(1, 2, 3)).mean() * (3.0 * 160.0 * 160.0)
                    last_r1_val = float(r1_penalty.detach().item())
                    d_loss = d_adv_loss + (0.5 * float(args.r1_gamma) * r1_interval) * r1_penalty

            scaler_D.scale(d_loss).backward()
            scaler_D.unscale_(opt_D)
            torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=2.0)
            scaler_D.step(opt_D)
            scaler_D.update()

            if args.ada and step_idx % 4 == 0:
                diff_aug.update_ada_p(d_real)

            # 2. Pure CGS-GAN Generator Step
            opt_G.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                with torch.no_grad():
                    real_sh = G.estimate_sh_lighting(real_fg_rgb, real_mask, pose_matrix=real_pose)
                    _, feat_real_ref = D(
                        diff_aug(apply_cgs_blur_warmup(real_posed_comp, curr_blur_sigma)),
                        real_pose,
                        pose_cond_gate=d_pose_cond_gate,
                        expr_vec=real_expr,
                        expr_cond_gate=d_expr_cond_gate,
                        return_features=True,
                    )

                z_pure = F.normalize(
                    torch.randn(B, args.z_dim, device=device, dtype=torch.float32), dim=1
                ) * math.sqrt(float(args.z_dim))
                g_rand = G(
                    z_pure,
                    pose_matrix=real_pose,
                    pose_cond_gate=step_g_pose_gate,
                    expr_vec=real_expr,
                    expr_cond_gate=step_g_expr_gate,
                    update_ema=True,
                )

                # View 1: Render at dataset camera pose `real_pose`
                sh_novel_1 = sample_random_sh_lighting(real_sh)
                ren_1 = renderer(g_rand, real_pose, bg_fake_1, sh_coeffs=sh_novel_1)
                ren_1_blur = apply_cgs_blur_warmup(ren_1["rendered_rgb"], curr_blur_sigma)
                d_fake_1, feat_fake_1 = D(
                    diff_aug(ren_1_blur),
                    real_pose,
                    pose_cond_gate=d_pose_cond_gate,
                    expr_vec=real_expr,
                    expr_cond_gate=d_expr_cond_gate,
                    return_features=True,
                )
                adv_1 = F.softplus(-d_fake_1).mean()

                # View 2: Render the same identity `z_pure` from a second camera pose
                loss_pose_consist = torch.tensor(0.0, device=device, dtype=torch.float32)
                if args.multiview_reg:
                    pose_aux = (
                        torch.roll(real_pose, shifts=1, dims=0)
                        if B >= 2
                        else sample_random_cgs_poses(B, device, steep=True)
                    )
                    if step_g_pose_gate > 0.0:
                        g_rand_aux = G(
                            z_pure,
                            pose_matrix=pose_aux,
                            pose_cond_gate=step_g_pose_gate,
                            expr_vec=real_expr,
                            expr_cond_gate=step_g_expr_gate,
                            update_ema=False,
                        )
                        loss_pose_consist = F.l1_loss(g_rand_aux["rgb"], g_rand["rgb"].detach())
                    else:
                        g_rand_aux = g_rand

                    sh_novel_2 = sample_random_sh_lighting(real_sh)
                    ren_2 = renderer(g_rand_aux, pose_aux, bg_fake_2, sh_coeffs=sh_novel_2)
                    ren_2_blur = apply_cgs_blur_warmup(ren_2["rendered_rgb"], curr_blur_sigma)
                    d_fake_2 = D(
                        diff_aug(ren_2_blur),
                        pose_aux,
                        pose_cond_gate=d_pose_cond_gate,
                        expr_vec=real_expr,
                        expr_cond_gate=d_expr_cond_gate,
                        return_features=False,
                    )
                    adv_2 = F.softplus(-d_fake_2).mean()
                    adv_loss = 0.50 * (adv_1 + adv_2) + 0.25 * loss_pose_consist
                else:
                    adv_loss = adv_1

                with torch.no_grad():
                    cur_f_mean = feat_real_ref.detach().float().mean(dim=0)
                    cur_f_std = torch.sqrt(feat_real_ref.detach().float().var(dim=0, unbiased=False) + 1e-5)
                    if feat_real_mean_ema is None or feat_real_mean_ema.shape != cur_f_mean.shape:
                        feat_real_mean_ema = cur_f_mean.clone()
                        feat_real_std_ema = cur_f_std.clone()
                    else:
                        feat_real_mean_ema.lerp_(cur_f_mean, 0.05)
                        feat_real_std_ema.lerp_(cur_f_std, 0.05)

                loss_fm = F.l1_loss(feat_fake_1.float().mean(dim=0), feat_real_mean_ema) + 0.5 * F.l1_loss(
                    torch.sqrt(feat_fake_1.float().var(dim=0, unbiased=False) + 1e-5),
                    feat_real_std_ema,
                )

                loss_var = compute_spatial_variance_hinge_loss(
                    z_pure, g_rand["rgb"], real_fg_rgb, real_mask
                )
                var_weight = 0.35 + 1.15 * max(0.0, 1.0 - float(stage_seen_images) / 120000.0)

                loss_sil = F.l1_loss(ren_1["alpha"].mean(dim=0), real_mask.mean(dim=0))

                # 2nd-order Laplacian thin-plate bending energy on 32x32 learned geometry + convex forehead dome guard:
                xyz_32 = g_rand["xyz_32"]
                lap_u = xyz_32[:, :, :, 2:] - 2.0 * xyz_32[:, :, :, 1:-1] + xyz_32[:, :, :, :-2]
                lap_v = xyz_32[:, :, 2:, :] - 2.0 * xyz_32[:, :, 1:-1, :] + xyz_32[:, :, :-2, :]
                loss_bend = torch.mean(lap_u ** 2) + torch.mean(lap_v ** 2)

                # Prevent the upper forehead (rows 2..12 of 32x32) from inverting into a concave overhang (dz_dv < 0):
                dz32_v_top = xyz_32[:, :, 3:13, :] - xyz_32[:, :, 2:12, :]
                loss_convex_dome = torch.mean(F.relu(-dz32_v_top))

                # GGHead-style UV Total Variation (TV) loss on detail normals (preserves sharp edges while suppressing pixel noise):
                dn_uv = g_rand["detail_normal_delta"]
                loss_tv_normal = (
                    torch.mean(torch.abs(dn_uv[:, :, :, 1:] - dn_uv[:, :, :, :-1]))
                    + torch.mean(torch.abs(dn_uv[:, :, 1:, :] - dn_uv[:, :, :-1, :]))
                )

                # Bilateral symmetry regularizer on 16x16 coarse albedo & opacity to keep left/right eyes horizontally level:
                alb_16_rgb = F.adaptive_avg_pool2d(g_rand["rgb"], (16, 16))
                op_16 = F.adaptive_avg_pool2d(g_rand["opacity"], (16, 16))
                loss_sym_16 = F.l1_loss(alb_16_rgb, torch.flip(alb_16_rgb, dims=[3])) + F.l1_loss(
                    op_16, torch.flip(op_16, dims=[3])
                )

                loss_spec_prior = torch.mean(g_rand["raw_spec_ch"] ** 2)

                loss_uv_tv = ren_1["uv_tv_loss"]
                loss_skip_l2 = g_rand["skip_l2"].mean()
                reg_gauss = (
                    0.50 * loss_bend
                    + 1.50 * loss_convex_dome
                    + 0.35 * loss_sym_16
                    + 0.02 * loss_spec_prior
                    + 0.04 * loss_tv_normal
                    + 1.00 * loss_uv_tv
                    + 0.01 * loss_skip_l2
                )

                g_loss = (
                    1.00 * adv_loss
                    + 0.65 * loss_fm
                    + var_weight * loss_var
                    + 0.50 * loss_sil
                    + 0.15 * reg_gauss
                )

            scaler_G.scale(g_loss).backward()
            scaler_G.unscale_(opt_G)
            torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
            scaler_G.step(opt_G)
            scaler_G.update()

            ema_lerp = float(max(0.0002, min(0.005, 1.0 - (0.5 ** (float(B) / 10000.0)))))
            with torch.no_grad():
                for p_ema, p_g in zip(G_ema.parameters(), G.parameters()):
                    p_ema.copy_(torch.lerp(p_ema, p_g.detach().to(dtype=p_ema.dtype), ema_lerp))
                for b_ema, b_g in zip(G_ema.buffers(), G.buffers()):
                    b_ema.copy_(b_g.detach().to(dtype=b_ema.dtype))

            g_accum += float(g_loss.item())
            d_accum += float(d_adv_loss.item())
            n_steps += 1

        avg_g = g_accum / max(1, n_steps)
        avg_d = d_accum / max(1, n_steps)
        dt = time.time() - t_ep
        history.append(
            {
                "epoch": epoch,
                "tex_res": args.tex_res,
                "g_loss": round(avg_g, 4),
                "d_loss": round(avg_d, 4),
                "ada_p": round(diff_aug.p, 3),
                "ada_rt": round(diff_aug.last_rt, 3),
                "blur_sigma": round(curr_blur_sigma, 3),
                "r1": round(last_r1_val, 4),
                "alpha_128": round(float(G.alpha_128.item()), 3),
                "alpha_256": round(float(G.alpha_256.item()), 3),
                "alpha_512": round(float(G.alpha_512.item()), 3),
                "sec": round(dt, 2),
            }
        )

        save_every_n = max(1, int(getattr(args, "save_every", 25)))
        if (
            epoch == start_epoch + 1
            or epoch % args.viz_every == 0
            or epoch % save_every_n == 0
            or epoch == start_epoch + args.epochs
        ):
            print(
                f"  Epoch [{epoch:03d}/{start_epoch + args.epochs:03d}] | G_loss: {avg_g:.4f} | "
                f"D_loss: {avg_d:.4f} | ADA p: {diff_aug.p:.2f} (rt={diff_aug.last_rt:+.2f}) | "
                f"Blur_s: {curr_blur_sigma:.2f} | R1: {last_r1_val:.3f} | {dt:.2f}s"
            )
            final_payload = evaluate_and_export(epoch, avg_g, avg_d)
            with open(os.path.join(output_dir, "training_log.json"), "w", encoding="utf-8") as lf:
                json.dump(history, lf, indent=2)

    return final_payload


# ==============================================================================
# 6. CPU-ONLY / BOOTSTRAP FALLBACK (WITH 9-BAND SH LIGHTING & PBR UV EXPORT)
# ==============================================================================

def render_splat_view_np(
    albedo_chw: np.ndarray,
    scaffold_xyz: np.ndarray,
    opacity_hw: np.ndarray,
    pose_mat: np.ndarray,
    sh_coeffs_9x3: Optional[np.ndarray] = None,
    xyz_delta: Optional[np.ndarray] = None,
    bg_rgb: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    _, H, W = albedo_chw.shape
    R = pose_mat[:3, :3]
    z_can = scaffold_xyz[2] + (xyz_delta[2] if xyz_delta is not None else 0.0)
    dz_du = np.gradient(z_can, axis=1) * (W / 4.0)
    dz_dv = np.gradient(z_can, axis=0) * (H / 4.0)
    nx_c, ny_c, nz_c = -dz_du, dz_dv, np.ones_like(z_can)
    n_len = np.sqrt(nx_c * nx_c + ny_c * ny_c + nz_c * nz_c) + 1e-6
    nx_c, ny_c, nz_c = nx_c / n_len, ny_c / n_len, nz_c / n_len

    nx = R[0, 0] * nx_c + R[0, 1] * ny_c + R[0, 2] * nz_c
    ny = R[1, 0] * nx_c + R[1, 1] * ny_c + R[1, 2] * nz_c
    nz = R[2, 0] * nx_c + R[2, 1] * ny_c + R[2, 2] * nz_c

    sh = sh_coeffs_9x3 if sh_coeffs_9x3 is not None else default_studio_sh_np()
    Y = np.stack(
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
        axis=0,
    )
    raw_shade = np.einsum("khw,kc->chw", Y, sh)
    shade = 1.0 + 0.28 * np.tanh((raw_shade - 1.0) / 0.28)
    shaded_hwc = np.clip(albedo_chw * shade, 0.0, 1.0).transpose(1, 2, 0)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u_scr = (xx / float(W - 1)) * 2.0 - 1.0
    v_scr = (yy / float(H - 1)) * 2.0 - 1.0
    d_cam, z_ref = 2.60, 0.34
    q = (R[0, 2] * u_scr + R[1, 2] * v_scr) / (d_cam - z_ref)
    denom = np.where(R[2, 2] - q >= 0.0, np.maximum(0.22, R[2, 2] - q), np.minimum(-0.22, R[2, 2] - q))
    z_s = 0.34 * np.sqrt(np.maximum(0.0, 1.0 - 0.50 * np.clip(u_scr ** 2 + v_scr ** 2, 0.0, 1.5)))

    for _ in range(2):
        z_rot = np.clip((z_s - q * d_cam) / denom, -0.95, 0.95)
        inv_p = (d_cam - z_rot) / (d_cam - z_ref)
        x_r, y_r = u_scr * inv_p, v_scr * inv_p
        u_c = R[0, 0] * x_r + R[1, 0] * y_r + R[2, 0] * z_rot
        v_c = R[0, 1] * x_r + R[1, 1] * y_r + R[2, 1] * z_rot
        mx = ((u_c + 1.0) * 0.5 * (W - 1)).astype(np.float32)
        my = ((v_c + 1.0) * 0.5 * (H - 1)).astype(np.float32)
        z_s = cv2.remap(z_can, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    fg = cv2.remap(shaded_hwc, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    al = cv2.remap(opacity_hw, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)[..., None]
    bg = np.array(bg_rgb, dtype=np.float32).reshape(1, 1, 3)
    return (fg * al + bg * (1.0 - al)).transpose(2, 0, 1)


def bootstrap_cgs_gan_fallback(args: argparse.Namespace) -> Dict:
    res = args.tex_res
    output_dir = os.path.abspath(args.output_dir)
    rand_viz_dir = (
        os.path.abspath(args.rand_viz_dir)
        if getattr(args, "rand_viz_dir", "")
        else (os.path.abspath(args.viz_dir) if args.viz_dir else os.path.join(output_dir, "visualizations_random_4x4"))
    )
    pbr_dir = os.path.join(output_dir, "pbr_uv_maps")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(rand_viz_dir, exist_ok=True)
    os.makedirs(pbr_dir, exist_ok=True)
    weights_json_path = (
        os.path.abspath(args.out_weights) if args.out_weights else os.path.join(output_dir, "cgs_face_weights.json")
    )

    paths = sorted(
        [
            os.path.join(r, fn)
            for r, _, fs in os.walk(args.data_dir)
            for fn in fs
            if fn.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
    )
    scaffold_np, base_logit_np = build_canonical_head_scaffold_np(res)
    spec_prior_np = np.full((res, res), 0.014, dtype=np.float32)
    default_mask = 1.0 / (1.0 + np.exp(-base_logit_np[0]))
    studio_bg = np.array([0.0, 0.0, 0.0], dtype=np.float32).reshape(3, 1, 1)
    studio_sh = default_studio_sh_np()

    albedo_stack, mask_stack, real_16_rgb, real_16_labels, sh_priors_export = [], [], [], [], []
    for i, p in enumerate(paths[:64]):
        im = np.asarray(Image.open(p).convert("RGB").resize((res, res), Image.Resampling.LANCZOS), dtype=np.uint8)
        msk = extract_fg_mask_np(im)
        fg = (im.astype(np.float32) / 255.0).transpose(2, 0, 1) * msk[None, ...]
        pose_meta = estimate_pose_from_mask_and_rgb(im, msk, os.path.basename(p))
        sh_est = estimate_sh_coeffs_np(fg, msk, scaffold_np, pose_meta.matrix_4x4)

        albedo_stack.append(fg)
        mask_stack.append(msk)
        if i < 16:
            real_16_rgb.append(fg + studio_bg * (1.0 - msk[None, ...]))
            real_16_labels.append(f"Y{pose_meta.yaw_deg:+.0f} P{pose_meta.pitch_deg:+.0f}")
        if i < 6:
            sh_priors_export.append(
                {
                    "sample_id": os.path.basename(p),
                    "source_image": p,
                    "euler_deg": {
                        "pitch": round(pose_meta.pitch_deg, 2),
                        "yaw": round(pose_meta.yaw_deg, 2),
                        "roll": round(pose_meta.roll_deg, 2),
                    },
                    "pose_matrix": pose_meta.matrix_4x4.round(4).tolist(),
                    "sh_coeffs_9x3": np.round(sh_est, 4).tolist(),
                }
            )

    while len(real_16_rgb) < 16:
        real_16_rgb.append(real_16_rgb[-1])
        real_16_labels.append("Sample")

    mean_rgb = np.mean(np.stack(albedo_stack, axis=0), axis=0).astype(np.float32)
    mean_mask = np.mean(np.stack(mask_stack, axis=0), axis=0).astype(np.float32) if mask_stack else default_mask
    frontal_pose = euler_deg_to_pose_matrix(0.0, 0.0, 0.0)

    z_can = scaffold_np[2]
    dz_du = np.gradient(z_can, axis=1) * (res / 4.0)
    dz_dv = np.gradient(z_can, axis=0) * (res / 4.0)
    n_len = np.sqrt(dz_du ** 2 + dz_dv ** 2 + 1.0) + 1e-6
    n_obj = np.stack([-dz_du / n_len, dz_dv / n_len, np.ones_like(z_can) / n_len], axis=0).astype(np.float32)
    n_tan = np.stack([np.zeros_like(z_can), np.zeros_like(z_can), np.ones_like(z_can)], axis=0).astype(np.float32)
    rough_np = np.clip(0.88 - 16.0 * spec_prior_np, 0.22, 0.90).astype(np.float32)

    export_pbr_uv_maps_and_obj(
        pbr_dir=pbr_dir,
        prefix="canonical_mean",
        albedo_chw=mean_rgb,
        normal_tangent_chw=n_tan,
        normal_object_chw=n_obj,
        specular_hw=spec_prior_np,
        roughness_hw=rough_np,
        opacity_hw=mean_mask,
        mu_xyz_chw=scaffold_np,
        mesh_grid_res=64,
    )

    rng_fb = np.random.RandomState(777)
    rand_16_fb = []
    for i in range(16):
        w_mix = rng_fb.dirichlet(np.ones(len(albedo_stack)))
        syn_alb = sum(w_mix[k] * albedo_stack[k] for k in range(len(albedo_stack)))
        syn_msk = sum(w_mix[k] * mask_stack[k] for k in range(len(mask_stack)))
        rand_16_fb.append(render_splat_view_np(syn_alb, scaffold_np, syn_msk, frontal_pose, sh_coeffs_9x3=studio_sh))
    save_side_by_side_4x4_random_vs_real_grid(
        rand_viz_dir, args.epochs, real_16_rgb, real_16_labels, rand_16_fb, mode_tag="Pure-CGS-GAN", target_res=res
    )
    basis_np = np.stack([(albedo_stack[i % len(albedo_stack)] - mean_rgb) for i in range(16)], axis=0).astype(np.float32)
    return export_cgs_weights_for_threejs(
        weights_json_path,
        mean_rgb,
        basis_np,
        mean_mask,
        real_16_rgb[:6],
        real_16_labels[:6],
        rand_16_fb[:6],
        {"epoch": args.epochs, "num_images": len(paths), "tex_res": res, "sh_lighting": True},
        sh_priors_list=sh_priors_export,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pure CGS-GAN: Multi-View 3D Gaussian Splatting GAN with Decoupled Detail-Normal & Specular/Roughness PBR UV Maps"
    )
    parser.add_argument("--data_dir", type=str, default="./ffhq_cropped", help="Folder of cropped face PNG/JPGs + TXTs")
    parser.add_argument("--output_dir", type=str, default=".", help="Directory for output JSON, PBR UV maps, and logs")
    parser.add_argument("--viz_dir", type=str, default="", help="Directory for output visualization PNG grids")
    parser.add_argument("--rand_viz_dir", type=str, default="", help="Directory for side-by-side 4x4 Pure Random vs. Real grids")
    parser.add_argument("--viz_every", type=int, default=5, help="Save visualization grid every N epochs")
    parser.add_argument("--save_every", type=int, default=25, help="Save immutable milestone checkpoint (.pt) and weights (.json) every N epochs (default 25)")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint (.pt) to resume (supports cross-res!)")
    parser.add_argument("--prog_grow", action="store_true", help="Progressively fade in 128/256/512 detail blocks")
    parser.add_argument("--pose_cond", action="store_true", help="Enable pose conditioning in Generator (off by default per CGS-GAN)")
    parser.add_argument("--expr_cond", action="store_true", help="Enable 4D MediaPipe expression conditioning (mouth_open, smile, eye_open, brow) in G & D")
    parser.add_argument("--cond_dropout", type=float, default=0.15, help="Conditioning dropout probability in G to keep identity z disentangled from pose/expr")
    parser.add_argument("--multiview_reg", action="store_true", default=True, help="Enable 2-view CGS-GAN regularization")
    parser.add_argument("--blur_init_sigma", type=float, default=3.0, help="Initial Gaussian blur sigma for epoch-0 scratch warmup")
    parser.add_argument("--blur_fade_kimg", type=float, default=50.0, help="Thousands of real images over which D blur decays to 0 (default 50 kimg)")
    parser.add_argument("--force_blur_on_resume", action="store_true", help="Force Gaussian blur warmup even when --resume is passed")
    parser.add_argument("--r1_gamma", type=float, default=1.0, help="R1 gradient penalty weight on D (default 1.0)")
    parser.add_argument("--random_bg", action="store_true", help="Composite training renders over random RGB backgrounds instead of black")
    parser.add_argument("--rot_deg", type=float, default=6.0, help="Max 3D-synchronized rotation aug degrees")
    parser.add_argument("--aug_prob", type=float, default=0.15, help="Initial DiffAugment probability p")
    parser.add_argument("--ada", action="store_true", default=True, help="Enable StyleGAN2-ADA adaptive p tuning")
    parser.add_argument("--no_color_aug", action="store_true", help="Disable photometric color/gamma jitter")
    parser.add_argument("--amp", action="store_true", help="Enable mixed-precision (FP16) training with FP32 rendering")
    parser.add_argument("--out_weights", type=str, default="", help="Explicit path for cgs_face_weights.json")
    parser.add_argument("--checkpoint", type=str, default="", help="Explicit path for cgs_checkpoint.pt")
    parser.add_argument("--epochs", type=int, default=60, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Mini-batch size")
    parser.add_argument("--lr_g", type=float, default=6e-4, help="Generator learning rate (default 6e-4)")
    parser.add_argument("--lr_d", type=float, default=2e-4, help="Discriminator learning rate (default 2e-4)")
    parser.add_argument(
        "--model_size",
        type=str,
        default="base",
        choices=["tiny", "small", "base", "large", "xlarge"],
        help="Model capacity preset: tiny, small, base, large, xlarge",
    )
    parser.add_argument("--width_mult", type=float, default=1.0, help="Continuous channel width multiplier (e.g. 0.5, 1.0, 1.5, 2.0)")
    parser.add_argument("--base_ch", type=int, default=0, help="Explicit Generator base channel width (overrides --model_size if > 0; default 64 for base)")
    parser.add_argument("--d_base_ch", type=int, default=0, help="Explicit Discriminator base channel width (overrides --model_size if > 0; default 64 for base)")
    parser.add_argument("--map_depth", type=int, default=0, help="Explicit Mapping MLP depth (overrides --model_size if > 0; default 3 for base)")
    parser.add_argument("--z_dim", type=int, default=0, help="Input latent dimension (overrides --model_size if > 0; default 128 for base)")
    parser.add_argument("--w_dim", type=int, default=0, help="Intermediate style dimension (overrides --model_size if > 0; default 128 for base)")
    parser.add_argument("--tex_res", type=int, default=256, help="Canonical Gaussian grid resolution (64, 128, 256, 512; default 256)")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader worker processes")
    parser.add_argument("--device", type=str, default="cuda", help="Device ('cuda' or 'cpu')")
    return parser.parse_args()


if __name__ == "__main__":
    train_cgs_gan(parse_args())