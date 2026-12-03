#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2026 SOMA-X + CGS-GAN Contributors
# SPDX-License-Identifier: Apache-2.0

"""
Dense Anatomical Face Alignment, Jacobian-Guarded TPS Warping & Latent `w`-Space
Pose/Mouth Neutralization for CGS-GAN -> SOMA-X Head Registration.

Addresses two core failure modes of heuristic 4-landmark registration:
  1. MediaPipe FaceMesh 28-point anatomical landmark extraction (eyes, brows, nose bridge,
     nose tip, nostrils/alar wings, outer & inner lips, jaw) with exact inner-mouth &
     eye-opening polygon masks, plus a coarse-to-fine dense image+depth optical flow
     fallback when MediaPipe is unavailable.
  2. Regularized Thin-Plate Spline (TPS) warping with a 2D Jacobian determinant guard
     (`det(J) >= 0.35`) so the warp can never pinch, fold, or shear the nose/mouth.
  3. Latent `w`-space pose (yaw/pitch/roll) & mouth-closure neutralization (`WLatentNeutralizer`)
     that projects out nuisance pose/open-mouth directions natively inside `G_ema` while
     preserving identity.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

try:
    import mediapipe as mp  # type: ignore
    HAS_MEDIAPIPE_TASKS = hasattr(mp, "tasks")
    HAS_MEDIAPIPE_LEGACY = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
    HAS_MEDIAPIPE = HAS_MEDIAPIPE_TASKS or HAS_MEDIAPIPE_LEGACY
except Exception:
    mp = None  # type: ignore
    HAS_MEDIAPIPE_TASKS = False
    HAS_MEDIAPIPE_LEGACY = False
    HAS_MEDIAPIPE = False


# 28 canonical MediaPipe FaceMesh indices covering eyes, brows, nose/nostrils, lips & jaw
MP_CONTROL_INDICES: List[int] = [
    # Left eye (viewer's right, +u in CGS): outer, inner, upper, lower
    263, 362, 386, 374,
    # Right eye (viewer's left, -u in CGS): outer, inner, upper, lower
    33, 133, 159, 145,
    # Left brow: inner, arch
    285, 296,
    # Right brow: inner, arch
    55, 66,
    # Nose: tip, bridge, subnasale, left alar/nostril, right alar/nostril
    1, 168, 2, 358, 129,
    # Outer mouth: left corner, right corner, top center, top L, top R, bottom center
    291, 61, 0, 267, 37, 17,
    # Inner mouth opening: inner upper lip, inner lower lip
    13, 14,
    # Jaw / chin: chin bottom, left jaw, right jaw
    152, 397, 172,
]

# Stable core subset of `MP_CONTROL_INDICES` (indices into the 28-pt array) for 4-DOF Procrustes
CORE_SIMILARITY_IDX: List[int] = [
    0, 1, 4, 5,        # Eye outer & inner corners
    12, 13, 14, 15, 16, # Nose tip, bridge, subnasale, left/right nostrils
    17, 18,            # Mouth left & right corners
]

MP_INNER_MOUTH_POLY: List[int] = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
]
MP_LEFT_EYE_POLY: List[int] = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398,
]
MP_RIGHT_EYE_POLY: List[int] = [
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246,
]


def _blur2d_np(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Fast separable 2D Gaussian blur working with or without OpenCV."""
    if sigma <= 0.1:
        return arr.astype(np.float32)
    if HAS_CV2:
        k = max(3, int(round(sigma * 3.0)) * 2 + 1)
        return cv2.GaussianBlur(arr.astype(np.float32), (k, k), float(sigma))
    rad = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    k1d = np.exp(-0.5 * (x / float(sigma)) ** 2)
    k1d /= k1d.sum()
    src = arr.astype(np.float32)
    is_2d = src.ndim == 2
    if is_2d:
        src = src[:, :, None]
    H, W, C = src.shape
    px = np.pad(src, ((0, 0), (rad, rad), (0, 0)), mode="reflect")
    tmp = np.zeros_like(src)
    for i, w in enumerate(k1d):
        tmp += w * px[:, i : i + W, :]
    py = np.pad(tmp, ((rad, rad), (0, 0), (0, 0)), mode="reflect")
    out = np.zeros_like(src)
    for i, w in enumerate(k1d):
        out += w * py[i : i + H, :, :]
    return out[:, :, 0] if is_2d else out


def _rasterize_poly_mask(pts_xy: np.ndarray, H: int, W: int) -> np.ndarray:
    """Rasterizes a 2D pixel polygon `(K, 2)` into a boolean mask `(H, W)`."""
    if HAS_CV2:
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(pts_xy).astype(np.int32)], 1)
        return mask > 0
    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)
    poly = [(float(x), float(y)) for x, y in pts_xy]
    if len(poly) >= 3:
        draw.polygon(poly, fill=1)
    return np.asarray(img, dtype=np.uint8) > 0


# ==============================================================================
# 1. MEDIAPIPE FACEMESH DENSE EXTRACTOR + HEURISTIC / OPTICAL-FLOW FALLBACK
# ==============================================================================

class DenseFaceLandmarkDetector:
    """
    Extracts dense 28-point anatomical landmarks, pose/mouth-open metrics, and exact
    inner-mouth / eye polygons from a CGS-GAN output dict (`rgb`, `mu_xyz`, `opacity`).
    Uses MediaPipe FaceMesh when installed, with a clean geometric + dense optical flow
    fallback otherwise.
    """

    def __init__(self) -> None:
        self._face_landmarker = None
        self._face_mesh = None
        if HAS_MEDIAPIPE_TASKS and mp is not None:
            task_candidates = [
                Path(__file__).resolve().parent / "face_landmarker.task",
                Path.cwd() / "face_landmarker.task",
                Path(__file__).resolve().parent.parent / "face_landmarker.task",
            ]
            task_path = next((p for p in task_candidates if p.is_file()), None)
            if task_path is not None:
                try:
                    from mediapipe.tasks import python as mp_python
                    from mediapipe.tasks.python import vision as mp_vision
                    opts = mp_vision.FaceLandmarkerOptions(
                        base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
                        running_mode=mp_vision.RunningMode.IMAGE,
                        num_faces=1,
                        min_face_detection_confidence=0.20,
                        min_face_presence_confidence=0.20,
                        min_tracking_confidence=0.20,
                    )
                    self._face_landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
                except Exception:
                    self._face_landmarker = None
        if self._face_landmarker is None and HAS_MEDIAPIPE_LEGACY and mp is not None:
            try:
                self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.25,
                )
            except Exception:
                self._face_mesh = None

    @property
    def has_mediapipe(self) -> bool:
        return (self._face_landmarker is not None) or (self._face_mesh is not None)

    def analyze(self, cgs_out: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyzes a single CGS-GAN output (`rgb`, `mu_xyz`, `opacity`, NumPy or Torch)
        and returns:
          - `has_dense`: bool (True if MediaPipe succeeded)
          - `landmarks_4`: `(4, 2)` [eye_l, eye_r, nose_tip, mouth_center] in CGS [-1, 1]^2
          - `control_pts`: `(28, 2)` dense landmarks (if `has_dense`) else `(13, 2)` fallback
          - `roll_deg`, `yaw_asym`, `pitch_ratio`, `mouth_open_ratio`: float metrics
          - `inner_mouth_mask`, `eye_opening_mask`: `(H, W)` bool masks (or None)
        """
        rgb_t = cgs_out["rgb"]
        mu_t = cgs_out["mu_xyz"]
        op_t = cgs_out["opacity"]

        rgb = rgb_t[0].detach().cpu().numpy().transpose(1, 2, 0) if hasattr(rgb_t, "detach") else rgb_t[0].transpose(1, 2, 0)
        mu = mu_t[0].detach().cpu().numpy() if hasattr(mu_t, "detach") else mu_t[0]
        op = op_t[0, 0].detach().cpu().numpy() if hasattr(op_t, "detach") else op_t[0, 0]
        H, W = rgb.shape[:2]

        if self._face_landmarker is not None or self._face_mesh is not None:
            mp_res = self._analyze_mediapipe(rgb, op, H, W)
            if mp_res is not None:
                return mp_res

        return self._analyze_fallback(rgb, mu, op, H, W)

    def _analyze_mediapipe(
        self, rgb: np.ndarray, op: np.ndarray, H: int, W: int
    ) -> Optional[Dict[str, Any]]:
        img_u8 = np.ascontiguousarray(np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8))
        lms = None
        pad = 0

        if self._face_landmarker is not None and mp is not None:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_u8)
            res = self._face_landmarker.detect(mp_img)
            if getattr(res, "face_landmarks", None):
                lms = res.face_landmarks[0]
            else:
                pad = max(24, H // 5)
                bg_val = tuple(int(round(c)) for c in np.median(img_u8[op > 0.5], axis=0)) if (op > 0.5).any() else (120, 110, 105)
                padded = np.ascontiguousarray(np.full((H + 2 * pad, W + 2 * pad, 3), bg_val, dtype=np.uint8))
                padded[pad : pad + H, pad : pad + W] = img_u8
                mp_pad = mp.Image(image_format=mp.ImageFormat.SRGB, data=padded)
                res = self._face_landmarker.detect(mp_pad)
                if getattr(res, "face_landmarks", None):
                    lms = res.face_landmarks[0]
        elif self._face_mesh is not None:
            res = self._face_mesh.process(img_u8)
            if getattr(res, "multi_face_landmarks", None):
                lms = res.multi_face_landmarks[0].landmark
            else:
                pad = max(24, H // 5)
                bg_val = tuple(int(round(c)) for c in np.median(img_u8[op > 0.5], axis=0)) if (op > 0.5).any() else (120, 110, 105)
                padded = np.full((H + 2 * pad, W + 2 * pad, 3), bg_val, dtype=np.uint8)
                padded[pad : pad + H, pad : pad + W] = img_u8
                res = self._face_mesh.process(padded)
                if getattr(res, "multi_face_landmarks", None):
                    lms = res.multi_face_landmarks[0].landmark

        if lms is None:
            return None
        tot_w = float(W + 2 * pad)
        tot_h = float(H + 2 * pad)

        def to_uv(idx: int) -> np.ndarray:
            px = lms[idx].x * tot_w - pad
            py = lms[idx].y * tot_h - pad
            u = (px / float(W - 1)) * 2.0 - 1.0
            v = (py / float(H - 1)) * 2.0 - 1.0
            return np.array([u, v], dtype=np.float32)

        def to_px(idx: int) -> np.ndarray:
            px = lms[idx].x * tot_w - pad
            py = lms[idx].y * tot_h - pad
            return np.array([px, py], dtype=np.float32)

        ctrl = np.stack([to_uv(i) for i in MP_CONTROL_INDICES], axis=0)  # (28, 2)

        eye_l = 0.5 * (to_uv(263) + to_uv(362))
        eye_r = 0.5 * (to_uv(33) + to_uv(133))
        nose_tip = to_uv(1)
        mouth_c = 0.5 * (to_uv(291) + to_uv(61))
        landmarks_4 = np.stack([eye_l, eye_r, nose_tip, mouth_c], axis=0).astype(np.float32)

        # Roll from eye-line vector (eye_l is +u, eye_r is -u)
        d_eye = eye_l - eye_r
        roll_deg = float(math.degrees(math.atan2(float(d_eye[1]), max(float(d_eye[0]), 1e-4))))

        # Yaw asymmetry: horizontal offset of nose tip relative to outer cheek/eye span
        cheek_l = to_uv(454)
        cheek_r = to_uv(234)
        cheek_mid_u = 0.5 * (float(cheek_l[0]) + float(cheek_r[0]))
        cheek_span_u = max(float(cheek_l[0] - cheek_r[0]), 0.25)
        yaw_asym = float((float(nose_tip[0]) - cheek_mid_u) / cheek_span_u)

        # Pitch ratio: vertical nose position between eye line and mouth line
        eye_mid_v = 0.5 * (float(eye_l[1]) + float(eye_r[1]))
        pitch_ratio = float((float(nose_tip[1]) - eye_mid_v) / max(float(mouth_c[1]) - eye_mid_v, 0.15))

        # Mouth opening ratio: vertical inner-lip gap divided by outer mouth width
        inner_top = to_uv(13)
        inner_bot = to_uv(14)
        mouth_w = max(float(abs(to_uv(291)[0] - to_uv(61)[0])), 0.10)
        mouth_open_ratio = float(max(0.0, float(inner_bot[1] - inner_top[1])) / mouth_w)

        inner_mouth_mask = _rasterize_poly_mask(np.stack([to_px(i) for i in MP_INNER_MOUTH_POLY], axis=0), H, W)
        eye_open_mask = _rasterize_poly_mask(np.stack([to_px(i) for i in MP_LEFT_EYE_POLY], axis=0), H, W) | (
            _rasterize_poly_mask(np.stack([to_px(i) for i in MP_RIGHT_EYE_POLY], axis=0), H, W)
        )

        return {
            "has_dense": True,
            "landmarks_4": landmarks_4,
            "control_pts": ctrl,
            "roll_deg": roll_deg,
            "yaw_asym": yaw_asym,
            "pitch_ratio": pitch_ratio,
            "mouth_open_ratio": mouth_open_ratio,
            "inner_mouth_mask": inner_mouth_mask,
            "eye_opening_mask": eye_open_mask,
        }

    def _analyze_fallback(
        self, rgb: np.ndarray, mu: np.ndarray, op: np.ndarray, H: int, W: int
    ) -> Dict[str, Any]:
        """
        Improved geometric fallback when MediaPipe is not installed:
          - Restricts eye search below the brow band (`v > -0.34`) so dark eyebrows never hijack eye centers.
          - Estimates `mouth_open_ratio` from bright desaturated teeth + dark oral cavity inside the mouth ROI.
        """
        u_g, v_g, z_g = mu[0], mu[1], mu[2]
        lum = rgb.mean(axis=2)
        cmax = rgb.max(axis=2)
        cmin = rgb.min(axis=2)
        sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
        redness = rgb[:, :, 0] - 0.5 * (rgb[:, :, 1] + rgb[:, :, 2])

        def dark_center(mask: np.ndarray, pct: float) -> np.ndarray:
            vals = lum[mask]
            if len(vals) == 0:
                return np.array([0.0, 0.0], dtype=np.float32)
            thresh = np.percentile(vals, pct)
            dark = mask & (lum <= thresh)
            return np.array([u_g[dark].mean(), v_g[dark].mean()], dtype=np.float32)

        # Narrowed eye boxes (`v in [-0.36, -0.06]`) to avoid catching upper eyebrows
        eye_l = dark_center((v_g > -0.36) & (v_g < -0.06) & (u_g > 0.14) & (u_g < 0.50) & (op > 0.5), 6.0)
        eye_r = dark_center((v_g > -0.36) & (v_g < -0.06) & (u_g > -0.50) & (u_g < -0.14) & (op > 0.5), 6.0)
        mouth = dark_center((v_g > 0.16) & (v_g < 0.48) & (np.abs(u_g) < 0.22) & (op > 0.5), 8.0)

        n_mask = (op > 0.5) & (np.abs(u_g) < 0.20) & (v_g > -0.18) & (v_g < 0.22)
        z_smooth = _blur2d_np(z_g.astype(np.float32), 4.0)
        r_n, c_n = np.unravel_index(np.argmax(np.where(n_mask, z_smooth, -1e9)), z_g.shape)
        nose = np.array([u_g[r_n, c_n], v_g[r_n, c_n]], dtype=np.float32)
        landmarks_4 = np.stack([eye_l, eye_r, nose, mouth], axis=0).astype(np.float32)

        d_eye = eye_l - eye_r
        roll_deg = float(math.degrees(math.atan2(float(d_eye[1]), max(float(d_eye[0]), 1e-4))))
        fg = op > 0.55
        fg_u_mid = 0.5 * (float(np.percentile(u_g[fg], 96)) + float(np.percentile(u_g[fg], 4))) if fg.any() else 0.0
        fg_u_span = max(float(np.percentile(u_g[fg], 96) - np.percentile(u_g[fg], 4)), 0.35) if fg.any() else 1.0
        yaw_asym = float((float(nose[0]) - fg_u_mid) / fg_u_span)
        eye_mid_v = 0.5 * (float(eye_l[1]) + float(eye_r[1]))
        pitch_ratio = float((float(nose[1]) - eye_mid_v) / max(float(mouth[1]) - eye_mid_v, 0.15))

        # Estimate mouth opening / exposed teeth from bright low-saturation teeth or tall dark oral cavity
        m_roi = (np.abs(u_g - mouth[0]) < 0.18) & (np.abs(v_g - mouth[1]) < 0.095)
        teeth_or_cav = m_roi & (((lum > 0.44) & (sat < 0.22) & (redness < 0.09)) | (lum < 0.16))
        if teeth_or_cav.sum() > 25:
            vs_t = v_g[teeth_or_cav]
            mouth_open_ratio = float(np.percentile(vs_t, 92) - np.percentile(vs_t, 8)) / 0.34
        else:
            mouth_open_ratio = 0.02

        return {
            "has_dense": False,
            "landmarks_4": landmarks_4,
            "control_pts": landmarks_4,
            "roll_deg": roll_deg,
            "yaw_asym": yaw_asym,
            "pitch_ratio": pitch_ratio,
            "mouth_open_ratio": mouth_open_ratio,
            "inner_mouth_mask": None,
            "eye_opening_mask": None,
        }


# ==============================================================================
# 2. COARSE-TO-FINE DENSE IMAGE+DEPTH OPTICAL FLOW FALLBACK
# ==============================================================================

def compute_dense_flow_to_mean_grid(
    mean_out: Dict[str, Any],
    cgs_out: Dict[str, Any],
    grid_res: int = 64,
) -> Tuple[np.ndarray, float]:
    """
    Computes a smooth diffeomorphic residual displacement field `(1, 2, grid_res, grid_res)`
    mapping `mean_out` canonical coordinates to `cgs_out` coordinates using normalized
    luminance + depth (`mu_xyz[:, 2]`) registration. Used as a robust fallback when
    MediaPipe FaceMesh is unavailable.
    Returns `(disp_grid, min_jacobian_det)`.
    """
    def _extract_feat(out: Dict[str, Any]) -> np.ndarray:
        rgb_t = out["rgb"]
        mu_t = out["mu_xyz"]
        op_t = out["opacity"]
        rgb = rgb_t[0].detach().cpu().numpy().transpose(1, 2, 0) if hasattr(rgb_t, "detach") else rgb_t[0].transpose(1, 2, 0)
        z = mu_t[0, 2].detach().cpu().numpy() if hasattr(mu_t, "detach") else mu_t[0, 2]
        op = op_t[0, 0].detach().cpu().numpy() if hasattr(op_t, "detach") else op_t[0, 0]
        lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
        fg = op > 0.5
        if fg.any():
            lum = (lum - float(lum[fg].mean())) / max(float(lum[fg].std()), 1e-3)
            z = (z - float(z[fg].mean())) / max(float(z[fg].std()), 1e-3)
        feat = (0.65 * lum + 0.35 * z) * np.clip(op * 2.0 - 0.5, 0.0, 1.0)
        # Downsample cleanly to `grid_res x grid_res`
        pil = Image.fromarray(np.clip((feat * 0.25 + 0.5) * 255.0, 0, 255).astype(np.uint8), mode="L")
        arr = np.asarray(pil.resize((grid_res, grid_res), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        return arr

    src_f = _extract_feat(mean_out)
    dst_f = _extract_feat(cgs_out)

    if HAS_CV2:
        src_u8 = np.clip(src_f * 255.0, 0, 255).astype(np.uint8)
        dst_u8 = np.clip(dst_f * 255.0, 0, 255).astype(np.uint8)
        flow = cv2.calcOpticalFlowFarneback(
            src_u8, dst_u8, None,
            pyr_scale=0.5, levels=3, winsize=15, iterations=4, poly_n=5, poly_sigma=1.2, flags=0
        )
        # Convert pixel flow to [-1, 1] normalized CGS displacement and smooth heavily
        du = _blur2d_np(flow[:, :, 0] * (2.0 / float(grid_res - 1)), 3.2)
        dv = _blur2d_np(flow[:, :, 1] * (2.0 / float(grid_res - 1)), 3.2)
    else:
        # Pure-NumPy regularized gradient-based optical flow (6 Gauss-Newton steps)
        du = np.zeros((grid_res, grid_res), dtype=np.float32)
        dv = np.zeros((grid_res, grid_res), dtype=np.float32)
        gy, gx = np.mgrid[0:grid_res, 0:grid_res].astype(np.float32)
        for _ in range(6):
            wx = np.clip(gx + du * (grid_res - 1) * 0.5, 0.0, grid_res - 1.0)
            wy = np.clip(gy + dv * (grid_res - 1) * 0.5, 0.0, grid_res - 1.0)
            x0, y0 = np.floor(wx).astype(np.int32), np.floor(wy).astype(np.int32)
            x1, y1 = np.minimum(x0 + 1, grid_res - 1), np.minimum(y0 + 1, grid_res - 1)
            fx, fy = wx - x0, wy - y0
            warped = (
                dst_f[y0, x0] * (1 - fx) * (1 - fy)
                + dst_f[y0, x1] * fx * (1 - fy)
                + dst_f[y1, x0] * (1 - fx) * fy
                + dst_f[y1, x1] * fx * fy
            )
            diff = src_f - warped
            ix = np.gradient(warped, axis=1)
            iy = np.gradient(warped, axis=0)
            denom = ix * ix + iy * iy + 0.035
            step_x = np.clip((diff * ix) / denom, -1.5, 1.5) * (2.0 / float(grid_res - 1))
            step_y = np.clip((diff * iy) / denom, -1.5, 1.5) * (2.0 / float(grid_res - 1))
            du = _blur2d_np(du + 0.45 * step_x, 3.0)
            dv = _blur2d_np(dv + 0.45 * step_y, 3.0)

    # Pin outer border to zero so forehead/jaw periphery never pulls off-canvas
    lin = np.linspace(-1.0, 1.0, grid_res, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    r_win = np.clip((0.78 - np.sqrt((xx / 0.82) ** 2 + (yy / 0.85) ** 2)) / 0.28, 0.0, 1.0)
    du = np.clip(du * r_win, -0.065, 0.065)
    dv = np.clip(dv * r_win, -0.065, 0.065)
    disp = np.stack([du, dv], axis=0)[None, :, :, :].astype(np.float32)
    disp, min_det = enforce_positive_jacobian_grid(disp, min_det_target=0.35)
    return disp, min_det


# ==============================================================================
# 3. REGULARIZED 28-POINT TPS WITH JACOBIAN FOLDING GUARD
# ==============================================================================

def _compute_grid_min_jacobian_det(disp_1_2_hw: np.ndarray) -> float:
    """Computes the minimum 2D Jacobian determinant of `id + disp` on the 64x64 canonical grid."""
    du = disp_1_2_hw[0, 0]
    dv = disp_1_2_hw[0, 1]
    H, W = du.shape
    step = 2.0 / float(W - 1)
    ddu_dx = np.gradient(du, axis=1) / step
    ddu_dy = np.gradient(du, axis=0) / step
    ddv_dx = np.gradient(dv, axis=1) / step
    ddv_dy = np.gradient(dv, axis=0) / step
    det = (1.0 + ddu_dx) * (1.0 + ddv_dy) - ddu_dy * ddv_dx
    # Evaluate inside the active facial region (avoiding outermost 2 pixels)
    return float(det[2:-2, 2:-2].min())


def enforce_positive_jacobian_grid(
    disp_1_2_hw: np.ndarray,
    min_det_target: float = 0.35,
) -> Tuple[np.ndarray, float]:
    """
    Scales `disp_1_2_hw` smoothly toward zero if any grid cell approaches a fold
    (`det(J) < min_det_target`), guaranteeing a diffeomorphic, pinch-free warp.
    """
    min_det = _compute_grid_min_jacobian_det(disp_1_2_hw)
    if min_det >= min_det_target:
        return disp_1_2_hw, min_det
    lo, hi = 0.0, 1.0
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if _compute_grid_min_jacobian_det(disp_1_2_hw * mid) >= min_det_target:
            lo = mid
        else:
            hi = mid
    scaled = (disp_1_2_hw * lo).astype(np.float32)
    return scaled, _compute_grid_min_jacobian_det(scaled)


def fit_similarity_2d(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    max_roll_deg: float = 12.0,
    scale_bounds: Tuple[float, float] = (0.88, 1.15),
    max_shift: float = 0.14,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """
    Fits a clamped 4-DOF 2D Procrustes similarity transform `src -> dst` (`s * src @ R^T + t`).
    Returns `(s, R_clamped, t_clamped, procrustes_rmse)`.
    """
    src_c = src_pts.mean(axis=0, keepdims=True)
    dst_c = dst_pts.mean(axis=0, keepdims=True)
    X = src_pts - src_c
    Y = dst_pts - dst_c
    H_mat = X.T @ Y
    U, _, Vt = np.linalg.svd(H_mat)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    denom = max(float(np.sum(X * X)), 1e-6)
    s_raw = float(np.trace(R.T @ H_mat) / denom)
    t_raw = (dst_c[0] - s_raw * (R @ src_c[0])).astype(np.float32)
    pred_raw = s_raw * (src_pts @ R.T) + t_raw[None, :]
    rmse = float(np.sqrt(np.mean(np.sum((pred_raw - dst_pts) ** 2, axis=1))))

    angle = float(np.clip(np.arctan2(R[1, 0], R[0, 0]), np.radians(-max_roll_deg), np.radians(max_roll_deg)))
    ca, sa = math.cos(angle), math.sin(angle)
    R_c = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
    s_c = float(np.clip(s_raw, scale_bounds[0], scale_bounds[1]))
    t_c = np.clip((dst_c[0] - s_c * (R_c @ src_c[0])).astype(np.float32), -max_shift, max_shift)
    return s_c, R_c, t_c, rmse


def extract_soma_13_anchors(
    soma_mean: np.ndarray,
    triangles: np.ndarray,
    segment_eye_bags: set,
    segment_mouth_bag: set,
) -> np.ndarray:
    """
    Extracts 13 exact 3D `(x, y)` anatomical anchors (in SOMA cm) directly from SOMA-X's
    eyelid rim loops, nose tip, and lip rim loop:
      0..3:  Left eye rim (outer, inner, upper, lower)   [X > 0]
      4..7:  Right eye rim (outer, inner, upper, lower)  [X < 0]
      8:     Nose tip
      9..12: Mouth rim (left corner, right corner, upper inner lip, lower inner lip)
    """
    def _rim_verts(bag_set: set) -> np.ndarray:
        in_bag = np.isin(triangles, list(bag_set))
        mixed = in_bag.any(axis=1) & (~in_bag.all(axis=1))
        rim = set()
        for tri in triangles[mixed]:
            for vi in tri:
                if int(vi) in bag_set:
                    rim.add(int(vi))
        return soma_mean[sorted(rim)]

    eye_rim = _rim_verts(segment_eye_bags)
    el = eye_rim[eye_rim[:, 0] > 0.0]
    er = eye_rim[eye_rim[:, 0] < 0.0]
    m_rim = _rim_verts(segment_mouth_bag)

    def _eye_4(pts: np.ndarray, is_left: bool) -> List[np.ndarray]:
        i_max = int(np.argmax(pts[:, 0]))
        i_min = int(np.argmin(pts[:, 0]))
        i_top = int(np.argmax(pts[:, 1]))
        i_bot = int(np.argmin(pts[:, 1]))
        outer = pts[i_max, :2] if is_left else pts[i_min, :2]
        inner = pts[i_min, :2] if is_left else pts[i_max, :2]
        cx = 0.5 * (outer[0] + inner[0])
        top = np.array([cx, float(pts[i_top, 1])], dtype=np.float32)
        bot = np.array([cx, float(pts[i_bot, 1])], dtype=np.float32)
        return [outer.astype(np.float32), inner.astype(np.float32), top, bot]

    cand_nose = np.where((soma_mean[:, 1] > 148.0) & (np.abs(soma_mean[:, 0]) < 1.5))[0]
    nose = soma_mean[cand_nose[int(np.argmax(soma_mean[cand_nose, 2]))], :2].astype(np.float32)

    m_l = m_rim[int(np.argmax(m_rim[:, 0])), :2].astype(np.float32)
    m_r = m_rim[int(np.argmin(m_rim[:, 0])), :2].astype(np.float32)
    m_cx = 0.5 * (m_l[0] + m_r[0])
    m_top = np.array([m_cx, float(m_rim[:, 1].max())], dtype=np.float32)
    m_bot = np.array([m_cx, float(m_rim[:, 1].min())], dtype=np.float32)

    pts = _eye_4(el, True) + _eye_4(er, False) + [nose, m_l, m_r, m_top, m_bot]
    return np.stack(pts, axis=0).astype(np.float32)


def extract_cgs_13_anchors(
    analysis: Dict[str, Any],
    contour_12: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Extracts the 13 CGS `(u, v)` anchors corresponding 1-to-1 to `extract_soma_13_anchors`.
    """
    if analysis.get("has_dense", False) and len(analysis["control_pts"]) >= len(MP_CONTROL_INDICES):
        c = analysis["control_pts"]
        # 0..3: L eye, 4..7: R eye, 12: nose tip, 17,18,23,24: mouth corners + inner top/bot
        idx = [0, 1, 2, 3, 4, 5, 6, 7, 12, 17, 18, 23, 24]
        return c[idx].astype(np.float32)

    lm4 = analysis["landmarks_4"]
    eye_l, eye_r, nose, mouth = lm4
    if contour_12 is not None and len(contour_12) >= 12:
        m_l, m_r, m_top, m_bot = contour_12[0], contour_12[1], contour_12[2], contour_12[3]
        el_o, el_i, el_t, el_b = contour_12[4], contour_12[5], contour_12[6], contour_12[7]
        er_o, er_i, er_t, er_b = contour_12[8], contour_12[9], contour_12[10], contour_12[11]
        m_mid_y = 0.5 * (m_top[1] + m_bot[1])
        m_top_in = np.array([m_top[0], m_mid_y + 0.35 * (m_top[1] - m_mid_y)], dtype=np.float32)
        m_bot_in = np.array([m_bot[0], m_mid_y + 0.35 * (m_bot[1] - m_mid_y)], dtype=np.float32)
        return np.stack(
            [el_o, el_i, el_t, el_b, er_o, er_i, er_t, er_b, nose, m_l, m_r, m_top_in, m_bot_in],
            axis=0,
        ).astype(np.float32)

    return np.stack(
        [
            eye_l + [0.10, 0.0], eye_l + [-0.10, 0.0], eye_l + [0.0, -0.04], eye_l + [0.0, 0.04],
            eye_r + [-0.10, 0.0], eye_r + [0.10, 0.0], eye_r + [0.0, -0.04], eye_r + [0.0, 0.04],
            nose,
            mouth + [0.15, 0.0], mouth + [-0.15, 0.0], mouth + [0.0, -0.02], mouth + [0.0, 0.02],
        ],
        axis=0,
    ).astype(np.float32)


def solve_static_soma_to_mean_tps(
    soma_13_cgs: np.ndarray,
    mean_13_cgs: np.ndarray,
    grid_res: int = 64,
    tps_reg: float = 0.008,
    max_delta: float = 0.11,
) -> Tuple[np.ndarray, float]:
    """
    Computes a Jacobian-guarded static TPS residual `(1, 2, grid_res, grid_res)` mapping
    SOMA's linearly-projected 13 3D eye/nose/mouth rim anchors directly onto CGS `mean_out`'s
    exact 13 anchors, eliminating any baseline eye/mouth offset in `soma_cgs_registration.npz`.
    """
    delta = np.clip(mean_13_cgs - soma_13_cgs, -max_delta, max_delta)
    target = soma_13_cgs + delta

    border = np.array(
        [
            [-0.82, -0.82], [0.0, -0.85], [0.82, -0.82],
            [-0.82, 0.0], [0.82, 0.0],
            [-0.76, 0.76], [0.0, 0.84], [0.76, 0.76],
        ],
        dtype=np.float32,
    )
    ctrl_src = np.concatenate([soma_13_cgs, border], axis=0)
    ctrl_dst = np.concatenate([target, border], axis=0)

    K_n = len(ctrl_src)
    diff = ctrl_src[:, None, :] - ctrl_src[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    U_mat = r2 * np.log(r2 + 1e-6) + float(tps_reg) * np.eye(K_n, dtype=np.float32)
    P_mat = np.concatenate([np.ones((K_n, 1), dtype=np.float32), ctrl_src], axis=1)

    L_mat = np.zeros((K_n + 3, K_n + 3), dtype=np.float32)
    L_mat[:K_n, :K_n] = U_mat
    L_mat[:K_n, K_n:] = P_mat
    L_mat[K_n:, :K_n] = P_mat.T
    rhs = np.concatenate([ctrl_dst - ctrl_src, np.zeros((3, 2), dtype=np.float32)], axis=0)
    params = np.linalg.solve(L_mat, rhs)
    w_tps, a_tps = params[:K_n], params[K_n:]

    g_lin = np.linspace(-1.0, 1.0, grid_res, dtype=np.float32)
    gy, gx = np.meshgrid(g_lin, g_lin, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    d_pts = pts[:, None, :] - ctrl_src[None, :, :]
    r2_pts = np.sum(d_pts * d_pts, axis=-1)
    U_pts = r2_pts * np.log(r2_pts + 1e-6)
    disp = U_pts @ w_tps + a_tps[0:1] + pts @ a_tps[1:3]
    disp_grid = disp.reshape(grid_res, grid_res, 2).transpose(2, 0, 1)[None, :, :, :].astype(np.float32)
    return enforce_positive_jacobian_grid(disp_grid, min_det_target=0.40)


def solve_dense_tps_grid(
    src_ctrl: np.ndarray,
    dst_ctrl: np.ndarray,
    grid_res: int = 64,
    tps_reg: float = 0.025,
    max_delta: float = 0.085,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, float, float]:
    """
    Computes a global 4-DOF similarity transform from the stable core landmarks
    followed by a Jacobian-guarded per-landmark-weighted TPS residual over all 28 dense
    landmarks + 8 pinned outer border anchors.
    Eye corners/lids (0..7) and lip rims (17..24) receive tighter locking (`reg=0.008`,
    `max_delta=0.095`) so every seed snaps cleanly onto SOMA's 3D eyelid & lip openings.
    Returns `(disp_grid_1_2_64_64, s, R_c, t_c, min_det, procrustes_rmse)`.
    """
    is_28 = len(src_ctrl) >= len(MP_CONTROL_INDICES)
    if is_28:
        core_src = src_ctrl[CORE_SIMILARITY_IDX]
        core_dst = dst_ctrl[CORE_SIMILARITY_IDX]
    else:
        core_src = src_ctrl
        core_dst = dst_ctrl

    s, R_c, t_c, rmse = fit_similarity_2d(core_src, core_dst)

    # Express `dst_ctrl` in canonical mean coordinates: inv_M(dst_ctrl)
    dst_in_mean = ((dst_ctrl - t_c[None, :]) / s) @ R_c
    raw_delta = dst_in_mean - src_ctrl

    # Per-landmark delta bounds & regularization: tight lock on eyes/lips, softer on cheeks/jaw
    if is_28:
        lim = np.full((len(src_ctrl), 1), float(max_delta), dtype=np.float32)
        reg_pts = np.full(len(src_ctrl), float(tps_reg), dtype=np.float32)
        # Eyes (0..7) & Mouth/Lips (17..24): tight anatomical lock
        lim[0:8] = 0.095
        reg_pts[0:8] = 0.008
        lim[17:25] = 0.095
        reg_pts[17:25] = 0.008
        # Nose / nostrils (12..16): firm lock
        lim[12:17] = 0.075
        reg_pts[12:17] = 0.014
        # Brows (8..11) & Jaw/Chin (25..27): gentle
        lim[8:12] = 0.065
        reg_pts[8:12] = 0.038
        lim[25:28] = 0.065
        reg_pts[25:28] = 0.045
        delta = np.clip(raw_delta, -lim, lim)
    else:
        delta = np.clip(raw_delta, -max_delta, max_delta)
        reg_pts = np.full(len(src_ctrl), float(tps_reg), dtype=np.float32)

    target_ctrl = src_ctrl + delta

    border = np.array(
        [
            [-0.78, -0.78], [0.0, -0.82], [0.78, -0.78],
            [-0.78, 0.0], [0.78, 0.0],
            [-0.72, 0.72], [0.0, 0.80], [0.72, 0.72],
        ],
        dtype=np.float32,
    )
    ctrl_src = np.concatenate([src_ctrl, border], axis=0)
    ctrl_dst = np.concatenate([target_ctrl, border], axis=0)

    K_n = len(ctrl_src)
    reg_diag = np.concatenate([reg_pts, np.full(len(border), 0.015, dtype=np.float32)], axis=0)
    diff = ctrl_src[:, None, :] - ctrl_src[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    U_mat = r2 * np.log(r2 + 1e-6) + np.diag(reg_diag)
    P_mat = np.concatenate([np.ones((K_n, 1), dtype=np.float32), ctrl_src], axis=1)

    L_mat = np.zeros((K_n + 3, K_n + 3), dtype=np.float32)
    L_mat[:K_n, :K_n] = U_mat
    L_mat[:K_n, K_n:] = P_mat
    L_mat[K_n:, :K_n] = P_mat.T
    rhs = np.concatenate([ctrl_dst - ctrl_src, np.zeros((3, 2), dtype=np.float32)], axis=0)
    params = np.linalg.solve(L_mat, rhs)
    w_tps = params[:K_n]
    a_tps = params[K_n:]

    g_lin = np.linspace(-1.0, 1.0, grid_res, dtype=np.float32)
    gy, gx = np.meshgrid(g_lin, g_lin, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    d_pts = pts[:, None, :] - ctrl_src[None, :, :]
    r2_pts = np.sum(d_pts * d_pts, axis=-1)
    U_pts = r2_pts * np.log(r2_pts + 1e-6)
    disp = U_pts @ w_tps + a_tps[0:1] + pts @ a_tps[1:3]
    disp_grid = disp.reshape(grid_res, grid_res, 2).transpose(2, 0, 1)[None, :, :, :].astype(np.float32)

    disp_grid, min_det = enforce_positive_jacobian_grid(disp_grid, min_det_target=0.58)
    return disp_grid, s, R_c, t_c, min_det, rmse


# ==============================================================================
# 3B. GEOMETRIC MOUTH-CLOSURE PINCH WARP + RELATIVE LIP-GUIDED TEETH SUPPRESSION
# ==============================================================================

def _sample_hwc_bilinear_np(img: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Fast bilinear sampling of `(H, W, C)` float32 image at pixel coords `(gx, gy)`."""
    H, W = img.shape[:2]
    if HAS_CV2:
        return cv2.remap(
            np.ascontiguousarray(img, dtype=np.float32),
            gx.astype(np.float32),
            gy.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)
    gx_c = np.clip(gx, 0.0, W - 1.0)
    gy_c = np.clip(gy, 0.0, H - 1.0)
    x0 = np.floor(gx_c).astype(np.int32)
    y0 = np.floor(gy_c).astype(np.int32)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    wx = (gx_c - x0)[:, :, None]
    wy = (gy_c - y0)[:, :, None]
    return (
        img[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + img[y0, x1] * wx * (1.0 - wy)
        + img[y1, x0] * (1.0 - wx) * wy
        + img[y1, x1] * wx * wy
    ).astype(np.float32)


def close_open_mouth_in_cgs_rgb(
    rgb_hwc: np.ndarray,
    mu_xyz_3hw: np.ndarray,
    analysis: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Closes an open/smiling mouth in CGS-GAN's canonical 512x512 RGB map so teeth never
    bleed onto SOMA-X's closed 3D lower lip:
      1. Detects the open teeth/oral-cavity band (via MediaPipe inner-lip landmarks 13/14
         when available, or relative-to-lip redness/luminance detection on fallback).
      2. Applies a smooth vertical pinch warp pulling the lower lip up to meet the upper
         lip, collapsing the teeth band to zero height while preserving the real lower lip.
      3. Replaces any remaining tooth/cavity pixels along the lip seam by sampling
         vertically from the upper and lower vermilion lips.
    Returns `(closed_rgb_hwc, residual_mouth_mask_bool)`.
    """
    rgb = rgb_hwc.astype(np.float32).copy()
    H, W = rgb.shape[:2]
    u_g, v_g = mu_xyz_3hw[0], mu_xyz_3hw[1]

    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    redness = rgb[:, :, 0] - 0.5 * (rgb[:, :, 1] + rgb[:, :, 2])
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)

    mouth_c = analysis["landmarks_4"][3]
    u_c, v_c = float(mouth_c[0]), float(mouth_c[1])

    # Estimate surrounding lip color stats (reddish pixels in mouth ROI)
    m_roi = (np.abs(u_g - u_c) < 0.22) & (np.abs(v_g - v_c) < 0.11)
    cheek_roi = (np.abs(u_g) > 0.26) & (np.abs(u_g) < 0.50) & (v_g > 0.0) & (v_g < 0.28)
    base_red = float(np.median(redness[cheek_roi])) if cheek_roi.sum() > 20 else 0.06
    lip_cand = m_roi & (redness > base_red + 0.035) & (lum > 0.16) & (lum < 0.65)
    if lip_cand.sum() > 30:
        lip_lum = float(np.median(lum[lip_cand]))
        lip_red = float(np.median(redness[lip_cand]))
        lip_sat = float(np.median(sat[lip_cand]))
    else:
        lip_lum, lip_red, lip_sat = 0.38, base_red + 0.08, 0.36

    # Relative-to-lip teeth & oral cavity detector strictly inside the inner mouth slit
    slit_roi = (np.abs(u_g - u_c) < 0.19) & (np.abs(v_g - v_c) < 0.048)
    teeth_rel = slit_roi & (
        ((lum > lip_lum * 1.12) & (redness < max(lip_red * 0.70, base_red + 0.025)))
        | ((lum > 0.50) & (sat < max(0.28, lip_sat * 0.68)))
        | (lum < min(0.18, lip_lum * 0.48))
    )

    # Determine inner-lip opening (v_top_inner, v_bot_inner, u_half_width)
    v_top_in: Optional[float] = None
    v_bot_in: Optional[float] = None
    u_half_w: float = 0.16

    if analysis.get("has_dense", False) and len(analysis["control_pts"]) >= len(MP_CONTROL_INDICES):
        c = analysis["control_pts"]
        m_l, m_r = c[17], c[18]
        u_c = float(0.5 * (m_l[0] + m_r[0]))
        u_half_w = max(0.12, float(0.5 * abs(m_l[0] - m_r[0])))
        v_top_in = float(c[23, 1])  # MP 13: inner upper lip
        v_bot_in = float(c[24, 1])  # MP 14: inner lower lip
    elif teeth_rel.sum() > 55:
        vs_t = v_g[teeth_rel]
        us_t = u_g[teeth_rel]
        v_top_in = float(np.percentile(vs_t, 8))
        v_bot_in = float(np.percentile(vs_t, 92))
        u_c = float(0.5 * (np.percentile(us_t, 3) + np.percentile(us_t, 97)))
        u_half_w = max(0.13, float(0.5 * (np.percentile(us_t, 97) - np.percentile(us_t, 3))) + 0.025)

    # Step 1: Geometric vertical pinch warp anchored strictly inside the mouth crease (v_mid)
    if v_top_in is not None and v_bot_in is not None:
        gap_v = float(v_bot_in - v_top_in)
        if gap_v > 0.014:
            gap_v = min(gap_v, 0.068)
            # Anchor the closed seam at the center of the detected teeth slit (never above the upper lip)
            v_mid = float(0.5 * (v_top_in + v_bot_in))
            d_u = np.abs(u_g - u_c)
            flat_r = u_half_w * 0.72
            outer_r = u_half_w * 1.25
            t_u = np.clip((d_u - flat_r) / max(outer_r - flat_r, 0.04), 0.0, 1.0)
            wx = 0.5 * (1.0 + np.cos(np.pi * t_u))

            # Pull lower lip smoothly up to meet the upper lip; keep upper lip & philtrum untouched
            dv = v_g - v_mid
            below = dv >= 0.0
            shift_below = (gap_v * 0.92) * np.exp(-((dv / 0.078) ** 2))
            dv_src = wx * np.where(below, shift_below, 0.0)

            dv_dy = max(float(np.median(np.abs(np.gradient(v_g, axis=0)))), 1.0 / H)
            gy_base, gx_base = np.mgrid[0:H, 0:W].astype(np.float32)
            gy_src = gy_base + (dv_src / dv_dy).astype(np.float32)
            rgb = _sample_hwc_bilinear_np(rgb, gx_base, gy_src)

            # Softly blend the 3-pixel contact crease at v_mid so there is zero sharp horizontal step
            seam_band = wx * np.exp(-(((v_g - v_mid) / 0.012) ** 2))
            rgb_soft = np.stack([_blur2d_np(rgb[:, :, c], sigma=1.8) for c in range(3)], axis=-1)
            rgb = rgb * (1.0 - 0.75 * seam_band[:, :, None]) + rgb_soft * (0.75 * seam_band[:, :, None])

            # Recompute residual teeth/cavity mask strictly along the closed lip crease
            lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            redness = rgb[:, :, 0] - 0.5 * (rgb[:, :, 1] + rgb[:, :, 2])
            cmax = rgb.max(axis=2)
            cmin = rgb.min(axis=2)
            sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
            seam_roi = (np.abs(u_g - u_c) < u_half_w * 1.05) & (np.abs(v_g - v_mid) < 0.024)
            teeth_rel = seam_roi & (
                ((lum > lip_lum * 1.12) & (redness < max(lip_red * 0.70, base_red + 0.025)))
                | ((lum > 0.50) & (sat < max(0.28, lip_sat * 0.68)))
                | (lum < min(0.18, lip_lum * 0.48))
            )
        else:
            teeth_rel = np.zeros((H, W), dtype=bool)
    else:
        teeth_rel = np.zeros((H, W), dtype=bool)

    # Step 2: Softly feathered vertical lip-guided replacement for any residual tooth/cavity seam
    if teeth_rel.sum() > 12:
        filled = rgb.copy()
        ys_m, xs_m = np.where(teeth_rel)
        for x in np.unique(xs_m):
            col_ys = ys_m[xs_m == x]
            y_top = int(col_ys.min())
            y_bot = int(col_ys.max())
            y_u = max(0, y_top - 4)
            y_b = min(H - 1, y_bot + 4)
            c_top = rgb[y_u, x]
            c_bot = rgb[y_b, x]
            span = max(1, y_bot - y_top)
            for y in col_ys:
                t = float(y - y_top) / float(span)
                crease = 1.0 - 0.18 * math.exp(-(((t - 0.5) / 0.22) ** 2))
                filled[y, x] = np.clip(((1.0 - t) * c_top + t * c_bot) * crease, 0.0, 1.0)
        soft_m = _blur2d_np(teeth_rel.astype(np.float32), sigma=1.6)[:, :, None]
        rgb = rgb * (1.0 - soft_m) + filled * soft_m

    return np.clip(rgb, 0.0, 1.0).astype(np.float32), teeth_rel


# ==============================================================================
# 4. LATENT `w`-SPACE POSE & MOUTH-CLOSURE NEUTRALIZER
# ==============================================================================

class WLatentNeutralizer:
    """
    Projects out calibrated nuisance directions (`yaw`, `pitch`, `roll`, `mouth_open`)
    in CGS-GAN's 512-D `w` latent space so arbitrary seeds generate straight, frontal,
    closed-mouth faces natively inside `G_ema` while preserving identity.
    """

    ATTR_NAMES = ("yaw", "pitch", "roll", "mouth_open")

    def __init__(
        self,
        dirs: np.ndarray,
        w_avg: np.ndarray,
        target_projs: Optional[np.ndarray] = None,
    ) -> None:
        self.dirs = np.asarray(dirs, dtype=np.float32)          # (K, w_dim), orthonormal rows
        self.w_avg = np.asarray(w_avg, dtype=np.float32).reshape(-1)
        self.target_projs = (
            np.asarray(target_projs, dtype=np.float32).reshape(-1)
            if target_projs is not None
            else np.zeros(len(self.dirs), dtype=np.float32)
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> Optional["WLatentNeutralizer"]:
        p = Path(path)
        if not p.is_file():
            return None
        try:
            data = np.load(str(p))
            return cls(
                dirs=data["dirs"],
                w_avg=data["w_avg"],
                target_projs=data["target_projs"],
            )
        except Exception:
            return None

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(p),
            dirs=self.dirs.astype(np.float32),
            w_avg=self.w_avg.astype(np.float32),
            target_projs=self.target_projs.astype(np.float32),
            attr_names=np.array(self.ATTR_NAMES),
        )
        return p

    def neutralize_w(
        self,
        w: np.ndarray,
        strength: float = 0.85,
        max_shift_norm: float = 3.2,
    ) -> np.ndarray:
        """
        Neutralizes `[yaw, pitch, roll, mouth_open]` in `w` (`(1, w_dim)` or `(w_dim,)`)
        while keeping the total latent shift bounded so facial identity is preserved.
        """
        was_1d = w.ndim == 1
        w_2d = np.asarray(w, dtype=np.float32).reshape(-1, self.w_avg.shape[0])
        dw = w_2d - self.w_avg[None, :]  # (B, w_dim)

        # Project `dw` onto the orthonormal nuisance subspace `self.dirs` (K, w_dim)
        projs = dw @ self.dirs.T  # (B, K)
        # Move each coordinate toward `target_projs` (e.g. yaw=0, roll=0, closed mouth)
        delta_proj = (self.target_projs[None, :] - projs) * float(strength)
        # For `mouth_open` (index 3), only push toward closed mouth when currently more open than target
        if delta_proj.shape[1] >= 4:
            delta_proj[:, 3] = np.minimum(delta_proj[:, 3], 0.0)

        shift = delta_proj @ self.dirs  # (B, w_dim)
        shift_norm = np.linalg.norm(shift, axis=1, keepdims=True)
        scale = np.minimum(1.0, float(max_shift_norm) / np.maximum(shift_norm, 1e-6))
        w_out = w_2d + shift * scale
        return w_out[0] if was_1d else w_out

    @classmethod
    def calibrate(
        cls,
        sample_fn: Callable[[int], Dict[str, Any]],
        detector: DenseFaceLandmarkDetector,
        w_avg: np.ndarray,
        num_samples: int = 240,
        ridge_lambda: float = 12.0,
    ) -> "WLatentNeutralizer":
        """
        Calibrates `[yaw, pitch, roll, mouth_open]` directions in `w` space by sampling
        `num_samples` random seeds, measuring pose/mouth-open metrics via `detector`,
        fitting Ridge regressions `dw -> metric`, and Gram-Schmidt orthonormalizing the 4 directions.
        """
        w_avg_1d = np.asarray(w_avg, dtype=np.float32).reshape(-1)
        dws: List[np.ndarray] = []
        ys: List[List[float]] = []

        for idx in range(num_samples):
            out = sample_fn(10000 + idx * 17)
            w_raw = out["w"]
            w_np = w_raw[0].detach().cpu().numpy() if hasattr(w_raw, "detach") else w_raw[0]
            info = detector.analyze(out)
            dws.append((w_np - w_avg_1d).astype(np.float32))
            ys.append([
                float(info["yaw_asym"]),
                float(info["pitch_ratio"]),
                float(info["roll_deg"]) / 15.0,
                float(info["mouth_open_ratio"]),
            ])

        X = np.stack(dws, axis=0).astype(np.float64)  # (N, w_dim)
        Y = np.stack(ys, axis=0).astype(np.float64)   # (N, 4)

        # Standardize targets so ridge regularization acts uniformly
        y_mean = Y.mean(axis=0, keepdims=True)
        y_std = np.maximum(Y.std(axis=0, keepdims=True), 1e-4)
        Y_norm = (Y - y_mean) / y_std

        # Ridge regression: W_reg = (X^T X + lambda * I)^-1 X^T Y_norm
        D = X.shape[1]
        XtX = X.T @ X + float(ridge_lambda) * np.eye(D, dtype=np.float64)
        W_reg = np.linalg.solve(XtX, X.T @ Y_norm)  # (w_dim, 4)

        # Gram-Schmidt orthonormalize the 4 attribute directions
        raw_dirs = W_reg.T  # (4, w_dim)
        ortho_dirs = np.zeros_like(raw_dirs)
        for k in range(raw_dirs.shape[0]):
            v = raw_dirs[k].copy()
            for j in range(k):
                v -= np.dot(v, ortho_dirs[j]) * ortho_dirs[j]
            n = float(np.linalg.norm(v))
            if n > 1e-8:
                ortho_dirs[k] = v / n

        # Target projections: 0 for yaw/pitch/roll, and slightly negative (closed-mouth quantile) for mouth_open
        projs = X @ ortho_dirs.T  # (N, 4)
        closed_mask = Y[:, 3] < float(np.percentile(Y[:, 3], 35))
        mouth_target = float(np.median(projs[closed_mask, 3])) if closed_mask.any() else 0.0
        target_projs = np.array([0.0, 0.0, 0.0, mouth_target], dtype=np.float32)

        return cls(dirs=ortho_dirs.astype(np.float32), w_avg=w_avg_1d, target_projs=target_projs)
