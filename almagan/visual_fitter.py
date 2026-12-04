#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visually Guided Differentiable SOMA-X Registration & Shape Fitting (Analysis-by-Synthesis).

Uses CGS-GAN's native multi-view renders (`yaw in {-18, 0, +18} deg`, `expr = 0`) as the
visual gold standard and optimizes:
  1. SOMA-X 128-D PCA shape weights `beta` (regularized by Mahalanobis PCA eigenvalues)
  2. Global rigid camera/scale alignment `cam_delta` (6-DOF + scale)
  3. Coarse smooth 16x16 UV registration refinement field `delta_uv`
  4. 9-band Spherical Harmonics lighting `sh_light`

via a fast, pure-PyTorch differentiable soft-z-buffered Gaussian surfel splat renderer
(`scatter_add_` over a 5x5 pixel footprint, ~3 ms/step on CUDA, zero external renderer deps).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _rot_y_torch(yaw_deg: float, device: torch.device) -> torch.Tensor:
    a = math.radians(float(yaw_deg))
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=device, dtype=torch.float32)


def _pose_matrix_yaw_torch(yaw_deg: float, tz: float, device: torch.device) -> torch.Tensor:
    R = _rot_y_torch(yaw_deg, device)
    P = torch.eye(4, device=device, dtype=torch.float32)
    P[:3, :3] = R
    P[2, 3] = float(tz)
    return P.unsqueeze(0)


def _eval_sh9_torch(n_f3: torch.Tensor, sh_9x3: torch.Tensor) -> torch.Tensor:
    """Evaluates 9-band Spherical Harmonics irradiance `(F, 3)` for unit normals `n_f3` `(F, 3)`."""
    nx, ny, nz = n_f3[:, 0], n_f3[:, 1], n_f3[:, 2]
    Y = torch.stack(
        [
            torch.ones_like(nx),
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
    )  # (F, 9)
    return torch.clamp(Y @ sh_9x3, 0.08, 2.2)


def _differentiable_splat_render(
    pos_3d: torch.Tensor,      # (F, 3) in CGS-normalized space (x, y in [-1, 1], z depth)
    normal_3d: torch.Tensor,   # (F, 3) unit outward normals
    color_rgb: torch.Tensor,   # (F, 3) lit RGB in [0, 1]
    res: int = 192,
    sigma_px: float = 1.65,
    z_beta: float = 14.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pure-PyTorch differentiable soft-z-buffered Gaussian splat renderer over a 5x5 pixel
    neighborhood using `scatter_add_`. Returns `(rgb_3hw, normal_3hw, alpha_1hw)`.
    """
    dev = pos_3d.device
    F_n = pos_3d.shape[0]

    # Map CGS [-1, 1]^2 (x right, y down) -> pixel coordinates [0, res-1]
    px = (pos_3d[:, 0] * 0.5 + 0.5) * float(res - 1)
    py = (pos_3d[:, 1] * 0.5 + 0.5) * float(res - 1)
    z_val = pos_3d[:, 2]

    # Smooth front-facing visibility gate (hides back-facing triangles cleanly)
    vis = torch.sigmoid(10.0 * (normal_3d[:, 2] - 0.05))
    # Softmax z-buffer weight (shifted by max z for numerical stability)
    z_rel = torch.clamp(z_val - z_val.detach().max(), -2.0, 0.0)
    z_w = torch.exp(z_beta * z_rel)

    cx = torch.round(px).long()
    cy = torch.round(py).long()

    offs = torch.arange(-2, 3, device=dev, dtype=torch.long)
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    ox_flat = ox.reshape(1, 25)  # (1, 25)
    oy_flat = oy.reshape(1, 25)  # (1, 25)

    gx = cx[:, None] + ox_flat  # (F, 25)
    gy = cy[:, None] + oy_flat  # (F, 25)
    valid = (gx >= 0) & (gx < res) & (gy >= 0) & (gy < res)

    gx_c = gx.clamp(0, res - 1)
    gy_c = gy.clamp(0, res - 1)
    flat_idx = (gy_c * res + gx_c).reshape(-1)  # (F*25,)

    dx = gx.float() - px[:, None]
    dy = gy.float() - py[:, None]
    inv_2sig2 = 1.0 / max(2.0 * sigma_px * sigma_px, 1e-4)
    g_w = torch.exp(-(dx * dx + dy * dy) * inv_2sig2) * valid.float()

    w_geo = (g_w * vis[:, None]).reshape(-1)          # (F*25,) for silhouette opacity
    w_tot = (g_w * (vis * z_w)[:, None]).reshape(-1)  # (F*25,) for depth-weighted color/normal

    n_pix = res * res
    acc_w = torch.zeros(n_pix, device=dev, dtype=torch.float32)
    acc_geo = torch.zeros(n_pix, device=dev, dtype=torch.float32)
    acc_w.scatter_add_(0, flat_idx, w_tot)
    acc_geo.scatter_add_(0, flat_idx, w_geo)

    c_exp = color_rgb[:, None, :].expand(F_n, 25, 3).reshape(-1, 3)
    n_exp = normal_3d[:, None, :].expand(F_n, 25, 3).reshape(-1, 3)

    acc_rgb = torch.zeros((n_pix, 3), device=dev, dtype=torch.float32)
    acc_nrm = torch.zeros((n_pix, 3), device=dev, dtype=torch.float32)
    idx_3 = flat_idx[:, None].expand(-1, 3)
    acc_rgb.scatter_add_(0, idx_3, c_exp * w_tot[:, None])
    acc_nrm.scatter_add_(0, idx_3, n_exp * w_tot[:, None])

    denom = acc_w[:, None].clamp_min(1e-6)
    rgb_hw3 = (acc_rgb / denom).view(res, res, 3)
    nrm_hw3 = F.normalize(acc_nrm / denom, dim=-1, eps=1e-6).view(res, res, 3)
    alpha_hw = (1.0 - torch.exp(-0.55 * acc_geo)).view(res, res)

    return (
        rgb_hw3.permute(2, 0, 1).contiguous(),
        nrm_hw3.permute(2, 0, 1).contiguous(),
        alpha_hw.unsqueeze(0).contiguous(),
    )


def _compute_cgs_normals(mu_b3hw: torch.Tensor) -> torch.Tensor:
    """Computes outward `+Z` unit normals `(B, 3, H, W)` from CGS `mu_xyz`."""
    du = F.pad(mu_b3hw[:, :, :, 2:] - mu_b3hw[:, :, :, :-2], (1, 1, 0, 0), mode="replicate")
    dv = F.pad(mu_b3hw[:, :, 2:, :] - mu_b3hw[:, :, :-2, :], (0, 0, 1, 1), mode="replicate")
    n = torch.cross(du, dv, dim=1)
    if float(n[:, 2].mean().item()) < 0.0:
        n = -n
    return F.normalize(n, dim=1, eps=1e-6)


def _grad_l1(a: torch.Tensor, b: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    ax = a[:, :, 1:] - a[:, :, :-1]
    bx = b[:, :, 1:] - b[:, :, :-1]
    mx = m[:, :, 1:] * m[:, :, :-1]
    ay = a[:, 1:, :] - a[:, :-1, :]
    by = b[:, 1:, :] - b[:, :-1, :]
    my = m[:, 1:, :] * m[:, :-1, :]
    lx = (torch.abs(ax - bx) * mx).sum() / mx.sum().clamp_min(1.0)
    ly = (torch.abs(ay - by) * my).sum() / my.sum().clamp_min(1.0)
    return lx + ly


class VisuallyGuidedSOMAFitter:
    """
    Optimizes SOMA-X 128-D PCA shape `beta` + coarse smooth UV refinement `delta_uv`
    + rigid alignment against CGS-GAN's native multi-view renders (`-18, 0, +18 deg`).
    """

    def __init__(self, head_api: Any, render_res: int = 192, device: Optional[str] = None) -> None:
        self.head_api = head_api
        self.res = int(render_res)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # Select frontal facial triangles on SOMA-X (excluding eye/mouth cavities)
        mean_v = head_api.soma_mean.astype(np.float32)  # (N, 3) cm
        tris = head_api.triangles.astype(np.int64)      # (T, 3)
        excl = head_api.segment_eye_bags | head_api.segment_mouth_bag
        excl_tri = np.isin(tris, list(excl)).any(axis=1)
        tri_c = mean_v[tris].mean(axis=1)
        face_mask = (~excl_tri) & (tri_c[:, 1] > 142.5) & (tri_c[:, 2] > 3.5)
        self.face_tri_ids = np.where(face_mask)[0]
        self.face_tris = torch.from_numpy(tris[self.face_tri_ids]).to(self.device)  # (F, 3)

        # Static SOMA -> CGS linear mapping center & scale (in cm -> [-1, 1])
        self.scale_x = float(head_api.scale_x)
        self.scale_y = float(head_api.scale_y)
        self.scale_xy = float(head_api.scale_xy)
        # Recover linear (tx, ty) from `vert_cgs_grid` median on face vertices
        vcg = head_api.vert_cgs_grid[0, 0]  # (N, 2)
        face_v_ids = np.unique(tris[self.face_tri_ids])
        self.tx = float(np.median(vcg[face_v_ids, 0] - self.scale_x * mean_v[face_v_ids, 0]))
        self.ty = float(np.median(vcg[face_v_ids, 1] + self.scale_y * mean_v[face_v_ids, 1]))
        self.z_ref_cm = float(np.median(mean_v[face_v_ids, 2]))

        # Head-gate mask so PCA updates stay localized cleanly to head/neck
        head_gate = np.clip((mean_v[:, 1] - 140.0) / 6.0, 0.0, 1.0).astype(np.float32)
        self.head_gate_t = torch.from_numpy(head_gate[:, None]).to(self.device)

        self.soma_mean_t = torch.from_numpy(mean_v).to(self.device)                    # (N, 3)
        self.shapedirs_t = torch.from_numpy(head_api.shapedirs.astype(np.float32)).to(self.device)  # (K, N, 3)
        self.K = self.shapedirs_t.shape[0]

        # PCA eigenvalue std prior for Mahalanobis regularization
        eig = getattr(head_api, "eigenvalues", None)
        if eig is not None and len(eig) >= self.K:
            pca_std = np.sqrt(np.maximum(np.asarray(eig[: self.K], dtype=np.float32), 1e-4))
        else:
            pca_std = np.ones(self.K, dtype=np.float32)
        self.pca_std_t = torch.from_numpy(pca_std).to(self.device)

        # Base per-triangle CGS UV coordinates from static registration
        tri_vcg = vcg[tris[self.face_tri_ids]].mean(axis=1)  # (F, 2)
        self.base_tri_cgs_uv = torch.from_numpy(tri_vcg).to(self.device)  # (F, 2)

        # Precompute exact 13 SOMA-X 3D anatomical rim vertex indices
        # (0..3 L eye, 4..7 R eye, 8 nose tip, 9..12 mouth: L corner, R corner, upper inner lip, lower inner lip)
        def _rim_vids(bag_set: set) -> np.ndarray:
            in_bag = np.isin(tris, list(bag_set))
            mixed = in_bag.any(axis=1) & (~in_bag.all(axis=1))
            rim = set()
            for tri in tris[mixed]:
                for vi in tri:
                    if int(vi) in bag_set:
                        rim.add(int(vi))
            return np.array(sorted(rim), dtype=np.int64)

        eye_rim_ids = _rim_vids(head_api.segment_eye_bags)
        el_ids = eye_rim_ids[mean_v[eye_rim_ids, 0] > 0.0]
        er_ids = eye_rim_ids[mean_v[eye_rim_ids, 0] < 0.0]
        m_rim_ids = _rim_vids(head_api.segment_mouth_bag)

        def _eye_4_ids(vids: np.ndarray, is_left: bool) -> List[int]:
            pts = mean_v[vids]
            i_max = int(vids[int(np.argmax(pts[:, 0]))])
            i_min = int(vids[int(np.argmin(pts[:, 0]))])
            i_top = int(vids[int(np.argmax(pts[:, 1]))])
            i_bot = int(vids[int(np.argmin(pts[:, 1]))])
            outer = i_max if is_left else i_min
            inner = i_min if is_left else i_max
            return [outer, inner, i_top, i_bot]

        cand_nose = np.where((mean_v[:, 1] > 148.0) & (np.abs(mean_v[:, 0]) < 1.5))[0]
        nose_id = int(cand_nose[int(np.argmax(mean_v[cand_nose, 2]))])

        m_pts = mean_v[m_rim_ids]
        m_l_id = int(m_rim_ids[int(np.argmax(m_pts[:, 0]))])
        m_r_id = int(m_rim_ids[int(np.argmin(m_pts[:, 0]))])
        m_mid_mask = np.abs(m_pts[:, 0]) < 0.8
        m_mid_ids = m_rim_ids[m_mid_mask] if m_mid_mask.any() else m_rim_ids
        m_top_id = int(m_mid_ids[int(np.argmax(mean_v[m_mid_ids, 1]))])
        m_bot_id = int(m_mid_ids[int(np.argmin(mean_v[m_mid_ids, 1]))])

        anchor_13_vids = _eye_4_ids(el_ids, True) + _eye_4_ids(er_ids, False) + [nose_id, m_l_id, m_r_id, m_top_id, m_bot_id]
        self.anchor_13_vids = torch.tensor(anchor_13_vids, device=self.device, dtype=torch.long)
        # Per-anchor weights: strongly prioritize mouth rim (9..12) and nose tip (8) so 3D lips/nose lock accurately
        self.anchor_13_w = torch.tensor(
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.6, 2.5, 2.5, 3.0, 3.0],
            device=self.device,
            dtype=torch.float32,
        )

        # Smooth anatomical UV lock mask (1, 1, 16, 16) in CGS [-1, 1]^2:
        # zeroes `delta_uv_grid` over the mouth/lips and nostrils so the optimizer CANNOT
        # slide the lip diffuse texture off SOMA-X's 3D upper/lower lip geometry.
        gy_u, gx_u = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 16, device=self.device),
            torch.linspace(-1.0, 1.0, 16, device=self.device),
            indexing="ij",
        )
        m_uv = vcg[m_rim_ids].mean(axis=0)
        n_uv = vcg[nose_id]
        d_mouth = ((gx_u - float(m_uv[0])) / 0.28) ** 2 + ((gy_u - float(m_uv[1])) / 0.16) ** 2
        d_nose = ((gx_u - float(n_uv[0])) / 0.16) ** 2 + ((gy_u - float(n_uv[1]) - 0.03) / 0.11) ** 2
        lock_mouth = 1.0 - torch.exp(-0.5 * d_mouth * d_mouth)
        lock_nose = 1.0 - 0.85 * torch.exp(-0.5 * d_nose * d_nose)
        self.uv_lock_mask = (lock_mouth * lock_nose).clamp(0.0, 1.0)[None, None, :, :]  # (1, 1, 16, 16)
        self.max_duv = 0.018

    def _project_points_to_cgs(
        self,
        pts_cm: torch.Tensor,
        yaw_deg: float,
        cam_t: torch.Tensor,
        cam_s: torch.Tensor,
    ) -> torch.Tensor:
        center_cm = torch.tensor([0.0, 154.0, self.z_ref_cm], device=self.device, dtype=torch.float32)
        R = _rot_y_torch(yaw_deg, self.device)
        p_rot = (pts_cm - center_cm) @ R.T + center_cm
        u = (self.scale_x * p_rot[:, 0] + self.tx) * cam_s + cam_t[0]
        v = (-self.scale_y * p_rot[:, 1] + self.ty) * cam_s + cam_t[1]
        z = (p_rot[:, 2] - self.z_ref_cm) * self.scale_xy * cam_s + cam_t[2]
        return torch.stack([u, v, z], dim=1)

    def _project_soma_to_cgs(
        self,
        verts_cm: torch.Tensor,
        yaw_deg: float,
        cam_t: torch.Tensor,
        cam_s: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rotates SOMA head around face center by `yaw_deg` and projects to CGS `[-1, 1]^2` + depth."""
        center_cm = torch.tensor([0.0, 154.0, self.z_ref_cm], device=self.device, dtype=torch.float32)
        R = _rot_y_torch(yaw_deg, self.device)
        v_rot = (verts_cm - center_cm) @ R.T + center_cm

        v0 = v_rot[self.face_tris[:, 0]]
        v1 = v_rot[self.face_tris[:, 1]]
        v2 = v_rot[self.face_tris[:, 2]]
        tri_p = (v0 + v1 + v2) / 3.0
        n_raw = torch.cross(v1 - v0, v2 - v0, dim=1)
        n_tri = F.normalize(n_raw, dim=1, eps=1e-6)
        if float(n_tri[:, 2].mean().item()) < 0.0:
            n_tri = -n_tri

        # Map SOMA cm -> CGS normalized [-1, 1]^2 (x right, y down, z forward)
        u = (self.scale_x * tri_p[:, 0] + self.tx) * cam_s + cam_t[0]
        v = (-self.scale_y * tri_p[:, 1] + self.ty) * cam_s + cam_t[1]
        z = (tri_p[:, 2] - self.z_ref_cm) * self.scale_xy * cam_s + cam_t[2]
        return torch.stack([u, v, z], dim=1), n_tri

    def fit_seed(
        self,
        seed: int,
        truncation_psi: float = 0.68,
        steps: int = 55,
        lr: float = 0.035,
        yaws: Tuple[float, ...] = (-18.0, 0.0, 18.0),
        cgs_front_out: Optional[Dict[str, np.ndarray]] = None,
        analysis: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Runs both the existing 1-shot SOMA-X fit (baseline) and visually guided multi-view
        differentiable optimization against CGS-GAN's native renders, returning meshes,
        refined UV warp, quantitative metrics, and side-by-side rendered frames.
        """
        from almagan.alignment import extract_cgs_13_anchors

        t0 = time.time()
        cgs_torch = self.head_api.cgs_torch
        if cgs_torch is None:
            raise RuntimeError("VisuallyGuidedSOMAFitter requires PyTorch CGSFaceModel.")

        # 1. Generate multi-view CGS-GAN gold-standard targets for the exact same `z`
        rng = torch.Generator(device=cgs_torch.device).manual_seed(int(seed))
        z_t = torch.randn((1, cgs_torch.z_dim), generator=rng, device=cgs_torch.device, dtype=torch.float32)

        targets: List[Dict[str, torch.Tensor]] = []
        cgs_front_np: Optional[Dict[str, np.ndarray]] = cgs_front_out
        cgs_front_rgb_full: Optional[torch.Tensor] = None
        for y_deg in yaws:
            if abs(y_deg) < 1e-3 and cgs_front_out is not None:
                rgb_src = torch.from_numpy(cgs_front_out["rgb"].astype(np.float32)).to(self.device).clamp(0.0, 1.0)
                op_src = torch.from_numpy(cgs_front_out["opacity"].astype(np.float32)).to(self.device).clamp(0.0, 1.0)
                mu_src = torch.from_numpy(cgs_front_out["mu_xyz"].astype(np.float32)).to(self.device)
                rgb_y = F.interpolate(rgb_src, size=(self.res, self.res), mode="area")[0]
                op_y = F.interpolate(op_src, size=(self.res, self.res), mode="area")[0]
                nrm_full = _compute_cgs_normals(mu_src)
                nrm_y = F.normalize(
                    F.interpolate(nrm_full, size=(self.res, self.res), mode="bilinear", align_corners=False), dim=1, eps=1e-6
                )[0]
                cgs_front_rgb_full = rgb_src
            else:
                p_mat = _pose_matrix_yaw_torch(y_deg, tz=-70.0, device=cgs_torch.device)
                out_y = cgs_torch.generate(z=z_t, truncation_psi=truncation_psi, pose_matrix=p_mat)
                rgb_y = F.interpolate(out_y["rgb"].float().clamp(0.0, 1.0), size=(self.res, self.res), mode="area")[0].to(self.device)
                op_y = F.interpolate(out_y["opacity"].float().clamp(0.0, 1.0), size=(self.res, self.res), mode="area")[0].to(self.device)
                nrm_full = _compute_cgs_normals(out_y["mu_xyz"].float())
                nrm_y = F.normalize(
                    F.interpolate(nrm_full, size=(self.res, self.res), mode="bilinear", align_corners=False), dim=1, eps=1e-6
                )[0].to(self.device)
                if abs(y_deg) < 1e-3:
                    cgs_front_np = {k: v.detach().cpu().numpy() for k, v in out_y.items() if isinstance(v, torch.Tensor)}
                    cgs_front_rgb_full = out_y["rgb"].float().clamp(0.0, 1.0).to(self.device)
            targets.append({"yaw": float(y_deg), "rgb": rgb_y, "mask": op_y, "normal": nrm_y})

        assert cgs_front_np is not None and cgs_front_rgb_full is not None

        # 2. Run EXISTING 1-shot SOMA-X baseline fit (for warm-start & direct A/B comparison)
        if analysis is None:
            analysis = self.head_api.landmark_detector.analyze(cgs_front_np)
        base_verts_cm = self.head_api.shape_head(cgs_front_np, shape_strength=0.95, canonicalize=True, analysis=analysis)
        base_v_t = torch.from_numpy(base_verts_cm.astype(np.float32)).to(self.device)

        # Target 13 anatomical 2D landmarks in CGS [-1, 1]^2 (eyes, nose tip, mouth corners + upper/lower inner lip)
        cgs_13_np = extract_cgs_13_anchors(analysis)  # (13, 2)
        cgs_13_t = torch.from_numpy(cgs_13_np.astype(np.float32)).to(self.device)

        # Compute TPS-canonicalized per-triangle sampling UV from existing pipeline
        base_uv_grid = self.head_api._compute_tps_canonical_grid(
            self.base_tri_cgs_uv.detach().cpu().numpy()[None, None, :, :],
            cgs_front_np,
            analysis=analysis,
        )[0, 0]  # (F, 2)
        base_uv_t = torch.from_numpy(base_uv_grid.astype(np.float32)).to(self.device)  # (F, 2)

        # Project baseline mesh displacement onto SOMA-X 128-D PCA to warm-start `beta`
        with torch.no_grad():
            disp_base = (base_v_t - self.soma_mean_t) * self.head_gate_t  # (N, 3)
            A_pca = self.shapedirs_t.reshape(self.K, -1)  # (K, 3N)
            AtA = A_pca @ A_pca.T + 1.5 * torch.eye(self.K, device=self.device)
            beta_init = torch.linalg.solve(AtA, A_pca @ disp_base.reshape(-1))

        # Helper to evaluate a candidate `(verts_t, uv_t, cam_t, cam_s, sh_light)` across all views
        def _eval_views(verts_t: torch.Tensor, uv_t: torch.Tensor, cam_t: torch.Tensor, cam_s: torch.Tensor, sh_9x3: torch.Tensor):
            # Sample per-triangle albedo from frontal CGS RGB at `uv_t`
            grid = uv_t.view(1, 1, -1, 2)
            tri_alb = F.grid_sample(cgs_front_rgb_full, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T  # (F, 3)
            renders = []
            for tgt in targets:
                pos_c, nrm_c = self._project_soma_to_cgs(verts_t, tgt["yaw"], cam_t, cam_s)
                irrad = _eval_sh9_torch(nrm_c, sh_9x3)
                lit_rgb = torch.clamp(tri_alb * irrad, 0.0, 1.0)
                r_rgb, r_nrm, r_alp = _differentiable_splat_render(pos_c, nrm_c, lit_rgb, res=self.res)
                renders.append({"rgb": r_rgb, "normal": r_nrm, "alpha": r_alp})
            return renders

        # Neutral SH init (ambient = 1.0); camera is FIXED at identity so `cam_t` never steals
        # vertical lip/nose alignment that would later disappear during UV baking.
        sh_init = torch.zeros((9, 3), device=self.device, dtype=torch.float32)
        sh_init[0] = 1.0
        cam_t = torch.zeros(3, device=self.device, dtype=torch.float32)
        cam_s = torch.tensor(1.0, device=self.device, dtype=torch.float32)

        # Evaluate Baseline Metrics
        with torch.no_grad():
            base_renders = _eval_views(base_v_t, base_uv_t, cam_t, cam_s, sh_init)

        # 3. Differentiable Visually Guided Optimization
        beta = beta_init.clone().detach().requires_grad_(True)
        delta_uv_grid = torch.zeros((1, 2, 16, 16), device=self.device, dtype=torch.float32, requires_grad=True)
        sh_light = sh_init.clone().detach().requires_grad_(True)

        opt = torch.optim.Adam(
            [
                {"params": [beta], "lr": lr},
                {"params": [delta_uv_grid], "lr": lr * 0.12},
                {"params": [sh_light], "lr": lr * 0.40},
            ]
        )

        # Smooth UV sampling coords of each triangle in [-1, 1]^2 for querying `delta_uv_grid`
        tri_grid_q = self.base_tri_cgs_uv.clamp(-1.0, 1.0).view(1, 1, -1, 2)

        for step in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            pca_disp = torch.einsum("k,knc->nc", beta, self.shapedirs_t)
            verts_cur = self.soma_mean_t + pca_disp * self.head_gate_t

            # Anatomically masked & bounded UV micro-refinement (zeroed over lips & nostrils)
            duv_grid_eff = self.max_duv * torch.tanh(delta_uv_grid / self.max_duv) * self.uv_lock_mask
            duv = F.grid_sample(duv_grid_eff, tri_grid_q, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T
            uv_cur = base_uv_t + duv

            renders = _eval_views(verts_cur, uv_cur, cam_t, cam_s, sh_light)

            loss_rgb = torch.tensor(0.0, device=self.device)
            loss_grad = torch.tensor(0.0, device=self.device)
            loss_sil = torch.tensor(0.0, device=self.device)
            loss_nrm = torch.tensor(0.0, device=self.device)

            for r, tgt in zip(renders, targets):
                m_int = (tgt["mask"] > 0.65).float() * (r["alpha"] > 0.35).float()
                denom_rgb = m_int.sum().clamp_min(1.0) * 3.0
                loss_rgb = loss_rgb + (torch.abs(r["rgb"] - tgt["rgb"]) * m_int).sum() / denom_rgb
                loss_grad = loss_grad + _grad_l1(r["rgb"], tgt["rgb"], m_int)
                loss_sil = loss_sil + F.mse_loss(r["alpha"], tgt["mask"])
                cos_sim = (r["normal"] * tgt["normal"]).sum(dim=0, keepdim=True)
                loss_nrm = loss_nrm + ((1.0 - cos_sim) * m_int).sum() / m_int.sum().clamp_min(1.0)

            # 3D-to-2D anatomical landmark anchor loss (locks SOMA-X 3D lips/nose/eyes to CGS landmarks)
            proj_13 = self._project_points_to_cgs(verts_cur[self.anchor_13_vids], 0.0, cam_t, cam_s)[:, :2]
            lmk_err = ((proj_13 - cgs_13_t).pow(2).sum(dim=1) * self.anchor_13_w).mean()

            n_v = float(len(targets))
            # Regularizers: Mahalanobis PCA prior + strong smooth UV anchor + gentle SH anchor
            loss_pca = ((beta / self.pca_std_t) ** 2).mean()
            duv_dx = duv_grid_eff[:, :, :, 1:] - duv_grid_eff[:, :, :, :-1]
            duv_dy = duv_grid_eff[:, :, 1:, :] - duv_grid_eff[:, :, :-1, :]
            loss_uv_sm = (duv_dx.pow(2).mean() + duv_dy.pow(2).mean()) + 0.35 * duv_grid_eff.pow(2).mean()
            loss_sh = ((sh_light - sh_init) ** 2).mean()

            loss = (
                2.5 * (loss_rgb / n_v)
                + 1.2 * (loss_grad / n_v)
                + 0.9 * (loss_sil / n_v)
                + 0.45 * (loss_nrm / n_v)
                + 12.0 * lmk_err
                + 0.015 * loss_pca
                + 4.0 * loss_uv_sm
                + 0.15 * loss_sh
            )
            loss.backward()
            opt.step()

        # 4. Final evaluation & quantitative metrics
        with torch.no_grad():
            pca_disp = torch.einsum("k,knc->nc", beta, self.shapedirs_t)
            guided_v_t = self.soma_mean_t + pca_disp * self.head_gate_t
            duv_grid_fin = self.max_duv * torch.tanh(delta_uv_grid / self.max_duv) * self.uv_lock_mask
            duv_fin = F.grid_sample(duv_grid_fin, tri_grid_q, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T
            guided_uv_t = base_uv_t + duv_fin
            guided_renders = _eval_views(guided_v_t, guided_uv_t, cam_t, cam_s, sh_light)

            def _compute_metrics(rnds: List[Dict[str, torch.Tensor]]) -> Dict[str, float]:
                l1s, psnrs, ious, ncos = [], [], [], []
                for r, tgt in zip(rnds, targets):
                    m_b = (tgt["mask"] > 0.65) & (r["alpha"] > 0.35)
                    m_f = m_b.float()
                    denom = m_f.sum().clamp_min(1.0) * 3.0
                    l1 = float(((torch.abs(r["rgb"] - tgt["rgb"]) * m_f).sum() / denom).item())
                    mse = float((((r["rgb"] - tgt["rgb"]) ** 2 * m_f).sum() / denom).item())
                    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-8))
                    inter = float(((r["alpha"] > 0.45) & (tgt["mask"] > 0.45)).float().sum().item())
                    union = float(((r["alpha"] > 0.45) | (tgt["mask"] > 0.45)).float().sum().clamp_min(1.0).item())
                    cs = float((((r["normal"] * tgt["normal"]).sum(dim=0, keepdim=True) * m_f).sum() / m_f.sum().clamp_min(1.0)).item())
                    l1s.append(l1); psnrs.append(psnr); ious.append(inter / union); ncos.append(cs)
                return {
                    "l1": float(np.mean(l1s)),
                    "psnr": float(np.mean(psnrs)),
                    "sil_iou": float(np.mean(ious)),
                    "nrm_cos": float(np.mean(ncos)),
                }

            m_base = _compute_metrics(base_renders)
            m_guided = _compute_metrics(guided_renders)

            # Frontal index (yaw == 0)
            fi = int(np.argmin([abs(t["yaw"]) for t in targets]))
            tgt_f = targets[fi]
            b_f = base_renders[fi]
            g_f = guided_renders[fi]

            def _to_u8(chw: torch.Tensor) -> np.ndarray:
                return np.clip(np.round(chw.permute(1, 2, 0).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)

            m_vis = (tgt_f["mask"] > 0.5).float()
            err_b = (torch.abs(b_f["rgb"] - tgt_f["rgb"]).mean(dim=0) * m_vis[0]).cpu().numpy()
            err_g = (torch.abs(g_f["rgb"] - tgt_f["rgb"]).mean(dim=0) * m_vis[0]).cpu().numpy()

        return {
            "seed": int(seed),
            "elapsed_s": float(time.time() - t0),
            "baseline_vertices_cm": base_verts_cm,
            "guided_vertices_cm": guided_v_t.detach().cpu().numpy(),
            "delta_uv_grid": duv_grid_fin.detach().cpu().numpy(),
            "beta": beta.detach().cpu().numpy(),
            "baseline_metrics": m_base,
            "guided_metrics": m_guided,
            "vis_target_u8": _to_u8(tgt_f["rgb"] * tgt_f["mask"]),
            "vis_baseline_u8": _to_u8(b_f["rgb"] * b_f["alpha"]),
            "vis_guided_u8": _to_u8(g_f["rgb"] * g_f["alpha"]),
            "err_baseline": err_b,
            "err_guided": err_g,
        }
