#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Path A + Path C: Triangle-Bound Relightable PBR 2D Gaussian Surfels on SOMA-X.

Binds ~48k oriented 2D PBR Gaussian surfels directly to SOMA-X facial triangles
via barycentric coordinates + local tangent-space offsets (`Path A`), carrying
de-lit PBR material parameters (`albedo`, 3-scale RNM `local_normal`, `roughness`,
`specular`, `opacity`) with zero baked SH lighting (`Path C`).

Deforms automatically in O(N) with SOMA-X's skeleton, Anny body phenotypes, and
facial animation, and exports to a compact SPIR-V / Vulkan SSBO-ready `.npz`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Set, Tuple, Union

import numpy as np


@dataclass
class TriangleBoundPBRSurfels:
    """SPIR-V / Vulkan SSBO-ready container for SOMA-X triangle-bound PBR Gaussian surfels."""

    tri_ids: np.ndarray        # (N,) uint32 parent SOMA triangle index
    bary: np.ndarray           # (N, 3) float32 barycentric coordinates
    local_offset: np.ndarray   # (N, 3) float32 local (T, B, N) offset in meters
    scales: np.ndarray         # (N, 2) float32 (scale_u, scale_v) disk radii in meters
    albedo: np.ndarray         # (N, 3) float32 sRGB albedo in [0, 1]
    local_normal: np.ndarray   # (N, 3) float32 unit tangent-space normal
    roughness: np.ndarray      # (N,) float32 in [0.15, 0.95]
    specular: np.ndarray       # (N,) float32 in [0.002, 0.045]
    opacity: np.ndarray        # (N,) float32 in [0, 1]
    ref_areas: np.ndarray      # (F,) float32 rest triangle areas (m^2) for stretch scaling


def _bilinear_sample_hwc(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear sampling of `(H, W, C)` or `(H, W)` float32 image at UV in [0, 1]."""
    was_2d = img.ndim == 2
    arr = img[:, :, None] if was_2d else img
    H, W, _ = arr.shape
    fx = np.clip(u, 0.0, 1.0) * float(W - 1)
    # UDIM tile-0 convention: v=0 bottom, v=1 top -> image row 0 is top
    fy = np.clip(1.0 - v, 0.0, 1.0) * float(H - 1)
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    wx = (fx - x0)[:, None].astype(np.float32)
    wy = (fy - y0)[:, None].astype(np.float32)
    out = (
        arr[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + arr[y0, x1] * wx * (1.0 - wy)
        + arr[y1, x0] * (1.0 - wx) * wy
        + arr[y1, x1] * wx * wy
    )
    return out[:, 0] if was_2d else out


def compute_triangle_frames_m(
    verts_m: np.ndarray,
    triangles: np.ndarray,
    uv_coords: np.ndarray,
    tri_uv_indices: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes per-triangle orthonormal tangent frames `(T, B, N)` and areas `(F,)`
    aligned to UV coordinates for exact tangent-space normal & offset evaluation.
    """
    v0 = verts_m[triangles[:, 0]]
    v1 = verts_m[triangles[:, 1]]
    v2 = verts_m[triangles[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    n_raw = np.cross(e1, e2)
    n_len = np.linalg.norm(n_raw, axis=1, keepdims=True)
    areas = (0.5 * n_len[:, 0]).astype(np.float32)
    N = n_raw / np.maximum(n_len, 1e-10)

    uv0 = uv_coords[tri_uv_indices[:, 0]]
    uv1 = uv_coords[tri_uv_indices[:, 1]]
    uv2 = uv_coords[tri_uv_indices[:, 2]]
    du1 = (uv1[:, 0] - uv0[:, 0])[:, None]
    dv1 = (uv1[:, 1] - uv0[:, 1])[:, None]
    du2 = (uv2[:, 0] - uv0[:, 0])[:, None]
    dv2 = (uv2[:, 1] - uv0[:, 1])[:, None]
    det = du1 * dv2 - du2 * dv1
    inv_det = np.where(np.abs(det) > 1e-10, 1.0 / np.where(np.abs(det) > 1e-10, det, 1.0), 0.0)

    T_raw = (e1 * dv2 - e2 * dv1) * inv_det
    # Gram-Schmidt orthogonalize T against N, falling back to e1 if degenerate UV
    T_ortho = T_raw - N * np.sum(T_raw * N, axis=1, keepdims=True)
    t_len = np.linalg.norm(T_ortho, axis=1, keepdims=True)
    e1_ortho = e1 - N * np.sum(e1 * N, axis=1, keepdims=True)
    e1_ortho /= np.maximum(np.linalg.norm(e1_ortho, axis=1, keepdims=True), 1e-10)
    T = np.where(t_len > 1e-8, T_ortho / np.maximum(t_len, 1e-10), e1_ortho)
    B = np.cross(N, T)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-10)
    return T.astype(np.float32), B.astype(np.float32), N.astype(np.float32), areas


def compute_smooth_vertex_frames_m(
    verts_m: np.ndarray,
    triangles: np.ndarray,
    uv_coords: np.ndarray,
    tri_uv_indices: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes smooth area-weighted per-vertex normals `N_v (V, 3)`, smooth UV-aligned
    per-vertex tangents `T_v (V, 3)`, and per-triangle areas `(F,)`.
    Eliminates flat polygon faceting across SOMA-X triangles in Gaussian surfel lighting.
    """
    T_f, _, N_f, areas = compute_triangle_frames_m(verts_m, triangles, uv_coords, tri_uv_indices)
    V = len(verts_m)
    N_v = np.zeros((V, 3), dtype=np.float32)
    T_v = np.zeros((V, 3), dtype=np.float32)
    w_a = areas[:, None]
    for k in range(3):
        np.add.at(N_v, triangles[:, k], N_f * w_a)
        np.add.at(T_v, triangles[:, k], T_f * w_a)
    N_v /= np.maximum(np.linalg.norm(N_v, axis=1, keepdims=True), 1e-8)
    # Gram-Schmidt orthogonalize smooth vertex tangent against smooth vertex normal
    T_v = T_v - N_v * np.sum(T_v * N_v, axis=1, keepdims=True)
    t_len = np.linalg.norm(T_v, axis=1, keepdims=True)
    fallback = np.where(np.abs(N_v[:, 0:1]) < 0.8, np.array([[1.0, 0.0, 0.0]], np.float32), np.array([[0.0, 1.0, 0.0]], np.float32))
    fallback = fallback - N_v * np.sum(fallback * N_v, axis=1, keepdims=True)
    fallback /= np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-8)
    T_v = np.where(t_len > 1e-6, T_v / np.maximum(t_len, 1e-8), fallback)
    return T_v.astype(np.float32), N_v.astype(np.float32), areas


def extract_soma_pbr_surfels(
    rest_verts_m: np.ndarray,
    triangles: np.ndarray,
    uv_coords: np.ndarray,
    tri_uv_indices: np.ndarray,
    albedo_u8: np.ndarray,
    normal_u8: np.ndarray,
    roughness_u8: np.ndarray,
    specular_u8: np.ndarray,
    uv_blend_mask_u8: np.ndarray,
    exclude_verts: Optional[Set[int]] = None,
    num_surfels: int = 48000,
    seed: int = 42,
) -> TriangleBoundPBRSurfels:
    """
    Samples `num_surfels` importance-weighted 2D PBR Gaussian surfels across SOMA-X's
    facial triangles using deterministic proportional counts + R2 low-discrepancy
    quasi-random barycentric placement (eliminating random clumping and pinholes).
    """
    verts = rest_verts_m.astype(np.float32)
    _, _, _, ref_areas = compute_triangle_frames_m(verts, triangles, uv_coords, tri_uv_indices)

    # Identify visible UDIM-0 head triangles (excluding eye/mouth cavities)
    t_uv = uv_coords[tri_uv_indices]  # (F, 3, 2)
    in_tile0 = (
        (t_uv[:, :, 0].min(axis=1) >= 0.0)
        & (t_uv[:, :, 0].max(axis=1) <= 1.0)
        & (t_uv[:, :, 1].min(axis=1) >= 0.0)
        & (t_uv[:, :, 1].max(axis=1) <= 1.0)
    )
    if exclude_verts:
        excl_arr = np.isin(triangles, list(exclude_verts)).any(axis=1)
        in_tile0 = in_tile0 & (~excl_arr)

    tri_centers_uv = t_uv.mean(axis=1)  # (F, 2)
    mask_f = uv_blend_mask_u8.astype(np.float32) / 255.0
    tri_blend = _bilinear_sample_hwc(mask_f, tri_centers_uv[:, 0], tri_centers_uv[:, 1])
    tri_centers_3d = verts[triangles].mean(axis=1)  # (F, 3)

    # Keep triangles inside the active facial blend domain
    active_f = in_tile0 & (tri_blend > 0.04) & (ref_areas > 1e-10)
    active_ids = np.where(active_f)[0]
    if len(active_ids) == 0:
        raise RuntimeError("No active facial triangles found for Gaussian surfel extraction.")

    # Importance weighting: 2.5x higher density in central facial features (eyes, brows, nose, lips)
    c_act = tri_centers_3d[active_ids]
    y_eye_ref = float(np.percentile(c_act[:, 1], 55))
    feat_dist2 = (c_act[:, 0] / 0.055) ** 2 + ((c_act[:, 1] - y_eye_ref) / 0.060) ** 2
    feat_boost = 1.0 + 1.8 * np.exp(-0.5 * feat_dist2)
    weights = ref_areas[active_ids] * feat_boost * np.clip(tri_blend[active_ids] * 1.4, 0.20, 1.0)
    probs = weights / max(float(weights.sum()), 1e-12)

    # Deterministic proportional allocation per triangle (zero starved/clumped triangles)
    exact_counts = probs * float(num_surfels)
    base_counts = np.floor(exact_counts).astype(np.int32)
    rem = int(num_surfels) - int(base_counts.sum())
    if rem > 0:
        frac = exact_counts - base_counts
        top_idx = np.argpartition(-frac, rem - 1)[:rem]
        base_counts[top_idx] += 1
    tri_ids = np.repeat(active_ids, base_counts).astype(np.uint32)
    N_actual = len(tri_ids)

    # Low-discrepancy 2D R2 quasi-random barycentric coordinates inside each triangle
    # (golden-ratio plastic constant g = 1.32471795724 -> uniform blue-noise-like spacing!)
    rng = np.random.default_rng(seed)
    local_rank = np.concatenate([np.arange(c, dtype=np.float32) for c in base_counts if c > 0])
    # Per-triangle random phase shift so neighboring triangles never align in a visible lattice
    tri_phase_u = rng.random(len(active_ids), dtype=np.float32)
    tri_phase_v = rng.random(len(active_ids), dtype=np.float32)
    ph_u = np.repeat(tri_phase_u, base_counts)
    ph_v = np.repeat(tri_phase_v, base_counts)
    u_q = np.mod(ph_u + local_rank * 0.7548776662, 1.0).astype(np.float32)
    v_q = np.mod(ph_v + local_rank * 0.5698402910, 1.0).astype(np.float32)
    # Fold square [0, 1]^2 uniformly into triangle (u + v <= 1)
    fold = (u_q + v_q) > 1.0
    b1 = np.where(fold, 1.0 - u_q, u_q)
    b2 = np.where(fold, 1.0 - v_q, v_q)
    b0 = 1.0 - b1 - b2
    bary = np.stack([b0, b1, b2], axis=1).astype(np.float32)

    # Interpolate exact UV coordinate for every surfel
    uv_tri = uv_coords[tri_uv_indices[tri_ids]]  # (N, 3, 2)
    uv_s = (
        uv_tri[:, 0, :] * b0[:, None]
        + uv_tri[:, 1, :] * b1[:, None]
        + uv_tri[:, 2, :] * b2[:, None]
    ).astype(np.float32)

    alb_f = albedo_u8.astype(np.float32) / 255.0
    nrm_f = (normal_u8.astype(np.float32) / 255.0) * 2.0 - 1.0
    rgh_f = roughness_u8.astype(np.float32) / 255.0
    spc_f = (specular_u8.astype(np.float32) / 255.0) * 0.042

    albedo = np.clip(_bilinear_sample_hwc(alb_f, uv_s[:, 0], uv_s[:, 1]), 0.0, 1.0).astype(np.float32)
    local_normal = _bilinear_sample_hwc(nrm_f, uv_s[:, 0], uv_s[:, 1]).astype(np.float32)
    local_normal /= np.maximum(np.linalg.norm(local_normal, axis=1, keepdims=True), 1e-6)
    roughness = np.clip(_bilinear_sample_hwc(rgh_f, uv_s[:, 0], uv_s[:, 1]), 0.16, 0.92).astype(np.float32)
    specular = np.clip(_bilinear_sample_hwc(spc_f, uv_s[:, 0], uv_s[:, 1]), 0.002, 0.042).astype(np.float32)
    blend_s = np.clip(_bilinear_sample_hwc(mask_f, uv_s[:, 0], uv_s[:, 1]), 0.0, 1.0).astype(np.float32)

    # Wider smooth-overlap surfel radius (1.78x spacing) + softer per-splat opacity (0.58)
    # so 5-8 neighboring surfels fuse smoothly into continuous velvet skin with zero blotches
    counts_per_tri = np.bincount(tri_ids, minlength=len(triangles)).astype(np.float32)
    area_per_splat = ref_areas[tri_ids] / np.maximum(counts_per_tri[tri_ids], 1.0)
    sigma_m = np.clip(np.sqrt(area_per_splat / np.pi) * 1.78, 0.00065, 0.0025).astype(np.float32)
    scales = np.stack([sigma_m, sigma_m], axis=1).astype(np.float32)

    # Subtle volumetric relief lift: base +0.10 mm + extra +0.42 mm on fine dark lash/brow hairs
    lum = 0.299 * albedo[:, 0] + 0.587 * albedo[:, 1] + 0.114 * albedo[:, 2]
    med_lum = float(np.median(lum[blend_s > 0.5])) if (blend_s > 0.5).any() else 0.5
    hair_wisp = np.clip((med_lum * 0.72 - lum) / max(med_lum * 0.45, 0.10), 0.0, 1.0) * blend_s
    local_offset = np.zeros((N_actual, 3), dtype=np.float32)
    local_offset[:, 2] = (0.00010 + 0.00042 * hair_wisp).astype(np.float32)

    # Smooth feathered opacity (0 at forehead/temple/jawline -> 0.58 in facial core for velvety multi-splat blend)
    opacity = np.clip(np.power(blend_s, 1.25) * 0.58, 0.0, 0.65).astype(np.float32)

    return TriangleBoundPBRSurfels(
        tri_ids=tri_ids,
        bary=bary,
        local_offset=local_offset,
        scales=scales,
        albedo=albedo,
        local_normal=local_normal,
        roughness=roughness,
        specular=specular,
        opacity=opacity,
        ref_areas=ref_areas.astype(np.float32),
    )


def evaluate_surfels_world(
    surfels: TriangleBoundPBRSurfels,
    posed_verts_m: np.ndarray,
    triangles: np.ndarray,
    uv_coords: np.ndarray,
    tri_uv_indices: np.ndarray,
    phong_alpha: float = 0.65,
) -> Dict[str, np.ndarray]:
    """
    Vectorized O(N) curved Phong-tessellated deformation with smooth barycentrically
    interpolated vertex frames `(T_smooth, B_smooth, N_smooth)` — eliminates flat SOMA-X
    polygon facets and planar creases in both OpenGL 3.3 and SPIR-V compute shaders.
    """
    verts = posed_verts_m.astype(np.float32)
    T_v, N_v, cur_areas = compute_smooth_vertex_frames_m(verts, triangles, uv_coords, tri_uv_indices)

    tid = surfels.tri_ids
    t_idx = triangles[tid]  # (N, 3)
    v0 = verts[t_idx[:, 0]]
    v1 = verts[t_idx[:, 1]]
    v2 = verts[t_idx[:, 2]]
    b0 = surfels.bary[:, 0:1]
    b1 = surfels.bary[:, 1:2]
    b2 = surfels.bary[:, 2:3]

    # Smooth interpolated vertex normals & tangents (eliminates flat polygon shading facets!)
    nv0 = N_v[t_idx[:, 0]]
    nv1 = N_v[t_idx[:, 1]]
    nv2 = N_v[t_idx[:, 2]]
    N = b0 * nv0 + b1 * nv1 + b2 * nv2
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6)

    T = b0 * T_v[t_idx[:, 0]] + b1 * T_v[t_idx[:, 1]] + b2 * T_v[t_idx[:, 2]]
    T = T - N * np.sum(T * N, axis=1, keepdims=True)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-6)
    B = np.cross(N, T)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-6)

    # Curved Phong Tessellation (Boubekeur & Alexa): smoothly curves surfels over SOMA-X triangles
    p_flat = b0 * v0 + b1 * v1 + b2 * v2
    if phong_alpha > 0.0:
        p0 = p_flat - np.sum((p_flat - v0) * nv0, axis=1, keepdims=True) * nv0
        p1 = p_flat - np.sum((p_flat - v1) * nv1, axis=1, keepdims=True) * nv1
        p2 = p_flat - np.sum((p_flat - v2) * nv2, axis=1, keepdims=True) * nv2
        base_pos = (1.0 - float(phong_alpha)) * p_flat + float(phong_alpha) * (b0 * p0 + b1 * p1 + b2 * p2)
    else:
        base_pos = p_flat

    stretch = np.sqrt(np.clip(cur_areas[tid] / np.maximum(surfels.ref_areas[tid], 1e-10), 0.25, 4.0))[:, None]

    off = surfels.local_offset * stretch
    pos_w = base_pos + T * off[:, 0:1] + B * off[:, 1:2] + N * off[:, 2:3]

    # Tangent-space 3-scale RNM normal transformed via smooth (T, B, N) frame
    ln = surfels.local_normal
    n_w = T * ln[:, 0:1] + B * ln[:, 1:2] + N * ln[:, 2:3]
    n_w /= np.maximum(np.linalg.norm(n_w, axis=1, keepdims=True), 1e-6)

    # Orient disk axes tangent to smooth curved surface `N` (so overlapping disks stay coplanar & seamless!)
    su = (surfels.scales[:, 0:1] * stretch).astype(np.float32)
    sv = (surfels.scales[:, 1:2] * stretch).astype(np.float32)

    return {
        "pos": pos_w.astype(np.float32),
        "axis_u": (T * su).astype(np.float32),
        "axis_v": (B * sv).astype(np.float32),
        "normal": n_w.astype(np.float32),
        "albedo": surfels.albedo,
        "roughness": surfels.roughness,
        "specular": surfels.specular,
        "opacity": surfels.opacity,
    }


def save_surfels_npz(path: Union[str, Path], surfels: TriangleBoundPBRSurfels) -> Path:
    """Saves triangle-bound PBR surfels to a compact SPIR-V SSBO-ready `.npz` (~3.5 MB for 48k splats)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(p),
        tri_ids=surfels.tri_ids.astype(np.uint32),
        bary=surfels.bary.astype(np.float16),
        local_offset=surfels.local_offset.astype(np.float16),
        scales=surfels.scales.astype(np.float16),
        albedo=np.clip(np.round(surfels.albedo * 255.0), 0, 255).astype(np.uint8),
        local_normal=surfels.local_normal.astype(np.float16),
        roughness=np.clip(np.round(surfels.roughness * 255.0), 0, 255).astype(np.uint8),
        specular=np.clip(np.round((surfels.specular / 0.042) * 255.0), 0, 255).astype(np.uint8),
        opacity=np.clip(np.round(surfels.opacity * 255.0), 0, 255).astype(np.uint8),
        ref_areas=surfels.ref_areas.astype(np.float32),
    )
    return p


def load_surfels_npz(path: Union[str, Path]) -> TriangleBoundPBRSurfels:
    d = np.load(str(path))
    return TriangleBoundPBRSurfels(
        tri_ids=d["tri_ids"].astype(np.uint32),
        bary=d["bary"].astype(np.float32),
        local_offset=d["local_offset"].astype(np.float32),
        scales=d["scales"].astype(np.float32),
        albedo=d["albedo"].astype(np.float32) / 255.0,
        local_normal=d["local_normal"].astype(np.float32),
        roughness=d["roughness"].astype(np.float32) / 255.0,
        specular=(d["specular"].astype(np.float32) / 255.0) * 0.042,
        opacity=d["opacity"].astype(np.float32) / 255.0,
        ref_areas=d["ref_areas"].astype(np.float32),
    )
