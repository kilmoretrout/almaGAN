#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-command CLI to generate a 3D CGS-GAN + AdaIN SR identity and bake it onto
the SOMA-X head mesh with 2K PBR textures and aligned CC0 MakeHuman eyeballs.

Outputs in `--out_dir`:
  - `soma_head.obj`      (shaped SOMA-X mesh in meters with UVs)
  - `eyeballs.obj`       (dynamically fitted MakeHuman left & right eyeballs)
  - `albedo_2k.png`      (2048x2048 de-lit, outward-bled facial + head albedo)
  - `normal_2k.png`      (2048x2048 3-scale RNM tangent-space normal map)
  - `roughness_2k.png`   (2048x2048 anatomical roughness map)
  - `specular_2k.png`    (2048x2048 anatomical specular map)
  - `metadata.json`      (seed, psi, skin tone, active SR backend)

Usage:
    python scripts/bake_soma_head.py --seed 42 --out_dir ./outputs/head_42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from almagan.soma_baker import MakeHumanEyesModel, UnifiedSOMAHeadAPI  # noqa: E402


def _write_obj(path: Path, verts_m: np.ndarray, triangles: np.ndarray, uvs: np.ndarray, tri_uv_idx: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Exported by AlmaGAN SOMA-X 2K PBR Baker\n")
        for v in verts_m:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for vt in uvs:
            f.write(f"vt {vt[0]:.6f} {vt[1]:.6f}\n")
        for t, tu in zip(triangles, tri_uv_idx):
            f.write(
                f"f {int(t[0]) + 1}/{int(tu[0]) + 1} "
                f"{int(t[1]) + 1}/{int(tu[1]) + 1} "
                f"{int(t[2]) + 1}/{int(tu[2]) + 1}\n"
            )


def _write_eyeballs_obj(path: Path, corner_pos: np.ndarray, corner_uv: np.ndarray) -> None:
    n_tris = len(corner_pos) // 3
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Aligned MakeHuman Eyeballs (CC0)\n")
        for v in corner_pos:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for vt in corner_uv:
            f.write(f"vt {vt[0]:.6f} {vt[1]:.6f}\n")
        for ti in range(n_tris):
            i0 = ti * 3 + 1
            f.write(f"f {i0}/{i0} {i0 + 1}/{i0 + 1} {i0 + 2}/{i0 + 2}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake CGS-GAN + AdaIN SR identity onto SOMA-X 2K PBR head.")
    parser.add_argument("--seed", type=int, default=42, help="Random identity seed.")
    parser.add_argument("--psi", type=float, default=0.70, help="CGS-GAN truncation psi.")
    parser.add_argument("--shape_strength", type=float, default=0.95, help="3D head shaping strength.")
    parser.add_argument("--tex_res", type=int, default=2048, choices=[512, 1024, 2048], help="Output UV texture resolution.")
    parser.add_argument("--cgs_ckpt", type=str, default=str(_REPO_ROOT / "cgs_output" / "cgs_checkpoint_pose_expr.pt"))
    parser.add_argument("--soma_npz", type=str, default=str(_REPO_ROOT / "SOMA_neutral.npz"))
    parser.add_argument("--out_dir", type=str, default=str(_REPO_ROOT / "outputs" / "head_42"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    api = UnifiedSOMAHeadAPI(
        soma_npz_path=args.soma_npz,
        cgs_ckpt_path=args.cgs_ckpt,
        reg_cache_path=str(_REPO_ROOT / "cgs_output" / "soma_cgs_registration.npz"),
        tex_res=args.tex_res,
    )
    print(f"[Bake] Active SR backend: {api.face_sr.backend} (weights={api.face_sr.model_path})")

    res = api.generate_head(
        seed=args.seed,
        truncation_psi=args.psi,
        shape_strength=args.shape_strength,
        canonicalize=True,
        use_superres=True,
    )

    verts_m = (res["vertices_cm"] * 0.01).astype(np.float32)
    _write_obj(out_dir / "soma_head.obj", verts_m, api.triangles, api.uv_coords, api.tri_uv_indices)

    eye_obj = _REPO_ROOT / "assets" / "makehuman_eyes" / "low-poly.obj"
    eye_tex = _REPO_ROOT / "assets" / "makehuman_eyes" / "brown_eye.png"
    if eye_obj.is_file() and eye_tex.is_file():
        eyes = MakeHumanEyesModel(eye_obj, eye_tex)
        e_pos, _, e_uv = eyes.get_aligned_eyeballs(verts_m, api.left_eye_bag_indices, api.right_eye_bag_indices)
        _write_eyeballs_obj(out_dir / "eyeballs.obj", e_pos, e_uv)

    Image.fromarray(res["albedo_u8"], mode="RGB").save(out_dir / f"albedo_{args.tex_res}.png")
    Image.fromarray(res["normal_u8"], mode="RGB").save(out_dir / f"normal_{args.tex_res}.png")
    Image.fromarray(res["roughness_u8"], mode="L").save(out_dir / f"roughness_{args.tex_res}.png")
    Image.fromarray(res["specular_u8"], mode="L").save(out_dir / f"specular_{args.tex_res}.png")

    meta = {
        "seed": int(res["used_seed"]),
        "requested_seed": int(args.seed),
        "truncation_psi": float(args.psi),
        "shape_strength": float(args.shape_strength),
        "tex_res": int(args.tex_res),
        "sr_backend": str(api.face_sr.backend),
        "mean_skin_rgb": [float(x) for x in res["mean_skin_rgb"]],
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[Bake] Saved shaped SOMA-X head + {args.tex_res}px PBR maps -> {out_dir}")


if __name__ == "__main__":
    main()
