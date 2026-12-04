#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-time offline calibration script for CGS-GAN's 512-D `w`-space pose & mouth-closure
neutralizer (`cgs_output/soma_cgs_w_neutralizer.npz`).

Samples random CGS-GAN faces, measures `[yaw, pitch, roll, mouth_open]` via
MediaPipe FaceMesh (or geometric fallback), fits orthonormal Ridge regression directions
in `w` space, and saves `soma_cgs_w_neutralizer.npz` for instant inference-time
frontalization & mouth-closure in both `almaGAN` and `character_creator`.

Usage:
    python3 calibrate_w_directions.py --num-samples 300
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
CHAR_DIR = HERE.parent / "character_creator"
for p in (str(HERE), str(CHAR_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from face_alignment_and_neutralizer import DenseFaceLandmarkDetector, WLatentNeutralizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate CGS-GAN w-space pose & mouth neutralizer")
    parser.add_argument("--checkpoint", type=str, default=str(HERE / "cgs_output" / "cgs_checkpoint.pt"))
    parser.add_argument("--out", type=str, default=str(HERE / "cgs_output" / "soma_cgs_w_neutralizer.npz"))
    parser.add_argument("--num-samples", type=int, default=240)
    parser.add_argument("--psi", type=float, default=0.75)
    parser.add_argument("--ridge", type=float, default=12.0)
    args = parser.parse_args()

    detector = DenseFaceLandmarkDetector()
    print(f"[Calibrate] Landmark backend: {'MediaPipe FaceMesh (468-pt)' if detector.has_mediapipe else 'Geometric fallback'}")

    try:
        from cgs_inference import CGSFaceModel
        model = CGSFaceModel(checkpoint_path=args.checkpoint)
        w_avg = model.G.w_avg.detach().cpu().numpy()
        print(f"[Calibrate] Loaded PyTorch CGSFaceModel on {model.device} (w_dim={model.w_dim})")
        sample_fn = lambda s: model.generate(seed=s, truncation_psi=args.psi)
    except Exception as exc:
        print(f"[Calibrate] PyTorch unavailable ({exc}); using pure-NumPy CGSFaceModel...")
        from cgs_head_module import NumpyCGSFaceModel
        model_np = NumpyCGSFaceModel(checkpoint_path=args.checkpoint)
        w_avg = model_np.sd["w_avg"]
        sample_fn = lambda s: model_np.generate(seed=s, truncation_psi=args.psi)

    t0 = time.time()
    print(f"[Calibrate] Sampling {args.num_samples} CGS-GAN faces (psi={args.psi})...")
    neutralizer = WLatentNeutralizer.calibrate(
        sample_fn=sample_fn,
        detector=detector,
        w_avg=w_avg,
        num_samples=args.num_samples,
        ridge_lambda=args.ridge,
    )
    out_p = neutralizer.save(args.out)
    print(f"[Calibrate] Saved {out_p} in {time.time() - t0:.2f}s (target_projs={neutralizer.target_projs.round(3)})")


if __name__ == "__main__":
    main()
