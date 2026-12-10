#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-command asset & weight downloader for AlmaGAN:
  1. Google MediaPipe `face_landmarker.task` (Apache 2.0, ~3.6 MB)
  2. NVIDIA SOMA-X `SOMA_neutral.npz` from `nvidia/SOMA-X` on Hugging Face (Apache 2.0, ~26 MB)
  3. Optional AlmaGAN pretrained weights from a Hugging Face Hub repo (`--hf_repo`)

Usage:
    python scripts/download_assets.py
    python scripts/download_assets.py --hf_repo kilmoretrout/almaGAN-weights
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
MEDIAPIPE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def download_mediapipe(dest: Path) -> None:
    if dest.is_file():
        print(f"[Assets] MediaPipe already present: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Assets] Downloading MediaPipe face_landmarker.task -> {dest} ...")
    urllib.request.urlretrieve(MEDIAPIPE_URL, str(dest))
    print(f"[Assets] Saved {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")


def download_soma_neutral(dest: Path) -> None:
    if dest.is_file():
        print(f"[Assets] SOMA_neutral.npz already present: {dest}")
        return
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "[Assets] Install `huggingface_hub` (`pip install huggingface_hub`) to auto-download "
            "SOMA_neutral.npz from nvidia/SOMA-X, or place it manually at:",
            dest,
        )
        return
    print("[Assets] Downloading SOMA_neutral.npz from nvidia/SOMA-X (Apache 2.0)...")
    cached = hf_hub_download(repo_id="nvidia/SOMA-X", filename="assets/SOMA_neutral.npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached, dest)
    print(f"[Assets] Saved {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")


def download_almagan_weights(hf_repo: str, out_dir: Path) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise RuntimeError("Install `huggingface_hub` (`pip install huggingface_hub`) to download weights.") from e

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("cgs_checkpoint_pose_expr.pt", "cgs_sr_head_1024.pt"):
        dest = out_dir / fname
        if dest.is_file():
            print(f"[Assets] Weight already present: {dest}")
            continue
        print(f"[Assets] Downloading {fname} from {hf_repo} ...")
        try:
            cached = hf_hub_download(repo_id=hf_repo, filename=fname)
            shutil.copy2(cached, dest)
            print(f"[Assets] Saved {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
        except Exception as exc:
            print(f"[Assets][WARN] Could not download {fname} from {hf_repo}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MediaPipe, SOMA-X, and AlmaGAN weights.")
    parser.add_argument("--hf_repo", type=str, default="", help="Hugging Face repo ID for AlmaGAN weights.")
    parser.add_argument("--skip_soma", action="store_true", help="Skip SOMA_neutral.npz download.")
    parser.add_argument("--skip_mediapipe", action="store_true", help="Skip MediaPipe face_landmarker.task download.")
    args = parser.parse_args()

    if not args.skip_mediapipe:
        download_mediapipe(_REPO_ROOT / "face_landmarker.task")
    if not args.skip_soma:
        download_soma_neutral(_REPO_ROOT / "SOMA_neutral.npz")
    if args.hf_repo:
        download_almagan_weights(args.hf_repo, _REPO_ROOT / "cgs_output")


if __name__ == "__main__":
    main()
