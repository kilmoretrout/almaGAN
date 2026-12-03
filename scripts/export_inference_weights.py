#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export lean, inference-only AlmaGAN weights (stripping discriminators and
optimizer states) for public release on Hugging Face Hub, plus SHA256SUMS.txt.

Reduces:
  - `cgs_checkpoint_pose_expr.pt` (~551 MB) -> `cgs_generator_pose_expr_512.pt` (~90 MB in fp16 / ~180 MB in fp32)
  - `cgs_sr_head_1024.pt`         (~107 MB) -> `cgs_sr_head_1024_infer.pt` (~18 MB in fp16 / ~36 MB in fp32)

Usage:
    python scripts/export_inference_weights.py \
        --in_dir almaGAN/cgs_output \
        --out_dir almaGAN/cgs_output/release_weights \
        --fp16
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Dict

import torch


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cast_sd(sd: Dict[str, torch.Tensor], fp16: bool) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu()
            if fp16 and t.is_floating_point():
                t = t.half()
            out[k] = t
        else:
            out[k] = v
    return out


def export_cgs_generator(src: Path, dst: Path, fp16: bool) -> Path:
    ck = torch.load(str(src), map_location="cpu", weights_only=False)
    sd_raw = ck.get("G_ema") or ck.get("G") or ck.get("state_dict")
    if sd_raw is None:
        raise KeyError(f"Could not find G_ema/G state_dict in {src}")

    lean = {
        "G_ema": _cast_sd(sd_raw, fp16=fp16),
        "epoch": int(ck.get("epoch", 0)),
        "tex_res": int(ck.get("tex_res", 512)),
        "pose_cond": bool(ck.get("pose_cond", False)),
        "expr_cond": bool(ck.get("expr_cond", False)),
        "dtype": "fp16" if fp16 else "fp32",
        "license": "AlmaGAN OpenRAIL-M (No Surveillance / No Facial Recognition)",
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(lean, str(dst))
    mb_in = src.stat().st_size / (1024 * 1024)
    mb_out = dst.stat().st_size / (1024 * 1024)
    print(f"[Export] CGS Generator: {src.name} ({mb_in:.1f} MB) -> {dst.name} ({mb_out:.1f} MB)")
    return dst


def export_sr_head(src: Path, dst: Path, fp16: bool) -> Path:
    ck = torch.load(str(src), map_location="cpu", weights_only=False)
    sd_raw = ck.get("sr_ema_state_dict") or ck.get("sr_state_dict")
    if sd_raw is None:
        raise KeyError(f"Could not find sr_ema_state_dict in {src}")

    lean = {
        "arch": ck.get("arch", "cgs_adain_sr_head"),
        "w_dim": int(ck.get("w_dim", 512)),
        "base_ch": int(ck.get("base_ch", 64)),
        "target_res": int(ck.get("target_res", 1024)),
        "epoch": int(ck.get("epoch", 0)),
        "sr_ema_state_dict": _cast_sd(sd_raw, fp16=fp16),
        "dtype": "fp16" if fp16 else "fp32",
        "license": "AlmaGAN OpenRAIL-M (No Surveillance / No Facial Recognition)",
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(lean, str(dst))
    mb_in = src.stat().st_size / (1024 * 1024)
    mb_out = dst.stat().st_size / (1024 * 1024)
    print(f"[Export] AdaIN SR Head: {src.name} ({mb_in:.1f} MB) -> {dst.name} ({mb_out:.1f} MB)")
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Strip discriminators/optimizers into lean release weights.")
    parser.add_argument("--in_dir", type=str, default="cgs_output", help="Directory containing training checkpoints.")
    parser.add_argument("--out_dir", type=str, default="cgs_output/release_weights", help="Output release folder.")
    parser.add_argument("--fp16", action="store_true", help="Cast floating-point weights to fp16 (~2x smaller).")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported = []

    cgs_src = in_dir / "cgs_checkpoint_pose_expr.pt"
    if cgs_src.is_file():
        exported.append(export_cgs_generator(cgs_src, out_dir / "cgs_checkpoint_pose_expr.pt", fp16=args.fp16))

    for res in (1024, 2048):
        sr_src = in_dir / f"cgs_sr_head_{res}.pt"
        if sr_src.is_file():
            exported.append(export_sr_head(sr_src, out_dir / f"cgs_sr_head_{res}.pt", fp16=args.fp16))

    if not exported:
        print(f"[Export] No checkpoints found in {in_dir}")
        return

    sums_path = out_dir / "SHA256SUMS.txt"
    with open(sums_path, "w", encoding="utf-8") as f:
        for p in exported:
            f.write(f"{_sha256(p)}  {p.name}\n")
    print(f"[Export] Wrote checksums -> {sums_path}")


if __name__ == "__main__":
    main()
