#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fast CPU smoke tests for the standalone AlmaGAN release package.

Run with:
    CUDA_VISIBLE_DEVICES="" python tests/test_smoke.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_cgs_generator_and_sr_head() -> None:
    from almagan.inference import CGSGenerator
    from almagan.superres import FaceSuperResolver
    from training.train_sr_head import CGSAdaINSRHead

    g = CGSGenerator(z_dim=128, w_dim=512, img_res=64, base_ch=32, map_depth=4).eval()
    z = torch.zeros(1, 128)
    out = g(z, truncation_psi=0.7, noise_mode="const")
    assert out["rgb"].shape == (1, 3, 64, 64), out["rgb"].shape
    assert out["mu_xyz"].shape == (1, 3, 64, 64), out["mu_xyz"].shape
    assert out["detail_normal_delta"].shape == (1, 2, 64, 64)

    for target_res, mult in ((1024, 2), (2048, 4)):
        sr = CGSAdaINSRHead(w_dim=512, base_ch=16, target_res=target_res).eval()
        rgb_hr, dn_hr = sr(
            out["rgb"],
            w=out["w"],
            dn_512=out["detail_normal_delta"],
            opacity_512=out["opacity"],
            noise_mode="const",
        )
        assert rgb_hr.shape == (1, 3, 64 * mult, 64 * mult)
        assert dn_hr.shape == (1, 2, 64 * mult, 64 * mult)
        assert torch.isfinite(rgb_hr).all() and torch.isfinite(dn_hr).all()

    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        sr1024 = CGSAdaINSRHead(w_dim=512, base_ch=16, target_res=1024).eval()
        torch.save(
            {
                "arch": "cgs_adain_sr_head",
                "w_dim": 512,
                "base_ch": 16,
                "target_res": 1024,
                "sr_ema_state_dict": sr1024.state_dict(),
            },
            tmp.name,
        )
        fsr = FaceSuperResolver(weights_path=tmp.name, device="cpu")
        assert fsr.backend == "cgs_adain_sr_1024"
        out_rgb, out_dn = fsr.upscale_rgb_and_detail_normal_np(
            np.random.rand(1, 3, 64, 64).astype(np.float32),
            np.zeros((1, 2, 64, 64), dtype=np.float32),
            np.ones((1, 1, 64, 64), dtype=np.float32),
            target_res=128,
            w_latent=np.zeros((1, 512), dtype=np.float32),
        )
        assert out_rgb.shape == (1, 3, 128, 128) and out_dn.shape == (1, 2, 128, 128)


def test_outward_harmonic_bleed() -> None:
    from almagan.soma_baker import _harmonic_outward_bleed_np, _mirror_hf_outward_np

    img = np.zeros((128, 128, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:128, 0:128]
    mask = ((yy - 64) ** 2 + (xx - 64) ** 2) < 32 ** 2
    img[mask] = np.array([0.75, 0.55, 0.45], dtype=np.float32)

    bled = _harmonic_outward_bleed_np(img, mask, far_anchor=np.array([0.70, 0.50, 0.40], dtype=np.float32))
    assert bled.shape == (128, 128, 3) and np.isfinite(bled).all()
    assert np.allclose(bled[mask], img[mask], atol=1e-5)

    hf = np.random.randn(128, 128, 3).astype(np.float32) * 0.02
    hf_out, dist = _mirror_hf_outward_np(hf, mask)
    assert hf_out.shape == (128, 128, 3) and dist.shape == (128, 128)
    assert float(dist[mask].max()) == 0.0


def test_required_release_files_exist() -> None:
    for rel in (
        "LICENSE",
        "THIRD_PARTY_LICENSES.md",
        "MODEL_CARD.md",
        "README.md",
        "pyproject.toml",
        ".gitignore",
        "assets/makehuman_eyes/low-poly.obj",
        "assets/makehuman_eyes/brown_eye.png",
        "scripts/download_assets.py",
        "scripts/export_inference_weights.py",
        "scripts/bake_soma_head.py",
    ):
        assert (REPO_ROOT / rel).is_file(), f"Missing release file: {rel}"


if __name__ == "__main__":
    test_required_release_files_exist()
    test_cgs_generator_and_sr_head()
    test_outward_harmonic_bleed()
    print("[SmokeTest] All AlmaGAN release checks PASSED.")
