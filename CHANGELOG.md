# Changelog

All notable changes to the **AlmaGAN** dataset iterations and codebase are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Planned
- Dataset expansion and demographic balancing across age, gender presentation, ethnicity, and ITA°/Fitzpatrick skin-tone distributions.
- Removal of view-dependent texture sticking / tracking in CGS-GAN.
- MediaPipe + differentiable gradient-descent photo-to-avatar registration (within [LICENSE](LICENSE) terms).
- Automated SOMA-X facial skeleton animation test framework.

---

## [0.1.0] - 2026-12-03

### Dataset (`ffhqcc_v0.1`)
- Initial curated Creative Commons & Public Domain facial dataset release (`v0.1`):
  - **3,181 aligned high-resolution face images** (`ffhqcc_v0.1_manifest.txt`).
  - **1,671 unique photographers** credited in full in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) regardless of whether attribution is legally required by their license.
  - License breakdown:
    - `CC-BY-2.0`: 2,795 images
    - `PDM-1.0`: 298 images
    - `CC0-1.0`: 63 images
    - `Public-Domain`: 25 images

### Codebase
- **CGS-GAN (`512×512`, Pose + 4D Expression Conditioned)** ([build_face_3dmm.py](build_face_3dmm.py), [cgs_inference.py](cgs_inference.py)):
  - Added 3D camera pose conditioning (`--pose_cond`), 4D scale-invariant MediaPipe expression conditioning (`--expr_cond`: mouth open, smile width, eye open, brow height), conditioning dropout (`--cond_dropout`), and zero-gated spectral-norm discriminator conditioning.
  - Upgraded landmark extraction to MediaPipe Tasks `FaceLandmarker` (`face_landmarker.task`).
- **Standalone AdaIN Super-Resolution Head (`512 → 1024 / 2048`)** ([train_cgs_sr_head.py](train_cgs_sr_head.py), [face_superres.py](face_superres.py)):
  - Added style-modulated (`w`-conditioned) zero-init residual `CGSAdaINSRHead` trained from frozen `G_ema` with paired real-photo L1 + multi-scale high-frequency supervision, 512 downsample consistency, and spectral-norm HR patch discriminator.
  - Auto-discovered by `FaceSuperResolver` ahead of generic SR fallbacks.
- **SOMA-X 2K PBR Head Baker & Eyeball Fitting** ([soma_baker.py](soma_baker.py), [scripts/bake_soma_head.py](scripts/bake_soma_head.py)):
  - 28-point MediaPipe Tasks TPS alignment with tightened Jacobian folding guard (`det(J) >= 0.58`).
  - 3-stage outward harmonic face-bleed ($\Delta I = 0$ multi-grid diffusion + clamped high-frequency pore mirror collar + post-bleed 2K photometric meso-normals) eliminating forehead/temple/jawline seams without inward erosion.
  - 3D-normal-gated nostril de-doubling separating front nose-tip skin from SOMA-X's hollow 3D nostril cavities.
  - Dynamic eyelid-rim MakeHuman eyeball alignment & radius scaling with anatomical iris proportions.
- **Modular Visualization & Release Tooling**:
  - Added [visualize_cgs_sr.py](visualize_cgs_sr.py) for canonical 1024/2048 SR grids, closed-loop `w`-space latent scrolling (MP4/GIF/live), and animated RGB ↔ 3D Normal Map wipes.
  - Added [scripts/export_inference_weights.py](scripts/export_inference_weights.py) (stripping discriminators/optimizers into lean `fp16` release weights + `SHA256SUMS.txt`), [scripts/download_assets.py](scripts/download_assets.py), and [tests/test_smoke.py](tests/test_smoke.py).
  - Published [LICENSE](LICENSE) (AlmaGAN OpenRAIL-M / OpenRAIL-S prohibiting surveillance & facial recognition), [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md), and [MODEL_CARD.md](MODEL_CARD.md).
