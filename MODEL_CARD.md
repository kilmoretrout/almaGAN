---
license: other
license_name: almagan-openrail-m-sa
license_link: LICENSE
library_name: pytorch
datasets:
  - kilmoretrout/ffhq_cc
tags:
  - 3d-face
  - gaussian-splatting
  - gan
  - super-resolution
  - soma-x
  - pbr
  - character-creation
---

# Model Card: AlmaGAN (CGS-GAN + AdaIN 1024 SR Head)

- **Code Repository**: [https://github.com/kilmoretrout/almaGAN](https://github.com/kilmoretrout/almaGAN)
- **Training Dataset**: [`kilmoretrout/ffhq_cc`](https://huggingface.co/datasets/kilmoretrout/ffhq_cc) (`CC BY-SA 4.0` compilation & pose annotations)
- **License**: [AlmaGAN OpenRAIL-M / OpenRAIL-S ShareAlike License v1.0](LICENSE) *(generated creative Outputs are free of ShareAlike; modified/fine-tuned Software & Model Derivatives are ShareAlike; Attachment A bans surveillance & facial recognition)*

## Model Overview

**AlmaGAN** is a generative 3D-aware facial synthesis and 2K PBR baking system consisting of:

1. **CGS-GAN Pose+Expression Generator (`512×512`)**:
   - Canonical Gaussian Splatting GAN (`z_dim=128`, `w_dim=512`, `map_depth=4`, `base_ch=128`) generating aligned 3D Gaussian face grids (`rgb`, `mu_xyz`, `detail_normal_delta`, `roughness_uv`, `specular_uv`, `opacity`).
   - Conditioned on 3D camera pose (`pose_cond=True`) and a 4D scale-invariant facial expression vector (`[mouth_open, smile_width, eye_open, brow_height]`, `expr_cond=True`) so arbitrary identities can be generated directly at a **canonical frontal pose and neutral expression**.
2. **AdaIN Super-Resolution Head (`512 → 1024` / `512 → 2048`)**:
   - Style-modulated (`w`-conditioned) residual upsampler (`CGSAdaINSRHead`) trained from frozen `G_ema` with paired real-photo L1 + multi-scale high-frequency supervision, 512 downsample consistency, and a spectral-norm HR patch discriminator.
   - Outputs both super-resolved albedo and high-frequency tangent-space `detail_normal_delta`.
3. **SOMA-X 2K PBR Head Baker**:
   - 28-point MediaPipe Tasks TPS alignment (Jacobian-guarded, `det(J) >= 0.58`), spherical-harmonics albedo de-lighting, 3-stage outward harmonic face-bleed (zero inward erosion), 3D-normal-gated nostril de-doubling, 3-scale Reoriented Normal Mapping (RNM), and dynamic eyelid-rim MakeHuman eyeball fitting.

## Intended Use

- Creative 3D character generation for games, films, animation, virtual production, and digital art.
- Academic research in 3D-aware generative modeling, neural texture baking, and parametric human head synthesis.

## Prohibited Uses (Binding under `LICENSE` Attachment A)

This model and its outputs **must not** be used for:
- Mass or targeted surveillance, tracking, or profiling of individuals or populations.
- Facial recognition, biometric identification, verification, re-identification, or generating synthetic training data for facial recognition / biometric classifiers.
- Non-consensual likeness synthesis, deceptive deepfakes, or identity fraud.

## Limitations & Biases

- Diversity of generated facial geometry and skin tones reflects the distribution of the underlying face image training set.
- Because frontal portrait training datasets frequently include hair over the forehead/temples, rare extreme seeds may exhibit faint forehead shading near the outer hairline (mitigated by the outward harmonic bleed hairline guard).
- Extreme non-frontal poses or open-mouth expressions outside the canonical neutral manifold may exhibit reduced alignment accuracy during SOMA-X baking.

## Hardware Requirements

- **Inference (CGS-GAN 512 + AdaIN SR 1024 + SOMA-X 2K PBR bake)**: ~1.5 GB VRAM on GPU (~0.5–2s/face) or CPU-only (~5–8s/face).
- **Training AdaIN SR Head (512 → 1024)**: Single 24 GB GPU (e.g., RTX 3090) in `bfloat16` with `--grad_checkpoint`.
