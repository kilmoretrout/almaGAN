# AlmaGAN

**3D-Aware Canonical Gaussian Splatting Face GAN (Pose + 4D Expression Conditioned), AdaIN 1024/2048 Super-Resolution Head, and SOMA-X 2K PBR Head Baker.**

> [!IMPORTANT]
> **Responsible AI ShareAlike License (ShareAlike + No Surveillance / No Facial Recognition):**
> AlmaGAN is released under the **AlmaGAN OpenRAIL-M / OpenRAIL-S ShareAlike License** ([LICENSE](LICENSE)) — commercial and non-commercial creative works (games, films, VFX, 3D art, research) are permitted and **generated Outputs are NOT ShareAlike**, while any modified or fine-tuned **Software or Model Derivatives** (including hosted network services) must be shared back under this same ShareAlike license, and **Attachment A strictly prohibits** surveillance, facial recognition, biometric identification, and non-consensual likeness synthesis.

---

## Visual Overview

### CGS-GAN + AdaIN 1024px Super-Resolution (Canonical Pose & Expression Latent Scroll)

| 1024px RGB ↔ 3D Normal Map Wipe | Bicubic 512→1024 vs. AdaIN SR Latent Scroll |
|---|---|
| ![AdaIN SR 1024px RGB to 3D Normal Map Wipe](docs/images/sr_wipe_normal_1024.gif) | ![Bicubic vs AdaIN SR 1024px Latent Scroll](docs/images/sr_latent_scroll_1024.gif) |

### SOMA-X 2K PBR Head Baking Routine

![SOMA-X 2K PBR Baked Heads](docs/images/soma_8_bald_baking.jpg)

### Simulated Hair Generation & Marschner Rendering Routine

![Simulated Hair Generation & Marschner Rendering](docs/images/hair_4_portraits.jpg)

---

## Key Features

- **Pose & 4D Expression-Conditioned CGS-GAN (`512×512`)**: Generates aligned 3D Gaussian facial grids (`rgb`, `mu_xyz`, `detail_normal_delta`, `roughness_uv`, `specular_uv`, `opacity`) directly at canonical frontal pose and neutral expression.
- **Standalone AdaIN Super-Resolution Head (`512 → 1024` / `512 → 2048`)**: Style-modulated (`w`-conditioned) zero-init residual upsampler trained from frozen `G_ema` using paired real-photo L1 + multi-scale high-frequency supervision, 512 downsample consistency, and a spectral-norm HR patch discriminator.
- **Seamless SOMA-X 2K PBR Head Baker (`soma_baker.py`)**:
  - 28-point MediaPipe Tasks TPS alignment with Jacobian folding guard (`det(J) >= 0.58`).
  - Spherical-harmonics albedo de-lighting & specular highlight separation.
  - **3-stage outward harmonic face-bleed** ($\Delta I = 0$ multi-grid diffusion + clamped high-frequency pore mirror collar + post-bleed 2K photometric meso-normals) for seamless forehead, temple, scalp, and jawline transitions with zero inward erosion.
  - **3D-normal-gated nostril de-doubling** separating front nose-tip skin from SOMA-X's hollow 3D nostril tubes.
  - **Dynamic eyelid-rim eyeball fitting** for CC0 MakeHuman eyeballs with anatomical iris proportions.
- **Modular Visualization & Latent-Space Scrolling (`visualize_cgs_sr.py`)**: Generates 1024/2048 SR comparison grids and smooth closed-loop `w`-space latent scroll animations (MP4, GIF, or interactive OpenCV viewer).

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/<your-org>/almaGAN.git
cd almaGAN
pip install -e ".[all]"
```

### 2. Download Required Assets & Pretrained Weights
```bash
# Downloads MediaPipe face_landmarker.task (Apache 2.0) + NVIDIA SOMA_neutral.npz (Apache 2.0)
# and AlmaGAN weights from Hugging Face Hub (after accepting the OpenRAIL-M license terms)
python scripts/download_assets.py --hf_repo <your-org>/almaGAN-weights
```
*(Or place `cgs_checkpoint_pose_expr.pt` and `cgs_sr_head_1024.pt` manually into `cgs_output/`.)*

### 3. Bake a Shaped SOMA-X Head + 2K PBR Maps
```bash
python scripts/bake_soma_head.py --seed 42 --psi 0.70 --out_dir ./outputs/head_42
```
Produces `soma_head.obj`, `eyeballs.obj`, `albedo_2048.png`, `normal_2048.png`, `roughness_2048.png`, `specular_2048.png`, and `metadata.json`.

### 4. Visualize AdaIN SR & Scroll Latent Space (Canonical Pose & Expression)
```bash
# Static 1024px SR gallery + Bicubic-vs-SR zoomed pore comparison
python scripts/visualize_sr.py --mode grid --count 4 --psi 0.7

# Closed-loop w-space latent scroll (MP4 + GIF)
python scripts/visualize_sr.py --mode scroll --num_anchors 8 --steps_per_anchor 20 --side_by_side

# Animated 1024px RGB <-> 3D Normal Map wipe scroll
python scripts/visualize_sr.py --mode wipe --num_anchors 6 --steps_per_anchor 16

# Interactive live OpenCV latent scroll (Space=Pause, A/D=Step, Q=Quit)
python scripts/visualize_sr.py --mode scroll --live
```

---

## Training

### Training Dataset (`kilmoretrout/ffhq_cc`)
The cleaned Creative Commons / Public Domain portrait & 3D pose dataset (`3,181` aligned `1024×1024` PNGs + paired `4×4` camera pose `.txt` files + `attribution_ledger.csv`) is hosted on Hugging Face Hub at **[`kilmoretrout/ffhq_cc`](https://huggingface.co/datasets/kilmoretrout/ffhq_cc)**:
```bash
hf download kilmoretrout/ffhq_cc --repo-type dataset --local-dir ./datasets/ffhq_cc
```

### Stage 1: CGS-GAN (512×512, Pose + 4D Expression Conditioned)
```bash
python training/train_cgs_gan.py \
    --data_dir ./datasets/ffhq_cc \
    --output_dir cgs_output \
    --tex_res 512 \
    --pose_cond --expr_cond \
    --map_depth 4 --base_ch 128 --d_base_ch 128 \
    --epochs 500
```

### Stage 2: AdaIN Super-Resolution Head (512 → 1024 or 2048) from Frozen CGS-GAN
- **512 → 1024 on a single 24 GB GPU (RTX 3090)**:
  ```bash
  python training/train_sr_head.py \
      --cgs_ckpt cgs_output/cgs_checkpoint_pose_expr.pt \
      --data_dir ./datasets/ffhq_cc \
      --target_res 1024 \
      --batch_size 2 --grad_accum 4 --grad_checkpoint \
      --epochs 40
  ```
- **512 → 2048 on a single 24 GB GPU (RTX 3090)**:
  ```bash
  python training/train_sr_head.py \
      --cgs_ckpt cgs_output/cgs_checkpoint_pose_expr.pt \
      --data_dir /path/to/hr_faces_2048 \
      --target_res 2048 \
      --base_ch 48 --batch_size 2 --grad_accum 4 --grad_checkpoint \
      --epochs 40
  ```

### Exporting Lean Inference Weights for Release
Strip discriminators and optimizer states before uploading to Hugging Face Hub (cuts checkpoint size by ~10×):
```bash
python scripts/export_inference_weights.py --in_dir cgs_output --out_dir cgs_output/release_weights --fp16
```

---

---

## TODO / Roadmap

- [ ] **Dataset Expansion & Demographic Balancing**: Expand the training corpus and apply demographic balancing across age, gender presentation, ethnicity, and Fitzpatrick/ITA° skin-tone distributions for broader, fairer facial diversity.
- [ ] **Remove Texture Sticking / Tracking in CGS-GAN**: Eliminate view-dependent texture sticking (screen-space feature anchoring) in the canonical Gaussian splat generator for sharper multi-view consistency.
- [ ] **Photo-to-Avatar Registration (MediaPipe + Gradient Descent)**: Implement landmark-initialized MediaPipe + differentiable gradient-descent latent inversion (`z`/`w` + pose/expression fitting) for consenting photo-to-avatar creation *(strictly within the terms of [LICENSE](LICENSE), including Attachment A's prohibitions on surveillance, facial recognition, and non-consensual likeness synthesis)*.
- [ ] **SOMA-X Facial Skeleton Animation Test Framework**: Build an automated test and visualization framework driving baked 2K PBR heads through the SOMA-X facial skeleton / rig controls to verify eye/eyelid deformation, jaw articulation, lip closure, and normal-map continuity under animation.

---

## Licensing & Creative Use

- **AlmaGAN Code & Weights**: [AlmaGAN OpenRAIL-M / OpenRAIL-S ShareAlike License](LICENSE) — commercial and non-commercial creative use is permitted and **generated Outputs (meshes, textures, renders) are free of ShareAlike**, while modified or fine-tuned **Software & Model Derivatives** (including hosted APIs/services) must be shared under the same ShareAlike license, with binding Attachment A restrictions prohibiting surveillance, facial recognition, biometric identification, and non-consensual likeness synthesis.
- **Training Dataset (`kilmoretrout/ffhq_cc`)**: Compilation and 3D pose annotations licensed under **CC BY-SA 4.0** (underlying Flickr photos retain their original permissive `CC-BY-2.0` / `CC0-1.0` / `PDM-1.0` licenses recorded in `attribution_ledger.csv`).
- **Third-Party Components**: See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Native **NVIDIA SOMA-X** (`Apache 2.0`) and **MakeHuman Eyeballs** (`CC0 1.0`) both allow commercial and non-commercial creative works (include the Apache 2.0 attribution when redistributing SOMA-X mesh geometry).

## Acknowledgements

Many thanks to the 1,671 photographers who contributed to dataset `v0.1` ([`kilmoretrout/ffhq_cc`](https://huggingface.co/datasets/kilmoretrout/ffhq_cc)) by entering their work into the Public Domain (`CC0-1.0`, `PDM-1.0`) and Creative Commons Attribution (`CC-BY`) domains — see the complete author credits in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) and dataset/code release history in [CHANGELOG.md](CHANGELOG.md). If you like this software / have found it useful in your own projects, please contribute to my work and causes I care about through:

[BuyMeACoffee](buymeacoffee.com/kilgoretrout)

Monero: 44TDUeD6YYucSRPju7WjZEVsqBJcCUkc4VbzqWzQsDfNTifBvdj7DKnfjB5Mh8JFNwb1WVfHRKhYGC4DkhcYoiuqEHXDEpx

Half of these contributions will go to UNRWA and Jewish voice for Peace and updates will be posted here as to those donations. Free Palestine! Thank you for any and all support.