# Third-Party Licenses & Attributions

`almaGAN` integrates with or builds upon the following third-party open-source
projects and CC0 assets. Each component remains governed by its own license.

| Component | Author / Source | License | Bundled in Repo? |
|---|---|---|---|
| **SOMA-X** (`SOMA_neutral.npz`, `SOMA_procedural_transforms.json`, `py-soma-x`) | NVIDIA Research ([NVlabs/SOMA-X](https://github.com/NVlabs/SOMA-X), [nvidia/SOMA-X](https://huggingface.co/nvidia/SOMA-X)) | Apache License 2.0 | No (auto-downloaded via `scripts/download_assets.py` or `py-soma-x`) |
| **Anny** (optional body/rig interop) | NAVER Corporation ([naver/anny](https://github.com/naver/anny)) | Apache License 2.0 | No |
| **MakeHuman Eyeballs** (`low-poly.obj`, `brown_eye.png`) | MakeHuman Community ([makehumancommunity.org](http://www.makehumancommunity.org/)) | CC0 1.0 Public Domain | Yes (`assets/makehuman_eyes/`) |
| **MediaPipe Face Landmarker** (`face_landmarker.task`) | Google MediaPipe ([google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe)) | Apache License 2.0 | No (auto-downloaded via `scripts/download_assets.py`) |
| **PyTorch / NumPy / Pillow / OpenCV / SciPy** | Respective open-source maintainers | BSD / Apache 2.0 / MIT | No (installed via `pip`) |

## Notes for Creative Downstream Users

- **SOMA-X (Apache 2.0)**: Native SOMA-X meshes and Anny are licensed under Apache 2.0, permitting commercial and non-commercial creative works (games, films, VFX, 3D art). If you redistribute 3D geometry derived from SOMA-X, retain the Apache 2.0 license notice and SOMA-X attribution in your project's credits or third-party notices.
- **MakeHuman Eyeballs (CC0 1.0)**: Dedicated to the public domain; free for commercial and non-commercial use without restriction.
- **Optional Non-Commercial Backends**: `almaGAN` does **not** use SMPL, SMPL-X, or MANO.
