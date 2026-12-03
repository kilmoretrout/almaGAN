#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CLI entrypoint for AlmaGAN SR grid, w-space latent scroll, and RGB <-> 3D Normal wipe visualizations."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from almagan.visualize import main  # noqa: E402

if __name__ == "__main__":
    main()
