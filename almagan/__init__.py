"""AlmaGAN: 3D-Aware Canonical Gaussian Splatting Face GAN, AdaIN SR Head, and SOMA-X 2K PBR Baker."""

from almagan.inference import CGSFaceModel, CGSGenerator
from almagan.superres import FaceSuperResolver
from almagan.alignment import DenseFaceLandmarkDetector, WLatentNeutralizer
from almagan.soma_baker import EYE_COLOR_PRESETS, MakeHumanEyesModel, UnifiedSOMAHeadAPI
from almagan.gaussian_surfels import (
    TriangleBoundPBRSurfels,
    evaluate_surfels_world,
    extract_soma_pbr_surfels,
    load_surfels_npz,
    save_surfels_npz,
)

__all__ = [
    "CGSGenerator",
    "CGSFaceModel",
    "FaceSuperResolver",
    "DenseFaceLandmarkDetector",
    "WLatentNeutralizer",
    "UnifiedSOMAHeadAPI",
    "MakeHumanEyesModel",
    "EYE_COLOR_PRESETS",
    "TriangleBoundPBRSurfels",
    "extract_soma_pbr_surfels",
    "evaluate_surfels_world",
    "save_surfels_npz",
    "load_surfels_npz",
]
__version__ = "0.1.0"
