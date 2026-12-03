"""AlmaGAN: 3D-Aware Canonical Gaussian Splatting Face GAN, AdaIN SR Head, and SOMA-X 2K PBR Baker."""

from almagan.inference import CGSFaceModel, CGSGenerator
from almagan.superres import FaceSuperResolver
from almagan.alignment import DenseFaceLandmarkDetector, WLatentNeutralizer
from almagan.soma_baker import EYE_COLOR_PRESETS, MakeHumanEyesModel, UnifiedSOMAHeadAPI

__all__ = [
    "CGSGenerator",
    "CGSFaceModel",
    "FaceSuperResolver",
    "DenseFaceLandmarkDetector",
    "WLatentNeutralizer",
    "UnifiedSOMAHeadAPI",
    "MakeHumanEyesModel",
    "EYE_COLOR_PRESETS",
]
__version__ = "0.1.0"
