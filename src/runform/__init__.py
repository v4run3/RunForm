"""RunForm: Video-Based Running Form Analysis Using Pose Estimation."""

from typing import TYPE_CHECKING

from .config import load_config
from .schema import (
    BiomechanicalMetrics,
    FootStrikeType,
    FormFeedback,
    FrameAnalysisResult,
    InjuryRiskLevel,
    Keypoint,
    PoseDetection,
    VideoAnalysisReport,
)

if TYPE_CHECKING:
    from .pipeline import RunFormPipeline

__version__ = "0.1.0"
__all__ = [
    "RunFormPipeline",
    "load_config",
    "FootStrikeType",
    "InjuryRiskLevel",
    "Keypoint",
    "PoseDetection",
    "BiomechanicalMetrics",
    "FormFeedback",
    "FrameAnalysisResult",
    "VideoAnalysisReport",
]


def __getattr__(name):
    if name == "RunFormPipeline":
        from .pipeline import RunFormPipeline

        return RunFormPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
