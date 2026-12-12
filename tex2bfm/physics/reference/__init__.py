"""Physical reference representation shared with physics-aware-motion-generation."""

from .builder import ReferenceMotionBuilder, ReferenceMotionBuilderConfig
from .normalization import RunningReferenceStats
from .schema import JointKind, ReferenceSchema

__all__ = [
    "JointKind",
    "ReferenceMotionBuilder",
    "ReferenceMotionBuilderConfig",
    "ReferenceSchema",
    "RunningReferenceStats",
]
