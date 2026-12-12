from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from tex2bfm.physics.reference.schema import ReferenceSchema


@dataclass(frozen=True, slots=True)
class ReferenceAnchor:
    """Non-generated world-frame data required to decode a canonical motion."""

    root_xy: np.ndarray
    heading_quaternion: np.ndarray
    fps: float

    def __post_init__(self) -> None:
        root_xy = np.asarray(self.root_xy, dtype=np.float64)
        heading = np.asarray(self.heading_quaternion, dtype=np.float64)
        if root_xy.shape != (2,):
            raise ValueError(f"root_xy must have shape [2], got {root_xy.shape}")
        if heading.shape != (4,):
            raise ValueError(
                "heading_quaternion must have shape [4], "
                f"got {heading.shape}"
            )
        if not np.isfinite(root_xy).all() or not np.isfinite(heading).all():
            raise ValueError("reference anchor contains NaN or Inf")
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")
        object.__setattr__(self, "root_xy", root_xy.copy())
        object.__setattr__(self, "heading_quaternion", heading.copy())


@dataclass(frozen=True, slots=True)
class ReferenceDiagnostics:
    source_qvel_mae: float
    source_qvel_max_error: float
    quaternion_norm_max_error: float
    joint_limit_violations: int
    source_joint_limit_violations: int = 0
    joint_limit_projection_max: float = 0.0
    joint_limit_velocity_mae: float = 0.0
    joint_limit_velocity_max_error: float = 0.0
    joint_limit_projections: tuple[JointLimitProjection, ...] = ()
    contact_transition_count: int = 0
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class JointLimitProjection:
    joint_name: str
    value_count: int
    max_correction: float


@dataclass(slots=True)
class ReferenceMotion:
    """In-memory output of :class:`ReferenceMotionBuilder`.

    Contacts are kept separate from continuous ``r_gen`` so they can use a
    categorical loss and are never included in mean/std normalization.
    """

    r_gen: np.ndarray
    r_aux: np.ndarray
    contacts: np.ndarray
    contact_mask: np.ndarray
    frame_mask: np.ndarray
    qpos_ref: np.ndarray
    qvel_ref: np.ndarray
    anchor: ReferenceAnchor
    schema: "ReferenceSchema"
    diagnostics: ReferenceDiagnostics
    body_positions: np.ndarray | None = None
    body_velocities: np.ndarray | None = None
    support_positions: np.ndarray | None = None
    support_velocities: np.ndarray | None = None
    support_heights: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.r_gen.shape[0])

    def as_training_dict(self) -> dict[str, Any]:
        return {
            "reference": self.r_gen,
            "reference_aux": self.r_aux,
            "reference_contacts": self.contacts,
            "reference_contact_mask": self.contact_mask,
            "reference_mask": self.frame_mask,
            "qpos_ref": self.qpos_ref,
            "qvel_ref": self.qvel_ref,
            "reference_anchor_root_xy": self.anchor.root_xy,
            "reference_anchor_heading": self.anchor.heading_quaternion,
            "reference_fps": self.anchor.fps,
            "reference_schema_version": self.schema.version,
            "mujoco_model_hash": self.schema.model_hash,
        }
