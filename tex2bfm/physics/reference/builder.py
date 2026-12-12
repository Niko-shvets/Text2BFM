from __future__ import annotations

import importlib
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

from tex2bfm.physics.reference.consistency import (
    canonicalize_qpos_quaternions,
    count_joint_limit_violations,
    decode_primary_reference,
    differentiate_positions,
    encode_primary_reference,
    pack_auxiliary_reference,
    project_positions_to_joint_limits,
)
from tex2bfm.physics.reference.contacts import (
    ContactConfig,
    ContactExtractor,
    humenv_contact_config,
)
from tex2bfm.physics.reference.schema import build_reference_schema
from tex2bfm.physics.reference.types import (
    ReferenceAnchor,
    ReferenceDiagnostics,
    ReferenceMotion,
)


@dataclass(frozen=True, slots=True)
class ReferenceMotionBuilderConfig:
    fps: float = 30.0
    mode: Literal["fast", "full"] = "full"
    # HumEnv removes this fixed SMPL base rotation before extracting heading.
    heading_base_quaternion: tuple[float, float, float, float] | None = (
        0.5,
        0.5,
        0.5,
        0.5,
    )
    contact: ContactConfig = field(default_factory=humenv_contact_config)
    source_qvel_mae_warning: float = 0.10
    source_qvel_max_warning: float = 2.0
    strict_source_qvel: bool = False
    joint_limit_tolerance: float = 1e-4

    def __post_init__(self) -> None:
        if not np.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError(f"fps must be positive, got {self.fps}")
        if self.mode not in ("fast", "full"):
            raise ValueError(f"unsupported builder mode {self.mode!r}")
        if self.source_qvel_mae_warning < 0.0:
            raise ValueError("source_qvel_mae_warning must be non-negative")
        if self.source_qvel_max_warning < 0.0:
            raise ValueError("source_qvel_max_warning must be non-negative")
        if self.joint_limit_tolerance < 0.0:
            raise ValueError("joint_limit_tolerance must be non-negative")
        if self.heading_base_quaternion is not None:
            heading = np.asarray(self.heading_base_quaternion, dtype=np.float64)
            if heading.shape != (4,) or not np.isfinite(heading).all():
                raise ValueError(
                    "heading_base_quaternion must contain four finite values"
                )
            if np.linalg.norm(heading) <= 1e-10:
                raise ValueError("heading_base_quaternion must be non-zero")


class ReferenceMotionBuilder:
    """Build an explicit physical reference from retargeted qpos/qvel."""

    def __init__(
        self,
        model: Any,
        data: Any | None = None,
        config: ReferenceMotionBuilderConfig | None = None,
        mujoco_module: Any | None = None,
        owner: Any | None = None,
    ) -> None:
        self.config = config or ReferenceMotionBuilderConfig()
        self.mujoco = mujoco_module or importlib.import_module("mujoco")
        self.model = model
        self.data = data if data is not None else self.mujoco.MjData(model)
        # Keep an owning HumEnv alive when the builder was created from it.
        self._owner = owner

        contact_names = tuple(support.name for support in self.config.contact.supports)
        self._contact_extractor: ContactExtractor | None = None
        if self.config.mode == "full":
            self._contact_extractor = ContactExtractor(
                model=self.model,
                data=self.data,
                mujoco_module=self.mujoco,
                config=self.config.contact,
            )
            contact_names = self._contact_extractor.contact_names
        self.schema = build_reference_schema(
            model=self.model,
            mujoco_module=self.mujoco,
            contact_names=contact_names,
        )

    @classmethod
    def from_humenv(
        cls,
        config: ReferenceMotionBuilderConfig | None = None,
        *,
        render_mode: str | None = None,
        **env_kwargs: Any,
    ) -> "ReferenceMotionBuilder":
        humenv_module = importlib.import_module("humenv")
        mujoco_module = importlib.import_module("mujoco")
        env = humenv_module.HumEnv(render_mode=render_mode, **env_kwargs)
        return cls(
            model=env.model,
            data=env.data,
            config=config,
            mujoco_module=mujoco_module,
            owner=env,
        )

    @property
    def environment(self) -> Any | None:
        """Return the owned HumEnv instance, when created via ``from_humenv``."""

        return self._owner

    def _validate_inputs(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        qpos = np.asarray(qpos, dtype=np.float64)
        qvel = np.asarray(qvel, dtype=np.float64)
        expected_qpos = ("T", self.schema.nq)
        expected_qvel = ("T", self.schema.nv)
        if qpos.ndim != 2 or qpos.shape[1] != self.schema.nq:
            raise ValueError(f"qpos must have shape {expected_qpos}, got {qpos.shape}")
        if qvel.ndim != 2 or qvel.shape[1] != self.schema.nv:
            raise ValueError(f"qvel must have shape {expected_qvel}, got {qvel.shape}")
        if qpos.shape[0] != qvel.shape[0]:
            raise ValueError(
                f"qpos/qvel length mismatch: {qpos.shape[0]} vs {qvel.shape[0]}"
            )
        if qpos.shape[0] < 2:
            raise ValueError("reference motion requires at least two frames")
        if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
            raise ValueError("qpos/qvel contain NaN or Inf")
        return qpos, qvel

    def decode(
        self,
        r_gen: np.ndarray,
        anchor: ReferenceAnchor,
    ) -> tuple[np.ndarray, np.ndarray]:
        qpos_ref = decode_primary_reference(r_gen, anchor, self.schema)
        qvel_ref = differentiate_positions(
            self.model,
            qpos_ref,
            dt=1.0 / anchor.fps,
            mujoco_module=self.mujoco,
        )
        return qpos_ref, qvel_ref

    def build(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        *,
        fps: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ReferenceMotion:
        qpos, source_qvel = self._validate_inputs(qpos, qvel)
        actual_fps = float(self.config.fps if fps is None else fps)
        if not np.isfinite(actual_fps) or actual_fps <= 0.0:
            raise ValueError(f"fps must be positive, got {actual_fps}")
        dt = 1.0 / actual_fps

        root = self.schema.root_joint
        quaternion_norm_errors: list[np.ndarray] = []
        for joint in self.schema.joints:
            if joint.kind.value == "free":
                values = qpos[:, joint.qpos_start + 3 : joint.qpos_start + 7]
            elif joint.kind.value == "ball":
                values = qpos[:, joint.qpos_slice]
            else:
                continue
            quaternion_norm_errors.append(
                np.abs(np.linalg.norm(values, axis=-1) - 1.0)
            )
        quaternion_norm_max_error = float(
            max((value.max() for value in quaternion_norm_errors), default=0.0)
        )

        clean_qpos = canonicalize_qpos_quaternions(qpos, self.schema)
        consistent_source_qvel = differentiate_positions(
            self.model,
            clean_qpos,
            dt=dt,
            mujoco_module=self.mujoco,
        )
        # HumEnv's preprocessing intentionally excludes free-root angular
        # velocity from its qvel validation. Keep the same convention: root
        # translation and every articulated DoF are reliable validation
        # targets, while root angular velocity is always regenerated.
        validated_dofs = list(
            range(root.dof_start, root.dof_start + min(3, root.dof_width))
        )
        for joint in self.schema.joints:
            if joint.joint_id != self.schema.root_joint_id:
                validated_dofs.extend(
                    range(joint.dof_start, joint.dof_start + joint.dof_width)
                )
        velocity_error = np.abs(
            source_qvel[:-1, validated_dofs]
            - consistent_source_qvel[:-1, validated_dofs]
        )
        velocity_mae = float(np.mean(velocity_error))
        velocity_max = float(np.max(velocity_error))
        warnings: list[str] = []
        if (
            velocity_mae > self.config.source_qvel_mae_warning
            or velocity_max > self.config.source_qvel_max_warning
        ):
            message = (
                "source qvel is inconsistent with qpos: "
                f"mae={velocity_mae:.6g}, max={velocity_max:.6g}"
            )
            if self.config.strict_source_qvel:
                raise ValueError(message)
            warnings.append(message)

        (
            clean_qpos,
            source_limit_violations,
            limit_projection_max,
            limit_projection_details,
        ) = project_positions_to_joint_limits(
            clean_qpos,
            self.schema,
            tolerance=self.config.joint_limit_tolerance,
        )
        projected_qvel = differentiate_positions(
            self.model,
            clean_qpos,
            dt=dt,
            mujoco_module=self.mujoco,
        )
        projection_velocity_error = np.abs(
            consistent_source_qvel[:-1, validated_dofs]
            - projected_qvel[:-1, validated_dofs]
        )
        projection_velocity_mae = float(np.mean(projection_velocity_error))
        projection_velocity_max = float(np.max(projection_velocity_error))

        base = self.config.heading_base_quaternion
        base_array = None if base is None else np.asarray(base, dtype=np.float64)
        r_gen, anchor = encode_primary_reference(
            clean_qpos,
            projected_qvel,
            self.schema,
            base_array,
        )
        anchor = replace(anchor, fps=actual_fps)
        qpos_ref, qvel_ref = self.decode(r_gen, anchor)
        r_aux = pack_auxiliary_reference(qvel_ref, self.schema)
        decoded_limit_violations = count_joint_limit_violations(
            qpos_ref,
            self.schema,
            tolerance=self.config.joint_limit_tolerance,
        )
        if source_limit_violations:
            warnings.append(
                f"projected {source_limit_violations} source joint values onto "
                f"limits; max correction={limit_projection_max:.6g}"
            )
        if decoded_limit_violations:
            warnings.append(
                f"decoded reference contains {decoded_limit_violations} "
                "joint-limit violations"
            )

        frames = qpos.shape[0]
        contacts = np.zeros((frames, self.schema.num_contacts), dtype=np.bool_)
        contact_mask = np.zeros_like(contacts, dtype=np.bool_)
        contact_transition_count = 0
        body_positions = body_velocities = None
        support_positions = support_velocities = support_heights = None
        if self._contact_extractor is not None:
            contact_features = self._contact_extractor.extract(
                qpos_ref, qvel_ref, dt=dt
            )
            contacts = contact_features.labels
            contact_mask = contact_features.mask
            contact_transition_count = contact_features.transition_count
            body_positions = contact_features.body_positions
            body_velocities = contact_features.body_velocities
            support_positions = contact_features.support_positions
            support_velocities = contact_features.support_velocities
            support_heights = contact_features.support_heights

        diagnostics = ReferenceDiagnostics(
            source_qvel_mae=velocity_mae,
            source_qvel_max_error=velocity_max,
            quaternion_norm_max_error=quaternion_norm_max_error,
            joint_limit_violations=decoded_limit_violations,
            source_joint_limit_violations=source_limit_violations,
            joint_limit_projection_max=limit_projection_max,
            joint_limit_velocity_mae=projection_velocity_mae,
            joint_limit_velocity_max_error=projection_velocity_max,
            joint_limit_projections=limit_projection_details,
            contact_transition_count=contact_transition_count,
            warnings=tuple(warnings),
        )
        return ReferenceMotion(
            r_gen=r_gen.astype(np.float32),
            r_aux=r_aux.astype(np.float32),
            contacts=contacts.astype(np.float32),
            contact_mask=contact_mask,
            frame_mask=np.ones(frames, dtype=np.bool_),
            qpos_ref=qpos_ref.astype(np.float32),
            qvel_ref=qvel_ref.astype(np.float32),
            anchor=anchor,
            schema=self.schema,
            diagnostics=diagnostics,
            body_positions=(
                None if body_positions is None else body_positions.astype(np.float32)
            ),
            body_velocities=(
                None if body_velocities is None else body_velocities.astype(np.float32)
            ),
            support_positions=(
                None
                if support_positions is None
                else support_positions.astype(np.float32)
            ),
            support_velocities=(
                None
                if support_velocities is None
                else support_velocities.astype(np.float32)
            ),
            support_heights=(
                None if support_heights is None else support_heights.astype(np.float32)
            ),
            metadata=dict(metadata or {}),
        )
