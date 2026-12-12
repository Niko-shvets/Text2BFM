from __future__ import annotations

from typing import Any

import numpy as np

from tex2bfm.physics.reference.rotations import (
    make_quaternion_continuous,
    quaternion_conjugate,
    quaternion_multiply,
    quaternion_to_rotation_6d,
    rotate_vectors,
    rotation_6d_to_quaternion,
)
from tex2bfm.physics.reference.schema import JointKind, ReferenceSchema
from tex2bfm.physics.reference.types import JointLimitProjection, ReferenceAnchor


def differentiate_positions(
    model: Any,
    qpos: np.ndarray,
    dt: float,
    mujoco_module: Any,
) -> np.ndarray:
    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.ndim != 2 or qpos.shape[1] != int(model.nq):
        raise ValueError(f"qpos must have shape [T,{model.nq}], got {qpos.shape}")
    if qpos.shape[0] < 2:
        raise ValueError("at least two qpos frames are required")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")

    qvel = np.empty((qpos.shape[0], int(model.nv)), dtype=np.float64)
    for frame in range(qpos.shape[0] - 1):
        mujoco_module.mj_differentiatePos(
            model,
            qvel[frame],
            float(dt),
            qpos[frame],
            qpos[frame + 1],
        )
    qvel[-1] = qvel[-2]
    return qvel


def finite_difference(values: np.ndarray, dt: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.shape[0] < 2:
        raise ValueError("at least two frames are required for finite differences")
    result = np.empty_like(values, dtype=np.float64)
    result[:-1] = (values[1:] - values[:-1]) / dt
    result[-1] = result[-2]
    return result


def canonicalize_qpos_quaternions(
    qpos: np.ndarray,
    schema: ReferenceSchema,
) -> np.ndarray:
    result = np.asarray(qpos, dtype=np.float64).copy()
    for joint in schema.joints:
        if joint.kind == JointKind.FREE:
            quat_slice = slice(joint.qpos_start + 3, joint.qpos_start + 7)
        elif joint.kind == JointKind.BALL:
            quat_slice = joint.qpos_slice
        else:
            continue
        result[:, quat_slice] = make_quaternion_continuous(result[:, quat_slice])
    return result


def encode_primary_reference(
    qpos: np.ndarray,
    qvel: np.ndarray,
    schema: ReferenceSchema,
    heading_base_quaternion: np.ndarray | None,
) -> tuple[np.ndarray, ReferenceAnchor]:
    from tex2bfm.physics.reference.rotations import heading_quaternion

    root = schema.root_joint
    root_position = qpos[:, root.qpos_start : root.qpos_start + 3]
    root_quaternion = qpos[:, root.qpos_start + 3 : root.qpos_start + 7]
    heading = heading_quaternion(root_quaternion[0], heading_base_quaternion)
    inverse_heading = quaternion_conjugate(heading)

    canonical_root_quaternion = quaternion_multiply(
        np.broadcast_to(inverse_heading, root_quaternion.shape),
        root_quaternion,
    )
    world_linear_velocity = qvel[:, root.dof_start : root.dof_start + 3]
    canonical_linear_velocity = rotate_vectors(
        np.broadcast_to(inverse_heading, (qpos.shape[0], 4)),
        world_linear_velocity,
    )

    output = np.empty((qpos.shape[0], schema.r_gen_dim), dtype=np.float64)
    output[:, schema.r_gen_slice("root_height")] = root_position[:, 2:3]
    output[:, schema.r_gen_slice("root_planar_velocity")] = (
        canonical_linear_velocity[:, :2]
    )
    output[:, schema.r_gen_slice("root_orientation_6d")] = (
        quaternion_to_rotation_6d(canonical_root_quaternion)
    )

    hinge_joints = [joint for joint in schema.joints if joint.kind == JointKind.HINGE]
    if hinge_joints:
        qpos_indices = [joint.qpos_start for joint in hinge_joints]
        feature_indices = [int(joint.feature_start) for joint in hinge_joints]
        angles = qpos[:, qpos_indices]
        output[:, feature_indices] = np.sin(angles)
        output[:, np.asarray(feature_indices) + 1] = np.cos(angles)

    slide_joints = [joint for joint in schema.joints if joint.kind == JointKind.SLIDE]
    if slide_joints:
        output[:, [int(joint.feature_start) for joint in slide_joints]] = qpos[
            :, [joint.qpos_start for joint in slide_joints]
        ]

    for joint in schema.joints:
        if joint.kind != JointKind.BALL:
            continue
        feature_slice = joint.feature_slice
        if feature_slice is None:  # pragma: no cover - schema invariant
            raise RuntimeError(f"joint {joint.name} has no feature slice")
        output[:, feature_slice] = quaternion_to_rotation_6d(
            qpos[:, joint.qpos_slice]
        )

    return output, ReferenceAnchor(
        root_xy=root_position[0, :2],
        heading_quaternion=heading,
        fps=1.0,
    )


def project_positions_to_joint_limits(
    qpos: np.ndarray,
    schema: ReferenceSchema,
    tolerance: float = 0.0,
) -> tuple[np.ndarray, int, float, tuple[JointLimitProjection, ...]]:
    """Canonicalize hinge branches and project limited joints into range."""

    if tolerance < 0.0:
        raise ValueError("joint-limit tolerance must be non-negative")
    projected = np.asarray(qpos, dtype=np.float64).copy()
    if projected.ndim != 2 or projected.shape[1] != schema.nq:
        raise ValueError(
            f"qpos must have shape [T,{schema.nq}], got {projected.shape}"
        )

    violation_count = 0
    max_projection = 0.0
    projection_details = []
    for joint in schema.joints:
        if (
            not joint.limited
            or joint.kind not in (JointKind.HINGE, JointKind.SLIDE)
            or joint.range_min is None
            or joint.range_max is None
        ):
            continue
        values = projected[:, joint.qpos_start]
        if joint.kind == JointKind.HINGE:
            midpoint = 0.5 * (joint.range_min + joint.range_max)
            turns = np.round((midpoint - values) / (2.0 * np.pi))
            values = values + turns * (2.0 * np.pi)
        clipped = np.clip(values, joint.range_min, joint.range_max)
        correction = np.abs(clipped - values)
        projected_values = int(np.count_nonzero(correction > tolerance))
        joint_max_projection = float(np.max(correction))
        violation_count += projected_values
        max_projection = max(max_projection, joint_max_projection)
        if projected_values:
            projection_details.append(
                JointLimitProjection(
                    joint_name=joint.name,
                    value_count=projected_values,
                    max_correction=joint_max_projection,
                )
            )
        projected[:, joint.qpos_start] = clipped
    return projected, violation_count, max_projection, tuple(projection_details)


def decode_primary_reference(
    r_gen: np.ndarray,
    anchor: ReferenceAnchor,
    schema: ReferenceSchema,
) -> np.ndarray:
    r_gen = np.asarray(r_gen, dtype=np.float64)
    if r_gen.ndim != 2 or r_gen.shape[1] != schema.r_gen_dim:
        raise ValueError(
            f"r_gen must have shape [T,{schema.r_gen_dim}], got {r_gen.shape}"
        )
    if r_gen.shape[0] < 2:
        raise ValueError("at least two reference frames are required")
    if not np.isfinite(r_gen).all():
        raise ValueError("r_gen contains NaN or Inf")

    root = schema.root_joint
    qpos = np.zeros((r_gen.shape[0], schema.nq), dtype=np.float64)
    canonical_root = rotation_6d_to_quaternion(
        r_gen[:, schema.r_gen_slice("root_orientation_6d")]
    )
    root_quaternion = quaternion_multiply(
        np.broadcast_to(anchor.heading_quaternion, canonical_root.shape),
        canonical_root,
    )

    canonical_velocity = np.zeros((r_gen.shape[0], 3), dtype=np.float64)
    canonical_velocity[:, :2] = r_gen[
        :, schema.r_gen_slice("root_planar_velocity")
    ]
    world_velocity = rotate_vectors(
        np.broadcast_to(anchor.heading_quaternion, (r_gen.shape[0], 4)),
        canonical_velocity,
    )
    root_xy = np.empty((r_gen.shape[0], 2), dtype=np.float64)
    root_xy[0] = anchor.root_xy
    root_xy[1:] = anchor.root_xy + np.cumsum(
        world_velocity[:-1, :2] / anchor.fps,
        axis=0,
    )
    qpos[:, root.qpos_start : root.qpos_start + 2] = root_xy
    qpos[:, root.qpos_start + 2] = r_gen[
        :, schema.r_gen_slice("root_height")
    ][:, 0]
    qpos[:, root.qpos_start + 3 : root.qpos_start + 7] = root_quaternion

    hinge_joints = [joint for joint in schema.joints if joint.kind == JointKind.HINGE]
    if hinge_joints:
        feature_indices = np.asarray(
            [int(joint.feature_start) for joint in hinge_joints]
        )
        angles = np.arctan2(
            r_gen[:, feature_indices],
            r_gen[:, feature_indices + 1],
        )
        for index, joint in enumerate(hinge_joints):
            qpos[:, joint.qpos_start] = angles[:, index]

    slide_joints = [joint for joint in schema.joints if joint.kind == JointKind.SLIDE]
    if slide_joints:
        qpos[:, [joint.qpos_start for joint in slide_joints]] = r_gen[
            :, [int(joint.feature_start) for joint in slide_joints]
        ]

    for joint in schema.joints:
        if joint.kind != JointKind.BALL:
            continue
        feature_slice = joint.feature_slice
        if feature_slice is None:  # pragma: no cover - schema invariant
            raise RuntimeError(f"joint {joint.name} has no feature slice")
        qpos[:, joint.qpos_slice] = rotation_6d_to_quaternion(
            r_gen[:, feature_slice]
        )
    qpos = canonicalize_qpos_quaternions(qpos, schema)
    qpos, _, _, _ = project_positions_to_joint_limits(qpos, schema)
    return qpos


def pack_auxiliary_reference(
    qvel: np.ndarray,
    schema: ReferenceSchema,
) -> np.ndarray:
    qvel = np.asarray(qvel, dtype=np.float64)
    if qvel.ndim != 2 or qvel.shape[1] != schema.nv:
        raise ValueError(f"qvel must have shape [T,{schema.nv}], got {qvel.shape}")
    root = schema.root_joint
    output = np.empty((qvel.shape[0], schema.r_aux_dim), dtype=np.float64)
    output[:, schema.r_aux_slice("root_vertical_velocity")] = qvel[
        :, root.dof_start + 2 : root.dof_start + 3
    ]
    output[:, schema.r_aux_slice("root_angular_velocity")] = qvel[
        :, root.dof_start + 3 : root.dof_start + root.dof_width
    ]
    non_root_dof_indices = [
        dof
        for joint in schema.joints
        if joint.joint_id != schema.root_joint_id
        for dof in range(joint.dof_start, joint.dof_start + joint.dof_width)
    ]
    output[:, schema.r_aux_slice("joint_velocities")] = qvel[
        :, non_root_dof_indices
    ]
    if qvel.shape[0] == 1:
        phase = np.zeros((1, 1), dtype=np.float64)
    else:
        phase = np.linspace(0.0, 1.0, qvel.shape[0], dtype=np.float64)[:, None]
    output[:, schema.r_aux_slice("phase")] = phase
    return output


def count_joint_limit_violations(
    qpos: np.ndarray,
    schema: ReferenceSchema,
    tolerance: float,
) -> int:
    count = 0
    for joint in schema.joints:
        if (
            not joint.limited
            or joint.kind not in (JointKind.HINGE, JointKind.SLIDE)
            or joint.range_min is None
            or joint.range_max is None
        ):
            continue
        value = qpos[:, joint.qpos_start]
        count += int(
            np.count_nonzero(
                (value < joint.range_min - tolerance)
                | (value > joint.range_max + tolerance)
            )
        )
    return count
