from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Sequence

import numpy as np


REFERENCE_SCHEMA_VERSION = "reference-motion-v1"


class JointKind(str, Enum):
    FREE = "free"
    BALL = "ball"
    SLIDE = "slide"
    HINGE = "hinge"


_JOINT_LAYOUT = {
    # Values are fixed by MuJoCo's mjtJoint ABI.
    0: (JointKind.FREE, 7, 6),
    1: (JointKind.BALL, 4, 3),
    2: (JointKind.SLIDE, 1, 1),
    3: (JointKind.HINGE, 1, 1),
}


@dataclass(frozen=True, slots=True)
class JointSpec:
    joint_id: int
    name: str
    kind: JointKind
    qpos_start: int
    qpos_width: int
    dof_start: int
    dof_width: int
    feature_start: int | None
    feature_width: int
    limited: bool
    range_min: float | None
    range_max: float | None

    @property
    def qpos_slice(self) -> slice:
        return slice(self.qpos_start, self.qpos_start + self.qpos_width)

    @property
    def dof_slice(self) -> slice:
        return slice(self.dof_start, self.dof_start + self.dof_width)

    @property
    def feature_slice(self) -> slice | None:
        if self.feature_start is None:
            return None
        return slice(self.feature_start, self.feature_start + self.feature_width)


@dataclass(frozen=True, slots=True)
class ReferenceSchema:
    version: str
    model_hash: str
    nq: int
    nv: int
    root_joint_id: int
    joints: tuple[JointSpec, ...]
    r_gen_slices: dict[str, tuple[int, int]]
    r_aux_slices: dict[str, tuple[int, int]]
    contact_names: tuple[str, ...]
    body_names: tuple[str, ...]

    @property
    def root_joint(self) -> JointSpec:
        return self.joints[self.root_joint_id]

    @property
    def r_gen_dim(self) -> int:
        return max(end for _, end in self.r_gen_slices.values())

    @property
    def r_aux_dim(self) -> int:
        return max(end for _, end in self.r_aux_slices.values())

    @property
    def num_contacts(self) -> int:
        return len(self.contact_names)

    def r_gen_slice(self, name: str) -> slice:
        start, end = self.r_gen_slices[name]
        return slice(start, end)

    def r_aux_slice(self, name: str) -> slice:
        start, end = self.r_aux_slices[name]
        return slice(start, end)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "model_hash": self.model_hash,
            "nq": self.nq,
            "nv": self.nv,
            "root_joint_id": self.root_joint_id,
            "joints": [
                {
                    "joint_id": joint.joint_id,
                    "name": joint.name,
                    "kind": joint.kind.value,
                    "qpos_start": joint.qpos_start,
                    "qpos_width": joint.qpos_width,
                    "dof_start": joint.dof_start,
                    "dof_width": joint.dof_width,
                    "feature_start": joint.feature_start,
                    "feature_width": joint.feature_width,
                    "limited": joint.limited,
                    "range_min": joint.range_min,
                    "range_max": joint.range_max,
                }
                for joint in self.joints
            ],
            "r_gen_slices": self.r_gen_slices,
            "r_aux_slices": self.r_aux_slices,
            "contact_names": self.contact_names,
            "body_names": self.body_names,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


def _object_name(
    mujoco_module: Any,
    model: Any,
    object_kind: str,
    object_id: int,
) -> str:
    enum_value = getattr(mujoco_module.mjtObj, f"mjOBJ_{object_kind}")
    name = mujoco_module.mj_id2name(model, enum_value, object_id)
    return str(name) if name is not None else f"{object_kind.lower()}_{object_id}"


def _model_hash(
    model: Any,
    joint_names: Sequence[str],
    body_names: Sequence[str],
) -> str:
    digest = hashlib.sha256()
    digest.update(str(int(model.nq)).encode("ascii"))
    digest.update(str(int(model.nv)).encode("ascii"))
    digest.update("\0".join(joint_names).encode("utf-8"))
    digest.update("\0".join(body_names).encode("utf-8"))
    for field in (
        "jnt_type",
        "jnt_qposadr",
        "jnt_dofadr",
        "jnt_limited",
        "jnt_range",
        "jnt_axis",
        "jnt_pos",
        "body_parentid",
        "body_pos",
        "body_quat",
        "body_ipos",
        "body_iquat",
        "body_mass",
        "body_inertia",
        "geom_bodyid",
        "geom_type",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_friction",
        "geom_contype",
        "geom_conaffinity",
        "site_bodyid",
        "site_pos",
        "site_quat",
        "site_size",
    ):
        value = getattr(model, field, None)
        if value is not None:
            array = np.ascontiguousarray(np.asarray(value))
            digest.update(field.encode("ascii"))
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
            digest.update(array.tobytes())
    return digest.hexdigest()[:20]


def build_reference_schema(
    model: Any,
    mujoco_module: Any,
    contact_names: Sequence[str] = (),
    version: str = REFERENCE_SCHEMA_VERSION,
    name_resolver: Callable[[Any, Any, str, int], str] | None = None,
) -> ReferenceSchema:
    """Derive every qpos/qvel address from an ``MjModel``.

    The builder deliberately does not assume that the free joint is stored in
    ``qpos[:7]``. Exactly one free joint is currently required because the
    reference contract has one floating root.
    """

    resolve = name_resolver or _object_name
    joint_names = [
        resolve(mujoco_module, model, "JOINT", joint_id)
        for joint_id in range(int(model.njnt))
    ]
    body_names = [
        resolve(mujoco_module, model, "BODY", body_id)
        for body_id in range(int(model.nbody))
    ]

    root_ids = [
        joint_id
        for joint_id, value in enumerate(np.asarray(model.jnt_type))
        if int(value) == 0
    ]
    if len(root_ids) != 1:
        raise ValueError(
            "reference motion requires exactly one free root joint; "
            f"found {len(root_ids)}"
        )
    root_joint_id = root_ids[0]

    r_gen_slices: dict[str, tuple[int, int]] = {}
    feature_offset = 0
    for name, width in (
        ("root_height", 1),
        ("root_planar_velocity", 2),
        ("root_orientation_6d", 6),
    ):
        r_gen_slices[name] = (feature_offset, feature_offset + width)
        feature_offset += width

    joints: list[JointSpec] = []
    for joint_id, name in enumerate(joint_names):
        type_id = int(model.jnt_type[joint_id])
        if type_id not in _JOINT_LAYOUT:
            raise ValueError(f"unsupported MuJoCo joint type {type_id} for {name}")
        kind, qpos_width, dof_width = _JOINT_LAYOUT[type_id]
        qpos_start = int(model.jnt_qposadr[joint_id])
        dof_start = int(model.jnt_dofadr[joint_id])
        limited = bool(model.jnt_limited[joint_id])
        range_min = range_max = None
        if limited and kind in (JointKind.HINGE, JointKind.SLIDE):
            range_min = float(model.jnt_range[joint_id, 0])
            range_max = float(model.jnt_range[joint_id, 1])

        feature_start: int | None = None
        feature_width = 0
        if joint_id != root_joint_id:
            feature_width = {
                JointKind.BALL: 6,
                JointKind.HINGE: 2,
                JointKind.SLIDE: 1,
            }.get(kind, 0)
            if feature_width == 0:
                raise ValueError(f"non-root free joint is not supported: {name}")
            feature_start = feature_offset
            r_gen_slices[f"joint/{name}"] = (
                feature_offset,
                feature_offset + feature_width,
            )
            feature_offset += feature_width

        joints.append(
            JointSpec(
                joint_id=joint_id,
                name=name,
                kind=kind,
                qpos_start=qpos_start,
                qpos_width=qpos_width,
                dof_start=dof_start,
                dof_width=dof_width,
                feature_start=feature_start,
                feature_width=feature_width,
                limited=limited,
                range_min=range_min,
                range_max=range_max,
            )
        )

    root = joints[root_joint_id]
    non_root_dofs = sum(
        joint.dof_width for joint in joints if joint.joint_id != root_joint_id
    )
    aux_offset = 0
    r_aux_slices: dict[str, tuple[int, int]] = {}
    for name, width in (
        ("root_vertical_velocity", 1),
        ("root_angular_velocity", root.dof_width - 3),
        ("joint_velocities", non_root_dofs),
        ("phase", 1),
    ):
        r_aux_slices[name] = (aux_offset, aux_offset + width)
        aux_offset += width

    return ReferenceSchema(
        version=version,
        model_hash=_model_hash(model, joint_names, body_names),
        nq=int(model.nq),
        nv=int(model.nv),
        root_joint_id=root_joint_id,
        joints=tuple(joints),
        r_gen_slices=r_gen_slices,
        r_aux_slices=r_aux_slices,
        contact_names=tuple(str(name) for name in contact_names),
        body_names=tuple(body_names),
    )
