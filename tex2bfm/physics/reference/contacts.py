from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from tex2bfm.physics.reference.consistency import finite_difference


@dataclass(frozen=True, slots=True)
class SupportPointConfig:
    name: str
    geom_names: tuple[str, ...]
    body_names: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ContactConfig:
    supports: tuple[SupportPointConfig, ...] = ()
    ground_geom_names: tuple[str, ...] = ("floor", "ground")
    enter_height: float = 0.035
    exit_height: float = 0.060
    enter_speed: float = 0.30
    exit_speed: float = 0.60
    min_on_frames: int = 2
    min_off_frames: int = 2
    require_all_supports: bool = True

    def __post_init__(self) -> None:
        thresholds = (
            self.enter_height,
            self.exit_height,
            self.enter_speed,
            self.exit_speed,
        )
        if not np.isfinite(thresholds).all() or any(
            value < 0.0 for value in thresholds
        ):
            raise ValueError(
                "contact height/speed thresholds must be finite and non-negative"
            )
        if self.enter_height > self.exit_height:
            raise ValueError("enter_height must not exceed exit_height")
        if self.enter_speed > self.exit_speed:
            raise ValueError("enter_speed must not exceed exit_speed")
        if self.min_on_frames <= 0 or self.min_off_frames <= 0:
            raise ValueError("contact debounce lengths must be positive")


def humenv_contact_config() -> ContactConfig:
    """Contact channels for HumEnv's bundled ``assets/robot.xml``."""

    return ContactConfig(
        supports=(
            SupportPointConfig("left_heel", ("L_Ankle",)),
            SupportPointConfig("left_toe", ("L_Toe",)),
            SupportPointConfig("right_heel", ("R_Ankle",)),
            SupportPointConfig("right_toe", ("R_Toe",)),
            SupportPointConfig("left_hand", ("L_Hand",), ("L_Hand",)),
            SupportPointConfig("right_hand", ("R_Hand",), ("R_Hand",)),
        )
    )


@dataclass(frozen=True, slots=True)
class ResolvedSupportPoint:
    name: str
    geom_id: int
    body_id: int


@dataclass(slots=True)
class ContactFeatures:
    labels: np.ndarray
    mask: np.ndarray
    body_positions: np.ndarray
    body_velocities: np.ndarray
    support_positions: np.ndarray
    support_velocities: np.ndarray
    support_heights: np.ndarray
    transition_count: int


def _name_to_id(
    mujoco_module: Any,
    model: Any,
    object_name: str,
    candidates: tuple[str, ...],
) -> int:
    object_type = getattr(mujoco_module.mjtObj, f"mjOBJ_{object_name}")
    for candidate in candidates:
        object_id = int(mujoco_module.mj_name2id(model, object_type, candidate))
        if object_id >= 0:
            return object_id
    return -1


class ContactExtractor:
    def __init__(
        self,
        model: Any,
        data: Any,
        mujoco_module: Any,
        config: ContactConfig,
    ) -> None:
        self.model = model
        self.data = data
        self.mujoco = mujoco_module
        self.config = config
        self.ground_geom_ids = {
            geom_id
            for name in config.ground_geom_names
            if (
                geom_id := _name_to_id(
                    mujoco_module, model, "GEOM", (name,)
                )
            )
            >= 0
        }
        if not self.ground_geom_ids:
            raise ValueError(
                "none of the configured ground geoms exist: "
                f"{config.ground_geom_names}"
            )

        resolved: list[ResolvedSupportPoint] = []
        missing: list[str] = []
        geom_body_ids = np.asarray(model.geom_bodyid)
        for support in config.supports:
            geom_id = _name_to_id(
                mujoco_module, model, "GEOM", support.geom_names
            )
            body_id = _name_to_id(
                mujoco_module, model, "BODY", support.body_names
            )
            if geom_id < 0 and body_id >= 0:
                candidates = np.flatnonzero(geom_body_ids == body_id)
                if candidates.size:
                    geom_id = int(candidates[0])
            if geom_id < 0:
                missing.append(support.name)
                continue
            if body_id < 0:
                body_id = int(geom_body_ids[geom_id])
            resolved.append(
                ResolvedSupportPoint(
                    name=support.name,
                    geom_id=geom_id,
                    body_id=body_id,
                )
            )
        if missing and config.require_all_supports:
            raise ValueError(f"support geoms could not be resolved: {missing}")
        self.supports = tuple(resolved)

    @property
    def contact_names(self) -> tuple[str, ...]:
        return tuple(support.name for support in self.supports)

    def _collision_flags(self) -> np.ndarray:
        result = np.zeros(len(self.supports), dtype=np.bool_)
        support_by_geom = {
            support.geom_id: index for index, support in enumerate(self.supports)
        }
        for contact_index in range(int(self.data.ncon)):
            contact = self.data.contact[contact_index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if geom1 in self.ground_geom_ids and geom2 in support_by_geom:
                result[support_by_geom[geom2]] = True
            elif geom2 in self.ground_geom_ids and geom1 in support_by_geom:
                result[support_by_geom[geom1]] = True
        return result

    def _ground_plane(self) -> tuple[np.ndarray, np.ndarray]:
        ground_id = min(self.ground_geom_ids)
        point = np.asarray(self.data.geom_xpos[ground_id], dtype=np.float64)
        rotation = np.asarray(
            self.data.geom_xmat[ground_id], dtype=np.float64
        ).reshape(3, 3)
        normal = rotation[:, 2]
        return point, normal / np.linalg.norm(normal)

    def _support_radius_along(self, geom_id: int, normal: np.ndarray) -> float:
        geom_type = int(self.model.geom_type[geom_id])
        size = np.asarray(self.model.geom_size[geom_id], dtype=np.float64)
        rotation = np.asarray(
            self.data.geom_xmat[geom_id], dtype=np.float64
        ).reshape(3, 3)
        local_normal = rotation.T @ normal
        # mjtGeom values: sphere=2, capsule=3, ellipsoid=4, cylinder=5, box=6.
        if geom_type == 2:
            return float(size[0])
        if geom_type in (3, 5):
            radial = size[0] * np.linalg.norm(local_normal[:2])
            axial = size[1] * abs(local_normal[2])
            return float(radial + axial)
        if geom_type == 4:
            return float(np.linalg.norm(size[:3] * local_normal))
        if geom_type == 6:
            return float(np.sum(size[:3] * np.abs(local_normal)))
        return float(self.model.geom_rbound[geom_id])

    def _support_heights(self) -> np.ndarray:
        ground_point, ground_normal = self._ground_plane()
        heights = np.empty(len(self.supports), dtype=np.float64)
        for index, support in enumerate(self.supports):
            center = np.asarray(self.data.geom_xpos[support.geom_id])
            center_height = float(np.dot(center - ground_point, ground_normal))
            heights[index] = center_height - self._support_radius_along(
                support.geom_id, ground_normal
            )
        return heights

    def _apply_hysteresis(
        self,
        collisions: np.ndarray,
        heights: np.ndarray,
        speeds: np.ndarray,
    ) -> np.ndarray:
        frames, contacts = collisions.shape
        output = np.zeros((frames, contacts), dtype=np.bool_)
        for contact in range(contacts):
            state = False
            pending_state = False
            pending_frames = 0
            for frame in range(frames):
                if state:
                    candidate = bool(
                        collisions[frame, contact]
                        or (
                            heights[frame, contact] <= self.config.exit_height
                            and speeds[frame, contact] <= self.config.exit_speed
                        )
                    )
                    required = self.config.min_off_frames
                else:
                    candidate = bool(
                        collisions[frame, contact]
                        or (
                            heights[frame, contact] <= self.config.enter_height
                            and speeds[frame, contact] <= self.config.enter_speed
                        )
                    )
                    required = self.config.min_on_frames
                if candidate == state:
                    pending_state = state
                    pending_frames = 0
                else:
                    if candidate != pending_state:
                        pending_state = candidate
                        pending_frames = 1
                    else:
                        pending_frames += 1
                    if pending_frames >= required:
                        state = candidate
                        # The full run is known offline, so preserve the true
                        # event boundary instead of delaying labels by the
                        # debounce window.
                        run_start = max(0, frame - required + 1)
                        output[run_start : frame + 1, contact] = state
                        pending_frames = 0
                output[frame, contact] = state
        return output

    def extract(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        dt: float,
    ) -> ContactFeatures:
        frames = int(qpos.shape[0])
        body_positions = np.empty(
            (frames, int(self.model.nbody), 3), dtype=np.float64
        )
        support_positions = np.empty(
            (frames, len(self.supports), 3), dtype=np.float64
        )
        heights = np.empty((frames, len(self.supports)), dtype=np.float64)
        collisions = np.zeros((frames, len(self.supports)), dtype=np.bool_)

        original_qpos = np.asarray(self.data.qpos).copy()
        original_qvel = np.asarray(self.data.qvel).copy()
        try:
            for frame in range(frames):
                self.data.qpos[:] = qpos[frame]
                self.data.qvel[:] = qvel[frame]
                self.mujoco.mj_forward(self.model, self.data)
                body_positions[frame] = self.data.xpos
                support_positions[frame] = np.stack(
                    [
                        self.data.geom_xpos[support.geom_id]
                        for support in self.supports
                    ]
                )
                heights[frame] = self._support_heights()
                collisions[frame] = self._collision_flags()
        finally:
            self.data.qpos[:] = original_qpos
            self.data.qvel[:] = original_qvel
            self.mujoco.mj_forward(self.model, self.data)

        body_velocities = finite_difference(body_positions, dt)
        support_velocities = finite_difference(support_positions, dt)
        support_speeds = np.linalg.norm(support_velocities, axis=-1)
        labels = self._apply_hysteresis(collisions, heights, support_speeds)
        transitions = int(np.count_nonzero(labels[1:] != labels[:-1]))
        return ContactFeatures(
            labels=labels,
            mask=np.ones_like(labels, dtype=np.bool_),
            body_positions=body_positions,
            body_velocities=body_velocities,
            support_positions=support_positions,
            support_velocities=support_velocities,
            support_heights=heights,
            transition_count=transitions,
        )
