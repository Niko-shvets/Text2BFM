from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from gymnasium.wrappers import FlattenObservation, TransformObservation

os.environ.setdefault("MUJOCO_GL", "egl")

from humenv import make_humenv

from tex2bfm.physics.converter import HumenvSMPLConverter
from tex2bfm.physics.skeleton import body_ids, joint_names


@dataclass(slots=True)
class PhysicsProfile:
    gravity: tuple[float, float, float] | None = None
    wind: tuple[float, float, float] | None = None
    density: float | None = None
    viscosity: float | None = None
    timestep: float | None = None


@dataclass(slots=True)
class HumEnvConfig:
    device: str
    num_envs: int = 1
    state_init: str = "Default"
    env_kwargs: dict[str, Any] = field(default_factory=dict)


class HumEnvController:
    def __init__(self, config: HumEnvConfig) -> None:
        self.config = config
        self.env = self._build_env()
        self.converter = HumenvSMPLConverter()
        self._default_physics = self.snapshot_physics()

    def _build_env(self):
        def transform_obs_wrapper(env):
            return TransformObservation(
                env,
                lambda obs: torch.as_tensor(
                    obs.reshape(1, -1),
                    dtype=torch.float32,
                    device=self.config.device,
                ),
                env.observation_space,
            )

        env, _ = make_humenv(
            num_envs=self.config.num_envs,
            wrappers=[FlattenObservation, transform_obs_wrapper],
            state_init=self.config.state_init,
            **self.config.env_kwargs,
        )
        return env

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def reset(
        self,
        qpos: np.ndarray | None = None,
        qvel: np.ndarray | None = None,
    ):
        if qpos is None and qvel is None:
            return self.env.reset()
        options: dict[str, np.ndarray] = {}
        if qpos is not None:
            options["qpos"] = qpos
        if qvel is not None:
            options["qvel"] = qvel
        return self.env.reset(options=options)

    def step(self, action):
        return self.env.step(action)

    def render(self):
        return self.env.render()

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()

    def set_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        self.unwrapped.set_physics(qpos=qpos, qvel=qvel)

    def get_state(self) -> dict[str, np.ndarray]:
        return {
            "qpos": self.get_qpos(),
            "qvel": self.get_qvel(),
        }

    def get_qpos(self) -> np.ndarray:
        return self.unwrapped.data.qpos.copy()

    def get_qvel(self) -> np.ndarray:
        return self.unwrapped.data.qvel.copy()

    def get_root_translation(self) -> np.ndarray:
        return self.get_qpos()[:3].copy()

    def get_proprio_observation(self) -> np.ndarray:
        observation = self.unwrapped.get_obs()
        if isinstance(observation, dict):
            if "proprio" not in observation:
                raise KeyError("Expected 'proprio' in env.unwrapped.get_obs().")
            observation = observation["proprio"]
        return np.asarray(observation).copy()

    def get_proprio_observation_from_state(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray | None = None,
    ) -> np.ndarray:
        state = self.get_state()
        goal_qvel = np.zeros_like(state["qvel"]) if qvel is None else qvel
        try:
            self.set_state(qpos=qpos, qvel=goal_qvel)
            return self.get_proprio_observation()
        finally:
            self.set_state(qpos=state["qpos"], qvel=state["qvel"])

    def get_pose72(self) -> np.ndarray:
        u = self.unwrapped
        return self.converter.mujoco_bodies_to_smpl_pose72(u.model, u.data).astype(np.float32)

    def get_joint_names(self) -> list[str]:
        return list(joint_names)

    def get_joint_parent_indices(self) -> np.ndarray:
        parent_body_ids = np.asarray(
            self.unwrapped.model.body_parentid[body_ids],
            dtype=np.int32,
        )
        local_indices = {int(body_id): index for index, body_id in enumerate(body_ids.tolist())}
        parents = np.asarray(
            [local_indices.get(int(parent_body_id), -1) for parent_body_id in parent_body_ids],
            dtype=np.int32,
        )
        if parents.size:
            parents[0] = -1
        return parents

    def get_joint_world_positions(self) -> np.ndarray:
        return np.asarray(self.unwrapped.data.xpos[body_ids], dtype=np.float32).copy()

    def get_skeleton_state(self) -> dict[str, Any]:
        return {
            "joint_names": self.get_joint_names(),
            "joint_parents": self.get_joint_parent_indices(),
            "joint_positions": self.get_joint_world_positions(),
            "root_translation": self.get_root_translation().astype(np.float32),
            "pose72": self.get_pose72(),
        }

    def _read_opt_vector(self, name: str) -> tuple[float, float, float] | None:
        opt = self.unwrapped.model.opt
        if not hasattr(opt, name):
            return None
        value = getattr(opt, name)
        return tuple(float(x) for x in value)

    def _read_opt_scalar(self, name: str) -> float | None:
        opt = self.unwrapped.model.opt
        if not hasattr(opt, name):
            return None
        return float(getattr(opt, name))

    def _set_opt_vector(self, name: str, values: tuple[float, float, float]) -> None:
        opt = self.unwrapped.model.opt
        if not hasattr(opt, name):
            raise AttributeError(f"MuJoCo model.opt has no attribute {name!r}.")
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape != (3,):
            raise ValueError(f"{name} must be a 3D vector, got shape {arr.shape}.")
        getattr(opt, name)[:] = arr

    def _set_opt_scalar(self, name: str, value: float) -> None:
        opt = self.unwrapped.model.opt
        if not hasattr(opt, name):
            raise AttributeError(f"MuJoCo model.opt has no attribute {name!r}.")
        setattr(opt, name, float(value))

    def snapshot_physics(self) -> PhysicsProfile:
        return PhysicsProfile(
            gravity=self._read_opt_vector("gravity"),
            wind=self._read_opt_vector("wind"),
            density=self._read_opt_scalar("density"),
            viscosity=self._read_opt_scalar("viscosity"),
            timestep=self._read_opt_scalar("timestep"),
        )

    def apply_physics(self, profile: PhysicsProfile) -> None:
        if profile.gravity is not None:
            self._set_opt_vector("gravity", profile.gravity)
        if profile.wind is not None:
            self._set_opt_vector("wind", profile.wind)
        if profile.density is not None:
            self._set_opt_scalar("density", profile.density)
        if profile.viscosity is not None:
            self._set_opt_scalar("viscosity", profile.viscosity)
        if profile.timestep is not None:
            self._set_opt_scalar("timestep", profile.timestep)

    def restore_default_physics(self) -> None:
        self.apply_physics(self._default_physics)

    def set_gravity(self, x: float, y: float, z: float) -> None:
        self._set_opt_vector("gravity", (x, y, z))

    def set_wind(self, x: float, y: float, z: float) -> None:
        self._set_opt_vector("wind", (x, y, z))

    def set_density(self, value: float) -> None:
        self._set_opt_scalar("density", value)

    def set_viscosity(self, value: float) -> None:
        self._set_opt_scalar("viscosity", value)

    def set_timestep(self, value: float) -> None:
        self._set_opt_scalar("timestep", value)
