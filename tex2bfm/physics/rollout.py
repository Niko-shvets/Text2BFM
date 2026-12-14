"""Score executed HumEnv trajectories on the same time grid as their references."""

import numpy as np

from tex2bfm.physics.controller import BODY_NAMES, execute_context_batch
from tex2bfm.data.transitions import collate_online


def trajectory_loss(actual, reference, *, pelvis, numerical_failure=False):
    """Arrays contain the initial state at index zero. Missing steps each cost one."""
    actual_pos, actual_rotation = actual
    ref_pos, ref_rotation = reference
    horizon = len(ref_pos) - 1
    steps = len(actual_pos) - 1
    if not 0 <= steps <= horizon or horizon < 1:
        raise ValueError("Expected an initial frame and at most the reference horizon of executed steps")
    actual_pos = actual_pos[1:]
    ref_pos = ref_pos[1:steps + 1]
    actual_root = actual_pos[:, pelvis]
    ref_root = ref_pos[:, pelvis]
    pose_error = np.linalg.norm(
        (actual_pos - actual_root[:, None]) - (ref_pos - ref_root[:, None]), axis=-1
    ).mean(axis=1)
    root_error = np.linalg.norm(actual_root - ref_root, axis=-1)
    q_actual = actual_rotation[1:]
    q_ref = ref_rotation[1:steps + 1]
    rotation_norm = np.linalg.norm(q_actual, axis=-1) * np.linalg.norm(q_ref, axis=-1)
    if np.any(rotation_norm <= 0):
        raise ValueError("Trajectory contains a zero quaternion")
    cosine = np.abs(np.sum(q_actual * q_ref, axis=-1)) / rotation_norm
    rotation_error = 2 * np.arccos(np.clip(cosine, 0, 1))
    # Equal weight per component, with starting scales of 15 cm, 25 cm, and ~29 degrees.
    scaled = np.stack([pose_error / 0.15, root_error / 0.25, rotation_error / 0.5])
    frame_cost = (scaled / (1 + scaled)).mean(axis=0)
    if not np.isfinite(frame_cost).all():
        raise ValueError("Trajectory contains invalid positions or rotations")
    return {
        "rollout_loss": float((frame_cost.sum() + horizon - steps) / horizon + numerical_failure),
        "coverage": steps / horizon,
        "pose_m": float(pose_error.mean()) if steps else None,
        "root_m": float(root_error.mean()) if steps else None,
        "rotation_rad": float(rotation_error.mean()) if steps else None,
    }


class RolloutEvaluator:
    def __init__(self, env, agent, device, reference_fps, *, extra_envs=(), step_pool=None):
        import mujoco

        self.env, self.agent, self.device = env, agent, device
        self.envs, self.step_pool = (env, *extra_envs), step_pool
        self.model = env.unwrapped.model
        self.data = mujoco.MjData(self.model)
        self.fps = 1 / (self.model.opt.timestep * env.unwrapped.action_repeat)
        if not np.isclose(reference_fps, self.fps):
            raise ValueError(f"Reference FPS {reference_fps} differs from HumEnv FPS {self.fps}")
        if self.model.nu != agent.cfg.action_dim:
            raise ValueError("FB action width differs from HumEnv")
        self.body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in BODY_NAMES]
        roots = np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if min(self.body_ids) < 0 or len(roots) != 1:
            raise ValueError("Expected HumEnv's tracked bodies and a single free root")
        self.root_rotation = slice(int(self.model.jnt_qposadr[roots[0]]) + 3,
                                   int(self.model.jnt_qposadr[roots[0]]) + 7)

    def features(self, qpos):
        import mujoco

        positions = np.empty((len(qpos), len(self.body_ids), 3))
        for i, pose in enumerate(qpos):
            self.data.qpos[:] = pose
            mujoco.mj_kinematics(self.model, self.data)
            positions[i] = self.data.xpos[self.body_ids]
        return positions, qpos[:, self.root_rotation]

    def reference(self, record, max_steps):
        pose = np.asarray(record["qpos"], dtype=np.float64)
        velocity = np.asarray(record["qvel"], dtype=np.float64)
        if (pose.ndim != 2 or pose.shape[1] != self.model.nq or len(pose) < 2
                or velocity.shape != (len(pose), self.model.nv)
                or len(record["observation"]) != len(pose)):
            raise ValueError(f"Mismatched physical states or observations for {record['task_name']}")
        horizon = min(len(pose) - 1, max_steps)
        pose, velocity = pose[:horizon + 1], velocity[:horizon + 1]
        if not np.isfinite(pose).all() or not np.isfinite(velocity).all():
            raise ValueError(f"Non-finite reference states for {record['task_name']}")
        return (
            {"qpos": pose[0].copy(), "qvel": velocity[0].copy()},
            self.features(pose),
            horizon,
        )

    def sample(self, record, horizon, seed, *, guidance_scale=None, known_phases=False):
        import torch

        options = {}
        compression = 1
        if known_phases:
            compression = self.agent.vae_cfg.stride_t ** self.agent.vae_cfg.down_t
            batch = collate_online([record], max_len=horizon, compression=compression)
            options["phase_target"] = batch["phase_target"].to(self.device)
        else:
            batch = collate_online([{key: value for key, value in record.items() if key != "phases"}],
                                   max_len=horizon, compression=compression)
        return self.agent.sample_motion_latent(
            batch["vtxt"].to(self.device), batch["ctxt_qwen"].to(self.device),
            batch["ctxt_mask"].to(self.device), horizon,
            guidance_scale=guidance_scale,
            generator=torch.Generator(device=self.device).manual_seed(seed),
            **options,
        )

    def execute(self, latent, reference, seed):
        return self.execute_batch(latent, reference, seed)[0]

    def execute_batch(self, latents, reference, seed):
        horizon = reference[2]
        contexts = self.agent.decode_motion_contexts(latents, horizon).float().cpu().numpy()
        if contexts.shape != (len(latents), horizon, self.agent.cfg.archi.z_dim):
            raise ValueError("VAE did not decode exactly one FB context per planned step")
        return self._execute_context_batch(contexts, reference, seed)

    def execute_contexts(self, contexts, reference, seed):
        """Score explicit FB commands against the same reference as generated commands."""
        contexts = np.asarray(contexts, dtype=np.float32)
        if contexts.shape != (reference[2], self.agent.cfg.archi.z_dim):
            raise ValueError("Expected one FB context per planned step")
        return self._execute_context_batch(contexts[None], reference, seed)[0]

    def execute_context_batch(self, contexts, reference, seed):
        contexts = np.asarray(contexts, dtype=np.float32)
        if (contexts.ndim != 3 or contexts.shape[1:] != (reference[2], self.agent.cfg.archi.z_dim)
                or not 1 <= len(contexts) <= len(self.envs)):
            raise ValueError("Expected one context per step and one environment per rollout")
        return self._execute_context_batch(contexts, reference, seed)

    def _execute_context_batch(self, contexts, reference, seed):
        initial_state, target, horizon = reference
        executions = execute_context_batch(
            self.envs[:len(contexts)], self.agent, contexts, initial_state, self.device, seed,
            stop_on_invalid=True, step_pool=self.step_pool,
        )
        results = []
        for z, (actual, execution) in zip(contexts, executions):
            if execution["truncated"] and not execution["completed"] and not execution["numerical_failure"]:
                raise RuntimeError("HumEnv truncated the rollout before its requested horizon")
            if not np.allclose(actual["qpos"][0], initial_state["qpos"], atol=1e-5, rtol=0):
                raise RuntimeError("HumEnv did not reset to the reference pose")
            if not np.allclose(actual["qvel"][0], initial_state["qvel"], atol=1e-5, rtol=0):
                raise RuntimeError("HumEnv did not reset to the reference velocity")
            metrics = trajectory_loss(
                self.features(actual["qpos"]), target, pelvis=BODY_NAMES.index("Pelvis"),
                numerical_failure=execution["numerical_failure"],
            )
            results.append(({**metrics, **execution}, {**actual, "z": z}))
        return results
