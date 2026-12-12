from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from tex2bfm._vendor.metamotivo.wrappers.humenvbench import GoalWrapper, TrackingWrapper

from tex2bfm.inference.humenv_controller import HumEnvConfig, HumEnvController, PhysicsProfile
from tex2bfm.inference.motion_generator import MotionGeneratorCore
from tex2bfm.inference.video_utils import save_video_mp4


class FBcprMotion:
    def __init__(
        self,
        model_path: str,
        metamativo_path: str,
        model_cfg_path: str,
        model_train_cfg_path: str,
        device: str,
        fb_model_specs: list[tuple[str, str]],
        local_files_only: bool = True,
        env_config: HumEnvConfig | None = None,
        *,
        separate_components: bool = False,
        vae_checkpoint_path: str | None = None,
        vae_config_path: str | None = None,
    ) -> None:
        self.device = device

        self.generator = MotionGeneratorCore(
            model_path=model_path,
            metamotivo_path=metamativo_path,
            model_cfg_path=model_cfg_path,
            model_train_cfg_path=model_train_cfg_path,
            device=device,
            fb_model_specs=fb_model_specs,
            local_files_only=local_files_only,
            separate_components=separate_components,
            vae_checkpoint_path=vae_checkpoint_path,
            vae_config_path=vae_config_path,
        )
        self.agent = self.generator.agent
        self.model_cfg = self.generator.model_cfg
        self.train_cfg = self.generator.train_cfg

        self.track_model = TrackingWrapper(model=self.agent)
        self.goal_model = GoalWrapper(model=self.agent)
        self.env_controller = HumEnvController(env_config or HumEnvConfig(device=device))
        self.converter = self.env_controller.converter
        self._last_rollout_skeleton: dict[str, Any] | None = None

    @property
    def env(self):
        return self.env_controller.env

    def encode_text(self, text: str):
        return self.generator.encode_text(text)

    def emb_preprocess(self, ctxt, ctxt_mask_arr, vtxt):
        return self.generator.emb_preprocess(ctxt, ctxt_mask_arr, vtxt)

    @torch.no_grad()
    def generate_z_sequence(self, text: str, seq_len: int | None = None):
        return self.generator.generate_z_sequence(text, seq_len)

    @torch.no_grad()
    def generate_z_sequence_from_emb(
        self,
        ctxt,
        ctxt_mask,
        vtxt,
        seq_len: int | None = None,
    ):
        return self.generator.generate_z_sequence_from_emb(
            ctxt=ctxt,
            ctxt_mask=ctxt_mask,
            vtxt=vtxt,
            seq_len=seq_len,
        )

    def get_state(self) -> dict[str, np.ndarray]:
        return self.env_controller.get_state()

    def set_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        self.env_controller.set_state(qpos=qpos, qvel=qvel)

    def snapshot_physics(self) -> PhysicsProfile:
        return self.env_controller.snapshot_physics()

    def get_skeleton_state(self) -> dict[str, Any]:
        return self.env_controller.get_skeleton_state()

    def get_last_rollout_skeleton(self) -> dict[str, Any] | None:
        if self._last_rollout_skeleton is None:
            return None
        return {
            "joint_names": list(self._last_rollout_skeleton["joint_names"]),
            "joint_parents": np.asarray(
                self._last_rollout_skeleton["joint_parents"],
                dtype=np.int32,
            ).copy(),
            "joint_positions": np.asarray(
                self._last_rollout_skeleton["joint_positions"],
                dtype=np.float32,
            ).copy(),
        }

    def apply_physics(self, profile: PhysicsProfile) -> None:
        self.env_controller.apply_physics(profile)

    def restore_default_physics(self) -> None:
        self.env_controller.restore_default_physics()

    def set_gravity(self, x: float, y: float, z: float) -> None:
        self.env_controller.set_gravity(x, y, z)

    def set_wind(self, x: float, y: float, z: float) -> None:
        self.env_controller.set_wind(x, y, z)

    def set_density(self, value: float) -> None:
        self.env_controller.set_density(value)

    def set_viscosity(self, value: float) -> None:
        self.env_controller.set_viscosity(value)

    def set_timestep(self, value: float) -> None:
        self.env_controller.set_timestep(value)

    def close(self) -> None:
        self._last_rollout_skeleton = None
        self.env_controller.close()

    def encode_goal_observation(self, goal_observation) -> torch.Tensor:
        goal_z = self.goal_model.goal_inference(goal_observation).reshape(-1)
        return self.agent.project_z(goal_z)

    def encode_goal_state(
        self,
        end_qpos: np.ndarray,
        end_qvel: np.ndarray | None = None,
    ) -> torch.Tensor:
        goal_observation = self.env_controller.get_proprio_observation_from_state(
            qpos=end_qpos,
            qvel=end_qvel,
        )
        return self.encode_goal_observation(goal_observation)

    def build_inbetween_z_sequence(
        self,
        text: str,
        end_qpos: np.ndarray,
        end_qvel: np.ndarray | None = None,
        seq_len: int | None = None,
        goal_blend_power: float = 1.0,
    ) -> torch.Tensor:
        text_z_seq = self.generate_z_sequence(text=text, seq_len=seq_len)
        goal_z = self.encode_goal_state(end_qpos=end_qpos, end_qvel=end_qvel)
        goal_z = goal_z.to(device=text_z_seq.device, dtype=text_z_seq.dtype)

        seq_length = int(text_z_seq.shape[0])
        weights = torch.linspace(
            0.0,
            1.0,
            steps=seq_length,
            device=text_z_seq.device,
            dtype=text_z_seq.dtype,
        ).unsqueeze(-1)
        if goal_blend_power != 1.0:
            weights = weights.pow(goal_blend_power)

        blended_z = (1.0 - weights) * text_z_seq + weights * goal_z.unsqueeze(0)
        return self.agent.project_z(blended_z)

    @staticmethod
    def _resolve_video_path(
        save_path: str | None,
        video_path: str | None,
    ) -> Path:
        if video_path is not None:
            return Path(video_path)
        if save_path is not None:
            return Path(save_path).with_suffix(".mp4")
        raise ValueError("save_video=True requires either video_path or save_path.")

    def roullout(
        self,
        z_seq,
        init_qpos: Optional[np.ndarray] = None,
        init_qvel: Optional[np.ndarray] = None,
        stop_on_done: bool = False,
        render: bool = False,
        save_path: Optional[str] = None,
        save_video: bool = False,
        video_path: Optional[str] = None,
        video_fps: int = 30,
        video_title: str | None = None,
    ):
        should_capture_frames = render or save_video
        frames = [self.env_controller.render()] if should_capture_frames else []
        qposes = []
        qvels = []
        translations = []
        poses = []
        joint_positions = []
        joint_names = self.env_controller.get_joint_names()
        joint_parents = self.env_controller.get_joint_parent_indices()

        observation, info = self.env_controller.reset(
            qpos=init_qpos,
            qvel=init_qvel,
        )

        for t in range(len(z_seq)):
            obs_t = torch.as_tensor(
                observation.reshape(1, -1),
                dtype=torch.float32,
                device=self.device,
            )

            action = self.track_model.act(
                obs=obs_t,
                z=z_seq[t:t + 1],
            ).ravel()

            observation, reward, terminated, truncated, info = self.env_controller.step(action)

            if should_capture_frames:
                frames.append(self.env_controller.render())

            qpos = np.asarray(info["qpos"]).copy()
            qvel = np.asarray(info["qvel"]).copy()
            pose72 = self.env_controller.get_pose72()
            joint_world_positions = self.env_controller.get_joint_world_positions()

            poses.append(pose72)
            qposes.append(qpos)
            qvels.append(qvel)
            translations.append(qpos[:3].copy())
            joint_positions.append(joint_world_positions)

            done = bool(np.asarray(terminated).any() or np.asarray(truncated).any())
            if stop_on_done and done:
                break

        if not poses:
            raise RuntimeError("Rollout produced zero frames.")

        poses = np.stack(poses, axis=0)
        translations = np.stack(translations, axis=0).astype(np.float32)
        joint_positions = np.stack(joint_positions, axis=0).astype(np.float32)
        betas = np.zeros(10, dtype=np.float32)
        self._last_rollout_skeleton = {
            "joint_names": list(joint_names),
            "joint_parents": np.asarray(joint_parents, dtype=np.int32),
            "joint_positions": joint_positions,
        }

        if save_path is not None:
            np.savez(
                save_path,
                poses=poses,
                trans=translations,
                betas=betas,
                mocap_framerate=30,
                gender="neutral",
            )

        if save_video:
            resolved_video_path = self._resolve_video_path(save_path, video_path)
            save_video_mp4(
                frames=frames,
                out_path=resolved_video_path,
                fps=video_fps,
                title=video_title,
            )

        return poses, translations, qposes, qvels, frames

    def generate_motion(
        self,
        text: str,
        seq_len: int | None = None,
        init_qpos: Optional[np.ndarray] = None,
        init_qvel: Optional[np.ndarray] = None,
        stop_on_done: bool = False,
        render: bool = False,
        save_path: Optional[str] = None,
        save_video: bool = False,
        video_path: Optional[str] = None,
        video_fps: int = 30,
        video_title: str | None = None,
    ):
        z_seq = self.generate_z_sequence(text, seq_len)
        if video_title is None and save_video:
            video_title = text

        return self.roullout(
            z_seq=z_seq,
            init_qpos=init_qpos,
            init_qvel=init_qvel,
            stop_on_done=stop_on_done,
            render=render,
            save_path=save_path,
            save_video=save_video,
            video_path=video_path,
            video_fps=video_fps,
            video_title=video_title,
        )

    def generate_motion_from_emb(
        self,
        ctxt,
        ctxt_mask,
        vtxt,
        seq_len: int | None = None,
        init_qpos: Optional[np.ndarray] = None,
        init_qvel: Optional[np.ndarray] = None,
        stop_on_done: bool = False,
        render: bool = False,
        save_path: Optional[str] = None,
        save_video: bool = False,
        video_path: Optional[str] = None,
        video_fps: int = 30,
        video_title: str | None = None,
    ):
        z_seq = self.generate_z_sequence_from_emb(
            ctxt=ctxt,
            ctxt_mask=ctxt_mask,
            vtxt=vtxt,
            seq_len=seq_len,
        )

        return self.roullout(
            z_seq=z_seq,
            init_qpos=init_qpos,
            init_qvel=init_qvel,
            stop_on_done=stop_on_done,
            render=render,
            save_path=save_path,
            save_video=save_video,
            video_path=video_path,
            video_fps=video_fps,
            video_title=video_title,
        )

    def generate_inbetween(
        self,
        text: str,
        end_qpos: np.ndarray,
        end_qvel: np.ndarray | None = None,
        seq_len: int | None = None,
        init_qpos: Optional[np.ndarray] = None,
        init_qvel: Optional[np.ndarray] = None,
        goal_blend_power: float = 1.0,
        stop_on_done: bool = False,
        render: bool = False,
        save_path: Optional[str] = None,
        save_video: bool = False,
        video_path: Optional[str] = None,
        video_fps: int = 30,
        video_title: str | None = None,
    ):
        z_seq = self.build_inbetween_z_sequence(
            text=text,
            end_qpos=end_qpos,
            end_qvel=end_qvel,
            seq_len=seq_len,
            goal_blend_power=goal_blend_power,
        )
        if video_title is None and save_video:
            video_title = text

        return self.roullout(
            z_seq=z_seq,
            init_qpos=init_qpos,
            init_qvel=init_qvel,
            stop_on_done=stop_on_done,
            render=render,
            save_path=save_path,
            save_video=save_video,
            video_path=video_path,
            video_fps=video_fps,
            video_title=video_title,
        )
