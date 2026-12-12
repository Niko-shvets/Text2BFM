"""State and cumulative video export for inference_demo.ipynb.

The motion backend is the same FBcprMotion used by app.py. This module keeps
composition state outside the notebook cells so rerunning settings is harmless.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime
import json
from pathlib import Path
import random
from uuid import uuid4

import numpy as np


def _copy_state(state):
    return {key: np.asarray(state[key]).copy() for key in ("qpos", "qvel")}


@dataclass(frozen=True)
class _Segment:
    frames: tuple
    step_seconds: float
    metadata: dict


class NotebookMotionSession:
    def __init__(self, motion, output_root, video_fps=30, *, video_writer=None,
                 provenance=None):
        if type(video_fps) is not int or video_fps < 1:
            raise ValueError("video_fps must be a positive integer.")
        if video_writer is None:
            from tex2bfm.inference.video_utils import save_video_mp4
            video_writer = save_video_mp4
        self.motion = motion
        self.output_root = Path(output_root).expanduser().resolve()
        self.video_fps = video_fps
        self._write_video = video_writer
        self.provenance = dict(provenance or {})
        self.default_physics = motion.snapshot_physics()
        motion.env_controller.reset()
        self.initial_state = _copy_state(motion.get_state())
        self.current_state = _copy_state(self.initial_state)
        self.segments = ()
        self.output_dir = None

    def reset(self, restore_physics=True):
        """Start a new composition; leave already exported files on disk."""
        if restore_physics:
            self.motion.apply_physics(self.default_physics)
        self.motion.env_controller.reset(**_copy_state(self.initial_state))
        self.current_state = _copy_state(self.initial_state)
        self.segments = ()
        self.output_dir = None

    def _physics_profile(self, physics):
        # None explicitly means the captured environment default, not the value
        # left over by a previous segment.
        profile = replace(self.default_physics,
                          **{key: value for key, value in physics.items() if value is not None})
        for key in ("gravity", "wind"):
            value = getattr(profile, key)
            if value is not None:
                array = np.asarray(value, dtype=float)
                if array.shape != (3,) or not np.isfinite(array).all():
                    raise ValueError(f"{key} must contain three finite numbers.")
                profile = replace(profile, **{key: tuple(array.tolist())})
        for key in ("density", "viscosity", "timestep"):
            value = getattr(profile, key)
            if value is not None:
                if not np.isfinite(value) or value < 0 or (key == "timestep" and value == 0):
                    raise ValueError(f"Invalid {key}: {value}.")
                profile = replace(profile, **{key: float(value)})
        return profile

    def _video_frames(self, segments):
        # Each captured post-step frame represents one control interval. Exclude
        # the backend's initial frame to avoid a repeated frame at every join.
        # Resample by simulation time so changing timestep preserves MP4 speed.
        frames, end_times = [], []
        elapsed = 0.0
        for segment in segments:
            frames.extend(segment.frames)
            end_times.extend(elapsed + np.arange(1, len(segment.frames) + 1) * segment.step_seconds)
            elapsed += len(segment.frames) * segment.step_seconds
        count = max(1, int(np.floor(elapsed * self.video_fps + 0.5)))
        sample_times = (np.arange(count) + 0.5) / self.video_fps
        indices = np.searchsorted(end_times, sample_times, side="left")
        indices = np.minimum(indices, len(frames) - 1)
        return [frames[int(index)] for index in indices], elapsed

    def generate(self, prompt, seq_len=None, *, compose=False, physics=None,
                 seed=None, stop_on_done=False):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be non-empty.")
        if seq_len is not None and (type(seq_len) is not int or seq_len < 1):
            raise ValueError("seq_len must be a positive integer or None.")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError("seed must be an integer in [0, 2**32) or None.")
        profile = self._physics_profile(physics or {})
        append = bool(compose and self.segments)
        start = _copy_state(self.current_state if append else self.initial_state)
        old_state = _copy_state(self.motion.get_state())
        old_physics = self.motion.snapshot_physics()
        temporary_video = temporary_metadata = None
        try:
            self.motion.apply_physics(profile)
            actual_physics = self.motion.snapshot_physics()
            action_repeat = int(self.motion.env_controller.unwrapped.action_repeat)
            step_seconds = float(actual_physics.timestep) * action_repeat
            if not np.isfinite(step_seconds) or step_seconds <= 0:
                raise ValueError("The environment must expose a positive control timestep.")
            if seed is not None:
                import torch
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
            _, _, qposes, qvels, frames = self.motion.generate_motion(
                text=prompt.strip(), seq_len=seq_len,
                init_qpos=start["qpos"], init_qvel=start["qvel"],
                stop_on_done=stop_on_done, render=True, save_video=False,
            )
            steps = len(qposes)
            if steps == 0 or len(qvels) != steps or len(frames) != steps + 1:
                raise RuntimeError("Rollout must return one state and rendered frame per step.")
            final_state = _copy_state({"qpos": qposes[-1], "qvel": qvels[-1]})
            history = self.segments if append else ()
            start_seconds = sum(len(s.frames) * s.step_seconds for s in history)
            segment = _Segment(
                frames=tuple(np.asarray(frame).copy() for frame in frames[1:]),
                step_seconds=step_seconds,
                metadata=dict(index=len(history), prompt=prompt.strip(), seed=seed,
                              requested_steps=seq_len, actual_steps=steps,
                              start_seconds=start_seconds,
                              duration_seconds=steps * step_seconds,
                              sampling=dict(self.provenance.get("sampling", {})),
                              physics=asdict(actual_physics), stop_on_done=stop_on_done),
            )
            combined = (*history, segment)
            video_frames, duration = self._video_frames(combined)
            output_dir = self.output_dir if append else self.output_root / (
                datetime.now().strftime("sequence_%Y%m%d_%H%M%S_") + uuid4().hex[:8])
            output_dir.mkdir(parents=True, exist_ok=True)
            token = uuid4().hex
            temporary_video = output_dir / f".{token}.mp4"
            temporary_metadata = output_dir / f".{token}.json"
            video_path = output_dir / "full.mp4"
            metadata_path = output_dir / "segments.json"
            self._write_video(frames=video_frames, out_path=temporary_video, fps=self.video_fps)
            metadata = dict(
                video="full.mp4", video_fps=self.video_fps,
                video_frames=len(video_frames), duration_seconds=duration,
                provenance=self.provenance,
                segments=[s.metadata for s in combined],
            )
            temporary_metadata.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
            temporary_video.replace(video_path)
            temporary_metadata.replace(metadata_path)
        except Exception:
            # A failed generation/export must not destroy the previous composition.
            self.motion.apply_physics(old_physics)
            self.motion.env_controller.reset(**old_state)
            for path in (temporary_video, temporary_metadata):
                if path is not None:
                    path.unlink(missing_ok=True)
            raise
        self.segments = combined
        self.current_state = final_state
        self.output_dir = output_dir
        return dict(video_path=video_path, metadata_path=metadata_path,
                    segment_count=len(combined), segment_steps=steps,
                    total_steps=sum(len(s.frames) for s in combined),
                    video_frames=len(video_frames), duration_seconds=duration,
                    appended=append)
