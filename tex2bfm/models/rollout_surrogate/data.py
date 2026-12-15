"""Build transition-aligned R targets from recorded or reference trajectories."""

from functools import cached_property

import numpy as np
import torch

from tex2bfm.physics.reference import ReferenceMotionBuilder, ReferenceMotionBuilderConfig
from tex2bfm.data.transitions import collate_online


class ReferenceCollator:
    def __init__(self, fps):
        self.fps = fps

    @cached_property
    def builder(self):
        # Created on first use in each DataLoader worker.
        return ReferenceMotionBuilder.from_humenv(ReferenceMotionBuilderConfig(fps=self.fps, mode="fast"))

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("builder", None)
        return state

    def close(self):
        builder = self.__dict__.pop("builder", None)
        if builder is not None and builder.environment is not None:
            builder.environment.close()

    def encode(self, qpos, qvel):
        """R[t] describes the state after command t and its incoming planar step."""
        schema = self.builder.schema
        if (qpos.ndim != 2 or qpos.shape[1] != schema.nq or not len(qpos)
                or qvel.shape != (len(qpos), schema.nv)
                or not np.isfinite(qpos).all() or not np.isfinite(qvel).all()):
            raise ValueError("Expected finite qpos/qvel with the same number of states")
        if len(qpos) == 1:
            return np.empty((0, schema.r_gen_dim), dtype=np.float32)
        reference = self.builder.build(qpos, qvel).r_gen
        result = reference[1:].copy()
        # In physics, velocity at frame t integrates to position at frame t+1.
        # Keep that displacement with the post-step pose, including the first step.
        planar = schema.r_gen_slice("root_planar_velocity")
        result[:, planar] = reference[:-1, planar]
        return result

    def rollout_batch(self, clips):
        variants = [variant for clip in clips for variant in clip]
        time = max(len(z) for z, _, _ in variants)
        schema = self.builder.schema
        z_dim = variants[0][0].shape[-1]
        contexts = torch.zeros((len(variants), time, z_dim))
        reference = torch.zeros((len(variants), time, schema.r_gen_dim))
        command_mask = torch.zeros(contexts.shape[:2], dtype=torch.bool)
        frame_mask = torch.zeros_like(command_mask)
        initial = torch.empty((len(variants), schema.nq + schema.nv))
        for i, (z, qpos, qvel) in enumerate(variants):
            if z.shape != (len(z), z_dim) or not len(z) or not np.isfinite(z).all():
                raise ValueError("Expected finite FB contexts with a consistent width")
            target = self.encode(qpos, qvel)
            if len(target) > len(z):
                raise ValueError("A rollout has more transitions than commands")
            contexts[i, :len(z)] = torch.from_numpy(z)
            reference[i, :len(target)] = torch.from_numpy(target)
            command_mask[i, :len(z)] = True
            frame_mask[i, :len(target)] = True
            initial[i] = torch.from_numpy(np.concatenate((qpos[0], qvel[0])))

        # Batch indices of baseline/selected rollouts for comparison on held-out clips.
        pairs = []
        i = 0
        for clip in clips:
            if len(clip) == 2:
                pairs.append((i, i + 1))
            i += len(clip)
        return dict(z=contexts, reference=reference, command_mask=command_mask, frame_mask=frame_mask,
                    initial_state=initial, pairs=torch.tensor(pairs, dtype=torch.long).reshape(-1, 2))

    def generator_batch(self, samples, max_len, compression, *, include_text_features=True):
        batch = collate_online(samples, max_len=max_len, compression=compression,
                               include_text_features=include_text_features)
        return self.add_generator_targets(batch, samples)

    def add_generator_targets(self, batch, samples, *, max_samples=None):
        schema = self.builder.schema
        batch["reference"] = torch.zeros((*batch["mask"].shape, schema.r_gen_dim))
        batch["reference_mask"] = torch.zeros_like(batch["mask"])
        batch["initial_state"] = torch.zeros((len(samples), schema.nq + schema.nv))
        lengths = batch["mask"].sum(1).tolist()
        indices = range(len(samples))
        if max_samples is not None and max_samples < len(samples):
            indices = np.linspace(0, len(samples) - 1, num=max_samples, dtype=int)
        for i in indices:
            sample, length = samples[i], lengths[i]
            if "qpos" not in sample or "qvel" not in sample:
                continue
            qpos, qvel = np.asarray(sample["qpos"]), np.asarray(sample["qvel"])
            if len(qpos) != len(sample["observation"]) or len(qvel) != len(qpos):
                raise ValueError(f"Misaligned qpos/qvel/observation for {sample['task_name']}")
            target = self.encode(qpos[:length + 1], qvel[:length + 1])
            batch["reference"][i, :length] = torch.from_numpy(target)
            batch["reference_mask"][i, :length] = True
            batch["initial_state"][i] = torch.from_numpy(np.concatenate((qpos[0], qvel[0])))
        return batch
