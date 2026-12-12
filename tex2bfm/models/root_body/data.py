"""Read canonical poses and phase labels from the existing Bones cache."""

import numpy as np
import torch

from tex2bfm.physics.reference.consistency import encode_primary_reference, project_positions_to_joint_limits
from tex2bfm.data.shards import LazyMotionShardDataset


class MotionDataset(LazyMotionShardDataset):
    def __init__(self, manifest, split, schema, fps, heading_base, max_steps, *, load_phases):
        super().__init__(manifest, split=split, include_motion_embedding=False, include_text_features=False)
        self.records = [record for record in self.records if 1 <= record.z_length <= max_steps]
        if not self.records:
            raise ValueError(f"No {split} motions fit {max_steps} steps")
        self.schema, self.fps, self.heading_base = schema, fps, heading_base
        self.load_phases = load_phases

    def motion(self, index):
        record = self.records[index]
        handle = self._get_handle(record.shard)
        qpos = self._read_slice(handle, "qpos", record.local_index)
        if qpos.shape != (record.z_length + 1, self.schema.nq) or not np.isfinite(qpos).all():
            raise ValueError(f"{record.record_id}: expected z_length + 1 finite HumEnv poses")
        qpos, _, _, _ = project_positions_to_joint_limits(qpos, self.schema)
        root = self.schema.root_joint
        # r_gen integrates the outgoing velocity to reach the next position.
        xy = qpos[:, root.qpos_start:root.qpos_start + 2]
        velocity = np.zeros((len(qpos), self.schema.nv))
        planar = slice(root.dof_start, root.dof_start + 2)
        velocity[:-1, planar] = np.diff(xy, axis=0) * self.fps
        velocity[-1, planar] = velocity[-2, planar]
        motion, _ = encode_primary_reference(qpos, velocity, self.schema, self.heading_base)
        return motion.astype(np.float32)

    def __getitem__(self, index):
        record = self.records[index]
        handle = self._get_handle(record.shard)
        tokens = self._read_slice(handle, "ctxt", record.local_index)
        mask = self._read_slice(handle, "ctxt_mask", record.local_index).astype(bool)
        if tokens.ndim != 2 or mask.shape != (len(tokens),) or not mask.any():
            raise ValueError(f"{record.record_id}: invalid cached Qwen tokens or mask")
        phases = self.read_phases(record) if self.load_phases else []
        return self.motion(index), tokens[mask], phases


def collate(samples):
    """Keep the initial pose at frame zero. Phase [a,b) labels target frames [a+1,b+1)."""
    batch = len(samples)
    frames = max(len(motion) for motion, _, _ in samples)
    tokens = max(len(text) for _, text, _ in samples)
    num_phases = max(1, max(len(phases) for _, _, phases in samples))
    motion_dim, text_dim = samples[0][0].shape[-1], samples[0][1].shape[-1]
    result = {
        "motion": np.zeros((batch, frames, motion_dim), np.float32),
        "motion_mask": np.zeros((batch, frames), bool),
        "text": np.zeros((batch, tokens, text_dim), np.float32),
        "text_mask": np.zeros((batch, tokens), bool),
        "phase_vectors": np.zeros((batch, num_phases, text_dim), np.float32),
        "phase_spans": np.zeros((batch, num_phases, 2), np.int64),
        "phase_ids": np.full((batch, frames), -1, np.int64),
        "phase_weights": np.zeros((batch, frames), np.float32),
    }
    for i, (motion, text, phases) in enumerate(samples):
        result["motion"][i, :len(motion)] = motion
        result["motion_mask"][i, :len(motion)] = True
        result["text"][i, :len(text)] = text
        result["text_mask"][i, :len(text)] = True
        # For an unsegmented clip, supervise displacement over the whole motion.
        result["phase_spans"][i, 0] = (0, len(motion) - 1)
        for j, (start, stop, vector) in enumerate(phases):
            if not 0 <= start < stop < len(motion):
                raise ValueError("Phase interval falls outside the motion")
            result["phase_vectors"][i, j] = vector
            result["phase_spans"][i, j] = (start, stop)
            result["phase_ids"][i, start + 1:stop + 1] = j
            result["phase_weights"][i, start + 1:stop + 1] = 1 / (stop - start)
    return {key: torch.from_numpy(value) for key, value in result.items()}
