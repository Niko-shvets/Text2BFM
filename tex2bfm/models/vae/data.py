"""Read DATASET_V2 observations and cached text features for the semantic VAE."""

from collections import Counter
from dataclasses import dataclass

import h5py
import numpy as np

from tex2bfm.data.hdf5 import TaskH5Dataset, safe_decode_h5, split_motion_sources


@dataclass(frozen=True, slots=True)
class SemanticMotionRecord:
    record_id: str
    source: str
    group: str
    z_length: int
    shard: str = "dataset_v2"


class SemanticMotionDataset(TaskH5Dataset):
    def __init__(self, path, records, *, physical=False):
        super().__init__(path, records)
        self.physical = physical

    def __getitem__(self, index):
        record = self.records[index]
        handle = self.group(record.record_id)
        sample = dict(observation=handle["observation"][:record.z_length + 1],
                      ctxt_qwen=handle["ctxt_qwen"][()], vtxt=handle["vtxt"][()])
        if self.physical:
            sample.update(task_name=record.record_id, qpos=handle["qpos"][:record.z_length + 1],
                          qvel=handle["qvel"][:record.z_length + 1])
        if "mask_qwen" in handle:
            sample["mask_qwen"] = handle["mask_qwen"][()]
        return sample


def open_semantic_dataset_v2(path, max_steps, *, obs_dim, ctxt_dim, vtxt_dim, val_ratio, split_seed, physical=False):
    records, skipped = [], Counter()
    with h5py.File(path, "r") as handle:
        for record_id, group in handle.items():
            if not isinstance(group, h5py.Group):
                continue
            observation, context, vector = (group.get(key) for key in ("observation", "ctxt_qwen", "vtxt"))
            if not all(isinstance(field, h5py.Dataset) for field in (observation, context, vector)):
                skipped["missing_features"] += 1
                continue
            if observation.ndim != 2 or len(observation) < 2 or observation.shape[-1] != obs_dim:
                skipped["incompatible_observation"] += 1
                continue
            if context.ndim not in (1, 2) or not context.size or context.shape[-1] != ctxt_dim or vector.size != vtxt_dim:
                skipped["incompatible_text_features"] += 1
                continue
            mask = group.get("mask_qwen")
            if mask is not None and (not isinstance(mask, h5py.Dataset) or mask.size != context.size // ctxt_dim):
                skipped["incompatible_text_mask"] += 1
                continue
            if physical and any(key not in group or len(group[key]) != len(observation) for key in ("qpos", "qvel")):
                skipped["missing_physical_states"] += 1
                continue
            source = safe_decode_h5(group.get("source_file"))
            category = safe_decode_h5(group.get("group"))
            records.append(SemanticMotionRecord(record_id, str(source or record_id),
                                                str(category or "unknown"), min(len(observation) - 1, max_steps)))
    if not records:
        raise ValueError(f"{path} has no motions with compatible observations and Qwen/CLIP features: {dict(skipped)}")
    train, val = split_motion_sources(path, records, val_ratio=val_ratio, split_seed=split_seed)
    # Keep capped validation batches fixed without favoring the alphabetically first source.
    val = [val[index] for index in np.random.default_rng(split_seed).permutation(len(val))]
    return (SemanticMotionDataset(path, train, physical=physical),
            SemanticMotionDataset(path, val, physical=physical), dict(skipped))
