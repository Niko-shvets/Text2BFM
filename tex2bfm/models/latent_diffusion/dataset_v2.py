"""Lazy access to the task groups of the TextMetamotivo DATASET_V2 file."""

from collections import Counter
from dataclasses import dataclass

import h5py

from tex2bfm.data.hdf5 import TaskH5Dataset, safe_decode_h5, split_motion_sources


@dataclass(frozen=True)
class V2Record:
    record_id: str
    text: str
    group: str
    z_length: int
    source: str
    shard: str = "dataset_v2"


def index_dataset(path, max_steps, schema):
    records, skipped = [], Counter()
    with h5py.File(path, "r") as handle:
        for record_id, group in handle.items():
            if not isinstance(group, h5py.Group):
                continue
            if any(not isinstance(group.get(key), h5py.Dataset) for key in ("text", "observation", "qpos", "qvel")):
                skipped["missing_fields"] += 1
                continue
            obs = group["observation"]
            frames = obs.shape[0] if obs.ndim == 2 else 0
            if (frames < 2 or group["qpos"].shape != (frames, schema.nq)
                    or group["qvel"].shape != (frames, schema.nv)):
                skipped["invalid_shapes"] += 1
                continue
            if frames - 1 > max_steps:
                skipped["over_max_steps"] += 1
                continue
            text = safe_decode_h5(group["text"])
            if not isinstance(text, str) or not text.strip():
                skipped["no_caption"] += 1
                continue
            source = safe_decode_h5(group["source_file"]) if "source_file" in group else ""
            category = safe_decode_h5(group["group"]) if "group" in group else ""
            records.append(V2Record(record_id, text, str(category or "unknown"), frames - 1,
                                    str(source or record_id)))
    return records, dict(skipped)


class V2MotionDataset(TaskH5Dataset):
    def __getitem__(self, index):
        record = self.records[index]
        group = self.group(record.record_id)
        return {
            "record_id": record.record_id,
            "task_name": record.record_id,
            "text": record.text,
            "z_length": record.z_length,
            "observation": group["observation"][:],
            "qpos": group["qpos"][:],
            "qvel": group["qvel"][:],
            "dataset_v2": True,
        }


def open_dataset_v2(path, max_steps, schema, *, val_ratio, split_seed):
    records, skipped = index_dataset(path, max_steps, schema)
    train, val = split_motion_sources(path, records, val_ratio=val_ratio, split_seed=split_seed)
    return V2MotionDataset(path, train), V2MotionDataset(path, val), skipped
