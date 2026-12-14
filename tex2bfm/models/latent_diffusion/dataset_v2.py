"""Lazy access to the task groups of the TextMetamotivo DATASET_V2 file."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from torch.utils.data import Dataset

from tex2bfm.data.hdf5 import safe_decode_h5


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


class V2MotionDataset(Dataset):
    def __init__(self, path, records):
        self.path = Path(path)
        self.records = records
        self._file = None

    def __len__(self):
        return len(self.records)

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

    def group(self, record_id):
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        return self._file[record_id]

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __getstate__(self):
        return {**self.__dict__, "_file": None}


def open_dataset_v2(path, max_steps, schema, *, val_ratio, split_seed):
    records, skipped = index_dataset(path, max_steps, schema)
    sources = sorted({record.source for record in records})
    if len(sources) < 2:
        raise ValueError(f"{path} needs at least two compatible motion sources for train/val")
    count = max(1, min(len(sources) - 1, round(len(sources) * val_ratio)))
    val_sources = set(np.random.default_rng(split_seed).choice(sources, count, replace=False))
    train = [record for record in records if record.source not in val_sources]
    val = [record for record in records if record.source in val_sources]
    return V2MotionDataset(path, train), V2MotionDataset(path, val), skipped
