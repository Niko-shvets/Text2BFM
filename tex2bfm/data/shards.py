"""Lazy shard reader and group/length sampler from physics-aware-motion-generation."""

from __future__ import annotations

import json
import math
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal, Sequence

import h5py
import numpy as np
from torch.utils.data import BatchSampler, Dataset


@dataclass(frozen=True, slots=True)
class LazyCacheRecord:
    record_id: str
    name: str
    npz_path: str
    text: str
    group: str
    shard: str
    local_index: int
    z_length: int
    ctxt_length: int
    split: str
    phases: tuple[tuple[int, int, str, int], ...] = ()

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LazyCacheRecord":
        return cls(
            record_id=str(payload["record_id"]),
            name=str(payload["name"]),
            npz_path=str(payload.get("npz_path", "")),
            text=str(payload.get("text", "")),
            group=str(payload.get("group", "unknown")),
            shard=str(payload["shard"]),
            local_index=int(payload["local_index"]),
            z_length=int(payload["z_length"]),
            ctxt_length=int(payload.get("ctxt_length", 0)),
            split=str(payload.get("split", "train")),
            phases=tuple(tuple(phase) for phase in payload.get("phases", ())),
        )


class LazyMotionShardDataset(Dataset):
    """Map-style dataset that keeps metadata in RAM and arrays on disk."""

    def __init__(
        self,
        cache_manifest_path: str | Path,
        split: Literal["train", "val"] | None = None,
        max_open_shards: int = 8,
        limit: int | None = None,
        include_optional_state: bool = False,
        required_z_representation: str | None = None,
        optional_state_fields: Sequence[str] | None = None,
        include_motion_embedding: bool = True,
        include_text_features: bool = True,
        groups: Sequence[str] | None = None,
        record_ids: Sequence[str] | None = None,
    ) -> None:
        if max_open_shards <= 0:
            raise ValueError("max_open_shards must be positive")
        if limit is not None and limit <= 0:
            raise ValueError("limit must be positive or None")

        self.cache_manifest_path = Path(cache_manifest_path).expanduser().resolve()
        self.cache_dir = self.cache_manifest_path.parent
        self.split = split
        self.max_open_shards = int(max_open_shards)
        self.include_optional_state = bool(include_optional_state)
        available_state_fields = (
            "observation",
            "qpos",
            "qvel",
            "terminated",
            "truncated",
        )
        if optional_state_fields is None:
            self.optional_state_fields = (
                available_state_fields if self.include_optional_state else ()
            )
        else:
            unknown = set(optional_state_fields) - set(available_state_fields)
            if unknown:
                raise ValueError(f"unknown optional state fields: {sorted(unknown)}")
            self.optional_state_fields = tuple(optional_state_fields)
        self.include_motion_embedding = bool(include_motion_embedding)
        self.include_text_features = bool(include_text_features)
        self.groups = None if groups is None else frozenset(str(x) for x in groups)
        if self.groups is not None and not self.groups:
            raise ValueError("groups must contain at least one group name")
        self.record_ids = (
            None if record_ids is None else frozenset(str(x) for x in record_ids)
        )
        if self.record_ids is not None and not self.record_ids:
            raise ValueError("record_ids must contain at least one record id")
        self.required_z_representation = required_z_representation
        self.records = self._load_records(limit)
        if not self.records:
            raise RuntimeError(
                f"no records for split={split!r} in {self.cache_manifest_path}"
            )
        self._handles: OrderedDict[str, h5py.File] = OrderedDict()

    def _load_records(self, limit: int | None) -> list[LazyCacheRecord]:
        result = []
        with self.cache_manifest_path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = LazyCacheRecord.from_dict(json.loads(stripped))
                except Exception as exc:
                    raise ValueError(
                        f"{self.cache_manifest_path}:{line_number}: {exc}"
                    ) from exc
                if self.split is not None and record.split != self.split:
                    continue
                if self.groups is not None and record.group not in self.groups:
                    continue
                if self.record_ids is not None and record.record_id not in self.record_ids:
                    continue
                result.append(record)
                if limit is not None and len(result) >= limit:
                    break
        return result

    def __len__(self) -> int:
        return len(self.records)

    def _get_handle(self, shard_name: str) -> h5py.File:
        handle = self._handles.get(shard_name)
        if handle is not None:
            self._handles.move_to_end(shard_name)
            return handle

        path = self.cache_dir / shard_name
        handle = h5py.File(path, "r")
        if self.required_z_representation is not None:
            actual = handle.attrs.get("z_representation")
            if isinstance(actual, bytes):
                actual = actual.decode("utf-8", errors="replace")
            elif actual is not None:
                actual = str(actual)
            if actual != self.required_z_representation:
                handle.close()
                raise RuntimeError(
                    f"Cache shard {path} contains z_representation={actual!r}; "
                    f"training requires {self.required_z_representation!r}. "
                    "Rebuild the cache in a new empty directory."
                )
        self._handles[shard_name] = handle
        while len(self._handles) > self.max_open_shards:
            _, old_handle = self._handles.popitem(last=False)
            old_handle.close()
        return handle

    @staticmethod
    def _read_slice(handle: h5py.File, prefix: str, index: int) -> np.ndarray:
        offsets = handle[f"{prefix}_offsets"]
        start = int(offsets[index])
        end = int(offsets[index + 1])
        return handle[f"{prefix}_values"][start:end]

    def read_phases(self, record: LazyCacheRecord):
        phases = []
        for start, stop, shard, index in record.phases:
            handle = self._get_handle(shard)
            tokens = np.flatnonzero(self._read_slice(handle, "ctxt_mask", index))
            if not tokens.size:
                raise ValueError(f"{record.record_id}: phase text has no valid tokens")
            offset = int(handle["ctxt_offsets"][index])
            vector = handle["ctxt_values"][offset + tokens[-1]].astype(np.float32)
            norm = np.linalg.norm(vector)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError(f"{record.record_id}: invalid phase embedding")
            phases.append((start, stop, vector / norm))
        return phases

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[int(index)]
        handle = self._get_handle(record.shard)
        local_index = record.local_index

        item = {
            "z_length": record.z_length,
            "record_id": record.record_id,
            "motion_id": record.record_id,
            "task_name": record.name,
            "name": record.name,
            "text": record.text,
            "group": record.group,
            "npz_path": record.npz_path,
        }
        if self.include_motion_embedding:
            item["fb_traj_embedding"] = self._read_slice(
                handle, "z", local_index
            )
        if self.include_text_features:
            ctxt_mask = self._read_slice(
                handle, "ctxt_mask", local_index
            ).astype(np.bool_, copy=False)
            item.update(
                {
                    "ctxt_qwen": self._read_slice(handle, "ctxt", local_index),
                    "ctxt_mask": ctxt_mask,
                    "mask_qwen": ctxt_mask,
                    "vtxt": handle["vtxt"][local_index],
                }
            )

        for key in self.optional_state_fields:
            if f"{key}_values" in handle:
                item[key] = self._read_slice(handle, key, local_index)
        return item

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_handles"] = OrderedDict()
        return state

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class GroupLengthBatchSampler(BatchSampler):
    """Balanced group sampling while keeping similar motion lengths together."""

    def __init__(
        self,
        dataset: LazyMotionShardDataset,
        batch_size: int = 128,
        epoch_size: int | None = None,
        group_alpha: float = -0.3,
        length_boundaries: Sequence[int] = (64, 128, 192, 256, 384, 512, 768),
        drop_last: bool = True,
        seed: int = 42,
        num_replicas: int = 1,
        rank: int = 0,
        sampling_weights: Sequence[float] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if epoch_size is not None and epoch_size <= 0:
            raise ValueError("epoch_size must be positive or None")
        if num_replicas <= 0 or not 0 <= rank < num_replicas:
            raise ValueError("invalid distributed rank/replica configuration")

        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.epoch_size = int(epoch_size) if epoch_size is not None else len(dataset)
        self.group_alpha = float(group_alpha)
        self.length_boundaries = tuple(sorted(set(int(x) for x in length_boundaries)))
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.epoch = 0

        weights = None if sampling_weights is None else np.asarray(sampling_weights, dtype=np.float64)
        if weights is not None and (weights.shape != (len(dataset),)
                                    or not np.isfinite(weights).all() or (weights <= 0).any()):
            raise ValueError("sampling_weights must contain one finite positive weight per record")
        # Weighted sampling without replacement changes item marginals, and
        # removes the correction completely when a batch fills a whole bin.
        self.weighted_replacement = weights is not None

        group_counts: dict[str, int] = defaultdict(int)
        bins: dict[tuple[int, str], list[int]] = defaultdict(list)
        for index, record in enumerate(dataset.records):
            bucket = int(np.searchsorted(self.length_boundaries, record.z_length, side="left"))
            group_counts[record.group] += 1
            # One sampled batch reads from one shard. This is important for
            # 500k motions: otherwise a random batch may open 100+ HDF5 files.
            bins[(bucket, record.shard)].append(index)
        if not bins:
            raise RuntimeError("sampler received an empty dataset")

        self.bin_keys = tuple(sorted(bins))
        self.bin_indices = tuple(np.asarray(bins[key], dtype=np.int64) for key in self.bin_keys)
        self.bin_item_probabilities = []
        bin_masses = []
        # Desired p(group) is count(group)^(-alpha). Therefore every item in
        # that group gets weight count(group)^(-(alpha + 1)). Selecting a
        # shard/length bin by its total mass and then an item by its local mass
        # preserves exactly that marginal distribution while keeping I/O local.
        for indices in self.bin_indices:
            item_weights = weights[indices] if weights is not None else np.asarray(
                [
                    group_counts[dataset.records[int(index)].group]
                    ** (-(self.group_alpha + 1.0))
                    for index in indices
                ],
                dtype=np.float64,
            )
            bin_masses.append(float(item_weights.sum()))
            self.bin_item_probabilities.append(item_weights / item_weights.sum())
        self.bin_item_probabilities = tuple(self.bin_item_probabilities)
        self.bin_probabilities = np.asarray(bin_masses, dtype=np.float64)
        self.bin_probabilities /= self.bin_probabilities.sum()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        local_examples = math.ceil(self.epoch_size / self.num_replicas)
        if self.drop_last:
            return local_examples // self.batch_size
        return math.ceil(local_examples / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(
            self.seed + 1_000_003 * self.epoch + 10_007 * self.rank
        )
        batches = len(self)
        local_examples = math.ceil(self.epoch_size / self.num_replicas)
        for batch_index in range(batches):
            current_size = self.batch_size
            if not self.drop_last and batch_index == batches - 1:
                current_size = local_examples - batch_index * self.batch_size
            bin_index = int(rng.choice(len(self.bin_keys), p=self.bin_probabilities))
            candidates = self.bin_indices[bin_index]
            sampled = rng.choice(
                candidates,
                size=current_size,
                replace=self.weighted_replacement or len(candidates) < current_size,
                p=self.bin_item_probabilities[bin_index],
            )
            yield sampled.astype(np.int64).tolist()


class MixedBatchSampler:
    """Join two batches of local indices for a ConcatDataset."""

    def __init__(self, first, second, first_size):
        self.first, self.second, self.first_size = first, second, first_size

    def __iter__(self):
        for left, right in zip(self.first, self.second, strict=True):
            yield left + [self.first_size + index for index in right]

    def __len__(self):
        return len(self.first)
