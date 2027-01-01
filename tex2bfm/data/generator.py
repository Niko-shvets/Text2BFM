"""Adapt the physics cache to the pointwise FB generator trainer."""

from functools import cached_property
import posixpath

import h5py
import numpy as np

from tex2bfm.data.shards import LazyMotionShardDataset


class GeneratorShardDataset(LazyMotionShardDataset):
    def __init__(self, manifest, split, max_frames, *, load_phases=False, include_text_features=True):
        super().__init__(manifest, split=split, include_motion_embedding=False,
                         include_text_features=include_text_features,
                         optional_state_fields=("observation", "qpos", "qvel"))
        self.max_frames = max_frames
        self.load_phases = load_phases

    @cached_property
    def environment(self):
        from humenv import HumEnv

        return HumEnv(state_init="Default", render_mode=None)

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["shard"] = self.records[int(index)].shard
        name = item["task_name"] = item["record_id"]
        fields = [key for key in ("observation", "qpos", "qvel") if key in item]
        lengths = {len(item[key]) for key in fields}
        if len(lengths) != 1 or min(lengths) < 2:
            raise ValueError(f"{name}: expected at least two aligned states")
        for key in fields:
            item[key] = item[key][:self.max_frames]

        if "observation" not in item:
            env = self.environment
            env.reset(seed=0)
            observations = []
            # Same state-to-proprio path as the physics cache processor.
            for qpos, qvel in zip(item["qpos"], item["qvel"]):
                env.set_physics(qpos=qpos, qvel=qvel)
                observations.append(np.asarray(env.get_obs()["proprio"], dtype=np.float32).copy())
            item["observation"] = np.stack(observations)
        if self.load_phases:
            record = self.records[int(index)]
            if record.phases and len(item["observation"]) - 1 != record.z_length:
                raise ValueError(f"{name}: phase labels require the complete motion")
            item["phases"] = self.read_phases(record)
        return item

    def close(self):
        try:
            super().close()
        finally:
            env = self.__dict__.pop("environment", None)
            if env is not None:
                env.close()

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("environment", None)
        return state


def open_generator_datasets(manifest, max_frames, *, load_phases=False, include_text_features=True,
                            show_progress=False):
    options = dict(load_phases=load_phases, include_text_features=include_text_features)
    train = GeneratorShardDataset(manifest, "train", max_frames, **options)
    if show_progress:
        print(f"Manifest · {len(train)} train records · reading val", flush=True)
    val = GeneratorShardDataset(manifest, "val", max_frames, **options)
    seen = set()
    sources = []
    for dataset in (train, val):
        paths = set()
        for record in dataset.records:
            if not record.record_id or record.record_id in seen:
                raise ValueError(f"Duplicate cache record_id {record.record_id!r} in {manifest}")
            if not include_text_features and not record.text.strip():
                raise ValueError(f"{record.record_id}: online encoding needs text in the manifest")
            seen.add(record.record_id)
            if record.npz_path:
                paths.add(posixpath.normpath(record.npz_path.replace("\\", "/")))
        sources.append(paths)
    shared = sources[0] & sources[1]
    if shared:
        raise ValueError(f"Train/val share a source motion in {manifest}: {min(shared)}")

    shard_names = {record.shard for dataset in (train, val) for record in dataset.records}
    text_fields = {"ctxt_values", "ctxt_offsets", "ctxt_mask_values", "ctxt_mask_offsets", "vtxt"}
    physical_fields = {"qpos_values", "qpos_offsets", "qvel_values", "qvel_offsets"}
    observation_fields = {"observation_values", "observation_offsets"}
    physical_shards = set()
    shards = sorted(shard_names)
    if show_progress:
        from tqdm.auto import tqdm

        print(f"Manifest · {len(val)} val records · checking {len(shards)} HDF5 shards", flush=True)
        shards = tqdm(shards, desc="Checking HDF5 shards", unit="shard")
    for shard in shards:
        if show_progress:
            shards.set_postfix_str(shard, refresh=False)
        path = train.cache_dir / shard
        with h5py.File(path, "r") as handle:
            fields = set(handle)
            if include_text_features and (missing := text_fields - fields):
                raise ValueError(f"{path} lacks cached Qwen/CLIP features: {', '.join(sorted(missing))}")
            if physical_fields <= fields:
                physical_shards.add(shard)
            elif physical_fields & fields:
                raise ValueError(f"{path} has incomplete qpos/qvel arrays")
            if observation_fields & fields and not observation_fields <= fields:
                raise ValueError(f"{path} has incomplete observation arrays")
            if shard not in physical_shards and not observation_fields <= fields:
                raise ValueError(f"{path} needs observation or qpos/qvel to re-encode pointwise FB z")
    return train, val, physical_shards
