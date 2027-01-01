"""Pack legacy geometry plans into HDF5 shards and compute missing plans on CPU."""
import argparse
from collections import Counter, OrderedDict, defaultdict
from contextlib import ExitStack, closing
from functools import lru_cache, partial
from hashlib import sha256
from multiprocessing import get_context
import os
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
from tqdm.auto import tqdm

from tex2bfm.artifacts import file_sha256
from tex2bfm.data.shards import LazyMotionShardDataset
from tex2bfm.models.latent_diffusion.data import humenv_schema, open_datasets
from .data import Geometry, path_targets
from .model import GeneratorConfig, PLAN_DIM, PLAN_STRIDE


def legacy_path(directory, record_id):
    key = sha256(record_id.encode()).hexdigest()
    return directory / key[:2] / (key + ".npy")


def _digest(ids, offsets, values):
    digest = sha256()
    for array in (ids, offsets, values):
        digest.update(array)
    return digest.hexdigest()


def _read_shard(path, shard):
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Unexpected symlink in geometry cache at {path}")
    with h5py.File(path, "r") as f:
        ids = f["record_ids"][:]
        offsets = f["plan_offsets"][:]
        values = f["plan_values"][:]
        if (f.attrs["shard"] != shard or ids.dtype.kind != "S" or ids.ndim != 1
                or offsets.dtype != np.int64 or offsets.shape != (len(ids) + 1,)
                or offsets[0] != 0 or np.any(np.diff(offsets) <= 0)
                or values.dtype != np.float32 or values.shape != (offsets[-1], PLAN_DIM)
                or not np.isfinite(values).all() or f.attrs["sha256"] != _digest(ids, offsets, values)):
            raise ValueError(f"Bad geometry cache shard {path}")
    plans = {key.decode(): values[a:b] for key, a, b in zip(ids, offsets[:-1], offsets[1:], strict=True)}
    if len(plans) != len(ids):
        raise ValueError(f"Duplicate record IDs in {path}")
    return plans


class PlanCache:
    """Keep a bounded set of decoded shards per loader worker, without open HDF5 handles."""

    def __init__(self, paths):
        self.paths = paths
        self.loaded = OrderedDict()

    def __getstate__(self):
        return dict(paths=self.paths, loaded=OrderedDict())

    def read(self, shard, record_id):
        if shard not in self.loaded:
            self.loaded[shard] = _read_shard(self.paths[shard], shard)
            if len(self.loaded) > 8:
                self.loaded.popitem(last=False)
        self.loaded.move_to_end(shard)
        return self.loaded[shard][record_id]


def _write_shard(path, shard, plans):
    ids = np.asarray([key.encode() for key in plans])
    offsets = np.cumsum([0] + [len(plan) for plan in plans.values()], dtype=np.int64)
    values = np.ascontiguousarray(np.concatenate(list(plans.values())))
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with h5py.File(temp, "w") as f:
            f.attrs["shard"] = shard
            f.attrs["sha256"] = _digest(ids, offsets, values)
            f["record_ids"] = ids
            f["plan_offsets"] = offsets
            f["plan_values"] = values
        with temp.open("rb") as handle:
            os.fsync(handle.fileno())
        # Publish only a closed file. A concurrent trainer may already have published it.
        try:
            os.link(temp, path)
        except FileExistsError:
            pass
    finally:
        temp.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def _geometry():
    return Geometry()


def _signature(path):
    stat = path.lstat()
    if not S_ISREG(stat.st_mode):
        raise ValueError(f"Expected a regular file at {path}")
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _prepare_shard(job, *, source, legacy, delete_verified):
    shard, path, records = job
    target_signature = _signature(path) if path.exists() else None
    existing = _read_shard(path, shard) if target_signature else None
    plans, originals = {}, {}
    counts = Counter()
    with ExitStack() as stack:
        handle = None
        for key, index, length in records:
            old = legacy_path(legacy, key) if legacy else None
            if old and old.is_file():
                if old.is_symlink() or old.parent.is_symlink() or legacy.is_symlink():
                    raise ValueError(f"Unexpected symlink in legacy cache at {old}")
                if delete_verified:
                    originals[old] = _signature(old)
                data = np.load(old, allow_pickle=False)
                counts["legacy"] += 1
            elif existing is not None:
                data = existing[key]
                counts["cached"] += 1
            else:
                if handle is None:
                    handle = stack.enter_context(h5py.File(source / shard, "r"))
                sample = {name: LazyMotionShardDataset._read_slice(handle, name, index)
                          for name in ("qpos", "qvel")}
                if any(len(x) != length + 1 for x in sample.values()):
                    raise ValueError(f"Misaligned geometry input for {key}")
                data = _geometry()(sample, path_targets(sample["qpos"]))
                counts["computed"] += 1
            expected = ((length + PLAN_STRIDE - 1) // PLAN_STRIDE, PLAN_DIM)
            if data.dtype != np.float32 or data.shape != expected or not np.isfinite(data).all():
                raise ValueError(f"Invalid geometry plan for {key} in {old or shard}")
            plans[key] = data

    if existing is None:
        _write_shard(path, shard, plans)
        target_signature = _signature(path)
        existing = _read_shard(path, shard)
    if existing.keys() != plans.keys() or any(existing[k].tobytes() != v.tobytes() for k, v in plans.items()):
        raise ValueError(f"Geometry verification failed for {path}")
    # Persist the directory entry before removing any verified originals.
    if originals:
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        if target_signature != _signature(path):
            raise RuntimeError(f"Geometry shard changed during migration at {path}")
    for old, signature in originals.items():
        if _signature(old) != signature:
            raise RuntimeError(f"Legacy file changed during migration at {old}")
        old.unlink()
        counts["deleted"] += 1
    return counts


def prepare_cache(root, model_hash, manifest_hash, max_steps, train, val, *, workers,
                  delete_verified=False, verify_existing=False):
    key = f"{model_hash}_{manifest_hash}"
    legacy = root / f"v1_{key}"
    directory = root / f"v2_{key}_{max_steps}"
    if delete_verified and not legacy.is_dir() and not directory.is_dir():
        raise FileNotFoundError(f"No matching legacy cache at {legacy}. Check manifest, HumEnv and --plan-cache")
    directory.mkdir(parents=True, exist_ok=True)
    records = defaultdict(list)
    for dataset in (train, val):
        for r in dataset.records:
            records[r.shard].append((r.record_id, r.local_index, r.z_length))
    paths = {shard: directory / f"shard-{i:06d}.hdf5" for i, shard in enumerate(sorted(records))}
    jobs = [(s, path, records[s]) for s, path in paths.items()
            if delete_verified or verify_existing or not path.is_file()]
    print(f"Geometry · {len(paths)} HDF5 shards · {len(jobs)} to prepare or verify · {directory}", flush=True)
    if jobs:
        if legacy.is_dir():
            print(f"Geometry · reusing {legacy} · delete verified originals = {delete_verified}", flush=True)
        else:
            legacy = None
        prepare = partial(_prepare_shard, source=train.cache_dir, legacy=legacy, delete_verified=delete_verified)
        totals = Counter()
        with ExitStack() as stack:
            if workers and len(jobs) > 1:
                pool = stack.enter_context(get_context("spawn").Pool(min(workers, len(jobs))))
                results = pool.imap_unordered(prepare, jobs)
            else:
                results = map(prepare, jobs)
            with tqdm(total=len(jobs), desc="Geometry", unit="shard") as progress:
                for counts in results:
                    totals.update(counts)
                    progress.set_postfix(totals, refresh=False)
                    progress.update()
        print(f"Geometry ready · {dict(totals)}", flush=True)
    return PlanCache(paths)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--plan-cache", type=Path, default=Path("runs/generator/geometry"))
    parser.add_argument("--max-steps", type=int, default=GeneratorConfig.max_steps)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--delete-verified", action="store_true",
                        help="Remove matching v1 .npy files only after verifying each complete HDF5 shard")
    args = parser.parse_args(argv)
    if args.num_workers < 0 or args.max_steps < 1:
        parser.error("Expected nonnegative workers and positive max-steps")
    print("Geometry · initializing HumEnv and reading manifest", flush=True)
    from humenv import HumEnv

    with closing(HumEnv(state_init="Default", render_mode=None)) as env:
        schema = humenv_schema(env, 30.)
    train, val = open_datasets(args.cache_manifest, args.max_steps, show_progress=True)
    with closing(train), closing(val):
        prepare_cache(args.plan_cache, schema.model_hash, file_sha256(args.cache_manifest), args.max_steps,
                      train, val, workers=args.num_workers, delete_verified=args.delete_verified,
                      verify_existing=True)


if __name__ == "__main__":
    main()
