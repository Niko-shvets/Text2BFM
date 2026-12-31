"""Shared Bones cluster index. Fit all transforms and centroids on train only."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.cluster.vq import kmeans2, vq
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .g2_data import AuditDataset, take_name
from .losses import PLAN_STRIDE
from .model import PLAN_DIM

GRID_SIZE = 32


@dataclass
class ClusterIndex:
    train: np.ndarray
    val: np.ndarray
    train_distance: np.ndarray
    val_distance: np.ndarray


def motion_features(plan, length, phases):
    """Fixed temporal grid plus speed, excursion, inversion and support descriptors."""
    nodes = np.minimum(np.arange(1, len(plan) + 1) * PLAN_STRIDE, length)
    times = np.linspace(nodes[0], length, GRID_SIZE)
    right = np.searchsorted(nodes, times)
    left = np.maximum(0, right - 1)
    w = (times - nodes[left]) / np.maximum(1, nodes[right] - nodes[left])
    grid = plan[left] + w[:, None] * (plan[right] - plan[left])
    dt = np.diff(nodes, prepend=0) / 30
    velocity = np.diff(plan[:, :3], axis=0, prepend=np.zeros((1, 3))) / dt[:, None]
    speed = np.linalg.norm(velocity[:, :2], axis=1)
    accel = np.linalg.norm(np.diff(velocity[:, :2], axis=0), axis=1) / dt[1:]
    heights = plan[:, [6, 9, 12, 15, 18]]
    stats = np.r_[length / 30, phases, speed.mean(), speed.max(), accel.mean() if len(accel) else 0.,
                  np.abs(velocity[:, 2]).max(), np.abs(plan[:, 2]).max(), np.ptp(plan[:, 2]),
                  plan[:, 3].min(), plan[:, 3].max(), np.ptp(plan[:, 7:19], axis=0),
                  heights.min(0), heights.max(0), plan[:, -4:].mean(0),
                  (plan[:, -4:].max(1) < .1).mean()]
    return np.concatenate([grid.ravel(), stats]).astype(np.float32)


class FeatureDataset(AuditDataset):
    def __getitem__(self, index):
        r = self.dataset.records[index]
        return motion_features(self.read_plan(index), r.z_length, len(r.phases) or 1)


def project(rows, lookup, fit, *, standardize, pca=True):
    """Learn a small PCA on a bounded sample, then project records in chunks on CPU."""
    sample = rows[lookup[fit]].float()
    mean = sample.mean(0)
    scale = sample.std(0, unbiased=False).clamp_min(1e-5) if standardize else 1.
    if pca:
        rank = min(64, *sample.shape)
        _, _, basis = torch.pca_lowrank((sample - mean) / scale, q=rank, center=False)
    result = []
    for ids in lookup.split(2048):
        batch = (rows[ids].float() - mean) / scale
        if pca:
            batch = batch @ basis
        result.append(torch.nn.functional.normalize(batch, dim=1))
    return torch.cat(result).numpy()


def features(train, val, collate, workers, vectors):
    motion = None
    offset = 0
    for ds in (train, val):
        loader = DataLoader(FeatureDataset(ds, collate), batch_size=512, num_workers=workers,
                            multiprocessing_context="spawn" if workers else None,
                            generator=torch.Generator().manual_seed(42))
        for batch in tqdm(loader, desc=f"Cluster features · {ds.split}"):
            # Release worker shared memory after each batch, even for the full library.
            if motion is None:
                motion = torch.empty(len(train) + len(val), batch.shape[1], dtype=batch.dtype)
            motion[offset:offset + len(batch)].copy_(batch)
            offset += len(batch)
        ds.close()
    keys = torch.tensor([vectors.indices[r.text] for ds in (train, val) for r in ds.records])
    print("Thompson · fitting PCA on train and projecting features", flush=True)
    fit = torch.from_numpy(np.random.default_rng(42).permutation(len(train))[:8192])
    ids = torch.arange(len(keys))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        width = GRID_SIZE * PLAN_DIM
        pose = project(motion[:, :width], ids, fit, standardize=True)
        stats = project(motion[:, width:], ids, fit, standardize=True, pca=False)
        text = project(vectors.vectors, keys, fit, standardize=False)
    return np.concatenate([pose * np.sqrt(.6), text * np.sqrt(.3), stats * np.sqrt(.1)], axis=1).astype(np.float32)


def fit_clusters(train, val, x, budget):
    """Allocate by distinct take count. Validation never changes the train partition."""
    groups, held_out = defaultdict(list), defaultdict(list)
    for i, record in enumerate(train):
        groups[record.group].append(i)
    for i, record in enumerate(val, len(train)):
        held_out[record.group].append(i)
    names = sorted(groups)
    support = np.array([len({take_name(train[i].name) for i in groups[g]}) for g in names])
    counts = np.ones(len(names), dtype=int)
    # Aim for at least four distinct takes per centroid in small libraries.
    limits = np.maximum(1, support // 4)
    for _ in range(min(budget, limits.sum()) - len(names)):
        counts[np.argmax(np.where(counts < limits, np.sqrt(support) / (counts + 1), -1))] += 1
    labels = np.empty(len(x), dtype=object)
    distances = np.zeros(len(x), dtype=np.float32)
    for group, k in tqdm(zip(names, counts), total=len(names), desc="Thompson K-means", unit="group"):
        ids = groups[group]
        data = x[ids]
        centers = data.mean(0, keepdims=True)
        if k > 1:
            # Repeated captions and mirrored cuts can give identical features.
            k = min(k, len(np.unique(data, axis=0)))
            centers, _ = kmeans2(data, k, minit="++", iter=20, seed=42)
            occupied = np.unique(vq(data, centers)[0])
            centers = centers[occupied]
        all_ids = ids + held_out.pop(group, [])
        codes, distances[all_ids] = vq(x[all_ids], centers)
        labels[all_ids] = [f"{group}/{i:03d}" for i in codes]
    for group, ids in held_out.items():
        labels[ids] = f"{group}/unseen"
        distances[ids] = np.linalg.norm(x[ids] - x[ids].mean(0), axis=1)
    labels = labels.astype(str)
    n = len(train)
    return ClusterIndex(labels[:n], labels[n:], distances[:n], distances[n:])


def cluster_index(train, val, collate, workers, vectors, directory, budget):
    # The directory already identifies the schema, manifest and maximum horizon.
    # Ignore augmented/dev captions so Plan and Motion share the same index.
    digest = sha256(json.dumps(vectors.metadata["sources"], sort_keys=True).encode())
    for ds in (train, val):
        digest.update(ds.split.encode())
        for record in ds.records:
            digest.update((record.record_id + "\n").encode())
    path = directory / f"clusters_v1_{budget}_{digest.hexdigest()[:20]}.npz"
    if not path.exists():
        matrix = features(train, val, collate, workers, vectors)
        index = fit_clusters(train.records, val.records, matrix, budget)
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            np.savez_compressed(tmp, **vars(index))
        Path(tmp.name).replace(path)
    with np.load(path, allow_pickle=False) as saved:
        index = ClusterIndex(**saved)
    if len(index.train) != len(train) or len(index.val) != len(val):
        raise ValueError(f"Stale cluster index at {path}")
    return path, index
