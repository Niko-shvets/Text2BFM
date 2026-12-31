"""Train-only motion audit, capped sampling weights and chronological text augmentation."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .data import path_targets
from .losses import PLAN_STRIDE


def take_name(name):
    # Slices, blends and their mirrored copies share a take.
    return re.split(r"__|_(?:event|blend)_", name)[0].removesuffix("_M")


def variants(parts):
    """Preserve action order even for 'Before B, A'. Never synthesize a reversed motion."""
    clauses = [text.strip().rstrip(".") for _, _, text in parts]
    if len(clauses) not in (2, 3) or any(not t for t in clauses):
        return ()
    a, b = [t.removeprefix("A person ") for t in clauses[:2]]
    if any(not t.startswith("A person ") or re.search(r"\b(then|before|after)\b", t, re.I)
           for t in clauses):
        return ("First " + ". Next ".join(clauses) + ".",)
    if len(clauses) == 3:
        return (f"First the person {a}. Next the person {b}. Finally {clauses[2]}.",)
    return (f"After the person {a}, the person {b}.",
            f"Before the person {b}, the person {a}.",
            f"First the person {a}. Next the person {b}.")


def augmentations(train, val, phases, reserved):
    excluded = {t.casefold() for t in reserved}
    excluded.update(r.text.casefold() for r in val.records)
    result = {}
    for r in train.records:
        if r.record_id in phases:
            texts = tuple(t for t in variants(phases[r.record_id])
                          if t.casefold() not in excluded and t != r.text)
            if texts:
                result[r.record_id] = texts
    return result


def augment_batch(raw, choices, generator):
    """Select a global paraphrase with probability 1/2. Keep the aligned local captions."""
    draws = torch.rand(len(raw["text"]), generator=generator).tolist()
    texts = []
    for key, original, u in zip(raw["record_ids"], raw["text"], draws, strict=True):
        options = choices.get(key)
        texts.append(options[int(u * 2 * len(options))] if options and u < .5 else original)
    # Half of paraphrases without a "then" delimiter also see exactly the
    # one-event timeline they will get in ordinary inference. Targets stay aligned.
    single = [u < .25 and t != original and not re.search(r"\bthen\b", t, re.I)
              for t, original, u in zip(texts, raw["text"], draws, strict=True)]
    return dict(raw, text=texts, single_event=single)


def use_caption_timeline(batch, single):
    inputs = batch["inputs"]
    mask = torch.tensor(single, device=batch["lengths"].device)
    spans = inputs["spans"].clone()
    spans[mask] = 0
    spans[mask, 0, 1] = batch["lengths"][mask]
    inputs["spans"] = spans
    inputs["events"][mask, 0] = batch["text"][mask]
    inputs["goal_mask"][mask] = False


def motion_tags(plan, length, parts):
    """Kinematic activity labels for sampling only. Do not feed them into text conditioning."""
    nodes = np.r_[0, np.minimum(np.arange(1, len(plan) + 1) * PLAN_STRIDE, length)]
    root = np.vstack((np.zeros((1, 3)), plan[:, :3]))
    spans = [(a, b) for a, b, *_ in parts] or [(0, length)]
    tags = set()
    order = []
    for a, b in spans:
        x, _, yaw = [np.diff(np.interp([a, b], nodes, dim))[0] for dim in root.T]
        local = plan[(nodes[1:] > a) & (nodes[1:] <= b)]
        phase = []
        if abs(x) >= .35:
            phase.append("forward" if x > 0 else "backward")
        if abs(yaw) >= np.pi / 6:
            phase.append("turn_left" if yaw > 0 else "turn_right")
            tags.add("turn_150plus" if abs(yaw) >= np.deg2rad(150) else "turn_30_150")
        for idx, side in [(9, "left"), (12, "right")]:
            if len(local) and np.max(local[:, idx] - local[:, 6]) >= .02:
                phase.append("raise_" + side)
        tags.update(phase)
        order.append(phase)
    for i, current in enumerate(order):
        for later in order[i+1:]:
            for first in current:
                for second in later:
                    if first != second and first not in later and second not in current:
                        tags.add(f"{first}_then_{second}")
    if any(tag.startswith("raise") for tag in tags):
        if tags & {"backward", "forward"}:
            tags.add("gesture_walk")
        if tags & {"turn_left", "turn_right"}:
            tags.add("gesture_turn")
    if not tags:
        tags.add("other")
    travel = np.linalg.norm(np.diff(root[:, :2], axis=0), axis=-1).sum()
    tags.add("low_travel" if travel < .35 else "travel")
    return sorted(tags)


class AuditDataset(Dataset):
    def __init__(self, dataset, collate):
        self.dataset, self.collate = dataset, collate

    def __len__(self):
        return len(self.dataset)

    def read_plan(self, index):
        record = self.dataset.records[index]
        # The normal G geometry cache can be reused without rereading observations.
        path = self.collate.plan_path(record.record_id)
        if path is not None and path.is_file():
            plan = np.load(path, allow_pickle=False)
        else:
            sample = self.dataset[index]
            plan = self.collate.plan(sample, path_targets(sample["qpos"])).numpy()
        if plan.shape != ((record.z_length + 3) // 4, 23) or not np.isfinite(plan).all():
            raise ValueError(f"Bad cached plan for {record.record_id}")
        return plan

    def __getitem__(self, index):
        record = self.dataset.records[index]
        return motion_tags(self.read_plan(index), record.z_length, record.phases)


def balance(records, tags):
    takes = [take_name(r.name) for r in records]
    copies = Counter(takes)
    support = defaultdict(set)
    for take, classes in zip(takes, tags, strict=True):
        for label in classes:
            support[label].add(take)
    # Downweight repeated cuts. A rare tag may boost a record by at most 4x.
    sizes = {k: len(v) for k, v in sorted(support.items())}
    raw = [min(4., (len(copies) / min(sizes[t] for t in labels)) ** .25) / copies[take] ** .5
           for labels, take in zip(tags, takes, strict=True)]
    weights = np.array(raw)
    multi = np.array([bool(r.phases) for r in records])
    for mask in (multi, ~multi):
        if mask.any():
            weights[mask] /= weights[mask].sum()
    weights /= weights.sum()
    return weights, dict(records=len(records), takes=len(copies), take_counts=sizes,
                         clip_counts=dict(Counter(t for tags_i in tags for t in tags_i)),
                         multi_probability=float(weights[multi].sum()))


def audit_train(train, collate, directory, workers):
    path = directory / "sampling.json"
    fingerprint = sha256("\n".join(r.record_id for r in train.records).encode()).hexdigest()
    if not path.is_file():
        dataset = AuditDataset(train, collate)
        loader = DataLoader(dataset, batch_size=None, num_workers=workers,
                            multiprocessing_context="spawn" if workers else None)
        tags = list(tqdm(loader, desc="G2 train motion audit"))
        train.close()
        weights, summary = balance(train.records, tags)
        payload = dict(ids=fingerprint, summary=summary, weights=weights.tolist())
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=directory, delete=False) as f:
            json.dump(payload, f, allow_nan=False)
        Path(f.name).replace(path)
    cached = json.loads(path.read_text())
    if cached["ids"] != fingerprint:
        raise ValueError(f"Stale G2 sampling index at {path}")
    return np.array(cached["weights"]), cached["summary"]
