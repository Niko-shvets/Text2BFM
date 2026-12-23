"""Frame-aligned training targets. Never read Qwen shard fields in pooled mode."""
from functools import cached_property
from hashlib import sha256
import os

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from tex2bfm.evaluation.compare import signed_heading
from tex2bfm.models.latent_diffusion.data import collate_clips
from tex2bfm.physics.reference.contacts import ContactExtractor, humenv_contact_config
from tex2bfm.physics.reference.rotations import heading_quaternion, quaternion_conjugate, rotate_vectors
from .model import GOALS, PLAN_DIM, PLAN_STRIDE


def path_targets(qpos):
    """XY in the initial frame, unwrapped yaw, cumulative arc length. Includes frame 0."""
    rotation = qpos[:, 3:7]
    inv = quaternion_conjugate(heading_quaternion(rotation[0], np.full(4, .5)))
    xy = rotate_vectors(inv, qpos[:, :3] - qpos[0, :3])[:, :2]
    yaw = np.deg2rad(signed_heading(rotation))
    distance = np.r_[0., np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
    return np.column_stack((xy, yaw, distance)).astype(np.float32)


class Geometry:
    """One scratch MuJoCo data instance per loader worker."""

    def __init__(self):
        import mujoco
        from humenv import HumEnv

        env = HumEnv(state_init="Default", render_mode=None)
        try:
            model = env.unwrapped.model
            self.extractor = ContactExtractor(model, mujoco.MjData(model), mujoco, humenv_contact_config())
            self.ids = [model.body(name).id for name in ("Head", "L_Wrist", "R_Wrist", "L_Ankle", "R_Ankle")]
            self.feet = [self.extractor.contact_names.index(name) for name in
                         ("left_heel", "left_toe", "right_heel", "right_toe")]
        finally:
            env.close()

    def __call__(self, sample, path):
        qpos, qvel = sample["qpos"], sample["qvel"]
        features = self.extractor.extract(qpos, qvel, 1 / 30)
        nodes = np.r_[np.arange(PLAN_STRIDE, len(path) - 1, PLAN_STRIDE), len(path) - 1]
        heading = np.stack([heading_quaternion(q, np.full(4, .5)) for q in qpos[nodes, 3:7]])
        offsets = features.body_positions[nodes][:, self.ids] - qpos[nodes, None, :3]
        local = rotate_vectors(quaternion_conjugate(heading)[:, None], offsets)
        labels = features.labels[:, self.feet]
        sums = np.cumsum(labels, axis=0)
        edges = np.r_[0, nodes]
        support = np.diff(sums[edges], axis=0) / np.diff(edges)[:, None]
        return np.column_stack((path[nodes, :3], qpos[nodes, 2], local.reshape(len(nodes), 15),
                                support)).astype(np.float32)


class Collator:
    def __init__(self, config, schema, compression, *, with_plan, cache=None):
        self.options = dict(max_steps=config.max_steps, compression=compression, fps=config.fps,
                            root_start=schema.root_joint.qpos_start, nq=schema.nq)
        self.with_plan = with_plan
        self.cache = cache

    @cached_property
    def geometry(self):
        return Geometry()

    def plan_path(self, record_id):
        if self.cache is not None:
            key = sha256(record_id.encode()).hexdigest()
            return self.cache / key[:2] / (key + ".npy")

    def plan(self, sample, path):
        if self.cache is None:
            data = self.geometry(sample, path)
        else:
            target = self.plan_path(sample["record_id"])
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(f".{os.getpid()}.npy")
                np.save(tmp, self.geometry(sample, path))
                tmp.replace(target)
            data = np.load(target, allow_pickle=False)
        if data.shape != ((len(path) - 2) // PLAN_STRIDE + 1, PLAN_DIM) or not np.isfinite(data).all():
            raise ValueError(f"Bad plan for {sample['record_id']}")
        return torch.from_numpy(data)

    def __call__(self, samples):
        raw = collate_clips(samples, **self.options)
        paths = [path_targets(item["qpos"]) for item in samples]
        raw["paths"] = pad_sequence([torch.from_numpy(p) for p in paths], batch_first=True)
        if self.with_plan:
            raw["plan"] = pad_sequence([self.plan(s, p) for s, p in zip(samples, paths)], batch_first=True)
        return raw


def training_inputs(raw, phases, vectors, device, generator, mode, *, motion):
    """Separate text-only validation from optional teacher conditions."""
    rows = [phases.get(key) or [(0, int(length), caption)]
            for key, length, caption in zip(raw["record_ids"], raw["lengths"], raw["text"])]
    spans = torch.zeros(len(rows), max(map(len, rows)), 2, dtype=torch.long)
    indices = torch.zeros(spans.shape[:2], dtype=torch.long)
    for i, events in enumerate(rows):
        for j, (a, b, text) in enumerate(events):
            spans[i, j] = torch.tensor([a, b])
            indices[i, j] = vectors.indices[text]
    target_spans = spans.clone()
    paths = raw["paths"]
    index = torch.arange(len(rows))[:, None]
    goals = paths[index, spans[..., 1]] - paths[index, spans[..., 0]]
    inputs = dict(start=raw["observation"][:, 0], spans=spans, goals=goals,
                  events=vectors.vectors[indices].float(), goal_mask=torch.zeros_like(goals, dtype=torch.bool))
    if "ctxt_qwen" in raw:
        inputs.update(ctxt_qwen=raw["ctxt_qwen"], ctxt_mask=raw["ctxt_mask"])
    if mode == "text":
        spans.zero_()
    elif mode == "oracle":
        inputs["goal_mask"] = (spans[..., 1:] > 0).expand_as(goals)
        if motion and "plan" in raw:
            inputs.update(plan=raw["plan"], plan_mask=torch.ones_like(raw["plan"], dtype=torch.bool))
    elif mode == "train":
        # Independent CPU RNG keeps the flow times and noise paired across ablations.
        kind = torch.randint(4, (len(rows),), generator=generator)
        spans[kind == 0] = 0
        inputs["goal_mask"] = (torch.rand(goals.shape, generator=generator) < .5) & (spans[..., 1:] > 0)
        if motion and "plan" in raw:
            plan = raw["plan"]
            partial = torch.rand(plan.shape, generator=generator) < .5
            mask = (kind[:, None, None] == 3) | ((kind[:, None, None] == 2) & partial)
            inputs.update(plan=plan, plan_mask=mask)
    else:
        raise ValueError(f"Unknown control mode {mode}")
    return {key: value.to(device, non_blocking=True) for key, value in inputs.items()}, target_spans.to(device)
