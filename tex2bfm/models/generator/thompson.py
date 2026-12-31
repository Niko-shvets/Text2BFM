"""Train-only, discounted Thompson sampling for independent Plan and Motion runs."""

import numpy as np
import torch

from tex2bfm.physics.rollout import RolloutEvaluator
from .g2_data import motion_tags, take_name
from .inference import generate, sample_plan
from .metrics import plan_errors


class ThompsonSampler:
    """Global competition among clusters with a leave-one-out Bones group prior."""

    def __init__(self, sampler, labels, seed, mix, decay, *, uniform=.1, prior=4.):
        self.sampler = sampler
        self.mix, self.decay, self.uniform, self.prior = mix, decay, uniform, prior
        self.rng = np.random.default_rng(seed)
        records = sampler.dataset.records
        if len(labels) != len(records):
            raise ValueError("Expected one cluster per train clip")
        self.names, self.arm = np.unique(labels, return_inverse=True)
        self.groups, self.parent = np.unique([name.rsplit("/", 1)[0] for name in self.names],
                                             return_inverse=True)
        self.size = np.bincount(self.arm)
        self.members = np.split(np.argsort(self.arm, kind="stable"), self.size.cumsum()[:-1])
        self.multi = np.array([bool(r.phases) for r in records])
        self.base = np.empty(len(records))
        for idx, p, mass in zip(sampler.bin_indices, sampler.bin_item_probabilities,
                                sampler.bin_probabilities, strict=True):
            self.base[idx] = mass * p
        # The adaptive component selects a take uniformly, then a clip by its base weight.
        pairs = [(int(c), take_name(r.name)) for c, r in zip(self.arm, records)]
        unique = {key: i for i, key in enumerate(dict.fromkeys(pairs))}
        take = np.array([unique[key] for key in pairs])
        self.take_counts = np.bincount([c for c, _ in unique])
        self.local = self.base / np.bincount(take, weights=self.base)[take] / self.take_counts[self.arm]
        self.failures = np.zeros(len(self.names))
        self.successes = np.zeros(len(self.names))

    def posterior(self):
        def siblings(values):
            return np.bincount(self.parent, weights=values)[self.parent] - values

        failures = siblings(self.failures)
        mean = (1 + failures) / (2 + failures + siblings(self.successes))
        return 1 + self.failures + self.prior * mean, 1 + self.successes + self.prior * (1 - mean)

    def probes(self, count):
        """Half least evaluated, 30% Thompson and the remainder uniform over clusters."""
        count = min(count, len(self.arm))
        quotas = np.zeros_like(self.size)
        seen = self.failures + self.successes
        alpha, beta = self.posterior()
        for i in range(count):
            available = np.flatnonzero(quotas < self.size)
            if i < round(.5 * count):
                scores = (seen + quotas)[available]
                winner = self.rng.choice(available[scores == scores.min()])
            elif i < round(.8 * count):
                winner = available[self.rng.beta(alpha[available], beta[available]).argmax()]
            else:
                winner = self.rng.choice(available)
            quotas[winner] += 1
        indices = []
        for ids, n in zip(self.members, quotas):
            if n:
                indices.extend(self.rng.choice(ids, size=n, replace=False, p=self.local[ids]).tolist())
        return sorted(indices)

    def update(self, indices, failed):
        observed = self.arm[indices]
        counts = np.bincount(observed, minlength=len(self.names))
        errors = np.bincount(observed, weights=failed, minlength=len(self.names))
        self.failures = self.decay * self.failures + errors
        self.successes = self.decay * self.successes + counts - errors
        alpha, beta = self.posterior()
        draws = self.rng.beta(alpha, beta, size=(1024, len(self.names)))
        wins = np.bincount(draws.argmax(1), minlength=len(self.names)) / len(draws)
        extra = (self.mix * wins + self.uniform / len(wins))[self.arm] * self.local
        fraction = self.mix + self.uniform
        weights = (1 - fraction) * self.base
        for mask in (self.multi, ~self.multi):
            if not mask.any():
                continue
            base, adaptive = self.base[mask], extra[mask]
            budget = fraction * base.sum()
            if adaptive.sum() == 0:
                weights[mask] = base
                continue
            desired = weights[mask] + budget * adaptive / adaptive.sum()
            capped = np.minimum(desired, 4 * base)
            slack = 4 * base - capped
            weights[mask] = capped + (base.sum() - capped.sum()) * slack / slack.sum()
        self.sampler.set_sampling_weights(weights)
        mass = np.bincount(self.arm, weights=weights)
        base_mass = np.bincount(self.arm, weights=self.base)
        return {name: dict(clips=int(self.size[i]), takes=int(self.take_counts[i]),
                           trials=int(counts[i]), failed=int(errors[i]),
                           alpha=float(alpha[i]), beta=float(beta[i]),
                           base=float(base_mass[i]), probability=float(mass[i]))
                for i, name in enumerate(self.names)}


def plan_failed(plan, target, record):
    """Compare events in their reference phases and geometry at the native plan stride."""
    errors = plan_errors(plan, target)
    expected = motion_tags(target, record.z_length, record.phases)
    actual = motion_tags(plan, record.z_length, record.phases)
    missing = set(expected) - set(actual) - {"other", "travel", "low_travel", "turn_30_150"}
    # A spurious turn can return to the correct final heading.
    straight = np.abs(target[:, 2]).max() < np.pi / 6
    off_course = straight and np.abs(plan[:, 2]).max() >= np.pi / 6
    return bool(missing or off_course or errors["xy_m"] > .35 or errors["end_yaw_deg"] > 30
                or errors["wrist_m"] > .2)


def rollout_failed(candidate, control, margin):
    return not candidate["completed"] or candidate["rollout_loss"] > control["rollout_loss"] + margin


class TrainProbes:
    """EMA checks for training feedback or a separate, fixed-seed diagnostic sample."""

    def __init__(self, args, dataset, collate, vectors, device, env, codec, dev):
        self.args, self.dataset, self.collate = args, dataset, collate
        self.device, self.vectors = device, vectors
        self.rng = np.random.default_rng(args.seed + 5)
        self.motion = args.stage == "motion"
        self.frozen = dev.motion if args.ts_plan_sim else None
        self.codec = dev.codec if args.ts_plan_sim else codec
        if self.frozen is not None and self.frozen.config.max_steps < max(r.z_length for r in dataset.records):
            raise ValueError("Frozen Motion horizon is too short for Thompson train probes")
        if self.codec is not None:
            self.rollout = RolloutEvaluator(env, self.codec.fb, device, 30.)

    @torch.inference_mode()
    def evaluate(self, model, indices, *, report_seed=None):
        rng = self.rng if report_seed is None else np.random.default_rng(report_seed)
        rows = []
        for index in indices:
            record = self.dataset.records[index]
            sample = self.dataset[index]
            raw = self.collate([sample])
            length = record.z_length
            seed = int(rng.integers(2**32))
            row = dict(record_id=record.record_id, seed=seed)
            rows.append(row)
            text = self.vectors.batch(raw["text"], self.device)
            # One caption, no teacher boundaries or numeric goals. Only M sees the GT plan.
            inputs = dict(start=raw["observation"][:, 0], spans=torch.tensor([[[0, length]]]),
                          events=text[:, None], goals=torch.zeros(1, 1, 4),
                          goal_mask=torch.zeros(1, 1, 4, dtype=torch.bool))
            if "ctxt_qwen" in raw:
                inputs.update(ctxt_qwen=raw["ctxt_qwen"], ctxt_mask=raw["ctxt_mask"])
            target = raw["plan"][0] if "plan" in raw else None
            if self.motion:
                latent = self.codec.prepare(raw)["latent"]
                control = self.codec.decode(latent, [length])[0].cpu().numpy()
                motion, plan = model, target
            else:
                plan = sample_plan(model, text, inputs, length, seed=seed, steps=self.args.ts_plan_steps,
                                   cfg=self.args.ts_cfg)
                row["kinematic_failure"] = plan_failed(plan.cpu().numpy(), target.numpy(), record)
                if row["kinematic_failure"] or self.frozen is None:
                    row["failed"] = row["kinematic_failure"]
                    continue
                motion = self.frozen
                control = generate(motion, self.codec, text, inputs, length, plan=target, seed=seed + 1,
                                   steps=self.args.ts_motion_steps, cfg=self.args.ts_cfg)["z"]

            candidate = generate(motion, self.codec, text, inputs, length, plan=plan, seed=seed + 1,
                                 steps=self.args.ts_motion_steps, cfg=self.args.ts_cfg)["z"]
            reference = self.rollout.reference(sample, length)
            baseline, _ = self.rollout.execute_contexts(control, reference, seed)
            result, _ = self.rollout.execute_contexts(candidate, reference, seed)
            row.update(failed=rollout_failed(result, baseline, self.args.ts_margin),
                       rollout_loss=result["rollout_loss"], control_loss=baseline["rollout_loss"],
                       completed=result["completed"], control_completed=baseline["completed"])
        return rows
