"""Train a closed-loop PPO corrector on Bones using frozen FB and optional VAE weights."""

import argparse
from contextlib import ExitStack, closing
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from tqdm.auto import tqdm

from tex2bfm.artifacts import file_sha256
from tex2bfm.evaluation.compare import write_json
from tex2bfm.models.latent_diffusion.data import (
    codec_hashes, humenv_schema, load_codec, open_datasets, validate_vae_paths,
)
from tex2bfm.models.latent_diffusion.train import save_checkpoint
from tex2bfm.physics.reference.contacts import ContactExtractor, humenv_contact_config
from tex2bfm.physics.rollout import RolloutEvaluator
from .flow import FrozenFlow, uses_qwen
from .model import CHECKPOINT_FORMAT, CorrectorConfig, FlowCorrector, load_model
from .ppo import update
from .reference import Reference
from .rollout import rollout


def validation_indices(dataset, args):
    if args.val_csv is None:
        size = min(args.val_clips, len(dataset))
        return sorted(np.random.default_rng(args.seed).choice(len(dataset), size, replace=False).tolist())
    by_id = {r.record_id: i for i, r in enumerate(dataset.records)}
    selected = []
    with args.val_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["record_id"]
            if name not in by_id:
                raise ValueError(f"{name} missing from validation split")
            i = by_id[name]
            if row.get("horizon") and int(row["horizon"]) != dataset.records[i].z_length:
                raise ValueError(f"{name}: validation horizon mismatch")
            selected.append(i)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Expected distinct record_id values in --val-csv")
    return selected


@torch.no_grad()
def fit_stats(model, train, indices, codec):
    """Normalization is fixed before sampling the first episode."""
    samples = [train[i] for i in tqdm(indices, desc="Fitting normalization", unit="clip", leave=False)]
    obs = np.concatenate([r["observation"] for r in samples]).astype(np.float64)
    vel = np.concatenate([r["qvel"] for r in samples]).astype(np.float64)
    if not np.isfinite(obs).all() or not np.isfinite(vel).all():
        raise ValueError("Non-finite states in normalization clips")
    model.obs_mean.copy_(torch.from_numpy(obs.mean(0)))
    model.obs_std.copy_(torch.from_numpy(obs.std(0).clip(min=.05)))
    if model.config.rank:
        # Estimate principal directions of pointwise Z using only training data.
        # Avoid fitting on duplicated padding or on the validation trajectories.
        frames = np.concatenate([r["observation"][1:] for r in samples])
        indices = np.linspace(0, len(frames) - 1, min(len(frames), 32768), dtype=int)
        next_obs = torch.as_tensor(frames[indices], device=codec.device, dtype=torch.float32)
        z = torch.cat([codec.fb.goal_inference(next_obs=x) for x in next_obs.split(1024)])
        centered = z.double().cpu()
        centered -= centered.mean(0)
        _, vectors = torch.linalg.eigh(centered.T @ centered)
        model.projection.weight.copy_(vectors[:, -model.config.rank:].flip(1))
    return vel.std(0).clip(min=.5)


def validate(model, evaluator, refs, velocity_std, seed, extractor, *, baseline=False):
    model.eval()
    size = len(evaluator.envs)
    rows = []
    label = "Baseline" if baseline else "Validation"
    with tqdm(total=len(refs), desc=label, unit="clip", leave=False, dynamic_ncols=True) as progress:
        for first in range(0, len(refs), size):
            batch = refs[first:first + size]
            rows.extend(rollout(model, evaluator, batch, velocity_std,
                                seed=seed, baseline=baseline, extractor=extractor))
            progress.update(len(batch))
    metrics = {}
    for key in rows[0]:
        if key == "record_id":
            continue
        values = [r[key] for r in rows if r[key] is not None]
        metrics[key] = float(np.mean(values)) if values else None
    return metrics, rows


def train_corrector(args, train, val, codec, schema, evaluator, extractor, hashes):
    device = evaluator.device
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    config = CorrectorConfig(codec.fb.cfg.obs_dim, codec.fb.cfg.archi.z_dim, args.width,
                             args.future_frames, args.conditioning, not args.disable_root_feedback,
                             args.action_std, args.max_mean, correction_space=args.correction_space,
                             rank=args.z_rank,
                             action_dim=codec.fb.cfg.action_dim if args.correction_space == "action" else 0,
                             m_dim=codec.latent_dim if args.correction_space == "m" else 0,
                             stride=codec.compression if args.correction_space == "m" else 1)
    model = FlowCorrector(config).to(device)
    flow = FrozenFlow(args, codec, schema, hashes, train, val) if args.flow_checkpoint else None
    if args.init_checkpoint:
        initial, parent = load_model(args.init_checkpoint, device, codec_hashes=hashes, schema=schema.to_dict())
        if initial.config != config or parent["space"] != args.space:
            raise ValueError("Initial corrector architecture or space differs")
        model.load_state_dict(initial.state_dict())
        del initial
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    if args.train_clips:
        train.records = train.records[:args.train_clips]
    indices = sorted(rng.choice(len(train), min(args.stats_clips, len(train)), replace=False).tolist())
    if args.init_checkpoint:
        velocity_std = np.array(parent["velocity_std"])
    else:
        velocity_std = fit_stats(model, train, indices, codec)

    def prepare(dataset, indices, seed):
        records = [dataset[i] for i in indices]
        predictions = flow.predict(records, seed) if flow else [None] * len(records)
        return [Reference(record, evaluator, codec, args.command_window, args.conditioning, prediction)
                for record, prediction in zip(records, predictions)]

    selected = validation_indices(val, args)
    refs = []
    with tqdm(total=len(selected), desc="Preparing validation", unit="clip", leave=False) as progress:
        for first in range(0, len(selected), args.num_envs):
            batch_indices = selected[first:first + args.num_envs]
            refs.extend(prepare(val, batch_indices, args.seed + first))
            progress.update(len(batch_indices))
    metadata = dict(
        format=CHECKPOINT_FORMAT, space=args.space, model_config=asdict(config), codec_hashes=hashes,
        schema=schema.to_dict(), fps=30, command_window=args.command_window, best_metric="rollout_loss",
        manifest=str(args.cache_manifest.resolve()), manifest_sha256=file_sha256(args.cache_manifest),
        flow_sha256=file_sha256(args.flow_checkpoint) if flow else None,
        init_sha256=file_sha256(args.init_checkpoint) if args.init_checkpoint else None,
        val_record_ids=[ref.record_id for ref in refs],
        stats_record_ids=parent["stats_record_ids"] if args.init_checkpoint else [train.records[i].record_id for i in indices],
        velocity_std=velocity_std.tolist(),
        training={k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )
    output = args.output_root
    output.mkdir(parents=True, exist_ok=True)
    if args.val_csv:
        shutil.copyfile(args.val_csv, output / "val_clips.csv")
    else:
        with (output / "val_clips.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("record_id", "horizon"))
            writer.writerows((ref.record_id, ref.length) for ref in refs)

    with (
        (output / "metrics.jsonl").open("x", encoding="utf-8") as log,
        (output / "val.csv").open("x", encoding="utf-8", newline="") as val_log,
    ):
        write_json(output / "run_config.json", metadata)

        def evaluate(step, transitions, baseline=None):
            scores, rows = validate(model, evaluator, refs, velocity_std, args.env_seed, extractor, baseline=step == 0)
            write_json(output / f"val_{step:09d}.json", dict(step=step, metrics=scores, clips=rows))
            delta = scores["rollout_loss"] - baseline["rollout_loss"] if baseline is not None else 0.
            summary = dict(step=step, transitions=transitions, rollout_loss_delta=delta, **scores)
            writer = csv.DictWriter(val_log, fieldnames=summary.keys())
            if step == 0:
                writer.writeheader()
            writer.writerow(summary)
            val_log.flush()
            tqdm.write(f"Step {step} · val rollout_loss {scores['rollout_loss']:.5f} · "
                       f"completed {scores['completed']:.1%}")
            return scores

        baseline = evaluate(0, 0)
        print(json.dumps(dict(step=0, baseline=baseline), allow_nan=False), file=log, flush=True)
        best = math.inf
        transitions = 0
        progress = tqdm(range(1, args.steps + 1), desc="PPO", unit="step", dynamic_ncols=True)
        for step in progress:
            started = time.monotonic()
            batch_indices = rng.integers(len(train), size=args.num_envs)
            targets = prepare(train, batch_indices, args.seed + len(selected) + step)
            model.train()
            batch, metrics = rollout(model, evaluator, targets, velocity_std, seed=args.env_seed, sample=True,
                                     gamma=args.gamma)
            metrics.update(update(model, optimizer, batch, epochs=args.epochs, minibatch=args.minibatch,
                                  clip=args.clip, gamma=args.gamma, gae_lambda=args.gae_lambda,
                                  target_kl=args.target_kl))
            del batch
            transitions += metrics["transitions"]
            metrics["transitions_per_second"] = metrics["transitions"] / (time.monotonic() - started)
            progress.set_postfix_str(f"reward={metrics['reward']:.3f}, KL={metrics['final_kl']:.4f}, "
                                     f"{metrics['transitions_per_second']:.0f} transitions/s", refresh=False)
            row = dict(step=step, transitions=transitions, train=metrics)
            if step % args.val_every == 0 or step == args.steps:
                scores = row["val"] = evaluate(step, transitions, baseline)
                row["rollout_loss_delta"] = scores["rollout_loss"] - baseline["rollout_loss"]
                payload = dict(**metadata, step=step, transitions=transitions, model_state=model.state_dict(),
                               optimizer_state=optimizer.state_dict(), val=scores, baseline=baseline)
                save_checkpoint(output / "last.pt", payload)
                if scores["rollout_loss"] < best:
                    best = scores["rollout_loss"]
                    save_checkpoint(output / "best.pt", payload)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)


def run(args):
    import mujoco
    from humenv import HumEnv

    device = torch.device(args.device)
    hashes = codec_hashes(args.fb_source, args.vae_checkpoint, args.vae_config, space=args.space)
    codec = load_codec(args.fb_source, args.vae_checkpoint, args.vae_config, device, space=args.space)
    with ExitStack() as stack:
        train, val = open_datasets(args.cache_manifest, args.max_steps,
                                   include_text_features=uses_qwen(args.flow_checkpoint))
        stack.callback(train.close)
        stack.callback(val.close)
        envs = [stack.enter_context(closing(HumEnv(state_init="Default", render_mode=None)))
                for _ in range(args.num_envs)]
        schema = humenv_schema(envs[0], 30)
        evaluator = RolloutEvaluator(envs[0], codec.fb, device, 30, extra_envs=envs[1:])
        extractor = ContactExtractor(evaluator.model, mujoco.MjData(evaluator.model), mujoco, humenv_contact_config())
        train_corrector(args, train, val, codec, schema, evaluator, extractor, hashes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache-manifest", "fb-source", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--space", choices=("z", "m"), default="z", help="Direct commands or VAE reconstruction")
    parser.add_argument("--correction-space", choices=("z", "action", "m"), default="z",
                        help="Apply residuals to decoded Z, FB actions or VAE tokens")
    parser.add_argument("--z-rank", type=int, default=0,
                        help="PPO dimension for Z correction in a train-set PCA basis (0 for full Z)")
    parser.add_argument("--target-kl", type=float, help="Stop further PPO minibatches above this Gaussian KL")
    parser.add_argument("--conditioning", choices=("plan", "reference"), default="plan",
                        help="Use commands and pelvis plan, or full target observations for mocap tracking")
    parser.add_argument("--flow-checkpoint", type=Path, help="Frozen Flow Matching or Flow Cross with a pelvis head")
    parser.add_argument("--text-cache", type=Path, help="LLM2Vec cache matching the frozen Flow checkpoint")
    parser.add_argument("--inference-steps", type=int, default=50)
    parser.add_argument("--init-checkpoint", type=Path, help="Warm-start a compatible corrector with a new optimizer")
    parser.add_argument("--vae-config", type=Path)
    parser.add_argument("--vae-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1000, help="PPO updates, each using one clip per environment")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=256, help="Exclude longer clips, in transitions")
    parser.add_argument("--train-clips", type=int, help="Restrict training to the first N train clips for debugging")
    parser.add_argument("--stats-clips", type=int, default=128)
    parser.add_argument("--val-every", type=int, default=50)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--val-clips", type=int, default=16)
    selection.add_argument("--val-csv", type=Path, help="Input clip list (record_id, optional horizon). "
                           "Results are written to val.csv under --output-root")
    parser.add_argument("--command-window", type=int, default=1, help="Average future backward features before projection")
    parser.add_argument("--future-frames", type=int, default=6, help="Policy lookahead, 0 disables the temporal encoder")
    parser.add_argument("--disable-root-feedback", action="store_true")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--max-mean", type=float, default=.25)
    parser.add_argument("--action-std", type=float, default=.05)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--clip", type=float, default=.2)
    parser.add_argument("--gamma", type=float, default=.99)
    parser.add_argument("--gae-lambda", type=float, default=.95)
    args = parser.parse_args(argv)
    if args.correction_space == "m" and args.space != "m":
        parser.error("--correction-space m requires --space m and a VAE")
    if args.z_rank < 0 or (args.z_rank and args.correction_space != "z"):
        parser.error("--z-rank must be nonnegative and applies only to --correction-space z")
    if args.target_kl is not None and not (math.isfinite(args.target_kl) and args.target_kl > 0):
        parser.error("--target-kl must be finite and positive")
    try:
        validate_vae_paths(args.space, args.vae_checkpoint, args.vae_config)
    except ValueError as exc:
        parser.error(str(exc))
    if args.text_cache and not args.flow_checkpoint:
        parser.error("--text-cache requires --flow-checkpoint")
    if args.flow_checkpoint and (args.conditioning != "plan" or args.command_window != 1):
        parser.error("--flow-checkpoint requires --conditioning plan and --command-window 1")
    if args.output_root.exists() and (not args.output_root.is_dir() or any(args.output_root.iterdir())):
        parser.error("Choose a new or empty --output-root")
    if min(args.steps, args.inference_steps, args.num_envs, args.max_steps, args.stats_clips, args.val_every, args.val_clips,
           args.command_window, args.width, args.epochs, args.minibatch) < 1 or (
            args.train_clips is not None and args.train_clips < 1):
        parser.error("Counts and command window must be positive")
    if min(args.future_frames, args.seed, args.env_seed) < 0:
        parser.error("Seeds and future frames must be nonnegative")
    if not all(math.isfinite(x) and x > 0 for x in (args.learning_rate, args.action_std, args.max_mean)):
        parser.error("Learning rate, action std and max mean must be finite and positive")
    if not (0 < args.clip < 1 and 0 <= args.gamma <= 1 and 0 <= args.gae_lambda <= 1):
        parser.error("Invalid clip, gamma or GAE lambda")
    run(args)


if __name__ == "__main__":
    main()
