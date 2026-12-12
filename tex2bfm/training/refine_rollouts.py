"""Evaluate full generator samples in HumEnv or collect better executed training latents."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from tex2bfm.artifacts import file_sha256
from tex2bfm.physics.controller import load_fb
from tex2bfm.models.w05.train import build_agent, load_generator_weights, read_config, split_indices
from tex2bfm.physics.rollout import RolloutEvaluator


def refine(evaluator, latent, reference, seed, rng, basis, scale, args, baseline):
    """Cross-entropy search over a few time knots and latent directions."""
    import torch

    length, _ = latent.shape[1:]
    knots = min(length, args.knots)
    weights = np.stack([
        np.interp(np.arange(length), np.linspace(0, length - 1, knots), row)
        for row in np.eye(knots)
    ], axis=1)
    mean = np.zeros((knots, len(basis)))
    std = np.full_like(mean, args.radius)
    incumbent = np.zeros_like(mean)
    best_latent, best = latent, baseline[0]
    for _ in range(args.iterations):
        population = rng.normal(mean, std, size=(args.population, *mean.shape))
        population[0] = incumbent
        candidates = []
        for coefficients in population:
            delta = weights @ coefficients @ basis
            rms = np.sqrt(np.mean((delta / scale) ** 2))
            if rms > args.radius:
                coefficients *= args.radius / rms
                delta *= args.radius / rms
            candidates.append(latent + torch.as_tensor(delta, dtype=latent.dtype, device=latent.device))

        ranking = []
        batch_size = args.rollout_batch_size
        for start in range(0, len(candidates), batch_size):
            group = candidates[start:start + batch_size]
            scores = evaluator.execute_batch(torch.cat(group, dim=0), reference, seed)
            for i, (score, _) in enumerate(scores, start=start):
                cost = score["rollout_loss"]
                if score["coverage"] < baseline[0]["coverage"] or score["numerical_failure"]:
                    cost = math.inf
                ranking.append(cost)
                if cost < best["rollout_loss"]:
                    best_latent, best, incumbent = candidates[i], score, population[i].copy()
        elite = np.argsort(ranking, kind="stable")[:args.elites]
        elite = elite[np.isfinite(np.asarray(ranking)[elite])]
        if len(elite) < 2:
            break
        mean = population[elite].mean(axis=0)
        std = np.maximum(population[elite].std(axis=0), args.radius * 0.05)
    if best_latent is latent:
        return latent, *baseline, False
    baseline_repeat, _ = evaluator.execute(latent, reference, seed)
    confirmed, rollout = evaluator.execute(best_latent, reference, seed)
    noise = abs(baseline_repeat["rollout_loss"] - baseline[0]["rollout_loss"])
    accepted = (
        not confirmed["numerical_failure"]
        and confirmed["coverage"] >= max(baseline_repeat["coverage"], baseline[0]["coverage"])
        and confirmed["rollout_loss"] + noise + args.min_gain
        < min(baseline_repeat["rollout_loss"], baseline[0]["rollout_loss"])
    )
    return (best_latent, confirmed, rollout, True) if accepted else (latent, *baseline, False)


def run(args):
    import humenv
    import mujoco
    import torch
    from tqdm.auto import tqdm
    from tex2bfm.models.w05.config import GeneratorAdapterConfig
    from tex2bfm.data.hdf5 import TextMotionBuffer

    device = str(torch.device(args.device))
    torch.set_float32_matmul_precision("high")
    cfg = read_config(GeneratorAdapterConfig(), args.generator_config)
    cfg.vae_checkpoint_path = str(args.vae_checkpoint.resolve())
    cfg.vae_config_path = str(args.vae_config.resolve())
    cfg.backbone_checkpoint_path = ""
    cfg.compile = cfg.use_ema = False
    cfg.freeze_vae_encoder = cfg.freeze_vae_decoder = True
    fb = load_fb(args.fb_source, "cpu")
    fb_config = json.loads((args.fb_source / "config.json").read_text())
    agent = build_agent(fb_config, cfg, fb, device)
    if agent.vae_cfg.input_width != fb.cfg.archi.z_dim:
        raise ValueError("VAE input width differs from FB latent width")
    weights = load_generator_weights(agent, args.generator_checkpoint, use_ema=not args.no_ema)
    agent.eval().requires_grad_(False)
    buffer = TextMotionBuffer(str(args.dataset.resolve()), keys=[
        "qpos", "qvel", "observation", "ctxt_qwen", "vtxt", "mask_qwen", "is_amass",
    ])
    train, val = split_indices(buffer.storage, args.val_ratio, args.split_seed)
    names = [str(record["task_name"]) for record in buffer.storage]
    if len(set(names)) != len(names):
        raise ValueError("Expected unique task names in the dataset")
    if args.split == "train":
        required = {"qpos", "qvel", "observation", "ctxt_qwen", "vtxt"}
        eligible = [i for i in train if required.issubset(buffer.storage[i])]
        if not eligible:
            raise ValueError("No training record has both physical states and text conditioning")
        print(f"Train records with physical states and text: {len(eligible)}/{len(train)}", flush=True)
        indices = eligible[:args.limit]
    else:
        indices = val[:args.limit]
    records = [buffer.storage[i] for i in indices]
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as resources:
        lanes = min(args.rollout_batch_size, args.population) if args.split == "train" else 1
        envs = []
        for _ in range(lanes):
            env = humenv.HumEnv(state_init="Default", render_mode=None)
            resources.callback(env.close)
            envs.append(env)
        step_pool = resources.enter_context(ThreadPoolExecutor(max_workers=lanes)) if lanes > 1 else None
        env = envs[0]
        evaluator = RolloutEvaluator(env, agent, device, args.reference_fps,
                                     extra_envs=envs[1:], step_pool=step_pool)
        data_digest = hashlib.sha256()
        for record in records:
            for key in ("qpos", "qvel", "observation", "vtxt", "ctxt_qwen", "mask_qwen"):
                if key in record:
                    array = np.asarray(record[key])
                    data_digest.update(str((key, array.shape, array.dtype)).encode())
                    data_digest.update(array.tobytes())
        config = {
            "format": "generator_rollout_latents_v1", "dataset": str(args.dataset.resolve()),
            "split": args.split, "split_seed": args.split_seed, "val_ratio": args.val_ratio,
            "generator_sha256": file_sha256(args.generator_checkpoint),
            "fb_sha256": file_sha256(args.fb_source / "model.safetensors"),
            "fb_config_sha256": file_sha256(args.fb_source / "config.json"),
            "vae_sha256": file_sha256(args.vae_checkpoint),
            "vae_config_sha256": file_sha256(args.vae_config),
            "generator_config": asdict(cfg), "weights": weights,
            "fps": evaluator.fps, "mujoco": mujoco.__version__, "device": device,
            "physics_timestep": evaluator.model.opt.timestep,
            "action_repeat": env.unwrapped.action_repeat,
            "tasks": [names[i] for i in indices],
            "data_sha256": data_digest.hexdigest(),
            "search": {key: getattr(args, key) for key in (
                "seed", "env_seed", "max_steps", "iterations", "population", "elites",
                "knots", "directions", "radius", "min_gain",
            )},
        }
        if lanes > 1:
            config["search"]["rollout_batch_size"] = lanes
        config_path = output / "run_config.json"
        encoded = json.dumps(config, sort_keys=True, indent=2)
        if config_path.exists():
            if config_path.read_text(encoding="utf-8") != encoded:
                raise ValueError("Rollout configuration changed. Choose a new output directory.")
        else:
            if any(output.iterdir()):
                raise ValueError("Choose an empty rollout output directory")
            config_path.write_text(encoded, encoding="utf-8")
        with torch.inference_mode():
            references, latents = [], []
            for i, record in enumerate(tqdm(records, desc="Sampling latents", unit="clip", dynamic_ncols=True)):
                reference = evaluator.reference(record, args.max_steps)
                references.append(reference)
                latents.append(evaluator.sample(record, reference[2], args.seed + i))
            rng = np.random.default_rng(args.seed)
            if args.split == "train":
                bank = np.concatenate([latent[0].float().cpu().numpy() for latent in latents])
                if not np.isfinite(bank).all():
                    raise ValueError("The generator produced non-finite motion latents")
                centered = bank - bank.mean(axis=0)
                scale = np.maximum(bank.std(axis=0), 0.01)
                _, _, directions = np.linalg.svd(centered / scale, full_matrices=False)
                basis = directions[:args.directions] * scale

            rows = []
            progress = tqdm(zip(records, latents, references), total=len(records),
                            desc="HumEnv rollouts", unit="clip", dynamic_ncols=True)
            for i, (record, latent, reference) in enumerate(progress):
                sample = output / f"{i:06d}.npz"
                name = str(record["task_name"])
                noise_rng = np.random.default_rng(rng.integers(2**63))
                if sample.exists():
                    with np.load(sample, allow_pickle=False) as saved:
                        row = json.loads(saved["metrics"].item())
                    if row["task_name"] != name or row["horizon"] != reference[2]:
                        raise ValueError(f"Saved sample differs from the current reference: {sample}")
                else:
                    baseline = evaluator.execute(latent, reference, args.env_seed)
                    score, rollout = baseline
                    selected, accepted = latent, False
                    if args.split == "train":
                        selected, score, rollout, accepted = refine(
                            evaluator, latent, reference, args.env_seed, noise_rng, basis, scale, args, baseline,
                        )
                    row = {
                        "task_name": name, "horizon": reference[2], "sample_seed": args.seed + i,
                        "accepted": accepted, "baseline": baseline[0], "selected": score,
                    }
                    with sample.with_suffix(".tmp").open("wb") as stream:
                        np.savez_compressed(
                            stream, metrics=json.dumps(row), m_base=latent[0].float().cpu().numpy(),
                            m_target=selected[0].float().cpu().numpy(), qpos_start=reference[0]["qpos"],
                            qvel_start=reference[0]["qvel"], z_base=baseline[1]["z"],
                            qpos_base=baseline[1]["qpos"], qvel_base=baseline[1]["qvel"],
                            z=rollout["z"], qpos=rollout["qpos"], qvel=rollout["qvel"],
                        )
                    sample.with_suffix(".tmp").replace(sample)
                rows.append(row)
                tqdm.write(f"{name}: {row['baseline']['rollout_loss']:.4f} → "
                           f"{row['selected']['rollout_loss']:.4f} (accepted={row['accepted']})")
            summary = {
                "samples": len(rows),
                "accepted": sum(row["accepted"] for row in rows),
                "baseline_loss": float(np.mean([row["baseline"]["rollout_loss"] for row in rows])),
                "selected_loss": float(np.mean([row["selected"]["rollout_loss"] for row in rows])),
                "baseline_coverage": float(np.mean([row["baseline"]["coverage"] for row in rows])),
                "selected_coverage": float(np.mean([row["selected"]["coverage"] for row in rows])),
            }
            (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "generator-checkpoint", "generator-config", "vae-checkpoint",
                 "vae-config", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fb-source", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="train",
                        help="Search only on train. Validation executes standalone generator samples.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=240, help="Maximum control steps per clip")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--reference-fps", type=float, default=30)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--elites", type=int, default=4)
    parser.add_argument("--rollout-batch-size", type=int, default=1,
                        help="Number of CEM candidates to execute together in independent HumEnv instances")
    parser.add_argument("--knots", type=int, default=4)
    parser.add_argument("--directions", type=int, default=8)
    parser.add_argument("--radius", type=float, default=0.25, help="Maximum RMS change in standardized latent units")
    parser.add_argument("--min-gain", type=float, default=0.001)
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args()
    if min(args.limit, args.max_steps, args.iterations, args.knots, args.directions) < 1:
        parser.error("Limits and search dimensions must be positive")
    if args.rollout_batch_size < 1:
        parser.error("--rollout-batch-size must be positive")
    if not 2 <= args.elites < args.population:
        parser.error("Expected 2 <= --elites < --population")
    if not (math.isfinite(args.radius) and args.radius > 0 and math.isfinite(args.min_gain) and args.min_gain > 0):
        parser.error("Radius and minimum gain must be finite and positive")
    if min(args.seed, args.env_seed) < 0 or not 0 < args.val_ratio < 1:
        parser.error("Expected nonnegative seeds and 0 < --val-ratio < 1")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    run(args)


if __name__ == "__main__":
    main()
