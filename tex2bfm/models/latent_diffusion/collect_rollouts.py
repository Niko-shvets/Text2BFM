"""Collect paired HumEnv executions of diffusion commands for z-to-R training."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from tex2bfm.artifacts import file_sha256
from tex2bfm.data.prepare_split import SUFFIX
from tex2bfm.physics.rollout import RolloutEvaluator
from .data import codec_hashes, humenv_schema, load_codec, open_datasets
from .inference import load_model
from .text import caption_index, read_cached_vectors


def collection_config(output, config):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "run_config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError("Collection configuration changed. Choose a new output directory.")
        return
    temporary = path.with_suffix(".tmp")
    if any(entry != temporary for entry in output.iterdir()):
        raise ValueError("Choose a new or empty rollout directory")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
    temporary.replace(path)


def save_pair(path, task, horizon, scores):
    (baseline, base), (perturbed, trial) = scores
    accepted = (not perturbed["numerical_failure"] and perturbed["coverage"] >= baseline["coverage"]
                and perturbed["rollout_loss"] < baseline["rollout_loss"])
    row = dict(task_name=task, horizon=horizon, accepted=accepted, has_pair=True,
               baseline=baseline, selected=perturbed)
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, metrics=json.dumps(row, allow_nan=False), z_base=base["z"],
                            qpos_base=base["qpos"], qvel_base=base["qvel"],
                            z=trial["z"], qpos=trial["qpos"], qvel=trial["qvel"])
    path.with_suffix(".tmp").replace(path)


def run(args):
    import mujoco
    from humenv import HumEnv

    device = torch.device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    if not 1 <= args.inference_steps <= model.config.diffusion_steps:
        raise ValueError("Invalid DDIM step count for this checkpoint")
    hashes = codec_hashes(args.fb_source, args.vae_checkpoint, args.vae_config)
    if hashes != checkpoint["codec_hashes"]:
        raise ValueError("FB/VAE weights and configs must match the diffusion checkpoint")
    codec = load_codec(args.fb_source, args.vae_checkpoint, args.vae_config, device)
    if codec.compression != model.compression or codec.vae.latent_dim != model.latent_dim:
        raise ValueError("VAE temporal compression or latent width differs from the diffusion checkpoint")
    manifest_hash = file_sha256(args.cache_manifest)
    if checkpoint.get("manifest_sha256") != manifest_hash:
        raise ValueError("Use the Bones training manifest recorded in the diffusion checkpoint")
    cache_path = args.text_cache or Path(checkpoint["text_cache"])
    args.max_steps = min(args.max_steps, model.config.max_steps)

    with ExitStack() as resources, torch.inference_mode():
        train, val = open_datasets(args.cache_manifest, model.config.max_steps)
        resources.callback(train.close)
        resources.callback(val.close)
        eligible = [i for i, record in enumerate(train.records) if record.z_length <= args.max_steps]
        rng = np.random.default_rng(args.seed)
        indices = rng.permutation(eligible)[:args.limit].tolist()
        records = [train.records[i] for i in indices]
        groups = [SUFFIX.sub("", record.name).removesuffix("_M") for record in records]
        if len(set(groups)) < 2:
            raise ValueError("The replay needs at least two original Bones motions at this horizon")
        captions, fingerprint = caption_index(record.text for dataset in (train, val) for record in dataset.records)
        vectors = read_cached_vectors(cache_path, captions, fingerprint, checkpoint["text"], model.text_dim)
        del checkpoint["model_state"]
        env, paired_env = (resources.enter_context(HumEnv(state_init="Default", render_mode=None)) for _ in range(2))
        fps = model.config.fps
        if humenv_schema(env, fps).to_dict() != checkpoint["schema"]:
            raise ValueError("HumEnv schema differs from the diffusion checkpoint")
        evaluator = RolloutEvaluator(env, codec.fb, device, fps, extra_envs=(paired_env,))
        model_options = env.unwrapped
        config = dict(format="generator_rollout_latents_v1", split="train", dataset=str(args.cache_manifest),
                      manifest_sha256=manifest_hash, source_groups=groups, tasks=[record.record_id for record in records],
                      generator_sha256=file_sha256(args.checkpoint), text_cache_sha256=file_sha256(cache_path),
                      fb_sha256=hashes["fb_weights"], fb_config_sha256=hashes["fb_config"],
                      vae_sha256=hashes["vae_weights"], vae_config_sha256=hashes["vae_config"],
                      fps=fps, mujoco=mujoco.__version__, physics_timestep=model_options.model.opt.timestep,
                      action_repeat=model_options.action_repeat,
                      device=str(device), collector="diffusion_random_pair",
                      sampling={key: getattr(args, key) for key in (
                          "seed", "env_seed", "cfg", "inference_steps", "max_steps", "batch_size", "step_rms",
                      )})
        collection_config(args.output_root, config)
        for start in tqdm(range(0, len(records), args.batch_size), desc="Collect HumEnv pairs", unit="batch"):
            group = records[start:start + args.batch_size]
            paths = [args.output_root / f"{start + offset:06d}.npz" for offset in range(len(group))]
            if all(path.is_file() for path in paths):
                continue
            horizons = [record.z_length for record in group]
            lengths = torch.tensor(horizons, device=device)
            random = torch.Generator(device=device).manual_seed(args.seed + start)
            text = vectors.batch([record.text for record in group], device).to(torch.bfloat16)
            sampled = model.sample(text, lengths, steps=args.inference_steps, guidance=args.cfg, generator=random).latent
            for offset, (path, record, horizon) in enumerate(zip(paths, group, horizons, strict=True)):
                if path.is_file():
                    continue
                clip = train[indices[start + offset]]
                reference = evaluator.reference(clip, horizon)
                if reference[2] != horizon:
                    raise ValueError(f"{record.record_id}: manifest length differs from its HumEnv states")
                tokens = math.ceil(horizon / codec.compression)
                latent = sampled[offset, :tokens]
                # The perturbation is independent of which earlier files already exist on resume.
                perturb = torch.Generator(device=device).manual_seed(args.seed + 2**32 + start + offset)
                noise = torch.randn(latent.shape, device=device, generator=perturb)
                delta = args.step_rms * model.latent_std * noise / noise.square().mean().sqrt().clamp_min(1e-8)
                commands = codec.decode(torch.stack((latent, latent + delta)), [horizon, horizon])
                if not torch.isfinite(commands).all():
                    raise ValueError(f"{record.record_id}: non-finite FB commands")
                scores = evaluator.execute_context_batch(commands.cpu().numpy(), reference, args.env_seed)
                save_pair(path, record.record_id, horizon, scores)
    print(f"Saved {len(records)} paired clips in {args.output_root}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "cache-manifest", "fb-source", "vae-checkpoint", "vae-config", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--text-cache", type=Path, help="Defaults to the exact cache recorded by diffusion training")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=8192)
    parser.add_argument("--max-steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16, help="DDIM sampling batch size")
    parser.add_argument("--inference-steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, default=1.)
    parser.add_argument("--step-rms", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.limit < 2 or min(args.max_steps, args.batch_size, args.inference_steps) < 1:
        parser.error("Use at least two clips and positive horizon and batch settings")
    if not math.isfinite(args.cfg) or args.cfg < 1 or not math.isfinite(args.step_rms) or args.step_rms <= 0:
        parser.error("Expected finite CFG >= 1 and positive finite RMS")
    if min(args.seed, args.env_seed) < 0 or max(args.seed, args.env_seed) >= 2**32:
        parser.error("Seeds must be in [0, 2**32)")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    run(args)


if __name__ == "__main__":
    main()
