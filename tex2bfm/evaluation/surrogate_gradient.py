"""Check whether one z-to-R gradient step improves real HumEnv execution."""

import argparse
from contextlib import ExitStack
from itertools import zip_longest
import json
import math
from pathlib import Path
from statistics import mean


VARIANTS = ("baseline", "gradient", "random")


def evaluate_clip(evaluator, model, collator, record, args, seed, penalize_incomplete, *, diffusion=None):
    import numpy as np
    import torch
    from tex2bfm.evaluation.compare import signed_heading, tail_heading

    agent = evaluator.agent
    device = evaluator.device
    reference = evaluator.reference(record, args.max_steps)
    initial, _, horizon = reference
    target = collator.encode(record["qpos"][:horizon + 1], record["qvel"][:horizon + 1])
    target = torch.from_numpy(target).to(device)[None]
    initial_state = torch.as_tensor(np.concatenate((initial["qpos"], initial["qvel"])),
                                    dtype=torch.float32, device=device)[None]
    mask = torch.ones((1, horizon), dtype=torch.bool, device=device)
    time = torch.full((1,), 0.5, device=device)
    target_heading = tail_heading(signed_heading(record["qpos"][:horizon + 1, evaluator.root_rotation]), evaluator.fps)

    if diffusion is None:
        def decode(latent):
            return agent.decode_motion_contexts(latent, horizon).float()

        with torch.no_grad():
            sampled = evaluator.sample(record, horizon, seed).float()
        scale = agent.z_scale
    else:
        denoiser, codec, encoder = diffusion

        def decode(latent):
            return codec.decode(latent, [horizon] * len(latent)).float()

        lengths = torch.tensor([horizon], device=device)
        random = torch.Generator(device=device).manual_seed(seed)
        with torch.no_grad():
            embedding = encoder([record["text"]])["vtxt"].to(torch.bfloat16)
            sampled = denoiser.sample(embedding, lengths, steps=args.inference_steps,
                                      guidance=args.cfg, generator=random).latent.float().clone()
        scale = denoiser.latent_std

    def predicted_loss(latent):
        return model.generator_loss(
            decode(latent), mask, time, reference=target, reference_mask=mask, initial_state=initial_state,
            time_min=0.3, time_max=0.9, max_samples=1, penalize_incomplete=penalize_incomplete,
            yaw_weight=args.reference_yaw_weight,
        )

    baseline = sampled.detach().requires_grad_(True)
    base_loss = predicted_loss(baseline)
    gradient, = torch.autograd.grad(base_loss, baseline)
    if not torch.isfinite(gradient).all() or not torch.isfinite(base_loss):
        raise ValueError(f"Non-finite gradient or surrogate loss for {record['task_name']}")

    with torch.no_grad():
        # Compare equally sized steps in standardized latent coordinates.
        direction = gradient if diffusion is None else gradient * scale
        radius = args.step_rms * scale
        grad_rms = direction.double().square().mean().sqrt().item()
        random = torch.randn(sampled.shape, dtype=sampled.dtype, device=device,
                             generator=torch.Generator(device=device).manual_seed(seed + 1_000_000_000))
        random_rms = random.double().square().mean().sqrt().item()
        gradient_variant = sampled - radius * (direction / grad_rms) if grad_rms else sampled
        random_variant = sampled + radius * (random / random_rms)
        variants = (sampled, gradient_variant, random_variant)
        estimates = [base_loss.item(), *(predicted_loss(latent).item() for latent in variants[1:])]
        if not all(math.isfinite(loss) for loss in estimates):
            raise ValueError(f"Non-finite surrogate loss for {record['task_name']}")
        latents = torch.cat(variants)
        if diffusion is None:
            executed = evaluator.execute_batch(latents, reference, args.env_seed)
        else:
            contexts = decode(latents).cpu().numpy()
            executed = evaluator.execute_context_batch(contexts, reference, args.env_seed)
        common_steps = min(score["steps_executed"] for score, _ in executed)
        row = dict(task_name=record["task_name"], steps=horizon, common_steps=common_steps, target_yaw_deg=target_heading,
                   gradient_rms=grad_rms, sample_seed=seed)
        for name, estimate, (score, trace) in zip(VARIANTS, estimates, executed):
            executed_r_loss = None
            if common_steps:
                # Encode the full available rollout before slicing, to keep boundary velocities.
                actual = collator.encode(trace["qpos"], trace["qvel"])[:common_steps]
                actual = torch.from_numpy(actual).to(device)[None]
                executed_r_loss = model.motion_losses(
                    actual, target[:, :common_steps], mask[:, :common_steps],
                    yaw_weight=args.reference_yaw_weight,
                )["reference_loss"].item()
            heading = tail_heading(signed_heading(trace["qpos"][:, evaluator.root_rotation]), evaluator.fps)
            yaw_error = abs(heading - target_heading) if score["completed"] else None
            row[name] = dict(**score, surrogate_loss=estimate, executed_r_loss=executed_r_loss,
                             yaw_error_deg=yaw_error)
    return row


def balanced_tasks(candidates, evaluator, limit):
    from tex2bfm.evaluation.compare import signed_heading, tail_heading

    groups = {"left": [], "right": [], "straight": []}
    target_per_group = math.ceil(limit / len(groups))
    for index, qpos in candidates:
        angle = tail_heading(signed_heading(qpos[:, evaluator.root_rotation]), evaluator.fps)
        group = "left" if angle >= 30 else "right" if angle <= -30 else "straight"
        if len(groups[group]) < target_per_group:
            groups[group].append(index)
        if all(len(items) == target_per_group for items in groups.values()):
            break
    return [i for group in zip_longest(*groups.values()) for i in group if i is not None][:limit]


def load_diffusion(args, device, surrogate):
    import torch

    from tex2bfm.models.latent_diffusion.data import codec_hashes, load_codec
    from tex2bfm.models.latent_diffusion.inference import load_model
    from tex2bfm.text.online import OnlineTextEncoder

    device = torch.device(device)
    denoiser, checkpoint = load_model(args.generator_checkpoint, device)
    if codec_hashes(args.fb_source, args.vae_checkpoint, args.vae_config) != checkpoint["codec_hashes"]:
        raise ValueError("FB/VAE weights and configs must match the diffusion checkpoint")
    if denoiser.config.fps != surrogate["fps"]:
        raise ValueError("Diffusion and reference checkpoints use different frame rates")
    if not 1 <= args.inference_steps <= denoiser.config.diffusion_steps:
        raise ValueError("Invalid DDIM step count for this checkpoint")
    if not (torch.isfinite(denoiser.latent_std) & (denoiser.latent_std > 0)).all():
        raise ValueError("Diffusion latent scales must be positive and finite")
    codec = load_codec(args.fb_source, args.vae_checkpoint, args.vae_config, device)
    if codec.compression != denoiser.compression or codec.vae.latent_dim != denoiser.latent_dim:
        raise ValueError("VAE temporal compression or latent width differs from the diffusion checkpoint")
    options = dict(checkpoint["text"]["encoder"], llm2vec_device=args.text_device or str(device))
    for key in ("llm2vec_base", "llm2vec_adapter"):
        if override := getattr(args, key):
            options[key] = override
        elif not Path(options[key]).is_dir():
            raise FileNotFoundError(f"Supply the same LLM2Vec snapshot via --{key.replace('_', '-')}")
    return (denoiser, codec, OnlineTextEncoder(**options)), checkpoint


def w05_validation_index(dataset):
    return [dict(task_name=name, is_amass=dataset[name]["is_amass"][()] if "is_amass" in dataset[name] else False)
            for name in dataset]


def run(args):
    import h5py
    import humenv
    import numpy as np
    import torch
    from tqdm.auto import tqdm

    from tex2bfm.artifacts import file_sha256
    from tex2bfm.physics.controller import load_fb
    from tex2bfm.evaluation.vae import select_validation_tasks
    from tex2bfm.models.w05.config import GeneratorAdapterConfig
    from tex2bfm.models.rollout_surrogate.model import RolloutReferenceModel
    from tex2bfm.models.w05.train import build_agent, load_generator_weights, read_config
    from tex2bfm.physics.rollout import RolloutEvaluator
    from tex2bfm.models.rollout_surrogate.data import ReferenceCollator

    device = str(torch.device(args.device))
    torch.set_float32_matmul_precision("high")
    checkpoint = torch.load(args.reference_model, map_location="cpu", weights_only=True)
    expected = {
        "format": "rollout_reference_v1",
        "fb_sha256": file_sha256(args.fb_source / "model.safetensors"),
        "fb_config_sha256": file_sha256(args.fb_source / "config.json"),
    }
    vae_hashes = {
        "vae_sha256": file_sha256(args.vae_checkpoint),
        "vae_config_sha256": file_sha256(args.vae_config),
    }
    # The surrogate consumes projected FB commands. Diffusion can probe a different VAE's command distribution.
    if not args.latent_diffusion:
        expected.update(vae_hashes)
    if args.dataset:
        expected["dataset"] = str(args.dataset)
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(f"Reference checkpoint differs from this run in {key}")

    diffusion = None
    if args.latent_diffusion:
        diffusion, diffusion_checkpoint = load_diffusion(args, device, checkpoint)
        fb = agent = diffusion[1].fb
        weights = "model_state"
        args.max_steps = min(args.max_steps, diffusion[0].config.max_steps)
    else:
        cfg = read_config(GeneratorAdapterConfig(), args.generator_config)
        cfg.vae_checkpoint_path = str(args.vae_checkpoint)
        cfg.vae_config_path = str(args.vae_config)
        cfg.backbone_checkpoint_path = ""
        cfg.compile = cfg.use_ema = False
        cfg.freeze_vae_encoder = cfg.freeze_vae_decoder = True
        if not math.isfinite(cfg.z_scale) or cfg.z_scale <= 0:
            raise ValueError("The generator must have a positive, finite z_scale")
        fb = load_fb(args.fb_source, "cpu")
        fb_config = json.loads((args.fb_source / "config.json").read_text(encoding="utf-8"))
        agent = build_agent(fb_config, cfg, fb, device)
        weights = load_generator_weights(agent, args.generator_checkpoint, use_ema=not args.no_ema)
        agent.eval().requires_grad_(False)

    with ExitStack() as resources:
        collator = ReferenceCollator(checkpoint["fps"])
        builder = collator.builder
        resources.callback(builder.environment.close)
        if checkpoint["schema"] != builder.schema.to_dict() or checkpoint["model_config"]["z_dim"] != fb.cfg.archi.z_dim:
            raise ValueError("Reference checkpoint uses a different HumEnv schema or FB latent width")
        model = RolloutReferenceModel(builder.schema, checkpoint["fps"], **checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state"], strict=True)
        model.to(device).eval().requires_grad_(False)
        envs = []
        for _ in VARIANTS:
            env = humenv.HumEnv(state_init="Default", render_mode=None)
            resources.callback(env.close)
            envs.append(env)
        evaluator = RolloutEvaluator(envs[0], agent, device, checkpoint["fps"], extra_envs=envs[1:])
        source_info = None
        if diffusion is not None:
            from tex2bfm.models.latent_diffusion.data import humenv_schema

            schema = humenv_schema(envs[0], evaluator.fps)
            if schema.to_dict() != diffusion_checkpoint["schema"]:
                raise ValueError("HumEnv schema differs from the diffusion checkpoint")

        if args.cache_manifest:
            from tex2bfm.data.generator import GeneratorShardDataset

            dataset = GeneratorShardDataset(args.cache_manifest, "val", args.max_steps + 1,
                                            include_text_features=diffusion is None)
            resources.callback(dataset.close)

            def candidates():
                for i in np.random.default_rng(args.seed).permutation(len(dataset)):
                    entry = dataset.records[i]
                    if not 1 <= entry.z_length <= args.max_steps:
                        continue
                    handle = dataset._get_handle(entry.shard)
                    if {"qpos_values", "qvel_values"} <= set(handle):
                        yield i, dataset._read_slice(handle, "qpos", entry.local_index)

            tasks = balanced_tasks(candidates(), evaluator, args.limit)
            if not tasks:
                raise ValueError("No physical references in the manifest validation split")
            read_record = dataset.__getitem__
        elif args.v2_dataset:
            from tex2bfm.models.latent_diffusion.dataset_v2 import open_dataset_v2

            settings = diffusion_checkpoint.get("dataset_v2", {})
            ratio = args.v2_val_ratio if args.v2_val_ratio is not None else settings.get("val_ratio", .1)
            seed = args.v2_split_seed if args.v2_split_seed is not None else settings.get("split_seed", 42)
            _, dataset, skipped = open_dataset_v2(args.v2_dataset, diffusion[0].config.max_steps,
                                                 schema, val_ratio=ratio, split_seed=seed)
            resources.callback(dataset.close)
            # The legacy surrogate used a row split of this HDF5. Exclude its training rows as well.
            held_out = None
            if Path(checkpoint.get("dataset", "")).name == args.v2_dataset.name:
                with h5py.File(args.v2_dataset, "r") as handle:
                    held_out = set(select_validation_tasks(w05_validation_index(handle),
                                                           checkpoint["val_ratio"], checkpoint["split_seed"]))

            def candidates():
                for i in np.random.default_rng(args.seed).permutation(len(dataset)):
                    entry = dataset.records[i]
                    if (entry.z_length <= args.max_steps and
                            (held_out is None or entry.record_id in held_out)):
                        yield i, dataset.group(entry.record_id)["qpos"][:]

            tasks = balanced_tasks(candidates(), evaluator, args.limit)
            if not tasks:
                raise ValueError("No eligible clips in DATASET_V2 validation for the selected splits and horizon")
            read_record = dataset.__getitem__
            source_info = dict(path=str(args.v2_dataset), val_ratio=ratio, split_seed=seed,
                               restricted_to_surrogate_source_val=held_out is not None, skipped=skipped)
        else:
            dataset = resources.enter_context(h5py.File(args.dataset, "r"))
            tasks = select_validation_tasks(w05_validation_index(dataset), checkpoint["val_ratio"],
                                            checkpoint["split_seed"])
            required = ("qpos", "qvel", "observation", "ctxt_qwen", "vtxt")
            tasks = [name for name in tasks if all(key in dataset[name] for key in required)][:args.limit]
            if not tasks:
                raise ValueError("No held-out AMASS clips with states and text conditioning")

            def read_record(name):
                group = dataset[name]
                return {"task_name": name, **{key: group[key][()] for key in (*required, "mask_qwen") if key in group}}

        args.output_root.mkdir(parents=True, exist_ok=True)
        rows = []
        with (args.output_root / "clips.jsonl").open("x", encoding="utf-8") as log:
            for i, name in enumerate(tqdm(tasks, desc="Gradient check", unit="clip", dynamic_ncols=True)):
                row = evaluate_clip(evaluator, model, collator, read_record(name), args, args.seed + i,
                                    checkpoint["has_incomplete"], diffusion=diffusion)
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()

    summary = dict(clips=len(rows), step_rms=args.step_rms, reference_epoch=checkpoint["epoch"],
                   reference_model=str(args.reference_model), generator_checkpoint=str(args.generator_checkpoint),
                   generator_weights=weights, seed=args.seed, env_seed=args.env_seed, max_steps=args.max_steps,
                   reference_yaw_weight=args.reference_yaw_weight,
                   cache_manifest=str(args.cache_manifest) if args.cache_manifest else None,
                   zero_gradients=sum(not row["gradient_rms"] for row in rows))
    if diffusion is not None:
        summary.update(generator="latent_diffusion", generator_step=diffusion_checkpoint["step"],
                       cfg=args.cfg, inference_steps=args.inference_steps, v2_dataset=source_info,
                       same_vae=all(checkpoint.get(key) == value for key, value in vae_hashes.items()))
    tolerance = 1e-6
    for name in VARIANTS:
        pairs = [(row[name], row["baseline"]) for row in rows]
        improved = sum(candidate["rollout_loss"] + tolerance < base["rollout_loss"]
                       and candidate["coverage"] >= base["coverage"] and not candidate["numerical_failure"]
                       for candidate, base in pairs)
        r_losses = [candidate["executed_r_loss"] for candidate, _ in pairs if candidate["executed_r_loss"] is not None]
        yaw_deltas = [candidate["yaw_error_deg"] - base["yaw_error_deg"] for candidate, base in pairs
                      if candidate["yaw_error_deg"] is not None and base["yaw_error_deg"] is not None]
        turning_deltas = [candidate["yaw_error_deg"] - base["yaw_error_deg"] for row, (candidate, base) in zip(rows, pairs)
                          if abs(row["target_yaw_deg"]) >= 30
                          and candidate["yaw_error_deg"] is not None and base["yaw_error_deg"] is not None]
        summary[name] = dict(
            surrogate_loss=mean(candidate["surrogate_loss"] for candidate, _ in pairs),
            executed_r_loss=mean(r_losses) if r_losses else None,
            rollout_loss=mean(candidate["rollout_loss"] for candidate, _ in pairs),
            coverage=mean(candidate["coverage"] for candidate, _ in pairs),
            improved_vs_baseline=improved,
            lower_coverage_vs_baseline=sum(candidate["coverage"] < base["coverage"] for candidate, base in pairs),
            yaw_error_delta_deg=mean(yaw_deltas) if yaw_deltas else None,
            turn_yaw_error_delta_deg=mean(turning_deltas) if turning_deltas else None,
            yaw_samples=len(yaw_deltas), turn_yaw_samples=len(turning_deltas),
        )
    if diffusion is not None:
        pairs = [(row["gradient"], row["random"]) for row in rows]
        summary["gradient_vs_random"] = dict(
            mean_rollout_loss_delta=mean(gradient["rollout_loss"] - random["rollout_loss"]
                                         for gradient, random in pairs),
            wins=sum(gradient["rollout_loss"] + tolerance < random["rollout_loss"]
                     and gradient["coverage"] >= random["coverage"]
                     and not gradient["numerical_failure"] for gradient, random in pairs),
        )
    report = json.dumps(summary, indent=2, allow_nan=False)
    (args.output_root / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path)
    source.add_argument("--cache-manifest", type=Path, help="Use physical clips from the manifest val split")
    source.add_argument("--v2-dataset", type=Path, help="Use captioned DATASET_V2 validation with latent diffusion")
    for name in ("fb-source", "vae-checkpoint", "vae-config", "generator-checkpoint", "reference-model", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--generator-config", type=Path, help="Required for W05")
    parser.add_argument("--latent-diffusion", action="store_true", help="Use a latent diffusion generator checkpoint")
    parser.add_argument("--v2-val-ratio", type=float)
    parser.add_argument("--v2-split-seed", type=int)
    parser.add_argument("--cfg", type=float, default=1.)
    parser.add_argument("--inference-steps", type=int, default=50)
    parser.add_argument("--text-device")
    parser.add_argument("--llm2vec-base")
    parser.add_argument("--llm2vec-adapter")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=256)
    parser.add_argument("--step-rms", type=float, default=0.05, help="Perturbation RMS in standardized latent units")
    parser.add_argument("--reference-yaw-weight", type=float, default=0.)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args(argv)
    if args.latent_diffusion:
        if args.dataset or args.generator_config or args.no_ema:
            parser.error("Latent diffusion uses --cache-manifest or --v2-dataset and stores its config and weights")
        if not math.isfinite(args.cfg) or args.cfg < 1 or args.inference_steps < 1:
            parser.error("Expected finite --cfg >= 1 and positive --inference-steps")
    elif args.v2_dataset or args.generator_config is None:
        parser.error("W05 requires --generator-config and uses --cache-manifest or --dataset")
    if args.v2_val_ratio is not None and not 0 < args.v2_val_ratio < 1:
        parser.error("--v2-val-ratio must be between 0 and 1")
    if min(args.limit, args.max_steps) < 1 or not math.isfinite(args.step_rms) or args.step_rms <= 0:
        parser.error("Limit, horizon and step RMS must be positive and finite")
    if not math.isfinite(args.reference_yaw_weight) or args.reference_yaw_weight < 0:
        parser.error("--reference-yaw-weight must be finite and nonnegative")
    if not 0 <= args.seed <= 2**32 - args.limit - 1_000_000_000 or not 0 <= args.env_seed < 2**32:
        parser.error("Seeds must be nonnegative and fit in 32 bits with per-clip offsets")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    run(args)


if __name__ == "__main__":
    main()
