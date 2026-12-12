"""Compare direct, VAE, and text-generated FB commands on the same HumEnv clips."""

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import re
from statistics import mean

METRICS = ("rollout_loss", "coverage", "pose_m", "root_m", "rotation_rad",
           "completed", "numerical_failure")


def load_records(dataset, split_seed, val_ratio, limit, tasks, z_source, *,
                 validation_tasks=None, text_pattern=None):
    from tex2bfm.evaluation.vae import select_validation_tasks
    from tex2bfm.data.hdf5 import TextMotionBuffer

    keys = ["is_amass", "text"] if text_pattern else ["is_amass"]
    index = TextMotionBuffer(str(dataset), keys=keys).storage
    held_out = select_validation_tasks(index, val_ratio, split_seed)
    if validation_tasks is not None and held_out != validation_tasks:
        raise ValueError("The dataset's validation split differs from the saved training run")
    if text_pattern:
        matches = {record["task_name"] for record in index
                   if text_pattern.search(str(record.get("text", "")))}
        held_out = [name for name in held_out if name in matches]
        if not held_out:
            raise ValueError(f"No held-out AMASS caption matches {text_pattern.pattern!r}")
    if tasks:
        invalid = set(tasks).difference(held_out)
        if invalid:
            raise ValueError(f"Tasks outside the held-out AMASS split: {', '.join(sorted(invalid))}")
    names = tasks or held_out[:limit]
    required = ["qpos", "qvel", "observation", "ctxt_qwen", "vtxt"]
    if z_source == "cached":
        required.append("fb_traj_embedding")
    records = TextMotionBuffer(str(dataset), keys=[*required, "mask_qwen", "text", "group"],
                               task_names=set(names)).storage
    by_name = {record["task_name"]: record for record in records}
    for name in names:
        if name not in by_name:
            raise ValueError(f"Selected task disappeared from the dataset: {name}")
        missing = set(required).difference(by_name[name])
        if missing:
            raise ValueError(f"Missing fields for {name}: {', '.join(sorted(missing))}")
    return [by_name[name] for name in names]


def evaluate_clip(evaluator, record, max_steps, z_source, sample_seeds, env_seed, guidance):
    import numpy as np
    import torch
    from tex2bfm.models.vae.checkpoint import reconstruct

    agent = evaluator.agent
    reference = evaluator.reference(record, max_steps)
    horizon = reference[2]
    expected = (horizon, agent.cfg.archi.z_dim)
    if z_source == "cached":
        z_input = np.asarray(record["fb_traj_embedding"], dtype=np.float32)
        if z_input.shape != (len(record["qpos"]) - 1, expected[1]):
            raise ValueError("Cached FB contexts must describe every recorded transition")
        z_input = z_input[:horizon]
    else:
        observation = np.asarray(record["observation"], dtype=np.float32)
        if observation.shape != (len(record["qpos"]), agent.cfg.obs_dim):
            raise ValueError("Observation dimensions differ from the selected FB")
        if not np.isfinite(observation[:horizon + 1]).all():
            raise ValueError("Reference observations contain NaN/Inf")
        next_obs = torch.as_tensor(observation[1:horizon + 1], device=evaluator.device)
        z_input = agent.goal_inference(next_obs).float().cpu().numpy()
    if z_input.shape != expected or not np.isfinite(z_input).all():
        raise ValueError("Expected one finite reference FB context per step")

    compression = agent.vae_cfg.stride_t ** agent.vae_cfg.down_t
    z_recon = reconstruct(agent.vae, z_input, compression, evaluator.device)
    controls, traces = {}, {}
    for name, commands in (("direct", z_input), ("vae", z_recon)):
        z = agent.project_z(torch.as_tensor(commands, device=evaluator.device)).float().cpu().numpy()
        controls[name], traces[name] = evaluator.execute_contexts(z, reference, env_seed)

    generated = {}
    for variant, scale in guidance.items():
        generated[variant] = []
        for index, seed in enumerate(sample_seeds):
            latent = evaluator.sample(record, horizon, seed, guidance_scale=scale)
            score, trace = evaluator.execute(latent, reference, env_seed)
            key = f"{variant}_{index:03d}"
            traces[key] = trace
            generated[variant].append(dict(sample_seed=seed, trace=key, **score))

    row = dict(task_name=record["task_name"], text=str(record.get("text", "")),
               group=str(record.get("group", "")), horizon=horizon,
               z_reconstruction_mse=float(np.mean((z_recon - z_input) ** 2)),
               **controls, generated=generated)
    return row, traces


def summarize(rows, variants):
    """Average seeds within a clip, then weight clips equally in paired comparisons."""
    def measures(scores):
        values = {key: [float(s[key]) for s in scores if s[key] is not None] for key in METRICS}
        return {key: mean(items) if items else None for key, items in values.items()}

    clips = {name: [row[name] for row in rows] for name in ("direct", "vae")}
    for name in variants:
        clips[name] = [measures(row["generated"][name]) for row in rows]

    averages = {name: measures(scores) for name, scores in clips.items()}
    deltas = {}
    pairs = [("direct", "vae"), ("vae", "generated")]
    pairs.extend(("generated", name) for name in variants if name != "generated")
    for before, after in pairs:
        paired = {}
        for key in METRICS:
            values = [b[key] - a[key] for a, b in zip(clips[before], clips[after])
                      if a[key] is not None and b[key] is not None]
            paired[key] = dict(mean=mean(values) if values else None, clips=len(values))
        deltas[f"{after}_minus_{before}"] = paired
    return dict(clips=len(rows), means=averages, paired_deltas=deltas)


def save_clip(path, row, traces, record, fps):
    import numpy as np

    horizon = row["horizon"]
    arrays = {f"reference_{key}": record[key][:horizon + 1] for key in ("qpos", "qvel")}
    arrays.update((f"{name}_{key}", trace[key]) for name, trace in traces.items()
                  for key in ("qpos", "qvel", "z"))
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, metadata_json=json.dumps(row, ensure_ascii=False), fps=fps, **arrays)
    temporary.replace(path)


def render_clip(path, builder, traces, record, horizon, fps):
    import mediapy
    from tex2bfm.evaluation.render import render_comparison

    tracks = {"Reference": (record["qpos"][:horizon + 1], record["qvel"][:horizon + 1])}
    for label, key in (("Direct FB", "direct"), ("VAE + FB", "vae"), ("Text + VAE + FB", "generated_000")):
        tracks[label] = (traces[key]["qpos"], traces[key]["qvel"])
    mediapy.write_video(str(path), render_comparison(builder, tracks, stride=2), fps=fps / 2)


def run(args):
    import humenv
    import mujoco
    import torch
    from tex2bfm.artifacts import file_sha256
    from tex2bfm.physics.controller import load_fb
    from tex2bfm.models.w05.config import GeneratorAdapterConfig
    from tex2bfm.models.w05.train import build_agent, load_generator_weights, read_config
    from tex2bfm.physics.rollout import RolloutEvaluator

    records = load_records(args.dataset, args.split_seed, args.val_ratio, args.limit, args.task, args.z_source,
                           validation_tasks=args.validation_tasks, text_pattern=args.text_pattern)
    torch.set_float32_matmul_precision("high")
    cfg = read_config(GeneratorAdapterConfig(), args.generator_config)
    cfg.vae_checkpoint_path = str(args.vae_checkpoint)
    cfg.vae_config_path = str(args.vae_config)
    cfg.backbone_checkpoint_path = ""
    cfg.compile = cfg.use_ema = False
    cfg.freeze_vae_encoder = cfg.freeze_vae_decoder = True

    fb_config_path = args.fb_source / "config.json"
    fb = load_fb(args.fb_source, "cpu")
    agent = build_agent(json.loads(fb_config_path.read_text(encoding="utf-8")), cfg, fb, args.device)
    weights = load_generator_weights(agent, args.generator_checkpoint, use_ema=not args.no_ema)
    agent.eval().requires_grad_(False)
    guidance = {"generated": float(cfg.guidance_scale)}
    for scale in dict.fromkeys(args.cfg):
        if scale != cfg.guidance_scale:
            guidance[f"cfg_{scale}"] = scale

    with closing(humenv.HumEnv(state_init="Default", render_mode=None)) as env, torch.inference_mode():
        evaluator = RolloutEvaluator(env, agent, args.device, args.reference_fps)
        if args.render_limit:
            from tex2bfm.physics.reference import ReferenceMotionBuilder, ReferenceMotionBuilderConfig

            builder = ReferenceMotionBuilder(evaluator.model, config=ReferenceMotionBuilderConfig(mode="fast"))
        config = dict(format="generator_baseline_v1", dataset=str(args.dataset),
                      tasks=[record["task_name"] for record in records], split="validation_amass",
                      split_seed=args.split_seed, val_ratio=args.val_ratio, z_source=args.z_source,
                      max_steps=args.max_steps, env_seed=args.env_seed, sample_seeds=args.sample_seeds,
                      device=args.device, fps=evaluator.fps, mujoco=mujoco.__version__, weights=weights,
                      guidance=guidance, inference_steps=cfg.inference_steps, inference_solver=cfg.inference_solver,
                      z_scale=cfg.z_scale, smoothing="none", start="reference_qpos_qvel",
                      render_limit=args.render_limit, physics_timestep=evaluator.model.opt.timestep,
                      action_repeat=env.unwrapped.action_repeat,
                      feedback="live_humenv_proprio", inputs={str(path): file_sha256(path) for path in (
                          fb_config_path, args.fb_source / "model.safetensors", args.vae_checkpoint,
                          args.vae_config, args.generator_checkpoint, args.generator_config)})
        if args.training_run_config is not None:
            config["inputs"][str(args.training_run_config)] = file_sha256(args.training_run_config)
        if args.text_pattern is not None:
            config["text_regex"] = args.text_pattern.pattern

        args.output_root.mkdir(parents=True, exist_ok=True)
        with (args.output_root / "run_config.json").open("x", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2, ensure_ascii=False)
        clips = args.output_root / "clips"
        clips.mkdir()
        rows = []
        with (args.output_root / "comparisons.jsonl").open("x", encoding="utf-8") as report:
            for index, record in enumerate(records):
                row, traces = evaluate_clip(evaluator, record, args.max_steps, args.z_source,
                                            args.sample_seeds, args.env_seed, guidance)
                path = clips / f"{index:04d}.npz"
                row["archive"] = str(path.relative_to(args.output_root))
                if index < args.render_limit:
                    video = path.with_suffix(".mp4")
                    render_clip(video, builder, traces, record, row["horizon"], evaluator.fps)
                    row["video"] = str(video.relative_to(args.output_root))
                save_clip(path, row, traces, record, evaluator.fps)
                report.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                report.flush()
                rows.append(row)
                print(f"[{index + 1}/{len(records)}] {row['task_name']}", flush=True)

        summary = summarize(rows, guidance)
        (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "fb-source", "vae-checkpoint", "vae-config", "generator-checkpoint",
                 "generator-config", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--z-source", choices=("reencode", "cached"), default="reencode")
    parser.add_argument("--limit", type=int, default=32, help="Use the first N held-out AMASS clips in split order")
    parser.add_argument("--task", action="append", help="Evaluate specific held-out task names. Repeat as needed.")
    parser.add_argument("--text-regex", help="Select held-out clips by a case-insensitive caption regex")
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--render-limit", type=int, default=0, help="Render the first N comparisons to MP4")
    parser.add_argument("--training-run-config", type=Path, help="Use and verify the split from the training run")
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--val-ratio", type=float)
    parser.add_argument("--sample-seeds", type=int, nargs="+", default=[12345, 23456, 34567])
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--reference-fps", type=float, default=30)
    parser.add_argument("--cfg", type=float, nargs="+", default=[], help="Extra CFG scales, paired on the same noise")
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args(argv)
    if args.text_regex is not None and args.task:
        parser.error("Choose --task or --text-regex")
    try:
        args.text_pattern = re.compile(args.text_regex, re.IGNORECASE) if args.text_regex is not None else None
    except re.error as error:
        parser.error(f"Invalid --text-regex: {error}")
    for key, path in vars(args).items():
        if isinstance(path, Path):
            setattr(args, key, path.expanduser().resolve())
    files = [args.dataset, args.vae_checkpoint, args.vae_config, args.generator_checkpoint,
             args.generator_config, args.fb_source / "config.json", args.fb_source / "model.safetensors"]
    if args.training_run_config is not None:
        files.append(args.training_run_config)
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        parser.error("Missing required files:\n  " + "\n  ".join(missing))
    args.validation_tasks = None
    if args.training_run_config is not None:
        try:
            saved = json.loads(args.training_run_config.read_text(encoding="utf-8"))
            tasks = saved["validation_tasks"]
            if not isinstance(tasks, list) or not tasks or any(not isinstance(name, str) for name in tasks):
                raise ValueError("expected a nonempty list of validation_tasks")
            for key, kind in (("split_seed", int), ("val_ratio", float)):
                value = kind(saved[key])
                override = getattr(args, key)
                if override is not None and override != value:
                    raise ValueError(f"--{key.replace('_', '-')} differs from the saved training run")
                setattr(args, key, value)
            args.validation_tasks = tasks
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(f"Invalid --training-run-config: {error}")
    args.split_seed = 42 if args.split_seed is None else args.split_seed
    args.val_ratio = 0.1 if args.val_ratio is None else args.val_ratio
    if min(args.limit, args.max_steps) < 1 or not 0 < args.val_ratio < 1:
        parser.error("Expected positive clip and step limits and a validation ratio between 0 and 1")
    if args.render_limit < 0:
        parser.error("--render-limit must be nonnegative")
    if not math.isfinite(args.reference_fps) or args.reference_fps <= 0:
        parser.error("--reference-fps must be finite and positive")
    if any(not math.isfinite(scale) or scale < 1 for scale in args.cfg):
        parser.error("--cfg scales must be finite and at least 1")
    if any(not 0 <= seed < 2**32 for seed in (*args.sample_seeds, args.env_seed, args.split_seed)):
        parser.error("Seeds must be nonnegative and fit in 32 bits")
    if len(set(args.sample_seeds)) != len(args.sample_seeds) or (args.task and len(set(args.task)) != len(args.task)):
        parser.error("Sample seeds and task names must be distinct")
    if args.output_root.exists() and (not args.output_root.is_dir() or any(args.output_root.iterdir())):
        parser.error("Select a new or empty output directory")
    run(args)


if __name__ == "__main__":
    main()
