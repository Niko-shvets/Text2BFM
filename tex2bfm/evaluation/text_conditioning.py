"""Run paired text-conditioning probes through a trained generator and HumEnv."""

import argparse
from contextlib import closing
import csv
import json
import math
import os
from pathlib import Path
import re


PROMPTS = {
    "side": {
        "left": "A person raises their left hand above their head.",
        "right": "A person raises their right hand above their head.",
    },
    "order": {
        "raise_then_turn": "A person raises their right hand above their head and then turns to the left.",
        "turn_then_raise": "A person turns to the left and then raises their right hand above their head.",
    },
}
TURN_PROMPTS = {
    "turn": {
        "turn_left": "A person turns to the left.",
        "turn_right": "A person turns to the right.",
    },
}
TURN_CAPTION = re.compile(r"\bturn(?:s|ing|ed)?\b[^.!?]{0,45}\b(?:left|right)\b", re.I)


def load_control(dataset, tasks, task, max_steps, *, turn_only=False):
    import h5py

    if task and task not in tasks:
        raise ValueError(f"Task {task!r} is outside the saved validation split")
    required = ("qpos", "qvel", "observation", "vtxt", "ctxt_qwen", "text")
    with h5py.File(dataset, "r") as handle:
        first = None
        for name in (task,) if task else tasks:
            group = handle.get(name)
            if group is None or any(key not in group for key in required):
                continue
            if not 1 <= len(group["qpos"]) - 1 <= max_steps:
                continue
            raw_caption = group["text"].asstr(errors="replace")[()]
            caption = str(raw_caption if isinstance(raw_caption, str) else raw_caption.flat[0])
            if not caption.strip():
                continue
            candidate = name, caption
            if turn_only and not task and not TURN_CAPTION.search(caption):
                continue
            first = first or candidate
            if task or turn_only or (re.search(r"\b(box|crate)\b", caption, re.I)
                        and re.search(r"\b(lift\w*|pick\w*)\b", caption, re.I)):
                first = candidate
                break
        if first is None:
            target = "a left/right turn" if turn_only else "a caption"
            raise ValueError(f"No complete validation clip with {target} fits --control-max-steps. "
                             "Set --task to a suitable validation clip or increase the horizon.")
        name, caption = first
        group = handle[name]
        return {key: group[key][()] for key in (*required[:-1], "mask_qwen") if key in group} | {
            "task_name": name, "text": caption,
        }


def feature_comparison(cached, fresh):
    import numpy as np

    def valid_tokens(record):
        values = np.atleast_2d(record["ctxt_qwen"]).astype(np.float32)
        mask = np.asarray(record.get("mask_qwen", np.any(values != 0, axis=-1)), dtype=bool).reshape(-1)
        if len(mask) != len(values) or not mask.any():
            raise ValueError("Invalid Qwen mask")
        return values[mask]

    def compare(left, right):
        left, right = np.asarray(left, np.float32), np.asarray(right, np.float32)
        result = {"cached_shape": list(left.shape), "fresh_shape": list(right.shape), "rmse": None, "equal": False}
        if left.shape == right.shape:
            result.update(rmse=float(np.sqrt(np.mean((left - right) ** 2))), equal=bool(np.array_equal(left, right)))
        return result

    return {
        "clip": compare(np.ravel(cached["vtxt"]), np.ravel(fresh["vtxt"])),
        "qwen_valid_tokens": compare(valid_tokens(cached), valid_tokens(fresh)),
    }


def run(args):
    saved = json.loads((args.run_dir / "run_config.json").read_text(encoding="utf-8"))
    model_config = saved["generator_config"]
    dataset = args.dataset or Path(saved["dataset"])
    fb_path = args.fb_source or Path(saved["fb_source"])
    vae = args.vae_checkpoint or Path(model_config["vae_checkpoint_path"])
    vae_config = args.vae_config or Path(model_config["vae_config_path"])
    checkpoint = args.run_dir / args.checkpoint
    for path in (dataset, checkpoint, vae, vae_config, fb_path / "model.safetensors", fb_path / "config.json"):
        if not path.is_file():
            raise FileNotFoundError(path)

    os.environ.setdefault("MUJOCO_GL", "egl")
    import humenv
    import numpy as np
    import torch

    from tex2bfm.physics.reference import ReferenceMotionBuilder, ReferenceMotionBuilderConfig
    from tex2bfm.evaluation.baseline import evaluate_clip, save_clip
    from tex2bfm.physics.controller import execute_contexts, load_fb
    from tex2bfm.artifacts import file_sha256
    from tex2bfm.models.w05.config import GeneratorAdapterConfig
    from tex2bfm.models.w05.train import build_agent, load_generator_weights
    from tex2bfm.physics.rollout import RolloutEvaluator
    from tex2bfm.evaluation.render import render_comparison
    from tex2bfm.text.cached_features import TextEmbeddingEncoder

    cfg = GeneratorAdapterConfig(**model_config)
    for key, path in {"fb_sha256": fb_path / "model.safetensors", "fb_config_sha256": fb_path / "config.json",
                      "vae_sha256": vae, "vae_config_sha256": vae_config}.items():
        if key in saved and file_sha256(path) != saved[key]:
            raise ValueError(f"{path} differs from the training run ({key})")
    record = load_control(dataset, saved["validation_tasks"], args.task, args.control_max_steps,
                          turn_only=args.turn_only)
    prompts = TURN_PROMPTS if args.turn_only else PROMPTS
    print(f"Control: {record['task_name']} | {record['text']}", flush=True)
    cfg.vae_checkpoint_path, cfg.vae_config_path = str(vae), str(vae_config)
    cfg.backbone_checkpoint_path = ""
    cfg.compile = cfg.use_ema = False
    cfg.freeze_vae_encoder = cfg.freeze_vae_decoder = True
    torch.set_float32_matmul_precision("high")
    fb = load_fb(fb_path, "cpu")
    agent = build_agent(json.loads((fb_path / "config.json").read_text()), cfg, fb, args.device)
    weights = load_generator_weights(agent, checkpoint, use_ema=True)
    agent.eval().requires_grad_(False)
    encoder = TextEmbeddingEncoder(device=args.device, load_t5=False, local_files_only=True,
                                   qwen_device_map={"": args.device})

    def encode(text, *, padding=False):
        tokens, mask = encoder.qwen_ctxt_tokens(text, padding=padding)
        return {"text": text, "ctxt_qwen": tokens, "mask_qwen": mask, "vtxt": encoder.clip_vtxt(text)}

    def write_json(path, payload):
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / "run_config.json", {
        "dataset": str(dataset), "fb_source": str(fb_path), "vae_checkpoint": str(vae),
        "vae_config": str(vae_config), "generator_checkpoint": str(checkpoint),
        "generator_sha256": file_sha256(checkpoint), "weights": weights, "control_task": record["task_name"],
        "control_caption": record["text"], "sample_seeds": args.sample_seeds, "env_seed": args.env_seed,
        "cfg": args.cfg, "solver": cfg.inference_solver, "inference_steps": cfg.inference_steps,
        "prompt_steps": args.prompt_steps, "smoothing": "none", "prompt_start": "HumEnv Default",
        "reference_start": "record qpos[0]/qvel[0]", "prompts": prompts,
        "text_encoders": {name: {"model": model.config._name_or_path,
                                 "revision": getattr(model.config, "_commit_hash", None)}
                          for name, model in (("clip", encoder.clip_model), ("qwen", encoder.qwen_model))},
    })

    fresh = encode(record["text"])
    padded = encode(record["text"], padding=True)
    features = {"compact": feature_comparison(record, fresh), "padded": feature_comparison(record, padded)}
    print(f"Feature comparison: {json.dumps(features)}", flush=True)
    conditions = {name: {label: encode(text) for label, text in pair.items()} for name, pair in prompts.items()}
    guidance = {f"cfg_{i}": scale for i, scale in enumerate(args.cfg)}
    rows = []
    annotations = []
    with closing(humenv.HumEnv(state_init="Default", render_mode=None)) as env, torch.inference_mode():
        evaluator = RolloutEvaluator(env, agent, args.device, args.fps)
        builder = ReferenceMotionBuilder(evaluator.model, config=ReferenceMotionBuilderConfig(mode="fast"))

        def render(path, tracks):
            if not args.no_video:
                import mediapy

                tracks = {label: (trace["qpos"], trace["qvel"]) for label, trace in tracks.items()}
                mediapy.write_video(str(path.with_suffix(".mp4")), render_comparison(builder, tracks, stride=2),
                                     fps=evaluator.fps / 2)

        reference = evaluator.reference(record, args.control_max_steps)
        horizon = reference[2]
        control, traces = evaluate_clip(evaluator, record, horizon, "reencode", args.sample_seeds,
                                        args.env_seed, guidance)
        cached_scores = control.pop("generated")
        ground_truth = {key: record[key][:horizon + 1] for key in ("qpos", "qvel")}
        save_clip(args.output_root / "controls.npz", control, {key: traces[key] for key in ("direct", "vae")},
                  record, evaluator.fps)
        render(args.output_root / "controls", {"Reference": ground_truth, "Direct FB": traces["direct"],
                                                "VAE + FB": traces["vae"]})
        env.reset(seed=args.env_seed)
        neutral = {key: getattr(env.unwrapped.data, key).copy() for key in ("qpos", "qvel")}
        for variant, scale in guidance.items():
            for index, seed in enumerate(args.sample_seeds):
                stem = f"{variant}_seed_{seed}"
                cached_score = cached_scores[variant][index]
                cached = traces[cached_score["trace"]]
                path = args.output_root / f"{stem}_cache"
                cache_row = {"seed": seed, "cfg": scale, "horizon": horizon,
                             "archive": path.with_suffix(".npz").name, "cached": {**cached_score, "trace": "Cached"}}
                cache_traces = {"Cached": cached}
                for label, condition in (("Fresh compact", fresh), ("Fresh padded", padded)):
                    latent = evaluator.sample(record | condition, horizon, seed, guidance_scale=scale)
                    score, trace = evaluator.execute(latent, reference, args.env_seed)
                    cache_row[label] = {**score, "z_rmse_from_cached": float(np.sqrt(np.mean((trace["z"] - cached["z"]) ** 2)))}
                    cache_traces[label] = trace
                save_clip(path.with_suffix(".npz"), cache_row, cache_traces, record, evaluator.fps)
                render(path, cache_traces)
                prompt_rows = {}
                for group, pair in conditions.items():
                    group_traces, group_scores = {}, {}
                    path = args.output_root / f"{stem}_{group}"
                    for label, condition in pair.items():
                        latent = evaluator.sample(record | condition, args.prompt_steps, seed, guidance_scale=scale)
                        z = agent.decode_motion_contexts(latent, args.prompt_steps)[0].float().cpu().numpy()
                        trace, score = execute_contexts(env, agent, z, neutral, args.device, args.env_seed,
                                                        stop_on_invalid=True)
                        if any(not np.allclose(trace[key][0], neutral[key], atol=1e-5, rtol=0) for key in neutral):
                            raise RuntimeError("Prompt rollout did not reset to the shared start")
                        group_traces[label], group_scores[label] = {**trace, "z": z}, score
                        annotations.append(dict(seed=seed, cfg=scale, probe=label, prompt=condition["text"],
                                                video="" if args.no_video else path.with_suffix(".mp4").name))
                    prompt_rows[group] = group_scores
                    arrays = {f"{label}_{key}": trace[key] for label, trace in group_traces.items()
                              for key in ("qpos", "qvel", "z")}
                    np.savez_compressed(path.with_suffix(".npz"), fps=evaluator.fps, **arrays)
                    render(path, group_traces)
                rows.append({**cache_row, "prompts": prompt_rows})
                print(f"Saved {stem}", flush=True)

    write_json(args.output_root / "summary.json", {"features": features, "control": control, "results": rows})
    with (args.output_root / "annotations.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["seed", "cfg", "probe", "prompt", "video", "action_ok", "order_ok", "notes"])
        writer.writeheader()
        writer.writerows(annotations)
    print(args.output_root / "summary.json", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-dir", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("dataset", "fb-source", "vae-checkpoint", "vae-config"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--checkpoint", default="best_rollout.pt")
    parser.add_argument("--task", help="Use this complete motion from the saved validation split")
    parser.add_argument("--turn-only", action="store_true", help="Probe single left/right turns and select a turn control")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cfg", type=float, nargs="+", default=[5.0])
    parser.add_argument("--sample-seeds", type=int, nargs="+", default=[12345])
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--prompt-steps", type=int, default=180)
    parser.add_argument("--control-max-steps", type=int, default=256)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    if any(not math.isfinite(value) or value < 1 for value in args.cfg) or len(set(args.cfg)) != len(args.cfg):
        parser.error("Use distinct, finite CFG values >= 1")
    if any(not 0 <= seed < 2**32 for seed in (*args.sample_seeds, args.env_seed)) or len(set(args.sample_seeds)) != len(args.sample_seeds):
        parser.error("Use distinct sample seeds and an environment seed in the uint32 range")
    if min(args.prompt_steps, args.control_max_steps) < 1 or not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("Horizons and FPS must be positive")
    if args.output_root.exists() and (not args.output_root.is_dir() or any(args.output_root.iterdir())):
        parser.error("Select a new or empty output directory")
    run(args)


if __name__ == "__main__":
    main()
