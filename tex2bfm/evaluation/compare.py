"""Compare FB, VAE and text generation on shared HumEnv references and free prompts."""

import argparse
from collections import defaultdict
from contextlib import closing
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import re
from statistics import mean

from tex2bfm.evaluation.probes import (
    CATEGORIES, KINEMATIC_METRICS, REFERENCE_EVENTS, choose_reference_cases, evaluate_free_prompts, load_probes,
    motion_metrics, reference_event_scores, select_reference_cases,
)


TURN_WORD = r"turn(?:s|ed|ing)?"
DIRECTION = re.compile(
    rf"\b{TURN_WORD}\b[^.!?]{{0,35}}?\b(?P<after>left|right)\b"
    rf"|\b(?P<before>left|right)\s+{TURN_WORD}\b", re.I,
)
WALK = re.compile(r"\bwalk(?:s|ed|ing)?\b", re.I)
TURN_THRESHOLD = 30.0
HOLD_SECONDS = 0.2
TAIL_SECONDS = 0.5


def signed_heading(quaternions):
    """HumEnv pelvis heading relative to frame zero, positive for a left turn."""
    import numpy as np
    from tex2bfm.physics.reference.rotations import quaternion_conjugate, quaternion_multiply, rotate_vectors

    base = quaternion_conjugate(np.full(4, 0.5))
    forward = rotate_vectors(quaternion_multiply(quaternions, base), np.array([1., 0., 0.]))
    angle = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    return np.rad2deg(angle - angle[0])


def turn_onset(heading, direction, fps):
    import numpy as np

    frames = max(1, math.ceil(HOLD_SECONDS * fps))
    if len(heading) < frames:
        return None
    reaches = direction * heading >= TURN_THRESHOLD
    hits = np.flatnonzero(np.convolve(reaches, np.ones(frames, dtype=int), mode="valid") == frames)
    return float(hits[0] / fps) if len(hits) else None


def tail_heading(heading, fps):
    return float(mean(heading[-max(1, round(TAIL_SECONDS * fps)):]))


def describe_turn(qpos, rotation, fps):
    heading = signed_heading(qpos[:, rotation])
    angle = tail_heading(heading, fps)
    direction = 1 if angle >= TURN_THRESHOLD else -1 if angle <= -TURN_THRESHOLD else 0
    onset = turn_onset(heading, direction, fps) if direction else None
    return {"direction": direction if onset is not None else 0, "heading_deg": angle, "turn_onset_s": onset}


def select_clips(dataset, tasks, root_rotation, fps, args):
    import h5py
    import numpy as np

    requested = args.task or []
    if invalid := set(requested).difference(tasks):
        raise ValueError(f"Tasks outside the selected validation split: {sorted(invalid)}")
    keys = ("qpos", "qvel", "observation", "ctxt_qwen", "vtxt", "text")
    buckets = defaultdict(list)
    manual = []
    straight = []

    def load_selected(handle, selected):
        records = []
        for item in selected:
            group = handle[item["task_name"]]
            record = {key: group[key][()] for key in (*keys[:-1], "mask_qwen") if key in group}
            records.append((item, {**record, "task_name": item["task_name"], "text": item["text"]}))
        return records

    with h5py.File(dataset, "r") as handle:
        if getattr(args, "full", False):
            selected = select_reference_cases(handle, requested or tasks, args.cases_per_category, root_rotation,
                                              fps, args.max_steps, describe_turn, manual=bool(requested))
            if not selected:
                raise ValueError("No complete labeled reference clips fit the validation split and horizon")
            return load_selected(handle, selected)
        for task in requested or tasks:
            source = handle.get(task)
            if source is None or any(key not in source for key in keys):
                continue
            if not 1 <= len(source["qpos"]) - 1 <= args.max_steps:
                continue
            text = source["text"].asstr(errors="replace")[()]
            text = str(text if isinstance(text, str) else text.flat[0])
            sides = {(m["after"] or m["before"]).lower() for m in DIRECTION.finditer(text)}
            walk = bool(WALK.search(text)) and not re.search(rf"\b(?:{TURN_WORD}|spin\w*|pivot\w*)\b", text, re.I)
            if not requested and len(sides) != 1 and not (walk and len(straight) < args.straight_limit):
                continue
            heading = signed_heading(source["qpos"][:, root_rotation])
            angle = tail_heading(heading, fps)
            direction = 1 if angle >= TURN_THRESHOLD else -1 if angle <= -TURN_THRESHOLD else 0
            onset = turn_onset(heading, direction, fps) if direction else None
            if onset is None:
                direction = 0
            descriptor = dict(task_name=task, text=text, horizon=len(heading) - 1,
                              direction=direction, heading_deg=angle, turn_onset_s=onset)
            if requested:
                manual.append(descriptor)
            elif direction and sides == {"left" if direction > 0 else "right"}:
                band = int(abs(angle) >= 75) + int(abs(angle) >= 135)
                buckets[band, direction].append(descriptor)
            elif walk and len(straight) < args.straight_limit and np.abs(heading).max() < 20:
                straight.append(descriptor)

        if requested:
            if len(manual) != len(requested):
                raise ValueError("Every --task must be a complete labeled clip within --max-steps")
            selected = manual
        else:
            # Alternate directions and angle bands while keeping saved split order within each band.
            bands = [buckets[band, direction] for band in range(3) for direction in (1, -1)]
            turns = [item for level in zip_longest(*bands) for item in level if item is not None][:args.turn_limit]
            if not turns:
                raise ValueError("No complete validation turns match their caption and measured direction. Use --task.")
            selected = turns + straight

        return load_selected(handle, selected)


def select_manifest_clips(manifest, tasks, root_rotation, fps, args, *, include_text_features=True, split="val"):
    from tex2bfm.data.generator import GeneratorShardDataset

    with closing(GeneratorShardDataset(manifest, split, args.max_steps + 1,
                                       include_text_features=include_text_features)) as dataset:
        indices = {record.record_id: i for i, record in enumerate(dataset.records)}
        if tasks is not None and set(indices) != set(tasks):
            raise ValueError("The manifest validation split differs from the saved training run")
        if invalid := set(args.task or ()).difference(indices):
            raise ValueError(f"Tasks outside the selected validation split: {sorted(invalid)}")

        def load_qpos(record):
            handle = dataset._get_handle(record.shard)
            if {"qpos_values", "qvel_values"} <= set(handle):
                return dataset._read_slice(handle, "qpos", record.local_index)
            return None

        def candidates():
            for name in args.task or indices:
                record = dataset.records[indices[name]]
                yield name, record.text, record.z_length, lambda record=record: load_qpos(record)

        selected = choose_reference_cases(candidates(), args.cases_per_category, root_rotation, fps,
                                          args.max_steps, describe_turn, manual_count=len(args.task or ()))
        if not selected:
            raise ValueError("No complete labeled reference clips fit the manifest validation split and horizon")
        return [(item, dataset[indices[item["task_name"]]]) for item in selected]


def heading_metrics(actual, target, fps, expected, completed):
    import numpy as np

    direction = expected["direction"]
    onset = turn_onset(actual, direction, fps) if direction else None
    opposite = turn_onset(actual, -direction, fps) if direction else None
    tail = tail_heading(actual, fps)
    turn_ok = completed and onset is not None and direction * tail >= TURN_THRESHOLD
    return {
        "heading_deg": tail,
        "heading_mae_deg": float(np.abs(actual[1:] - target[1:len(actual)]).mean()) if len(actual) > 1 else None,
        "end_heading_error_deg": abs(tail - expected["heading_deg"]) if completed else None,
        "turn_ok": turn_ok if direction else None,
        "opposite_turn_ok": completed and opposite is not None and -direction * tail >= TURN_THRESHOLD
        if direction else None,
        "turn_delay_s": onset - expected["turn_onset_s"] if turn_ok else None,
    }


def score_rollout(evaluator, expected, target, score, trace, extractor=None):
    heading = signed_heading(trace["qpos"][:, evaluator.root_rotation])
    result = {**score, **heading_metrics(heading, target, evaluator.fps, expected, score["completed"])}
    if extractor is not None:
        measurements, events = motion_metrics(evaluator, extractor, trace, heading)
        result.update(measurements, events_s=events)
        result.update(reference_event_scores(expected["reference_events_s"], events, score["completed"]))
    return result


def evaluate_controls(evaluator, record, reference, expected, target, vaes, seed, extractor=None):
    import numpy as np
    import torch
    from tex2bfm.models.vae.checkpoint import reconstruct

    agent = evaluator.agent
    obs = np.asarray(record["observation"], dtype=np.float32)
    if obs.shape != (expected["horizon"] + 1, agent.cfg.obs_dim) or not np.isfinite(obs).all():
        raise ValueError(f"Invalid observations for {record['task_name']}; expected width {agent.cfg.obs_dim}")
    z = agent.goal_inference(torch.as_tensor(obs[1:], device=evaluator.device)).float().cpu().numpy()
    scores, traces = {}, {}
    commands = {"direct": z}
    for label, (vae, compression) in vaes.items():
        commands[label] = reconstruct(vae, z, compression, evaluator.device)
    for label, commands_z in commands.items():
        projected = agent.project_z(torch.as_tensor(commands_z, device=evaluator.device)).float().cpu().numpy()
        score, traces[label] = evaluator.execute_contexts(projected, reference, seed)
        scores[label] = score_rollout(evaluator, expected, target, score, traces[label], extractor)
        if label != "direct":
            scores[label]["z_reconstruction_mse"] = float(np.mean((commands_z - z) ** 2))
    return scores, traces


def mean_metrics(trials):
    metrics = ("rollout_loss", "coverage", "completed", "numerical_failure", "pose_m", "root_m", "rotation_rad",
               "heading_mae_deg", "end_heading_error_deg",
               "heading_deg", "turn_ok", "opposite_turn_ok", "turn_delay_s", "z_reconstruction_mse")
    values = {key: [trial[key] for trial in trials if trial.get(key) is not None] for key in (*metrics, *KINEMATIC_METRICS)}
    return {key: mean(items) for key, items in values.items() if items}


def summarize(rows, variants):
    def report(group):
        labels = dict.fromkeys(label for row in group for label in row["scores"])
        scores = {label: mean_metrics([row["scores"][label] for row in group if label in row["scores"]])
                  for label in labels}
        pairs = [("old_direct", "new_direct"), ("old_direct", "old_vae"), ("new_direct", "new_vae"),
                 ("old_vae", "new_vae"), ("new_vae", "new_vae_last")]
        for right, wrong in variants:
            pairs += [("old_vae", right), (right, wrong)]
        deltas = {}
        for before, after in pairs:
            paired = [row for row in group if before in row["scores"] and after in row["scores"]]
            if paired:
                differences = []
                for row in paired:
                    a, b = row["scores"][before], row["scores"][after]
                    differences.append({key: b[key] - a[key] for key in a.keys() & b.keys()})
                deltas[f"{after}_minus_{before}"] = {
                    "clips": len(paired), "means": mean_metrics(differences),
                    "clips_with_lower_rollout_loss": sum(d["rollout_loss"] < 0 for d in differences),
                }
        return dict(clips=len(group), means=scores, paired_deltas=deltas)

    summary = {"all": report(rows), "turn": report([r for r in rows if r["direction"]]),
               "left": report([r for r in rows if r["direction"] == 1]),
               "right": report([r for r in rows if r["direction"] == -1]),
               "straight": report([r for r in rows if not r["direction"]])}
    if any("category" in row for row in rows):
        summary["categories"] = {category: report([r for r in rows if r["category"] == category])
                                 for category in (*CATEGORIES, "other")}
        summary["missing_reference_categories"] = [key for key in CATEGORIES if not summary["categories"][key]["clips"]]
    return summary


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    free_only = getattr(args, "free_only", False)
    old_meta = read_json(args.old_run_dir / "run_config.json")
    model_config = old_meta["generator_config"]
    manifest = getattr(args, "cache_manifest", None)
    if not free_only and args.dataset is None and old_meta.get("split_source") == "manifest":
        manifest = manifest or Path(old_meta["dataset"])
    if manifest is not None:
        args.full = True
        if args.new_vae_dir is not None:
            raise ValueError("A Bones manifest evaluates one FB/VAE stack")
    dataset = manifest or args.dataset or Path(old_meta["dataset"])
    old_fb_path = args.fb_source or Path(old_meta["fb_source"])
    old_vae_path = args.vae_checkpoint or Path(model_config["vae_checkpoint_path"])
    old_vae_config = args.vae_config or Path(model_config["vae_config_path"])
    checkpoint = args.old_run_dir / args.generator_checkpoint
    required_paths = [dataset, old_vae_path, old_vae_config, checkpoint,
                      old_fb_path / "model.safetensors", old_fb_path / "config.json"]
    new_fb_path = None
    new_vae_paths = {}
    train_tasks = set(old_meta.get("train_tasks", []))
    validation_tasks = [task for task in old_meta.get("validation_tasks", []) if task not in train_tasks]
    if free_only:
        required_paths.remove(dataset)
    if args.new_vae_dir is not None:
        new_meta = read_json(args.new_vae_dir / "run_config.json")
        new_fb_path = args.new_fb_source or Path(new_meta["fb_source"])
        new_vae_config = args.new_vae_dir / "vae_model_config.json"
        new_vae_checkpoint = args.new_vae_checkpoint or "best.pt"
        new_vae_paths["vae"] = args.new_vae_dir / new_vae_checkpoint
        if args.compare_new_last and new_vae_checkpoint != "last.pt":
            new_vae_paths["vae_last"] = args.new_vae_dir / "last.pt"
        required_paths.extend((new_vae_config, *new_vae_paths.values(),
                               new_fb_path / "model.safetensors", new_fb_path / "config.json"))
        new_validation = set(new_meta["validation_tasks"]).difference(new_meta.get("train_tasks", []))
        validation_tasks = [task for task in validation_tasks if task in new_validation]
        if not validation_tasks:
            raise ValueError("The w05 and FB v2 VAE runs have no common validation clips")
    if not validation_tasks:
        raise ValueError("The w05 run has no held-out validation clips")
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    os.environ.setdefault("MUJOCO_GL", "egl")
    import humenv
    import mujoco
    import torch
    from tex2bfm.physics.reference import ReferenceMotionBuilder, ReferenceMotionBuilderConfig
    from tex2bfm.evaluation.baseline import save_clip
    from tex2bfm.artifacts import file_sha256
    from tex2bfm.physics.controller import load_fb
    from tex2bfm.models.vae.checkpoint import load_vae
    from tex2bfm.models.w05.config import GeneratorAdapterConfig
    from tex2bfm.models.w05.train import build_agent, load_generator_weights
    from tex2bfm.physics.rollout import RolloutEvaluator
    from tex2bfm.evaluation.render import render_comparison

    text_encoder = None
    if encoder_config := old_meta.get("online_text_encoder"):
        from tex2bfm.text.online import OnlineTextEncoder

        if not free_only and manifest is None:
            raise ValueError("Online text evaluation requires the training manifest or --free-only")
        encoder_config = dict(encoder_config)
        encoder_config.setdefault("conditioning", "qwen_tokens")
        if args.text_device:
            encoder_config.update(qwen_device=args.text_device, llm2vec_device=args.text_device)
        text_encoder = OnlineTextEncoder(**encoder_config)
    manifest_hash = file_sha256(manifest) if manifest is not None else None
    if manifest is not None and manifest_hash != old_meta.get("cache_manifest_sha256", manifest_hash):
        raise ValueError("The Bones manifest differs from the one used for training")
    artifacts = {
        "fb_sha256": old_fb_path / "model.safetensors", "fb_config_sha256": old_fb_path / "config.json",
        "vae_sha256": old_vae_path, "vae_config_sha256": old_vae_config,
    }
    hashes = {key: file_sha256(path) for key, path in artifacts.items()}
    for key, actual in hashes.items():
        if old_meta.get(key) and actual != old_meta[key]:
            raise ValueError(f"{artifacts[key]} differs from the w05 training run ({key})")
    config = GeneratorAdapterConfig(**model_config)
    config.vae_checkpoint_path, config.vae_config_path = str(old_vae_path), str(old_vae_config)
    config.backbone_checkpoint_path = ""
    config.compile = config.use_ema = False
    torch.set_float32_matmul_precision("high")
    old_fb = load_fb(old_fb_path, "cpu")
    old_agent = build_agent(read_json(old_fb_path / "config.json"), config, old_fb, args.device)
    weights = load_generator_weights(old_agent, checkpoint, use_ema=True)
    old_agent.eval().requires_grad_(False)
    old_vaes = {"vae": (old_agent.vae, old_agent.vae_cfg.stride_t ** old_agent.vae_cfg.down_t)}
    new_fb = new_fb_hash = None
    new_vaes = {}
    if new_fb_path is not None:
        new_fb_hash = file_sha256(new_fb_path / "model.safetensors")
        if new_meta.get("fb_sha256") and new_fb_hash != new_meta["fb_sha256"]:
            raise ValueError(f"{new_fb_path} differs from the FB used to train the new VAE")
        new_fb = load_fb(new_fb_path, args.device)
        for label, path in new_vae_paths.items():
            vae, vae_config = load_vae(path, new_vae_config, args.device)
            if int(vae_config["input_width"]) != new_fb.cfg.archi.z_dim:
                raise ValueError("The new VAE input width differs from the new FB z width")
            new_vaes[label] = vae, vae_config.get("stride_t", 2) ** vae_config["down_t"]

    variants = [(f"generated_cfg{i}", f"opposite_cfg{i}") for i in range(len(args.cfg))]
    guidance = {label: scale for pair, scale in zip(variants, args.cfg) for label in pair}
    rows = []
    with closing(humenv.HumEnv(state_init="Default", render_mode=None)) as env, torch.inference_mode():
        old = RolloutEvaluator(env, old_agent, args.device, args.fps)
        evaluators = [("old", old, old_vaes)]
        if new_fb is not None:
            evaluators.append(("new", RolloutEvaluator(env, new_fb, args.device, args.fps), new_vaes))
        if free_only:
            clips = []
        elif manifest is not None:
            clips = select_manifest_clips(manifest, validation_tasks, old.root_rotation, old.fps, args,
                                          include_text_features=text_encoder is None)
        else:
            clips = select_clips(dataset, validation_tasks, old.root_rotation, old.fps, args)
        if text_encoder is not None:
            for _, record in clips:
                record.update(text_encoder.record_features(record["text"]))
        args.output_root.mkdir(parents=True, exist_ok=True)
        write_json(args.output_root / "run_config.json", {
            "dataset": str(dataset), "cache_manifest_sha256": manifest_hash, "old_run": str(args.old_run_dir),
            "new_run": str(args.new_vae_dir) if args.new_vae_dir is not None else None,
            "checkpoint": str(checkpoint), "generator_sha256": file_sha256(checkpoint), "generator_weights": weights,
            "old_fb_source": str(old_fb_path), "old_vae_checkpoint": str(old_vae_path), "old_vae_config": str(old_vae_config),
            "old_fb_sha256": hashes["fb_sha256"], "new_fb_sha256": new_fb_hash, "old_vae_sha256": hashes["vae_sha256"],
            "new_vae_sha256": {label: file_sha256(path) for label, path in new_vae_paths.items()},
            "cfg": guidance, "sample_seeds": args.sample_seeds,
            "env_seed": args.env_seed, "fps": old.fps, "mujoco": mujoco.__version__, "turn_threshold_deg": TURN_THRESHOLD,
            "hold_seconds": HOLD_SECONDS, "tail_seconds": TAIL_SECONDS,
            "z_recipe": "pointwise goal_inference(observation[1:]); projected; no smoothing",
            "start": "shared reference qpos[0]/qvel[0]", "cases": [desc for desc, _ in clips],
            "full": args.full, "free_prompt_steps": args.prompt_steps if args.full else None,
            "free_only": free_only, "probes": getattr(args, "probes", None),
            **({"online_text_encoder": text_encoder.metadata} if text_encoder is not None else {}),
        })
        free_video = args.full and not (args.skip_free_prompts or args.no_free_video)
        builder = ReferenceMotionBuilder(old.model, config=ReferenceMotionBuilderConfig(mode="fast")) if args.render_limit or free_video else None
        extractor = None
        if args.full:
            from tex2bfm.physics.reference.contacts import ContactExtractor, humenv_contact_config

            extractor = ContactExtractor(old.model, mujoco.MjData(old.model), mujoco, humenv_contact_config())
        for index, (expected, record) in enumerate(clips):
            candidates = [(desc, other) for desc, other in clips if desc["direction"] == -expected["direction"]
                          and expected["direction"] and (not args.full or desc["category"] == expected["category"] == "turn")]
            distractor = min(candidates, key=lambda pair: (abs(abs(pair[0]["heading_deg"]) - abs(expected["heading_deg"])),
                                                           abs(pair[0]["horizon"] - expected["horizon"]))) if candidates else None
            print(f"[{index + 1}/{len(clips)}] {expected['task_name']} {expected['heading_deg']:+.1f}°", flush=True)
            reference = old.reference(record, args.max_steps)
            target = signed_heading(record["qpos"][:, old.root_rotation])
            if reference[2] != expected["horizon"]:
                raise ValueError("The rollout horizon must cover the complete reference")
            scores, traces, controls = {}, {}, {}
            reference_diagnostics = {}
            if extractor is not None:
                measurements, events = motion_metrics(old, extractor, record, target)
                expected["reference_events_s"] = {name: events[name] for name in REFERENCE_EVENTS.get(expected["category"], ())
                                                 if events[name] is not None}
                reference_diagnostics = {**measurements, "events_s": events}
            for label, evaluator, vaes in evaluators:
                values, executions = evaluate_controls(evaluator, record, reference, expected, target, vaes,
                                                       args.env_seed, extractor)
                controls.update((f"{label}_{key}", value) for key, value in values.items())
                scores.update((f"{label}_{key}", mean_metrics([value])) for key, value in values.items())
                traces.update((f"{label}_{key}", trace) for key, trace in executions.items())
            generation = {}
            text_keys = ("ctxt_qwen", "vtxt", "mask_qwen")
            for (right_label, wrong_label), scale in zip(variants, args.cfg):
                conditions = {right_label: record}
                if distractor:
                    other = distractor[1]
                    conditions[wrong_label] = {key: value for key, value in record.items() if key not in text_keys} | {
                        key: other[key] for key in text_keys if key in other}
                for label, condition in conditions.items():
                    trial_scores = []
                    for seed in args.sample_seeds:
                        latent = old.sample(condition, reference[2], seed, guidance_scale=scale)
                        score, trace = old.execute(latent, reference, args.env_seed)
                        trace_key = f"{label}_seed_{seed}"
                        traces[trace_key] = trace
                        trial_scores.append({"seed": seed, "trace": trace_key,
                                             **score_rollout(old, expected, target, score, trace, extractor)})
                    generation[label] = trial_scores
                    scores[label] = mean_metrics(trial_scores)
            row = {**expected, "scores": scores, "generation": generation,
                   "opposite_caption": distractor[0] if distractor else None}
            if args.full:
                row.update(reference=reference_diagnostics, controls=controls)
            stem = args.output_root / f"{index:03d}"
            save_clip(stem.with_suffix(".npz"), row, traces, record, old.fps)
            write_json(stem.with_suffix(".json"), row)
            if index < args.render_limit:
                import mediapy

                start = {"Reference": (record["qpos"], record["qvel"])}
                panels = {"controls": list(controls),
                    "generator": ["old_vae", *(trials[0]["trace"] for trials in generation.values())]}
                for label, keys in panels.items():
                    tracks = start | {key: (traces[key]["qpos"], traces[key]["qvel"]) for key in keys}
                    mediapy.write_video(str(stem.with_name(f"{stem.name}_{label}.mp4")),
                                         render_comparison(builder, tracks, stride=2, width=320), fps=old.fps / 2)
            rows.append(row)

        summary = {"cfg": guidance, **summarize(rows, variants)}
        if args.full:
            summary["free_prompts"] = {"status": "skipped" if args.skip_free_prompts else "pending"}
        write_json(args.output_root / "summary.json", summary)
        if args.full and not args.skip_free_prompts:
            if new_fb is not None:
                new_fb.to("cpu")
                for model, _ in new_vaes.values():
                    model.to("cpu")
                if torch.device(args.device).type == "cuda":
                    torch.cuda.empty_cache()
            text_options = {"text_encoder": text_encoder} if text_encoder is not None else {}
            summary["free_prompts"] = evaluate_free_prompts(args, old, extractor, builder if free_video else None,
                                                            signed_heading, mean_metrics, clips, **text_options)
            write_json(args.output_root / "summary.json", summary)
    print(args.output_root / "summary.json", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old-run-dir", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", type=Path, help="Override the location of the original DATASET_V2 HDF5")
    source.add_argument("--cache-manifest", type=Path, help="Override the Bones manifest saved in the run")
    parser.add_argument("--fb-source", type=Path, help="Override the location of the FB directory used by w05")
    parser.add_argument("--vae-checkpoint", type=Path, help="Override the location of the VAE checkpoint used by w05")
    parser.add_argument("--vae-config", type=Path, help="Override the location of the VAE configuration used by w05")
    parser.add_argument("--new-vae-dir", type=Path, help="Optionally compare a second FB/VAE stack on shared validation clips")
    parser.add_argument("--new-fb-source", type=Path, help="Override the location of the FB v2 model directory")
    parser.add_argument("--generator-checkpoint", default="best_rollout.pt")
    parser.add_argument("--new-vae-checkpoint", help="Checkpoint within --new-vae-dir; defaults to best.pt")
    parser.add_argument("--compare-new-last", action="store_true", help="Also execute the FB v2 VAE last.pt")
    parser.add_argument("--task", action="append", help="Use these full validation clips instead of automatic selection")
    parser.add_argument("--full", action="store_true", help="Evaluate all motion categories and free prompt pairs")
    parser.add_argument("--free-only", action="store_true", help="Evaluate free prompts without a reference HDF5")
    parser.add_argument("--prompts", type=Path, action="append", help="JSON with named pairs (repeat to combine files)")
    parser.add_argument("--cases-per-category", type=int, default=4, help="Full-mode reference clips per category")
    parser.add_argument("--prompt-steps", type=int, default=180, help="Control steps per free prompt")
    parser.add_argument("--text-device", help="Device for the free-prompt text encoders; defaults to --device")
    parser.add_argument("--skip-free-prompts", action="store_true", help="In full mode, run only the paired reference stage")
    parser.add_argument("--no-free-video", action="store_true", help="Save free-prompt trajectories and metrics without rendering")
    parser.add_argument("--turn-limit", type=int, default=12)
    parser.add_argument("--straight-limit", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=256)
    parser.add_argument("--render-limit", type=int, default=4)
    parser.add_argument("--cfg", type=float, nargs="+", default=[3., 5.])
    parser.add_argument("--sample-seeds", type=int, nargs="+", default=[12345, 23456, 34567])
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--device", default="cuda:3")
    args = parser.parse_args(argv)
    if args.free_only:
        args.full, args.render_limit = True, 0
        if args.cache_manifest or args.new_vae_dir or args.task or args.skip_free_prompts:
            parser.error("--free-only evaluates one generator on free prompts")
    if args.cache_manifest is not None:
        args.full = True
    args.probes = None
    if args.prompts:
        if not args.full or args.skip_free_prompts:
            parser.error("--prompts requires --free-only or a full run with free prompts")
        try:
            args.probes = {}
            for path in args.prompts:
                for name, pair in load_probes(path).items():
                    if name in args.probes and args.probes[name] != pair:
                        raise ValueError(f"Conflicting prompts for {name} in {path}")
                    args.probes[name] = pair
        except ValueError as exc:
            parser.error(str(exc))
    if args.new_vae_dir is None and (args.new_fb_source or args.new_vae_checkpoint or args.compare_new_last):
        parser.error("Options for the second stack require --new-vae-dir")
    if min(args.max_steps, args.turn_limit, args.cases_per_category, args.prompt_steps) < 1 or min(args.straight_limit, args.render_limit) < 0:
        parser.error("Use positive horizons and case limits, and nonnegative straight/render limits")
    if not math.isfinite(args.fps) or args.fps <= 0 or any(not math.isfinite(x) or x < 1 for x in args.cfg):
        parser.error("Use positive finite FPS and finite CFG values >= 1")
    if any(not 0 <= seed < 2**32 for seed in (*args.sample_seeds, args.env_seed)):
        parser.error("Seeds must be in the uint32 range")
    if any(len(set(xs)) != len(xs) for xs in (args.sample_seeds, args.cfg, args.task or [])):
        parser.error("Sample seeds, CFG values and task names must be distinct")
    if args.output_root.exists() and (not args.output_root.is_dir() or any(args.output_root.iterdir())):
        parser.error("Select a new or empty output directory")
    run(args)


if __name__ == "__main__":
    main()
