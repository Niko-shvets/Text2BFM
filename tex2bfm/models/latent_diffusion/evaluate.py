"""Evaluate latent diffusion on held-out clips and free prompts in HumEnv."""

import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from tex2bfm.artifacts import file_sha256
from tex2bfm.evaluation.compare import (
    describe_turn, evaluate_controls, mean_metrics, score_rollout, select_manifest_clips,
    signed_heading, tail_heading, write_json,
)
from tex2bfm.evaluation.probes import (
    REFERENCE_EVENTS, choose_reference_cases, evaluate_free_prompts, load_probes, motion_metrics,
)
from tex2bfm.evaluation.render import render_comparison
from tex2bfm.physics.reference import ReferenceMotionBuilder, ReferenceMotionBuilderConfig
from tex2bfm.physics.reference.contacts import ContactExtractor, humenv_contact_config
from tex2bfm.physics.rollout import RolloutEvaluator
from tex2bfm.text.online import OnlineTextEncoder
from .adapter import load_adapter
from .inference import generate, load_model
from .model import MIX_BLEND_TOKENS, MIX_LOCAL_WEIGHT


def temporal_suite(probes):
    """Keep A/B and single-action controls. Repeat plain pairs with both mask orders."""
    expanded = dict(probes)
    phases = {}
    for name, pair in probes.items():
        if name.startswith("bones_") or "bones_" + name not in probes:
            continue
        for prefix in ("mix_", "reverse_"):
            key = prefix + name
            if key in expanded:
                raise ValueError(f"Duplicate temporal probe {key}")
            expanded[key] = pair
            phases[key] = {}
            for label, (prompt, _) in pair.items():
                # Derive local instructions from the wording, never from scoring labels.
                a, b = prompt.removesuffix(".").split(" and then ")
                local = [a + ".", "A person " + b + "."]
                phases[key][label] = local if prefix == "mix_" else local[::-1]
    if not phases:
        raise ValueError("--temporal-suite requires paired plain and bones_ prompts")
    return expanded, phases


def explicit_temporal_pairs(probes, path, *, expand=True):
    """Attach ordered local sentences, optionally as separate mixed-DDIM probes."""
    local_prompts = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(local_prompts, dict) or not local_prompts:
        raise ValueError("--temporal-phases needs a nonempty object of named pairs")
    expanded = dict(probes)
    phases = {}
    for name, local in local_prompts.items():
        if name not in probes or not isinstance(local, dict) or local.keys() != probes[name].keys():
            raise ValueError(f"Phase labels must match the prompt variants for {name}")
        first, second = (item[1] for item in probes[name].values())
        if len(first) != 2 or len(set(first)) != 2 or second != first[::-1]:
            raise ValueError(f"Expected two distinct events in both orders for {name}")
        for label, texts in local.items():
            if (not isinstance(texts, list) or len(texts) != 2
                    or any(not isinstance(text, str) or not text.strip() for text in texts)):
                raise ValueError(f"Expected two nonempty local sentences for {name}/{label}")
        a, b = (local[label] for label in probes[name])
        if a == b or a != b[::-1]:
            raise ValueError(f"Local sentences must reverse with the event order for {name}")
        key = name
        if expand:
            key = "mix_" + name
            if key in expanded:
                raise ValueError(f"Duplicate temporal probe {key}")
            expanded[key] = probes[name]
        phases[key] = local
    return expanded, phases


def reference_summary(rows):
    def group_summary(group):
        labels = dict.fromkeys(label for row in group for label in row["scores"])
        averages = {label: mean_metrics([row["scores"][label] for row in group]) for label in labels}
        deltas = {}
        for label in labels:
            if label == "direct":
                continue
            baseline = "vae" if label != "vae" and "vae" in averages else "direct"
            paired = [(row["scores"][baseline], row["scores"][label]) for row in group]
            values = [after["rollout_loss"] - before["rollout_loss"] for before, after in paired]
            deltas[f"{label}_minus_{baseline}"] = {
                "mean_rollout_loss_delta": mean(values),
                "clips_with_lower_loss": sum(value < 0 for value in values),
            }
        return {"clips": len(group), "means": averages, "paired_deltas": deltas}

    groups = {name: [row for row in rows if row["category"] == name]
              for name in sorted({row["category"] for row in rows})}
    return {"all": group_summary(rows), "categories": {name: group_summary(group) for name, group in groups.items()}}


def evaluate_references(args, evaluator, extractor, builder, clips, codec, encoder, sample):
    output = args.output_root / "references"
    output.mkdir()
    vaes = {"vae": (codec.vae, codec.compression)} if codec.vae is not None else {}
    rows = []
    with (output / "results.jsonl").open("w", encoding="utf-8") as log:
        for index, (expected, record) in enumerate(clips):
            horizon = expected["horizon"]
            reference = evaluator.reference(record, horizon)
            target_heading = signed_heading(record["qpos"][:horizon + 1, evaluator.root_rotation])
            measurements, events = motion_metrics(evaluator, extractor, record, target_heading)
            expected["reference_events_s"] = {name: events[name] for name in REFERENCE_EVENTS.get(expected["category"], ())
                                              if events[name] is not None}
            controls, executions = evaluate_controls(
                evaluator, record, reference, expected, target_heading, vaes, args.env_seed, extractor,
            )
            scores = {label: mean_metrics([value]) for label, value in controls.items()}
            archive = {f"reference_{key}": record[key][:horizon + 1] for key in ("qpos", "qvel")}
            tracks = {"GT": (archive["reference_qpos"], archive["reference_qvel"])}
            for label, trace in executions.items():
                archive.update({f"{label}_{key}": trace[key] for key in ("qpos", "qvel", "z")})
                tracks[label] = trace["qpos"], trace["qvel"]

            embedding = encoder([record["text"]])["vtxt"]
            generations = {}
            for cfg_index, cfg in enumerate(args.cfg):
                label = f"generated_cfg{cfg_index}"
                trials = []
                for seed in args.sample_seeds:
                    trace_key = f"{label}_seed_{seed}"
                    prediction = sample(embedding, horizon, cfg, seed)
                    status, trace = evaluator.execute_contexts(prediction["z"], reference, args.env_seed)
                    metrics = score_rollout(evaluator, expected, target_heading, status, trace, extractor)
                    if "root_frames" in prediction:
                        yaw = np.interp(np.arange(horizon + 1), prediction["root_frames"], prediction["root_xy_yaw"][:, 2])
                        metrics["planned_heading_deg"] = tail_heading(np.rad2deg(yaw), evaluator.fps)
                        metrics["planned_angle_error_deg"] = abs(metrics["planned_heading_deg"] - expected["heading_deg"])
                        if status["completed"]:
                            metrics["plan_exec_heading_gap_deg"] = abs(metrics["planned_heading_deg"] - metrics["heading_deg"])
                    trials.append({"seed": seed, "trace": trace_key, "scores": metrics})
                    archive.update({f"{trace_key}_{key}": value for key, value in prediction.items()})
                    archive.update({f"{trace_key}_{key}": trace[key] for key in ("qpos", "qvel")})
                    if cfg_index == 0 and seed == args.sample_seeds[0]:
                        tracks["Generated + BFM"] = trace["qpos"], trace["qvel"]
                generations[label] = trials
                scores[label] = mean_metrics([trial["scores"] for trial in trials])

            name = f"{index:03d}"
            row = {**expected, "reference": {**measurements, "events_s": events}, "controls": controls,
                   "scores": scores, "generation": generations, "archive": f"{name}.npz"}
            if builder is not None and index < args.render_limit:
                import mediapy

                mediapy.write_video(str(output / f"{name}.mp4"), render_comparison(builder, tracks, stride=2, width=320),
                                    fps=evaluator.fps / 2)
                row["video"] = f"{name}.mp4"
            np.savez_compressed(output / row["archive"], fps=evaluator.fps, **archive)
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            log.flush()
            rows.append(row)
            print(f"Reference {index + 1}/{len(clips)}: {expected['task_name']}", flush=True)
    return {**reference_summary(rows), "results": "references/results.jsonl"}


def print_summary(summary):
    def show(value, digits=3):
        return "—" if value is None else f"{value:.{digits}f}"

    if reference := summary.get("references"):
        print(f"\nReference clips: {reference['all']['clips']}")
        print("Method           Rollout loss   Pelvis (m)   End yaw error (deg)   Complete rate")
        for label, metrics in reference["all"]["means"].items():
            print(f"{label:17s}{show(metrics.get('rollout_loss')):>12s}{show(metrics.get('root_m')):>13s}"
                  f"{show(metrics.get('end_heading_error_deg'), 1):>22s}{show(metrics.get('completed')):>16s}")
    if free := summary.get("free_prompts"):
        for cfg in summary["cfg"]:
            key = str(cfg)
            turns = free["turn_angles"][key]
            walk = free["probes"].get("locomotion", {}).get(key, {})
            order = free["order_pairs"][key]["pair_success"].get("measured_order_ok", {})
            print(f"\nFree prompts, CFG {cfg:g}")
            if turns["rollouts"]:
                metrics = turns["means"]
                hit = round(metrics["angle_hit_30"] * turns["rollouts"])
                print(f"  Turns within 30 deg: {hit}/{turns['rollouts']}"
                      f" | MAE on completed turns: {show(metrics.get('angle_error_deg'), 1)} deg")
            if walk:
                print(f"  Walking success rate: {show(walk['means'].get('measured_actions_ok'))}"
                      f" | False turn rate: {show(walk['means'].get('false_turn'))}")
            if order:
                print(f"  Both action orders correct: {round(order['both_ok_rate'] * order['pairs'])}/{order['pairs']}")


def select_v2_clips(args, evaluator, schema, checkpoint):
    from .dataset_v2 import open_dataset_v2

    settings = checkpoint.get("dataset_v2", {})
    ratio = args.v2_val_ratio if args.v2_val_ratio is not None else settings.get("val_ratio", .1)
    seed = args.v2_split_seed if args.v2_split_seed is not None else settings.get("split_seed", 42)
    _, val, skipped = open_dataset_v2(args.v2_dataset, args.max_steps, schema, val_ratio=ratio, split_seed=seed)
    with closing(val):
        indices = {record.record_id: i for i, record in enumerate(val.records)}
        if missing := set(args.task or ()) - indices.keys():
            raise ValueError(f"{min(missing)} is outside the DATASET_V2 validation split")

        def candidates():
            for name in args.task or indices:
                record = val.records[indices[name]]
                yield name, record.text, record.z_length, lambda name=name: val.group(name)["qpos"][:]

        selected = choose_reference_cases(candidates(), args.cases_per_category, evaluator.root_rotation,
                                          evaluator.fps, args.max_steps, describe_turn,
                                          manual_count=len(args.task or ()))
        if not selected:
            raise ValueError("No compatible captioned reference clips in DATASET_V2 validation")
        clips = [(case, val[indices[case["task_name"]]]) for case in selected]
    return clips, {"path": str(args.v2_dataset.resolve()), "split": "v2_val",
                   "split_seed": seed, "val_ratio": ratio, "skipped": skipped}


def run(args):
    if args.video:
        os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    from humenv import HumEnv
    from .data import codec_hashes, humenv_schema, load_codec

    device = torch.device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    if args.learned_phases and not model.config.phase_conditioning:
        raise ValueError("--learned-phases requires a phase-conditioned generator")
    adapter_path = getattr(args, "adapter_checkpoint", None)
    adapter = load_adapter(adapter_path, args.checkpoint, model) if adapter_path else None
    if not 1 <= args.inference_steps <= model.config.diffusion_steps:
        raise ValueError("Invalid DDIM step count for this checkpoint")
    args.max_steps = model.config.max_steps
    if not args.references_only and not 1 <= args.prompt_steps <= args.max_steps:
        raise ValueError(f"--prompt-steps must be in [1, {args.max_steps}]")
    space = checkpoint.get("space", "m")
    hashes = codec_hashes(args.fb_source, args.vae_checkpoint, args.vae_config, space=space)
    if hashes != checkpoint["codec_hashes"]:
        raise ValueError("Codec weights and configs must match the diffusion checkpoint")
    codec = load_codec(args.fb_source, args.vae_checkpoint, args.vae_config, device, space=space)
    text_options = dict(checkpoint["text"]["encoder"])
    text_options["llm2vec_device"] = args.text_device or str(device)
    for key in ("llm2vec_base", "llm2vec_adapter"):
        if (override := getattr(args, key)) is not None:
            text_options[key] = override
        elif not Path(text_options[key]).is_dir():
            raise FileNotFoundError(f"Supply the same LLM2Vec snapshot via --{key.replace('_', '-')}")
    encoder = OnlineTextEncoder(**text_options)

    def sample(embedding, horizon, cfg, seed, *, phase_text=None, phase_vectors=None):
        if phase_vectors is not None and checkpoint["phase_mode"] == "global":
            phase_vectors = embedding[:, None].expand(-1, 2, -1)
        return generate(model, codec, embedding.to(torch.bfloat16), horizon, guidance=cfg, seed=seed,
                        steps=args.inference_steps, disable_plan=args.disable_plan, adapter=adapter,
                        phase_text=phase_text, phase_vectors=phase_vectors)

    summary = {"checkpoint_step": checkpoint["step"], "cfg": args.cfg}
    if adapter_path is not None:
        summary["adapter_checkpoint"] = {
            "path": str(adapter_path.resolve()), "sha256": file_sha256(adapter_path),
        }
    with closing(HumEnv(state_init="Default", render_mode=None)) as env, torch.inference_mode():
        fps = model.config.fps
        schema = humenv_schema(env, fps)
        if schema.to_dict() != checkpoint["schema"]:
            raise ValueError("HumEnv schema differs from the diffusion checkpoint")
        evaluator = RolloutEvaluator(env, codec.fb, device, fps)
        extractor = ContactExtractor(evaluator.model, mujoco.MjData(evaluator.model), mujoco, humenv_contact_config())
        builder = ReferenceMotionBuilder(evaluator.model, config=ReferenceMotionBuilderConfig(mode="fast", fps=fps)) \
            if args.video else None
        clips, manifest_info = [], None
        if args.v2_dataset is not None:
            clips, manifest_info = select_v2_clips(args, evaluator, schema, checkpoint)
        elif not args.free_only:
            manifest = args.cache_manifest or Path(checkpoint["manifest"])
            clips = select_manifest_clips(manifest, None, evaluator.root_rotation, fps, args,
                                          include_text_features=False, split=args.split)
            manifest_info = {"path": str(manifest.resolve()), "sha256": file_sha256(manifest), "split": args.split}
        args.output_root.mkdir(parents=True, exist_ok=True)
        write_json(args.output_root / "run_config.json", {
            "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": file_sha256(args.checkpoint),
            "step": checkpoint["step"], "variant": model.config.variant, "space": space,
            "codec_hashes": hashes, "encoder": encoder.metadata, "manifest": manifest_info, "fps": fps,
            "reference_record_ids": [desc["task_name"] for desc, _ in clips], "sample_seeds": args.sample_seeds,
            "cfg": args.cfg, "inference_steps": args.inference_steps, "env_seed": args.env_seed,
            "prompt_steps": args.prompt_steps, "probes": args.probes, "disable_plan": args.disable_plan,
            **({"temporal": {"local_prompts": args.phases, "local_weight": MIX_LOCAL_WEIGHT,
                             "blend_tokens": MIX_BLEND_TOKENS,
                             "logged_plan": "full_prompt_head",
                             **({"explicit_phases": True} if args.temporal_phases else {})}}
               if args.phases and not args.learned_phases else {}),
            **({"learned_phases": {"mode": checkpoint["phase_mode"], "local_prompts": args.phases,
                                   "boundary_fraction": .5}} if args.learned_phases else {}),
            **({"adapter_checkpoint": summary["adapter_checkpoint"]} if adapter is not None else {}),
        })
        if clips:
            summary["references"] = evaluate_references(args, evaluator, extractor, builder, clips, codec, encoder, sample)
            write_json(args.output_root / "summary.json", summary)
        if not args.references_only:
            context_options = {}
            local_vectors = {}
            phase_keyword = "phase_vectors" if args.learned_phases else "phase_text"
            for name, pair in args.phases.items():
                for label, texts in pair.items():
                    for text in texts:
                        if text not in local_vectors:
                            local_vectors[text] = encoder([text])["vtxt"].to(device, dtype=torch.bfloat16)
                    context_options[name, label] = {
                        phase_keyword: torch.stack([local_vectors[t] for t in texts], dim=1)
                    }
            summary["free_prompts"] = evaluate_free_prompts(
                args, evaluator, extractor, builder, signed_heading, mean_metrics, [],
                text_encoder=encoder, sample_contexts=sample, context_options=context_options,
            )
        write_json(args.output_root / "summary.json", summary)
    print_summary(summary)
    print(args.output_root / "summary.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "fb-source", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--vae-checkpoint", type=Path)
    parser.add_argument("--vae-config", type=Path)
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument("--references-only", action="store_true")
    suites.add_argument("--free-only", action="store_true")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--cache-manifest", type=Path, help="Defaults to the checkpoint's training manifest")
    sources.add_argument("--v2-dataset", type=Path, help="Evaluate references from DATASET_V2 validation")
    parser.add_argument("--v2-val-ratio", type=float)
    parser.add_argument("--v2-split-seed", type=int)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--task", action="append", help="Repeat to select fixed reference record IDs")
    parser.add_argument("--cases-per-category", type=int, default=8)
    parser.add_argument("--prompts", type=Path, action="append", help="Repeat to merge files of paired prompts")
    temporal = parser.add_mutually_exclusive_group()
    temporal.add_argument("--temporal-suite", action="store_true",
                          help="Add temporal and reversed masks for scripts/b_quality_probes.json")
    temporal.add_argument("--temporal-phases", type=Path,
                          help="Add masked versions of selected --prompts pairs using explicit local sentences in JSON")
    temporal.add_argument("--learned-phases", type=Path,
                          help="Use explicit local sentences from JSON with a learned phase checkpoint")
    parser.add_argument("--prompt-steps", type=int, default=120)
    parser.add_argument("--inference-steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, nargs="+", default=[1.])
    parser.add_argument("--sample-seeds", type=int, nargs="+", default=[12345, 23456, 34567])
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-device")
    parser.add_argument("--llm2vec-base")
    parser.add_argument("--llm2vec-adapter")
    parser.add_argument("--disable-plan", action="store_true")
    parser.add_argument("--adapter-checkpoint", type=Path, help="Apply an execution adapter after DDIM")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--render-limit", type=int, default=4, help="Reference videos in --video mode")
    args = parser.parse_args(argv)
    if args.v2_dataset is not None and (args.free_only or args.split == "test"):
        parser.error("--v2-dataset selects its own validation split")
    if args.v2_val_ratio is not None and not 0 < args.v2_val_ratio < 1:
        parser.error("--v2-val-ratio must be between 0 and 1")
    if args.v2_split_seed is not None and not 0 <= args.v2_split_seed < 2**32:
        parser.error("--v2-split-seed must be in [0, 2**32)")
    if args.output_root.exists() and (not args.output_root.is_dir() or any(args.output_root.iterdir())):
        parser.error("Choose a new or empty output directory")
    if min(args.cases_per_category, args.inference_steps, args.prompt_steps) < 1 or args.render_limit < 0:
        parser.error("Use positive horizons and case limits and a nonnegative render limit")
    if any(not math.isfinite(cfg) or cfg < 1 for cfg in args.cfg) or len(set(args.cfg)) != len(args.cfg):
        parser.error("CFG values must be distinct, finite and at least 1")
    if any(not 0 <= seed < 2**32 for seed in (*args.sample_seeds, args.env_seed)):
        parser.error("Seeds must be in [0, 2**32)")
    if len(set(args.sample_seeds)) != len(args.sample_seeds) or (args.task and len(set(args.task)) != len(args.task)):
        parser.error("Use distinct seeds and reference record IDs")
    args.probes = {}
    if not args.references_only:
        models = Path(__file__).resolve().parents[1]
        defaults = [models.parent / "evaluation/composition_prompts.json", models / "root_body/turn_prompts.json"]
        for path in args.prompts or defaults:
            args.probes.update(load_probes(path))
    args.phases = {}
    if args.temporal_suite or args.temporal_phases:
        if not args.free_only or args.cfg != [1.] or args.adapter_checkpoint:
            parser.error("Temporal masks require --free-only --cfg 1 without an adapter")
        try:
            if args.temporal_phases:
                args.probes, args.phases = explicit_temporal_pairs(args.probes, args.temporal_phases)
            else:
                args.probes, args.phases = temporal_suite(args.probes)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.learned_phases:
        if not args.free_only:
            parser.error("--learned-phases requires --free-only")
        try:
            args.probes, args.phases = explicit_temporal_pairs(args.probes, args.learned_phases, expand=False)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    run(args)


if __name__ == "__main__":
    main()
