"""Compare latent generators on the same random train and validation motions in HumEnv."""

import argparse
from contextlib import closing
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from tex2bfm.evaluation.compare import write_json
from tex2bfm.evaluation.latent_runs import LOADERS, discover_runs
from tex2bfm.models.latent_diffusion.data import humenv_schema, load_codec, open_datasets
from tex2bfm.models.latent_diffusion.inference import generate
from tex2bfm.models.latent_diffusion.motion_plan import (
    DEFAULT_PLANNER, MotionPlan, load_planner, plan_with_loaded_model,
)
from tex2bfm.models.latent_diffusion.phases import phase_captions
from tex2bfm.models.latent_flow_cross_attention.model import CHECKPOINT_FORMAT as CROSS_FORMAT
from tex2bfm.models.rollout_surrogate.data import ReferenceCollator
from tex2bfm.physics.rollout import RolloutEvaluator
from tex2bfm.text.online import OnlineTextEncoder


@dataclass
class Clip:
    split: str
    record: dict
    seed: int
    plan: MotionPlan | None = None
    source: str | None = None
    plan_error: str | None = None

    @property
    def multi(self):
        return bool(self.plan and self.plan.boundaries)

    def captions(self, mode):
        text = self.record["text"]
        if mode == "full":
            return [text]
        if not self.multi:
            return []
        if mode == "composed":
            return [". Then ".join(part.strip().rstrip(".") for part in self.plan.texts) + "."]
        if mode == "mix":
            return self.plan.captions(text)
        raise ValueError(f"Unknown prompt mode {mode}")

    def describe(self, fps):
        return dict(split=self.split, record_id=self.record["record_id"], text=self.record["text"],
                    horizon=self.record["z_length"], seed=self.seed, phase_source=self.source,
                    plan=self.plan.as_dict(fps) if self.plan else None, plan_error=self.plan_error,
                    composed=self.captions("composed")[0] if self.multi else None)


def v2_options(args, runs, horizon):
    trained = [run.meta for run in runs if run.meta.get("dataset_v2")]

    def common(key, override, default):
        if override is not None:
            return override
        values = {meta["dataset_v2"][key] for meta in trained}
        if len(values) > 1:
            raise ValueError(f"Different V2 {key} settings. Specify --v2-{key.replace('_', '-')}")
        return next(iter(values), default)

    # Training splits sources after removing overlong clips. Preserve the original pool
    # even if another generator in the comparison has a shorter horizon.
    limits = {meta["model_config"]["max_steps"] for meta in trained}
    if len(limits) > 1 and args.v2_split_max_steps is None:
        raise ValueError("Different training horizons. Specify --v2-split-max-steps for the common V2 split")
    return dict(val_ratio=common("val_ratio", args.v2_val_ratio, .1),
                split_seed=common("split_seed", args.v2_split_seed, 42),
                max_steps=args.v2_split_max_steps or next(iter(limits), horizon))


def load_clip(dataset, index, split, rng, plan=None, source=None, error=None):
    record = dataset[int(index)]
    if len(record["qpos"]) != dataset.records[int(index)].z_length + 1:
        raise ValueError(f"{record['record_id']}: expected a complete motion")
    return Clip(split, record, int(rng.integers(2**32)), plan, source, error)


def select_clips(args, runs, schema, horizon, fps):
    needs_plan = args.balanced_phases or any(mode != "full" for mode in args.modes)
    annotated_only = args.balanced_phases or (needs_plan and args.phase_source == "manifest")
    if args.manifest:
        train, val = open_datasets(args.manifest, horizon)
        info = dict(manifest=str(args.manifest.resolve()))
        if args.balanced_phases:
            info["unannotated_candidates"] = {}
    else:
        from tex2bfm.models.latent_diffusion.dataset_v2 import open_dataset_v2

        options = v2_options(args, runs, horizon)
        train, val, skipped = open_dataset_v2(args.v2_dataset, schema=schema, **options)
        info = dict(v2_dataset=str(args.v2_dataset.resolve()), split=options, skipped=skipped)
    clips, counts, rejected = [], {}, {}
    multi_only = args.multi_only or "full" not in args.modes
    device = args.planner_device or args.text_device or args.device
    planner = None
    with closing(train), closing(val):
        annotations = {}
        if needs_plan and args.manifest and args.phase_source != "planner":
            annotations = phase_captions(args.manifest, train, val)
        for split, dataset, stream in zip(("train", "val"), (train, val), np.random.SeedSequence(args.seed).spawn(2)):
            indices = [i for i, record in enumerate(dataset.records) if record.z_length <= horizon
                       and (not annotated_only or len(annotations.get(record.record_id, ())) >= 2)]
            counts[split] = len(indices)
            if args.n > len(indices):
                raise ValueError(f"Requested {args.n} distinct {split} clips, only {len(indices)} eligible")
            if args.balanced_phases:
                plain = [i for i, record in enumerate(dataset.records)
                         if record.z_length <= horizon and not annotations.get(record.record_id)]
                info["unannotated_candidates"][split] = len(plain)
                if args.n > len(plain):
                    raise ValueError(f"Requested {args.n} unannotated {split} clips, only {len(plain)} eligible")
            rng = np.random.default_rng(stream)
            selected = 0
            rejected[split] = 0
            for i in rng.permutation(indices):
                item = dataset.records[int(i)]
                phases = annotations.get(item.record_id, ())
                plan = source = error = None
                if len(phases) >= 2:
                    plan = MotionPlan(tuple(text for _, _, text in phases),
                                      tuple(end for _, end, _ in phases[:-1]), item.z_length)
                    source = "manifest"
                elif needs_plan:
                    source = "planner"
                    if planner is None:
                        planner = load_planner(args.planner_model, device)
                    try:
                        plan = plan_with_loaded_model(item.text, fps, item.z_length, *planner, device)
                    except ValueError as exc:
                        error = str(exc)
                        print(f"{item.record_id}: {error}", flush=True)
                if multi_only and not (plan and plan.boundaries):
                    rejected[split] += 1
                    continue
                clips.append(load_clip(dataset, i, split, rng, plan, source, error))
                selected += 1
                if selected == args.n:
                    break
            if selected != args.n:
                raise ValueError(f"Only {selected} multi-phase clips in {split}, requested {args.n}")
            if args.balanced_phases:
                # Sample the extra group last to preserve the original manifest clips and seeds.
                for i in rng.choice(plain, args.n, replace=False):
                    clips.append(load_clip(dataset, i, split, rng, source="unannotated"))
    return clips, dict(info, candidates=counts, rejected_single_or_invalid=rejected)


def encode_captions(captions, options, *, tokens=False):
    """Keep only selected captions on CPU. Release each text model before loading the next."""
    encoder = OnlineTextEncoder(**options)
    features = {}
    for start in range(0, len(captions), 16):
        batch = captions[start:start + 16]
        encoded = encoder(batch)
        for i, text in enumerate(batch):
            if tokens:
                mask = encoded["ctxt_mask"][i].bool()
                features[text] = encoded["ctxt_qwen"][i, mask].cpu()
            else:
                features[text] = encoded["vtxt"][i].to(device="cpu", dtype=torch.bfloat16)
    return features


def prepare_text(clips, runs, args):
    captions = sorted({text for clip in clips for mode in args.modes for text in clip.captions(mode)})
    device = args.text_device or args.device
    cache, inputs = {}, {}

    def encoded(options, tokens=False):
        key = (tokens, tuple(sorted(options.items())))
        if key not in cache:
            cache[key] = encode_captions(captions, options, tokens=tokens)
        return cache[key]

    for run in runs:
        options = dict(run.meta["text"]["encoder"], llm2vec_device=device)
        for field in ("llm2vec_base", "llm2vec_adapter"):
            if getattr(args, field):
                options[field] = getattr(args, field)
        vectors = encoded(options)
        tokens = None
        if run.meta["format"] == CROSS_FORMAT:
            tokens = encoded(dict(global_encoder="qwen", conditioning="qwen_tokens", qwen_device=device,
                                  qwen_model=args.qwen_model or run.meta["qwen_model"], local_files_only=True),
                             tokens=True)
        inputs[run.name] = vectors, tokens
    return inputs


def conditions(captions, plan, vectors, tokens):
    options = {}
    if len(captions) > 1:
        options["phase_text"] = torch.stack([vectors[text] for text in captions[1:]])[None]
        options["phase_boundaries"] = torch.tensor([plan.boundaries])
    if tokens is not None:
        rows = [tokens[text] for text in captions]
        padded = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
        options["text_tokens"] = padded
        options["text_mask"] = torch.arange(padded.shape[1]) < torch.tensor(list(map(len, rows)))[:, None]
    return vectors[captions[0]][None], options


def rmse(error):
    return float(np.sqrt(np.mean(np.square(error, dtype=np.float64)))) if error.size else None


def motion_scores(z, target_z, r, target_r, schema):
    """z covers every requested command. R only covers actually executed transitions."""
    if z.shape != target_z.shape or len(z) != len(target_r) or r.shape != target_r[:len(r)].shape:
        raise ValueError("Mismatched command or execution timelines")
    dz = z - target_z
    dr = r - target_r[:len(r)]
    norms = np.linalg.norm(z, axis=1) * np.linalg.norm(target_z, axis=1)
    cosine = np.sum(z * target_z, axis=1) / norms.clip(min=1e-12)
    scores = dict(z_rmse=rmse(dz), z_cosine=float(cosine.clip(-1, 1).mean()),
                  delta_z_rmse=rmse(np.diff(dz, axis=0)), r_rmse=rmse(dr),
                  delta_r_rmse=rmse(np.diff(dr, axis=0)))
    for field in ("root_height", "root_planar_velocity", "root_orientation_6d"):
        scores[f"r_{field}_rmse"] = rmse(dr[:, schema.r_gen_slice(field)])
    scores["r_joints_rmse"] = rmse(dr[:, schema.r_gen_slice("root_orientation_6d").stop:])
    return scores


@torch.inference_mode()
def evaluate_run(run, clips, text, env, collator, args, output):
    device = torch.device(args.device)
    model, payload = LOADERS[run.meta["format"]](run.checkpoint, device)
    del payload
    codec = load_codec(run.fb, run.vae, run.vae_config, device, space=run.space)
    evaluator = RolloutEvaluator(env, codec.fb, device, model.config.fps)
    rows = []
    for index, clip in enumerate(clips, 1):
        record = clip.record
        horizon = record["z_length"]
        reference = evaluator.reference(record, horizon)
        obs = torch.as_tensor(record["observation"][1:], device=device, dtype=torch.float32)
        if obs.shape != (horizon, codec.fb.cfg.obs_dim) or not torch.isfinite(obs).all():
            raise ValueError(f"{record['record_id']}: invalid FB observations")
        target_z = codec.fb.goal_inference(next_obs=obs).float().cpu().numpy()
        target_r = collator.encode(record["qpos"], record["qvel"])
        for mode in args.modes:
            captions = clip.captions(mode)
            if not captions:
                continue
            embedding, options = conditions(captions, clip.plan, *text)
            prediction = generate(model, codec, embedding, horizon, steps=args.inference_steps,
                                  guidance=1., seed=clip.seed, **options)
            scores, trace = evaluator.execute_contexts(prediction["z"], reference, args.env_seed)
            r = collator.encode(trace["qpos"], trace["qvel"])
            scores.update(motion_scores(prediction["z"], target_z, r, target_r, collator.builder.schema))
            row = dict(model=run.name, split=clip.split, record_id=record["record_id"], mode=mode,
                       seed=clip.seed, horizon=horizon, phase_source=clip.source, multi=clip.multi, scores=scores)
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            rows.append(row)
        output.flush()
        if index % 10 == 0 or index == len(clips):
            print(f"{run.name} · {index}/{len(clips)} clips", flush=True)
    return rows


def summarize(rows):
    """Average clips with equal weight. Compare modes only on the same multi-phase clips."""
    groups = {}
    for row in rows:
        subsets = ["all"] if row["mode"] == "full" else []
        if row["multi"]:
            subsets.extend(("multi", row["phase_source"]))
        elif row["phase_source"] == "unannotated":
            subsets.append("unannotated")
        for subset in subsets:
            key = row["split"], row["model"], subset, row["mode"]
            groups.setdefault(key, []).append(row["scores"])
    result = []
    for (split, model, subset, mode), scores in sorted(groups.items()):
        averages = {}
        for key in scores[0]:
            values = [item[key] for item in scores if item[key] is not None]
            averages[key] = mean(values) if values else None
        result.append(dict(split=split, model=model, subset=subset, mode=mode, clips=len(scores),
                           with_r=sum(item["r_rmse"] is not None for item in scores), **averages))
    return result


def print_report(summary):
    def number(x):
        return f"{x:.4f}" if x is not None else "—"

    print("split  subset      mode       clips  z_rmse  r_rmse  rollout_loss  coverage  model")
    for row in summary:
        if row["subset"] in ("all", "multi", "unannotated"):
            print(f"{row['split']:6} {row['subset']:11} {row['mode']:10} {row['clips']:5} "
                  f"{number(row['z_rmse']):>7} {number(row['r_rmse']):>7} {row['rollout_loss']:13.4f} "
                  f"{row['coverage']:9.3f}  {row['model']}")


def run(args):
    from humenv import HumEnv

    runs = discover_runs(args.run, args.fb_source, args.vae_dir)
    horizon = min(item.meta["model_config"]["max_steps"] for item in runs)
    fps = runs[0].meta["model_config"]["fps"]
    output = args.output_root
    with closing(HumEnv(state_init="Default", render_mode=None)) as env, closing(ReferenceCollator(fps)) as collator:
        schema = humenv_schema(env, fps)
        for item in runs:
            config = item.meta["model_config"]
            if config["fps"] != fps or item.meta["schema"] != schema.to_dict():
                raise ValueError(f"{item.name}: incompatible FPS or HumEnv schema")
            if args.inference_steps > config.get("diffusion_steps", args.inference_steps):
                raise ValueError(f"{item.name}: too many DDIM steps")
            print(f"{item.name} · {item.space} · VAE {item.vae or '—'}", flush=True)
        clips, dataset = select_clips(args, runs, schema, horizon, fps)
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "run_config.json", dict(
            dataset=dataset, models={item.name: item.describe() for item in runs}, fps=fps, max_steps=horizon,
            arguments={**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                       "vae_dir": [str(path) for path in args.vae_dir]},
        ))
        write_json(output / "clips.json", [clip.describe(fps) for clip in clips])
        for split in ("train", "val"):
            group = [clip for clip in clips if clip.split == split]
            count = sum(clip.multi for clip in group)
            print(f"{split} · {len(group)} clips · {count} multi-phase", flush=True)
        inputs = prepare_text(clips, runs, args)
        rows = []
        with (output / "results.jsonl").open("x", encoding="utf-8") as file:
            for item in runs:
                rows.extend(evaluate_run(item, clips, inputs[item.name], env, collator, args, file))
    summary = summarize(rows)
    write_json(output / "summary.json", summary)
    with (output / "summary.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print_report(summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", "--runs", type=Path, required=True, help="Root containing generator run folders")
    parser.add_argument("--fb-source", type=Path, help="Meta Motivo directory, otherwise search assets/fb and runs")
    parser.add_argument("--vae-dir", action="append", type=Path, default=[], help="Additional VAE roots, repeatable")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", "--cache-manifest", type=Path)
    source.add_argument("--v2-dataset", "--dataset-v2", type=Path)
    parser.add_argument("--v2-split-seed", type=int)
    parser.add_argument("--v2-val-ratio", type=float)
    parser.add_argument("--v2-split-max-steps", type=int, help="Original V2 length limit before source splitting")
    parser.add_argument("--n", "--clips-per-split", type=int, default=20, help="Distinct clips per split")
    parser.add_argument("--seed", type=int, default=12345, help="Clip selection and shared generation seeds")
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--inference-steps", type=int, default=50)
    parser.add_argument("--modes", nargs="+", choices=("full", "composed", "mix"), default=["full", "composed", "mix"])
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--multi-only", action="store_true", help="Draw until N multi-phase clips per split")
    sampling.add_argument("--balanced-phases", action="store_true",
                          help="Per split, sample N multi-phase and N unannotated manifest clips without a planner")
    parser.add_argument("--phase-source", choices=("auto", "manifest", "planner"), default="auto",
                        help="auto uses manifest phases where available, then a planner for other clips")
    parser.add_argument("--planner-model", default=DEFAULT_PLANNER)
    parser.add_argument("--planner-device")
    parser.add_argument("--llm2vec-base")
    parser.add_argument("--llm2vec-adapter")
    parser.add_argument("--qwen-model")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-device")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.n, args.inference_steps) < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("Use positive --n and --inference-steps and unique modes")
    if any(not 0 <= seed < 2**32 for seed in (args.seed, args.env_seed, args.v2_split_seed or 0)):
        parser.error("Seeds must be in [0, 2**32)")
    if args.v2_val_ratio is not None and not 0 < args.v2_val_ratio < 1:
        parser.error("--v2-val-ratio must be between 0 and 1")
    if args.v2_split_max_steps is not None and args.v2_split_max_steps < 1:
        parser.error("--v2-split-max-steps must be positive")
    if args.multi_only and args.modes == ["full"]:
        parser.error("--multi-only needs composed or mix mode")
    if args.balanced_phases:
        if not args.manifest or args.phase_source == "planner" or "full" not in args.modes:
            parser.error("--balanced-phases requires --manifest and full mode, without --phase-source planner")
        args.phase_source = "manifest"
    if args.v2_dataset and args.phase_source == "manifest":
        parser.error("DATASET_V2 has no manifest phases. Use --phase-source planner or auto")
    if args.output_root.exists() and (not args.output_root.is_dir() or any(args.output_root.iterdir())):
        parser.error("--output-root must be a new or empty directory")
    run(args)


if __name__ == "__main__":
    main()
