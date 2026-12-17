"""Train an execution adapter on frozen DDIM samples and select it in HumEnv."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from statistics import mean

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from tex2bfm.models.motion_discriminator import AdversarialTraining, add_discriminator_args, validate_discriminator_args
from tex2bfm.artifacts import file_sha256
from tex2bfm.evaluation.compare import signed_heading, tail_heading, write_json
from tex2bfm.evaluation.surrogate_gradient import balanced_tasks, load_diffusion, w05_validation_index
from tex2bfm.evaluation.vae import select_validation_tasks
from tex2bfm.models.rollout_surrogate.data import ReferenceCollator
from tex2bfm.models.rollout_surrogate.model import RolloutReferenceModel, masked_mean
from tex2bfm.physics.rollout import RolloutEvaluator
from .adapter import CHECKPOINT_FORMAT, ExecutionAdapter
from .data import humenv_schema, open_datasets
from .dataset_v2 import open_dataset_v2
from .model import clip_mean
from .train import save_checkpoint


def select_subset(dataset, evaluator, rng, limit, *, v2=False, eligible_ids=None):
    eligible = [i for i in rng.permutation(len(dataset))
                if eligible_ids is None or dataset.records[i].record_id in eligible_ids]

    def candidates():
        for i in eligible:
            record = dataset.records[i]
            if v2:
                qpos = dataset.group(record.record_id)["qpos"][:]
            else:
                handle = dataset._get_handle(record.shard)
                qpos = dataset._read_slice(handle, "qpos", record.local_index)
            yield i, qpos

    balanced = balanced_tasks(candidates(), evaluator, limit)
    selected = set(balanced)
    # Fill from the remaining clips when one turn direction falls short of its quota.
    return (balanced + [i for i in eligible if i not in selected])[:limit]


def select_sources(args, diffusion, surrogate, evaluator, schema, resources):
    sources = {}
    if args.cache_manifest:
        train, val = open_datasets(args.cache_manifest, args.max_steps)
        sources["bones"] = (train, val, None)
        metadata = {"bones": {"manifest": str(args.cache_manifest), "sha256": file_sha256(args.cache_manifest)}}
        resources.callback(train.close)
        resources.callback(val.close)
    else:
        metadata = {}
    if args.v2_dataset:
        settings = diffusion.get("dataset_v2", {})
        ratio = settings.get("val_ratio", .1) if args.v2_val_ratio is None else args.v2_val_ratio
        seed = settings.get("split_seed", 42) if args.v2_split_seed is None else args.v2_split_seed
        # Form V2 splits on the full horizon used by diffusion training before filtering by the pilot horizon.
        train, val, skipped = open_dataset_v2(args.v2_dataset, diffusion["model_config"]["max_steps"], schema,
                                               val_ratio=ratio, split_seed=seed)
        resources.callback(train.close)
        resources.callback(val.close)
        for dataset in (train, val):
            dataset.records = [record for record in dataset.records if record.z_length <= args.max_steps]
        held_out = None
        if Path(surrogate.get("dataset", "")).name == args.v2_dataset.name:
            with h5py.File(args.v2_dataset, "r") as handle:
                held_out = set(select_validation_tasks(w05_validation_index(handle),
                                                       surrogate["val_ratio"], surrogate["split_seed"]))
        sources["v2"] = (train, val, held_out)
        metadata["v2"] = dict(path=str(args.v2_dataset), val_ratio=ratio, split_seed=seed,
                              restricted_to_surrogate_source_val=held_out is not None, skipped=skipped)

    rng = np.random.default_rng(args.seed)
    selections = {}
    for name, (train, val, held_out) in sources.items():
        train_ids = select_subset(train, evaluator, rng, args.train_clips, v2=name == "v2")
        val_ids = select_subset(val, evaluator, rng, args.val_clips, v2=name == "v2", eligible_ids=held_out)
        if not train_ids or not val_ids:
            raise ValueError(f"{name} needs eligible training and validation clips at this horizon")
        selections[name] = ((train, train_ids), (val, val_ids))
        metadata[name].update(train_record_ids=[train.records[i].record_id for i in train_ids],
                              val_record_ids=[val.records[i].record_id for i in val_ids])
    return selections, metadata


@torch.no_grad()
def cache_samples(dataset, indices, denoiser, encoder, evaluator, collator, args, rng, *, validation):
    cached = []
    batch_size = args.sample_batch_size
    device = denoiser.latent_mean.device
    for start in tqdm(range(0, len(indices), batch_size), desc="DDIM validation" if validation else "DDIM train"):
        records = [dataset[i] for i in indices[start:start + batch_size]]
        horizons = [record["z_length"] for record in records]
        lengths = torch.tensor(horizons, device=device)
        embedding = encoder([record["text"] for record in records])["vtxt"].to(torch.bfloat16)
        targets = []
        for record in records:
            qpos, qvel = record["qpos"], record["qvel"]
            target = torch.from_numpy(collator.encode(qpos, qvel))
            initial = torch.as_tensor(np.concatenate((qpos[0], qvel[0])), dtype=torch.float32)
            targets.append(dict(length=record["z_length"], target=target, initial=initial))
            if not validation and (args.adversarial_weight or args.feature_matching_weight) and args.discriminator_real == "surrogate":
                obs = torch.as_tensor(record["observation"][1:], device=device, dtype=torch.float32)
                targets[-1]["z_gt"] = evaluator.agent.goal_inference(next_obs=obs).float().cpu()
            if validation:
                targets[-1]["reference"] = evaluator.reference(record, record["z_length"])
                targets[-1]["target_yaw"] = tail_heading(signed_heading(qpos[:, evaluator.root_rotation]), evaluator.fps)
        for _ in range(1 if validation else args.samples_per_clip):
            seed = int(rng.integers(2**32))
            random = torch.Generator(device=device).manual_seed(seed)
            sample = denoiser.sample(embedding, lengths, steps=args.inference_steps, guidance=args.cfg, generator=random)
            if not (torch.isfinite(sample.latent).all() and torch.isfinite(sample.root).all()):
                raise ValueError("Diffusion produced non-finite motion or plan in the selected batch")
            latents, roots = sample.latent.cpu(), sample.root.cpu()
            for latent, root, horizon, target in zip(latents, roots, horizons, targets, strict=True):
                tokens = math.ceil(horizon / denoiser.compression)
                cached.append(dict(target, latent=latent[:tokens].clone(), root=root[:tokens].clone()))
    return cached


def collate_samples(items):
    batch = {key: pad_sequence([item[key] for item in items], batch_first=True)
             for key in ("latent", "root", "target")}
    if "z_gt" in items[0]:
        batch["z_gt"] = pad_sequence([item["z_gt"] for item in items], batch_first=True)
    batch["initial"] = torch.stack([item["initial"] for item in items])
    batch["lengths"] = torch.tensor([item["length"] for item in items])
    return batch


def execution_loss(adapter, denoiser, codec, surrogate, batch, *, yaw_weight, penalize_incomplete, adversary=None):
    lengths = batch["lengths"]
    corrected, step, tokens = adapter(batch["latent"], batch["root"], lengths, denoiser)
    commands = codec.decode(corrected, lengths.tolist())
    mask = torch.arange(commands.shape[1], device=commands.device) < lengths[:, None]
    prediction, completion = surrogate(commands, batch["initial"], mask)
    loss = surrogate.motion_losses(prediction, batch["target"], mask, yaw_weight=yaw_weight)["reference_loss"]
    if penalize_incomplete:
        loss = loss + 0.1 * masked_mean(F.softplus(-completion), mask)
    magnitude = clip_mean(step.square(), tokens)
    smoothness = clip_mean(step.diff(dim=1).square(), tokens[:, 1:] & tokens[:, :-1])
    terms = {}
    if adversary:
        extra, terms = adversary.loss(prediction, batch["target"], mask, surrogate=surrogate,
                                      z_gt=batch.get("z_gt"), initial=batch["initial"])
        loss = loss + extra
    return loss + 0.005 * magnitude.mean() + 0.002 * smoothness.mean(), magnitude.mean().sqrt(), terms


@torch.no_grad()
def validate(adapter, denoiser, codec, evaluator, cached, env_seed):
    device = denoiser.latent_mean.device
    results = {}
    for source, items in cached.items():
        rows = []
        yaw_errors = {"left": [], "right": [], "under_30": []}
        for item in items:
            horizon = item["length"]
            lengths = torch.tensor([horizon], device=device)
            corrected, _, _ = adapter(item["latent"][None].to(device), item["root"][None].to(device), lengths, denoiser)
            commands = codec.decode(corrected, [horizon])[0].cpu().numpy()
            if not np.isfinite(commands).all():
                raise RuntimeError("Adapter produced non-finite commands during validation")
            score, rollout = evaluator.execute_contexts(commands, item["reference"], env_seed)
            rows.append(score)
            if score["completed"]:
                yaw = tail_heading(signed_heading(rollout["qpos"][:, evaluator.root_rotation]), evaluator.fps)
                target = item["target_yaw"]
                direction = "left" if target >= 30 else "right" if target <= -30 else "under_30"
                yaw_errors[direction].append(abs(yaw - target))
        results[source] = {key: mean(row[key] for row in rows) for key in ("rollout_loss", "coverage", "completed")}
        results[source].update(clips=len(rows), numerical_failures=sum(row["numerical_failure"] for row in rows),
                               yaw={key: {"mae_deg": mean(values) if values else None, "clips": len(values)}
                                    for key, values in yaw_errors.items()})
    return results


def run(args):
    from humenv import HumEnv

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    surrogate_checkpoint = torch.load(args.reference_model, map_location="cpu", weights_only=True)
    if surrogate_checkpoint.get("format") != "rollout_reference_v1":
        raise ValueError("Expected a rollout_reference_v1 surrogate checkpoint")
    (denoiser, codec, encoder), diffusion_checkpoint = load_diffusion(args, str(device), surrogate_checkpoint)
    del diffusion_checkpoint["model_state"]
    if denoiser.root_head is None:
        raise ValueError("An execution adapter requires a diffusion checkpoint with a pelvis plan")
    hashes = diffusion_checkpoint["codec_hashes"]
    if (surrogate_checkpoint["fb_sha256"], surrogate_checkpoint["fb_config_sha256"]) != (hashes["fb_weights"], hashes["fb_config"]):
        raise ValueError("The surrogate and diffusion checkpoints must use the same FB weights and config")
    args.max_steps = min(args.max_steps, denoiser.config.max_steps)
    config = dict(width=args.width, step_rms=args.step_rms)
    adapter = ExecutionAdapter(denoiser.latent_dim, **config).to(device)

    with ExitStack() as resources:
        env = resources.enter_context(HumEnv(state_init="Default", render_mode=None))
        fps = denoiser.config.fps
        schema = humenv_schema(env, fps)
        if schema.to_dict() != diffusion_checkpoint["schema"]:
            raise ValueError("HumEnv schema differs from the diffusion checkpoint")
        evaluator = RolloutEvaluator(env, codec.fb, device, fps)
        collator = ReferenceCollator(fps)
        reference_schema = collator.builder.schema
        resources.callback(collator.builder.environment.close)
        surrogate_config = surrogate_checkpoint["model_config"]
        if reference_schema.to_dict() != surrogate_checkpoint["schema"] or surrogate_config["z_dim"] != codec.fb.cfg.archi.z_dim:
            raise ValueError("The surrogate checkpoint uses a different HumEnv schema or FB latent width")
        surrogate = RolloutReferenceModel(reference_schema, fps, **surrogate_config)
        surrogate.load_state_dict(surrogate_checkpoint.pop("model_state"), strict=True)
        surrogate.to(device).eval().requires_grad_(False)
        adversary = AdversarialTraining.create(args, reference_schema, surrogate.reference_mean, surrogate.reference_std)
        selections, sources = select_sources(args, diffusion_checkpoint, surrogate_checkpoint, evaluator, schema, resources)
        rng = np.random.default_rng(args.seed)
        train, validation = [], {}
        for name, (train_selection, val_selection) in selections.items():
            print(f"{name}: {len(train_selection[1])} train, {len(val_selection[1])} validation", flush=True)
            train.extend(cache_samples(*train_selection, denoiser, encoder, evaluator, collator, args, rng, validation=False))
            validation[name] = cache_samples(*val_selection, denoiser, encoder, evaluator, collator, args, rng, validation=True)
        del encoder

        optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.learning_rate)
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate_samples,
                            generator=torch.Generator().manual_seed(args.seed))
        provenance = dict(format=CHECKPOINT_FORMAT, base_sha256=file_sha256(args.generator_checkpoint),
                          base_step=diffusion_checkpoint["step"], adapter_config=config, sources=sources,
                          reference_model_sha256=file_sha256(args.reference_model),
                          reference_epoch=surrogate_checkpoint["epoch"], same_vae=surrogate_checkpoint.get("vae_sha256") == hashes["vae_weights"]
                          and surrogate_checkpoint.get("vae_config_sha256") == hashes["vae_config"],
                          args={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()})
        if adversary:
            provenance["motion_discriminator"] = adversary.config
        args.output_root.mkdir(parents=True, exist_ok=True)
        with (args.output_root / "metrics.jsonl").open("x", encoding="utf-8") as log:
            write_json(args.output_root / "run_config.json", provenance)
            baseline = validate(adapter.eval(), denoiser, codec, evaluator, validation, args.env_seed)
            best = mean(row["rollout_loss"] for row in baseline.values())

            def save_epoch(epoch, scores, *, best_epoch, train_metrics=None):
                row = dict(epoch=epoch, validation=scores, selected=best_epoch, train=train_metrics)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                payload = dict(provenance, epoch=epoch, model_state=adapter.state_dict(), validation=scores)
                if adversary:
                    payload.update(adversary.checkpoint())
                save_checkpoint(args.output_root / "last.pt", payload)
                if best_epoch:
                    save_checkpoint(args.output_root / "best.pt", payload)
                tqdm.write(f"Epoch {epoch}: " + ", ".join(f"{name} rollout_loss={score['rollout_loss']:.5f}"
                                                          for name, score in scores.items()))

            save_epoch(0, baseline, best_epoch=True)
            for epoch in range(1, args.epochs + 1):
                adapter.train()
                totals = np.zeros(2)
                diagnostics = {}
                for index, batch in enumerate(tqdm(loader, desc=f"Adapter epoch {epoch}"), 1):
                    if adversary:
                        adversary.begin((epoch - 1) * len(loader) + index)
                    optimizer.zero_grad(set_to_none=True)
                    batch = {key: value.to(device) for key, value in batch.items()}
                    loss, rms, terms = execution_loss(
                        adapter, denoiser, codec, surrogate, batch, yaw_weight=args.reference_yaw_weight,
                        penalize_incomplete=surrogate_checkpoint["has_incomplete"], adversary=adversary,
                    )
                    (loss + terms.get("discriminator", 0.)).backward()
                    if adversary:
                        terms["discriminator_grad_norm"] = adversary.step()
                        for key, value in terms.items():
                            diagnostics[key] = diagnostics.get(key, 0.) + float(value.detach()) * len(batch["lengths"]) / len(train)
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    totals += np.array([loss.item(), rms.item()]) * len(batch["lengths"])
                scores = validate(adapter.eval(), denoiser, codec, evaluator, validation, args.env_seed)
                cost = mean(row["rollout_loss"] for row in scores.values())
                eligible = all(score["coverage"] >= baseline[name]["coverage"] and
                               score["numerical_failures"] <= baseline[name]["numerical_failures"]
                               for name, score in scores.items())
                improved = eligible and cost < best
                if improved:
                    best = cost
                loss, rms = totals / len(train)
                save_epoch(epoch, scores, best_epoch=improved,
                           train_metrics=dict(loss=float(loss), step_rms=float(rms * args.step_rms), **diagnostics))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("generator-checkpoint", "reference-model", "fb-source", "vae-checkpoint", "vae-config", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path)
    parser.add_argument("--v2-dataset", type=Path)
    parser.add_argument("--v2-val-ratio", type=float)
    parser.add_argument("--v2-split-seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-device")
    parser.add_argument("--llm2vec-base")
    parser.add_argument("--llm2vec-adapter")
    parser.add_argument("--cfg", type=float, default=1.)
    parser.add_argument("--inference-steps", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=256)
    parser.add_argument("--train-clips", type=int, default=128, help="Per dataset")
    parser.add_argument("--val-clips", type=int, default=16, help="Per dataset")
    parser.add_argument("--samples-per-clip", type=int, default=2)
    parser.add_argument("--sample-batch-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--step-rms", type=float, default=.05)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--reference-yaw-weight", type=float, default=0.)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--env-seed", type=int, default=42)
    add_discriminator_args(parser)
    args = parser.parse_args(argv)
    validate_discriminator_args(parser, args)
    if not (args.cache_manifest or args.v2_dataset):
        parser.error("Supply --cache-manifest, --v2-dataset or both")
    if min(args.max_steps, args.train_clips, args.val_clips, args.batch_size, args.sample_batch_size,
           args.samples_per_clip, args.epochs, args.inference_steps, args.width) < 1:
        parser.error("Clip limits, batch sizes, epochs, width and step counts must be positive")
    if not all(math.isfinite(value) for value in (args.cfg, args.step_rms, args.learning_rate, args.reference_yaw_weight)):
        parser.error("CFG, RMS, learning rate and yaw weight must be finite")
    if args.cfg < 1 or min(args.step_rms, args.learning_rate) <= 0 or args.reference_yaw_weight < 0:
        parser.error("Use CFG >= 1, positive RMS and learning rate, and nonnegative yaw weight")
    if args.v2_val_ratio is not None and not 0 < args.v2_val_ratio < 1:
        parser.error("--v2-val-ratio must be between 0 and 1")
    if any(not 0 <= seed < 2**32 for seed in (args.seed, args.env_seed, args.v2_split_seed or 0)):
        parser.error("Seeds must be in [0, 2**32)")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    if args.output_root.exists() and (not args.output_root.is_dir() or any(args.output_root.iterdir())):
        parser.error("Choose a new or empty output directory")
    run(args)


if __name__ == "__main__":
    main()
