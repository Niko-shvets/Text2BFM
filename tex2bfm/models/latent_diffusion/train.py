"""Train text-conditioned diffusion in VAE latents or FB commands on a Bones manifest."""

import argparse
from contextlib import closing
from dataclasses import asdict, replace
from functools import partial
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import ConcatDataset, DataLoader, Subset
from tqdm.auto import tqdm

from tex2bfm.artifacts import file_sha256
from tex2bfm.data.shards import GroupLengthBatchSampler, MixedBatchSampler
from tex2bfm.physics.reference.normalization import RunningReferenceStats
from tex2bfm.text.online import LLM2VEC_ADAPTER, LLM2VEC_BASE, OnlineTextEncoder
from .data import codec_hashes, humenv_schema, load_codec, make_collator, open_datasets, validate_vae_paths
from .model import (
    CHECKPOINT_FORMAT, MIX_BLEND_TOKENS, MIX_LOCAL_WEIGHT, DenoiserConfig, LatentDiffusion, integrate_root,
    interval_frames, local_root, window_displacements,
)
from .phases import phase_batch, phase_captions
from .text import caption_index, load_or_encode, read_cached_vectors


@torch.no_grad()
def fit_normalization(loader, model, codec, schema, *, fit_motion=True, fit_commands=False):
    stats = {
        "latent": RunningReferenceStats(model.latent_dim),
        "root": RunningReferenceStats(4),
        "local": RunningReferenceStats(4),
        "short": RunningReferenceStats(3),
        "whole": RunningReferenceStats(3),
    } if fit_motion else {}
    if fit_commands:
        stats.update(z=RunningReferenceStats(len(codec.z_std)), delta=RunningReferenceStats(len(codec.z_std)))
    for raw in tqdm(loader, desc="Fitting train normalization", unit="batch"):
        batch = codec.prepare(raw)
        if fit_motion:
            frames = interval_frames(batch["lengths"], batch["latent"].shape[1], codec.compression)
            dt = frames / model.config.fps
            mask = frames > 0
            stats["latent"].update(batch["latent"][mask].cpu().numpy())
            if model.root_head is not None:
                root = batch["root"]
                stats["root"].update(root[mask].cpu().numpy())
                stats["local"].update(local_root(root, dt)[mask].cpu().numpy())
                short, short_mask, whole = window_displacements(integrate_root(root, dt), mask, model.window)
                stats["short"].update(short[short_mask].cpu().numpy())
                stats["whole"].update(whole.cpu().numpy())
        if fit_commands:
            z = batch["z"]
            valid = raw["mask"].to(z.device)
            stats["z"].update(z[valid].cpu().numpy())
            delta_mask = valid[:, 1:] & valid[:, :-1]
            stats["delta"].update(z.diff(dim=1)[delta_mask].cpu().numpy())

    for name, statistics in stats.items():
        # Very short smoke datasets may have no half-second windows or command differences.
        if statistics.count < 2:
            if statistics.count == 1 and name in ("latent", "root", "local"):
                getattr(model, f"{name}_mean").copy_(torch.from_numpy(statistics.mean))
            continue
        result = statistics.finalize(schema.version, schema.model_hash, epsilon=1e-5 if name == "latent" else .01)
        if name in ("latent", "root", "local"):
            getattr(model, f"{name}_mean").copy_(torch.from_numpy(result.mean))
        owner = codec if name in ("z", "delta") else model
        getattr(owner, f"{name}_std").copy_(torch.from_numpy(result.std))


def load_reference_model(path, fps, codec, hashes):
    from tex2bfm.models.rollout_surrogate.data import ReferenceCollator
    from tex2bfm.models.rollout_surrogate.model import RolloutReferenceModel

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(format="rollout_reference_v1", fps=fps, fb_sha256=hashes["fb_weights"],
                    fb_config_sha256=hashes["fb_config"])
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(f"Reference model differs from the diffusion stack in {key}")
    probe = ReferenceCollator(fps).builder
    with closing(probe.environment):
        schema = probe.schema
    config = checkpoint["model_config"]
    if checkpoint["schema"] != schema.to_dict() or config["z_dim"] != codec.fb.cfg.archi.z_dim:
        raise ValueError("Reference model uses a different HumEnv schema or FB latent width")
    reference = RolloutReferenceModel(schema, fps, **config)
    reference.load_state_dict(checkpoint.pop("model_state"), strict=True)
    metadata = dict(path=str(path.resolve()), sha256=file_sha256(path), epoch=checkpoint["epoch"],
                    same_vae="vae_weights" in hashes
                    and checkpoint.get("vae_sha256") == hashes["vae_weights"]
                    and checkpoint.get("vae_config_sha256") == hashes["vae_config"],
                    penalize_incomplete=checkpoint["has_incomplete"])
    return reference.to(codec.device).eval().requires_grad_(False), ReferenceCollator(fps), metadata


def decoded_execution_loss(latent, batch, alpha, *, codec, reference_model, reference_weight,
                           yaw_weight, penalize_incomplete, max_samples):
    lengths = batch["lengths"]
    z = codec.decode(latent, lengths.tolist())
    commands, velocity = codec.context_losses(z, batch)
    terms = dict(z=(alpha * commands).mean(), delta_z=(alpha * velocity).mean(), reference=z.new_zeros(()))
    if reference_weight > 0:
        mask = torch.arange(z.shape[1], device=z.device) < lengths[:, None]
        terms["reference"] = reference_model.generator_loss(
            z, mask, alpha, reference=batch["reference"], reference_mask=batch["reference_mask"],
            initial_state=batch["initial_state"], time_min=.5, time_max=1., max_samples=max_samples,
            penalize_incomplete=penalize_incomplete, yaw_weight=yaw_weight,
        )
    return .10 * terms["z"] + .05 * terms["delta_z"] + reference_weight * terms["reference"], terms


def make_schedule(optimizer, config):
    steps = config["steps"]
    warmup = min(config["warmup_steps"], steps - 1)

    def scale(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1., (step - warmup) / max(1, steps - warmup - 1))
        floor = config["min_lr_ratio"]
        return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def run(args, model_config, training):
    from humenv import HumEnv

    started = time.monotonic()
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    parent = None
    phase_mode = args.phase_mode
    hashes = codec_hashes(args.fb_source, args.vae_checkpoint, args.vae_config, space=args.space)
    if args.init_checkpoint:
        parent = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if parent.get("space", "m") != args.space:
            raise ValueError("Warm start requires a checkpoint trained in the same diffusion space")
        if parent.get("format") != CHECKPOINT_FORMAT or parent["codec_hashes"] != hashes:
            raise ValueError("Warm start requires a compatible diffusion checkpoint and matching codec files")
        requested = json.loads(args.config.read_text()).get("model", {}) if args.config else {}
        if args.variant:
            requested["variant"] = args.variant
        if any(parent["model_config"].get(key) != value for key, value in requested.items()):
            raise ValueError("Warm-start model configuration must match the checkpoint")
        model_config = DenoiserConfig(**parent["model_config"])
        phase_mode = phase_mode or parent.get("phase_mode")
    if args.distill_weight and (model_config.variant != "B" or model_config.phase_conditioning):
        raise ValueError("Temporal distillation requires an original B checkpoint without learned phases")
    if phase_mode:
        model_config = replace(model_config, phase_conditioning=True)
    if model_config.phase_conditioning and not phase_mode:
        raise ValueError("Set --phase-mode for a phase-conditioned generator")
    with closing(HumEnv(state_init="Default", render_mode=None)) as env:
        schema = humenv_schema(env, model_config.fps)
    if parent and parent["schema"] != schema.to_dict():
        raise ValueError("Warm-start HumEnv schema differs from the checkpoint")
    train, val = open_datasets(args.cache_manifest, model_config.max_steps)
    phases = phase_captions(args.cache_manifest, train, val) if phase_mode else {}
    if phase_mode and not any(record.phases for record in train.records):
        raise ValueError("Phase training needs annotated training clips in the Bones manifest")
    if args.distill_weight and not any(len(record.phases) >= 2 for record in train.records):
        raise ValueError("Temporal distillation needs multi-phase clips in the training split")
    output = args.output_root
    text_sources = parent["text"]["encoder"] if parent else {}
    encoder = OnlineTextEncoder(
        global_encoder="llm2vec", llm2vec_device=args.text_device or args.device,
        llm2vec_base=args.llm2vec_base or text_sources.get("llm2vec_base", LLM2VEC_BASE),
        llm2vec_adapter=args.llm2vec_adapter or text_sources.get("llm2vec_adapter", LLM2VEC_ADAPTER),
        local_files_only=args.local_files_only or parent is not None,
    )
    captions = [record.text for dataset in (train, val) for record in dataset.records]
    if phase_mode:
        captions.extend(text for sequence in phases.values() for _, _, text in sequence)
    previous_cache = Path(parent["text_cache"]) if parent else None
    text_cache = args.text_cache or (previous_cache if previous_cache and previous_cache.is_file()
                                    else output / "llm2vec.safetensors")
    if parent and text_cache.is_file():
        captions, fingerprint = caption_index(captions)
        try:
            vectors = read_cached_vectors(text_cache, captions, fingerprint, parent["text"], encoder.global_dim)
        except ValueError:
            vectors = load_or_encode(text_cache, captions, encoder, args.text_batch_size)
    else:
        vectors = load_or_encode(text_cache, captions, encoder, args.text_batch_size)

    v2_train = v2_val = v2_vectors = None
    if args.v2_dataset is not None:
        from .dataset_v2 import open_dataset_v2

        v2_train, v2_val, v2_skipped = open_dataset_v2(
            args.v2_dataset, model_config.max_steps, schema, val_ratio=args.v2_val_ratio,
            split_seed=args.v2_split_seed,
        )
        print(f"V2: {len(v2_train):,} train, {len(v2_val):,} val; skipped {v2_skipped}", flush=True)
        v2_cache = args.v2_text_cache or output / "v2_llm2vec.safetensors"
        v2_captions = [record.text for dataset in (v2_train, v2_val) for record in dataset.records]
        v2_vectors = load_or_encode(v2_cache, v2_captions, encoder, args.text_batch_size)
    # Release the language model before allocating the training model on the GPU.
    del encoder
    codec = load_codec(args.fb_source, args.vae_checkpoint, args.vae_config, device, args.fb_batch_size,
                       space=args.space)
    reference_model = reference_collator = reference_metadata = None
    if args.reference_model is not None:
        reference_model, reference_collator, reference_metadata = load_reference_model(
            args.reference_model, model_config.fps, codec, hashes,
        )
        reference_metadata.update(weight=args.reference_loss_weight, yaw_weight=args.reference_yaw_weight,
                                  warmup_steps=args.reference_warmup_steps, ramp_steps=args.reference_ramp_steps,
                                  max_samples=args.reference_max_samples, min_signal_power=.5)
        print(f"Using frozen z-to-R model from {args.reference_model} (same VAE: {reference_metadata['same_vae']})",
              flush=True)

    steps, batch_size = training["steps"], training["batch_size"]
    stats_collator = make_collator(codec, model_config, schema)
    collator = make_collator(codec, model_config, schema, reference_collator=reference_collator,
                            reference_max_samples=args.reference_max_samples)
    loader_options = dict(batch_size=batch_size, collate_fn=collator)
    # Fit on the same recorded subset in A/B/C/D. The seed also fixes the common model weights.
    torch.manual_seed(args.seed)
    model = LatentDiffusion(model_config, codec.latent_dim, OnlineTextEncoder.global_dim, codec.compression).to(device)
    use_commands = model_config.variant == "D" or reference_model is not None
    if parent:
        if model_config.phase_conditioning and not parent["model_config"].get("phase_conditioning"):
            missing, unexpected = model.load_state_dict(parent["model_state"], strict=False)
            if set(missing) != {"phase_root.weight", "phase_motion.weight"} or unexpected:
                raise ValueError(f"Incompatible base generator. Missing {missing}, unexpected {unexpected}")
        else:
            model.load_state_dict(parent["model_state"], strict=True)
        stats_records = parent["stats_record_ids"]
    teacher = None
    if args.distill_weight:
        teacher = LatentDiffusion(DenoiserConfig(**parent["model_config"]), model.latent_dim,
                                  model.text_dim, model.compression)
        teacher.load_state_dict(parent["model_state"], strict=True)
        teacher.to(device).eval().requires_grad_(False)
        print(f"Frozen temporal teacher from B step {parent['step']}, distillation weight {args.distill_weight}",
              flush=True)
    scales = parent.get("command_scales") if parent and use_commands else None
    if scales is not None:
        codec.z_std.copy_(torch.tensor(scales["z"], device=device))
        codec.delta_std.copy_(torch.tensor(scales["delta_z"], device=device))
    if parent is None or (use_commands and scales is None):
        stats_indices = sorted(rng.choice(len(train), min(len(train), training["stats_clips"]), replace=False))
        stats_loader = DataLoader(Subset(train, stats_indices), batch_size=batch_size, collate_fn=stats_collator)
        fit_normalization(stats_loader, model, codec, schema, fit_motion=parent is None, fit_commands=use_commands)
        if parent is None:
            stats_records = [train.records[i].record_id for i in stats_indices]
    train.close()
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(training["ema_decay"])).eval()
    parameters = model.parameters()
    if args.phase_learning_rate is not None:
        projections = [model.phase_root.weight, model.phase_motion.weight]
        backbone = [p for p in model.parameters() if all(p is not weight for weight in projections)]
        parameters = [{"params": backbone}, {"params": projections, "lr": args.phase_learning_rate}]
    optimizer = torch.optim.AdamW(parameters, lr=training["learning_rate"], weight_decay=training["weight_decay"])
    schedule = make_schedule(optimizer, training)

    blends = np.array([bool(record.phases) for record in train.records])
    weights = np.where(blends, 1 / blends.sum(), 1 / (~blends).sum()) if blends.any() and not blends.all() else None
    v2_size = round(batch_size * args.v2_fraction) if v2_train is not None else 0
    bones_size = batch_size - v2_size
    minibatches = steps * args.accumulate
    sampler = GroupLengthBatchSampler(
        train, batch_size=bones_size, epoch_size=minibatches * bones_size,
        seed=args.seed, sampling_weights=weights,
    )
    train_dataset = train
    if v2_train is not None:
        v2_sampler = GroupLengthBatchSampler(v2_train, batch_size=v2_size,
                                            epoch_size=minibatches * v2_size, seed=args.seed + 1)
        sampler = MixedBatchSampler(sampler, v2_sampler, len(train))
        train_dataset = ConcatDataset([train, v2_train])
    train_loader = DataLoader(
        train_dataset, batch_sampler=sampler, collate_fn=collator, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
        multiprocessing_context="spawn" if args.num_workers else None,
    )
    saved_val_ids = parent.get("val_record_ids") if parent else None
    if saved_val_ids:
        val_by_id = {record.record_id: i for i, record in enumerate(val.records)}
        if missing := set(saved_val_ids) - val_by_id.keys():
            raise ValueError(f"Bones manifest is missing original val record {min(missing)}")
        val_indices = [val_by_id[record_id] for record_id in saved_val_ids[:training["val_clips"]]]
    else:
        val_indices = sorted(rng.choice(len(val), min(len(val), training["val_clips"]), replace=False))
    val_loader = DataLoader(Subset(val, val_indices), **loader_options)
    validation = {"bones": val_loader}
    if v2_val is not None:
        indices = sorted(rng.choice(len(v2_val), min(len(v2_val), training["val_clips"]), replace=False))
        validation["v2"] = DataLoader(Subset(v2_val, indices), **loader_options)

    denoising_metric = "z_denoise" if args.space == "z" else "m"
    best_metric = "loss" if reference_model is not None else denoising_metric
    output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "format": CHECKPOINT_FORMAT, "space": args.space,
        "model_config": asdict(model_config), "training": training,
        "latent_dim": model.latent_dim, "text_dim": model.text_dim, "compression": codec.compression,
        "seed": args.seed, "val_seed": args.val_seed, "accumulate": args.accumulate, "amp_dtype": args.amp_dtype,
        "manifest": str(args.cache_manifest.resolve()), "manifest_sha256": file_sha256(args.cache_manifest),
        "text_cache": str(text_cache.resolve()), "text": vectors.metadata,
        "codec_hashes": hashes, "schema": schema.to_dict(), "best_metric": best_metric,
        "stats_record_ids": stats_records,
        "val_record_ids": [val.records[i].record_id for i in val_indices],
    }
    if use_commands:
        provenance["command_scales"] = {"z": codec.z_std.tolist(), "delta_z": codec.delta_std.tolist()}
    if phase_mode:
        provenance["phase_mode"] = phase_mode
    if args.phase_learning_rate is not None:
        provenance["phase_learning_rate"] = args.phase_learning_rate
    if teacher is not None:
        provenance["distillation"] = dict(teacher="warm_start", weight=args.distill_weight,
                                          local_weight=MIX_LOCAL_WEIGHT, blend_tokens=MIX_BLEND_TOKENS,
                                          boundaries="manifest")
    if reference_metadata is not None:
        provenance["reference_loss"] = reference_metadata
    if parent:
        provenance["warm_start"] = {"checkpoint": str(args.init_checkpoint.resolve()), "step": parent["step"],
                                    "sha256": file_sha256(args.init_checkpoint)}
        del parent
    if v2_train is not None:
        provenance["dataset_v2"] = {
            "path": str(args.v2_dataset.resolve()), "split_seed": args.v2_split_seed, "val_ratio": args.v2_val_ratio,
            "train_clips": len(v2_train), "val_clips": len(v2_val), "skipped": v2_skipped,
            "val_record_ids": [v2_val.records[i].record_id for i in indices], "clips_per_batch": v2_size,
            "fraction": v2_size / batch_size, "text_cache": str(v2_cache.resolve()), "text": v2_vectors.metadata,
        }

    command_loss = codec.command_loss if model_config.variant == "D" else None
    decoded_loss = None
    if reference_model is not None:
        decoded_loss = partial(decoded_execution_loss, codec=codec, reference_model=reference_model,
                               yaw_weight=args.reference_yaw_weight, max_samples=args.reference_max_samples,
                               penalize_incomplete=reference_metadata["penalize_incomplete"])
    use_amp = device.type == "cuda" and args.amp_dtype == "bfloat16"
    train_noise = torch.Generator(device=device).manual_seed(args.seed)
    caption_sources = {False: vectors, True: v2_vectors}

    def batch_loss(active_model, raw, random, cfg_dropout, reference_weight):
        batch = codec.prepare(raw)
        batch["text"] = torch.stack([
            caption_sources[is_v2].vectors[caption_sources[is_v2].indices[text]]
            for text, is_v2 in zip(raw["text"], raw["dataset_v2"], strict=True)
        ]).to(device, dtype=torch.float32)
        if phase_mode:
            batch.update(phase_batch(raw, phases, vectors, phase_mode, device))
        decoded = partial(decoded_loss, reference_weight=reference_weight) if decoded_loss is not None else None
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, terms = active_model.loss(batch, cfg_dropout=cfg_dropout, generator=random, command_loss=command_loss,
                                            decoded_loss=decoded, teacher=teacher, distill_weight=args.distill_weight)
        if args.space == "z":
            terms[denoising_metric] = terms.pop("m")
        return loss, terms

    @torch.no_grad()
    def validate(loader):
        random = torch.Generator(device=device).manual_seed(args.val_seed)
        totals, count = {}, 0
        distill_sum = 0.
        for raw in loader:
            loss, terms = batch_loss(ema.module, raw, random, 0, args.reference_loss_weight)
            size = len(raw["lengths"])
            if teacher is not None:
                # Normalize the validation term over annotated clips across the whole split.
                distill = terms.pop("distill")
                distill_sum += float(distill * terms["distill_fraction"]) * size
                loss = loss - args.distill_weight * distill
            for name, value in {"loss": loss, **terms}.items():
                totals[name] = totals.get(name, 0.) + float(value) * size
            count += size
        metrics = {name: value / count for name, value in totals.items()}
        if teacher is not None:
            metrics["distill"] = distill_sum / max(1, round(totals["distill_fraction"]))
            metrics["loss"] += args.distill_weight * metrics["distill"]
        return metrics

    print(f"Variant {model_config.variant} in {args.space}, {len(train):,} train clips, "
          f"{len(val_indices):,} validation clips, effective batch {batch_size * args.accumulate}")
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        (output / "run_config.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        best = float("inf")

        def validate_and_save(step):
            by_source = {name: validate(loader) for name, loader in validation.items()}
            metrics = by_source["bones"]
            if "v2" in by_source:
                ratio = v2_size / batch_size
                metrics = {key: (1 - ratio) * value + ratio * by_source["v2"][key] for key, value in metrics.items()}
            row = dict(step=step, type="val", elapsed_seconds=time.monotonic() - started, **metrics)
            if "v2" in by_source:
                row["by_source"] = by_source
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            payload = dict(provenance, step=step, model_state=ema.module.state_dict(), val=metrics)
            if "v2" in by_source:
                payload["val_by_source"] = by_source
            if not args.best_only:
                save_checkpoint(output / f"ckpt_step_{step:09d}.pt", payload)
            tqdm.write(f"Validation {step}: " + ", ".join(
                f"{name} {best_metric}={result[best_metric]:.5f}" for name, result in by_source.items()))
            return metrics[best_metric], payload

        if args.init_checkpoint is not None:
            best, payload = validate_and_save(0)
            save_checkpoint(output / "best.pt", payload)
        batches = iter(train_loader)
        progress = tqdm(range(1, steps + 1), unit="step")
        for step in progress:
            optimizer.zero_grad(set_to_none=True)
            lr = optimizer.param_groups[0]["lr"]
            if args.phase_learning_rate is not None:
                phase_lr = optimizer.param_groups[1]["lr"]
            totals = {}
            ramp = min(1., max(0, step - args.reference_warmup_steps) / max(1, args.reference_ramp_steps))
            reference_weight = args.reference_loss_weight * ramp
            for _ in range(args.accumulate):
                loss, terms = batch_loss(model, next(batches), train_noise, training["cfg_dropout"], reference_weight)
                (loss / args.accumulate).backward()
                for name, value in {"loss": loss, **terms}.items():
                    totals[name] = totals.get(name, value.detach().new_zeros(())) + value.detach() / args.accumulate
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            ema.update_parameters(model)
            if step == 1 or step % 50 == 0 or step == steps:
                metrics = {name: float(value) for name, value in totals.items()}
                row = dict(step=step, type="train", lr=lr, grad_norm=float(grad_norm), **metrics)
                if args.phase_learning_rate is not None:
                    row["phase_lr"] = phase_lr
                if decoded_loss is not None:
                    row["reference_weight"] = reference_weight
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                progress.set_postfix(loss=f"{metrics['loss']:.4f}")
            if step % training["val_every"] == 0 or step == steps:
                loss, payload = validate_and_save(step)
                if loss < best:
                    best = loss
                    save_checkpoint(output / "best.pt", payload)
    train.close()
    val.close()
    if reference_collator is not None:
        reference_collator.close()
    if v2_train is not None:
        v2_train.close()
        v2_val.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default_config = Path(__file__).with_name("config.json")
    parser.add_argument("--config", type=Path)
    for name in ("cache-manifest", "fb-source", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--space", choices=("m", "z"), default="m", help="Train in VAE latents (m) or FB commands (z)")
    parser.add_argument("--vae-checkpoint", type=Path)
    parser.add_argument("--vae-config", type=Path)
    parser.add_argument("--variant", choices=("A", "B", "C", "D"))
    parser.add_argument("--init-checkpoint", type=Path, help="Fine-tune a saved generator with a fresh optimizer")
    parser.add_argument("--phase-mode", choices=("local", "global"),
                        help="Condition each annotated interval on its own text or the full caption as a control")
    parser.add_argument("--phase-learning-rate", type=float, help="Peak LR for the two phase projections")
    parser.add_argument("--distill-weight", type=float, default=0.,
                        help="Match the frozen initial B's temporal mix on annotated clips")
    parser.add_argument("--best-only", action="store_true", help="Save best.pt without numbered validation checkpoints")
    parser.add_argument("--reference-model", type=Path, help="Train with command and execution losses through a frozen z-to-R model")
    parser.add_argument("--reference-loss-weight", type=float, default=.1)
    parser.add_argument("--reference-yaw-weight", type=float, default=0.)
    parser.add_argument("--reference-warmup-steps", type=int, default=0)
    parser.add_argument("--reference-ramp-steps", type=int, default=1000)
    parser.add_argument("--reference-max-samples", type=int, default=4, help="Maximum reference clips per microbatch")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--v2-dataset", type=Path, help="Mix compatible clips from DATASET_V2.hdf5")
    parser.add_argument("--v2-text-cache", type=Path)
    parser.add_argument("--v2-fraction", type=float, default=.5)
    parser.add_argument("--v2-val-ratio", type=float, default=.1)
    parser.add_argument("--v2-split-seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp-dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--text-device")
    parser.add_argument("--text-cache", type=Path)
    parser.add_argument("--llm2vec-base")
    parser.add_argument("--llm2vec-adapter")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--text-batch-size", type=int, default=16)
    parser.add_argument("--fb-batch-size", type=int, default=4096)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-seed", type=int, default=12345)
    integer_keys = ("steps", "batch_size", "stats_clips", "val_clips", "val_every")
    for key in integer_keys:
        parser.add_argument("--" + key.replace("_", "-"), type=int)
    args = parser.parse_args(argv)
    try:
        validate_vae_paths(args.space, args.vae_checkpoint, args.vae_config)
        defaults = json.loads(default_config.read_text())
        overrides = json.loads(args.config.read_text()) if args.config else {}
        if set(overrides) - defaults.keys():
            raise ValueError("Config sections are model and training")
        model_values = defaults["model"] | overrides.get("model", {})
        warm_start_defaults = {"learning_rate": 1e-5, "warmup_steps": 250} if args.init_checkpoint else {}
        training = defaults["training"] | warm_start_defaults | overrides.get("training", {})
        if args.learning_rate is not None:
            training["learning_rate"] = args.learning_rate
        if training.keys() != defaults["training"].keys():
            raise ValueError(f"Unknown training fields: {sorted(training.keys() - defaults['training'].keys())}")
        if args.variant:
            model_values["variant"] = args.variant
        model_config = DenoiserConfig(**model_values)
        for key in integer_keys:
            if getattr(args, key) is not None:
                training[key] = getattr(args, key)
            if type(training[key]) is not int or training[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(training["warmup_steps"]) is not int or training["warmup_steps"] < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        if any(not math.isfinite(training[key]) or not 0 <= training[key] < 1
               for key in ("cfg_dropout", "ema_decay", "min_lr_ratio")):
            raise ValueError("cfg_dropout, ema_decay and min_lr_ratio must be in [0,1)")
        if (not math.isfinite(training["weight_decay"]) or training["weight_decay"] < 0
                or not math.isfinite(training["learning_rate"]) or training["learning_rate"] <= 0):
            raise ValueError("Use positive learning_rate and nonnegative weight_decay")
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    if args.num_workers < 0 or min(args.accumulate, args.text_batch_size, args.fb_batch_size) < 1:
        parser.error("Use nonnegative workers and positive accumulation and encoder batch sizes")
    if not math.isfinite(args.distill_weight) or args.distill_weight < 0:
        parser.error("--distill-weight must be finite and nonnegative")
    if args.distill_weight and (not args.init_checkpoint or args.phase_mode != "local"):
        parser.error("Distillation requires --init-checkpoint and --phase-mode local")
    if args.phase_learning_rate is not None and (not args.phase_mode or not math.isfinite(args.phase_learning_rate)
                                                 or args.phase_learning_rate <= 0):
        parser.error("--phase-learning-rate requires --phase-mode and a positive finite rate")
    if args.reference_model is not None:
        if not (math.isfinite(args.reference_loss_weight) and args.reference_loss_weight > 0
                and math.isfinite(args.reference_yaw_weight) and args.reference_yaw_weight >= 0):
            parser.error("Use a positive finite reference loss weight and a nonnegative finite yaw weight")
        if not 0 <= args.reference_warmup_steps < training["steps"] or args.reference_ramp_steps < 0:
            parser.error("Reference warmup must leave training steps for the R loss; ramp cannot be negative")
        if args.reference_max_samples < 1:
            parser.error("--reference-max-samples must be positive")
    if min(args.seed, args.val_seed) < 0 or max(args.seed, args.val_seed) >= 2**32:
        parser.error("Seeds must be in [0, 2**32)")
    if args.v2_dataset is not None:
        if not (0 < args.v2_fraction < 1 and 0 < args.v2_val_ratio < 1 and 0 <= args.v2_split_seed < 2**32):
            parser.error("V2 fractions must be in (0, 1) and the split seed must be in [0, 2**32)")
        if not 0 < round(training["batch_size"] * args.v2_fraction) < training["batch_size"]:
            parser.error("Batch size and V2 fraction must allocate at least one clip from each corpus")
    if args.v2_text_cache and args.v2_dataset is None:
        parser.error("--v2-text-cache requires --v2-dataset")
    if args.output_root.exists():
        cache = (args.text_cache or args.output_root / "llm2vec.safetensors").resolve()
        caches = {cache}
        if args.v2_dataset is not None:
            caches.add((args.v2_text_cache or args.output_root / "v2_llm2vec.safetensors").resolve())
        if not args.output_root.is_dir() or any(path.resolve() not in caches or not path.is_file()
                                               for path in args.output_root.iterdir()):
            parser.error("Choose an output directory with no prior training outputs")
    return args, model_config, training


def main(argv=None):
    run(*parse_args(argv))


if __name__ == "__main__":
    main()
