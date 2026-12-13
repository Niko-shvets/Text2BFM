"""Train text-conditioned latent diffusion on a Bones shard manifest."""

import argparse
from contextlib import closing
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from tex2bfm.artifacts import file_sha256
from tex2bfm.data.shards import GroupLengthBatchSampler
from tex2bfm.physics.reference.normalization import RunningReferenceStats
from tex2bfm.text.online import LLM2VEC_ADAPTER, LLM2VEC_BASE, OnlineTextEncoder
from .data import codec_hashes, humenv_schema, load_codec, make_collator, open_datasets
from .model import (
    CHECKPOINT_FORMAT, DenoiserConfig, LatentDiffusion, integrate_root,
    interval_frames, local_root, window_displacements,
)
from .text import load_or_encode


@torch.no_grad()
def fit_normalization(loader, model, codec, schema):
    stats = {
        "latent": RunningReferenceStats(model.latent_dim),
        "root": RunningReferenceStats(4),
        "local": RunningReferenceStats(4),
        "short": RunningReferenceStats(3),
        "whole": RunningReferenceStats(3),
    }
    use_commands = model.config.variant == "D"
    if use_commands:
        stats.update(z=RunningReferenceStats(len(codec.z_std)), delta=RunningReferenceStats(len(codec.z_std)))
    for raw in tqdm(loader, desc="Fitting train normalization", unit="batch"):
        batch = codec.prepare(raw)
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
        if use_commands:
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
    with closing(HumEnv(state_init="Default", render_mode=None)) as env:
        schema = humenv_schema(env, model_config.fps)
    train, val = open_datasets(args.cache_manifest, model_config.max_steps)
    hashes = codec_hashes(args.fb_source, args.vae_checkpoint, args.vae_config)
    output = args.output_root
    encoder = OnlineTextEncoder(
        global_encoder="llm2vec", llm2vec_device=args.text_device or args.device,
        llm2vec_base=args.llm2vec_base, llm2vec_adapter=args.llm2vec_adapter,
        local_files_only=args.local_files_only,
    )
    captions = [record.text for dataset in (train, val) for record in dataset.records]
    text_cache = args.text_cache or output / "llm2vec.safetensors"
    vectors = load_or_encode(text_cache, captions, encoder, args.text_batch_size)
    # Release the language model before allocating the training model on the GPU.
    del encoder
    codec = load_codec(args.fb_source, args.vae_checkpoint, args.vae_config, device, args.fb_batch_size)

    steps, batch_size = training["steps"], training["batch_size"]
    collator = make_collator(codec, model_config, schema)
    loader_options = dict(batch_size=batch_size, collate_fn=collator)
    stats_indices = sorted(rng.choice(len(train), min(len(train), training["stats_clips"]), replace=False))
    val_indices = sorted(rng.choice(len(val), min(len(val), training["val_clips"]), replace=False))
    # Fit on the same recorded subset in A/B/C/D. The seed also fixes the common model weights.
    torch.manual_seed(args.seed)
    model = LatentDiffusion(model_config, codec.vae.latent_dim, OnlineTextEncoder.global_dim, codec.compression).to(device)
    fit_normalization(DataLoader(Subset(train, stats_indices), **loader_options), model, codec, schema)
    train.close()
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(training["ema_decay"])).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
    schedule = make_schedule(optimizer, training)

    blends = np.array([bool(record.phases) for record in train.records])
    weights = np.where(blends, 1 / blends.sum(), 1 / (~blends).sum()) if blends.any() and not blends.all() else None
    sampler = GroupLengthBatchSampler(
        train, batch_size=batch_size, epoch_size=steps * batch_size * args.accumulate,
        seed=args.seed, sampling_weights=weights,
    )
    train_loader = DataLoader(
        train, batch_sampler=sampler, collate_fn=collator, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
        multiprocessing_context="spawn" if args.num_workers else None,
    )
    val_loader = DataLoader(Subset(val, val_indices), **loader_options)

    output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "format": CHECKPOINT_FORMAT,
        "model_config": asdict(model_config), "training": training,
        "latent_dim": model.latent_dim, "text_dim": model.text_dim, "compression": codec.compression,
        "seed": args.seed, "val_seed": args.val_seed, "accumulate": args.accumulate, "amp_dtype": args.amp_dtype,
        "manifest": str(args.cache_manifest.resolve()), "manifest_sha256": file_sha256(args.cache_manifest),
        "text_cache": str(text_cache.resolve()), "text": vectors.metadata,
        "codec_hashes": hashes, "schema": schema.to_dict(),
        "stats_record_ids": [train.records[i].record_id for i in stats_indices],
        "val_record_ids": [val.records[i].record_id for i in val_indices],
    }
    if model_config.variant == "D":
        provenance["command_scales"] = {"z": codec.z_std.tolist(), "delta_z": codec.delta_std.tolist()}

    command_loss = codec.command_loss if model_config.variant == "D" else None
    use_amp = device.type == "cuda" and args.amp_dtype == "bfloat16"
    train_noise = torch.Generator(device=device).manual_seed(args.seed)

    def batch_loss(active_model, raw, random, cfg_dropout):
        batch = codec.prepare(raw)
        batch["text"] = vectors.batch(raw["text"], device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            return active_model.loss(batch, cfg_dropout=cfg_dropout, generator=random, command_loss=command_loss)

    @torch.no_grad()
    def validate():
        random = torch.Generator(device=device).manual_seed(args.val_seed)
        totals, count = {}, 0
        for raw in val_loader:
            loss, terms = batch_loss(ema.module, raw, random, 0)
            size = len(raw["lengths"])
            for name, value in {"loss": loss, **terms}.items():
                totals[name] = totals.get(name, 0.) + float(value) * size
            count += size
        return {name: value / count for name, value in totals.items()}

    print(f"Variant {model_config.variant}, {len(train):,} train clips, "
          f"{len(val_indices):,} validation clips, effective batch {batch_size * args.accumulate}")
    best = float("inf")
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        (output / "run_config.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        batches = iter(train_loader)
        progress = tqdm(range(1, steps + 1), unit="step")
        for step in progress:
            optimizer.zero_grad(set_to_none=True)
            lr = optimizer.param_groups[0]["lr"]
            totals = {}
            for _ in range(args.accumulate):
                loss, terms = batch_loss(model, next(batches), train_noise, training["cfg_dropout"])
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
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                progress.set_postfix(loss=f"{metrics['loss']:.4f}")
            if step % training["val_every"] == 0 or step == steps:
                metrics = validate()
                row = dict(step=step, type="val", elapsed_seconds=time.monotonic() - started, **metrics)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                payload = dict(provenance, step=step, model_state=ema.module.state_dict(), val=metrics)
                checkpoint = output / f"ckpt_step_{step:09d}.pt"
                save_checkpoint(checkpoint, payload)
                if metrics["m"] < best:
                    best = metrics["m"]
                    save_checkpoint(output / "best.pt", payload)
                tqdm.write(f"Validation {step}: m={metrics['m']:.5f}, total={metrics['loss']:.5f}")
    train.close()
    val.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default_config = Path(__file__).with_name("config.json")
    parser.add_argument("--config", type=Path, default=default_config)
    for name in ("cache-manifest", "fb-source", "vae-checkpoint", "vae-config", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--variant", choices=("A", "B", "C", "D"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp-dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--text-device")
    parser.add_argument("--text-cache", type=Path)
    parser.add_argument("--llm2vec-base", default=LLM2VEC_BASE)
    parser.add_argument("--llm2vec-adapter", default=LLM2VEC_ADAPTER)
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
        defaults = json.loads(default_config.read_text())
        overrides = json.loads(args.config.read_text())
        if set(overrides) - defaults.keys():
            raise ValueError("Config sections are model and training")
        model_values = defaults["model"] | overrides.get("model", {})
        training = defaults["training"] | overrides.get("training", {})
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
    if min(args.seed, args.val_seed) < 0 or max(args.seed, args.val_seed) >= 2**32:
        parser.error("Seeds must be in [0, 2**32)")
    if args.output_root.exists():
        cache = (args.text_cache or args.output_root / "llm2vec.safetensors").resolve()
        if not args.output_root.is_dir() or any(path.resolve() != cache or not path.is_file()
                                               for path in args.output_root.iterdir()):
            parser.error("Choose an output directory with no prior training outputs")
    return args, model_config, training


def main(argv=None):
    run(*parse_args(argv))


if __name__ == "__main__":
    main()
