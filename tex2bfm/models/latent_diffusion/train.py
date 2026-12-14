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
from torch.utils.data import ConcatDataset, DataLoader, Subset
from tqdm.auto import tqdm

from tex2bfm.artifacts import file_sha256
from tex2bfm.data.shards import GroupLengthBatchSampler
from tex2bfm.physics.reference.normalization import RunningReferenceStats
from tex2bfm.text.online import LLM2VEC_ADAPTER, LLM2VEC_BASE, OnlineTextEncoder
from .data import codec_hashes, humenv_schema, load_codec, make_collator, open_datasets
from .dataset_v2 import open_dataset_v2
from .model import (
    CHECKPOINT_FORMAT, DenoiserConfig, LatentDiffusion, integrate_root,
    interval_frames, local_root, window_displacements,
)
from .text import caption_index, load_or_encode, read_cached_vectors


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


class MixedBatchSampler:
    def __init__(self, bones, v2, bones_count):
        self.bones, self.v2, self.bones_count = bones, v2, bones_count

    def __iter__(self):
        for left, right in zip(self.bones, self.v2, strict=True):
            yield left + [self.bones_count + index for index in right]

    def __len__(self):
        return len(self.bones)


def run(args, model_config, training):
    from humenv import HumEnv

    started = time.monotonic()
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    parent = None
    hashes = codec_hashes(args.fb_source, args.vae_checkpoint, args.vae_config)
    if args.init_checkpoint:
        parent = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if parent.get("format") != CHECKPOINT_FORMAT or parent["codec_hashes"] != hashes:
            raise ValueError("Warm start requires a compatible diffusion checkpoint and the same FB/VAE")
        requested = json.loads(args.config.read_text()).get("model", {}) if args.config else {}
        if args.variant:
            requested["variant"] = args.variant
        if any(parent["model_config"].get(key) != value for key, value in requested.items()):
            raise ValueError("Warm-start model configuration must match the checkpoint")
        model_config = DenoiserConfig(**parent["model_config"])
    with closing(HumEnv(state_init="Default", render_mode=None)) as env:
        schema = humenv_schema(env, model_config.fps)
    if parent and parent["schema"] != schema.to_dict():
        raise ValueError("Warm-start HumEnv schema differs from the checkpoint")
    train, val = open_datasets(args.cache_manifest, model_config.max_steps)
    output = args.output_root
    text_sources = parent["text"]["encoder"] if parent else {}
    encoder = OnlineTextEncoder(
        global_encoder="llm2vec", llm2vec_device=args.text_device or args.device,
        llm2vec_base=args.llm2vec_base or text_sources.get("llm2vec_base", LLM2VEC_BASE),
        llm2vec_adapter=args.llm2vec_adapter or text_sources.get("llm2vec_adapter", LLM2VEC_ADAPTER),
        local_files_only=args.local_files_only or parent is not None,
    )
    captions = [record.text for dataset in (train, val) for record in dataset.records]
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
    codec = load_codec(args.fb_source, args.vae_checkpoint, args.vae_config, device, args.fb_batch_size)

    steps, batch_size = training["steps"], training["batch_size"]
    collator = make_collator(codec, model_config, schema)
    loader_options = dict(batch_size=batch_size, collate_fn=collator)
    # Fit on the same recorded subset in A/B/C/D. The seed also fixes the common model weights.
    torch.manual_seed(args.seed)
    model = LatentDiffusion(model_config, codec.vae.latent_dim, OnlineTextEncoder.global_dim, codec.compression).to(device)
    if parent:
        model.load_state_dict(parent["model_state"], strict=True)
        stats_records = parent["stats_record_ids"]
        if model_config.variant == "D":
            scales = parent["command_scales"]
            codec.z_std.copy_(torch.tensor(scales["z"], device=device))
            codec.delta_std.copy_(torch.tensor(scales["delta_z"], device=device))
    else:
        stats_indices = sorted(rng.choice(len(train), min(len(train), training["stats_clips"]), replace=False))
        fit_normalization(DataLoader(Subset(train, stats_indices), **loader_options), model, codec, schema)
        stats_records = [train.records[i].record_id for i in stats_indices]
    train.close()
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(training["ema_decay"])).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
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

    output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "format": CHECKPOINT_FORMAT,
        "model_config": asdict(model_config), "training": training,
        "latent_dim": model.latent_dim, "text_dim": model.text_dim, "compression": codec.compression,
        "seed": args.seed, "val_seed": args.val_seed, "accumulate": args.accumulate, "amp_dtype": args.amp_dtype,
        "manifest": str(args.cache_manifest.resolve()), "manifest_sha256": file_sha256(args.cache_manifest),
        "text_cache": str(text_cache.resolve()), "text": vectors.metadata,
        "codec_hashes": hashes, "schema": schema.to_dict(),
        "stats_record_ids": stats_records,
        "val_record_ids": [val.records[i].record_id for i in val_indices],
    }
    if model_config.variant == "D":
        provenance["command_scales"] = {"z": codec.z_std.tolist(), "delta_z": codec.delta_std.tolist()}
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
    use_amp = device.type == "cuda" and args.amp_dtype == "bfloat16"
    train_noise = torch.Generator(device=device).manual_seed(args.seed)
    caption_sources = {False: vectors, True: v2_vectors}

    def batch_loss(active_model, raw, random, cfg_dropout):
        batch = codec.prepare(raw)
        batch["text"] = torch.stack([
            caption_sources[is_v2].vectors[caption_sources[is_v2].indices[text]]
            for text, is_v2 in zip(raw["text"], raw["dataset_v2"], strict=True)
        ]).to(device, dtype=torch.float32)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            return active_model.loss(batch, cfg_dropout=cfg_dropout, generator=random, command_loss=command_loss)

    @torch.no_grad()
    def validate(loader):
        random = torch.Generator(device=device).manual_seed(args.val_seed)
        totals, count = {}, 0
        for raw in loader:
            loss, terms = batch_loss(ema.module, raw, random, 0)
            size = len(raw["lengths"])
            for name, value in {"loss": loss, **terms}.items():
                totals[name] = totals.get(name, 0.) + float(value) * size
            count += size
        return {name: value / count for name, value in totals.items()}

    print(f"Variant {model_config.variant}, {len(train):,} train clips, "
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
            tqdm.write(f"Validation {step}: " + ", ".join(f"{name} m={result['m']:.5f}" for name, result in by_source.items()))
            return metrics["m"], payload

        if args.init_checkpoint is not None:
            best, payload = validate_and_save(0)
            save_checkpoint(output / "best.pt", payload)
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
                loss, payload = validate_and_save(step)
                if loss < best:
                    best = loss
                    save_checkpoint(output / "best.pt", payload)
    train.close()
    val.close()
    if v2_train is not None:
        v2_train.close()
        v2_val.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default_config = Path(__file__).with_name("config.json")
    parser.add_argument("--config", type=Path)
    for name in ("cache-manifest", "fb-source", "vae-checkpoint", "vae-config", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--variant", choices=("A", "B", "C", "D"))
    parser.add_argument("--init-checkpoint", type=Path, help="Fine-tune a saved generator with a fresh optimizer")
    parser.add_argument("--best-only", action="store_true", help="Save best.pt without numbered validation checkpoints")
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
