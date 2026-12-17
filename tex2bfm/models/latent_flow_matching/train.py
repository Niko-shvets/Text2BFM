"""Train text-conditioned flow matching in VAE latents or FB commands on Bones clips."""

import argparse
from contextlib import closing
from dataclasses import asdict
from functools import partial
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from tex2bfm.models.rollout_surrogate.checkpoint import load_reference_model
from tex2bfm.artifacts import file_sha256
from tex2bfm.data.shards import GroupLengthBatchSampler
from tex2bfm.models.latent_diffusion.data import (
    codec_hashes, humenv_schema, load_codec, make_collator, open_datasets, validate_vae_paths,
)
from tex2bfm.models.latent_diffusion.text import load_or_encode
from tex2bfm.models.latent_diffusion.train import fit_normalization, make_schedule, save_checkpoint
from tex2bfm.text.online import LLM2VEC_ADAPTER, LLM2VEC_BASE, OnlineTextEncoder
from tex2bfm.models.motion_discriminator import (
    AdversarialTraining, add_discriminator_args, validate_discriminator_args, execution_loss,
)
from .model import CHECKPOINT_FORMAT, FlowConfig, LatentFlowMatching


def run(args, model_config, training, *, trainer=None, include_text_features=False):
    from humenv import HumEnv

    started = time.monotonic()
    device = torch.device(args.device)
    hashes = codec_hashes(args.fb_source, args.vae_checkpoint, args.vae_config, space=args.space)
    with closing(HumEnv(state_init="Default", render_mode=None)) as env:
        schema = humenv_schema(env, model_config.fps)
    train, val = open_datasets(args.cache_manifest, model_config.max_steps, include_text_features=include_text_features)
    with closing(train), closing(val):
        if trainer is None:
            trainer = train_flow
        trainer(args, model_config, training, device, schema, train, val, hashes, started)


def train_flow(args, model_config, training, device, schema, train, val, hashes, started, *,
               model_class=LatentFlowMatching, checkpoint_format=CHECKPOINT_FORMAT, metadata=None):
    output = args.output_root
    parent = None
    metadata = dict(metadata or {})
    if args.init_checkpoint:
        parent = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        expected = dict(format=checkpoint_format, space=args.space, codec_hashes=hashes, schema=schema.to_dict())
        for key, value in expected.items():
            if parent.get(key) != value:
                raise ValueError(f"Incompatible flow checkpoint: {key}")
        config = dict(parent["model_config"])
        # B and D have identical networks. D adds the command losses.
        if config["variant"] in ("B", "D") and model_config.variant in ("B", "D"):
            config["variant"] = model_config.variant
        if config != asdict(model_config):
            raise ValueError("Use the same model configuration as the initial flow checkpoint")
        metadata["init_checkpoint"] = dict(path=str(args.init_checkpoint.resolve()), step=parent["step"],
                                           sha256=file_sha256(args.init_checkpoint))
    cached = Path(parent["text_cache"]) if parent else None
    text_cache = args.text_cache or (cached if cached and cached.is_file() else output / "llm2vec.safetensors")
    encoder = OnlineTextEncoder(
        global_encoder="llm2vec", llm2vec_device=args.text_device or args.device,
        llm2vec_base=args.llm2vec_base, llm2vec_adapter=args.llm2vec_adapter, local_files_only=args.local_files_only,
    )
    captions = [record.text for dataset in (train, val) for record in dataset.records]
    vectors = load_or_encode(text_cache, captions, encoder, args.text_batch_size)
    del encoder

    codec = load_codec(args.fb_source, args.vae_checkpoint, args.vae_config, device, args.fb_batch_size,
                       space=args.space)
    steps, batch_size = training["steps"], training["batch_size"]
    rng = np.random.default_rng(args.seed)
    stats_indices = sorted(rng.choice(len(train), min(len(train), training["stats_clips"]), replace=False))
    val_indices = sorted(rng.choice(len(val), min(len(val), training["val_clips"]), replace=False))

    torch.manual_seed(args.seed)
    model = model_class(model_config, codec.latent_dim, OnlineTextEncoder.global_dim, codec.compression).to(device)
    use_commands = model_config.variant == "D" or args.reference_model is not None
    stats_records = [train.records[i].record_id for i in stats_indices]
    if parent:
        model.load_state_dict(parent.pop("model_state"), strict=True)
        stats_records = parent["stats_record_ids"]
    scales = parent.get("command_scales") if parent and use_commands else None
    if scales:
        codec.z_std.copy_(torch.tensor(scales["z"]))
        codec.delta_std.copy_(torch.tensor(scales["delta_z"]))
    if parent is None or (use_commands and not scales):
        stats_collator = make_collator(codec, model_config, schema)
        stats_loader = DataLoader(Subset(train, stats_indices), batch_size=batch_size, collate_fn=stats_collator)
        fit_normalization(stats_loader, model, codec, schema, fit_motion=parent is None, fit_commands=use_commands)
    train.close()

    reference_collator = adversary = decoded = None
    if args.reference_model:
        surrogate, reference_collator, options = load_reference_model(args.reference_model, model_config.fps, codec.fb, device, hashes)
        options.update(weight=args.reference_loss_weight, yaw_weight=args.reference_yaw_weight,
                       max_samples=args.reference_max_samples, time_min=args.reference_time_min,
                       time_max=args.reference_time_max)
        adversary = AdversarialTraining.create(args, surrogate.schema, surrogate.reference_mean, surrogate.reference_std)
        if adversary:
            options.update(adversary.config)
        metadata["execution"] = options
        print(f"Frozen z → R from {args.reference_model} (same VAE: {options['same_vae']})")
        decoded = partial(execution_loss, codec=codec, surrogate=surrogate, adversary=adversary, options=options)
    collator = make_collator(codec, model_config, schema, reference_collator=reference_collator,
                             reference_max_samples=args.reference_max_samples)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(training["ema_decay"])).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"],
                                  weight_decay=training["weight_decay"])
    schedule = make_schedule(optimizer, training)

    blends = np.array([bool(record.phases) for record in train.records])
    weights = np.where(blends, 1 / blends.sum(), 1 / (~blends).sum()) if blends.any() and not blends.all() else None
    sampler = GroupLengthBatchSampler(
        train, batch_size=batch_size, epoch_size=steps * args.accumulate * batch_size,
        seed=args.seed, sampling_weights=weights,
    )
    train_loader = DataLoader(
        train, batch_sampler=sampler, collate_fn=collator, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", multiprocessing_context="spawn" if args.num_workers else None,
    )
    val_loader = DataLoader(Subset(val, val_indices), batch_size=batch_size, collate_fn=collator)
    provenance = {
        **metadata,
        "format": checkpoint_format, "space": args.space, "model_config": asdict(model_config), "training": training,
        "latent_dim": model.latent_dim, "text_dim": model.text_dim, "compression": codec.compression,
        "seed": args.seed, "val_seed": args.val_seed, "accumulate": args.accumulate, "amp_dtype": args.amp_dtype,
        "manifest": str(args.cache_manifest.resolve()), "manifest_sha256": file_sha256(args.cache_manifest),
        "text_cache": str(text_cache.resolve()), "text": vectors.metadata,
        "codec_hashes": hashes, "schema": schema.to_dict(), "best_metric": "flow",
        "stats_record_ids": stats_records,
        "val_record_ids": [val.records[i].record_id for i in val_indices],
    }
    if use_commands:
        provenance["command_scales"] = {"z": codec.z_std.tolist(), "delta_z": codec.delta_std.tolist()}
    use_amp = device.type == "cuda" and args.amp_dtype == "bfloat16"
    command_loss = codec.command_loss if use_commands and decoded is None else None
    train_noise = torch.Generator(device=device).manual_seed(args.seed)

    def batch_loss(active_model, raw, random, cfg_dropout):
        batch = codec.prepare(raw)
        batch["text"] = vectors.batch(raw["text"], device)
        if "ctxt_qwen" in raw:
            batch["ctxt_qwen"] = raw["ctxt_qwen"].to(device, non_blocking=True)
            batch["ctxt_mask"] = raw["ctxt_mask"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            return active_model.loss(batch, generator=random, cfg_dropout=cfg_dropout, command_loss=command_loss,
                                     decoded_loss=decoded)

    @torch.no_grad()
    def validate():
        random = torch.Generator(device=device).manual_seed(args.val_seed)
        totals = {}
        for raw in val_loader:
            loss, terms = batch_loss(ema.module, raw, random, 0.)
            for name, value in {"loss": loss, **terms}.items():
                count = 1 if name == "reference_clips" else len(raw["lengths"])
                totals[name] = totals.get(name, 0.) + float(value) * count
        return {name: value if name == "reference_clips" else value / len(val_indices)
                for name, value in totals.items()}

    print(f"Flow matching {model_config.variant} in {args.space}, {len(train):,} train clips, "
          f"{len(val_indices):,} validation clips, effective batch {batch_size * args.accumulate}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        (output / "run_config.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        best = math.inf
        batches = iter(train_loader)
        progress = tqdm(range(1, steps + 1), unit="step")
        for step in progress:
            optimizer.zero_grad(set_to_none=True)
            if adversary:
                adversary.begin(step)
            lr = optimizer.param_groups[0]["lr"]
            totals = {}
            for _ in range(args.accumulate):
                loss, terms = batch_loss(model, next(batches), train_noise, training["cfg_dropout"])
                # The hinge loss sees detached executions. The generator sees a frozen D.
                ((loss + terms.get("discriminator", 0.)) / args.accumulate).backward()
                for name, value in {"loss": loss, **terms}.items():
                    divisor = 1 if name == "reference_clips" else args.accumulate
                    totals[name] = totals.get(name, 0) + value.detach() / divisor
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if adversary:
                totals["adversarial_ramp"] = adversary.ramp
                totals["discriminator_grad_norm"] = adversary.step()
            optimizer.step()
            schedule.step()
            ema.update_parameters(model)
            if step == 1 or step % 50 == 0 or step == steps:
                metrics = {name: float(value) for name, value in totals.items()}
                row = dict(step=step, type="train", lr=lr, grad_norm=float(grad_norm), **metrics)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                progress.set_postfix(flow=f"{metrics['flow']:.4f}")
            if step % training["val_every"] == 0 or step == steps:
                metrics = validate()
                row = dict(step=step, type="val", elapsed_seconds=time.monotonic() - started, **metrics)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                tqdm.write(f"Validation {step}: flow={metrics['flow']:.5f}")
                payload = dict(provenance, step=step, model_state=ema.module.state_dict(), val=metrics)
                if adversary:
                    payload.update(adversary.checkpoint())
                if not args.best_only:
                    save_checkpoint(output / f"ckpt_step_{step:09d}.pt", payload)
                if metrics["flow"] < best:
                    best = metrics["flow"]
                    save_checkpoint(output / "best.pt", payload)
    if reference_collator is not None:
        reference_collator.close()


def training_parser(description):
    parser = argparse.ArgumentParser(description=description)
    for name in ("cache-manifest", "fb-source", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--space", choices=("m", "z"), default="m", help="Train in VAE latents (m) or FB commands (z)")
    parser.add_argument("--vae-checkpoint", type=Path)
    parser.add_argument("--vae-config", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--variant", choices=("A", "B", "C", "D"))
    parser.add_argument("--init-checkpoint", type=Path, help="Initialize the generator from compatible flow EMA weights")
    parser.add_argument("--reference-model", type=Path, help="Enable command and execution losses via a frozen z → R")
    parser.add_argument("--reference-loss-weight", type=float, default=.05)
    parser.add_argument("--reference-yaw-weight", type=float, default=0.)
    parser.add_argument("--reference-max-samples", type=int, default=8, help="Reference clips prepared per microbatch")
    parser.add_argument("--reference-time-min", type=float, default=.5)
    parser.add_argument("--reference-time-max", type=float, default=.95)
    add_discriminator_args(parser)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--best-only", action="store_true", help="Save best.pt without numbered checkpoints")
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
    return parser


def parse_training_args(parser, argv, config_path, config_class):
    integer_keys = ("steps", "batch_size", "stats_clips", "val_clips", "val_every")
    for key in integer_keys:
        parser.add_argument("--" + key.replace("_", "-"), type=int)
    args = parser.parse_args(argv)
    try:
        validate_vae_paths(args.space, args.vae_checkpoint, args.vae_config)
        defaults = json.loads(config_path.read_text())
        overrides = json.loads(args.config.read_text()) if args.config else {}
        if not isinstance(overrides, dict) or set(overrides) - defaults.keys():
            raise ValueError("Config sections are model and training")
        model_values = defaults["model"] | overrides.get("model", {})
        if args.variant:
            model_values["variant"] = args.variant
        model_config = config_class(**model_values)
        training = defaults["training"] | overrides.get("training", {})
        if unknown := training.keys() - defaults["training"].keys():
            raise ValueError(f"Unknown training fields: {sorted(unknown)}")
        if args.learning_rate is not None:
            training["learning_rate"] = args.learning_rate
        for key in integer_keys:
            if getattr(args, key) is not None:
                training[key] = getattr(args, key)
            if type(training[key]) is not int or training[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(training["warmup_steps"]) is not int or training["warmup_steps"] < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        if any(not 0 <= training[key] < 1 for key in ("cfg_dropout", "ema_decay", "min_lr_ratio")):
            raise ValueError("cfg_dropout, ema_decay and min_lr_ratio must be in [0,1)")
        if (not math.isfinite(training["weight_decay"]) or training["weight_decay"] < 0
                or not math.isfinite(training["learning_rate"]) or training["learning_rate"] <= 0):
            raise ValueError("Use positive learning_rate and nonnegative weight_decay")
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    if args.num_workers < 0 or min(args.accumulate, args.text_batch_size, args.fb_batch_size) < 1:
        parser.error("Use nonnegative workers and positive accumulation and encoder batch sizes")
    validate_discriminator_args(parser, args)
    weights = (args.reference_loss_weight, args.reference_yaw_weight)
    if any(not math.isfinite(w) or w < 0 for w in weights):
        parser.error("Execution loss weights must be finite and nonnegative")
    if not args.reference_model and args.reference_yaw_weight:
        parser.error("Reference yaw loss requires --reference-model")
    if args.reference_model and not (args.reference_loss_weight or args.adversarial_weight or args.feature_matching_weight):
        parser.error("Enable a reference, adversarial or feature matching loss with --reference-model")
    if not 0 <= args.reference_time_min < args.reference_time_max <= 1:
        parser.error("Require 0 <= reference time min < max <= 1")
    if args.reference_max_samples < 1:
        parser.error("Use a positive reference sample count")
    if min(args.seed, args.val_seed) < 0 or max(args.seed, args.val_seed) >= 2**32:
        parser.error("Seeds must be in [0, 2**32)")
    if args.output_root.exists():
        cache = (args.text_cache or args.output_root / "llm2vec.safetensors").resolve()
        if not args.output_root.is_dir() or any(path.resolve() != cache or not path.is_file()
                                               for path in args.output_root.iterdir()):
            parser.error("Choose an output directory with no prior training outputs")
    return args, model_config, training


def parse_args(argv=None):
    return parse_training_args(training_parser(__doc__), argv, Path(__file__).with_name("config.json"), FlowConfig)


def main(argv=None):
    run(*parse_args(argv))


if __name__ == "__main__":
    main()
