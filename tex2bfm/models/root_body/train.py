"""Train the root/body generator from scratch using a prepared Bones manifest."""

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from tex2bfm.physics.reference import ReferenceMotionBuilder, ReferenceMotionBuilderConfig, RunningReferenceStats
from tex2bfm.models.motion_discriminator import AdversarialTraining, add_discriminator_args, validate_discriminator_args
from tex2bfm.artifacts import file_sha256
from tex2bfm.data.shards import GroupLengthBatchSampler
from .data import MotionDataset, collate
from .model import ROOT_DIM, RootBodyFlow, root_increments, root_windows


MODEL_KEYS = ("fps", "max_steps", "width", "heads", "root_layers", "body_layers", "phase_loss_weight")


def fit_normalization(dataset, model, count, rng):
    features = RunningReferenceStats(dataset.schema.r_gen_dim)
    geometry = RunningReferenceStats(3)
    indices = sorted(rng.choice(len(dataset), min(count, len(dataset)), replace=False))
    for i in tqdm(indices, desc="Fitting motion scales", unit="clip"):
        motion = dataset.motion(i)
        features.update(motion)
        root = torch.from_numpy(motion[None, :, :ROOT_DIM])
        record = dataset.records[i]
        spans = [[start, stop] for start, stop, _, _ in record.phases] or [[0, record.z_length]]
        short, whole = root_windows(
            root_increments(root, model.forward_axis, dataset.fps), torch.tensor([spans]), model.window,
        )
        geometry.update(short.numpy())
        geometry.update(whole.numpy())
    dataset.close()
    schema = dataset.schema
    stats = features.finalize(schema.version, schema.model_hash, epsilon=0.01)
    scales = geometry.finalize(schema.version, schema.model_hash, epsilon=0.01)
    model.motion_mean.copy_(torch.from_numpy(stats.mean))
    model.motion_std.copy_(torch.from_numpy(stats.std))
    model.window_scale.copy_(torch.from_numpy(scales.std))


def run(args, config):
    from humenv import HumEnv

    started = time.monotonic()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_float32_matmul_precision("high")
    with closing(HumEnv(state_init="Default", render_mode=None)) as env:
        physics = env.unwrapped
        fps = 1 / (physics.model.opt.timestep * physics.action_repeat)
        if not math.isclose(fps, config["fps"]):
            raise ValueError(f"Configured FPS {config['fps']} differs from HumEnv FPS {fps}")
        builder = ReferenceMotionBuilder(physics.model, config=ReferenceMotionBuilderConfig(mode="fast", fps=fps))
        schema, heading_base = builder.schema, builder.config.heading_base_quaternion
    options = dict(schema=schema, fps=fps, heading_base=heading_base, max_steps=config["max_steps"],
                   load_phases=config["phase_loss_weight"] > 0)
    train = MotionDataset(args.cache_manifest, "train", **options)
    val = MotionDataset(args.cache_manifest, "val", **options)
    for shard in {record.shard for dataset in (train, val) for record in dataset.records}:
        if not (train.cache_dir / shard).is_file():
            raise FileNotFoundError(train.cache_dir / shard)
    train_ids = {record.record_id for record in train.records}
    if any(record.record_id in train_ids for record in val.records):
        raise ValueError("Train and val share a cache record")
    blends = np.array([bool(record.phases) for record in train.records])
    if not blends.any() or blends.all() or not any(record.phases for record in val.records):
        raise ValueError("Use a prepared Bones manifest with training blends/events and validation blends")
    # Keep batches shard-local, with half the total sampling mass assigned to blends.
    weights = np.where(blends, 1 / blends.sum(), 1 / (~blends).sum())
    batch_size, steps = config["batch_size"], config["steps"]
    sampler = GroupLengthBatchSampler(train, batch_size=batch_size, seed=args.seed, sampling_weights=weights,
                                      epoch_size=steps * batch_size * args.accumulate)
    sample = train[int(np.flatnonzero(blends)[0])]
    model_config = {key: config[key] for key in MODEL_KEYS}
    model = RootBodyFlow(schema.r_gen_dim, sample[1].shape[-1], heading_base=heading_base, **model_config)
    fit_normalization(train, model, config["stats_clips"], rng)
    model.to(device)
    adversary = AdversarialTraining.create(args, schema, model.motion_mean, model.motion_std)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(config["ema_decay"])).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    warmup = min(config["warmup_steps"], steps - 1)

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1., (step - warmup) / max(1, steps - warmup - 1))
        floor = config["min_lr_ratio"]
        return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    loader_args = dict(collate_fn=collate, num_workers=args.num_workers, pin_memory=device.type == "cuda",
                       persistent_workers=args.num_workers > 0)
    indices = sorted(rng.choice(len(val), min(len(val), config["val_clips"]), replace=False))
    train_loader = DataLoader(train, batch_sampler=sampler, **loader_args)
    val_loader = DataLoader(Subset(val, indices), batch_size=batch_size, **loader_args)
    use_amp = device.type == "cuda" and args.amp_dtype == "bfloat16"
    loss_weights = dict(path_weight=config["path_weight"], yaw_weight=config["yaw_weight"])
    output = args.output_root
    output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "format": "root_body_flow_v1", "config": config, "model_config": model_config,
        "motion_dim": schema.r_gen_dim, "text_dim": sample[1].shape[-1], "heading_base": list(heading_base),
        "schema": schema.to_dict(), "manifest": str(args.cache_manifest.resolve()),
        "manifest_sha256": file_sha256(args.cache_manifest), "seed": args.seed, "val_seed": args.val_seed,
        "amp_dtype": args.amp_dtype, "batch_accumulation": args.accumulate,
        "val_record_ids": [val.records[i].record_id for i in indices],
    }
    if adversary:
        provenance["motion_discriminator"] = adversary.config
    (output / "run_config.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Train {len(train):,} clips / val {len(val):,} clips, effective batch {batch_size * args.accumulate}")

    @torch.no_grad()
    def validate():
        random = torch.Generator(device=device).manual_seed(args.val_seed)
        totals, count = {}, 0
        for raw in val_loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in raw.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, metrics = ema.module.loss(batch, teacher_prob=0, cfg_dropout=0, generator=random, **loss_weights)
            size = len(batch["motion"])
            for key, value in {"loss": loss, **metrics}.items():
                totals[key] = totals.get(key, 0.) + float(value) * size
            count += size
        return {key: value / count for key, value in totals.items()}

    best = float("inf")
    batches = iter(train_loader)
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        progress = tqdm(range(1, steps + 1), unit="step")
        for step in progress:
            optimizer.zero_grad(set_to_none=True)
            if adversary:
                adversary.begin(step)
            teacher = 0.5 * min(1., max(0., (
                config["phase_teacher_steps"] + config["phase_ramp_steps"] - step
            ) / max(1, config["phase_ramp_steps"])))
            totals = {}
            for _ in range(args.accumulate):
                raw = next(batches)
                batch = {key: value.to(device, non_blocking=True) for key, value in raw.items()}
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    loss, metrics = model.loss(batch, teacher_prob=teacher, cfg_dropout=config["cfg_dropout"],
                                               adversary=adversary, **loss_weights)
                ((loss + metrics.get("discriminator", 0.)) / args.accumulate).backward()
                for key, value in {"loss": loss, **metrics}.items():
                    totals[key] = totals.get(key, 0.) + float(value.detach()) / args.accumulate
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if adversary:
                totals["discriminator_grad_norm"] = float(adversary.step())
            optimizer.step()
            schedule.step()
            ema.update_parameters(model)
            if step == 1 or step % 50 == 0:
                row = dict(step=step, type="train", lr=optimizer.param_groups[0]["lr"], phase_teacher_prob=teacher, **totals)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                progress.set_postfix({key: f"{value:.4f}" for key, value in totals.items()})

            if step % config["val_every"] == 0 or step == steps:
                result = validate()
                elapsed = time.monotonic() - started
                log.write(json.dumps(dict(step=step, type="val", elapsed_seconds=elapsed, **result),
                                     allow_nan=False) + "\n")
                log.flush()
                checkpoint = dict(**provenance, step=step, model_state=ema.module.state_dict(), val=result)
                if adversary:
                    checkpoint.update(adversary.checkpoint())
                name = output / f"ckpt_step_{step:09d}.pt"
                temporary = name.with_suffix(".tmp")
                torch.save(checkpoint, temporary)
                temporary.replace(name)
                if result["loss"] < best:
                    best = result["loss"]
                    temporary = output / "best.tmp"
                    torch.save(checkpoint, temporary)
                    temporary.replace(output / "best.pt")
                tqdm.write(f"Validation {step}: loss={result['loss']:.5f}, yaw={result['yaw']:.5f}")
    train.close()
    val.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp-dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-seed", type=int, default=12345)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--accumulate", type=int, default=1)
    for name in ("steps", "batch-size", "val-every", "val-clips", "stats-clips"):
        parser.add_argument(f"--{name}", type=int)
    add_discriminator_args(parser, direct=True)
    args = parser.parse_args(argv)
    validate_discriminator_args(parser, args)
    defaults = json.loads(Path(__file__).with_name("config.json").read_text())
    overrides = json.loads(args.config.read_text())
    if unknown := set(overrides) - set(defaults):
        parser.error(f"Unknown config fields: {sorted(unknown)}")
    config = defaults | overrides
    for name in ("steps", "batch_size", "val_every", "val_clips", "stats_clips"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
        if config[name] < (2 if name == "stats_clips" else 1):
            parser.error(f"Invalid {name}")
    if args.num_workers < 0 or args.accumulate < 1:
        parser.error("Use nonnegative workers and at least one batch per update")
    if args.output_root.exists() and (not args.output_root.is_dir() or any(args.output_root.iterdir())):
        parser.error("Choose a new or empty output directory")
    run(args, config)


if __name__ == "__main__":
    main()
