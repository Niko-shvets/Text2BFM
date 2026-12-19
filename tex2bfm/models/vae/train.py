"""Train or fine-tune the semantic z-VAE with pointwise latents from a frozen FB.

A manifest specifies its own split and can be mixed with DATASET_V2.
With standalone monolithic HDF5, train and validate on AMASS records by default.
--steps means optimizer updates. Fine-tuning loads trainable weights only and
starts a fresh optimizer. Use the saved architecture JSON for fine-tuning.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
import json
import math
import os
from pathlib import Path
import random

import numpy as np

from tex2bfm.models.motion_discriminator import AdversarialTraining, add_discriminator_args, validate_discriminator_args
from tex2bfm.models.motion_discriminator import command_execution
from tex2bfm.data.transitions import collate_online, reencode_batch

PARTS = ("vae", "text_adapter", "sem_loss", "vtxt_loss")


def split_indices(records, val_ratio, seed, *, amass_only=True):
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1")
    perm = np.random.RandomState(seed).permutation(len(records))
    n_val = max(1, int(len(records) * val_ratio))
    train, val = perm[n_val:], perm[:n_val]
    if amass_only:
        def amass(indices):
            return np.array([i for i in indices
                if np.asarray(records[i].get("is_amass", False)).reshape(-1)[0] == True], dtype=np.int64)
        train, val = amass(train), amass(val)
    if not len(train) or not len(val):
        raise ValueError("Both train and validation must contain is_amass=True motions"
                         if amass_only else "Both train and validation must contain motions")
    return train, val


def actor_kl(fb, z1, z2, obs, mask, chunk_size=4096):
    """Frozen actor, differentiable predicted z. Public fb.actor() disables grad."""
    import torch
    with torch.autocast(device_type=z1.device.type, enabled=False):
        pred, target, current = z1[mask].float(), z2[mask].float(), obs[mask].float()
        total = pred.new_zeros(())
        count = 0
        for p, t, o in zip(pred.split(chunk_size), target.split(chunk_size), current.split(chunk_size)):
            normalized = fb._normalize(o)
            distribution = fb._actor(normalized, fb.project_z(p), fb.cfg.actor_std)
            with torch.no_grad():
                reference = fb._actor(normalized, fb.project_z(t), fb.cfg.actor_std)
            variance = distribution.variance.clamp_min(1e-8)
            target_variance = reference.variance.clamp_min(1e-8)
            kl = .5 * (target_variance.log() - variance.log()
                + (variance + (distribution.mean-reference.mean).pow(2)) / target_variance - 1)
            total = total + kl.sum()
            count += kl.numel()
        result = total / max(1, count)
        if torch.is_grad_enabled() and z1.requires_grad and not result.requires_grad:
            raise RuntimeError("Actor loss detached reconstructed z; check the new FB implementation")
        return result


def initialize_finetune(model, state):
    """Load trainable modules strictly; old fb_kl_loss.fb_model.* never enters FB."""
    if any(key.startswith("vae.") for key in state):
        for name in PARTS:
            prefix = name + "."
            weights = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
            if not weights:
                raise ValueError(f"Semantic checkpoint is missing {name}; use its matching configs")
            getattr(model, name).load_state_dict(weights, strict=True)
    else:
        model.vae.load_state_dict(state, strict=True)
        print("Loaded VAE-only weights; text/semantic modules start from scratch", flush=True)


def run(args):
    import torch
    from torch.utils.data import ConcatDataset, DataLoader
    from tqdm.auto import tqdm
    import tex2bfm.models.vae.objectives as base
    from tex2bfm.artifacts import file_sha256
    from tex2bfm.physics.controller import load_fb
    from tex2bfm.models.vae.config import VAEConfig, VAESemTrainConfig

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; choose --device cpu for a small smoke check")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    output = args.output_root.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is not empty; select a new run directory")
    def read_config(path):
        return json.loads(path.expanduser().read_text(encoding="utf-8")) if path else None
    vae_cfg = base._apply_dataclass_overrides(VAEConfig(), read_config(args.vae_config))
    train_cfg = base._apply_dataclass_overrides(VAESemTrainConfig(), read_config(args.train_config))
    for key in ("batch_size", "num_workers", "learning_rate", "text_learning_rate", "max_seq_length"):
        value = getattr(args, key)
        if value is not None:
            setattr(train_cfg, key, value)
    if min(train_cfg.batch_size, train_cfg.max_seq_length, train_cfg.train_log_every,
           train_cfg.val_every, train_cfg.ckpt_every) < 1 or train_cfg.num_workers < 0:
        raise ValueError("Batch/sequence/logging intervals must be positive, workers nonnegative")
    if vae_cfg.stride_t != 2 or vae_cfg.down_t < 0:
        raise ValueError("This VAE requires stride_t=2 and down_t>=0")
    compression = 2 ** vae_cfg.down_t
    steps = args.steps if args.steps is not None else math.ceil(train_cfg.train_steps / train_cfg.batch_size)
    if steps < 1:
        raise ValueError("Optimizer steps must be positive")
    v2_size = round(train_cfg.batch_size * args.v2_fraction) if args.v2_dataset else 0
    if args.v2_dataset and not 0 < v2_size < train_cfg.batch_size:
        raise ValueError("Batch size and V2 fraction must allocate at least one clip from each corpus")
    fb_path = args.fb_source.expanduser().resolve()
    fb = load_fb(fb_path, str(device))
    if vae_cfg.input_width is not None and vae_cfg.input_width != fb.cfg.archi.z_dim:
        raise ValueError("VAE input_width differs from new FB z_dim")
    fb_signature = file_sha256(fb_path / "model.safetensors")
    adversary = reference_collator = motion_objective = None
    if args.reference_model:
        from tex2bfm.models.rollout_surrogate.checkpoint import load_reference_model

        surrogate, reference_collator, reference_info = load_reference_model(
            args.reference_model, 30., fb, device,
            dict(fb_weights=fb_signature, fb_config=file_sha256(fb_path / "config.json")),
        )
        adversary = AdversarialTraining.create(args, surrogate.schema, surrogate.reference_mean, surrogate.reference_std)

        def motion_objective(z_rec, z_gt, mask, batch):
            return command_execution(fb.project_z(z_rec.float()), z_gt, mask, batch, surrogate=surrogate,
                                     adversary=adversary, max_samples=args.reference_max_samples)

    collate = reference_collator.generator_batch if reference_collator else collate_online
    loader_options = dict(
        num_workers=train_cfg.num_workers, pin_memory=device.type == "cuda",
        persistent_workers=train_cfg.num_workers > 0,
        collate_fn=partial(collate, max_len=train_cfg.max_seq_length, compression=compression),
    )
    v2_metadata = None
    v2_val = None
    if args.cache_manifest is not None:
        from tex2bfm.data.generator import open_generator_datasets
        from tex2bfm.data.shards import GroupLengthBatchSampler, MixedBatchSampler

        source = args.cache_manifest.expanduser().resolve()
        train_data, val_data, physical = open_generator_datasets(source, train_cfg.max_seq_length + 1)
        if adversary and not any(record.shard in physical for record in train_data.records):
            raise ValueError("Motion discrimination needs training clips with qpos and qvel")
        train_tasks = [record.record_id for record in train_data.records]
        validation_tasks = [record.record_id for record in val_data.records]
        bones_size = train_cfg.batch_size - v2_size
        sampler = GroupLengthBatchSampler(
            train_data, batch_size=bones_size, seed=args.seed, epoch_size=steps * bones_size,
        )
        training_data = train_data
        if args.v2_dataset:
            from tex2bfm.models.vae.data import open_semantic_dataset_v2

            v2_path = args.v2_dataset.expanduser().resolve()
            try:
                bones_sample = train_data[0]
                ctxt_dim = np.atleast_2d(bones_sample["ctxt_qwen"]).shape[-1]
                vtxt_dim = np.asarray(bones_sample["vtxt"]).size
            finally:
                train_data.close()
            v2_train, v2_val, skipped = open_semantic_dataset_v2(
                v2_path, train_cfg.max_seq_length, obs_dim=fb.cfg.obs_dim, ctxt_dim=ctxt_dim, vtxt_dim=vtxt_dim,
                val_ratio=args.v2_val_ratio, split_seed=args.v2_split_seed, physical=bool(adversary),
            )
            v2_sampler = GroupLengthBatchSampler(v2_train, batch_size=v2_size, seed=args.seed + 1,
                                                 epoch_size=steps * v2_size)
            sampler = MixedBatchSampler(sampler, v2_sampler, len(train_data))
            training_data = ConcatDataset([train_data, v2_train])
            v2_metadata = dict(
                path=str(v2_path), split_source="source_file", split_seed=args.v2_split_seed,
                val_ratio=args.v2_val_ratio, fraction=v2_size / train_cfg.batch_size, clips_per_batch=v2_size,
                train_tasks=[record.record_id for record in v2_train.records],
                validation_tasks=[record.record_id for record in v2_val.records], skipped=skipped,
            )
        loader = DataLoader(training_data, batch_sampler=sampler, **loader_options)
    else:
        from tex2bfm.data.hdf5 import TextMotionBuffer
        from tex2bfm.data.hdf5_sampling import FixedSubsetMotionDataset, TrainMotionDataset

        source = args.dataset.expanduser().resolve()
        keys = ["observation", "ctxt_qwen", "vtxt", "mask_qwen", "is_amass", "group", "text"]
        if adversary:
            keys.extend(("qpos", "qvel"))
        buffer = TextMotionBuffer(files=str(source), keys=keys)
        train_indices, val_indices = split_indices(
            buffer.storage, args.val_ratio, args.split_seed, amass_only=not args.all_sources,
        )
        names = [str(record["task_name"]) for record in buffer.storage]
        if len(set(names)) != len(names):
            raise ValueError("Dataset task_name values must be unique")
        for i in np.concatenate([train_indices, val_indices]):
            required = ("observation", "ctxt_qwen", "vtxt") + (("qpos", "qvel") if adversary else ())
            for key in required:
                if key not in buffer.storage[i]:
                    raise ValueError(f"Missing {key} in {names[i]}")
        train_tasks = [names[i] for i in train_indices]
        validation_tasks = [names[i] for i in val_indices]
        train_data = TrainMotionDataset(buffer, train_indices, epoch_len=steps * train_cfg.batch_size,
            group_key="group", alpha=1., use_priorities_within=False, min_group_size=1, verbose=False)
        val_data = FixedSubsetMotionDataset(buffer, val_indices)
        loader = DataLoader(train_data, batch_size=train_cfg.batch_size, **loader_options)
    val_loader = DataLoader(val_data, batch_size=train_cfg.batch_size, **loader_options)
    v2_val_loader = DataLoader(v2_val, batch_size=train_cfg.batch_size, **loader_options) if v2_val is not None else None
    iterator = iter(loader)
    first_batch = reencode_batch(next(iterator), fb, str(device), args.fb_batch_size)
    # A callable keeps the frozen FB external to model.train(), optimizer and state_dict.
    model, vae_cfg = base._build_phase1_modules(batch=first_batch, vae_cfg=vae_cfg,
        train_cfg=train_cfg, device=str(device), fb_kl_loss=partial(actor_kl, fb, chunk_size=args.fb_batch_size))
    if args.mode == "finetune":
        payload = torch.load(args.init_checkpoint.expanduser(), map_location="cpu", weights_only=False)
        initialize_finetune(model, payload.get("model_state", payload.get("state_dict", payload)))
    optimizer = torch.optim.AdamW([
        {"params": model.vae.parameters(), "lr": train_cfg.learning_rate},
        {"params": list(model.text_adapter.parameters()) + list(model.sem_loss.parameters())
            + list(model.vtxt_loss.parameters()), "lr": train_cfg.text_learning_rate}],
        weight_decay=train_cfg.weight_decay)
    scheduler = base._build_lr_scheduler(optimizer, total_steps=steps, warmup_steps=train_cfg.warmup_steps,
        warmup_start_factor=train_cfg.warmup_start_factor, min_lr_ratio=train_cfg.min_lr_ratio)
    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(train_cfg.amp_dtype)
    if amp_dtype is None:
        raise ValueError("amp_dtype must be bfloat16, float16 or float32")
    def autocast():
        return torch.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype != torch.float32 else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    output.mkdir(parents=True, exist_ok=True)
    (output / "vae_model_config.json").write_text(json.dumps(asdict(vae_cfg), indent=2), encoding="utf-8")
    (output / "vae_sem_train_config.json").write_text(json.dumps(asdict(train_cfg), indent=2), encoding="utf-8")
    amass_only = args.cache_manifest is None and not args.all_sources
    metadata = dict(mode=args.mode, dataset=str(source),
        fb_source=str(fb_path), fb_sha256=fb_signature, seed=args.seed, split_seed=args.split_seed,
        val_ratio=args.val_ratio, source_filter="is_amass=True" if amass_only else "all",
        steps=steps, init_checkpoint=str(args.init_checkpoint) if args.init_checkpoint else None,
        context_recipe="goal_inference(observation[1:]); pointwise; no future averaging",
        train_tasks=train_tasks, validation_tasks=validation_tasks,
        validation="posterior mean, no augmentation", best_metric="recon", actor_loss_weight=0.1)
    if args.cache_manifest is not None:
        metadata.update(split_source="manifest", cache_manifest_sha256=file_sha256(source))
    if adversary:
        metadata.update(motion_discriminator=adversary.config, reference_model=reference_info,
                        reference_max_samples=args.reference_max_samples)
    if v2_metadata is not None:
        metadata["dataset_v2"] = v2_metadata
    if args.best_only:
        metadata["best_only"] = True
    (output / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"{args.mode}: {len(train_tasks)} train / {len(validation_tasks)} validation motions "
          f"({'AMASS' if amass_only else 'all sources'}); "
          f"{steps} optimizer steps, batch={train_cfg.batch_size}, device={device}", flush=True)
    if v2_metadata is not None:
        print(f"DATASET_V2: {len(v2_train):,} train / {len(v2_val):,} validation motions; "
              f"batch={bones_size} Bones + {v2_size} DATASET_V2; skipped {skipped}", flush=True)
    print(f"LR VAE={train_cfg.learning_rate:g}, text={train_cfg.text_learning_rate:g}; online frozen FB z", flush=True)
    best = float("inf")

    def save(name, step):
        state = model.state_dict()
        if any(key.startswith("fb_kl_loss.") for key in state):
            raise RuntimeError("Frozen FB unexpectedly entered the VAE checkpoint")
        payload = dict(step=step, model_state=state, optimizer_state=optimizer.state_dict(),
            scheduler_state=scheduler.state_dict(), scaler_state=scaler.state_dict(), best_val_recon=best,
            vae_config=asdict(vae_cfg), train_config=asdict(train_cfg), fb_sha256=fb_signature)
        if adversary:
            payload.update(adversary.checkpoint())
        temporary = output / (name + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(output / name)

    def weights(step):
        return dict(sem_weight=base._ramped_weight(base_weight=train_cfg.sem_weight, step=step,
            warmup_steps=train_cfg.sem_weight_warmup_steps, start_factor=train_cfg.sem_weight_start_factor),
            vtxt_weight=base._ramped_weight(base_weight=train_cfg.vtxt_weight, step=step,
            warmup_steps=train_cfg.sem_weight_warmup_steps, start_factor=train_cfg.sem_weight_start_factor))

    def validate_source(loader, step):
        totals, count = {}, 0
        with torch.no_grad():
            for index, raw in enumerate(loader):
                if train_cfg.val_max_batches > 0 and index >= train_cfg.val_max_batches:
                    break
                batch = reencode_batch(raw, fb, str(device), args.fb_batch_size)
                with autocast():
                    _, stats = base._compute_phase1_loss(model, batch, train_cfg, str(device),
                        **weights(step), apply_augment=False, deterministic_reconstruction=True, mask_latent_losses=True)
                size = batch["mask"].shape[0]
                for key, value in stats.items():
                    totals[key] = totals.get(key, 0.) + float(value) * size
                count += size
        result = {key: value/count for key, value in totals.items()}
        if not result or not all(math.isfinite(value) for value in result.values()):
            raise RuntimeError("Validation produced empty/non-finite metrics")
        return result

    def validate(step):
        model.eval()
        primary = validate_source(val_loader, step)
        row = dict(step=step, type="val", **primary)
        if v2_val_loader is not None:
            v2 = validate_source(v2_val_loader, step)
            fraction = v2_metadata["fraction"]
            row.update({key: (1 - fraction) * value + fraction * v2[key] for key, value in primary.items()})
            row["by_source"] = {"bones": primary, "v2": v2}
        model.train()
        return row

    with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
        def record(row):
            log.write(json.dumps(row) + "\n")
            log.flush()
        # Baseline before the first update makes fine-tuning progress measurable.
        baseline = validate(0)
        record(baseline)
        best = baseline["recon"]
        save("best.pt", 0)
        print(f"Initial validation recon={best:.6f}, actor KL={baseline['fb_kl']:.6f}", flush=True)
        progress = tqdm(range(1, steps+1), desc=args.mode, unit="step")
        model.train()
        for step in progress:
            batch = first_batch if step == 1 else reencode_batch(next(iterator), fb, str(device), args.fb_batch_size)
            optimizer.zero_grad(set_to_none=True)
            if adversary:
                adversary.begin(step)
            with autocast():
                loss, stats = base._compute_phase1_loss(model, batch, train_cfg, str(device),
                    **weights(step-1), apply_augment=bool(train_cfg.aug_enabled), mask_latent_losses=True,
                    motion_objective=motion_objective)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at step {step}")
            scaler.scale(loss + stats.get("discriminator", 0.)).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.grad_clip_norm or float("inf")),
                                          error_if_nonfinite=True)
            if adversary:
                stats["discriminator_grad_norm"] = adversary.step(scaler)
                stats = {key: value.detach() if torch.is_tensor(value) else value for key, value in stats.items()}
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if step == 1 or step % train_cfg.train_log_every == 0:
                row = dict(step=step, type="train", **{key: float(value) for key, value in stats.items()},
                    lr_vae=optimizer.param_groups[0]["lr"], lr_text=optimizer.param_groups[1]["lr"])
                record(row)
                progress.set_postfix(recon=f"{row['recon']:.4f}", actor_kl=f"{row['fb_kl']:.4f}")
            if step % train_cfg.val_every == 0 or step == steps:
                row = validate(step)
                record(row)
                tqdm.write(f"Validation step {step}: recon={row['recon']:.6f}, actor KL={row['fb_kl']:.6f}")
                if row["recon"] < best:
                    best = row["recon"]
                    save("best.pt", step)
            if not args.best_only and step % train_cfg.ckpt_every == 0:
                save(f"ckpt_step_{step:09d}.pt", step)
        if not args.best_only:
            save("last.pt", steps)
    if reference_collator:
        reference_collator.close()
    if v2_val is not None:
        v2_train.close()
        v2_val.close()
    checkpoints = str(output / "best.pt")
    if not args.best_only:
        checkpoints += f" and {output / 'last.pt'}"
    print(f"Saved {checkpoints}; best validation recon={best:.6f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("scratch", "finetune"), required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dataset", type=Path)
    inputs.add_argument("--cache-manifest", type=Path)
    parser.add_argument("--v2-dataset", type=Path, help="Mix DATASET_V2 with a Bones --cache-manifest")
    parser.add_argument("--v2-fraction", type=float, default=.5)
    parser.add_argument("--v2-val-ratio", type=float, default=.1)
    parser.add_argument("--v2-split-seed", type=int, default=42)
    parser.add_argument("--fb-source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--best-only", action="store_true", help="Save best.pt as the only model checkpoint")
    parser.add_argument("--init-checkpoint", type=Path, help="Old semantic/VAE checkpoint, finetune only")
    parser.add_argument("--vae-config", type=Path, default=os.environ.get("VAE_MODEL_CFG_JSON") or None)
    parser.add_argument("--train-config", type=Path, default=os.environ.get("VAE_SEM_TRAIN_CFG_JSON") or None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, help="Optimizer updates; default ceil(train_config.train_steps/batch_size)")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-seq-length", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--text-learning-rate", type=float)
    parser.add_argument("--fb-batch-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=.1)
    parser.add_argument("--all-sources", action="store_true",
                        help="Use every source in both splits of a standalone --dataset")
    parser.add_argument("--reference-model", type=Path)
    parser.add_argument("--reference-max-samples", type=int, default=8)
    add_discriminator_args(parser)
    args = parser.parse_args(argv)
    validate_discriminator_args(parser, args)
    if args.reference_max_samples < 1:
        parser.error("--reference-max-samples must be positive")
    if args.reference_model and not (args.adversarial_weight or args.feature_matching_weight):
        parser.error("Enable adversarial or feature matching loss with --reference-model")
    if args.mode == "finetune" and (not args.init_checkpoint or not args.vae_config):
        parser.error("finetune requires --init-checkpoint and the saved --vae-config")
    if args.mode == "scratch" and args.init_checkpoint:
        parser.error("--init-checkpoint is only for finetune")
    if args.fb_batch_size < 1 or not 0 < args.val_ratio < 1:
        parser.error("--fb-batch-size must be positive and 0 < --val-ratio < 1")
    if args.cache_manifest is not None and args.all_sources:
        parser.error("Manifest training uses the declared split without an AMASS filter")
    if args.v2_dataset is not None:
        if args.cache_manifest is None:
            parser.error("--v2-dataset requires --cache-manifest. For standalone HDF5 use --dataset")
        if not (0 < args.v2_fraction < 1 and 0 < args.v2_val_ratio < 1 and 0 <= args.v2_split_seed < 2**32):
            parser.error("V2 fractions must be in (0, 1) and the split seed must be in [0, 2**32)")
    run(args)


if __name__ == "__main__":
    main()
