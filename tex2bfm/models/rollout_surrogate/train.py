"""Learn z + initial state -> R from recorded FB executions."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from tex2bfm.physics.reference import RunningReferenceStats
from tex2bfm.models.motion_discriminator import AdversarialTraining, add_discriminator_args, validate_discriminator_args
from tex2bfm.artifacts import file_sha256
from tex2bfm.models.rollout_surrogate.model import RolloutReferenceModel, masked_mean
from tex2bfm.models.rollout_surrogate.data import ReferenceCollator


class RolloutDataset(Dataset):
    def __init__(self, directory, *, allow_partial=False):
        self.directory = directory
        self.manifest_path = directory / "run_config.json"
        self.config = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.config.get("format") != "generator_rollout_latents_v1" or self.config.get("split") != "train":
            raise ValueError("Expected a train replay collection from refine_rollouts or collect_rollouts")
        manifest_tasks = self.config["tasks"]
        if len(manifest_tasks) < 2 or len(set(manifest_tasks)) != len(manifest_tasks):
            raise ValueError("Collect at least two distinct train clips before training the reference model")
        completed = {path.name for path in directory.glob("*.npz") if path.is_file()}
        self.samples = []
        for i, name in enumerate(manifest_tasks):
            path = directory / f"{i:06d}.npz"
            if path.name in completed:
                self.samples.append((path, name))
            elif not allow_partial:
                raise ValueError(f"Missing rollout for {name}. Finish the collection or pass --allow-partial.")
        if len(self.samples) < 2:
            raise ValueError("At least two completed rollouts are required for training and validation")
        self.tasks = [name for _, name in self.samples]
        self.source_groups = None
        if groups := self.config.get("source_groups"):
            by_task = dict(zip(manifest_tasks, groups, strict=True))
            self.source_groups = [by_task[name] for name in self.tasks]

    def __len__(self):
        return len(self.tasks)

    def __getitem__(self, index):
        path, name = self.samples[index]
        with np.load(path, allow_pickle=False) as saved:
            row = json.loads(saved["metrics"].item())
            if row["task_name"] != name:
                raise ValueError(f"Rollout {path.name} does not match the collection manifest")
            clips = [(saved["z_base"], saved["qpos_base"], saved["qvel_base"])]
            if row["accepted"] or row.get("has_pair", False):
                clips.append((saved["z"], saved["qpos"], saved["qvel"]))
        for z, qpos, qvel in clips:
            if (z.ndim != 2 or len(z) != row["horizon"] or not len(qpos)
                    or len(qpos) > len(z) + 1 or len(qvel) != len(qpos)):
                raise ValueError(f"Invalid transition alignment in {row['task_name']}")
        return clips


def split_rollouts(dataset, val_ratio, seed):
    rng = np.random.default_rng(seed)
    if dataset.source_groups is None:
        ids = rng.permutation(len(dataset))
        n_val = max(1, int(len(ids) * val_ratio))
        return ids[n_val:].tolist(), ids[:n_val].tolist()
    groups = sorted(set(dataset.source_groups))
    if len(groups) < 2:
        raise ValueError("Replay must include at least two original motions for a grouped split")
    n_val = max(1, int(len(groups) * val_ratio))
    val_groups = set(rng.choice(groups, n_val, replace=False))
    train = [i for i, group in enumerate(dataset.source_groups) if group not in val_groups]
    val = [i for i, group in enumerate(dataset.source_groups) if group in val_groups]
    return train, val


def run(args):
    from tqdm.auto import tqdm

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    output = args.output_root.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    dataset = RolloutDataset(args.rollout_dir.resolve(), allow_partial=args.allow_partial)
    planned = len(dataset.config["tasks"])
    print(f"Using {len(dataset)}/{planned} completed source clips", flush=True)
    train_indices, val_indices = split_rollouts(dataset, args.val_ratio, args.seed)
    train = Subset(dataset, train_indices)
    val = Subset(dataset, val_indices)
    fps = float(dataset.config["fps"])
    probe = ReferenceCollator(fps)
    schema = probe.builder.schema
    probe.builder.environment.close()
    collator = ReferenceCollator(fps)
    options = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                   pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
                   collate_fn=collator.rollout_batch)
    train_loader = DataLoader(train, shuffle=True, **options)
    val_loader = DataLoader(val, shuffle=False, **options)

    r_stats = RunningReferenceStats(schema.r_gen_dim)
    state_stats = RunningReferenceStats(schema.nq + schema.nv)
    has_incomplete = False
    for batch in tqdm(train_loader, desc="Reference statistics", unit="batch"):
        r_stats.update(batch["reference"].numpy(), batch["frame_mask"].numpy())
        state_stats.update(batch["initial_state"].numpy())
        has_incomplete |= bool((batch["command_mask"] & ~batch["frame_mask"]).any())
    if not r_stats.count:
        raise ValueError("No executed frames in the training split")

    model_config = dict(z_dim=dataset[0][0][0].shape[-1], width=args.width, depth=args.depth)
    if args.attention_layers:
        model_config.update(attention_layers=args.attention_layers, attention_heads=args.attention_heads)
    model = RolloutReferenceModel(schema, fps, **model_config).to(device)
    print(f"Reference model: {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{args.depth} convolution blocks, {args.attention_layers} attention layers", flush=True)
    # A floor keeps constant features, such as unused joints, well scaled.
    for stats, mean, std in ((r_stats, model.reference_mean, model.reference_std),
                             (state_stats, model.state_mean, model.state_std)):
        mean.copy_(torch.as_tensor(stats.mean))
        std.copy_(torch.as_tensor(np.maximum(np.sqrt(stats.m2 / stats.count), 0.05)))

    adversary = AdversarialTraining.create(args, schema, model.reference_mean, model.reference_std)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": "rollout_reference_v1", "model_config": model_config,
        "schema": schema.to_dict(), "fps": fps, "has_incomplete": has_incomplete,
        "collection": str(dataset.directory), "collection_sha256": file_sha256(dataset.manifest_path),
        "fb_sha256": dataset.config["fb_sha256"], "fb_config_sha256": dataset.config["fb_config_sha256"],
        "vae_sha256": dataset.config["vae_sha256"], "vae_config_sha256": dataset.config["vae_config_sha256"],
        "dataset": dataset.config["dataset"], "seed": args.seed,
        "train_clips": len(train), "validation_clips": len(val),
        "validation_tasks": [dataset.tasks[i] for i in val.indices],
    }
    if adversary:
        metadata["motion_discriminator"] = adversary.config
    if dataset.source_groups is None:
        metadata.update(split_seed=dataset.config["split_seed"], val_ratio=dataset.config["val_ratio"])
    else:
        metadata.update(split_source="replay_source_groups", split_seed=args.seed, val_ratio=args.val_ratio)
    if len(dataset) < planned:
        metadata["collection_snapshot"] = {
            "planned_clips": planned,
            "completed_indices": [int(path.stem) for path, _ in dataset.samples],
        }
    (output / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    best = math.inf
    with (output / "metrics.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            for training, loader in ((True, train_loader), (False, val_loader)):
                model.train(training)
                totals, count = {}, 0
                pair_error = pair_without_z = pair_elements = 0
                phase = "train" if training else "val"
                with torch.set_grad_enabled(training):
                    for index, raw in enumerate(tqdm(loader, desc=f"{epoch}/{args.epochs} {phase}", unit="batch"), 1):
                        batch = {key: value.to(device, non_blocking=True) for key, value in raw.items()}
                        commands, frames = batch["command_mask"], batch["frame_mask"]
                        prediction, completion = model(batch["z"], batch["initial_state"], commands)
                        losses = model.motion_losses(prediction, batch["reference"], frames)
                        completion_loss = masked_mean(F.binary_cross_entropy_with_logits(
                            completion, frames.float(), reduction="none",
                        ), commands)
                        loss = losses["reference_loss"] + 0.1 * completion_loss
                        if not torch.isfinite(loss):
                            raise RuntimeError(f"Non-finite {phase} loss")
                        if training:
                            optimizer.zero_grad(set_to_none=True)
                            if adversary:
                                adversary.begin((epoch - 1) * len(loader) + index)
                                extra, metrics = adversary.loss(prediction, batch["reference"], frames)
                                loss = loss + extra
                                losses.update(metrics)
                            (loss + losses.get("discriminator", 0.)).backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                            if adversary:
                                losses["discriminator_grad_norm"] = adversary.step()
                            optimizer.step()
                        elif len(batch["pairs"]):
                            a, b = batch["pairs"].unbind(dim=1)
                            shared = frames[a] & frames[b]
                            target_delta = ((batch["reference"][b] - batch["reference"][a])
                                            / model.reference_std)[shared]
                            predicted_delta = ((prediction[b] - prediction[a]) / model.reference_std)[shared]
                            pair_error += (predicted_delta - target_delta).abs().sum().item()
                            pair_without_z += target_delta.abs().sum().item()
                            pair_elements += target_delta.numel()
                        size = len(prediction)
                        for key, value in dict(loss=loss, completion_loss=completion_loss, **losses).items():
                            totals[key] = totals.get(key, 0) + value.detach().item() * size
                        count += size
                row = dict(epoch=epoch, phase=phase, **{key: value / count for key, value in totals.items()})
                if pair_elements:
                    row.update(pair_delta_mae=pair_error / pair_elements,
                               pair_delta_zero_mae=pair_without_z / pair_elements)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)
                if not training:
                    payload = {**metadata, "epoch": epoch, "model_state": model.state_dict(), "validation": row}
                    if adversary:
                        payload.update(adversary.checkpoint())
                    names = ("last.pt", "best.pt") if row["loss"] < best else ("last.pt",)
                    best = min(best, row["loss"])
                    for name in names:
                        temporary = output / (name + ".tmp")
                        torch.save(payload, temporary)
                        temporary.replace(output / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true",
                        help="Train on complete rollout files present at startup")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16, help="Number of source clips per batch")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--attention-layers", type=int, default=0,
                        help="Causal Transformer layers after the temporal convolutions")
    parser.add_argument("--attention-heads", type=int, default=4, help="Attention heads per Transformer layer")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Hold out whole clips within the rollout collection")
    parser.add_argument("--seed", type=int, default=42)
    add_discriminator_args(parser, direct=True)
    args = parser.parse_args(argv)
    validate_discriminator_args(parser, args)
    if (min(args.epochs, args.batch_size, args.width, args.depth) < 1 or args.num_workers < 0
            or not 0 < args.val_ratio < 1 or not math.isfinite(args.learning_rate)
            or args.learning_rate <= 0 or args.seed < 0):
        parser.error("Invalid training settings")
    if args.attention_layers < 0 or args.attention_heads < 1:
        parser.error("Attention layers must be nonnegative and attention heads must be positive")
    if args.attention_layers and args.width % args.attention_heads:
        parser.error("--attention-heads must divide --width")
    run(args)


if __name__ == "__main__":
    main()
