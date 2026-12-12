"""Train W05 on manifest shards or a monolithic HDF5 dataset."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, fields
from functools import partial
import json
import math
from pathlib import Path
import random

import numpy as np

from tex2bfm.data.transitions import collate_online, reencode_batch


def resolve_steps(steps, batch_size):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if steps is None:
        steps = math.ceil(80_000_000 / batch_size)
    if steps < 1:
        raise ValueError("steps must be positive")
    return steps


def split_indices(records, val_ratio, seed):
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1")
    perm = np.random.RandomState(seed).permutation(len(records))
    n_val = max(1, int(len(records) * val_ratio))
    train = perm[n_val:]
    val = np.array([i for i in perm[:n_val]
        if np.asarray(records[i].get("is_amass", False)).reshape(-1)[0] == True], dtype=np.int64)
    if not len(train) or not len(val):
        raise ValueError("Need non-empty training and AMASS validation subsets")
    return train, val


def generator_state(agent):
    """Canonical keys only: exclude frozen models and duplicate ModuleDict aliases."""
    return {key: value for key, value in agent.state_dict().items()
        if key.startswith(("generator_model.", "text_adapter.")) or key in ("null_ctxt", "null_vtxt")}


def extract_generator_weights(source, target, *, allow_new_phase=False):
    canonical = set()
    for name in source:
        key = name.removeprefix("module.").removeprefix("train_modules.")
        if key.startswith(("generator_model.", "text_adapter.")) or key in ("null_ctxt", "null_vtxt"):
            canonical.add(key)
    unexpected = canonical - set(target)
    if unexpected:
        raise ValueError(f"Generator checkpoint has unexpected trainable keys: {sorted(unexpected)[:10]}; "
                         "use the matching generator config")
    allow_new_phase = allow_new_phase and not any(key.startswith("generator_model.phase_") for key in canonical)
    result = {}
    for key, value in target.items():
        candidates = (key, "train_modules."+key, "module."+key, "module.train_modules."+key)
        found = next((name for name in candidates if name in source), None)
        if found is None:
            if allow_new_phase and key.startswith("generator_model.phase_"):
                continue
            raise ValueError(f"Generator checkpoint missing {key}; use the matching generator config")
        if source[found].shape != value.shape:
            raise ValueError(f"Generator shape mismatch for {key}: {source[found].shape} vs {value.shape}; "
                             "check the generator architecture and new VAE latent_dim")
        result[key] = source[found]
    return result


def reset_ema(agent):
    if agent.ema is not None:
        agent.ema.shadow = {}
        agent.ema.backup = {}
        agent.ema._init_from(agent.train_modules)


def load_generator_weights(agent, checkpoint, *, use_ema=False, allow_new_phase=False, expected_stack=None):
    """Restore generator parameters without replacing the chosen FB or VAE."""
    import torch

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if expected_stack:
        metadata = payload.get("run_config", {})
        for key, actual in expected_stack.items():
            if metadata.get(key) and metadata[key] != actual:
                raise ValueError(f"{key} differs from the FB/VAE stack of the initial checkpoint")
    state = extract_generator_weights(
        payload.get("model_state", payload.get("state_dict", payload)), generator_state(agent),
        allow_new_phase=allow_new_phase,
    )
    weights = "saved_ema" if payload.get("evaluated_ema", False) else "saved"
    ema = payload.get("ema_state")
    if use_ema and ema is not None and weights == "saved":
        expected = {key for key, _ in agent.named_parameters()
                    if key in state and key.startswith(("generator_model.", "text_adapter."))}
        if set(ema) != expected:
            raise ValueError("EMA parameter keys differ from generator/text adapter")
        for key, value in ema.items():
            if value.shape != state[key].shape:
                raise ValueError(f"EMA shape mismatch: {key}")
            state[key] = value
        weights = "ema_state"
    agent.load_state_dict(state, strict=False)  # extract_generator_weights validates every generator key.
    return weights


def build_agent(fb_config, generator_config, fb, device):
    import torch
    from tex2bfm.models.w05.model import GeneratorFBcprModelVAE
    from tex2bfm.models.vae.checkpoint import load_vae

    class OnlineGenerator(GeneratorFBcprModelVAE):
        def _load_vae_checkpoint(self, path):
            # The base constructor calls this hook. Avoid its permissive VAE loader.
            self.vae, _ = load_vae(path, self.generator_cfg.vae_config_path, "cpu")

        def update(self, *args, current_obs=None, **kwargs):
            self._current_obs = current_obs
            try:
                return super().update(*args, **kwargs)
            finally:
                self._current_obs = None

        def _policy_loss(self, z_pred, z_gt, z_mask):
            if self.lambda_policy <= 0:
                return z_pred.new_tensor(0.)
            if self._current_obs is None:
                raise ValueError("Policy loss requires current observations")
            with torch.autocast(device_type=z_pred.device.type, enabled=False):
                obs = self._normalize(self._current_obs[:, :z_pred.shape[1]][z_mask].float())
                pred = self._actor(obs, self.project_z(z_pred[z_mask].float()), std=0.).mean
                with torch.no_grad():
                    target = self._actor(obs, self.project_z(z_gt[z_mask].float()), std=0.).mean
                return (pred-target).pow(2).mean()

    config = {**fb_config, "device": "cpu", "generator": generator_config}
    agent = OnlineGenerator(**config)
    if list(fb.named_parameters(recurse=False)) or list(fb.named_buffers(recurse=False)):
        raise ValueError("Unsupported FB with root tensors; extend module sharing before training")
    # Share the strictly loaded NEW FB modules. No full old checkpoint is loaded.
    for name, child in fb.named_children():
        setattr(agent, name, child)
    agent.requires_grad_(False)
    agent.generator_model.requires_grad_(True)
    if agent.text_adapter is not None:
        agent.text_adapter.requires_grad_(True)
    agent.null_vtxt.requires_grad_(True)
    agent.null_ctxt.requires_grad_(True)
    agent = agent.to(device)
    agent.cfg.device = fb.cfg.device = str(device)
    agent.train()
    reset_ema(agent)
    return agent


def batch_loss(agent, batch, *, reference_model=None, reference_weight=0.0,
               reference_max_samples=8, penalize_incomplete=False, phase_teacher_prob=0.0,
               reference_yaw_weight=0.0):
    options = {}
    reference_metrics = {}
    if "phase_target" in batch:
        options.update(phase_target=batch["phase_target"], phase_weight=batch["phase_weight"],
                       phase_teacher_prob=phase_teacher_prob)
    if reference_model is not None and reference_weight > 0:
        device = batch["mask"].device
        options["reference_objective"] = partial(
            reference_model.generator_loss,
            reference=batch["reference"].to(device, non_blocking=True),
            reference_mask=batch["reference_mask"].to(device, non_blocking=True),
            initial_state=batch["initial_state"].to(device, non_blocking=True),
            time_min=0.3, time_max=0.9, max_samples=reference_max_samples,
            penalize_incomplete=penalize_incomplete, yaw_weight=reference_yaw_weight, metrics=reference_metrics,
        )
        options["reference_weight"] = reference_weight
    loss = agent.update(vtxt_input=batch["vtxt"], ctxt_input=batch["ctxt_qwen"],
        ctxt_mask=batch["ctxt_mask"], z_seq_gt=batch["fb_traj_embedding"],
        x_mask=batch["mask"], current_obs=batch["observation"], loss="mse", **options)
    if reference_metrics:
        agent.latest_metrics.update(reference_metrics)
    return loss


def read_config(instance, path):
    if path is not None:
        payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Config JSON must contain an object")
        unknown = set(payload) - {field.name for field in fields(instance)}
        if unknown:
            raise ValueError(f"Unknown {type(instance).__name__} fields: {sorted(unknown)}")
        for key, value in payload.items():
            setattr(instance, key, value)
    return instance


def run(args, *, text_encoder=None):
    import torch
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm
    from tex2bfm.models.w05.config import GeneratorAdapterConfig, GeneratorTrainConfig
    from tex2bfm.physics.controller import load_fb
    from tex2bfm.artifacts import file_sha256

    device = torch.device(args.device)
    manifest = getattr(args, "cache_manifest", None)
    source = (manifest or args.dataset).expanduser().resolve()
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    output = args.output_root.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is not empty; select a new run directory")
    model_cfg = read_config(GeneratorAdapterConfig(), args.generator_config)
    train_cfg = read_config(GeneratorTrainConfig(), args.train_config)
    if not math.isfinite(model_cfg.phase_loss_weight) or model_cfg.phase_loss_weight < 0:
        raise ValueError("phase_loss_weight must be finite and nonnegative")
    phase_training = model_cfg.phase_loss_weight > 0
    if text_encoder is not None:
        if manifest is None or args.mode != "scratch" or phase_training or model_cfg.use_text_adapter:
            raise ValueError("Online text encoding requires manifest scratch training with phase_loss_weight=0 and use_text_adapter=false")
        model_cfg.vtxt_dim = text_encoder.global_dim
    if phase_training and (manifest is None or model_cfg.use_text_adapter):
        raise ValueError("Phase training requires a prepared manifest and the raw Qwen path")
    if phase_training and not 0 < train_cfg.phase_learning_rate < float("inf"):
        raise ValueError("phase_learning_rate must be positive and finite")
    for key in ("batch_size", "learning_rate", "max_seq_length"):
        if getattr(args, key) is not None:
            setattr(train_cfg, key, getattr(args, key))
    if args.steps is not None:
        steps_source = "--steps"
    elif train_cfg.train_steps is not None:
        args.steps = train_cfg.train_steps
        steps_source = "training JSON train_steps"
    else:
        steps_source = "legacy budget of 80,000,000 samples"
    args.steps = resolve_steps(args.steps, train_cfg.batch_size)
    teacher_steps = args.phase_teacher_steps if args.phase_teacher_steps is not None else args.steps * 0.2
    teacher_ramp = args.phase_teacher_ramp_steps if args.phase_teacher_ramp_steps is not None else args.steps * 0.2
    if min(train_cfg.batch_size, train_cfg.max_seq_length, args.steps, args.val_every,
           args.ckpt_every, args.log_every, args.fb_batch_size) < 1 or args.num_workers < 0:
        raise ValueError("Batch/sequence/steps/intervals must be positive; workers nonnegative")
    if train_cfg.learning_rate <= 0 or not math.isfinite(train_cfg.learning_rate):
        raise ValueError("learning_rate must be finite and positive")
    if model_cfg.compile:
        raise ValueError("Use compile=false for canonical generator checkpoint keys")
    if (model_cfg.num_layers < 3 or model_cfg.num_layers % 3 or model_cfg.nhead < 1
            or model_cfg.feat_dim % model_cfg.nhead):
        raise ValueError("HY-Motion requires num_layers divisible by 3 and feat_dim divisible by nhead")
    if not model_cfg.freeze_vae_encoder or not model_cfg.freeze_vae_decoder:
        raise ValueError("This trainer requires freeze_vae_encoder/decoder=true")
    # Command-line NEW VAE always overrides any old paths in the architecture JSON.
    model_cfg.vae_checkpoint_path = str(args.vae_checkpoint.expanduser().resolve())
    model_cfg.vae_config_path = str(args.vae_config.expanduser().resolve())
    model_cfg.backbone_checkpoint_path = ""
    vae_cfg = json.loads(args.vae_config.expanduser().read_text(encoding="utf-8"))
    if vae_cfg.get("stride_t", 2) != 2 or vae_cfg.get("down_t", 3) < 0:
        raise ValueError("The VAE requires stride_t=2 and down_t>=0")
    compression = 2 ** int(vae_cfg.get("down_t", 3))
    fb_path = args.fb_source.expanduser().resolve()
    fb_config = json.loads((fb_path / "config.json").read_text(encoding="utf-8"))
    fb = load_fb(fb_path, "cpu")
    if vae_cfg["input_width"] != fb.cfg.archi.z_dim:
        raise ValueError("New VAE input_width differs from the new FB z_dim")

    keys = ["observation", "ctxt_qwen", "vtxt", "mask_qwen", "is_amass", "group", "text"]
    collate = collate_online
    reference_options, reference_metadata = {}, None
    if args.reference_model:
        from tex2bfm.models.rollout_surrogate.model import RolloutReferenceModel
        from tex2bfm.models.rollout_surrogate.data import ReferenceCollator

        if args.reference_warmup_steps >= args.steps or not model_cfg.lambda_flow > 0:
            raise ValueError("R loss requires positive lambda_flow and updates after its warmup")
        model_path = args.reference_model.expanduser().resolve()
        reference_checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        expected = {
            "format": "rollout_reference_v1", "fps": args.rollout_fps,
            "fb_sha256": file_sha256(fb_path / "model.safetensors"),
            "fb_config_sha256": file_sha256(fb_path / "config.json"),
            "vae_sha256": file_sha256(args.vae_checkpoint.expanduser()),
            "vae_config_sha256": file_sha256(args.vae_config.expanduser()),
        }
        # A manifest uses its own split. The surrogate contract still requires
        # the same FB, VAE and HumEnv representation as its training rollouts.
        if manifest is None:
            expected.update(dataset=str(source), split_seed=args.split_seed, val_ratio=args.val_ratio)
        for key, value in expected.items():
            if reference_checkpoint.get(key) != value:
                raise ValueError(f"Reference model differs from the generator run in {key}")
        probe = ReferenceCollator(args.rollout_fps)
        schema = probe.builder.schema
        probe.builder.environment.close()
        architecture = reference_checkpoint["model_config"]
        if reference_checkpoint["schema"] != schema.to_dict() or architecture["z_dim"] != fb.cfg.archi.z_dim:
            raise ValueError("Reference model uses a different HumEnv schema or FB latent width")
        # A frozen reference checkpoint must not change the generator's seeded initialization.
        with torch.random.fork_rng(devices=[]):
            model = RolloutReferenceModel(schema, args.rollout_fps, **architecture)
        model.load_state_dict(reference_checkpoint["model_state"], strict=True)
        model = model.to(device).eval().requires_grad_(False)
        reference_options = dict(reference_model=model, reference_max_samples=args.reference_max_samples,
                                 reference_yaw_weight=args.reference_yaw_weight,
                                 penalize_incomplete=reference_checkpoint["has_incomplete"])
        reference_metadata = {
            "checkpoint": str(model_path), "sha256": file_sha256(model_path),
            "weight": args.reference_loss_weight, "yaw_weight": args.reference_yaw_weight,
            "warmup_steps": args.reference_warmup_steps,
            "ramp_steps": args.reference_ramp_steps, "max_samples": args.reference_max_samples,
            "flow_time_range": [0.3, 0.9], "validation": reference_checkpoint["validation"],
        }
        if manifest is not None:
            reference_metadata["source_dataset"] = reference_checkpoint["dataset"]
        del reference_checkpoint
        keys.extend(("qpos", "qvel"))
        collate = ReferenceCollator(args.rollout_fps).generator_batch
    val_rollout_limit = args.rollout_val_limit
    if val_rollout_limit is None:
        val_rollout_limit = 8 if args.rollout_targets or reference_options else 0
    val_rollout_steps = args.rollout_max_steps or 240
    text_options = {"include_text_features": False} if text_encoder is not None else {}
    kwargs = dict(num_workers=args.num_workers,
        pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
                  collate_fn=partial(collate, max_len=train_cfg.max_seq_length, compression=compression, **text_options))
    if manifest is not None:
        from tex2bfm.data.shards import GroupLengthBatchSampler
        from tex2bfm.data.generator import open_generator_datasets

        manifest_sha256 = file_sha256(source)
        max_frames = max(train_cfg.max_seq_length, val_rollout_steps if val_rollout_limit else 0) + 1
        training, validation, physical_shards = open_generator_datasets(
            source, max_frames, load_phases=phase_training, **text_options,
        )
        if file_sha256(source) != manifest_sha256:
            raise ValueError("Cache manifest changed while being indexed; retry with a stable manifest")
        reference_train_count = sum(r.shard in physical_shards for r in training.records)
        rollout_val_indices = [i for i, r in enumerate(validation.records)
                               if r.shard in physical_shards][:val_rollout_limit]
        if val_rollout_limit and any(r.phases for r in validation.records):
            rollout_val_indices = sorted(
                (i for i, r in enumerate(validation.records)
                 if r.shard in physical_shards and r.z_length <= val_rollout_steps),
                key=lambda i: not validation.records[i].phases,
            )[:val_rollout_limit]
        rollout_val_names = [validation.records[i].record_id for i in rollout_val_indices]
        data_metadata = dict(cache_manifest_sha256=manifest_sha256, split_source="manifest",
                             train_filter="manifest:train", val_filter="manifest:val",
                             train_tasks=[r.record_id for r in training.records],
                             validation_tasks=[r.record_id for r in validation.records])
        blends = np.array([bool(record.phases) for record in training.records])
        sampling_weights = None
        if blends.any() or phase_training:
            if not blends.any() or blends.all() or not any(record.phases for record in validation.records):
                raise ValueError("Prepared manifest must include training events and blends and validation blends")
            sampling_weights = np.where(blends, 1 / blends.sum(), 1 / (~blends).sum())
            data_metadata.update(train_blends=int(blends.sum()), blend_sampling_fraction=0.5)
        sampler = GroupLengthBatchSampler(training, batch_size=train_cfg.batch_size, seed=args.seed,
                                          epoch_size=args.steps * train_cfg.batch_size,
                                          sampling_weights=sampling_weights)
        loader = DataLoader(training, batch_sampler=sampler, **kwargs)
        train_label, val_label = "manifest train", "manifest validation"
    else:
        from tex2bfm.data.hdf5_sampling import FixedSubsetMotionDataset, TrainMotionDataset
        from tex2bfm.data.hdf5 import TextMotionBuffer

        buffer = TextMotionBuffer(files=str(args.dataset.expanduser()), keys=keys)
        train_indices, val_indices = split_indices(buffer.storage, args.val_ratio, args.split_seed)
        names = [str(record["task_name"]) for record in buffer.storage]
        if len(set(names)) != len(names):
            raise ValueError("Dataset task_name values must be unique")
        for i in np.concatenate([train_indices, val_indices]):
            for key in ("observation", "ctxt_qwen", "vtxt"):
                if key not in buffer.storage[i]:
                    raise ValueError(f"Missing {key} in {names[i]}")
        physical_indices = None
        if reference_options:
            physical_indices = {i for i, record in enumerate(buffer.storage) if "qpos" in record and "qvel" in record}
        reference_train_count = len(set(train_indices) & physical_indices) if reference_options else 0
        rollout_val_indices = [i for i in val_indices if physical_indices is None or i in physical_indices][:val_rollout_limit]
        rollout_val_names = [names[i] for i in rollout_val_indices]
        data_metadata = dict(split_seed=args.split_seed, val_ratio=args.val_ratio, train_filter="all",
                             val_filter="is_amass=True", train_tasks=[names[i] for i in train_indices],
                             validation_tasks=[names[i] for i in val_indices])
        training = TrainMotionDataset(buffer, train_indices, epoch_len=args.steps * train_cfg.batch_size,
            group_key="group", alpha=-.3, use_priorities_within=False, min_group_size=1, verbose=False)
        validation = FixedSubsetMotionDataset(buffer, val_indices)
        loader = DataLoader(training, batch_size=train_cfg.batch_size, **kwargs)
        train_label, val_label = "ALL train", "AMASS validation"
    if reference_options:
        if not reference_train_count:
            raise ValueError("R loss requires training records with qpos and qvel")
        print(f"Reference targets available for {reference_train_count}/{len(data_metadata['train_tasks'])} train clips",
              flush=True)
    if val_rollout_limit and not rollout_val_indices:
        raise ValueError("No validation records with qpos and qvel for rollout validation")
    val_loader = DataLoader(validation, batch_size=train_cfg.batch_size, **kwargs)

    def encode_text(raw):
        if text_encoder is not None:
            raw.update(text_encoder(raw.pop("text")))
        return raw

    iterator = iter(loader)
    first_raw = encode_text(next(iterator))
    ctxt_dim = model_cfg.raw_ctxt_dim if model_cfg.use_text_adapter else model_cfg.ctxt_dim
    vtxt_dim = model_cfg.raw_vtxt_dim if model_cfg.use_text_adapter else model_cfg.vtxt_dim
    if first_raw["ctxt_qwen"].shape[-1] != ctxt_dim or first_raw["vtxt"].shape[-1] != vtxt_dim:
        raise ValueError("Dataset text dimensions differ from the supplied generator config")
    agent = build_agent(fb_config, model_cfg, fb, str(device))
    rollout_targets = []
    rollout_config = None
    rollout_rng = np.random.default_rng(args.seed)
    if args.rollout_targets:
        directory = args.rollout_targets.expanduser().resolve()
        rollout_config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
        expected = {
            "format": "generator_rollout_latents_v1", "split": "train", "split_seed": args.split_seed,
            "val_ratio": args.val_ratio, "dataset": str(args.dataset.expanduser().resolve()),
            "generator_sha256": file_sha256(args.init_checkpoint.expanduser()),
            "fb_sha256": file_sha256(fb_path / "model.safetensors"),
            "fb_config_sha256": file_sha256(fb_path / "config.json"),
            "vae_sha256": file_sha256(args.vae_checkpoint.expanduser()),
            "vae_config_sha256": file_sha256(args.vae_config.expanduser()),
        }
        for key, value in expected.items():
            if rollout_config.get(key) != value:
                raise ValueError(f"Rollout targets differ from this run in {key}")
        for key in ("z_scale", "guidance_scale", "inference_steps", "inference_solver"):
            if rollout_config["generator_config"][key] != getattr(model_cfg, key):
                raise ValueError(f"Rollout targets differ from this generator in {key}")
        index_by_name = {names[i]: int(i) for i in train_indices}
        for i, name in enumerate(rollout_config["tasks"]):
            index = index_by_name.get(name)
            if index is None:
                raise ValueError(f"Rollout target is outside this training split: {name}")
            with np.load(directory / f"{i:06d}.npz", allow_pickle=False) as sample:
                row = json.loads(sample["metrics"].item())
                if row["task_name"] != name:
                    raise ValueError(f"Rollout file {i:06d} does not match {name}")
                if not row["accepted"]:
                    continue
                horizon = row["horizon"]
                target = sample["m_target"]
                if (not 1 <= horizon < len(buffer.storage[index]["observation"])
                        or target.shape != (math.ceil(horizon / compression), agent.m_dim)
                        or not np.isfinite(target).all()
                        or not row["selected"]["rollout_loss"] < row["baseline"]["rollout_loss"]
                        or row["selected"]["coverage"] < row["baseline"]["coverage"]
                        or row["selected"]["numerical_failure"]):
                    raise ValueError(f"Invalid accepted rollout target for {name}")
                rollout_targets.append((index, torch.as_tensor(target, dtype=torch.float32)))
        if not rollout_targets:
            raise ValueError("No improved rollout targets were accepted. Review the collection summary.")
        val_rollout_steps = args.rollout_max_steps or rollout_config["search"]["max_steps"]
        if not model_cfg.lambda_flow > 0:
            raise ValueError("Rollout targets require positive lambda_flow")
        print(f"Loaded {len(rollout_targets)} verified rollout targets", flush=True)

    stack_hashes = dict(
        fb_sha256=file_sha256(fb_path/"model.safetensors"),
        fb_config_sha256=file_sha256(fb_path/"config.json"),
        vae_sha256=file_sha256(args.vae_checkpoint.expanduser()),
        vae_config_sha256=file_sha256(args.vae_config.expanduser()),
    )
    if args.mode == "finetune":
        use_ema = rollout_config["weights"] == "ema_state" if rollout_config else bool(val_rollout_limit)
        weights = load_generator_weights(
            agent, args.init_checkpoint.expanduser(), use_ema=use_ema, allow_new_phase=phase_training,
            expected_stack=stack_hashes if manifest is not None and sampling_weights is not None else None,
        )
        if rollout_config and rollout_config["weights"] != weights:
            raise ValueError("Initial generator weights differ from those used to collect rollout targets")
        reset_ema(agent)
        print(f"Fine-tuning from {weights} generator weights with fresh optimizer/EMA", flush=True)

    rollout_evaluator, rollout_validation = None, []
    parameters = [parameter for parameter in agent.parameters() if parameter.requires_grad]
    parameter_groups = parameters
    if phase_training:
        phase = [p for name, p in agent.generator_model.named_parameters() if name.startswith("phase_")]
        phase_ids = {id(p) for p in phase}
        parameter_groups = [
            {"params": [p for p in parameters if id(p) not in phase_ids]},
            {"params": phase, "lr": train_cfg.phase_learning_rate},
        ]
    optimizer = torch.optim.AdamW(parameter_groups, lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)
    total = max(1, min(args.steps, int(train_cfg.lr_decay_steps)))
    warmup = max(0, min(int(train_cfg.warmup_steps), total-1))
    def lr_scale(step):
        if step < warmup:
            return train_cfg.warmup_start_factor + (1-train_cfg.warmup_start_factor) * (step+1)/warmup
        progress = min(1., max(0., (step-warmup+1)/max(1, total-warmup)))
        return train_cfg.min_lr_ratio + (1-train_cfg.min_lr_ratio) * .5 * (1+math.cos(math.pi*progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.amp_dtype]
    def autocast():
        return torch.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype != torch.float32 else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    metadata = dict(format="new_fb_generator_v1", mode=args.mode, dataset=str(source),
        fb_source=str(fb_path), vae_checkpoint=model_cfg.vae_checkpoint_path, **stack_hashes,
        generator_config=asdict(model_cfg), train_config=asdict(train_cfg),
        steps=args.steps, steps_source=steps_source, seed=args.seed, val_seed=args.val_seed,
        val_every=args.val_every, ckpt_every=args.ckpt_every,
        save_steps=args.save_steps,
        amp_dtype=args.amp_dtype, best_metric="validation loss, fixed noise/time, EMA if enabled",
        init_checkpoint=str(args.init_checkpoint) if args.init_checkpoint else None,
        context_recipe="goal_inference(observation[1:]); pointwise; no future averaging", **data_metadata)
    if text_encoder is not None:
        metadata["online_text_encoder"] = text_encoder.metadata
    if phase_training:
        metadata["phase_teacher_schedule"] = {"probability": 0.5, "steps": teacher_steps, "ramp_steps": teacher_ramp}
    if reference_metadata:
        metadata["reference_loss"] = reference_metadata
    if rollout_config:
        metadata["rollout_targets"] = {
            "directory": str(directory), "accepted": len(rollout_targets), "every": args.rollout_every,
            "collection": rollout_config,
        }
    if val_rollout_limit:
        metadata["rollout_validation"] = {
            "tasks": rollout_val_names, "max_steps": val_rollout_steps,
            "env_seed": args.rollout_env_seed, "sample_seed_start": args.val_seed, "fps": args.rollout_fps,
            "best_checkpoint": "best_rollout.pt",
        }
        if args.mode == "finetune":
            metadata["rollout_validation"]["initial_weights"] = weights
    output.mkdir(parents=True, exist_ok=True)
    for name, value in (("run_config.json", metadata), ("generator_model_config.json", asdict(model_cfg)),
                        ("generator_train_config.json", asdict(train_cfg)), ("vae_model_config.json", vae_cfg)):
        (output/name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(f"{args.mode}: {len(data_metadata['train_tasks'])} {train_label} / {len(validation)} {val_label}; "
          f"{args.steps} optimizer steps, batch={train_cfg.batch_size}, device={device}", flush=True)
    best, no_improvement = float("inf"), 0
    best_rollout = float("inf")

    def save(name, step, evaluated_ema=False):
        checkpoint = dict(format="new_fb_generator_v1", model_state=generator_state(agent), step=step,
            global_step=int(agent.global_step), optimizer_state=optimizer.state_dict(),
            scheduler_state=scheduler.state_dict(), scaler_state=scaler.state_dict(),
            ema_state={key: value.detach().cpu() for key, value in agent.ema.shadow.items()} if agent.ema else None,
            evaluated_ema=evaluated_ema, best_val_loss=best, run_config=metadata)
        if rollout_evaluator is not None:
            checkpoint["best_rollout_loss"] = best_rollout
        temporary = output/(name+".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(output/name)

    def evaluate(step):
        nonlocal best, best_rollout, no_improvement
        agent.eval()
        agent.ema_store()
        agent.ema_copy_to()
        try:
            totals, count = {}, 0
            # Reuse identical validation noise/t and preserve the training RNG.
            devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                torch.random.default_generator.manual_seed(args.val_seed)
                if device.type == "cuda":
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(args.val_seed)
                for index, raw in enumerate(val_loader):
                    if args.val_max_batches > 0 and index >= args.val_max_batches:
                        break
                    batch = reencode_batch(encode_text(raw), fb, str(device), args.fb_batch_size)
                    with autocast():
                        loss = batch_loss(agent, batch, reference_weight=args.reference_loss_weight,
                                          **reference_options)
                    size = batch["mask"].shape[0]
                    values = dict(agent.latest_metrics, loss=float(loss))
                    for key, value in values.items():
                        totals[key] = totals.get(key, 0.) + float(value)*size
                    count += size
            row = dict(step=step, type="val", **{key: value/count for key, value in totals.items()})
            if not totals or not all(math.isfinite(value) for key, value in row.items() if key not in ("step", "type")):
                raise RuntimeError("Validation produced empty/non-finite metrics")
            if rollout_evaluator is not None:
                scores = []
                with torch.inference_mode():
                    for i, (record, reference) in enumerate(rollout_validation):
                        latent = rollout_evaluator.sample(record, reference[2], args.val_seed + i)
                        score, _ = rollout_evaluator.execute(latent, reference, args.rollout_env_seed)
                        scores.append(score)
                        if phase_training and record["phases"]:
                            latent = rollout_evaluator.sample(record, reference[2], args.val_seed + i,
                                                              known_phases=True)
                            oracle, _ = rollout_evaluator.execute(latent, reference, args.rollout_env_seed)
                            score["known_phase_rollout_loss"] = oracle["rollout_loss"]
                            score["predicted_phase_rollout_loss"] = score["rollout_loss"]
                for key in ("rollout_loss", "coverage", "completed", "numerical_failure",
                            "pose_m", "root_m", "rotation_rad"):
                    values = [score[key] for score in scores if score[key] is not None]
                    row[key] = float(np.mean(values)) if values else None
                for key in ("known_phase_rollout_loss", "predicted_phase_rollout_loss"):
                    values = [score[key] for score in scores if key in score]
                    if values:
                        row[key] = float(np.mean(values))
            # Save while EMA is active so both best checkpoints contain evaluated weights.
            previous = best
            new_best = row["loss"] < best
            if new_best:
                best = row["loss"]
            improvement = previous - best
            new_best_rollout = False
            if rollout_evaluator is not None:
                previous_rollout = best_rollout
                new_best_rollout = row["rollout_loss"] < best_rollout
                if new_best_rollout:
                    best_rollout = row["rollout_loss"]
                improvement = previous_rollout - best_rollout
            if new_best:
                save("best.pt", step, evaluated_ema=agent.ema is not None)
            if new_best_rollout:
                save("best_rollout.pt", step, evaluated_ema=agent.ema is not None)
            no_improvement = 0 if improvement > train_cfg.early_stopping_min_delta else no_improvement + 1
            return row
        finally:
            agent.ema_restore()
            agent.train()

    with ExitStack() as stack:
        if manifest is not None:
            stack.callback(training.close)
            stack.callback(validation.close)
        if val_rollout_limit:
            import humenv
            from tex2bfm.physics.rollout import RolloutEvaluator

            env = humenv.HumEnv(state_init="Default", render_mode=None)
            stack.callback(env.close)
            rollout_evaluator = RolloutEvaluator(env, agent, str(device), args.rollout_fps)
            if manifest is not None:
                # Close parent shard handles before val_loader starts its workers.
                for i in rollout_val_indices:
                    record = validation[i]
                    if text_encoder is not None:
                        record.update(text_encoder.record_features(record["text"]))
                    rollout_validation.append((record, rollout_evaluator.reference(record, val_rollout_steps)))
                validation.close()
            else:
                physical_records = buffer.storage if reference_options else TextMotionBuffer(
                    str(args.dataset.expanduser()), keys=["qpos", "qvel"]).storage
                if not reference_options and [str(record["task_name"]) for record in physical_records] != names:
                    raise ValueError("Physical records differ from the training dataset order")
                for i in rollout_val_indices:
                    record = {**buffer.storage[i], **physical_records[i]}
                    rollout_validation.append((record, rollout_evaluator.reference(record, val_rollout_steps)))
                del physical_records
        log = stack.enter_context((output / "metrics.jsonl").open("a", encoding="utf-8"))
        def record(row):
            log.write(json.dumps(row)+"\n")
            log.flush()
        baseline = evaluate(0)
        record(baseline)
        if phase_training:
            save("ckpt_step_000000000.pt", 0)
        print(f"Initial validation loss={baseline['loss']:.6f}", flush=True)
        progress = tqdm(range(1, args.steps+1), desc=args.mode, unit="step")
        for step in progress:
            use_rollout = bool(rollout_targets) and (step - 1) % args.rollout_every == 0
            optimizer.zero_grad(set_to_none=True)
            if use_rollout:
                selected = rollout_rng.choice(
                    len(rollout_targets), size=min(len(rollout_targets), train_cfg.batch_size), replace=False,
                )
                records, latents = zip(*(rollout_targets[i] for i in selected))
                text = collate_online([buffer.storage[i] for i in records], max_len=1, compression=1)
                lengths = torch.tensor([len(latent) for latent in latents], device=device)
                targets = torch.nn.utils.rnn.pad_sequence(latents, batch_first=True).to(device)
                latent_mask = torch.arange(targets.shape[1], device=device)[None] < lengths[:, None]
                with autocast():
                    loss = agent.update(
                        text["vtxt"], text["ctxt_qwen"], text["ctxt_mask"], None, latent_mask,
                        motion_latent_target=targets,
                    )
            else:
                raw = first_raw if first_raw is not None else encode_text(next(iterator))
                first_raw = None
                batch = reencode_batch(raw, fb, str(device), args.fb_batch_size)
                ramp = min(1.0, max(0, step - args.reference_warmup_steps) / args.reference_ramp_steps)
                teacher = 0.5 if step <= teacher_steps else (
                    0.5 * max(0., 1 - (step - teacher_steps) / teacher_ramp) if teacher_ramp else 0.
                )
                with autocast():
                    loss = batch_loss(agent, batch, reference_weight=args.reference_loss_weight * ramp,
                                      phase_teacher_prob=teacher, **reference_options)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, float(model_cfg.grad_clip_norm or float("inf")), error_if_nonfinite=True)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
                agent.ema_update()
            if step == 1 or step % args.log_every == 0:
                row = dict(step=step, type="train", rollout_target_batch=use_rollout,
                           **agent.latest_metrics, lr=optimizer.param_groups[0]["lr"])
                record(row)
                metrics = dict(loss=f"{row['total']:.4f}", flow=f"{row['flow']:.4f}")
                if "reference_loss" in row:
                    metrics["R"] = f"{row['reference_loss']:.4f}"
                if "phase" in row:
                    metrics["phase"] = f"{row['phase']:.4f}"
                progress.set_postfix(**metrics)
            stop = False
            if step % args.val_every == 0 or step == args.steps:
                row = evaluate(step)
                record(row)
                tqdm.write(f"Validation {step}: loss={row['loss']:.6f}, z_recon={row['z_recon']:.6f}")
                if rollout_evaluator is not None:
                    tqdm.write(f"Rollout {step}: loss={row['rollout_loss']:.6f}, coverage={row['coverage']:.3f}")
                stop = train_cfg.enable_early_stopping and no_improvement >= train_cfg.early_stopping_patience_evals
                if reference_options and step <= args.reference_warmup_steps:
                    stop = False
            if step % args.ckpt_every == 0 or step in args.save_steps:
                save(f"ckpt_step_{step:09d}.pt", step)
            if stop:
                tqdm.write(f"Early stopping at step {step}")
                break
        save("last.pt", step)
    print(f"Saved {output/'best.pt'} and {output/'last.pt'}; best validation loss={best:.6f}")
    if rollout_evaluator is not None:
        print(f"Best rollout loss={best_rollout:.6f} at {output/'best_rollout.pt'}")


def parse_args(*, manifest_only=False, add_arguments=None, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("scratch", "finetune"), required=True)
    if manifest_only:
        parser.add_argument("--cache-manifest", type=Path, required=True)
    else:
        inputs = parser.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--cache-manifest", type=Path,
                            help="JSONL cache manifest with train/val splits and HDF5 shard paths")
        inputs.add_argument("--dataset", type=Path, help="Monolithic HDF5 or HDF5 file list")
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--vae-config", type=Path, required=True)
    parser.add_argument("--generator-config", type=Path, default=Path(__file__).with_name("compact.json"), help="W05 model JSON (default compact)")
    parser.add_argument("--train-config", type=Path, default=Path(__file__).with_name("training.json"), help="W05 training JSON")
    parser.add_argument("--init-checkpoint", type=Path, help="Old generator checkpoint; finetune only")
    parser.add_argument("--fb-source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, help="Optimizer updates; overrides training JSON and legacy sample budget")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--max-seq-length", type=int)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--fb-batch-size", type=int, default=4096)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--val-max-batches", type=int, default=0, help="0 evaluates the full validation split")
    parser.add_argument("--ckpt-every", type=int, default=5000)
    parser.add_argument("--save-steps", type=int, nargs="+", default=[], help="Additional checkpoint steps")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-seed", type=int, default=12345)
    parser.add_argument("--phase-teacher-steps", type=int, help="Updates at 50%% known-phase conditioning")
    parser.add_argument("--phase-teacher-ramp-steps", type=int, help="Updates to reduce known-phase conditioning to zero")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=.1)
    parser.add_argument("--rollout-targets", type=Path, help="Collection from tex2bfm.training.refine_rollouts")
    parser.add_argument("--rollout-every", type=int, default=4, help="Use a rollout target batch every N updates")
    parser.add_argument("--rollout-val-limit", type=int, help="Validate this many HumEnv clips; default 8 with targets, else 0")
    parser.add_argument("--rollout-max-steps", type=int, help="Validation horizon cap; defaults to collection cap or 240")
    parser.add_argument("--rollout-fps", type=float, default=30, help="FPS of the validation reference")
    parser.add_argument("--rollout-env-seed", type=int, default=42)
    parser.add_argument("--reference-model", type=Path, help="Frozen z-to-R checkpoint from tex2bfm.models.rollout_surrogate.train")
    parser.add_argument("--reference-loss-weight", type=float, default=0.1)
    parser.add_argument("--reference-yaw-weight", type=float, default=0.0, help="Weight of accumulated yaw inside the R loss")
    parser.add_argument("--reference-warmup-steps", type=int, default=500, help="Train without R loss this long")
    parser.add_argument("--reference-ramp-steps", type=int, default=1000, help="Updates to ramp the R loss weight")
    parser.add_argument("--reference-max-samples", type=int, default=8, help="Maximum clips per batch for R loss")
    if add_arguments is not None:
        add_arguments(parser)
    args = parser.parse_args(argv)
    if any(n is not None and n < 0 for n in (args.phase_teacher_steps, args.phase_teacher_ramp_steps)):
        parser.error("Phase teacher steps and ramp must be nonnegative")
    if any(step < 1 or (args.steps is not None and step > args.steps) for step in args.save_steps):
        parser.error("--save-steps must be positive updates within the training run")
    if not math.isfinite(args.reference_yaw_weight) or args.reference_yaw_weight < 0:
        parser.error("--reference-yaw-weight must be finite and nonnegative")
    if args.reference_yaw_weight > 0 and args.reference_model is None:
        parser.error("--reference-yaw-weight requires --reference-model")
    if args.mode == "finetune" and not args.init_checkpoint:
        parser.error("finetune requires --init-checkpoint")
    if args.mode == "scratch" and args.init_checkpoint:
        parser.error("--init-checkpoint is only for finetune")
    if args.rollout_targets and args.cache_manifest is not None:
        parser.error("--rollout-targets currently requires --dataset")
    if args.rollout_targets and args.mode != "finetune":
        parser.error("--rollout-targets requires --mode finetune")
    if (not math.isfinite(args.reference_loss_weight) or args.reference_loss_weight <= 0
            or args.reference_warmup_steps < 0 or min(args.reference_ramp_steps, args.reference_max_samples) < 1):
        parser.error("Invalid R loss weight, warmup, ramp, or batch limit")
    if (args.rollout_every < 1 or (args.rollout_val_limit is not None and args.rollout_val_limit < 0)
            or (args.rollout_max_steps is not None and args.rollout_max_steps < 1)):
        parser.error("Rollout interval and horizon must be positive; validation limit must be nonnegative")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.cache_manifest is None and not 0 < args.val_ratio < 1:
        parser.error("Expected 0 < --val-ratio < 1")
    return args


def main(argv=None):
    run(parse_args(argv=argv))


if __name__ == "__main__":
    main()
