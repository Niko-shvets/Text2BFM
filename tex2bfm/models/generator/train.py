"""Train a G motion or plan flow on whole Bones clips."""
import argparse
from contextlib import closing
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from tex2bfm.artifacts import file_sha256
from tex2bfm.data.shards import GroupLengthBatchSampler
from tex2bfm.models.latent_diffusion.data import codec_hashes, humenv_schema, load_codec, open_datasets
from tex2bfm.models.latent_diffusion.phases import phase_captions
from tex2bfm.models.latent_diffusion.text import load_or_encode
from tex2bfm.models.latent_diffusion.train import fit_normalization, make_schedule, save_checkpoint
from tex2bfm.text.online import LLM2VEC_ADAPTER, LLM2VEC_BASE, OnlineTextEncoder, QWEN

from .checkpoint import initialize
from .data import Collator, training_inputs
from .model import ENCODERS, FORMAT, PLAN_DIM, PLAN_STRIDE, Generator, GeneratorConfig


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("motion", "plan"), default="motion")
    p.add_argument("--encoder", choices=ENCODERS, required=True)
    for name in ("cache-manifest", "output-root", "plan-cache", "text-cache", "init-checkpoint",
                 "fb-source", "vae-checkpoint", "vae-config", "config"):
        p.add_argument("--" + name, type=Path, required=name in ("cache-manifest", "output-root"))
    p.add_argument("--without-plan", action="store_true", help="G2b: train motion with events and goals only")
    p.add_argument("--qwen-model", help="Qwen snapshot used for cached tokens")
    p.add_argument("--llm2vec-base", default=LLM2VEC_BASE)
    p.add_argument("--llm2vec-adapter", default=LLM2VEC_ADAPTER)
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--text-device")
    p.add_argument("--device", default="cuda:0")
    for option, default in (("steps", None), ("batch-size", 32), ("accumulate", 1), ("num-workers", 4),
                            ("val-every", 1000), ("val-clips", 256), ("stats-clips", 2048),
                            ("seed", 42), ("val-seed", 12345), ("warmup-steps", 250)):
        p.add_argument("--" + option, type=int, default=default)
    p.add_argument("--learning-rate", type=float, default=1e-4, help="LR for new parameters")
    p.add_argument("--base-lr", type=float, default=1e-5, help="LR for restored parameters")
    p.add_argument("--best-only", action="store_true")
    a = p.parse_args(argv)
    if a.stage == "motion" and not all((a.fb_source, a.vae_checkpoint, a.vae_config)):
        p.error("Motion training requires --fb-source, --vae-checkpoint and --vae-config")
    if a.stage == "plan" and a.without_plan:
        p.error("--without-plan is only for motion training")
    if a.encoder == "llm2vec" and a.qwen_model:
        p.error("--qwen-model is only valid for llm2vec_qwen")
    if a.steps is None:
        a.steps = 5000 if a.init_checkpoint else 20000
    if (min(a.steps, a.batch_size, a.accumulate, a.val_every, a.val_clips, a.stats_clips) < 1
            or min(a.num_workers, a.warmup_steps) < 0 or not 0 <= a.seed < 2**32
            or not 0 <= a.val_seed < 2**32
            or any(not math.isfinite(lr) or lr <= 0 for lr in (a.learning_rate, a.base_lr))):
        p.error("Invalid training budget, seed or learning rate")
    if a.output_root.exists() and any(a.output_root.iterdir()):
        p.error("Choose an empty output directory")
    return a


def configuration(a, parent):
    defaults = (dict(width=768, heads=12, root_layers=6, motion_layers=12, ff_dim=3072)
                if a.stage == "motion" else dict(width=512, heads=8, root_layers=4, motion_layers=4, ff_dim=2048))
    overrides = json.loads(a.config.read_text())["model"] if a.config else {}
    fixed = dict(stage=a.stage, encoder=a.encoder, variant="B" if a.stage == "motion" else "A", fps=30.)
    if parent:
        defaults = parent["model_config"]
    for key, value in (defaults | overrides).items():
        if key in fixed and fixed[key] != value:
            raise ValueError(f"Incompatible {key} for G")
    config = GeneratorConfig(**(defaults | overrides | fixed))
    if parent and any(asdict(config)[k] != v for k, v in parent["model_config"].items()):
        raise ValueError("Initial checkpoint and requested model configuration differ")
    return config


@torch.no_grad()
def fit_plan(loader, model):
    values = []
    for batch in loader:
        plan = batch["plan"]
        mask = torch.arange(plan.shape[1]) * PLAN_STRIDE < batch["lengths"][:, None]
        values.append(plan[mask])
    std, mean = torch.std_mean(torch.cat(values), dim=0, unbiased=False)
    model.latent_mean.copy_(mean)
    model.latent_std.copy_(std.clamp_min(.01))


def run(a):
    from humenv import HumEnv

    parent = torch.load(a.init_checkpoint, weights_only=True, map_location="cpu") if a.init_checkpoint else None
    config = configuration(a, parent)
    device = torch.device(a.device)
    qwen = config.encoder == "llm2vec_qwen"
    with closing(HumEnv(state_init="Default", render_mode=None)) as env:
        schema = humenv_schema(env, config.fps)
    train, val = open_datasets(a.cache_manifest, config.max_steps, include_text_features=qwen)
    with closing(train), closing(val):
        train_generator(a, config, device, schema, train, val, parent)


def train_generator(a, config, device, schema, train, val, parent):
    motion = config.stage == "motion"
    hashes, codec = {}, None
    dim, stride = PLAN_DIM, PLAN_STRIDE
    if motion:
        hashes = codec_hashes(a.fb_source, a.vae_checkpoint, a.vae_config)
        codec = load_codec(a.fb_source, a.vae_checkpoint, a.vae_config, device)
        dim, stride = codec.latent_dim, codec.compression
    if parent:
        expected = dict(schema=schema.to_dict(), codec_hashes=hashes, latent_dim=dim,
                        compression=stride, text_dim=OnlineTextEncoder.global_dim, space="m" if motion else "plan")
        for key, value in expected.items():
            if parent.get(key) != value:
                raise ValueError(f"Incompatible checkpoint {key}")
    torch.manual_seed(a.seed)
    model = Generator(config, dim, OnlineTextEncoder.global_dim, stride)
    restored = initialize(model, parent) if parent else set()
    model.to(device)
    manifest_hash = file_sha256(a.cache_manifest)
    cache = a.plan_cache / f"v1_{schema.model_hash}_{manifest_hash}" if a.plan_cache else None
    collate = Collator(config, schema, stride, with_plan=not a.without_plan, cache=cache)
    phases = phase_captions(a.cache_manifest, train, val)
    captions = [r.text for ds in (train, val) for r in ds.records]
    captions.extend(text for events in phases.values() for _, _, text in events)
    if any(not t.strip() for t in captions):
        raise ValueError("G requires nonempty captions")
    text_cache = a.text_cache or a.output_root / "llm2vec.safetensors"
    encoder = OnlineTextEncoder(global_encoder="llm2vec", llm2vec_device=a.text_device or a.device,
                                llm2vec_base=a.llm2vec_base, llm2vec_adapter=a.llm2vec_adapter,
                                local_files_only=a.local_files_only)
    vectors = load_or_encode(text_cache, captions, encoder, 16)
    del encoder
    rng = np.random.default_rng(a.seed)
    stats_idx = sorted(rng.choice(len(train), min(a.stats_clips, len(train)), replace=False))
    val_idx = sorted(rng.choice(len(val), min(a.val_clips, len(val)), replace=False))
    if not parent:
        stats_data = Collator(config, schema, stride, with_plan=not motion, cache=cache)
        loader = DataLoader(Subset(train, stats_idx), batch_size=a.batch_size, collate_fn=stats_data)
        if motion:
            fit_normalization(loader, model, codec, schema)
        else:
            fit_plan(loader, model)
        train.close()

    weights = np.array([bool(r.phases) for r in train.records])
    balance = np.where(weights, 1 / weights.sum(), 1 / (~weights).sum()) if weights.any() and not weights.all() else None
    sampler = GroupLengthBatchSampler(train, batch_size=a.batch_size, seed=a.seed,
                                     epoch_size=a.steps * a.accumulate * a.batch_size, sampling_weights=balance)
    loader = DataLoader(train, batch_sampler=sampler, collate_fn=collate, num_workers=a.num_workers,
                        multiprocessing_context="spawn" if a.num_workers else None, pin_memory=device.type == "cuda")
    validation = DataLoader(Subset(val, val_idx), batch_size=a.batch_size, collate_fn=collate)
    batches = iter(loader)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(.999)).eval()
    groups = [dict(params=[p for k, p in model.named_parameters() if (k in restored) == old], lr=lr)
              for old, lr in [(False, a.learning_rate), (True, a.base_lr)]]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=.0002)
    schedule = make_schedule(opt, dict(steps=a.steps, warmup_steps=a.warmup_steps, min_lr_ratio=.15))
    noise = torch.Generator(device=device).manual_seed(a.seed)
    controls = torch.Generator().manual_seed(a.seed + 1)
    meta = dict(format=FORMAT, space="m" if motion else "plan", model_config=asdict(config),
                latent_dim=dim, compression=stride, text_dim=model.text_dim, schema=schema.to_dict(),
                training={k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(a).items()},
                codec_hashes=hashes, manifest_sha256=manifest_hash, text=vectors.metadata, text_cache=str(text_cache),
                val_record_ids=[val.records[i].record_id for i in val_idx], best_metric="flow",
                stats_record_ids=parent["stats_record_ids"] if parent else [train.records[i].record_id for i in stats_idx])
    if config.encoder == "llm2vec_qwen":
        meta["qwen_model"] = a.qwen_model or (parent or {}).get("qwen_model") or QWEN
    if parent:
        meta["init_sha256"] = file_sha256(a.init_checkpoint)
        parent.clear()

    def loss(net, raw, random, mode):
        batch = codec.prepare(raw) if motion else dict(latent=raw["plan"].to(device), lengths=raw["lengths"].to(device))
        batch["text"] = vectors.batch(raw["text"], device)
        batch["inputs"], batch["target_spans"] = training_inputs(
            raw, phases, vectors, device, controls, mode, motion=motion,
        )
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return net.loss(batch, cfg_dropout=.1 if mode == "train" else 0., generator=random)

    @torch.no_grad()
    def validate():
        total = {"flow": 0., "oracle_flow": 0.}
        streams = {key: torch.Generator(device=device).manual_seed(a.val_seed) for key in total}
        for raw in validation:
            for key, mode in (("flow", "text"), ("oracle_flow", "oracle")):
                _, terms = loss(ema.module, raw, streams[key], mode)
                total[key] += float(terms["flow"]) * len(raw["lengths"])
        return {key: value / len(val_idx) for key, value in total.items()}

    out = a.output_root
    out.mkdir(exist_ok=True, parents=True)
    (out / "run_config.json").write_text(json.dumps(meta, indent=2) + "\n")
    best = math.inf
    with (out / "metrics.jsonl").open("x") as log:
        for step in tqdm(range(1, a.steps + 1), desc=f"G {a.stage} {a.encoder}"):
            opt.zero_grad(set_to_none=True)
            totals = {}
            rates = [group["lr"] for group in opt.param_groups]
            for _ in range(a.accumulate):
                value, terms = loss(model, next(batches), noise, "train")
                (value / a.accumulate).backward()
                for name, term in {"loss": value, **terms}.items():
                    totals[name] = totals.get(name, 0.) + term.detach() / a.accumulate
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            ema.update_parameters(model)
            if step == 1 or step % 50 == 0 or step == a.steps:
                metrics = {k: float(v) for k, v in totals.items()}
                row = dict(type="train", step=step, lr=rates, grad_norm=float(norm), **metrics)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if step % a.val_every == 0 or step == a.steps:
                metrics = validate()
                tqdm.write(f"Validation {step}: flow={metrics['flow']:.5f}, oracle={metrics['oracle_flow']:.5f}")
                print(json.dumps(dict(type="val", step=step, **metrics), allow_nan=False), file=log, flush=True)
                payload = dict(meta, step=step, val=metrics, model_state=ema.module.state_dict())
                if not a.best_only:
                    save_checkpoint(out / f"ckpt_step_{step:09d}.pt", payload)
                if metrics["flow"] < best:
                    best = metrics["flow"]
                    save_checkpoint(out / "best.pt", payload)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
