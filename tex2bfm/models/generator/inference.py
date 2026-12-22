"""Generate G motion from a prompt with optional timed goals or a kinematic plan."""
import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import re

import numpy as np
import torch

from tex2bfm.models.latent_diffusion.data import codec_hashes, humenv_schema, load_codec
from tex2bfm.models.latent_diffusion.model import integrate_root, interval_frames
from tex2bfm.models.latent_diffusion.motion_plan import parse_plan
from tex2bfm.physics.controller import execute_contexts, proprio
from tex2bfm.text.online import OnlineTextEncoder

from .checkpoint import load_model
from .model import GOALS, PLAN_DIM, PLAN_STRIDE


def explicit_goals(text):
    """Extract only unambiguous English numeric requests. Yaw is positive left."""
    text = text.lower()
    result = {}
    angle = re.findall(r"\b(\d+(?:\.\d+)?)\s*(?:degrees?\b|°)", text)
    sides = set(re.findall(r"\b(left|right)\b", text))
    if len(angle) == len(sides) == 1 and re.search(r"\b(?:turn|pivot|spin|rotate)\w*\b", text):
        result["yaw_rad"] = math.radians(float(angle[0])) * (1 if "left" in sides else -1)
    distance = re.findall(r"\b(\d+(?:\.\d+)?)\s*(?:m|metres?|meters?)\b", text)
    if len(distance) == 1 and re.search(r"\b(?:walk|run|move|jog)\w*\b", text):
        result["path_m"] = float(distance[0])
    return result


def events_for_prompt(prompt, horizon, specification=None):
    if not prompt.strip() or horizon < 1:
        raise ValueError("A nonempty prompt and positive horizon are required")
    if specification is None:
        parts = re.split(r"\s+(?:and\s+)?then\s+", prompt, flags=re.I)
        specification = {"phases": [dict(text=t.strip(" ,"), weight=1.) for t in parts]}
    if not isinstance(specification, dict) or not isinstance(specification.get("phases"), list):
        raise ValueError("Expected a JSON object with phases")
    phases = specification["phases"]
    relative = any(isinstance(p, dict) and "weight" in p for p in phases)
    plan = parse_plan(specification, 30, horizon, relative=relative)
    edges = [0, *plan.boundaries, horizon]
    events = []
    for i, text in enumerate(plan.texts):
        goals = phases[i].get("goals", explicit_goals(text))
        if (not isinstance(goals, dict) or goals.keys() - set(GOALS)
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in goals.values())
                or goals.get("path_m", 0) < 0):
            raise ValueError(f"Expected finite goals from {GOALS} and nonnegative path length")
        events.append(dict(start=edges[i], end=edges[i + 1], text=text, goals=goals))
    return events


def encode_prompts(args, meta, prompts, start):
    """Load each text model once, sequentially, even for an entire evaluation suite."""
    options = dict(meta["text"]["encoder"], llm2vec_device=args.text_device or args.device)
    for name in ("llm2vec_base", "llm2vec_adapter"):
        if getattr(args, name):
            options[name] = getattr(args, name)
    texts = sorted(set(prompts) | {e["text"] for events in prompts.values() for e in events})
    encoder = OnlineTextEncoder(**options)
    vectors = encoder(texts)["vtxt"].to(device=args.device, dtype=torch.bfloat16).float()
    vectors = dict(zip(texts, vectors))
    del encoder
    qwen = None
    if meta["model_config"]["encoder"] == "llm2vec_qwen":
        qwen = OnlineTextEncoder(global_encoder="qwen", conditioning="qwen_tokens", local_files_only=True,
                                 qwen_device=args.text_device or args.device,
                                 qwen_model=args.qwen_model or meta["qwen_model"])
    return {prompt: prompt_inputs(prompt, events, start, vectors, qwen)
            for prompt, events in prompts.items()}


def prompt_inputs(prompt, events, start, vectors, qwen=None, *, temporal_mix=False):
    """Build G controls from shared LLM2Vec vectors and an optional resident Qwen encoder."""
    inputs = dict(start=torch.as_tensor(start, dtype=torch.float32)[None],
                  events=torch.stack([vectors[e["text"]] for e in events])[None],
                  spans=torch.tensor([[[e["start"], e["end"]] for e in events]]),
                  goals=torch.tensor([[[e["goals"].get(k, 0.) for k in GOALS] for e in events]]),
                  goal_mask=torch.tensor([[[k in e["goals"] for k in GOALS] for e in events]]))
    if qwen is not None:
        captions = [prompt] + ([e["text"] for e in events] if temporal_mix else [])
        tokens = qwen(captions)
        inputs.update(ctxt_qwen=tokens["ctxt_qwen"], ctxt_mask=tokens["ctxt_mask"])
    return vectors[prompt][None], inputs


@torch.inference_mode()
def sample_plan(planner, text, inputs, horizon, *, seed, steps, cfg=1., temporal_mix=False):
    """Sample P independently so several motion trials can use exactly the same plan."""
    lengths = torch.tensor([horizon], device=text.device)
    random = torch.Generator(device=text.device).manual_seed(seed)
    plan = planner.sample(text, lengths, inputs=inputs, steps=steps, guidance=cfg,
                          generator=random, temporal_mix=temporal_mix).latent[0]
    plan[:, -4:].clamp_(0, 1)
    if not torch.isfinite(plan).all():
        raise ValueError(f"Non-finite plan for seed {seed}, CFG {cfg}")
    return plan


@torch.inference_mode()
def generate(motion, codec, text, inputs, horizon, *, planner=None, plan=None, seed=12345,
             plan_seed=12346, steps=50, plan_steps=20, cfg=1., temporal_mix=False):
    if planner is not None and plan is not None:
        raise ValueError("Choose one source of kinematic conditions")
    lengths = torch.tensor([horizon], device=text.device)
    arrays = {}
    if planner is not None:
        plan = sample_plan(planner, text, inputs, horizon, seed=plan_seed, steps=plan_steps,
                           cfg=cfg, temporal_mix=temporal_mix)
    if plan is not None:
        plan = torch.as_tensor(plan, device=text.device, dtype=torch.float32)
        if plan.shape != (math.ceil(horizon / PLAN_STRIDE), PLAN_DIM) or not torch.isfinite(plan).all():
            raise ValueError("Expected a finite [ceil(T/4), 23] plan")
        inputs = dict(inputs, plan=plan[None], plan_mask=torch.ones_like(plan[None], dtype=torch.bool))
        arrays["plan"] = plan.cpu().numpy()
    random = torch.Generator(device=text.device).manual_seed(seed)
    sample = motion.sample(text, lengths, inputs=inputs, steps=steps, guidance=cfg,
                           generator=random, temporal_mix=temporal_mix)
    z = codec.decode(sample.latent, [horizon])
    frames = interval_frames(lengths, sample.latent.shape[1], motion.compression)
    arrays.update(m=sample.latent[0].cpu().numpy(), z=z[0].cpu().numpy(),
                  root_frames=np.r_[0, frames[0].cumsum(0).cpu().numpy()],
                  root_xy_yaw=integrate_root(sample.root, frames / motion.config.fps)[0].cpu().numpy())
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Non-finite generated motion")
    return arrays


def load_pair(checkpoint, plan_checkpoint, device, hashes, *, horizon=1, external_plan=False):
    """Check compatibility before loading a shared motion codec."""
    motion, meta = load_model(checkpoint, device)
    if motion.config.stage != "motion" or not 1 <= horizon <= motion.config.max_steps:
        raise ValueError("Expected a motion checkpoint and valid horizon")
    if meta["codec_hashes"] != hashes:
        raise ValueError("FB and VAE must match the motion checkpoint")
    planner = other = None
    if (external_plan or plan_checkpoint) and meta["training"]["without_plan"]:
        raise ValueError("This motion generator was trained without a plan")
    if plan_checkpoint:
        planner, other = load_model(plan_checkpoint, device)
        if (planner.config.stage != "plan" or planner.config.encoder != motion.config.encoder
                or other["schema"] != meta["schema"] or other["text"]["sources"] != meta["text"]["sources"]
                or other.get("qwen_model") != meta.get("qwen_model") or planner.config.max_steps < horizon):
            raise ValueError("Incompatible plan and motion checkpoints")
    return motion, meta, planner, other


def load_system(args):
    hashes = codec_hashes(args.fb_source, args.vae_checkpoint, args.vae_config)
    motion, meta, planner, _ = load_pair(args.checkpoint, args.plan_checkpoint, args.device, hashes,
                                         horizon=args.horizon, external_plan=args.plan is not None)
    if args.qwen_model and motion.config.encoder == "llm2vec":
        raise ValueError("The llm2vec checkpoint does not use Qwen")
    codec = load_codec(args.fb_source, args.vae_checkpoint, args.vae_config, torch.device(args.device))
    return motion, meta, planner, codec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "fb-source", "vae-checkpoint", "vae-config", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--plan-checkpoint", type=Path)
    source.add_argument("--plan", type=Path, help="External [ceil(T/4),23] .npy")
    p.add_argument("--events", type=Path, help="Phases JSON with optional per-phase goals")
    p.add_argument("--prompt", required=True)
    p.add_argument("--horizon", type=int, default=120)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--plan-seed", type=int, default=12346)
    p.add_argument("--env-seed", type=int, default=42)
    p.add_argument("--inference-steps", type=int, default=50)
    p.add_argument("--plan-steps", type=int, default=20)
    p.add_argument("--cfg", type=float, default=1.)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--text-device")
    p.add_argument("--llm2vec-base")
    p.add_argument("--llm2vec-adapter")
    p.add_argument("--qwen-model")
    p.add_argument("--video", action="store_true")
    args = p.parse_args(argv)
    video = args.output.with_suffix(".mp4")
    if args.output.suffix != ".npz" or args.output.exists() or (args.video and video.exists()):
        p.error("Choose a new .npz output and unused video path")
    if args.video:
        os.environ.setdefault("MUJOCO_GL", "egl")
    if not all(0 <= s < 2**32 for s in (args.seed, args.plan_seed, args.env_seed)):
        p.error("Invalid seed")
    from humenv import HumEnv
    motion, meta, planner, codec = load_system(args)
    plan = None
    if args.plan:
        plan = np.load(args.plan, allow_pickle=False)
    specification = json.loads(args.events.read_text()) if args.events else None
    events = events_for_prompt(args.prompt, args.horizon, specification)
    with closing(HumEnv(state_init="Default", render_mode=None)) as env:
        if humenv_schema(env, motion.config.fps).to_dict() != meta["schema"]:
            raise ValueError("HumEnv schema mismatch")
        obs, _ = env.reset(seed=args.env_seed)
        initial = {k: getattr(env.unwrapped.data, k).copy() for k in ("qpos", "qvel")}
        text, inputs = encode_prompts(args, meta, {args.prompt: events}, proprio(obs))[args.prompt]
        arrays = generate(motion, codec, text, inputs, args.horizon, planner=planner, plan=plan, seed=args.seed,
                          plan_seed=args.plan_seed, steps=args.inference_steps, plan_steps=args.plan_steps, cfg=args.cfg)
        trace, status = execute_contexts(env, codec.fb, arrays["z"], initial, torch.device(args.device),
                                         args.env_seed, stop_on_invalid=True)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("xb") as file:
            np.savez_compressed(file, **arrays, **trace, events=json.dumps(events), status=json.dumps(status),
                                fps=motion.config.fps, prompt=args.prompt, encoder=motion.config.encoder,
                                seed=args.seed, plan_seed=args.plan_seed, cfg=args.cfg, env_seed=args.env_seed)
        if args.video:
            import mediapy
            from tex2bfm.evaluation.render import render_comparison
            from tex2bfm.physics.reference import ReferenceMotionBuilder, ReferenceMotionBuilderConfig
            config = ReferenceMotionBuilderConfig(mode="fast", fps=motion.config.fps)
            builder = ReferenceMotionBuilder(env.unwrapped.model, config=config)
            tracks = {"HumEnv": (trace["qpos"], trace["qvel"])}
            mediapy.write_video(str(video), render_comparison(builder, tracks, stride=1), fps=motion.config.fps)
        print(f"Executed {status['steps_executed']}/{args.horizon} steps. Saved {args.output}")


if __name__ == "__main__":
    main()
