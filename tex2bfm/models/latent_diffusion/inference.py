"""Sample a latent diffusion checkpoint and execute its commands in HumEnv."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path

import numpy as np
import torch

from tex2bfm.physics.controller import execute_contexts
from tex2bfm.text.online import OnlineTextEncoder
from .adapter import load_adapter
from .model import CHECKPOINT_FORMAT, DenoiserConfig, LatentDiffusion, integrate_root, interval_frames
from .motion_plan import DEFAULT_PLANNER, parse_plan, plan_motion


def load_model(checkpoint, device):
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{checkpoint}: expected a {CHECKPOINT_FORMAT} checkpoint")
    model = LatentDiffusion(DenoiserConfig(**payload["model_config"]), payload["latent_dim"],
                            payload["text_dim"], payload["compression"])
    model.load_state_dict(payload["model_state"], strict=True)
    return model.to(device).eval().requires_grad_(False), payload


@torch.inference_mode()
def generate(model, codec, embedding, horizon, *, steps, guidance, seed, disable_plan=False, adapter=None,
             phase_text=None, phase_vectors=None, phase_boundaries=None, text_tokens=None, text_mask=None):
    """Sample latents and decode commands, using the same codec as training."""
    if codec.compression != model.compression or codec.latent_dim != model.latent_dim:
        raise ValueError("Codec compression or feature width differs from the generator checkpoint")
    device = model.latent_mean.device
    lengths = torch.tensor([horizon], device=device)
    random = torch.Generator(device=device).manual_seed(seed)
    conditions = {name: value for name, value in (
        ("phase_text", phase_text), ("phase_vectors", phase_vectors),
        ("phase_boundaries", phase_boundaries),
        ("text_tokens", text_tokens), ("text_mask", text_mask),
    ) if value is not None}
    sample = model.sample(embedding, lengths, steps=steps, guidance=guidance, generator=random,
                          disable_plan=disable_plan, **conditions)
    latent = sample.latent
    if adapter is not None:
        latent, _, _ = adapter(latent, sample.root, lengths, model)
    z = codec.decode(latent, [horizon])[0].cpu().numpy()
    arrays = {"z": z}
    if codec.vae is not None:
        arrays["m"] = latent[0].cpu().numpy()
        if adapter is not None:
            arrays["m_base"] = sample.latent[0].cpu().numpy()
    elif adapter is not None:
        arrays["z_base"] = codec.decode(sample.latent, [horizon])[0].cpu().numpy()
    if sample.root is not None:
        frames = interval_frames(lengths, sample.latent.shape[1], model.compression)
        arrays["root_frames"] = np.r_[0, frames[0].cumsum(0).cpu().numpy()]
        for suffix, root in (("", sample.root), ("_conditional", sample.root_conditional),
                             ("_unconditional", sample.root_unconditional)):
            if root is not None:
                arrays["root" + suffix] = root[0].cpu().numpy()
                arrays["root_xy_yaw" + suffix] = integrate_root(root, frames / model.config.fps)[0].cpu().numpy()
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise RuntimeError("The generator or codec produced non-finite values")
    return arrays


def main(argv=None, *, model_loader=load_model, description=__doc__, diffusion_options=True, token_encoder=None):
    parser = argparse.ArgumentParser(description=description)
    for name in ("checkpoint", "fb-source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--vae-checkpoint", type=Path, help="Required for checkpoints trained in m")
    parser.add_argument("--vae-config", type=Path, help="Required for checkpoints trained in m")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--horizon", type=int, help="Motion transitions (default 120 or the supplied plan duration)")
    parser.add_argument("--inference-steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-device")
    parser.add_argument("--llm2vec-base")
    parser.add_argument("--llm2vec-adapter")
    if token_encoder is not None:
        parser.add_argument("--qwen-model", help="Qwen snapshot matching the cached training tokens")
    parser.add_argument("--disable-plan", action="store_true")
    parser.add_argument("--corrector-checkpoint", type=Path, help="Closed-loop flow_corrector trained with plan inputs")
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--mix", action="store_true",
                        help="Plan the prompt with a local instruction LLM and mix predictions over time")
    phases.add_argument("--mix-plan", type=Path, help="Use a JSON motion plan in seconds for Temporal Mix")
    parser.add_argument("--planner-model",
                        help=f"Local instruct snapshot or HF model for --mix (default {DEFAULT_PLANNER})")
    parser.add_argument("--planner-device", help="Defaults to the text device or the generation device")
    parser.add_argument("--video", action="store_true", help="Render the executed motion next to the NPZ")
    if diffusion_options:
        phases.add_argument("--phase-prompts", nargs=2, metavar=("FIRST", "SECOND"),
                            help="Ordered local prompts for a learned phase checkpoint")
        parser.add_argument("--adapter-checkpoint", type=Path, help="Apply an execution adapter after DDIM")
    else:
        parser.set_defaults(phase_prompts=None, adapter_checkpoint=None)
    args = parser.parse_args(argv)

    if args.corrector_checkpoint and (args.mix or args.mix_plan or args.disable_plan):
        parser.error("Correction requires one active pelvis plan without Temporal Mix")
    if args.output.exists() or args.output.suffix != ".npz":
        parser.error("--output must be a new .npz file")
    video_path = args.output.with_suffix(".mp4")
    plan_path = args.output.with_suffix(".plan.json")
    if args.video and video_path.exists():
        parser.error(f"Video already exists: {video_path}")
    if args.mix and plan_path.exists():
        parser.error(f"Motion plan already exists: {plan_path}")
    if not args.mix and (args.planner_model or args.planner_device):
        parser.error("Planner options require --mix")
    if (args.mix or args.mix_plan) and args.cfg != 1:
        parser.error("Temporal Mix requires --cfg 1")
    if args.video:
        os.environ.setdefault("MUJOCO_GL", "egl")
    if min(args.seed, args.env_seed) < 0 or max(args.seed, args.env_seed) >= 2**32:
        parser.error("Seeds must be in [0, 2**32)")
    if not args.prompt.strip():
        parser.error("--prompt must be nonempty")
    device = torch.device(args.device)
    model, payload = model_loader(args.checkpoint, device)
    fps = model.config.fps
    plan = None
    if args.mix_plan:
        try:
            plan = parse_plan(json.loads(args.mix_plan.read_text(encoding="utf-8")), fps, args.horizon)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        args.horizon = plan.horizon
    if args.horizon is None:
        args.horizon = 120
    if not 1 <= args.horizon <= model.config.max_steps:
        parser.error(f"--horizon must be in [1, {model.config.max_steps}]")
    if args.phase_prompts and (not model.config.phase_conditioning or not all(t.strip() for t in args.phase_prompts)):
        parser.error("--phase-prompts needs a phase-conditioned checkpoint and two nonempty sentences")
    from .data import codec_hashes, humenv_schema, load_codec

    space = payload.get("space", "m")
    try:
        hashes = codec_hashes(args.fb_source, args.vae_checkpoint, args.vae_config, space=space)
    except ValueError as error:
        parser.error(str(error))
    if hashes != payload["codec_hashes"]:
        parser.error("Codec weights and configs must match the generator checkpoint")
    if args.corrector_checkpoint:
        from tex2bfm.models.flow_corrector.inference import execute_prediction
        from tex2bfm.models.flow_corrector.model import load_model as load_corrector
        from tex2bfm.artifacts import file_sha256

        corrector, info = load_corrector(args.corrector_checkpoint, device, codec_hashes=hashes, schema=payload["schema"])
        if corrector.config.conditioning != "plan" or info["fps"] != fps or model.root_head is None:
            parser.error("Correction needs plan conditioning, matching FPS and a generator with a pelvis head")
        if info["flow_sha256"] and info["flow_sha256"] != file_sha256(args.checkpoint):
            parser.error("This corrector was trained with a different Flow checkpoint")
    adapter = load_adapter(args.adapter_checkpoint, args.checkpoint, model) if args.adapter_checkpoint else None
    options = dict(payload["text"]["encoder"])
    for key in ("llm2vec_base", "llm2vec_adapter"):
        if (override := getattr(args, key)) is not None:
            options[key] = override
        elif not Path(options[key]).is_dir():
            parser.error(f"Supply the same LLM2Vec snapshot via --{key.replace('_', '-')}")
    if args.text_device is not None or args.mix or args.mix_plan:
        options["llm2vec_device"] = args.text_device or args.device
    if args.mix:
        try:
            plan = plan_motion(args.prompt, fps, args.horizon, args.planner_model or DEFAULT_PLANNER,
                               args.planner_device or args.text_device or args.device)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if plan:
        plan_json = json.dumps(plan.as_dict(fps), ensure_ascii=False, indent=2)
        print(plan_json, flush=True)
    codec = load_codec(args.fb_source, args.vae_checkpoint, args.vae_config, device, space=space)
    encoder = OnlineTextEncoder(**options)
    captions = plan.captions(args.prompt) if plan else [args.prompt]
    vectors = encoder(captions)["vtxt"].to(torch.bfloat16)
    embedding = vectors[:1]
    phase_text = phase_boundaries = None
    if plan and plan.boundaries:
        phase_text = vectors[None, 1:]
        phase_boundaries = torch.tensor([plan.boundaries], device=device)
    phase_vectors = None
    if args.phase_prompts:
        if payload["phase_mode"] == "global":
            phase_vectors = embedding[:, None].expand(-1, 2, -1)
        else:
            phase_vectors = encoder(args.phase_prompts)["vtxt"].to(torch.bfloat16)[None]
    del encoder
    tokens = token_encoder(args, payload, captions) if token_encoder is not None else {}
    arrays = generate(model, codec, embedding, args.horizon, steps=args.inference_steps,
                      guidance=args.cfg, seed=args.seed, disable_plan=args.disable_plan, adapter=adapter,
                      phase_vectors=phase_vectors, phase_text=phase_text, phase_boundaries=phase_boundaries, **tokens)
    if plan:
        arrays["motion_plan"] = plan_json
        arrays["phase_frames"] = np.asarray([0, *plan.boundaries, plan.horizon])
    from humenv import HumEnv

    with closing(HumEnv(state_init="Default", render_mode=None)) as env:
        if humenv_schema(env, model.config.fps).to_dict() != payload["schema"]:
            raise ValueError("HumEnv schema differs from the generator checkpoint")
        env.reset(seed=args.env_seed)
        initial = {key: getattr(env.unwrapped.data, key).copy() for key in ("qpos", "qvel")}
        if args.corrector_checkpoint:
            trace, status = execute_prediction(corrector, env, codec.fb, arrays, initial, args.env_seed, codec=codec)
            arrays["corrector_sha256"] = file_sha256(args.corrector_checkpoint)
        else:
            trace, status = execute_contexts(env, codec.fb, arrays["z"], initial, device, args.env_seed,
                                             stop_on_invalid=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as file:
            np.savez_compressed(file, **arrays, **trace, fps=fps, prompt=args.prompt,
                                cfg=args.cfg, seed=args.seed, status=json.dumps(status))
        if args.mix:
            with plan_path.open("x", encoding="utf-8") as file:
                file.write(plan_json + "\n")
        if args.video:
            import mediapy
            from tex2bfm.evaluation.render import render_comparison
            from tex2bfm.physics.reference import ReferenceMotionBuilder, ReferenceMotionBuilderConfig

            config = ReferenceMotionBuilderConfig(mode="fast", fps=fps)
            builder = ReferenceMotionBuilder(env.unwrapped.model, config=config)
            tracks = {"HumEnv": (trace["qpos"], trace["qvel"])}
            mediapy.write_video(str(video_path), render_comparison(builder, tracks, stride=1), fps=fps)
            print(f"Saved {video_path}")
    print(f"Executed {status['steps_executed']}/{args.horizon} steps. Saved {args.output}")


if __name__ == "__main__":
    main()
