"""Generate planned poses and execute them through the existing HumEnv FB actor."""

import argparse
from contextlib import closing
from dataclasses import replace
import math
import os
from pathlib import Path

import numpy as np
import torch

from tex2bfm.physics.reference import ReferenceMotionBuilder, ReferenceMotionBuilderConfig
from tex2bfm.physics.reference.consistency import encode_primary_reference
from tex2bfm.physics.reference.contacts import ContactExtractor, humenv_contact_config
from tex2bfm.evaluation.compare import mean_metrics, signed_heading, write_json
from tex2bfm.artifacts import file_sha256
from tex2bfm.physics.controller import load_fb, proprio
from tex2bfm.evaluation.probes import evaluate_free_prompts, load_probes
from tex2bfm.physics.rollout import RolloutEvaluator
from .model import RootBodyFlow


@torch.no_grad()
def plan_and_encode(model, fb, env, builder, text, mask, start, horizon, guidance, random, steps):
    features, anchor = encode_primary_reference(
        start["qpos"][None], start["qvel"][None], builder.schema, builder.config.heading_base_quaternion,
    )
    initial = torch.as_tensor(features, device=text.device, dtype=torch.float32)
    motion = model.sample(text, mask, initial, horizon, steps=steps, guidance=guidance, generator=random)
    qpos, qvel = builder.decode(motion[0].cpu().numpy(), replace(anchor, fps=model.fps))
    qpos[0], qvel[0] = start["qpos"], start["qvel"]
    observations = []
    for pose, velocity in zip(qpos[1:], qvel[1:]):
        env.set_physics(qpos=pose, qvel=velocity)
        observations.append(proprio(env.get_obs()).copy())
    target_obs = torch.as_tensor(np.stack(observations), device=text.device, dtype=torch.float32)
    z = fb.goal_inference(next_obs=target_obs).float().cpu().numpy()
    return {"qpos": qpos, "qvel": qvel}, z


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "fb-source", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    prompts = Path(__file__).with_name("turn_prompts.json")
    parser.add_argument("--prompts", type=Path, default=prompts)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-device")
    parser.add_argument("--prompt-steps", type=int, default=240)
    parser.add_argument("--inference-steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, nargs="+", default=[5.0])
    parser.add_argument("--sample-seeds", type=int, nargs="+", default=[12345, 23456, 34567])
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    if args.output_root.exists() and (not args.output_root.is_dir() or any(args.output_root.iterdir())):
        parser.error("Choose a new or empty output directory")
    if any(not math.isfinite(value) or value < 1 for value in args.cfg):
        parser.error("CFG must be finite and at least 1")
    if any(len(set(values)) != len(values) for values in (args.sample_seeds, args.cfg)):
        parser.error("Sample seeds and CFG values must be distinct")
    if any(not 0 <= seed < 2**32 for seed in (*args.sample_seeds, args.env_seed)):
        parser.error("Seeds must be in the uint32 range")
    try:
        args.probes = load_probes(args.prompts)
    except ValueError as exc:
        parser.error(str(exc))

    if not args.no_video:
        os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    from humenv import HumEnv

    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if checkpoint.get("format") != "root_body_flow_v1":
        parser.error("Expected a root_body_flow_v1 checkpoint")
    model_config = checkpoint["model_config"]
    if not 1 <= args.prompt_steps <= model_config["max_steps"] or args.inference_steps < 1:
        parser.error("Invalid prompt or sampling horizon")
    heading_base = tuple(checkpoint["heading_base"])
    model = RootBodyFlow(checkpoint["motion_dim"], checkpoint["text_dim"], heading_base=heading_base, **model_config)
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(args.device).eval()
    fb = load_fb(args.fb_source, args.device)
    out = args.output_root
    out.mkdir(parents=True, exist_ok=True)
    with closing(HumEnv(state_init="Default", render_mode=None)) as env, torch.inference_mode():
        evaluator = RolloutEvaluator(env, fb, args.device, model.fps)
        builder = ReferenceMotionBuilder(evaluator.model, config=ReferenceMotionBuilderConfig(
            mode="fast", fps=model.fps, heading_base_quaternion=heading_base,
        ))
        if builder.schema.to_dict() != checkpoint["schema"]:
            raise ValueError("HumEnv schema differs from the training checkpoint")
        extractor = ContactExtractor(evaluator.model, mujoco.MjData(evaluator.model), mujoco, humenv_contact_config())

        def sample_plan(text, mask, start, horizon, guidance, random):
            return plan_and_encode(model, fb, env.unwrapped, builder, text, mask, start, horizon,
                                   guidance, random, args.inference_steps)

        write_json(out / "run_config.json", {
            "checkpoint": str(args.checkpoint), "checkpoint_sha256": file_sha256(args.checkpoint),
            "step": checkpoint["step"], "fb_source": str(args.fb_source),
            "fb_sha256": file_sha256(args.fb_source / "model.safetensors"), "fps": model.fps,
            "cfg": args.cfg, "sample_seeds": args.sample_seeds, "env_seed": args.env_seed,
            "free_prompt_steps": args.prompt_steps, "inference_steps": args.inference_steps, "probes": args.probes,
        })
        free = evaluate_free_prompts(args, evaluator, extractor, None if args.no_video else builder,
                                     signed_heading, mean_metrics, [], sample_plan=sample_plan)
        write_json(out / "summary.json", {"free_prompts": free})
    print(out / "summary.json")


if __name__ == "__main__":
    main()
