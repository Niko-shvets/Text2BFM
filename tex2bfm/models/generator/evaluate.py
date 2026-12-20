"""Score paired G prompts using the repository's existing HumEnv event detectors."""
import argparse
from contextlib import closing
from pathlib import Path

import torch

from tex2bfm.artifacts import file_sha256
from tex2bfm.evaluation.compare import mean_metrics, signed_heading, write_json
from tex2bfm.evaluation.probes import evaluate_free_prompts, load_probes
from tex2bfm.models.latent_diffusion.data import humenv_schema
from tex2bfm.physics.controller import proprio
from tex2bfm.physics.reference.contacts import ContactExtractor, humenv_contact_config
from tex2bfm.physics.rollout import RolloutEvaluator
from .inference import encode_prompts, events_for_prompt, generate, load_system


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "fb-source", "vae-checkpoint", "vae-config", "output-root", "prompts"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plan-checkpoint", type=Path)
    parser.add_argument("--sample-seeds", type=int, nargs="+", default=[12345, 23456, 34567, 46021, 46022, 46023])
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--inference-steps", type=int, default=50)
    parser.add_argument("--plan-steps", type=int, default=20)
    parser.add_argument("--cfg", type=float, nargs="+", default=[1.])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-device")
    parser.add_argument("--llm2vec-base")
    parser.add_argument("--llm2vec-adapter")
    parser.add_argument("--qwen-model")
    parser.set_defaults(plan=None)
    args = parser.parse_args(argv)
    if args.output_root.exists() and any(args.output_root.iterdir()):
        parser.error("Choose an empty output directory")
    if len(set(args.sample_seeds)) != len(args.sample_seeds) or len(set(args.cfg)) != len(args.cfg):
        parser.error("Use unique seeds and CFG scales")
    args.prompt_steps = args.horizon
    args.probes = load_probes(args.prompts)
    prompts = {prompt: events_for_prompt(prompt, args.horizon)
               for pair in args.probes.values() for prompt, _ in pair.values()}
    import mujoco
    from humenv import HumEnv

    motion, meta, planner, codec = load_system(args)
    with closing(HumEnv(state_init="Default", render_mode=None)) as env:
        if humenv_schema(env, motion.config.fps).to_dict() != meta["schema"]:
            raise ValueError("HumEnv schema mismatch")
        evaluator = RolloutEvaluator(env, codec.fb, torch.device(args.device), motion.config.fps)
        extractor = ContactExtractor(evaluator.model, mujoco.MjData(evaluator.model), mujoco, humenv_contact_config())
        obs, _ = env.reset(seed=args.env_seed)
        encoded = encode_prompts(args, meta, prompts, proprio(obs))

        def cached_text(texts):
            vector, inputs = encoded[texts[0]]
            return dict(vtxt=vector, ctxt_qwen=inputs.get("ctxt_qwen", vector[:, None]),
                        ctxt_mask=inputs.get("ctxt_mask", torch.ones(1, 1, dtype=torch.bool)))

        def sample(text, horizon, cfg, seed, *, inputs):
            return generate(motion, codec, text, inputs, horizon, planner=planner, seed=seed, plan_seed=seed + 1,
                            steps=args.inference_steps, plan_steps=args.plan_steps, cfg=cfg)

        options = {(key, label): dict(inputs=encoded[prompt][1]) for key, pair in args.probes.items()
                   for label, (prompt, _) in pair.items()}
        args.output_root.mkdir(parents=True, exist_ok=True)
        config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
        config.update(encoder=motion.config.encoder, fps=motion.config.fps, events=prompts,
                      checkpoint_sha256=file_sha256(args.checkpoint),
                      plan_sha256=file_sha256(args.plan_checkpoint) if planner else None)
        write_json(args.output_root / "run_config.json", config)
        summary = evaluate_free_prompts(args, evaluator, extractor, None, signed_heading, mean_metrics, [],
                                        text_encoder=cached_text, sample_contexts=sample, context_options=options)
        write_json(args.output_root / "summary.json", summary)
        print(args.output_root / "summary.json")


if __name__ == "__main__":
    main()
