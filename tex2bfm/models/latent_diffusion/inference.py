"""Sample a latent diffusion checkpoint and execute its commands in HumEnv."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np
import torch

from tex2bfm.physics.controller import execute_contexts
from tex2bfm.text.online import OnlineTextEncoder
from .adapter import load_adapter
from .model import CHECKPOINT_FORMAT, DenoiserConfig, LatentDiffusion, integrate_root, interval_frames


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
             phase_text=None, phase_vectors=None):
    """Sample latents and decode commands, using the same codec as training."""
    if codec.compression != model.compression or codec.vae.latent_dim != model.latent_dim:
        raise ValueError("VAE temporal compression or latent width differs from the diffusion checkpoint")
    device = model.latent_mean.device
    lengths = torch.tensor([horizon], device=device)
    random = torch.Generator(device=device).manual_seed(seed)
    sample = model.sample(embedding, lengths, steps=steps, guidance=guidance, generator=random,
                          disable_plan=disable_plan, phase_text=phase_text, phase_vectors=phase_vectors)
    latent = sample.latent
    if adapter is not None:
        latent, _, _ = adapter(latent, sample.root, lengths, model)
    z = codec.decode(latent, [horizon])[0].cpu().numpy()
    arrays = {"m": latent[0].cpu().numpy(), "z": z}
    if adapter is not None:
        arrays["m_base"] = sample.latent[0].cpu().numpy()
    if sample.root is not None:
        frames = interval_frames(lengths, sample.latent.shape[1], model.compression)
        arrays["root_frames"] = np.r_[0, frames[0].cumsum(0).cpu().numpy()]
        for suffix, root in (("", sample.root), ("_conditional", sample.root_conditional),
                             ("_unconditional", sample.root_unconditional)):
            if root is not None:
                arrays["root" + suffix] = root[0].cpu().numpy()
                arrays["root_xy_yaw" + suffix] = integrate_root(root, frames / model.config.fps)[0].cpu().numpy()
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise RuntimeError("The denoiser or VAE produced non-finite values")
    return arrays


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "fb-source", "vae-checkpoint", "vae-config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--phase-prompts", nargs=2, metavar=("FIRST", "SECOND"),
                        help="Ordered local prompts for a learned phase checkpoint")
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--inference-steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-device")
    parser.add_argument("--llm2vec-base")
    parser.add_argument("--llm2vec-adapter")
    parser.add_argument("--disable-plan", action="store_true")
    parser.add_argument("--adapter-checkpoint", type=Path, help="Apply an execution adapter after DDIM")
    args = parser.parse_args(argv)
    from .data import codec_hashes, humenv_schema, load_codec

    if args.output.exists() or args.output.suffix != ".npz":
        parser.error("--output must be a new .npz file")
    if min(args.seed, args.env_seed) < 0 or max(args.seed, args.env_seed) >= 2**32:
        parser.error("Seeds must be in [0, 2**32)")
    if not args.prompt.strip():
        parser.error("--prompt must be nonempty")
    device = torch.device(args.device)
    model, payload = load_model(args.checkpoint, device)
    if args.phase_prompts and (not model.config.phase_conditioning or not all(t.strip() for t in args.phase_prompts)):
        parser.error("--phase-prompts needs a phase-conditioned checkpoint and two nonempty sentences")
    adapter = load_adapter(args.adapter_checkpoint, args.checkpoint, model) if args.adapter_checkpoint else None
    if codec_hashes(args.fb_source, args.vae_checkpoint, args.vae_config) != payload["codec_hashes"]:
        parser.error("FB/VAE weights and configs must match the diffusion checkpoint")
    codec = load_codec(args.fb_source, args.vae_checkpoint, args.vae_config, device)
    options = dict(payload["text"]["encoder"])
    for key in ("llm2vec_base", "llm2vec_adapter"):
        if (override := getattr(args, key)) is not None:
            options[key] = override
        elif not Path(options[key]).is_dir():
            parser.error(f"Supply the same LLM2Vec snapshot via --{key.replace('_', '-')}")
    if args.text_device is not None:
        options["llm2vec_device"] = args.text_device
    encoder = OnlineTextEncoder(**options)
    embedding = encoder([args.prompt])["vtxt"].to(torch.bfloat16)
    phase_vectors = None
    if args.phase_prompts:
        if payload["phase_mode"] == "global":
            phase_vectors = embedding[:, None].expand(-1, 2, -1)
        else:
            phase_vectors = encoder(args.phase_prompts)["vtxt"].to(torch.bfloat16)[None]
    del encoder
    arrays = generate(model, codec, embedding, args.horizon, steps=args.inference_steps,
                      guidance=args.cfg, seed=args.seed, disable_plan=args.disable_plan, adapter=adapter,
                      phase_vectors=phase_vectors)
    from humenv import HumEnv

    with closing(HumEnv(state_init="Default", render_mode=None)) as env:
        if humenv_schema(env, model.config.fps).to_dict() != payload["schema"]:
            raise ValueError("HumEnv schema differs from the diffusion checkpoint")
        env.reset(seed=args.env_seed)
        initial = {key: getattr(env.unwrapped.data, key).copy() for key in ("qpos", "qvel")}
        trace, status = execute_contexts(env, codec.fb, arrays["z"], initial, device, args.env_seed,
                                         stop_on_invalid=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        np.savez_compressed(file, **arrays, **trace, fps=model.config.fps, prompt=args.prompt,
                            cfg=args.cfg, seed=args.seed, status=json.dumps(status))
    print(f"Executed {status['steps_executed']}/{args.horizon} steps. Saved {args.output}")


if __name__ == "__main__":
    main()
