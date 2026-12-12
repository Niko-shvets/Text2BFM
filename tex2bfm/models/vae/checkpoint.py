"""Load and reconstruct with a checkpoint-compatible VAE."""

import json
from pathlib import Path

import numpy as np


def load_vae(checkpoint, config_path, device):
    import torch
    from tex2bfm.models.vae.vae import VAE
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if config.get("stride_t", 2) != 2:
        raise ValueError("This VAE decoder supports stride_t=2; use its saved training config")
    if config.get("input_width") is None or config.get("latent_dim") is None:
        raise ValueError("Use the saved, resolved vae_model_config.json with input_width/latent_dim")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("model_state", payload.get("state_dict", payload))
    prefixed = {key[4:]: value for key, value in state.items() if key.startswith("vae.")}
    state = prefixed or state
    args = {key: config[key] for key in (
        "input_width", "down_t", "stride_t", "width", "depth", "dilation_growth_rate",
        "activation", "norm", "res_dropout", "pad_mode", "ae") if key in config}
    args["output_emb_width"] = config["latent_dim"]
    model = VAE(**args)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False), config


def reconstruct(vae, z, compression, device):
    """Posterior mean; right-replicate padding retains every input context."""
    import torch
    x = torch.as_tensor(z, dtype=torch.float32, device=device)[None]
    padding = (-len(z)) % compression
    if padding:
        x = torch.cat([x, x[:, -1:].expand(-1, padding, -1)], dim=1)
    with torch.inference_mode():
        latent = vae.ae_encode(x) if vae.ae else vae.encode(x)[1].loc
        result = vae.decode(latent)[0, :len(z)].detach().cpu().numpy()
    if result.shape != z.shape or not np.isfinite(result).all():
        raise ValueError(f"Invalid VAE reconstruction shape/values: {result.shape}, expected {z.shape}")
    return result
