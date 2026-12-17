"""Load and verify a frozen execution model for a compatible FB controller."""

from contextlib import closing

import torch

from tex2bfm.artifacts import file_sha256


def load_reference_model(path, fps, fb, device, hashes):
    from tex2bfm.models.rollout_surrogate.data import ReferenceCollator
    from tex2bfm.models.rollout_surrogate.model import RolloutReferenceModel

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(format="rollout_reference_v1", fps=fps, fb_sha256=hashes["fb_weights"],
                    fb_config_sha256=hashes["fb_config"])
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(f"Reference model differs from the generator stack in {key}")
    probe = ReferenceCollator(fps).builder
    with closing(probe.environment):
        schema = probe.schema
    config = checkpoint["model_config"]
    if checkpoint["schema"] != schema.to_dict() or config["z_dim"] != fb.cfg.archi.z_dim:
        raise ValueError("Reference model uses a different HumEnv schema or FB latent width")
    with torch.random.fork_rng(devices=[]):
        reference = RolloutReferenceModel(schema, fps, **config)
    reference.load_state_dict(checkpoint.pop("model_state"), strict=True)
    metadata = dict(path=str(path.resolve()), sha256=file_sha256(path), epoch=checkpoint["epoch"],
                    same_vae="vae_weights" in hashes
                    and checkpoint.get("vae_sha256") == hashes["vae_weights"]
                    and checkpoint.get("vae_config_sha256") == hashes["vae_config"],
                    penalize_incomplete=checkpoint["has_incomplete"])
    return reference.to(device).eval().requires_grad_(False), ReferenceCollator(fps), metadata
