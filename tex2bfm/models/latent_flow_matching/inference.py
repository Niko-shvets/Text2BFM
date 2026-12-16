"""Sample a latent flow checkpoint and execute its decoded commands in HumEnv."""

import torch

from tex2bfm.models.latent_diffusion.inference import main as sample_main
from .model import CHECKPOINT_FORMAT, FlowConfig, LatentFlowMatching


def load_model(checkpoint, device):
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{checkpoint}: expected a {CHECKPOINT_FORMAT} checkpoint")
    model = LatentFlowMatching(FlowConfig(**payload["model_config"]), payload["latent_dim"],
                               payload["text_dim"], payload["compression"])
    model.load_state_dict(payload["model_state"], strict=True)
    return model.to(device).eval().requires_grad_(False), payload


def main(argv=None):
    sample_main(argv, model_loader=load_model, description=__doc__, diffusion_options=False)


if __name__ == "__main__":
    main()
