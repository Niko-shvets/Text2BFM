"""Sample a Qwen-conditioned flow checkpoint and execute its commands in HumEnv."""

import torch

from tex2bfm.models.latent_diffusion.inference import main as sample_main
from tex2bfm.text.online import OnlineTextEncoder
from .model import CHECKPOINT_FORMAT, CrossAttentionConfig, CrossAttentionFlow


def load_model(checkpoint, device):
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{checkpoint}: expected a {CHECKPOINT_FORMAT} checkpoint")
    model = CrossAttentionFlow(CrossAttentionConfig(**payload["model_config"]), payload["latent_dim"],
                               payload["text_dim"], payload["compression"])
    model.load_state_dict(payload["model_state"], strict=True)
    return model.to(device).eval().requires_grad_(False), payload


def encode_tokens(args, payload, captions):
    encoder = OnlineTextEncoder(global_encoder="qwen", conditioning="qwen_tokens",
                                qwen_model=args.qwen_model or payload["qwen_model"],
                                qwen_device=args.text_device or args.device, local_files_only=True)
    features = encoder(captions)
    return dict(text_tokens=features["ctxt_qwen"], text_mask=features["ctxt_mask"])


def main(argv=None):
    sample_main(argv, model_loader=load_model, description=__doc__, diffusion_options=False, token_encoder=encode_tokens)


if __name__ == "__main__":
    main()
