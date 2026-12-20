"""Strict G checkpoints and zero-residual initialization from the two B baselines."""
import torch

from tex2bfm.models.latent_flow_cross_attention.model import CHECKPOINT_FORMAT as CROSS
from tex2bfm.models.latent_flow_matching.model import CHECKPOINT_FORMAT as FLOW
from .model import FORMAT, Generator, GeneratorConfig


def load_model(path, device="cpu"):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload.get("format") != FORMAT:
        raise ValueError(f"{path}: expected a G checkpoint")
    model = Generator(GeneratorConfig(**payload["model_config"]), payload["latent_dim"],
                      payload["text_dim"], payload["compression"])
    model.load_state_dict(payload.pop("model_state"))
    return model.to(device).eval().requires_grad_(False), payload


def initialize(model, payload):
    """Return parameter names restored from a matching parent for the lower LR."""
    state = payload["model_state"]
    if payload["format"] == FORMAT:
        model.load_state_dict(state)
        return set(state)
    expected = CROSS if model.config.encoder == "llm2vec_qwen" else FLOW
    if payload["format"] != expected or model.config.stage != "motion":
        raise ValueError("Choose the matching Flow Cross B or Flow B checkpoint for this encoder")
    state = {k.replace(".cross_attention.", ".cross_attention.qwen."): v for k, v in state.items()}
    keys = {k for k in model.state_dict()
            if not k.startswith(("start.", "plan_input.", "event_text.", "event_features.", "progress."))
            and ".cross_attention.control." not in k}
    if set(state) != keys:
        raise ValueError(f"Incompatible baseline weights: {sorted(keys ^ set(state))[:5]}")
    model.load_state_dict(state, strict=False)
    return keys
