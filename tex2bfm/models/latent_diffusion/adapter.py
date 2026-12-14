"""Bounded temporal residual on a sampled diffusion latent."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from tex2bfm.artifacts import file_sha256
from .model import clip_mean, interval_frames


CHECKPOINT_FORMAT = "latent_execution_adapter_v1"


class ExecutionAdapter(nn.Module):
    def __init__(self, latent_dim, *, width=128, step_rms=0.05):
        super().__init__()
        if width < 1 or not math.isfinite(step_rms) or step_rms <= 0:
            raise ValueError("The adapter needs positive width and a finite positive RMS limit")
        self.step_rms = step_rms
        self.input = nn.Conv1d(latent_dim + 4, width, 3, padding=1)
        self.temporal = nn.Conv1d(width, width, 3, padding=1)
        self.output = nn.Conv1d(width, latent_dim, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, latent, root, lengths, denoiser):
        if root is None:
            raise ValueError("The execution adapter requires a diffusion checkpoint with a pelvis plan")
        valid = interval_frames(lengths, latent.shape[1], denoiser.compression) > 0
        mask = valid[:, None]
        features = torch.cat(((latent - denoiser.latent_mean) / denoiser.latent_std,
                              (root - denoiser.root_mean) / denoiser.root_std), dim=-1)
        features = features.transpose(1, 2).masked_fill(~mask, 0)
        hidden = F.silu(self.input(features)).masked_fill(~mask, 0)
        hidden = (hidden + F.silu(self.temporal(hidden))).masked_fill(~mask, 0)
        residual = self.output(hidden).transpose(1, 2).masked_fill(~valid[..., None], 0)
        # Clip each sample in standardized latent units, excluding padded tokens.
        scale = clip_mean(residual.square(), valid).clamp_min(1).sqrt()
        unit_step = residual / scale[:, None, None]
        corrected = latent + self.step_rms * unit_step * denoiser.latent_std
        return corrected, unit_step, valid


def load_adapter(path, base_checkpoint, denoiser):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: expected a {CHECKPOINT_FORMAT} checkpoint")
    if payload["base_sha256"] != file_sha256(base_checkpoint):
        raise ValueError("The adapter was trained with a different diffusion checkpoint")
    adapter = ExecutionAdapter(denoiser.latent_dim, **payload["adapter_config"])
    adapter.load_state_dict(payload["model_state"], strict=True)
    return adapter.to(denoiser.latent_mean.device).eval().requires_grad_(False)
