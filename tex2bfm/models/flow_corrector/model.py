"""Gaussian residuals in Z, low-rank Z coordinates, actuator space or VAE tokens."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.distributions import Independent, Normal


CHECKPOINT_FORMAT = "flow_corrector_v1"
ROOT_DIM = 5  # local dx, dy, sin(yaw error), cos(yaw error), unwrapped yaw error / pi


@dataclass(frozen=True)
class CorrectorConfig:
    obs_dim: int
    z_dim: int
    width: int = 256
    future_frames: int = 6
    conditioning: str = "plan"
    root_feedback: bool = True
    action_std: float = .05
    max_mean: float = .25
    correction_space: str = "z"
    rank: int = 0
    action_dim: int = 0
    m_dim: int = 0
    stride: int = 1

    def __post_init__(self):
        if self.correction_space not in ("z", "action", "m"):
            raise ValueError("Unknown correction space")
        if not 0 <= self.rank <= self.z_dim or (self.rank and self.correction_space != "z"):
            raise ValueError("Z rank must fit the FB command width")
        if (self.action_dim > 0) != (self.correction_space == "action"):
            raise ValueError("Action correction requires the actuator dimension")
        if (self.m_dim > 0) != (self.correction_space == "m") or self.stride < 1 or (not self.m_dim and self.stride != 1):
            raise ValueError("Token correction requires VAE dimensions and stride")
        if self.conditioning not in ("plan", "reference"):
            raise ValueError("Expected plan or reference conditioning")
        if min(self.obs_dim, self.z_dim, self.width) < 1 or self.future_frames < 0:
            raise ValueError("Invalid corrector dimensions")
        if not all(math.isfinite(x) and x > 0 for x in (self.action_std, self.max_mean)):
            raise ValueError("Expected positive finite action_std and max_mean")


class FlowCorrector(nn.Module):
    """Gaussian over pre-projection delta_z and a scalar value for each live state."""

    def __init__(self, config: CorrectorConfig):
        super().__init__()
        self.config = c = config
        self.register_buffer("obs_mean", torch.zeros(c.obs_dim))
        self.register_buffer("obs_std", torch.ones(c.obs_dim))
        inputs = c.obs_dim + 2 * c.z_dim + ROOT_DIM + c.m_dim
        self.frame_dim = c.z_dim if c.conditioning == "plan" else c.obs_dim
        if c.conditioning == "reference":
            inputs += c.obs_dim
        if c.future_frames:
            # Shared per-frame weights, then an ordered readout (including validity bits).
            frame_width = min(64, c.width)
            self.frame = nn.Sequential(nn.Linear(self.frame_dim + ROOT_DIM, frame_width), nn.SiLU())
            inputs += c.future_frames * (frame_width + 1)
        self.encoder = nn.Sequential(
            nn.Linear(inputs, c.width), nn.LayerNorm(c.width), nn.SiLU(),
            nn.Linear(c.width, c.width), nn.SiLU(),
        )
        self.actor = nn.Linear(c.width, c.rank or c.action_dim or c.m_dim or c.z_dim)
        if c.rank:
            # Fit once on train commands. PPO likelihoods live in the same basis
            # throughout collection and optimization, including warm starts.
            self.projection = nn.Linear(c.rank, c.z_dim, bias=False).requires_grad_(False)
            nn.init.orthogonal_(self.projection.weight)
        self.critic = nn.Linear(c.width, 1)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, obs, target, root, base, previous, future, mask, token=None):
        c = self.config
        live = ((obs - self.obs_mean) / self.obs_std).clamp(-10, 10)
        parts = [live, root if c.root_feedback else torch.zeros_like(root), base, previous]
        if c.m_dim:
            parts.append(token)
        if c.conditioning == "reference":
            parts.append(((target - obs) / self.obs_std).clamp(-10, 10))
        if c.future_frames:
            if future.shape != (len(obs), c.future_frames, self.frame_dim + ROOT_DIM) or mask.shape != future.shape[:2]:
                raise ValueError("Expected one masked future window per observation")
            ref, offset = future.split((self.frame_dim, ROOT_DIM), dim=-1)
            if c.conditioning == "reference":
                ref = ((ref - self.obs_mean) / self.obs_std).clamp(-10, 10)
            if not c.root_feedback:
                offset = torch.zeros_like(offset)
            frames = self.frame(torch.cat((ref, offset), dim=-1))
            parts.extend((frames.masked_fill(~mask[..., None], 0).flatten(1), mask.float()))
        hidden = self.encoder(torch.cat(parts, dim=-1))
        mean = self.actor(hidden).tanh() * c.max_mean
        return Independent(Normal(mean, c.action_std, validate_args=False), 1), self.critic(hidden).squeeze(-1)


def load_model(checkpoint, device, *, codec_hashes=None, schema=None):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"Expected {CHECKPOINT_FORMAT}")
    for key, expected in (("codec_hashes", codec_hashes), ("schema", schema)):
        if expected is not None and payload[key] != expected:
            raise ValueError(f"Corrector checkpoint mismatch: {key}")
    model = FlowCorrector(CorrectorConfig(**payload["model_config"]))
    model.load_state_dict(payload["model_state"])
    return model.to(device).eval().requires_grad_(False), payload
