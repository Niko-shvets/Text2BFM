"""Stochastic per-phase trajectory model for G2-C."""
import torch
from torch import nn

from .g2_losses import geometry, masked, phase_features


class GlobalPlanner(nn.Module):
    """Conditional diagonal Gaussian over motion descriptors, followed by a detailed flow."""

    def __init__(self, config, text_dim):
        super().__init__()
        width = config.width
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        self.start = nn.Sequential(nn.LayerNorm(config.obs_dim), nn.Linear(config.obs_dim, width))
        self.context = nn.Linear(11, width)  # index, count, clip length, four goals and their masks
        layer = nn.TransformerEncoderLayer(width, config.heads, config.ff_dim, dropout=0.,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.sequence = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.parameters_out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 16))
        self.inject = nn.Linear(8, width)
        self.register_buffer("scale", torch.tensor([1., 1., 1., 1., 1., .4, .4, .6]))

    def forward(self, text, inputs, lengths, generator, target=None):
        spans = inputs["spans"].to(text.device)
        valid = spans[..., 1] > spans[..., 0]
        # With all local conditions hidden, predict one global event from text.
        first = torch.arange(spans.shape[1], device=text.device)[None] == 0
        fallback = ~valid.any(1, keepdim=True) & first
        valid = valid | fallback
        full = torch.stack((torch.zeros_like(lengths), lengths), -1)
        spans = torch.where(fallback[..., None], full[:, None], spans)
        events = torch.where(fallback[..., None], text[:, None], inputs["events"].to(text))
        known = inputs["goal_mask"].to(text.device) & valid[..., None] & ~fallback[..., None]
        goals = inputs["goals"].to(text).masked_fill(~known, 0)
        count = valid.sum(1, keepdim=True)
        index = torch.arange(spans.shape[1], device=text.device)[None] / count
        features = torch.stack((index, count.expand_as(index) / 4, lengths[:, None].expand_as(index) / 120), -1)
        x = self.text(events) + self.text(text)[:, None] + self.start(inputs["start"].to(text))[:, None]
        x = x + self.context(torch.cat((features, goals, known.float()), -1))
        x = self.sequence(x, src_key_padding_mask=~valid)
        mu, log_std = self.parameters_out(x).float().chunk(2, -1)
        log_std = log_std.clamp(-3, 1)
        sample = mu + log_std.exp() * torch.randn(mu.shape, device=text.device, generator=generator)
        duration = sample[..., 4].masked_fill(~valid, -torch.inf).softmax(-1)
        # Nonnegative travel and excursion. Explicit requested displacements take priority.
        physical = sample * self.scale
        motion = torch.cat((physical[..., :3], physical[..., 3:4].clamp_min(0)), -1)
        motion = torch.where(known, goals, motion)
        vector = torch.cat((motion, duration[..., None], physical[..., 5:7], physical[..., 7:].clamp_min(0)), -1)
        result = dict(inputs, spans=spans, events=events, goal_mask=known,
                      coarse=vector.masked_fill(~valid[..., None], 0))
        if target is None:
            return result, None
        _, frac = geometry(lengths, spans, target.shape[1])
        ref = phase_features(target, lengths, spans, frac) / self.scale
        # Log duration fractions become normalized positive durations at sampling.
        ref[..., 4] = ref[..., 4].clamp_min(1e-5).log()
        nll = .5 * ((mu - ref) * (-log_std).exp()).square() + log_std
        return result, masked(nll, valid[..., None])
