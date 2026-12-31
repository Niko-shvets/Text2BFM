"""Conditional flow matching for G's kinematic plan and frozen-codec motion."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from tex2bfm.models.latent_flow_cross_attention.model import GatedCrossAttention
from tex2bfm.models.latent_flow_matching.model import FlowConfig, LatentFlowMatching
from .losses import PLAN_STRIDE, plan_loss
from .g2_global import GlobalPlanner
from .g2_losses import g2_plan_loss

FORMAT = "tex2bfm_generator_g_v1"
ENCODERS = ("llm2vec_qwen", "llm2vec")
PLAN_DIM = 23
GOALS = ("dx_m", "dy_m", "yaw_rad", "path_m")


@dataclass(frozen=True)
class GeneratorConfig(FlowConfig):
    encoder: str = "llm2vec_qwen"
    stage: str = "motion"
    token_dim: int = 4096
    obs_dim: int = 358
    g2: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.g2 is not None and (self.g2 not in ("control", "a", "b", "c")
                                    or self.stage != "plan" or self.encoder != "llm2vec"):
            raise ValueError("G2 requires a LLM2Vec plan model")
        if self.encoder not in ENCODERS:
            raise ValueError(f"Unknown text encoder {self.encoder}")
        if (self.stage, self.variant) not in (("motion", "B"), ("plan", "A")):
            raise ValueError("G uses variant B for motion and A for the plan")


def align_events(spans, lengths, stride, count):
    """Fraction and local progress of each [start, end) event inside each token."""
    starts, ends = spans.unbind(-1)
    left = torch.arange(count, device=lengths.device) * stride
    right = torch.minimum(left + stride, lengths[:, None])
    lo = torch.maximum(left[None, :, None], starts[:, None])
    hi = torch.minimum(right[:, :, None], ends[:, None])
    overlap = (hi - lo).clamp_min(0)
    weights = overlap / (right - left).clamp_min(1)[..., None]
    progress = ((lo + hi) * .5 - starts[:, None]) / (ends - starts).clamp_min(1)[:, None]
    return weights, progress.masked_fill(overlap == 0, 0)


class ControlLayer(nn.Module):
    """Residual controls for a single backbone block, initially an identity update."""

    def __init__(self, config):
        super().__init__()
        self.qwen = (GatedCrossAttention(config.width, config.heads)
                     if config.encoder == "llm2vec_qwen" else None)
        self.control = nn.Linear(config.width, config.width, bias=False)
        nn.init.zeros_(self.control.weight)

    def forward(self, motion, context):
        controls, events, bias, tokens = context
        # A null key is available only for empty intervals, padding and CFG dropout.
        query = F.layer_norm(motion, (motion.shape[-1],))
        local = F.scaled_dot_product_attention(query[:, None], events[:, None], events[:, None],
                                              attn_mask=bias[:, None])[:, 0]
        update = self.control(controls + local)
        if self.qwen is not None:
            update = update + self.qwen(motion, tokens)
        return update


class Generator(LatentFlowMatching):
    def __init__(self, config, latent_dim, text_dim, compression):
        super().__init__(config, latent_dim, text_dim, compression)
        if compression < PLAN_STRIDE or compression % PLAN_STRIDE:
            raise ValueError("G needs a compression divisible by four")
        if config.stage == "plan" and (compression != PLAN_STRIDE or latent_dim != PLAN_DIM):
            raise ValueError("Expected 23 plan channels every four transitions")
        width = config.width
        self.start = nn.Sequential(nn.LayerNorm(config.obs_dim), nn.Linear(config.obs_dim, width))
        self.event_text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        self.event_features = nn.Linear(3 + 2 * len(GOALS), width)
        self.progress = nn.Linear(1, width, bias=False)
        if config.stage == "motion":
            self.plan_input = nn.Linear((2 * PLAN_DIM + 3) * compression // PLAN_STRIDE, width, bias=False)
        if config.encoder == "llm2vec_qwen":
            self.token_projection = nn.Sequential(nn.LayerNorm(config.token_dim), nn.Linear(config.token_dim, width))
        for block in (*self.root_blocks, *self.motion_blocks):
            block.cross_attention = ControlLayer(config)
        self.global_planner = GlobalPlanner(config, text_dim) if config.g2 == "c" else None

    def _controls(self, inputs, lengths, count):
        start = inputs["start"].to(self.latent_mean)
        if start.shape != (len(lengths), self.config.obs_dim) or not torch.isfinite(start).all():
            raise ValueError("Invalid initial proprio")
        spans = inputs["spans"].to(lengths.device)
        events = inputs["events"].to(start)
        if (spans.ndim != 3 or spans.shape[0] != len(start) or spans.shape[-1] != 2
                or events.shape != (*spans.shape[:2], self.text_dim)
                or (spans < 0).any() or (spans[..., 1] > lengths[:, None]).any()
                or (spans[..., 0] > spans[..., 1]).any()):
            raise ValueError("Invalid event intervals or vectors")
        weights, progress = align_events(spans, lengths, self.compression, count)
        goals = inputs["goals"].to(start)
        known = inputs["goal_mask"].to(device=start.device, dtype=torch.bool)
        if goals.shape != (*spans.shape[:2], len(GOALS)) or known.shape != goals.shape:
            raise ValueError("Goal values and masks must match events")
        ordinal = torch.arange(spans.shape[1], device=start.device).expand_as(spans[..., 0])
        features = torch.cat((spans / lengths[:, None, None], ordinal[..., None].float(),
                              goals.masked_fill(~known, 0), known.float()), dim=-1)
        valid = spans[..., 1] > spans[..., 0]
        events = self.event_text(events.masked_fill(~valid[..., None], 0)) + self.event_features(features)
        if self.global_planner is not None:
            events = events + self.global_planner.inject(inputs["coarse"] / self.global_planner.scale)
        local = self.progress((weights * progress).sum(-1, keepdim=True))
        if "plan" in inputs:
            if self.config.stage != "motion":
                raise ValueError("Plan targets cannot be input to the plan generator")
            plan = inputs["plan"].to(start)
            mask = inputs["plan_mask"].to(device=start.device, dtype=torch.bool)
            nodes = torch.arange(plan.shape[1], device=start.device) * PLAN_STRIDE
            if (plan.shape != (len(start), len(nodes), PLAN_DIM) or plan.shape != mask.shape
                    or len(nodes) > count * self.compression // PLAN_STRIDE):
                raise ValueError("Invalid plan or plan mask")
            mask = mask & (nodes[None, :, None] < lengths[:, None, None])
            points = plan.masked_fill(~mask, 0)
            xyz = points[..., :3]
            previous = F.pad(xyz[:, :-1], (0, 0, 1, 0))
            available = mask[..., :3] & F.pad(mask[:, :-1, :3], (0, 0, 1, 0), value=True)
            delta = (xyz - previous).masked_fill(~available, 0)
            pairs = torch.cat((points, mask.float(), delta), dim=-1)
            pairs = F.pad(pairs, (0, 0, 0, count * self.compression // PLAN_STRIDE - len(nodes)))
            local = local + self.plan_input(pairs.reshape(len(start), count, -1))
        return self.start(start)[:, None], local, events, weights

    def text_condition(self, text, *, inputs, control_lengths, count, dropped=None, guided=False):
        global_text, _ = super().text_condition(text, dropped=dropped, guided=guided)
        initial, local, events, weights = self._controls(inputs, control_lengths, count)
        if guided:
            initial = initial.repeat(2, 1, 1)
            local = local.repeat(2, 1, 1)
            events = events.repeat(2, 1, 1)
            weights = weights.repeat(2, 1, 1)
            dropped = torch.arange(2 * len(text), device=text.device) < len(text)
        if dropped is not None:
            local = local.masked_fill(dropped[:, None, None], 0)
            weights = weights.masked_fill(dropped[:, None, None], 0)
        empty = weights.sum(dim=-1, keepdim=True) == 0
        bias = torch.cat((weights, empty.float()), dim=-1).log()
        events = F.pad(events, (0, 0, 0, 1))
        context = None
        if self.config.encoder == "llm2vec_qwen":
            if "ctxt_qwen" not in inputs or "ctxt_mask" not in inputs:
                raise ValueError("This checkpoint requires Qwen tokens and mask")
            tokens = inputs["ctxt_qwen"].to(self.latent_mean)
            valid = inputs["ctxt_mask"].to(device=text.device, dtype=torch.bool)
            if (valid.ndim != 2 or valid.shape[0] != len(text) or not valid.any(dim=1).all()
                    or tokens.shape != (*valid.shape, self.config.token_dim)):
                raise ValueError("Invalid Qwen tokens or mask")
            tokens = self.token_projection(tokens.masked_fill(~valid[..., None], 0))
            if guided:
                tokens, valid = tokens.repeat(2, 1, 1), valid.repeat(2, 1)
            context = tokens, ~valid, dropped
        return global_text, (initial + local, events, bias, context)

    def loss(self, batch, *, cfg_dropout=.1, generator=None, return_clip_flow=False):
        inputs = batch["inputs"]
        objective = plan_loss if self.config.stage == "plan" else None
        if self.config.g2 in ("b", "c"):
            objective = g2_plan_loss
        if self.global_planner is not None:
            inputs, nll = self.global_planner(batch["text"], inputs, batch["lengths"],
                                              batch.get("coarse_generator", generator), target=batch["latent"])
        total, terms = super().loss(batch, cfg_dropout=cfg_dropout, generator=generator, inputs=inputs,
                                    decoded_loss=objective, return_clip_flow=return_clip_flow,
                                    control_lengths=batch["lengths"],
                                    count=batch["latent"].shape[1])
        if self.global_planner is not None:
            return total + .1 * nll, dict(terms, global_nll=nll)
        return total, terms

    def sample(self, text, lengths, *, inputs, steps=50, guidance=1., generator=None, temporal_mix=False):
        lengths = lengths.to(self.latent_mean.device)
        if self.global_planner is not None:
            # Keep detailed-flow noise paired with A and B at a fixed plan seed.
            coarse = None
            if generator is not None:
                coarse = torch.Generator(device=lengths.device).manual_seed(generator.initial_seed() ^ 0x674C4F42)
            inputs, _ = self.global_planner(text.to(self.latent_mean), inputs, lengths, coarse)
        count = (int(lengths.max()) + self.compression - 1) // self.compression
        phases = boundaries = None
        control_lengths = lengths
        if temporal_mix:
            spans = inputs["spans"].to(lengths.device)
            phases = inputs["events"]
            if (spans.shape != (*phases.shape[:2], 2) or phases.shape[1] < 2
                    or (spans[:, 0, 0] != 0).any() or (spans[:, -1, 1] != lengths).any()
                    or (spans[:, 1:, 0] != spans[:, :-1, 1]).any()):
                raise ValueError("Temporal Mix requires consecutive events covering the clip")
            boundaries = spans[:, :-1, 1]
            # The base sampler stacks full captions, then one batch per phase.
            # Share the start, timeline and P across branches. Qwen already encodes each caption.
            copies = 1 + phases.shape[1]
            control_lengths = lengths.repeat(copies)
            inputs = {k: v if k in ("ctxt_qwen", "ctxt_mask") else torch.cat([v] * copies)
                      for k, v in inputs.items()}
        return super().sample(text, lengths, steps=steps, guidance=guidance, generator=generator,
                              phase_text=phases, phase_boundaries=boundaries,
                              inputs=inputs, count=count, control_lengths=control_lengths)
