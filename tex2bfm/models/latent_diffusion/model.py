"""Predict clean VAE latents, optionally conditioning on a predicted pelvis path."""

from dataclasses import dataclass, fields
import math

import torch
from torch import nn
from torch.nn import functional as F


CHECKPOINT_FORMAT = "latent_diffusion_v1"
MIX_LOCAL_WEIGHT = .75
MIX_BLEND_TOKENS = 3


@dataclass(frozen=True)
class DenoiserConfig:
    width: int = 512
    heads: int = 8
    root_layers: int = 4
    motion_layers: int = 8
    ff_dim: int = 2048
    diffusion_steps: int = 1000
    max_steps: int = 256
    fps: float = 30.
    variant: str = "B"
    phase_conditioning: bool = False

    def __post_init__(self):
        if self.variant not in ("A", "B", "C", "D"):
            raise ValueError("variant must be A, B, C or D")
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is int and (type(value) is not int or value < 1):
                raise ValueError(f"{field.name} must be a positive integer")
        if self.width < 2 or self.width % self.heads or self.diffusion_steps < 2:
            raise ValueError("Invalid attention width, head count or diffusion steps")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("fps must be finite and positive")


def interval_frames(lengths, tokens, compression):
    starts = torch.arange(tokens, device=lengths.device) * compression
    return (lengths[:, None] - starts).clamp(0, compression)


def phase_transitions(frames, boundaries, compression):
    """Linear crossfades at phase boundaries, measured in motion frames."""
    midpoint = frames.cumsum(1) - frames / 2
    offset = midpoint[:, :, None] - boundaries[:, None, :]
    return (.5 + offset / (MIX_BLEND_TOKENS * compression)).clamp(0, 1)


def mix_predictions(predictions, transitions):
    """Combine the full caption and ordered local predictions on one shared noisy latent."""
    full, first, second, *rest = predictions.chunk(transitions.shape[-1] + 2)
    local = torch.lerp(first, second, transitions[..., :1])
    # Differences of consecutive ramps give nonnegative phase weights even for short phases.
    previous = second
    for i, current in enumerate(rest, start=1):
        local = local + (current - previous) * transitions[..., i:i + 1]
        previous = current
    return torch.lerp(full, local, MIX_LOCAL_WEIGHT)


def integrate_root(root, dt):
    """Return XY and signed yaw at the initial frame and at interval endpoints."""
    return F.pad((root[..., :3] * dt[..., None]).cumsum(dim=1), (0, 0, 1, 0))


def local_root(root, dt):
    heading = integrate_root(root, dt)[:, :-1, 2]
    sine, cosine = heading.sin(), heading.cos()
    vx, vy, omega, height = root.unbind(dim=-1)
    return torch.stack((cosine * vx + sine * vy, -sine * vx + cosine * vy, omega, height), dim=-1)


def window_displacements(path, mask, window):
    short = path[:, window:] - path[:, :-window]
    whole = path[torch.arange(len(path), device=path.device), mask.sum(dim=1)] - path[:, 0]
    return short, mask[:, window - 1:], whole


def clip_mean(values, mask):
    """Give each clip equal weight, averaging over valid times and channels."""
    values = values.flatten(2).mean(-1)
    return values.masked_fill(~mask, 0).sum(1) / mask.sum(1).clamp_min(1)


class DenoiserBlock(nn.Module):
    def __init__(self, width, heads, ff_dim):
        super().__init__()
        self.norm_attn = nn.LayerNorm(width, elementwise_affine=False)
        self.norm_ff = nn.LayerNorm(width, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_attention = None
        self.ff = nn.Sequential(nn.Linear(width, ff_dim), nn.GELU(), nn.Linear(ff_dim, width))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 4 * width))

    def forward(self, x, condition, mask, context=None):
        shift_attn, scale_attn, shift_ff, scale_ff = self.modulation(condition[:, None]).chunk(4, dim=-1)
        query = self.norm_attn(x) * (1 + scale_attn) + shift_attn
        x = x + self.attn(query, query, query, key_padding_mask=~mask, need_weights=False)[0]
        if self.cross_attention is not None:
            x = x + self.cross_attention(x, context)
        return x + self.ff(self.norm_ff(x) * (1 + scale_ff) + shift_ff)


@dataclass
class DiffusionSample:
    latent: torch.Tensor
    root: torch.Tensor | None
    root_conditional: torch.Tensor | None
    root_unconditional: torch.Tensor | None


class LatentMotionBackbone(nn.Module):
    """Text-conditioned transformer shared by the clean-latent and flow predictors."""

    def __init__(self, config, latent_dim, text_dim, compression):
        super().__init__()
        self.config = config
        self.latent_dim = latent_dim
        self.text_dim = text_dim
        self.compression = compression
        self.window = max(1, round(0.5 * config.fps / compression))
        width = config.width
        self.input = nn.Linear(latent_dim, width)
        self.position = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width))
        self.text_projection = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        self.null_text = nn.Parameter(torch.zeros(width))
        self.time_projection = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.root_blocks = nn.ModuleList(
            DenoiserBlock(width, config.heads, config.ff_dim) for _ in range(config.root_layers)
        )
        self.motion_blocks = nn.ModuleList(
            DenoiserBlock(width, config.heads, config.ff_dim) for _ in range(config.motion_layers)
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))
        # Initialize these after the shared trunk so matched seeds give A and B the same weights.
        self.root_head = None if config.variant == "A" else nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4)
        )
        self.plan_projection = nn.Linear(4, width, bias=False) if config.variant in ("B", "D") else None
        if config.phase_conditioning:
            self.phase_root = nn.Linear(width + 1, width, bias=False)
            self.phase_motion = nn.Linear(width + 1, width, bias=False)
            nn.init.zeros_(self.phase_root.weight)
            nn.init.zeros_(self.phase_motion.weight)
        for name, size in (("latent", latent_dim), ("root", 4), ("local", 4)):
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_std", torch.ones(size))
        self.register_buffer("short_std", torch.ones(3))
        self.register_buffer("whole_std", torch.ones(3))

        self.register_buffer("time_frequencies", torch.exp(
            -math.log(10000) * torch.arange(width // 2, dtype=torch.float32) / (width // 2)
        ), persistent=False)

    def mix_inputs(self, text, lengths, tokens, guidance, phase_text, phase_boundaries):
        """Stack the full batch followed by each phase batch and compute shared time masks."""
        if phase_text is None:
            if phase_boundaries is not None:
                raise ValueError("Temporal boundaries require phase_text")
            return text, None
        if (guidance != 1 or phase_text.ndim != 3 or phase_text.shape[0] != len(text)
                or phase_text.shape[1] < 2 or phase_text.shape[2] != self.text_dim):
            raise ValueError("Temporal Mix requires CFG 1 and at least two phase vectors per caption")
        count = phase_text.shape[1]
        if phase_boundaries is None:
            fractions = torch.arange(1, count, device=text.device) / count
            phase_boundaries = lengths[:, None] * fractions
        else:
            phase_boundaries = phase_boundaries.to(text)
            if (phase_boundaries.shape != (len(text), count - 1)
                    or not (phase_boundaries > 0).all()
                    or not (phase_boundaries < lengths[:, None]).all()
                    or not (phase_boundaries.diff(dim=1) > 0).all()):
                raise ValueError("Expected strictly increasing phase boundaries inside each motion")
        frames = interval_frames(lengths, tokens, self.compression)
        captions = torch.cat((text, *phase_text.to(text).unbind(1)))
        return captions, phase_transitions(frames, phase_boundaries, self.compression)

    def phase_features(self, vectors, spans, tokens):
        """Average local conditions and phase progress over each token's frame interval."""
        starts = torch.arange(tokens, device=spans.device)[None, :, None] * self.compression
        begin, end = spans[:, None].unbind(-1)
        left = torch.maximum(starts, begin)
        right = torch.minimum(starts + self.compression, end)
        overlap = (right - left).clamp_min(0)
        weights = overlap / overlap.sum(dim=-1, keepdim=True).clamp_min(1)
        progress = ((left + right) * .5 - begin) / (end - begin).clamp_min(1)
        progress = (weights * progress).sum(dim=-1, keepdim=True)
        text = self.text_projection(vectors)
        return torch.cat((weights.to(text.dtype) @ text, progress.to(text.dtype)), dim=-1)

    def forward(self, noisy, step, condition, lengths, *, disable_plan=False, local_condition=None, context=None):
        frames = interval_frames(lengths, noisy.shape[1], self.compression)
        mask = frames > 0
        starts = torch.arange(noisy.shape[1], device=noisy.device) * self.compression
        midpoint = starts + frames / 2
        duration = lengths[:, None].expand_as(frames)
        position = torch.stack((midpoint / self.config.max_steps, midpoint / duration,
                                duration / self.config.max_steps, frames / self.compression), dim=-1)
        angle = step[:, None] * self.time_frequencies
        time = F.pad(torch.cat((angle.cos(), angle.sin()), dim=-1), (0, self.config.width % 2))
        condition = condition + self.time_projection(time)
        h = self.input(noisy.masked_fill(~mask[..., None], 0)) + self.position(position)
        if local_condition is not None:
            h = h + self.phase_root(local_condition)
        for block in self.root_blocks:
            h = block(h, condition, mask, context)
        root = None
        if self.root_head is not None:
            root = (self.root_head(h).float() * self.root_std + self.root_mean).masked_fill(~mask[..., None], 0)
            if self.plan_projection is not None and not disable_plan:
                plan = local_root(root.detach(), frames / self.config.fps)
                plan = ((plan - self.local_mean) / self.local_std).masked_fill(~mask[..., None], 0)
                h = h + self.plan_projection(plan)
        if local_condition is not None:
            h = h + self.phase_motion(local_condition)
        for block in self.motion_blocks:
            h = block(h, condition, mask, context)
        return self.output(h).float().masked_fill(~mask[..., None], 0), root

    def root_losses(self, root, target, frames, mask):
        normalized = (root - target) / self.root_std
        root_loss = clip_mean(F.smooth_l1_loss(normalized, torch.zeros_like(root), reduction="none"), mask).mean()
        error_path = integrate_root(root - target, frames / self.config.fps)
        short, short_mask, whole = window_displacements(error_path, mask, self.window)
        window_error = F.smooth_l1_loss(short / self.short_std, torch.zeros_like(short), reduction="none")
        whole_error = F.smooth_l1_loss(whole / self.whole_std, torch.zeros_like(whole), reduction="none")
        has_short = short_mask.any(dim=1)
        xy = (clip_mean(window_error[..., :2], short_mask) + whole_error[:, :2].mean(1)) / (1 + has_short)
        yaw = (clip_mean(window_error[..., 2:], short_mask) + whole_error[:, 2]) / (1 + has_short)
        return dict(root=root_loss, xy=xy.mean(), yaw=yaw.mean())


class LatentDiffusion(LatentMotionBackbone):
    def __init__(self, config, latent_dim, text_dim, compression):
        super().__init__(config, latent_dim, text_dim, compression)
        t = torch.linspace(0, 1, config.diffusion_steps + 1, dtype=torch.float64)
        curve = ((t + .008) / 1.008 * math.pi / 2).cos().square()
        beta = (1 - curve[1:] / curve[:-1]).clamp(max=.999)
        self.register_buffer("alpha_bar", (1 - beta).cumprod(0).float())

    @torch.no_grad()
    def mixed_target(self, noisy, step, lengths, text, vectors, spans):
        """One teacher denoising step at the student's noise level and annotated boundaries."""
        copies = 1 + vectors.shape[1]
        captions = torch.cat((text, vectors.transpose(0, 1).flatten(0, 1)))
        prediction, _ = self(noisy.repeat(copies, 1, 1), step.repeat(copies),
                             self.text_projection(captions), lengths.repeat(copies))
        frames = interval_frames(lengths, noisy.shape[1], self.compression)
        transitions = phase_transitions(frames, spans[:, 1:, 0], self.compression)
        # A two-phase clip may share a batch with a padded third caption.
        padding = spans[:, 1:, 1] <= spans[:, 1:, 0]
        return mix_predictions(prediction, transitions.masked_fill(padding[:, None], 0))

    def loss(self, batch, *, cfg_dropout=0.1, generator=None, command_loss=None, decoded_loss=None,
             teacher=None, distill_weight=0.):
        latent, lengths = batch["latent"], batch["lengths"]
        frames = interval_frames(lengths, latent.shape[1], self.compression)
        mask = frames > 0
        clean = (latent - self.latent_mean) / self.latent_std
        step = torch.randint(len(self.alpha_bar), (len(latent),), device=latent.device, generator=generator)
        noise = torch.randn(latent.shape, device=latent.device, generator=generator)
        dropped = torch.rand(len(latent), device=latent.device, generator=generator) < cfg_dropout
        condition = self.text_projection(batch["text"])
        condition = torch.where(dropped[:, None], self.null_text.to(condition.dtype), condition)
        alpha = self.alpha_bar[step]
        noisy = alpha.sqrt()[:, None, None] * clean + (1 - alpha).sqrt()[:, None, None] * noise
        local_condition = None
        if self.config.phase_conditioning and "phase_spans" in batch:
            local_condition = self.phase_features(batch["phase_vectors"], batch["phase_spans"], latent.shape[1])
            local_condition = local_condition.masked_fill(dropped[:, None, None], 0)
        teacher_prediction = None
        if teacher is not None:
            spans = batch["phase_spans"]
            annotated = (spans[..., 1] > spans[..., 0]).sum(1) >= 2
            selected = (annotated & ~dropped).nonzero(as_tuple=True)[0]
            if len(selected):
                teacher_prediction = teacher.mixed_target(
                    noisy[selected], step[selected], lengths[selected], batch["text"][selected],
                    batch["phase_vectors"][selected], spans[selected],
                )
        prediction, root = self(noisy, step, condition, lengths, local_condition=local_condition)
        losses = {"m": clip_mean((prediction - clean).square(), mask).mean()}
        total = losses["m"]
        if teacher is not None:
            losses["distill_fraction"] = prediction.new_tensor(len(selected) / len(prediction))
            losses["distill"] = prediction.new_zeros(())
            if teacher_prediction is not None:
                error = (prediction[selected] - teacher_prediction).square()
                losses["distill"] = clip_mean(error, mask[selected]).mean()
                total = total + distill_weight * losses["distill"]
        if root is not None:
            losses.update(self.root_losses(root, batch["root"], frames, mask))
            total = total + .25 * losses["root"] + .10 * (losses["xy"] + losses["yaw"])
        if decoded_loss is not None:
            extra, terms = decoded_loss(prediction * self.latent_std + self.latent_mean, batch, alpha)
            total = total + extra
            losses.update(terms)
        elif self.config.variant == "D":
            if command_loss is None:
                raise ValueError("Variant D needs the frozen VAE/FB command loss")
            commands, velocity = command_loss(prediction * self.latent_std + self.latent_mean, batch)
            losses.update(z=(alpha * commands).mean(), delta_z=(alpha * velocity).mean())
            total = total + .10 * losses["z"] + .05 * losses["delta_z"]
        return total, losses

    @torch.no_grad()
    def sample(self, text, lengths, *, steps=50, guidance=1., generator=None, disable_plan=False,
               phase_text=None, phase_vectors=None, phase_boundaries=None):
        """DDIM with optional Mix boundaries [batch, phases - 1] in transition frames."""
        if (lengths.ndim != 1 or len(lengths) != len(text) or not len(lengths)
                or lengths.is_floating_point() or not ((lengths >= 1) & (lengths <= self.config.max_steps)).all()):
            raise ValueError(f"Expected one integer horizon per text in [1, {self.config.max_steps}]")
        if not 1 <= steps <= len(self.alpha_bar) or not math.isfinite(guidance) or guidance < 1:
            raise ValueError("Expected 1..diffusion_steps DDIM steps and finite CFG >= 1")
        text = text.to(device=self.latent_mean.device, dtype=self.latent_mean.dtype)
        lengths = lengths.to(text.device)
        tokens = math.ceil(int(lengths.max()) / self.compression)
        noisy = torch.randn((len(text), tokens, self.latent_dim), device=text.device, generator=generator)
        captions, transitions = self.mix_inputs(text, lengths, tokens, guidance, phase_text, phase_boundaries)
        condition = self.text_projection(captions)
        guided = guidance > 1
        local_condition = None
        if phase_vectors is not None:
            if (not self.config.phase_conditioning or phase_text is not None
                    or phase_vectors.shape != (len(text), 2, self.text_dim)):
                raise ValueError("Learned phases require a phase-conditioned model and two local vectors per caption")
            middle = lengths.float() / 2
            spans = torch.stack((torch.zeros_like(middle), middle, middle, lengths), dim=-1).reshape(-1, 2, 2)
            local_condition = self.phase_features(phase_vectors.to(text), spans, tokens)
            if guided:
                local_condition = torch.cat((torch.zeros_like(local_condition), local_condition))
        if guided:
            condition = torch.cat((self.null_text.expand_as(condition), condition))
        copies = len(condition) // len(text)
        horizons = lengths.repeat(copies) if copies > 1 else lengths
        # Include the terminal step to alpha=1, including for a one-step sample.
        times = torch.linspace(len(self.alpha_bar) - 1, -1, steps + 1, dtype=torch.float64).round().long().tolist()
        root_cond = root_uncond = None
        for step, prev in zip(times, times[1:]):
            inputs = noisy.repeat(copies, 1, 1) if copies > 1 else noisy
            k = torch.full((len(inputs),), step, device=text.device, dtype=torch.long)
            clean, root = self(inputs, k, condition, horizons, disable_plan=disable_plan,
                               local_condition=local_condition)
            if phase_text is not None:
                clean = mix_predictions(clean, transitions)
                # Only the full-prompt head is logged. It does not predict execution of the mixture.
                root = root_cond = root[:len(text)] if root is not None else None
            elif guided:
                uncond, cond = clean.chunk(2)
                clean = uncond + guidance * (cond - uncond)
                if root is not None:
                    root_uncond, root_cond = root.chunk(2)
                    root = root_uncond + guidance * (root_cond - root_uncond)
            else:
                root_cond = root
            if prev < 0:
                return DiffusionSample(clean * self.latent_std + self.latent_mean, root, root_cond, root_uncond)
            alpha = self.alpha_bar[step]
            next_alpha = self.alpha_bar[prev]
            noise = (noisy - alpha.sqrt() * clean) / (1 - alpha).sqrt()
            noisy = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * noise
