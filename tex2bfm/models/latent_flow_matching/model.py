"""Match a text-conditioned velocity field from Gaussian noise to motion latents."""

from dataclasses import dataclass, fields
import math
from typing import ClassVar

import torch

from tex2bfm.models.latent_diffusion.model import LatentMotionBackbone, clip_mean, interval_frames, mix_predictions


CHECKPOINT_FORMAT = "latent_flow_matching_v1"


@dataclass(frozen=True)
class FlowConfig:
    width: int = 512
    heads: int = 8
    root_layers: int = 4
    motion_layers: int = 8
    ff_dim: int = 2048
    max_steps: int = 256
    fps: float = 30.
    variant: str = "B"
    phase_conditioning: ClassVar[bool] = False

    def __post_init__(self):
        if self.variant not in ("A", "B", "C", "D"):
            raise ValueError("variant must be A, B, C or D")
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is int and (type(value) is not int or value < 1):
                raise ValueError(f"{field.name} must be a positive integer")
        if self.width < 2 or self.width % self.heads:
            raise ValueError("Invalid attention width or head count")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("fps must be finite and positive")


@dataclass
class FlowSample:
    latent: torch.Tensor
    root: torch.Tensor | None
    root_conditional: torch.Tensor | None
    root_unconditional: torch.Tensor | None


class LatentFlowMatching(LatentMotionBackbone):
    def forward(self, state, time, condition, lengths, *, disable_plan=False, context=None):
        # Express continuous time on the same embedding scale as the DDPM baseline.
        return super().forward(state, 1000 * time, condition, lengths, disable_plan=disable_plan, context=context)

    def text_condition(self, text, *, dropped=None, guided=False):
        condition = self.text_projection(text)
        if dropped is not None:
            condition = torch.where(dropped[:, None], self.null_text.to(condition.dtype), condition)
        if guided:
            condition = torch.cat((self.null_text.expand_as(condition), condition))
        return condition, None

    def loss(self, batch, *, cfg_dropout=.1, generator=None, command_loss=None, decoded_loss=None,
             return_clip_flow=False, **text_options):
        latent, lengths = batch["latent"], batch["lengths"]
        frames = interval_frames(lengths, latent.shape[1], self.compression)
        mask = frames > 0
        clean = (latent - self.latent_mean) / self.latent_std
        time = torch.rand(len(latent), device=latent.device, generator=generator)
        noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
        state = torch.lerp(noise, clean, time[:, None, None].to(clean.dtype))
        target = clean - noise
        dropped = torch.rand(len(latent), device=latent.device, generator=generator) < cfg_dropout
        condition, context = self.text_condition(batch["text"], dropped=dropped, **text_options)
        velocity, root = self(state, time, condition, lengths, context=context)
        flow = clip_mean((velocity - target).square(), mask)
        losses = {"flow": flow.mean()}
        if return_clip_flow:
            losses["clip_flow"] = flow.detach()
        total = losses["flow"]
        if root is not None:
            losses.update(self.root_losses(root, batch["root"], frames, mask))
            total = total + .25 * losses["root"] + .10 * (losses["xy"] + losses["yaw"])
        if decoded_loss is not None or self.config.variant == "D":
            endpoint = state + (1 - time[:, None, None]) * velocity
            prediction = endpoint * self.latent_std + self.latent_mean
            if decoded_loss is not None:
                extra, terms = decoded_loss(prediction, batch, time)
                return total + extra, {**losses, **terms}
            if command_loss is None:
                raise ValueError("Variant D requires the FB command loss")
            commands, delta = command_loss(prediction, batch)
            losses.update(z=(time * commands).mean(), delta_z=(time * delta).mean())
            total = total + .10 * losses["z"] + .05 * losses["delta_z"]
        return total, losses

    @torch.no_grad()
    def sample(self, text, lengths, *, steps=50, guidance=1., generator=None, disable_plan=False,
               phase_text=None, phase_boundaries=None, **text_options):
        """Integrate velocities with Euler, optionally mixing [batch, phases, dim] captions.

        Boundaries are in frames. Qwen tokens and masks follow the full batch, then
        one batch per phase, padded to the same token length.
        """
        if text.ndim != 2 or text.shape[1] != self.text_dim:
            raise ValueError(f"Expected a batch of {self.text_dim}-dimensional text vectors")
        if (lengths.ndim != 1 or len(lengths) != len(text) or not len(lengths)
                or lengths.is_floating_point() or lengths.is_complex() or lengths.dtype == torch.bool):
            raise ValueError(f"Expected one integer horizon per text in [1, {self.config.max_steps}]")
        lengths = lengths.long()
        if not ((lengths >= 1) & (lengths <= self.config.max_steps)).all():
            raise ValueError(f"Expected one integer horizon per text in [1, {self.config.max_steps}]")
        if type(steps) is not int or steps < 1 or not math.isfinite(guidance) or guidance < 1:
            raise ValueError("Expected positive Euler steps and finite CFG >= 1")
        text = text.to(self.latent_mean)
        lengths = lengths.to(text.device)
        tokens = math.ceil(int(lengths.max()) / self.compression)
        mask = (interval_frames(lengths, tokens, self.compression) > 0)[..., None]
        state = torch.randn((len(text), tokens, self.latent_dim), device=text.device, generator=generator)
        state = state.masked_fill(~mask, 0)
        guided = guidance > 1
        captions, transitions = self.mix_inputs(text, lengths, tokens, guidance, phase_text, phase_boundaries)
        condition, context = self.text_condition(captions, guided=guided, **text_options)
        copies = len(condition) // len(text)
        horizons = lengths.repeat(copies) if copies > 1 else lengths

        def predict(time):
            inputs = state.repeat(copies, 1, 1) if copies > 1 else state
            times = inputs.new_full((len(inputs),), time)
            return self(inputs, times, condition, horizons, disable_plan=disable_plan, context=context)

        for step in range(steps):
            velocity, _ = predict(step / steps)
            if transitions is not None:
                velocity = mix_predictions(velocity, transitions)
            elif guided:
                uncond, cond = velocity.chunk(2)
                velocity = uncond + guidance * (cond - uncond)
            state = state + velocity / steps

        root = root_cond = root_uncond = None
        if self.root_head is not None:
            _, root = predict(1.)
            if transitions is not None:
                # As in DDIM, report only the full-prompt head on the shared state.
                root = root_cond = root[:len(text)]
            elif guided:
                root_uncond, root_cond = root.chunk(2)
                root = root_uncond + guidance * (root_cond - root_uncond)
            else:
                root_cond = root
        latent = (state * self.latent_std + self.latent_mean).masked_fill(~mask, 0)
        return FlowSample(latent, root, root_cond, root_uncond)
