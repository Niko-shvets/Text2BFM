"""Predict HumEnv execution in the physical reference representation."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from tex2bfm.physics.reference import JointKind, ReferenceSchema


def masked_mean(values, mask):
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(values)
    return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def rotation_matrix(rotation):
    # As in the physics losses, the two columns are interleaved.
    columns = rotation.float().reshape(*rotation.shape[:-1], 3, 2)
    first = F.normalize(columns[..., 0], dim=-1, eps=1e-6)
    second = columns[..., 1] - (first * columns[..., 1]).sum(-1, keepdim=True) * first
    second = F.normalize(second, dim=-1, eps=1e-6)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-1)


def heading_vectors(orientation, forward_axis):
    xy = (rotation_matrix(orientation) @ forward_axis)[..., :2]
    norm = xy.norm(dim=-1, keepdim=True)
    return torch.where(norm > 1e-4, xy / norm.clamp_min(1e-4), xy.new_tensor([1, 0]))


def heading_increments(heading):
    before, after = heading[:, :-1], heading[:, 1:]
    cross = before[..., 0] * after[..., 1] - before[..., 1] * after[..., 0]
    return torch.atan2(cross, (before * after).sum(-1))


def accumulated_yaw_loss(predicted_rotation, target_rotation, mask, fps):
    # HumEnv's canonical R starts at heading +X and excludes the initial frame.
    # Removing its fixed SMPL base rotation makes column 2 the forward vector.
    forward_axis = predicted_rotation.new_tensor([0., 0., 1.])
    start = predicted_rotation.new_tensor([1., 0.]).view(1, 1, 2).expand(len(mask), -1, -1)
    predicted = torch.cat((start, heading_vectors(predicted_rotation, forward_axis)), dim=1)
    target = torch.cat((start, heading_vectors(target_rotation, forward_axis)), dim=1)
    difference = (heading_increments(predicted) - heading_increments(target)).cumsum(dim=1)
    window = max(1, round(0.5 * fps))
    # Use both accumulated yaw from the start and half-second change of heading.
    # Angles are in radians and the accumulated error stays unwrapped.
    loss = masked_mean(F.smooth_l1_loss(difference, torch.zeros_like(difference), reduction="none"), mask)
    if difference.shape[1] > window:
        short = difference[:, window:] - difference[:, :-window]
        short_mask = mask[:, window:] & mask[:, :-window]
        short_loss = masked_mean(F.smooth_l1_loss(short, torch.zeros_like(short), reduction="none"), short_mask)
        loss = (loss + short_loss) / (1 + short_mask.any())
    return loss


class RolloutReferenceModel(nn.Module):
    def __init__(self, schema: ReferenceSchema, fps: float, *, z_dim: int, width: int, depth: int,
                 attention_layers: int = 0, attention_heads: int = 4):
        super().__init__()
        if attention_layers < 0 or attention_heads < 1 or (attention_layers and width % attention_heads):
            raise ValueError("Attention depth must be nonnegative and its head count must divide width")
        self.schema, self.fps = schema, fps
        self.planar = schema.r_gen_slice("root_planar_velocity")
        self.rotation_slices = [schema.r_gen_slice("root_orientation_6d")] + [
            joint.feature_slice for joint in schema.joints if joint.kind == JointKind.BALL
        ]
        self.register_buffer("reference_mean", torch.zeros(schema.r_gen_dim))
        self.register_buffer("reference_std", torch.ones(schema.r_gen_dim))
        self.register_buffer("state_mean", torch.zeros(schema.nq + schema.nv))
        self.register_buffer("state_std", torch.ones(schema.nq + schema.nv))
        self.z_in = nn.Linear(z_dim, width)
        self.state_in = nn.Linear(schema.nq + schema.nv, width)
        self.blocks = nn.ModuleList([
            nn.Conv1d(width, width, kernel_size=3, dilation=2 ** i) for i in range(depth)
        ])
        self.attention_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=width, nhead=attention_heads, dim_feedforward=4 * width,
                dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(attention_layers)
        ])
        if self.attention_blocks:
            frequencies = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
            self.register_buffer("position_frequencies", frequencies, persistent=False)
            self.attention_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, schema.r_gen_dim + 1)

    def forward(self, z, initial_state, command_mask):
        state = ((initial_state - self.state_mean) / self.state_std).clamp(-10, 10)
        x = self.z_in(z.masked_fill(~command_mask[..., None], 0)) + self.state_in(state)[:, None]
        x = x.transpose(1, 2)
        for block in self.blocks:
            history = 2 * block.dilation[0]
            x = x + F.silu(block(F.pad(x, (history, 0))))
        x = x.transpose(1, 2)
        if self.attention_blocks:
            steps = torch.arange(x.shape[1], device=x.device)
            phase = steps[:, None] * self.position_frequencies
            positions = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)[:, :x.shape[-1]]
            x = x + positions.to(dtype=x.dtype)
            # Commands are right-padded, so valid queries cannot see padding or future commands.
            future = steps[None, :] > steps[:, None]
            for block in self.attention_blocks:
                x = block(x, src_mask=future, is_causal=True)
            x = self.attention_norm(x)
        out = self.out(x).float()
        return out[..., :-1] * self.reference_std + self.reference_mean, out[..., -1]

    def motion_losses(self, prediction, target, frame_mask, *, yaw_weight=0.0):
        pred = prediction.float().masked_fill(~frame_mask[..., None], 0)
        target = target.float().masked_fill(~frame_mask[..., None], 0)
        error = pred - target
        features = masked_mean(F.smooth_l1_loss(
            error / self.reference_std, torch.zeros_like(error), reduction="none",
        ), frame_mask)
        p = rotation_matrix(torch.stack([pred[..., span] for span in self.rotation_slices], dim=-2))
        q = rotation_matrix(torch.stack([target[..., span] for span in self.rotation_slices], dim=-2))
        rotation = masked_mean(0.5 * (p - q).square().sum(dim=(-1, -2)), frame_mask)
        # Each R frame carries the incoming displacement, including frame one.
        drift = error[..., self.planar].cumsum(dim=1) / (self.fps * 0.25)
        path = masked_mean(F.smooth_l1_loss(drift, torch.zeros_like(drift), reduction="none"), frame_mask)
        total = features + 0.1 * rotation + 0.1 * path
        losses = dict(reference_features=features, reference_rotation=rotation, reference_path=path)
        if yaw_weight > 0:
            root = self.rotation_slices[0]
            yaw = accumulated_yaw_loss(pred[..., root], target[..., root], frame_mask, self.fps)
            losses["reference_yaw"] = yaw
            total = total + yaw_weight * yaw
        return dict(reference_loss=total, **losses)

    def generator_loss(self, z, mask, time, *, reference, reference_mask, initial_state,
                       time_min, time_max, max_samples, penalize_incomplete, yaw_weight=0.0, metrics=None):
        mask = mask & reference_mask[:, :z.shape[1]]
        selected = ((time >= time_min) & (time <= time_max) & mask.any(dim=1)).nonzero().flatten()[:max_samples]
        if not selected.numel():
            if metrics is not None and yaw_weight > 0:
                metrics["reference_yaw"] = 0.0
            return z.sum() * 0
        valid = mask[selected]
        with torch.autocast(device_type=z.device.type, enabled=False):
            prediction, completion = self(z[selected].float(), initial_state[selected].float(), valid)
            losses = self.motion_losses(prediction, reference[selected, :z.shape[1]], valid, yaw_weight=yaw_weight)
            result = losses["reference_loss"]
            if metrics is not None and yaw_weight > 0:
                metrics["reference_yaw"] = losses["reference_yaw"].detach().item()
            if penalize_incomplete:
                result = result + 0.1 * masked_mean(F.softplus(-completion), valid)
        return result
