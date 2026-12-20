"""Kinematic supervision on one-step estimates of the clean plan, in metres and radians."""

import torch
from torch.nn import functional as F


PLAN_STRIDE = 4


def plan_loss(prediction, batch, time):
    target = batch["latent"]
    lengths = batch["lengths"]
    spans = batch["target_spans"]
    start, end = spans.unbind(-1)
    valid = (end > start) & (time[:, None] >= .5) & (time[:, None] <= .95)
    # Node zero has XY and relative yaw zero. Interpolate the partial final node
    # with its actual duration, including when a phase ends inside a stride.
    def delta(plan):
        points = F.pad(plan[..., :3], (0, 0, 1, 0))
        left = (spans - 1).clamp_min(0) // PLAN_STRIDE
        dt = (lengths[:, None, None] - left * PLAN_STRIDE).clamp(1, PLAN_STRIDE)
        fraction = (spans - left * PLAN_STRIDE) / dt
        i = torch.arange(len(plan), device=plan.device)[:, None, None]
        bounds = torch.lerp(points[i, left], points[i, left + 1], fraction[..., None])
        return bounds[:, :, 1] - bounds[:, :, 0]

    def reduce(errors, mask):
        per_item = errors.mean(-1).masked_fill(~mask, 0).sum(-1) / mask.sum(-1).clamp_min(1)
        return per_item.sum() / mask.any(-1).sum().clamp_min(1)

    phase = reduce(F.smooth_l1_loss(delta(prediction), delta(target), reduction="none"), valid)
    nodes = torch.arange(prediction.shape[1], device=target.device) * PLAN_STRIDE
    real = nodes < lengths[:, None]
    frames = torch.minimum(nodes + PLAN_STRIDE, lengths[:, None])
    inside = real[:, None] & (frames[:, None] > start[..., None]) & (frames[:, None] <= end[..., None])

    def peaks(plan):
        # Local XYZ order is head, left wrist, right wrist, left ankle, right ankle.
        heights = plan[..., [9, 12]] - plan[..., 6:7]
        masked = heights[:, None].masked_fill(~inside[..., None], -1e4)
        return masked.amax(2)

    peak = reduce(F.smooth_l1_loss(peaks(prediction), peaks(target), reduction="none"), valid & inside.any(-1))
    contact = reduce((prediction[..., -4:] - target[..., -4:]).square(), real & valid.any(-1, keepdim=True))
    return .2 * phase + .1 * peak + .05 * contact, dict(phase=phase, peak=peak, support=contact)
