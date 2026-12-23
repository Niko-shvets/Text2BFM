"""G2 supervision in physical units on the denoised plan. No reference enters the sampler."""
import math

import torch
from torch.nn import functional as F

from .losses import PLAN_STRIDE, plan_loss


def masked(values, mask):
    """Mean over labeled entries, including the empty (differentiable zero) case."""
    return values.masked_fill(~mask, 0).sum() / mask.expand_as(values).sum().clamp_min(1)


def geometry(lengths, spans, count):
    left = PLAN_STRIDE * torch.arange(count, device=lengths.device)
    right = torch.minimum(left + PLAN_STRIDE, lengths[:, None])
    dt = (right - left).clamp_min(0)
    start, stop = spans.unbind(-1)
    overlap = (torch.minimum(right[:, None], stop[..., None])
               - torch.maximum(left, start[..., None])).clamp_min(0)
    # Integrate partial intervals exactly, including the short last stride.
    frac = overlap / dt[:, None].clamp_min(1)
    return dt, frac


def phase_features(plan, lengths, spans, frac):
    """Per event: dx, dy, yaw, distance, duration fraction, wrist peaks and joint excursion."""
    delta = torch.diff(plan[..., :3], dim=1, prepend=torch.zeros_like(plan[:, :1, :3]))
    step = torch.cat((delta, delta[..., :2].norm(dim=-1, keepdim=True)), -1)
    motion = (frac[..., None] * step[:, None]).sum(2)
    duration = (spans[..., 1] - spans[..., 0]).clamp_min(0) / lengths[:, None]
    inside = frac > 0
    # A node can lie past the end of a phase. Clip its linear segment to
    # the phase before taking extrema. P has no local pose at frame zero.
    pose = plan[:, None, :, 4:19]
    previous = torch.cat((pose[:, :, :1], pose[:, :, :-1]), 2)
    left = PLAN_STRIDE * torch.arange(plan.shape[1], device=plan.device)
    dt = (lengths[:, None] - left).clamp(1, PLAN_STRIDE)
    start = ((spans[..., :1] - left) / dt[:, None]).clamp(0, 1)
    lo = torch.lerp(previous, pose, start[..., None])
    hi = torch.lerp(previous, pose, (start + frac)[..., None])

    def heights(x):
        return x[..., [5, 8]] - x[..., 2:3]

    peak = torch.maximum(heights(lo), heights(hi)).masked_fill(~inside[..., None], -1e4).amax(2)
    maximum = torch.maximum(lo, hi).masked_fill(~inside[..., None], -1e4).amax(2)
    minimum = torch.minimum(lo, hi).masked_fill(~inside[..., None], 1e4).amin(2)
    amplitude = (maximum - minimum).amax(-1, keepdim=True)
    features = torch.cat((motion, duration[..., None], peak, amplitude), -1)
    return features.masked_fill(~inside.any(-1, keepdim=True), 0)


def attributes(features):
    """Positive margins denote travel, turns and wrist lifts measured in the reference."""
    x, _, yaw, _, _, left, right, _ = features.unbind(-1)
    scale = math.radians(30)
    return torch.stack((x / .35, -x / .35, yaw / scale, -yaw / scale,
                        (left - .02) / .2 + 1, (right - .02) / .2 + 1), -1) - 1


def event_losses(predicted, target, valid):
    pred, ref = attributes(predicted), attributes(target)
    present = ref >= 0
    # Positive labels must clear the threshold. Penalize spurious events only
    # when the reference is safely below it.
    mask = valid[..., None] & (present | (ref < -.25))
    presence = masked(F.smooth_l1_loss(pred.sigmoid(), ref.clamp(-3, 3).sigmoid(), reduction="none")
                      + .25 * F.relu(.1 - torch.where(present, pred, -pred)), mask)
    # Kinematically grounded alternatives: forward/back, left/right turns and hands.
    opposite = [1, 0, 3, 2, 5, 4]
    clear = valid[..., None] & present & (ref[..., opposite] < -.25)
    contrast = masked(F.relu(.5 - pred + pred[..., opposite]), clear)
    # Adjacent phases with distinct actions must favor their own event over the
    # neighbor's. A repeated action or an ambiguous label is not a negative.
    pair = (valid[:, 1:] & valid[:, :-1])[..., None]
    before = present[:, :-1] & (ref[:, 1:] < -.25)
    after = present[:, 1:] & (ref[:, :-1] < -.25)
    pair = pair & before.any(-1, keepdim=True) & after.any(-1, keepdim=True)
    difference = pred[:, :-1] - pred[:, 1:]
    order = masked(F.relu(.5 - torch.where(before, difference, -difference)), pair & (before | after))
    return dict(presence=presence, order=order, contrastive=contrast)


WEIGHTS = dict(trajectory=.15, path=.15, yaw=.2, velocity=.05, amplitude=.10,
               presence=.15, order=.10, contrastive=.05)


def g2_plan_loss(prediction, batch, time):
    base, terms = plan_loss(prediction, batch, time)
    target, lengths, spans = batch["latent"], batch["lengths"], batch["target_spans"]
    dt, frac = geometry(lengths, spans, target.shape[1])
    use = (time[:, None] >= .5) & (time[:, None] <= .95)
    nodes = (dt > 0) & use
    valid = (spans[..., 1] > spans[..., 0]) & use
    ref = phase_features(target, lengths, spans, frac)
    pred = phase_features(prediction, lengths, spans, frac)
    delta = prediction[..., :3] - target[..., :3]
    speed = torch.diff(delta, dim=1, prepend=torch.zeros_like(delta[:, :1])) * (30 / dt.clamp_min(1))[..., None]

    def error(diff, mask):
        return masked(F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none"), mask)

    extra = dict(trajectory=error(delta[..., :2], nodes[..., None]),
                 path=error(pred[..., 3] - ref[..., 3], valid),
                 yaw=error(delta[..., 2], nodes),
                 velocity=error(speed, nodes[..., None]),
                 amplitude=error(pred[..., 7] - ref[..., 7], valid),
                 **event_losses(pred, ref, valid))
    return base + sum(WEIGHTS[k] * term for k, term in extra.items()), {**terms, **extra}
