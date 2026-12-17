"""Temporal motion discriminator and independent discriminator and generator losses."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm

from tex2bfm.models.rollout_surrogate.model import masked_mean, rotation_matrix
from tex2bfm.physics.reference import JointKind


class MotionDiscriminator(nn.Module):
    """Score overlapping 31- and 111-frame windows at 30 Hz."""

    def __init__(self, feature_dim, width=256):
        super().__init__()
        self.input = spectral_norm(nn.Conv1d(3 * feature_dim, width, 1))
        self.blocks = nn.ModuleList([
            spectral_norm(nn.Conv1d(width, width, 3, padding=d, dilation=d))
            for d in (1, 2, 4, 8, 16, 24)
        ])
        self.local = spectral_norm(nn.Conv1d(width, 1, 1))
        self.long_range = spectral_norm(nn.Conv1d(width, 1, 1))

    def forward(self, motion, mask):
        # Left-pad differences so a short clip never borrows a padded frame.
        x = motion.masked_fill(~mask[..., None], 0).transpose(1, 2)
        delta = F.pad(x.diff(dim=-1), (1, 0))
        acceleration = F.pad(delta.diff(dim=-1), (1, 0))
        acceleration[..., :2] = 0
        padding = ~mask[:, None]
        x = self.input(torch.cat((x, delta, acceleration), dim=1)).masked_fill(padding, 0)
        features = []
        for i, block in enumerate(self.blocks):
            x = (x + F.leaky_relu(block(x), .2)).masked_fill(padding, 0)
            features.append(x.sum(-1) / mask.sum(1, keepdim=True).clamp_min(1))
            if i == 3:
                local = self.local(x)
        scores = torch.cat((local, self.long_range(x)), dim=1).transpose(1, 2)
        return scores.masked_fill(~mask[..., None], 0), torch.stack(features, dim=1)


def adversarial_losses(discriminator, real, fake, mask):
    """Return independent graphs for D and G, with one spectral norm update per batch."""
    both = torch.cat((real.detach(), fake.detach()))
    masks = torch.cat((mask, mask))
    scores, features = discriminator(both, masks)
    positive, negative = scores.chunk(2)
    hinge = masked_mean(F.relu(1 - positive) + F.relu(1 + negative), mask)
    terms = dict(discriminator=hinge, score_real=masked_mean(positive.detach(), mask),
                 score_fake=masked_mean(negative.detach(), mask))
    if discriminator.training:
        # Keep the gradient to fake while freezing both parameters and power iteration.
        discriminator.eval().requires_grad_(False)
        try:
            scores, features = discriminator(torch.cat((real.detach(), fake)), masks)
        finally:
            discriminator.train().requires_grad_(True)
    terms["adversarial"] = -masked_mean(scores.chunk(2)[1], mask)
    target, prediction = features.chunk(2)
    terms["feature_matching"] = F.l1_loss(prediction, target.detach())
    return terms


def project_rotations(motion, schema):
    """Put mocap and surrogate rotations on the same manifold before classification."""
    result = motion.clone()
    hinges = [j.feature_start for j in schema.joints if j.kind == JointKind.HINGE]
    if hinges:
        indices = [i for start in hinges for i in (start, start + 1)]
        pairs = motion[..., indices].unflatten(-1, (-1, 2))
        result[..., indices] = F.normalize(pairs, dim=-1, eps=1e-6).flatten(-2)
    rotations = [schema.r_gen_slice("root_orientation_6d")]
    rotations.extend(j.feature_slice for j in schema.joints if j.kind == JointKind.BALL)
    for span in rotations:
        result[..., span] = rotation_matrix(motion[..., span])[..., :2].flatten(-2)
    return result
