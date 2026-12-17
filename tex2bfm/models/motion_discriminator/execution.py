"""Train decoded commands through a frozen execution model."""

import torch
from torch.nn import functional as F

from tex2bfm.models.rollout_surrogate.model import masked_mean


def command_execution(z, z_gt, mask, batch, *, surrogate, adversary, weight=0., yaw_weight=0.,
                      penalize_incomplete=False, max_samples=None):
    """Reuse the same predicted trajectory for the paired and adversarial objectives."""
    mask = mask & batch["reference_mask"][:, :z.shape[1]].to(z.device)
    selected = mask.any(1).nonzero().flatten()[:max_samples]
    terms = dict(reference_clips=z.new_tensor(len(selected), dtype=torch.long), reference=z.new_zeros(()))
    if not len(selected):
        if adversary:
            terms.update(adversary.empty(z)[1])
        return terms["reference"], terms
    with torch.autocast(z.device.type, enabled=False):
        valid = mask[selected]
        initial = batch["initial_state"].to(z.device)[selected].float()
        target = batch["reference"].to(z.device)[selected, :z.shape[1]].float()
        fake, completion = surrogate(z[selected].float(), initial, valid)
        if weight:
            reference = surrogate.motion_losses(fake, target, valid, yaw_weight=yaw_weight)
            terms["reference"] = reference["reference_loss"]
            if penalize_incomplete:
                terms["reference"] = terms["reference"] + .1 * masked_mean(F.softplus(-completion), valid)
        total = weight * terms["reference"]
        if adversary:
            extra, metrics = adversary.loss(fake, target, valid, surrogate=surrogate,
                                            z_gt=z_gt[selected, :z.shape[1]], initial=initial)
            terms.update(metrics)
            total = total + extra
    return total, terms


def execution_loss(latent, batch, time, *, codec, surrogate, adversary, options, reference_weight=None):
    """Decode a Flow or diffusion endpoint once and apply the relevant time window."""
    lengths = batch["lengths"]
    z = codec.decode(latent, lengths.tolist())
    commands, delta = codec.context_losses(z, batch)
    mask = torch.arange(z.shape[1], device=z.device) < lengths[:, None]
    mask &= ((time >= options["time_min"]) & (time <= options["time_max"]))[:, None]
    extra, terms = command_execution(
        z, batch["z"], mask, batch, surrogate=surrogate, adversary=adversary,
        weight=options["weight"] if reference_weight is None else reference_weight,
        yaw_weight=options["yaw_weight"], penalize_incomplete=options["penalize_incomplete"],
    )
    terms.update(z=(time * commands).mean(), delta_z=(time * delta).mean())
    return .10 * terms["z"] + .05 * terms["delta_z"] + extra, terms
