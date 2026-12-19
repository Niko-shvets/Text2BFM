"""On-policy updates on complete HumEnv episodes, with no simulator gradients."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def advantages(rewards, values, valid, gamma, gae_lambda):
    """Time-major tensors. Invalid suffixes and episode ends have zero bootstrap."""
    gae = torch.zeros_like(values)
    next_value = next_gae = torch.zeros_like(values[0])
    for t in reversed(range(len(values))):
        td = rewards[t] + gamma * next_value - values[t]
        next_gae = (td + gamma * gae_lambda * next_gae).masked_fill(~valid[t], 0)
        gae[t] = next_gae
        next_value = values[t].masked_fill(~valid[t], 0)
    return gae[valid], (gae + values)[valid]


def update(model, optimizer, batch, *, epochs, minibatch, clip, gamma, gae_lambda):
    """Use the sampled residual, before FB projection, for both likelihoods."""
    inputs, actions, log_probs, rewards, values, valid = batch
    adv, returns = advantages(rewards, values, valid, gamma, gae_lambda)
    if len(adv) > 1:
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
    totals = torch.zeros(4, device=adv.device)
    for _ in range(epochs):
        for idx in torch.randperm(len(adv), device=adv.device).split(minibatch):
            dist, value = model(**{name: tensor[idx] for name, tensor in inputs.items()})
            log_ratio = dist.log_prob(actions[idx]) - log_probs[idx]
            ratio = log_ratio.exp()
            policy = -torch.minimum(ratio * adv[idx], ratio.clamp(1 - clip, 1 + clip) * adv[idx]).mean()
            critic = F.mse_loss(value, returns[idx])
            loss = policy + .5 * critic
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kl = (ratio - 1 - log_ratio).mean()
                clipped = ((ratio - 1).abs() > clip).float().mean()
                totals += torch.stack((policy, critic, kl, clipped)) * len(idx)
    return dict(zip(("policy", "value_loss", "approx_kl", "clip_fraction"),
                    (totals / (epochs * len(adv))).tolist()))
