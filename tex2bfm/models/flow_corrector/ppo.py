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


def update(model, optimizer, batch, *, epochs, minibatch, clip, gamma, gae_lambda, target_kl=None):
    """Likelihoods refer to raw policy samples before projection, clipping or decoding."""
    inputs, actions, log_probs, rewards, values, valid = batch
    # Each nonterminal decision spans stride frames, already discounted within the block.
    adv, returns = advantages(rewards, values, valid, gamma ** model.config.stride, gae_lambda)
    if len(adv) > 1:
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
    totals = torch.zeros(5, device=adv.device)
    with torch.no_grad():
        old_mean = model(**inputs)[0].mean
    seen = updates = 0
    stopped = False
    for _ in range(epochs):
        for idx in torch.randperm(len(adv), device=adv.device).split(minibatch):
            dist, value = model(**{name: tensor[idx] for name, tensor in inputs.items()})
            # Exact Gaussian KL over policy coordinates, shared fixed variance.
            with torch.no_grad():
                exact = .5 * ((dist.mean - old_mean[idx]) / model.config.action_std).square().sum(-1).mean()
                if target_kl is not None and updates and exact.item() > target_kl:
                    stopped = True
                    break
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
                totals += torch.stack((policy, critic, kl, clipped, exact)) * len(idx)
                seen += len(idx)
                updates += 1
        if stopped:
            break
    stats = dict(zip(("policy", "value_loss", "approx_kl", "clip_fraction", "kl_before_update"),
                     (totals / seen).tolist()))
    with torch.no_grad():
        final = model(**inputs)[0].mean
        kl = .5 * ((final - old_mean) / model.config.action_std).square().sum(-1).mean()
    return dict(stats, final_kl=kl.item(), optimizer_steps=updates, kl_stopped=stopped)
