"""Align observations and encode pointwise FB contexts."""

import math

import numpy as np


def collate_arrays(samples, max_len, compression, *, include_text_features=True):
    """Align transitions BEFORE cropping; pad text independently from motion."""
    observations = [np.asarray(sample["observation"], dtype=np.float32) for sample in samples]
    if any(obs.ndim != 2 or len(obs) < 2 or not np.isfinite(obs).all() for obs in observations):
        raise ValueError("Each motion needs T>=2 finite observation states")
    lengths = [min(len(obs)-1, max_len) for obs in observations]
    time = math.ceil(max(lengths) / compression) * compression
    shape = (len(samples), time, observations[0].shape[-1])
    batch = dict(observation=np.zeros(shape, np.float32), next_observation=np.zeros(shape, np.float32),
                 mask=np.zeros(shape[:2], bool))
    for i, (obs, length) in enumerate(zip(observations, lengths)):
        batch["observation"][i, :length] = obs[:length]
        batch["next_observation"][i, :length] = obs[1:length+1]
        batch["mask"][i, :length] = True
    if not include_text_features:
        return batch
    texts = [np.atleast_2d(np.asarray(sample["ctxt_qwen"], np.float32)) for sample in samples]
    text_length = max(len(text) for text in texts)
    batch["ctxt_qwen"] = np.zeros((len(samples), text_length, texts[0].shape[-1]), np.float32)
    batch["ctxt_mask"] = np.zeros((len(samples), text_length), bool)
    batch["vtxt"] = np.stack([np.asarray(sample["vtxt"], np.float32).reshape(-1) for sample in samples])
    for i, (sample, text) in enumerate(zip(samples, texts)):
        batch["ctxt_qwen"][i, :len(text)] = text
        mask = np.asarray(sample.get("mask_qwen", np.any(text != 0, axis=-1)), bool).reshape(-1)
        if len(mask) != len(text) or not mask.any():
            raise ValueError("mask_qwen must match text tokens and contain a valid token")
        batch["ctxt_mask"][i, :len(text)] = mask
    if "phases" in samples[0]:
        latent_length = time // compression
        starts = np.arange(latent_length) * compression
        targets = np.zeros((len(samples), latent_length, texts[0].shape[-1]), np.float32)
        weights = np.zeros((len(samples), latent_length), np.float32)
        for i, sample in enumerate(samples):
            for start, stop, vector in sample["phases"]:
                if not 0 <= start < stop <= lengths[i]:
                    raise ValueError("Phase interval falls outside the motion")
                overlap = np.maximum(0, np.minimum(starts + compression, stop) - np.maximum(starts, start))
                targets[i] += overlap[:, None] * vector
                weights[i] += overlap / (stop - start)
        norms = np.linalg.norm(targets, axis=-1, keepdims=True)
        batch["phase_target"] = targets / np.maximum(norms, 1e-8)
        batch["phase_weight"] = weights
    if not all(np.isfinite(value).all() for value in batch.values()):
        raise ValueError("Batch contains NaN/Inf")
    return batch


def collate_online(samples, max_len, compression, *, include_text_features=True):
    import torch
    arrays = collate_arrays(samples, max_len, compression, include_text_features=include_text_features)
    batch = {key: torch.from_numpy(value) for key, value in arrays.items()}
    if not include_text_features:
        batch["text"] = [sample["text"] for sample in samples]
    return batch


def reencode_batch(batch, fb, device, chunk_size):
    """FP32 pointwise goal latents; ordinary detached tensors usable by autograd."""
    import torch
    mask = batch["mask"].to(device=device, dtype=torch.bool, non_blocking=True)
    next_obs = batch["next_observation"].to(device=device, dtype=torch.float32, non_blocking=True)
    if next_obs.shape[-1] != fb.cfg.obs_dim:
        raise ValueError("Dataset observation width differs from the new FB obs_dim")
    with torch.no_grad():
        valid = next_obs[mask]
        values = torch.cat([fb.goal_inference(next_obs=chunk).float() for chunk in valid.split(chunk_size)])
        if not torch.isfinite(values).all():
            raise ValueError("New FB produced non-finite latents")
        z = torch.zeros((*mask.shape, fb.cfg.archi.z_dim), device=device, dtype=torch.float32)
        z[mask] = values
        for i, length in enumerate(mask.sum(dim=1).tolist()):
            z[i, length:] = z[i, length-1].clone()
    return {**{key: value for key, value in batch.items() if key != "next_observation"},
            "observation": batch["observation"].to(device=device, dtype=torch.float32, non_blocking=True),
            "mask": mask, "fb_traj_embedding": z}
