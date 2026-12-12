import torch
import scipy
import random
import numpy as np
from humenv import make_humenv
from gymnasium.wrappers import FlattenObservation, TransformObservation
import numpy as np


def _is_sequence_mask_key(key):
    key = str(key).lower()
    return key == "mask" or key.startswith("mask_") or key.endswith("_mask")


def _target_length(lengths, max_len):
    if not lengths:
        return 1
    target = max(lengths)
    return min(target, max_len) if max_len > 0 else target


def _select_primary_temporal_key(sample):
    fb_key = "fb_traj_embedding"
    fb_value = sample.get(fb_key)
    if isinstance(fb_value, np.ndarray) and fb_value.ndim > 1 and fb_value.shape[0] > 1:
        return fb_key

    for key, value in sample.items():
        if _is_sequence_mask_key(key):
            continue
        if isinstance(value, np.ndarray) and value.ndim > 1 and value.shape[0] > 1:
            return key

    return None

def format_params(num):
    if num >= 1e9:
        # Billions
        return f"{num / 1e9:.2f}B"
    elif num >= 1e6:
        # Millions
        return f"{num / 1e6:.2f}M"
    else:
        # Standard format
        return f"{num:,}"

def collate_padded(batch, max_len=128):
    batch_out = {}

    keys = batch[0].keys()
    for k in keys:
        first_val = batch[0][k]

        if isinstance(first_val, (str, np.str_)):
            batch_out[k] = [item[k] for item in batch]
        elif isinstance(first_val, np.ndarray) and _is_sequence_mask_key(k):
            lengths = [np.asarray(item[k]).reshape(-1).shape[0] for item in batch]
            current_max = _target_length(lengths, max_len)
            padded = torch.zeros(len(batch), current_max, dtype=torch.bool)
            for i, item in enumerate(batch):
                val = np.asarray(item[k]).reshape(-1).astype(np.bool_)
                length = min(val.shape[0], current_max)
                padded[i, :length] = torch.from_numpy(val[:length])
            batch_out[k] = padded
        elif isinstance(first_val, np.ndarray) and first_val.ndim > 1 and first_val.shape[0] > 1:
            lengths = [item[k].shape[0] for item in batch]
            current_max = _target_length(lengths, max_len)
            dim = first_val.shape[1]
            padded = torch.zeros(len(batch), current_max, dim, dtype=torch.float32)
            for i, item in enumerate(batch):
                val = item[k]
                length = min(val.shape[0], current_max)
                padded[i, :length, :] = torch.from_numpy(val[:length])
            batch_out[k] = padded
        elif isinstance(first_val, np.ndarray):
            arrs = [item[k].flatten() for item in batch]
            batch_out[k] = torch.from_numpy(np.stack(arrs))

    motion_key = _select_primary_temporal_key(batch[0])
    if motion_key is None:
        batch_out["mask"] = torch.ones(len(batch), 1, dtype=torch.bool)
        return batch_out

    lengths = [item[motion_key].shape[0] for item in batch]
    current_max = _target_length(lengths, max_len)
    mask = torch.zeros(len(batch), current_max, dtype=torch.bool)
    for i, length in enumerate(lengths):
        valid_len = min(length, current_max)
        mask[i, :valid_len] = True
    batch_out["mask"] = mask

    return batch_out

def lr_lambda_schedule(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + np.cos(np.pi * progress))

def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def get_env():
    device = "cuda:0"
    transform_obs_wrapper = lambda env: TransformObservation(
            env, lambda obs: torch.as_tensor(obs.reshape(1, -1), dtype=torch.float32, device=device), env.observation_space
        )
    env, _ = make_humenv(
        num_envs=1,
        wrappers=[FlattenObservation, transform_obs_wrapper],
        state_init="Default",
    )
    return env

def smooth_z_sequence(z_seq, sigma=2.0):
    """
    z_seq: (T, D) tensor or numpy array
    sigma: kernel size for Gaussian smoothing
    """
    is_tensor = torch.is_tensor(z_seq)
    if is_tensor:
        device = z_seq.device
        z_seq_np = z_seq.detach().cpu().numpy()
    else:
        z_seq_np = z_seq
    z_smoothed = scipy.ndimage.gaussian_filter1d(z_seq_np, sigma=sigma, axis=0)

    if is_tensor:
        return torch.from_numpy(z_smoothed).to(device).float()
    return z_smoothed
