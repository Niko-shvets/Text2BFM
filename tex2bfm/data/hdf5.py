import h5py
import numpy as np
from pathlib import Path
from typing import List, Dict, Union, Any
import collections
import numbers

from tqdm.auto import tqdm
from humenv.misc.motionlib import MotionBuffer, canonicalize
from torch.utils.data import Dataset


class TaskH5Dataset(Dataset):
    """Keep the task index in memory and open the HDF5 file in the reader process."""

    def __init__(self, path, records):
        self.path = Path(path)
        self.records = records
        self._file = None

    def __len__(self):
        return len(self.records)

    def group(self, record_id):
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        return self._file[record_id]

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __getstate__(self):
        return {**self.__dict__, "_file": None}


def split_motion_sources(path, records, *, val_ratio, split_seed):
    sources = sorted({record.source for record in records})
    if len(sources) < 2:
        raise ValueError(f"{path} needs at least two compatible motion sources for train/val")
    count = max(1, min(len(sources) - 1, round(len(sources) * val_ratio)))
    val_sources = set(np.random.default_rng(split_seed).choice(sources, count, replace=False))
    train = [record for record in records if record.source not in val_sources]
    val = [record for record in records if record.source in val_sources]
    return train, val


def is_sequence_mask_key(key: str) -> bool:
    key = str(key).lower()
    return key == "mask" or key.startswith("mask_") or key.endswith("_mask")


def _target_length(lengths: list[int], max_len: int) -> int:
    if not lengths:
        return 1
    target = max(lengths)
    return min(target, max_len) if max_len > 0 else target


def _select_primary_temporal_key(sample: dict[str, Any]) -> str | None:
    fb_key = "fb_traj_embedding"
    fb_value = sample.get(fb_key)
    if isinstance(fb_value, np.ndarray) and fb_value.ndim > 1 and fb_value.shape[0] > 1:
        return fb_key

    for key, value in sample.items():
        if is_sequence_mask_key(key):
            continue
        if isinstance(value, np.ndarray) and value.ndim > 1 and value.shape[0] > 1:
            return key

    return None

def safe_decode_h5(val: Any) -> Any:
    """
    Helper to safely decode h5py data to numpy/python types.
    Handles Datasets, Arrays, Bytes, and Scalars.
    """
    if isinstance(val, h5py.Dataset):
        val = val[()]

    if isinstance(val, (np.ndarray, list)):
        if isinstance(val, np.ndarray):
            if val.size > 1:
                val = val.flatten()[0]
            elif val.size == 1:
                val = val.flat[0]
        elif isinstance(val, list) and len(val) > 0:
            val = val[0]

    if isinstance(val, (bytes, np.bytes_)):
        return val.decode('utf-8', errors='ignore')

    if hasattr(val, 'item') and (np.isscalar(val) or val.ndim == 0):
        return val.item()

    return val

def _normalize_filter_value(val: Any) -> Any:
    val = safe_decode_h5(val)
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return None
        val = val.flatten()[0]
        if hasattr(val, "item"):
            val = val.item()
    return val


def load_task_based_h5(
    file: str,
    keys: List[str] | None = None,
    use_tqdm: bool = False,
    filter_field: str | None = None,
    filter_value: Any = True,
    task_names: set[str] | None = None,
):
    """
    Loads HDF5 where root keys are Task Names/Motion Names rather than 'ep_0'.
    """
    hf = h5py.File(file, "r")
    data = []

    group_keys = [key for key in hf if task_names is None or key in task_names]
    tqdm_bar = tqdm(group_keys, leave=False) if use_tqdm else None

    for key in group_keys:
        group = hf[key]
        if filter_field is not None:
            if filter_field not in group:
                if tqdm_bar is not None:
                    tqdm_bar.update()
                continue

            episode_filter_value = _normalize_filter_value(group[filter_field])
            if episode_filter_value != filter_value:
                if tqdm_bar is not None:
                    tqdm_bar.update()
                continue

        fields_to_load = keys if keys is not None else group.keys()
        ep = {}

        # --- 1. Load Data Fields ---
        for k in fields_to_load:
            if k in group:
                val = group[k]
                if isinstance(val, h5py.Dataset):
                    arr = val[()]
                    if isinstance(arr, (bytes, np.bytes_)):
                         arr = safe_decode_h5(arr)
                    elif isinstance(arr, np.ndarray) and arr.dtype.kind == 'S':
                         if arr.size == 1:
                             arr = safe_decode_h5(arr)

                    # Keep sequence masks 1D so they can be padded later like token sequences.
                    if (
                        isinstance(arr, np.ndarray)
                        and arr.ndim == 1
                        and k != 'motion_id'
                        and not np.issubdtype(arr.dtype, np.str_)
                        and not is_sequence_mask_key(k)
                    ):
                        arr = arr[None, :]

                    ep[k] = arr

        # --- 2. Load Motion ID ---
        if 'motion_id' in group:
            mid = safe_decode_h5(group['motion_id'])
            ep['motion_id'] = np.array([mid])
        else:
            ep['motion_id'] = np.array([-1])

        ep["file_name"] = file
        ep["task_name"] = key
        data.append(ep)

        if tqdm_bar is not None:
            tqdm_bar.update()

    return data

class TextMotionBuffer(MotionBuffer):
    def __init__(
        self,
        files: List[str] | str,
        base_path: str | None = None,
        keys: list[str] = ["fb_traj_embedding", "text_embedding", "text"],
        filter_field: str | None = None,
        filter_value: Any = True,
        task_names: set[str] | None = None,
    ) -> None:
        self.filter_field = filter_field
        self.filter_value = filter_value
        self.storage, motion_ids, self.file_names = [], [], []
        files = [files] if isinstance(files, str) else files

        if len(files) == 0:
            raise ValueError("MotionBuffer received no files to load.")

        for f in files:
            if f.endswith("txt"):
                with open(f, "r") as txtf:
                    h5files = [el.strip().replace(" ", "") for el in txtf.readlines()]
                episodes = []
                for h5 in tqdm(h5files, leave=False, colour='green', position=0):
                    h5 = canonicalize(h5, base_path=base_path)
                    episodes.extend(
                        load_task_based_h5(
                            h5,
                            keys=keys,
                            filter_field=filter_field,
                            filter_value=filter_value,
                            task_names=task_names,
                        )
                    )
            else:
                h5 = canonicalize(f, base_path=base_path)
                episodes = load_task_based_h5(
                    h5,
                    keys=keys,
                    use_tqdm=True,
                    filter_field=filter_field,
                    filter_value=filter_value,
                    task_names=task_names,
                )

            for ep in episodes:
                if "motion_id" in ep and ep["motion_id"].size > 0:
                    _mid = ep["motion_id"].item()
                else:
                    _mid = -1

                _e = {}
                for k in keys:
                    if k in ep:
                        _e[k] = ep[k]

                _e["motion_id"] = _mid
                _e["task_name"] = ep.get("task_name", "Unknown")

                self.storage.append(_e)
                motion_ids.append(_mid)
                self.file_names.append(str(ep["task_name"]))

        if len(self.storage) == 0:
            filter_desc = ""
            if filter_field is not None:
                filter_desc = f" for {filter_field} == {filter_value!r}"
            raise ValueError(f"MotionBuffer loaded no episodes{filter_desc}.")

        self.motion_ids = np.array(motion_ids)
        self.priorities = np.ones_like(self.motion_ids, dtype=np.float64) / len(self.motion_ids)

    def sample(self, batch_size: int = 1, max_len: int = -1) -> Dict[str, np.ndarray]:
        """
        Samples full trajectories, padding them to the max length in the batch.

        Args:
            batch_size: Number of trajectories to sample.
            max_len: If > 0, truncates trajectories to this length and pads shorter ones
                     to this length. If -1, pads to the maximum length found in the batch.

        Returns:
            Dict containing:
            - Temporal fields: (Batch, Max_Len, D)
            - Static fields: (Batch, D)
            - mask: (Batch, Max_Len) boolean mask where True indicates valid data
        """
        # 1. Select Episodes
        self.ep_ind = np.random.choice(len(self), p=self.priorities, size=batch_size, replace=True)

        batch_entries = []

        for ep_idx in self.ep_ind:
            data = self.storage[ep_idx]
            batch_entries.append(data)

        # 3. Construct Output Arrays
        result = {}
        if not batch_entries:
            return result

        # Use keys from first entry as template
        keys = batch_entries[0].keys()

        for k in keys:
            first_val = batch_entries[0][k]

            # --- Type A: Text / Strings ---
            if isinstance(first_val, (str, np.str_)):
                vals = [entry[k] for entry in batch_entries]
                result[k] = np.array(vals)

            # --- Type B: Scalars (Numbers) ---
            elif isinstance(first_val, (numbers.Number, np.number)):
                vals = [entry[k] for entry in batch_entries]
                result[k] = np.array(vals).reshape(batch_size, -1)

            # --- Type C: Numpy Arrays (Embeddings vs Trajectories) ---
            elif isinstance(first_val, np.ndarray):
                if is_sequence_mask_key(k):
                    lengths = [np.asarray(entry[k]).reshape(-1).shape[0] for entry in batch_entries]
                    target_timesteps = _target_length(lengths, max_len)
                    padded_arr = np.zeros((batch_size, target_timesteps), dtype=bool)

                    for i, entry in enumerate(batch_entries):
                        val = np.asarray(entry[k]).reshape(-1).astype(bool)
                        copy_len = min(val.shape[0], target_timesteps)
                        padded_arr[i, :copy_len] = val[:copy_len]

                    result[k] = padded_arr
                elif first_val.ndim > 1 and first_val.shape[0] > 1:
                    lengths = [entry[k].shape[0] for entry in batch_entries]
                    target_timesteps = _target_length(lengths, max_len)
                    dim = first_val.shape[1]
                    padded_arr = np.zeros((batch_size, target_timesteps, dim), dtype=first_val.dtype)

                    for i, entry in enumerate(batch_entries):
                        val = entry[k]
                        src_len = val.shape[0]
                        copy_len = min(src_len, target_timesteps)
                        padded_arr[i, :copy_len, :] = val[:copy_len]

                    result[k] = padded_arr
                else:
                    arrs = [entry[k].reshape(-1) for entry in batch_entries]
                    result[k] = np.stack(arrs)

        # 4. Create Mask
        motion_key = _select_primary_temporal_key(batch_entries[0])
        if motion_key is None:
            result['mask'] = np.ones((batch_size, 1), dtype=bool)
            return result

        motion_lengths = [entry[motion_key].shape[0] for entry in batch_entries]
        target_timesteps = _target_length(motion_lengths, max_len)
        mask = np.zeros((batch_size, target_timesteps), dtype=bool)
        for i, length in enumerate(motion_lengths):
            valid_len = min(length, target_timesteps)
            mask[i, :valid_len] = True

        result['mask'] = mask

        return result
