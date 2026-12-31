"""Read whole clips, build pelvis targets, and prepare FB commands or VAE latents."""

from functools import partial
import math

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from tex2bfm.data.generator import open_generator_datasets
from tex2bfm.data.transitions import collate_online, reencode_batch
from tex2bfm.physics.reference.rotations import heading_quaternion, quaternion_conjugate, rotate_vectors
from tex2bfm.evaluation.compare import signed_heading
from .model import clip_mean


def open_datasets(manifest, max_steps, *, include_text_features=False, show_progress=False):
    train, val, physical = open_generator_datasets(manifest, max_steps + 1,
                                                   include_text_features=include_text_features,
                                                   show_progress=show_progress)
    for dataset in (train, val):
        dataset.records = [record for record in dataset.records if 1 <= record.z_length <= max_steps]
        if not len(dataset):
            raise ValueError(f"No {dataset.split} clips fit {max_steps} transitions")
        missing = {record.shard for record in dataset.records} - physical
        if missing:
            raise ValueError(f"Latent diffusion requires HumEnv poses. Missing from {min(missing)}")
    return train, val


def root_targets(qpos, compression, fps, root_start):
    """Average velocities and endpoint height per model token, in HumEnv coordinates."""
    root = qpos[:, root_start:root_start + 7]
    xyz, rotation = root[:, :3], root[:, 3:7]
    base = np.full(4, .5)
    heading = heading_quaternion(rotation[0], base)
    local_xyz = rotate_vectors(quaternion_conjugate(heading), xyz - xyz[0])
    yaw = np.deg2rad(signed_heading(rotation))
    nodes = np.r_[np.arange(0, len(root) - 1, compression), len(root) - 1]
    duration = np.diff(nodes) / fps
    xy = np.diff(local_xyz[nodes, :2], axis=0) / duration[:, None]
    omega = np.diff(yaw[nodes]) / duration
    return torch.from_numpy(np.column_stack((xy, omega, xyz[nodes[1:], 2])).astype(np.float32))


def collate_clips(samples, *, max_steps, compression, fps, root_start, nq, reference_collator=None,
                  reference_max_samples=None):
    for sample in samples:
        length = sample["z_length"] + 1
        qpos = sample["qpos"]
        if (len(sample["observation"]) != length or qpos.shape != (length, nq)
                or not np.isfinite(qpos).all()):
            raise ValueError(f"{sample['record_id']}: expected {length} aligned finite HumEnv states")
    cached_text = "ctxt_qwen" in samples[0]
    batch = collate_online(samples, max_steps, compression, include_text_features=cached_text)
    if cached_text:
        batch["text"] = [sample["text"] for sample in samples]
    batch["record_ids"] = [sample["record_id"] for sample in samples]
    batch["dataset_v2"] = [sample.get("dataset_v2", False) for sample in samples]
    batch["lengths"] = batch["mask"].sum(dim=1)
    batch["root"] = pad_sequence([
        root_targets(sample["qpos"], compression, fps, root_start) for sample in samples
    ], batch_first=True)
    if reference_collator is not None:
        reference_collator.add_generator_targets(batch, samples, max_samples=reference_max_samples)
    return batch


def apply_at_clip_length(operation, sequences, input_sizes, output_sizes):
    """Run each exact temporal length separately to preserve GroupNorm statistics."""
    groups = {}
    for index, (input_size, output_size) in enumerate(zip(input_sizes, output_sizes)):
        groups.setdefault((input_size, output_size), []).append(index)
    results = [None] * len(sequences)
    for (input_size, output_size), indices in groups.items():
        values = operation(sequences[indices, :input_size])
        if values.shape[1] != output_size:
            raise ValueError(f"Unexpected VAE output length {values.shape[1]}, expected {output_size}")
        for index, value in zip(indices, values.unbind(0)):
            results[index] = value
    return pad_sequence(results, batch_first=True)


class MotionCodec:
    def __init__(self, fb, vae, vae_config, device, fb_batch_size=4096):
        self.fb = fb
        self.vae = vae
        self.device = device
        z_dim = fb.cfg.archi.z_dim
        if vae is None:
            self.compression = 1
            self.latent_dim = z_dim
        else:
            self.compression = vae_config.get("stride_t", 2) ** vae_config["down_t"]
            self.latent_dim = vae.latent_dim
            if vae_config["input_width"] != z_dim:
                raise ValueError("VAE input width differs from the FB command width")
        self.z_std = torch.ones(z_dim, device=device)
        self.delta_std = torch.ones_like(self.z_std)
        self.fb_batch_size = fb_batch_size

    def _sizes(self, lengths):
        tokens = [math.ceil(length / self.compression) for length in lengths]
        return tokens, [n * self.compression for n in tokens]

    @torch.no_grad()
    def prepare(self, batch):
        encoded = reencode_batch(batch, self.fb, self.device, self.fb_batch_size)
        z = encoded["fb_traj_embedding"]
        latent = z
        if self.vae is not None:
            tokens, padded = self._sizes(batch["lengths"].tolist())
            posterior_mean = self.vae.ae_encode if self.vae.ae else lambda x: self.vae.encode(x)[1].loc
            latent = apply_at_clip_length(posterior_mean, z, padded, tokens)
            if not torch.isfinite(latent).all():
                raise ValueError("Frozen VAE produced non-finite motion latents")
        prepared = {
            "latent": latent,
            "z": z,
            "lengths": batch["lengths"].to(self.device),
            "root": batch["root"].to(self.device),
        }
        for key in ("reference", "reference_mask", "initial_state"):
            if key in batch:
                prepared[key] = batch[key].to(self.device, non_blocking=True)
        return prepared

    def decode(self, latent, lengths):
        with torch.autocast(self.device.type, enabled=False):
            z = latent.float()
            if self.vae is not None:
                tokens, padded = self._sizes(lengths)
                z = apply_at_clip_length(self.vae.decode, z, tokens, padded)
            return self.fb.project_z(z[:, :max(lengths)])

    def command_loss(self, latent, batch):
        return self.context_losses(self.decode(latent, batch["lengths"].tolist()), batch)

    def context_losses(self, predicted, batch):
        lengths = batch["lengths"]
        target = batch["z"][:, :predicted.shape[1]]
        valid = torch.arange(predicted.shape[1], device=predicted.device) < lengths[:, None]
        error = predicted - target
        z = F.smooth_l1_loss(error / self.z_std, torch.zeros_like(error), reduction="none")
        delta = error.diff(dim=1)
        dz = F.smooth_l1_loss(delta / self.delta_std, torch.zeros_like(delta), reduction="none")
        return clip_mean(z, valid), clip_mean(dz, valid[:, 1:] & valid[:, :-1])


def make_collator(codec, config, schema, *, reference_collator=None, reference_max_samples=None):
    return partial(collate_clips, max_steps=config.max_steps, compression=codec.compression,
                   fps=config.fps, root_start=schema.root_joint.qpos_start, nq=schema.nq,
                   reference_collator=reference_collator, reference_max_samples=reference_max_samples)


def humenv_schema(env, fps):
    import mujoco

    from tex2bfm.physics.reference.schema import build_reference_schema

    physics = env.unwrapped
    actual_fps = 1 / (physics.model.opt.timestep * physics.action_repeat)
    if not math.isclose(actual_fps, fps):
        raise ValueError(f"Configured FPS {fps} differs from HumEnv FPS {actual_fps}")
    return build_reference_schema(physics.model, mujoco)


def validate_vae_paths(space, vae_checkpoint, vae_config):
    if space == "z":
        if vae_checkpoint is not None or vae_config is not None:
            raise ValueError("Omit --vae-checkpoint and --vae-config for --space z")
    elif space == "m":
        if vae_checkpoint is None or vae_config is None:
            raise ValueError("Motion space m requires --vae-checkpoint and --vae-config")
    else:
        raise ValueError(f"Unknown motion space {space!r}; expected 'm' or 'z'")


def codec_hashes(fb_source, vae_checkpoint, vae_config, *, space="m"):
    from tex2bfm.artifacts import file_sha256

    validate_vae_paths(space, vae_checkpoint, vae_config)
    hashes = {
        "fb_weights": file_sha256(fb_source / "model.safetensors"),
        "fb_config": file_sha256(fb_source / "config.json"),
    }
    if space == "m":
        hashes.update(vae_weights=file_sha256(vae_checkpoint), vae_config=file_sha256(vae_config))
    return hashes


def load_codec(fb_source, vae_checkpoint, vae_config, device, fb_batch_size=4096, *, space="m"):
    from tex2bfm.physics.controller import load_fb

    validate_vae_paths(space, vae_checkpoint, vae_config)
    fb = load_fb(fb_source, device)
    if space == "z":
        return MotionCodec(fb, None, None, device, fb_batch_size)

    from tex2bfm.models.vae.checkpoint import load_vae

    vae, config = load_vae(vae_checkpoint, vae_config, device)
    return MotionCodec(fb, vae, config, device, fb_batch_size)
