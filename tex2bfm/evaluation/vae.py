"""Evaluate shvetsov z-VAE reconstruction under a chosen frozen FB checkpoint.

Default: cached fb_traj_embedding -> deterministic VAE reconstruction -> FB actor.
Only AMASS motions from train_vae_sem.py's validation split are evaluated.
No temporal look-ahead is added: this branch caches pointwise goal latents.
Outputs task_name/reference.npz and task_name/rollout.npz for metrics steps 00/01/02.
Use separate output directories for original/updated FB, direct/VAE and cached/reencode.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from tex2bfm.artifacts import file_sha256
from tex2bfm.models.vae.checkpoint import load_vae, reconstruct
from tex2bfm.physics.controller import BODY_NAMES, load_fb, proprio, execute_contexts, execute_context_batch


def select_validation_tasks(records, val_ratio, split_seed):
    """Reproduce training's full-buffer split, then retain its AMASS motions."""
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1")
    names = [str(record["task_name"]) for record in records]
    if len(set(names)) != len(names):
        raise ValueError("Dataset task_name values must be unique to reproduce the validation split")
    n_val = max(1, int(len(records) * val_ratio))
    indices = np.random.RandomState(split_seed).permutation(len(records))[:n_val]
    selected = [names[i] for i in indices
                if np.asarray(records[i].get("is_amass", False)).reshape(-1)[0] == True]
    if not selected:
        raise ValueError("No is_amass=True motions in the validation split")
    return selected


def save_motion(path, data, *, ids, fps, metadata, **extra):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data, joint_positions=data["body_positions"][:, ids],
            joint_names=np.array(BODY_NAMES), fps=np.float64(fps),
            timestamps=np.arange(len(data["qpos"]))/fps,
            metadata_json=np.array(json.dumps(metadata, ensure_ascii=False)), **extra)


def run(args):
    import torch
    import humenv
    import mujoco
    from tqdm.auto import tqdm
    from tex2bfm.data.hdf5 import TextMotionBuffer

    fb_path = Path(args.fb_source).expanduser().resolve()
    vae_path, cfg_path = Path(args.vae_checkpoint).expanduser().resolve(), Path(args.vae_config).expanduser().resolve()
    output = Path(args.output_root).expanduser().resolve()
    fb = load_fb(fb_path, args.device)
    vae, vae_config = load_vae(vae_path, cfg_path, args.device)
    if int(vae_config["input_width"]) != fb.cfg.archi.z_dim:
        raise ValueError("VAE input_width differs from the selected FB z_dim")
    compression = 2 ** int(vae_config.get("down_t", 3))
    # Training splits the UNFILTERED buffer. Filtering first would change membership.
    split_buffer = TextMotionBuffer(files=str(Path(args.dataset).expanduser()), keys=["is_amass"])
    validation_names = select_validation_tasks(split_buffer.storage, args.val_ratio, args.split_seed)
    n_total = len(split_buffer.storage)
    del split_buffer
    buffer = TextMotionBuffer(files=str(Path(args.dataset).expanduser()),
        keys=["qpos", "qvel", "observation", "fb_traj_embedding", "text"],
        filter_field="is_amass", filter_value=True)
    by_name = {str(record["task_name"]): record for record in buffer.storage}
    records = [by_name[name] for name in validation_names]
    if args.limit is not None:
        records = records[:args.limit]
    print(f"Validation: {len(validation_names)} AMASS motions out of "
          f"{max(1, int(n_total * args.val_ratio))} validation / {n_total} total; "
          f"evaluating {len(records)} (split seed={args.split_seed}, ratio={args.val_ratio})", flush=True)
    names = [str(record["task_name"]) for record in records]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate task_name values; choose a dataset with unique sample IDs")
    if any(not name or name in (".", "..") or any(c in name for c in ("/", "\\", ":", "\0")) for name in names):
        raise ValueError("task_name must be a single safe directory name")
    config = dict(format="z_vae_fb_eval_v1", dataset=str(Path(args.dataset).expanduser().resolve()),
        fb_source=str(fb_path), fb_sha256=file_sha256(fb_path/"model.safetensors"),
        fb_config_sha256=file_sha256(fb_path/"config.json"), vae_sha256=file_sha256(vae_path),
        vae_config_sha256=file_sha256(cfg_path), z_source=args.z_source, mode=args.mode,
        device=args.device, seed=args.seed, posterior="mean", padding="right_replicate_then_crop",
        split="validation", split_seed=args.split_seed, val_ratio=args.val_ratio,
        split_population=n_total, validation_task_names=validation_names,
        smoothing="none", context_recipe="pointwise goal latents; no future-window averaging")
    output.mkdir(parents=True, exist_ok=True)
    config_path = output/"run_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Run configuration changed; select a new output directory")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    run_signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    env = humenv.HumEnv(render_mode=None)
    counts, metrics = Counter(), []
    try:
        model = env.unwrapped.model
        if model.nu != fb.cfg.action_dim:
            raise ValueError("FB action dimension differs from HumEnv")
        fps = 1 / (model.opt.timestep * env.unwrapped.action_repeat)
        if not np.isclose(fps, 30.):
            raise ValueError("Expected 30 Hz HumEnv for this shvetsov cache")
        ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in BODY_NAMES])
        if (ids < 0).any():
            raise ValueError("HumEnv is missing SMPL22 bodies")
        scratch = mujoco.MjData(model)
        progress = tqdm(records, desc=f"z-VAE / {args.mode} / {args.z_source}", unit="motion")
        with (output/"report.jsonl").open("a", encoding="utf-8") as report:
            for record in progress:
                name = str(record["task_name"])
                row = dict(task_name=name)
                try:
                    qpos = np.asarray(record["qpos"], dtype=np.float64)
                    qvel = np.asarray(record["qvel"], dtype=np.float64)
                    observation = np.asarray(record["observation"], dtype=np.float32)
                    if (qpos.ndim != 2 or qpos.shape[1] != model.nq or len(qpos) < 2
                            or qvel.shape != (len(qpos), model.nv)
                            or observation.shape != (len(qpos), fb.cfg.obs_dim)):
                        raise ValueError("qpos/qvel/observation must describe the same T>=2 states")
                    if args.z_source == "cached":
                        z_input = np.asarray(record["fb_traj_embedding"], dtype=np.float32)
                    else:
                        with torch.inference_mode():
                            # shvetsov's cached z uses goal_inference(obs[1:]), NOT tracking_inference.
                            z_input = fb.goal_inference(next_obs=torch.as_tensor(
                                observation[1:], dtype=torch.float32, device=args.device)).detach().cpu().numpy()
                    if z_input.shape != (len(qpos)-1, fb.cfg.archi.z_dim):
                        raise ValueError("Expected T-1 contexts from observation[1:]; no silent trimming")
                    if not all(np.isfinite(x).all() for x in (qpos, qvel, observation, z_input)):
                        raise ValueError("Source states/contexts contain NaN/Inf")
                    source_digest = hashlib.sha256(b"".join(x.tobytes() for x in (
                        qpos, qvel, observation, z_input))).hexdigest()
                    directory = output/name
                    reference_path, rollout_path = directory/"reference.npz", directory/"rollout.npz"
                    if rollout_path.exists() and not reference_path.exists():
                        raise ValueError("Rollout exists without reference")
                    for existing in (reference_path, rollout_path):
                        if existing.exists():
                            with np.load(existing, allow_pickle=False) as saved:
                                metadata = json.loads(saved["metadata_json"].item())
                            if metadata["run_signature"] != run_signature or metadata["source_digest"] != source_digest:
                                raise ValueError("Cached output provenance differs; select a new output directory")
                    if rollout_path.exists():
                        row.update(metadata, status="skipped" if metadata["completed"] else "incomplete")
                    else:
                        z_reconstruction = reconstruct(vae, z_input, compression, args.device) if args.mode == "vae" else z_input.copy()
                        z_mse = float(np.mean((z_reconstruction-z_input)**2))
                        norms = np.linalg.norm(z_reconstruction, axis=-1)*np.linalg.norm(z_input, axis=-1)
                        z_cosine = float(np.mean(np.sum(z_reconstruction*z_input, axis=-1)/np.maximum(norms, 1e-8)))
                        with torch.inference_mode():
                            contexts = fb.project_z(torch.as_tensor(z_reconstruction,
                                dtype=torch.float32, device=args.device)).detach().cpu().numpy()
                        if not np.isfinite(contexts).all():
                            raise ValueError("Projected contexts contain NaN/Inf")
                        positions = []
                        for pose in qpos:
                            scratch.qpos[:] = pose
                            mujoco.mj_kinematics(model, scratch)
                            positions.append(scratch.xpos.copy())
                        text_value = np.asarray(record.get("text", "")).reshape(-1)[0]
                        text = text_value.decode("utf-8") if isinstance(text_value, bytes) else str(text_value)
                        metadata = dict(task_name=name, text=text, run_signature=run_signature,
                            source_digest=source_digest, z_source=args.z_source, mode=args.mode,
                            z_mse=z_mse, z_cosine=z_cosine, context_frames=len(contexts))
                        reference = dict(qpos=qpos, qvel=qvel, observation=observation, body_positions=np.asarray(positions))
                        directory.mkdir(parents=True, exist_ok=True)
                        if not reference_path.exists():
                            save_motion(reference_path, reference, ids=ids, fps=fps, metadata=metadata)
                        actual, execution = execute_contexts(env, fb, contexts,
                            dict(qpos=qpos[0].copy(), qvel=qvel[0].copy()), args.device, args.seed)
                        count = len(actual["qpos"])
                        error = np.linalg.norm(actual["body_positions"][:, ids]-reference["body_positions"][:count, ids], axis=-1)
                        metadata.update(execution, tracking_mpjpe_m=float(error.mean()))
                        save_motion(rollout_path, actual, ids=ids, fps=fps, metadata=metadata,
                            z=contexts, z_input=z_input, z_reconstruction=z_reconstruction)
                        row.update(metadata, status="ok" if execution["completed"] else "incomplete")
                except Exception as error:
                    row.update(status="error", error=f"{type(error).__name__}: {error}")
                counts[row["status"]] += 1
                if row["status"] != "error":
                    metrics.append({key: row[key] for key in ("z_mse", "z_cosine", "tracking_mpjpe_m")})
                report.write(json.dumps(row, ensure_ascii=False)+"\n")
                report.flush()
                progress.set_postfix(dict(counts))
    finally:
        env.close()
        summary = dict(split="validation", validation_amass=len(validation_names),
            selected=len(records), counts=dict(counts),
            metric_note="per-motion means; tracking MPJPE includes root drift and incomplete rollouts",
            means={key: float(np.mean([item[key] for item in metrics]))
                   for key in ("z_mse", "z_cosine", "tracking_mpjpe_m")} if metrics else {})
        (output/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return int(bool(counts.get("error") or counts.get("incomplete")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="HDF5 or TextMotionBuffer file list")
    parser.add_argument("--vae-checkpoint", required=True, type=Path)
    parser.add_argument("--vae-config", required=True, type=Path, help="Saved resolved vae_model_config.json")
    parser.add_argument("--fb-source", type=Path, required=True, help="Directory with model.safetensors and config.json")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--z-source", choices=("cached", "reencode"), default="cached")
    parser.add_argument("--mode", choices=("vae", "direct"), default="vae", help="direct bypasses VAE as an executor control")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--split-seed", default=42, type=int, help="Training agent.global_seed (independent of rollout --seed)")
    parser.add_argument("--val-ratio", default=0.1, type=float, help="Training Config.VAL_RATIO")
    parser.add_argument("--limit", type=int, help="Limit motions AFTER validation selection and AMASS filtering")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not 0 < args.val_ratio < 1:
        parser.error("--val-ratio must be between 0 and 1")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
