"""Load and execute MetaMotivo FB controllers in HumEnv."""

import json
from pathlib import Path

import numpy as np


BODY_NAMES = (
    "Pelvis", "L_Hip", "R_Hip", "Torso", "L_Knee", "R_Knee", "Spine",
    "L_Ankle", "R_Ankle", "Chest", "L_Toe", "R_Toe", "Neck", "L_Thorax",
    "R_Thorax", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
)


def load_fb(path, device):
    """Normal pretrained loader; discard only training target-network tensors."""
    from tex2bfm._vendor.metamotivo.fb_cpr.huggingface import FBcprModel
    from safetensors.torch import load_file
    path = Path(path)
    weights = load_file(str(path / "model.safetensors"), device="cpu")
    active = {key: value for key, value in weights.items() if not key.startswith("_target_")}
    try:
        model = FBcprModel.from_pretrained(str(path), local_files_only=True, device="cpu")
    except (RuntimeError, ValueError):
        if len(active) == len(weights):
            raise
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        config["device"] = "cpu"
        model = FBcprModel(**config)
    # Also verifies strict active-network loading when from_pretrained is permissive.
    model.load_state_dict(active, strict=True)
    if len(active) != len(weights):
        print(f"Ignored {len(weights)-len(active)} _target_* tensors", flush=True)
    model = model.to(device).eval().requires_grad_(False)
    model.cfg.device = str(device)  # FBModel.to() can otherwise lose the CUDA index.
    return model


def proprio(observation):
    value = observation["proprio"] if isinstance(observation, dict) else observation
    value = np.asarray(value, dtype=np.float32).reshape(-1)
    if not np.isfinite(value).all():
        raise ValueError("Live observation contains NaN/Inf")
    return value


def execute_contexts(env, fb, contexts, initial_state, device, seed, *, stop_on_invalid=False,
                     feedback=None, action_fn=None):
    """One reset, one action per context, feedback from actual simulator states."""
    return execute_context_batch(
        [env], fb, np.asarray(contexts)[None], initial_state, device, seed,
        stop_on_invalid=stop_on_invalid, feedback=feedback, action_fn=action_fn,
    )[0]


def execute_context_batch(envs, fb, contexts, initial_state, device, seed, *,
                          stop_on_invalid=False, step_pool=None, feedback=None, action_fn=None):
    """Advance independent simulations, batching FB inference at each control step."""
    import torch

    if len(envs) != len(contexts) or len({id(env.unwrapped) for env in envs}) != len(envs):
        raise ValueError("Expected one independent HumEnv per sequence of contexts")
    states, observations, flags = [], [], []
    for env in envs:
        observation, _ = env.reset(seed=seed, options=initial_state)
        observations.append(proprio(observation).copy())
        data = env.unwrapped.data
        states.append(dict(qpos=[data.qpos.copy()], qvel=[data.qvel.copy()],
                           observation=[observations[-1]], body_positions=[data.xpos.copy()], action=[]))
        flags.append(dict(terminated=False, truncated=False, numerical_failure=False))

    active = list(range(len(envs)))
    with torch.inference_mode():
        for frame in range(contexts.shape[1]):
            if stop_on_invalid:
                valid = []
                for i in active:
                    if np.isfinite(contexts[i, frame]).all():
                        valid.append(i)
                    else:
                        flags[i]["numerical_failure"] = True
                active = valid
            if not active:
                break

            obs = torch.as_tensor(np.stack([observations[i] for i in active]), dtype=torch.float32, device=device)
            z = torch.as_tensor(contexts[active, frame], dtype=torch.float32, device=device)
            if feedback is not None:
                z = feedback(frame, active, obs, z)
            actions = fb.act(obs=obs, z=z, mean=True) if action_fn is None else action_fn(frame, active, obs, z)
            actions = actions.detach().cpu().numpy()
            if len(active) == 1:
                actions = actions.reshape(1, -1)
            if actions.ndim != 2 or len(actions) != len(active):
                raise ValueError(f"Unexpected shape for FB actions: {actions.shape}")

            pending = []
            parallel = step_pool is not None and len(active) > 1
            for i, action in zip(active, actions):
                if not np.isfinite(action).all():
                    if not stop_on_invalid:
                        raise ValueError("FB action contains NaN/Inf")
                    flags[i]["numerical_failure"] = True
                    continue
                env = envs[i]
                previous_time = float(env.unwrapped.data.time) if stop_on_invalid else None
                future = step_pool.submit(env.step, action) if parallel else None
                pending.append((i, action, previous_time, future))

            active = []
            for i, action, previous_time, future in pending:
                env = envs[i]
                observation, _, terminated, truncated, _ = env.step(action) if future is None else future.result()
                flags[i].update(terminated=bool(terminated), truncated=bool(truncated))
                data = env.unwrapped.data
                if stop_on_invalid:
                    live_obs = observation["proprio"] if isinstance(observation, dict) else observation
                    dt = env.unwrapped.model.opt.timestep * env.unwrapped.action_repeat
                    if (not np.isclose(data.time - previous_time, dt)
                            or not all(np.isfinite(x).all() for x in (data.qpos, data.qvel, live_obs))):
                        flags[i]["numerical_failure"] = True
                        continue
                observations[i] = proprio(observation).copy()
                trace = states[i]
                trace["action"].append(action.copy())
                trace["qpos"].append(data.qpos.copy())
                trace["qvel"].append(data.qvel.copy())
                trace["observation"].append(observations[i])
                trace["body_positions"].append(data.xpos.copy())
                if not (terminated or truncated):
                    active.append(i)

    results = []
    for trace, metadata in zip(states, flags):
        steps = len(trace["action"])
        metadata.update(completed=steps == contexts.shape[1], steps_executed=steps, contexts_requested=contexts.shape[1])
        if not stop_on_invalid:
            del metadata["numerical_failure"]
        results.append(({key: np.asarray(value) for key, value in trace.items()}, metadata))
    return results
