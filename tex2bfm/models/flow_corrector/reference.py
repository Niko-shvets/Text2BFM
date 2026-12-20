"""Align known motion targets and make baselines without crossing clip boundaries."""

import numpy as np
import torch

from tex2bfm.physics.reference.rotations import quaternion_conjugate, quaternion_multiply, rotate_vectors


def heading(rotation):
    """Absolute HumEnv heading in radians, before temporal unwrapping."""
    semantic = quaternion_multiply(rotation, quaternion_conjugate(np.full(4, .5)))
    forward = rotate_vectors(semantic, np.array([1., 0., 0.]))
    return np.arctan2(forward[..., 1], forward[..., 0])


def local_error(xy, yaw, target_xy, target_yaw):
    dx, dy = np.moveaxis(target_xy - xy, -1, 0)
    angle = target_yaw - yaw
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c * dx + s * dy, c * dy - s * dx, np.sin(angle), np.cos(angle),
                     angle / np.pi), axis=-1).astype(np.float32)


@torch.no_grad()
def encode_plan(codec, observations, window):
    """Return one projected command per transition, optionally through a frozen VAE."""
    if window < 1:
        raise ValueError("Command window must be positive")
    fb = codec.fb
    obs = torch.as_tensor(observations, device=codec.device, dtype=torch.float32)
    if obs.ndim != 2 or obs.shape[1] != fb.cfg.obs_dim or len(obs) < 2 or not torch.isfinite(obs).all():
        raise ValueError("Expected finite [T+1, obs_dim] reference observations")
    if window == 1:
        z = fb.goal_inference(next_obs=obs[1:])
    else:
        raw = fb.backward_map(obs[1:])
        z = fb.project_z(torch.stack([raw[t:t + window].mean(0) for t in range(len(raw))]))
    tokens = None
    if codec.vae is not None:
        # Match the codec's posterior mean and replicate only the final partial token.
        n = len(z)
        padded = torch.cat([z, z[-1:].expand((-n) % codec.compression, -1)])[None]
        vae = codec.vae
        tokens = (vae.ae_encode(padded) if vae.ae else vae.encode(padded)[1].loc)[0]
        z = codec.decode(tokens[None], [n])[0]
    if z.shape != (len(obs) - 1, fb.cfg.archi.z_dim) or not torch.isfinite(z).all():
        raise ValueError("Invalid baseline commands")
    return z, tokens


def base_commands(codec, observations, window):
    return encode_plan(codec, observations, window)[0]


class CommandPlan:
    """Information available to the policy, independent of the reward targets."""

    def __init__(self, base, xy, yaw, obs=None, tokens=None):
        self.base, self.xy, self.yaw, self.obs = base, xy, yaw, obs
        self.tokens = tokens
        self.frames = base.cpu().numpy() if obs is None else obs[1:]

    @classmethod
    def from_prediction(cls, prediction, initial_xy, initial_yaw, device):
        """Interpolate signed, unwrapped root nodes in the initial HumEnv frame."""
        if "root_xy_yaw" not in prediction or "root_frames" not in prediction:
            raise ValueError("Flow correction needs a generator with a pelvis plan")
        if "phase_frames" in prediction:
            raise ValueError("Temporal Mix has no joint pelvis plan for feedback")
        base = torch.as_tensor(prediction["z"], device=device, dtype=torch.float32)
        frames = np.asarray(prediction["root_frames"])
        nodes = np.asarray(prediction["root_xy_yaw"])
        if (base.ndim != 2 or not len(base) or frames.ndim != 1 or len(frames) < 2
                or nodes.shape != (len(frames), 3) or frames[0] != 0 or frames[-1] != len(base)
                or not (np.diff(frames) > 0).all() or not np.isfinite(nodes).all()
                or not torch.isfinite(base).all()):
            raise ValueError("Invalid generated commands or root plan")
        x, y, angle = [np.interp(np.arange(len(base) + 1), frames, coord) for coord in nodes.T]
        c, s = np.cos(initial_yaw), np.sin(initial_yaw)
        xy = initial_xy + np.column_stack((c * x - s * y, s * x + c * y))
        tokens = torch.as_tensor(prediction["m"], dtype=torch.float32, device=device) if "m" in prediction else None
        return cls(base, xy, initial_yaw + angle, tokens=tokens)

    def targets(self, t, xy, yaw, frames):
        """Current error and a masked window of known commands or reference poses."""
        steps = np.arange(t + 1, t + frames + 1)
        valid = steps <= len(self.base)
        steps = np.minimum(steps, len(self.base))
        root = local_error(xy, yaw, self.xy[t], self.yaw[t])
        future = np.concatenate((self.frames[steps - 1], local_error(xy, yaw, self.xy[steps], self.yaw[steps])), axis=-1)
        return root, future, valid


class Reference:
    """Fixed mocap reward targets. Only the command plan enters policy_inputs."""

    def __init__(self, record, evaluator, codec, window, conditioning, prediction=None):
        self.codec = codec
        self.record_id = record["record_id"]
        self.length = record["z_length"]
        self.initial, self.features, _ = evaluator.reference(record, self.length)
        obs = np.asarray(record["observation"], dtype=np.float32)
        if len(obs) != self.length + 1:
            raise ValueError(f"{self.record_id}: inconsistent reference length")
        self.vel = np.asarray(record["qvel"], dtype=np.float64)
        self.positions, rotations = self.features
        xy = self.positions[:, 0, :2]
        self.yaw = np.unwrap(heading(rotations))
        if prediction is None:
            base, tokens = encode_plan(codec, obs, window)
            self.plan = CommandPlan(base, xy, self.yaw, obs if conditioning == "reference" else None, tokens)
        else:
            if conditioning != "plan" or window != 1 or len(prediction["z"]) != self.length:
                raise ValueError("Generated plans require aligned commands and plan conditioning")
            self.plan = CommandPlan.from_prediction(prediction, xy[0], self.yaw[0], codec.device)
