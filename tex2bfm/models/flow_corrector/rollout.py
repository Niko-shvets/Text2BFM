"""Batched FB inference with feedback from independent, variable-length HumEnv episodes."""

from collections import defaultdict
import math

import numpy as np
import torch

from tex2bfm.evaluation.compare import signed_heading, tail_heading
from tex2bfm.evaluation.probes import motion_metrics
from tex2bfm.physics.controller import proprio
from tex2bfm.physics.rollout import trajectory_loss
from .reference import heading


class Episode:
    def __init__(self, env, ref, evaluator, seed):
        self.env = env
        self.ref = ref
        self.evaluator = evaluator
        self.data = env.unwrapped.data
        obs, _ = env.reset(seed=seed, options=ref.initial)
        self.obs = proprio(obs).copy()
        self.yaw = ref.yaw[0]
        self.qpos = [self.data.qpos.copy()]
        self.qvel = [self.data.qvel.copy()]
        self.failed = False
        self.previous_action = None
        self.feet = [evaluator.model.geom(name).id for name in ("L_Ankle", "R_Ankle", "L_Toe", "R_Toe")]
        self.ground = evaluator.model.geom("floor").id

    def step(self, action, t, velocity_std):
        # The reference at t+1 becomes the reward target only after executing the action.
        fps = self.evaluator.fps
        foot_xy = self.data.geom_xpos[self.feet, :2].copy()
        before = self.data.time
        try:
            obs, _, terminated, truncated, _ = self.env.step(action)
        except ValueError as exc:
            if "UNSTABLE MUJOCO" not in str(exc):
                raise
            self.failed = True
            return True, {}
        if (not math.isclose(self.data.time - before, 1 / fps, abs_tol=1e-8)
                or not all(np.isfinite(v).all() for v in (self.data.qpos, self.data.qvel, obs["proprio"]))):
            self.failed = True
            return True, {}
        self.obs = proprio(obs).copy()
        self.qpos.append(self.data.qpos.copy())
        self.qvel.append(self.data.qvel.copy())
        angle = heading(self.data.qpos[self.evaluator.root_rotation])
        self.yaw += math.remainder(angle - self.yaw, 2 * math.pi)

        actual = self.data.xpos[self.evaluator.body_ids]
        target = self.ref.positions[t + 1]
        pose_error = (actual - actual[0]) - (target - target[0])
        root_error = actual[0] - target[0]
        velocity_error = (self.data.qvel - self.ref.vel[t + 1]) / velocity_std
        speed = np.linalg.norm(self.data.geom_xpos[self.feet, :2] - foot_xy, axis=1) * fps
        contacts = self.data.contact.geom
        touching = contacts[(contacts == self.ground).any(axis=1)]
        slip = np.mean(np.minimum(speed, 1.) * np.isin(self.feet, touching))
        change = 0. if self.previous_action is None else np.mean((action - self.previous_action) ** 2)
        self.previous_action = action.copy()
        terms = dict(
            pose=math.exp(-np.sum(pose_error ** 2, axis=1).mean() / .15 ** 2),
            root=math.exp(-np.sum(root_error ** 2) / .25 ** 2),
            heading=math.exp(-((self.yaw - self.ref.yaw[t + 1]) / .5) ** 2),
            velocity=math.exp(-np.mean(velocity_error ** 2)),
            slip=slip, change=change,
        )
        return terminated or truncated or t + 1 == self.ref.length, terms

    def score(self, extractor):
        qpos = np.stack(self.qpos)
        actual = self.evaluator.features(qpos)
        metrics = trajectory_loss(actual, self.ref.features, pelvis=0,
                                  numerical_failure=self.failed)
        complete = len(qpos) == self.ref.length + 1
        yaw = signed_heading(qpos[:, self.evaluator.root_rotation])
        target = np.rad2deg(self.ref.yaw - self.ref.yaw[0])
        fps = self.evaluator.fps
        plan = self.ref.plan
        planned = np.rad2deg(plan.yaw - self.ref.yaw[0])

        def distance(x, y):
            return float(np.linalg.norm(x[1:] - y[1:], axis=-1).mean()) if len(x) > 1 else None

        metrics.update(completed=complete, numerical_failure=self.failed,
                       plan_mocap_xy_m=distance(plan.xy, self.ref.positions[:, 0, :2]),
                       plan_exec_xy_m=distance(actual[0][:, 0, :2], plan.xy[:len(qpos)]),
                       plan_mocap_heading_deg=abs(tail_heading(planned, fps) - tail_heading(target, fps)),
                       plan_exec_heading_deg=abs(tail_heading(planned, fps) - tail_heading(yaw, fps))
                       if complete else None,
                       end_heading_error_deg=abs(tail_heading(yaw, fps) - tail_heading(target, fps))
                       if complete else None, low_foot_slip_rate=None, low_foot_fraction=None)
        if extractor is not None and len(qpos) > 1:
            trace = dict(qpos=qpos, qvel=np.stack(self.qvel))
            feet, _ = motion_metrics(self.evaluator, extractor, trace, yaw)
            for key in ("low_foot_slip_rate", "low_foot_fraction"):
                metrics[key] = feet[key]
        return dict(record_id=self.ref.record_id, **metrics)


def policy_inputs(plans, t, xy, yaw, obs, previous, frames):
    def stack(items):
        return torch.as_tensor(np.stack(items), device=previous.device)

    targets = [p.targets(t, pos, angle, frames) for p, pos, angle in zip(plans, xy, yaw)]
    root, future, mask = zip(*targets)
    target = stack([p.obs[t] for p in plans]) if plans[0].obs is not None else obs[:, :0]
    return dict(obs=obs, target=target, base=torch.stack([p.base[t] for p in plans]),
                previous=previous, root=stack(root), future=stack(future), mask=stack(mask))


def corrected_command(fb, base, delta):
    # Avoid a second normalization changing a zero-residual rollout.
    return torch.where((delta == 0).all(-1, keepdim=True), base, fb.project_z(base + delta))


class PolicyController:
    """Per-rollout state shared by PPO, validation and live execution."""

    def __init__(self, model, fb, plans, env, *, codec=None, baseline=False):
        self.model, self.fb, self.plans = model, fb, plans
        self.codec, self.baseline = codec, baseline
        c = model.config
        self.stride = c.stride if not baseline else 1
        self.previous = plans[0].base.new_zeros(len(plans), c.z_dim)
        if c.action_dim:
            space = env.action_space
            if space.shape != (c.action_dim,):
                raise ValueError("HumEnv action width differs from the corrector")
            self.low, self.high = (self.previous.new_tensor(a) for a in (space.low, space.high))
        if c.m_dim and not baseline:
            if codec is None or codec.vae is None or codec.compression != c.stride or codec.latent_dim != c.m_dim:
                raise ValueError("M correction requires the matching VAE codec")
            for p in plans:
                shape = (math.ceil(len(p.base) / c.stride), c.m_dim)
                if p.tokens is None or p.tokens.shape != shape or not torch.isfinite(p.tokens).all():
                    raise ValueError(f"Expected finite m tokens of shape {shape}")
            self.tokens = [p.tokens.clone() for p in plans]
            self.decoded = [p.base for p in plans]

    def _decode(self, active, block, delta):
        # The decoder can see neighbouring tokens. Keep all earlier edits,
        # leave future tokens untouched and commit only this block's frames.
        for j, i in enumerate(active):
            self.tokens[i][block] += delta[j]
        lengths = [len(self.plans[i].base) for i in active]
        tokens = torch.nn.utils.rnn.pad_sequence([self.tokens[i] for i in active], batch_first=True)
        decoded = self.codec.decode(tokens, lengths)
        for j, i in enumerate(active):
            plan = self.plans[i]
            self.decoded[i] = torch.where((self.tokens[i] == plan.tokens).all(), plan.base,
                                          decoded[j, :lengths[j]])

    @torch.no_grad()
    def step(self, t, active, obs, xy, yaw, *, sample=False):
        """One simulator frame. Only decision frames produce PPO samples."""
        c = self.model.config
        plans = [self.plans[i] for i in active]
        decision = None
        if not self.baseline and t % self.stride == 0:
            inputs = policy_inputs(plans, t, xy, yaw, obs, self.previous[active], c.future_frames)
            block = t // self.stride
            if c.m_dim:
                inputs["token"] = torch.stack([p.tokens[block] for p in plans])
            dist, value = self.model(**inputs)
            delta = dist.sample() if sample else dist.mean
            if sample:
                decision = (inputs, delta, dist.log_prob(delta), value, dist.mean)
            if c.m_dim:
                self._decode(active, block, delta)

        if self.baseline or c.action_dim:
            command = torch.stack([p.base[t] for p in plans])
        elif c.m_dim:
            command = torch.stack([self.decoded[i][t] for i in active])
        else:
            dz = self.model.projection(delta) if c.rank else delta
            command = corrected_command(self.fb, inputs["base"], dz)
        actions = self.fb.act(obs=obs, z=command, mean=True)
        if c.action_dim and not self.baseline:
            actions = (actions + delta).clamp(self.low, self.high)
        self.previous[active] = command
        return actions, command, decision


@torch.no_grad()
def rollout(model, evaluator, references, velocity_std, *, seed, sample=False, baseline=False,
            extractor=None, gamma=.99, return_episodes=False):
    """Time-major PPO rows follow valid.nonzero(). M decisions span multiple frames."""
    if not references or len(references) > len(evaluator.envs) or (sample and (baseline or return_episodes)):
        raise ValueError("Expected one environment per clip and a trainable policy for sampling")
    episodes = [Episode(env, ref, evaluator, seed) for env, ref in zip(evaluator.envs, references)]
    device = evaluator.device
    controller = PolicyController(model, evaluator.agent, [r.plan for r in references], evaluator.envs[0],
                                  codec=references[0].codec, baseline=baseline)
    stride = controller.stride
    active = list(range(len(episodes)))
    horizon = max(r.length for r in references)
    values = torch.zeros(math.ceil(horizon / stride), len(episodes), device=device)
    valid = np.zeros(values.shape, dtype=bool)
    rewards = np.zeros(values.shape, dtype=np.float32)
    penalties = np.zeros(len(episodes))
    buffers, totals = defaultdict(list), defaultdict(float)
    frames, total_reward = 0, 0.
    for t in range(horizon):
        if not active:
            break
        current = [episodes[i] for i in active]
        obs = torch.as_tensor(np.stack([e.obs for e in current]), device=device)
        actions, _, decision = controller.step(
            t, active, obs, [e.data.xpos[evaluator.body_ids[0], :2] for e in current],
            [e.yaw for e in current], sample=sample)
        actions = actions.cpu().numpy()
        if not np.isfinite(actions).all():
            raise FloatingPointError("Non-finite FB actions")
        block, offset = divmod(t, stride)
        if decision is not None:
            inputs, delta, log_probs, value, mean = decision
            values[block, active] = value
            valid[block, active] = True
            for key, tensor in inputs.items():
                buffers[key].append(tensor)
            buffers["delta"].append(delta)
            buffers["log_prob"].append(log_probs)
            buffers["mean"].append(mean)
            penalties[active] = delta.square().mean(-1).cpu().numpy()

        remaining = []
        for j, i in enumerate(active):
            episode = episodes[i]
            done, terms = episode.step(actions[j], t, velocity_std)
            if not done:
                remaining.append(i)
            if sample:
                if episode.failed or (done and t + 1 < episode.ref.length):
                    reward = -1.
                else:
                    terms["correction"] = penalties[i]
                    reward = (.35 * terms["pose"] + .25 * terms["root"] + .2 * terms["heading"]
                              + .2 * terms["velocity"] - .1 * terms["slip"] - .05 * terms["change"]
                              - .5 * terms["correction"])
                    for name, val in terms.items():
                        totals[name] += val
                rewards[block, i] += gamma ** offset * reward
                total_reward += reward
                frames += 1
        active = remaining

    if return_episodes:
        return episodes
    if not sample:
        return [e.score(extractor) for e in episodes]
    tensors = {key: torch.cat(parts) for key, parts in buffers.items()}
    delta, log_probs, mean = tensors.pop("delta"), tensors.pop("log_prob"), tensors.pop("mean")
    batch = (tensors, delta, log_probs, torch.as_tensor(rewards, device=device), values,
             torch.as_tensor(valid, device=device))
    stats = {key: float(value / frames) for key, value in totals.items()}
    stats.update(reward=total_reward / frames, transitions=frames, decisions=len(delta),
                 mean_delta_rms=mean.square().mean().sqrt().item(),
                 completed=sum(len(e.qpos) == e.ref.length + 1 for e in episodes),
                 numerical_failures=sum(e.failed for e in episodes))
    return batch, stats
