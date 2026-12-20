"""Execute a generated plan with live corrective feedback and no mocap input."""

import math

import numpy as np
import torch

from tex2bfm.physics.controller import execute_contexts
from .reference import CommandPlan, heading
from .rollout import PolicyController


@torch.inference_mode()
def execute_prediction(model, env, fb, prediction, initial, seed, *, codec=None):
    """Run the same deterministic controller as validation on a generated plan."""
    if model.config.conditioning != "plan":
        raise ValueError("Text inference requires a corrector trained with --conditioning plan")
    device = model.obs_mean.device
    qpos = initial["qpos"]
    yaw = heading(qpos[3:7])
    plan = CommandPlan.from_prediction(prediction, qpos[:2], yaw, device)
    if plan.base.shape[1] != model.config.z_dim:
        raise ValueError("Corrector and generator command widths differ")
    controller = PolicyController(model, fb, [plan], env, codec=codec)
    commands = []

    def act(frame, active, obs, base):
        nonlocal yaw
        live = env.unwrapped.data.qpos
        yaw += math.remainder(heading(live[3:7]) - yaw, 2 * math.pi)
        actions, command, _ = controller.step(frame, active, obs, [live[:2]], [yaw])
        commands.append(command)
        return actions

    trace, status = execute_contexts(env, fb, prediction["z"], initial, device, seed,
                                     stop_on_invalid=True, action_fn=act)
    trace["z_exec"] = torch.cat(commands)[:status["steps_executed"]].cpu().numpy()
    if model.config.m_dim:
        count = math.ceil(status["steps_executed"] / controller.stride)
        trace["m_exec"] = controller.tokens[0][:count].cpu().numpy()
    return trace, status
