"""Execute a generated plan with live corrective feedback and no mocap input."""

import math

import numpy as np
import torch

from tex2bfm.physics.controller import execute_contexts
from .reference import CommandPlan, heading
from .rollout import corrected_command, policy_inputs


@torch.inference_mode()
def execute_prediction(model, env, fb, prediction, initial, seed):
    """Use decoded z directly in either space. Return the original and executed commands separately."""
    if model.config.conditioning != "plan":
        raise ValueError("Text inference requires a corrector trained with --conditioning plan")
    device = model.obs_mean.device
    qpos = initial["qpos"]
    yaw = heading(qpos[3:7])
    plan = CommandPlan.from_prediction(prediction, qpos[:2], yaw, device)
    if plan.base.shape[1] != model.config.z_dim:
        raise ValueError("Corrector and generator command widths differ")
    previous = torch.zeros_like(plan.base[:1])
    commands = []

    def feedback(frame, active, obs, base):
        nonlocal previous, yaw
        live = env.unwrapped.data.qpos
        yaw += math.remainder(heading(live[3:7]) - yaw, 2 * math.pi)
        inputs = policy_inputs([plan], frame, [live[:2]], [yaw], obs, previous, model.config.future_frames)
        distribution, _ = model(**inputs)
        previous = corrected_command(fb, base, distribution.mean)
        commands.append(previous)
        return previous

    trace, status = execute_contexts(env, fb, prediction["z"], initial, device, seed,
                                     stop_on_invalid=True, feedback=feedback)
    trace["z_exec"] = torch.cat(commands)[:status["steps_executed"]].cpu().numpy()
    return trace, status
