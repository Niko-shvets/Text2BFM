"""Metrics for G before decoding, after execution and on paired language probes."""
import re

import numpy as np

from tex2bfm.evaluation.probes import basic_events, locomotion_velocity, probe_scores
from .model import PLAN_STRIDE


def plan_errors(predicted, target):
    """Compare P on its native grid. Keep distances, radians and contact fractions separate."""
    if predicted.shape != target.shape or predicted.ndim != 2 or predicted.shape[1] != 23 or not len(target):
        raise ValueError("Expected aligned, nonempty [nodes,23] plans")
    delta = predicted.astype(np.float64) - target
    xy = np.linalg.norm(delta[:, :2], axis=-1)
    yaw = np.abs(np.rad2deg(delta[:, 2]))
    local = np.linalg.norm(delta[:, 4:19].reshape(-1, 5, 3), axis=-1)

    def peak(plan):
        return (plan[:, [9, 12]] - plan[:, 6:7]).max(0)

    def length(plan):
        return np.linalg.norm(np.diff(plan[:, :2], axis=0, prepend=np.zeros((1, 2))), axis=1).sum()

    return dict(xy_m=float(xy.mean()), end_xy_m=float(xy[-1]), yaw_deg=float(yaw.mean()),
                end_yaw_deg=float(yaw[-1]), path_error_m=float(abs(length(predicted) - length(target))),
                height_m=float(np.abs(delta[:, 3]).mean()), head_m=float(local[:, 0].mean()),
                wrist_m=float(local[:, 1:3].mean()), ankle_m=float(local[:, 3:].mean()),
                peak_m=float(np.abs(peak(predicted) - peak(target)).mean()),
                support_mae=float(np.abs(delta[:, -4:]).mean()))


def grid(horizon):
    return np.minimum(np.arange(0, horizon, PLAN_STRIDE) + PLAN_STRIDE, horizon)


def plan_events(plan, horizon, fps, initial_wrists):
    """Interpolate to the 30 Hz detector grid, including the actual short final interval."""
    nodes = np.r_[0, grid(horizon)]
    wrists = plan[:, [9, 12]] - plan[:, 6:7]
    values = np.column_stack((plan[:, 0], np.rad2deg(plan[:, 2]), wrists))
    values = np.vstack(([0., 0., *initial_wrists], values))
    dense = np.stack([np.interp(np.arange(horizon + 1), nodes, x) for x in values.T], axis=1)
    x, heading = dense[:, 0], dense[:, 1]
    frames = basic_events(x, locomotion_velocity(x, fps), heading, dense[:, 2:], fps)
    return {key: None if value is None else value / fps for key, value in frames.items()}, heading


def prompt_scores(prompt, required, events, heading, completed, fps):
    """Only call after sampling. Labels must never condition the generator."""
    result = probe_scores(required, events, completed)
    angle = float(heading[-round(.5 * fps):].mean())
    result["heading_deg"] = angle
    success = result["measured_actions_ok"] and result["measured_order_ok"] is not False
    if len(required) == 1 and required[0].startswith("walk_"):
        result["false_turn"] = bool(abs(heading).max() >= 30)
        success = success and not result["false_turn"]
    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:degrees?\b|°)", prompt, re.I)
    turn = next((name for name in required if name.startswith("turn_")), None)
    if match and turn:
        target = float(match[1]) * (1 if turn == "turn_left" else -1)
        result["angle_error_deg"] = abs(angle - target) if completed else None
        result["angle_hit_30"] = bool(completed and abs(angle - target) <= 30)
        success = success and result["angle_hit_30"]
    opposite = {"raise_left": "raise_right", "walk_forward": "walk_backward", "turn_left": "turn_right"}
    opposite.update({v: k for k, v in opposite.items()})
    result["opposite"] = any(events.get(opposite[k]) is not None for k in required if k in opposite)
    result["success"] = bool(success and not result["opposite"])
    return result


def rotated_plan(plan, horizon, degrees):
    """Change yaw alone while holding all other channels, text and motion noise fixed."""
    p = plan.copy()
    t = grid(horizon) / horizon
    p[:, 2] = np.deg2rad(degrees) * t**2 * (3 - 2*t)
    return p
