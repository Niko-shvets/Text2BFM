"""Motion categories, physical measurements, and free prompts for the pipeline audit."""

from collections import defaultdict
from itertools import zip_longest
import math
import re


CATEGORIES = ("locomotion", "turn", "gesture", "lift_carry", "dance", "order")
EVENT_ORDER_GAP = 0.20 - 1e-8  # Keep a gap of exactly six frames at 30 FPS.
LIFT = re.compile(r"\b(?:lift\w*|pick\w*\s+(?:\w+\s+){0,3}up|grabs?)\b", re.I)
CARRY = re.compile(r"\b(?:carr(?:y|ies|ying|ied)|walk\w*|step\w*)\b", re.I)
OBJECT = re.compile(r"\b(?:box|crate|suitcase|bag|object|bucket|ball)\b", re.I)
DANCE = re.compile(r"\b(?:danc\w*|ballet|salsa|hip[ -]hop|waltz|tango)\b", re.I)
MOVE = re.compile(r"\b(?:walk\w*|run(?:s|ning)?|ran|jog\w*|steps?)\b", re.I)
TURN = re.compile(r"\b(?:turn\w*|spin\w*|pivot\w*)\b", re.I)
TURN_SIDE = re.compile(r"\b(?:turn\w*|spin\w*|pivot\w*)\b[^.!?]{0,35}?\b(left|right)\b"
                       r"|\b(left|right)\s+(?:turn|spin|pivot)\b", re.I)
GESTURE = re.compile(r"\b(?:rais\w*|wav\w*|reach\w*|point\w*|lift\w*)\b.*?\b(?:arms?|hands?|wrists?)\b", re.I)
LATERAL_GESTURE = re.compile(r"\b(left|right)\s+(?:arm|hand|wrist)\b", re.I)
SEQUENCE = re.compile(r"\b(?:then|before|after|followed by)\b", re.I)
LEVEL = re.compile(r"\b(?:crouch\w*|squat\w*|sits?|sitting|stand\w*|ris\w*)\b", re.I)
JUMP = re.compile(r"\b(?:jump\w*|hop\w*|leap\w*)\b", re.I)

# Each prompt has measurable events. Dance style is rated from the video.
PROBES = {
    "locomotion": {
        "forward": ("A person walks forward.", ("walk_forward",)),
        "backward": ("A person walks backward.", ("walk_backward",)),
    },
    "turn": {
        "left": ("A person turns to the left.", ("turn_left",)),
        "right": ("A person turns to the right.", ("turn_right",)),
    },
    "gesture": {
        "left": ("A person raises their left hand above their head.", ("raise_left",)),
        "right": ("A person raises their right hand above their head.", ("raise_right",)),
    },
    "lift_carry": {
        "lift": ("A person bends down, picks up a box with both hands, and stands up.", ("bend", "lift")),
        "lift_and_carry": ("A person bends down, picks up a box with both hands, and then walks forward holding it.",
                           ("bend", "lift", "carry")),
    },
    "dance": {
        "ballet": ("A person performs a ballet dance with arms extended, then stands still.", ()),
        "hip_hop": ("A person performs an energetic hip-hop dance, then stands still.", ()),
    },
    "order": {
        "raise_then_walk": ("A person raises their right hand above their head and then walks forward.",
                            ("raise_right", "walk_forward")),
        "walk_then_raise": ("A person walks forward and then raises their right hand above their head.",
                            ("walk_forward", "raise_right")),
    },
    "order_turn": {
        "raise_then_turn": ("A person raises their right hand above their head and then turns to the left.",
                            ("raise_right", "turn_left")),
        "turn_then_raise": ("A person turns to the left and then raises their right hand above their head.",
                            ("turn_left", "raise_right")),
    },
}
KINEMATIC_METRICS = (
    "path_m", "forward_m", "pelvis_drop_m", "left_wrist_above_head_m", "right_wrist_above_head_m",
    "low_foot_fraction", "low_foot_speed_mps", "low_foot_slip_rate", "foot_penetration_m", "body_accel_rms_mps2",
    "reference_event_recall", "reference_event_time_mae_s", "reference_event_order_ok",
    "measured_actions_ok", "measured_order_ok", "paired_prompt_z_rmse",
    "planned_measured_actions_ok", "planned_measured_order_ok", "planned_path_m",
    "planned_heading_deg", "angle_error_deg", "planned_angle_error_deg", "false_turn",
    "angle_sign_ok", "angle_hit_30", "plan_exec_heading_gap_deg",
)
REFERENCE_EVENTS = {
    "locomotion": ("walk_forward", "walk_backward"), "turn": ("turn_left", "turn_right"),
    "gesture": ("raise_left", "raise_right"), "lift_carry": ("bend", "lift", "carry"),
    "order": ("walk_forward", "walk_backward", "turn_left", "turn_right", "raise_left", "raise_right", "bend", "lift"),
}


def load_probes(path):
    import json

    probes = json.loads(path.read_text(encoding="utf-8"))
    events = {"walk_forward", "walk_backward", "raise_left", "raise_right",
              "turn_left", "turn_right", "bend", "lift", "carry"}
    if not isinstance(probes, dict) or not probes:
        raise ValueError("--prompts needs a nonempty object of named pairs")
    for name, pair in probes.items():
        if not re.fullmatch(r"[a-z0-9_]+", name) or not isinstance(pair, dict) or len(pair) != 2:
            raise ValueError("Each probe needs a lowercase identifier and exactly two variants")
        for label, item in pair.items():
            if (not re.fullmatch(r"[a-z0-9_]+", label) or not isinstance(item, list) or len(item) != 2
                    or not isinstance(item[0], str) or not item[0].strip()
                    or not isinstance(item[1], list)
                    or any(not isinstance(x, str) or x not in events for x in item[1])):
                raise ValueError(f"Invalid prompt or event labels for {name}/{label}")
    return probes


def caption_category(text):
    if DANCE.search(text):
        return "dance"
    if OBJECT.search(text) and LIFT.search(text) and CARRY.search(text):
        return "lift_carry"
    if SEQUENCE.search(text) and sum(bool(pattern.search(text)) for pattern in (MOVE, TURN, GESTURE, LEVEL, JUMP)) >= 2:
        return "order"
    if TURN.search(text):
        return "turn"
    if GESTURE.search(text):
        return "gesture"
    if MOVE.search(text):
        return "locomotion"
    return None


def select_reference_cases(handle, tasks, limit, rotation, fps, max_steps, describe_turn, *, manual=False):
    """Use captions to stratify; verify heading for turn candidates before selection."""
    required = ("qpos", "qvel", "observation", "ctxt_qwen", "vtxt", "text")
    def candidates():
        for task in tasks:
            group = handle.get(task)
            if group is None or any(key not in group for key in required):
                continue
            text = group["text"].asstr(errors="replace")[()]
            text = str(text if isinstance(text, str) else text.flat[0])
            yield task, text, len(group["qpos"]) - 1, lambda group=group: group["qpos"][:]

    return choose_reference_cases(candidates(), limit, rotation, fps, max_steps, describe_turn,
                                  manual_count=len(tasks) if manual else 0)


def choose_reference_cases(candidates, limit, rotation, fps, max_steps, describe_turn, *, manual_count=0):
    import numpy as np

    buckets = defaultdict(list)
    chosen = []
    for task, text, horizon, load_qpos in candidates:
        if not 1 <= horizon <= max_steps:
            continue
        category = caption_category(text)
        if not text.strip() or (category is None and not manual_count):
            continue
        if category not in ("turn", "gesture") and not manual_count and len(buckets[category, 0]) >= limit:
            continue
        qpos = load_qpos()
        if qpos is None or len(qpos) != horizon + 1 or not np.isfinite(qpos).all():
            continue
        desc = {**describe_turn(qpos, rotation, fps), "task_name": task, "text": text,
                "horizon": horizon, "category": category or "other"}
        if manual_count:
            chosen.append(desc)
            continue
        side = 0
        if category == "turn":
            side = desc["direction"]
            if not side:
                continue
            match = TURN_SIDE.search(text)
            if match and {"left": 1, "right": -1}[(match[1] or match[2]).lower()] != side:
                continue
        elif category == "gesture":
            match = LATERAL_GESTURE.search(text)
            side = {"left": 1, "right": -1}[match[1].lower()] if match else 0
        elif category == "locomotion" and np.linalg.norm(qpos[-1, :2] - qpos[0, :2]) < 0.35:
            continue
        if len(buckets[category, side]) < limit:
            buckets[category, side].append(desc)

    if manual_count:
        if len(chosen) != manual_count:
            raise ValueError("Every explicitly selected task needs a full captioned motion within --max-steps")
        return chosen
    categories = []
    for category in CATEGORIES:
        balanced = zip_longest(*(buckets[category, side] for side in (1, -1, 0)))
        categories.append([item for row in balanced for item in row if item is not None][:limit])
    # The first render slots cover different categories before repeating any category.
    return [item for row in zip_longest(*categories) for item in row if item is not None]


def first_held(mask, fps, seconds=0.2):
    import numpy as np

    frames = max(1, math.ceil(seconds * fps))
    if len(mask) < frames:
        return None
    valid = np.flatnonzero(np.convolve(mask, np.ones(frames, dtype=int), mode="valid") == frames)
    return int(valid[0]) if len(valid) else None


def locomotion_velocity(longitudinal, fps):
    import numpy as np

    window = max(1, min(len(longitudinal) - 1, round(0.35 * fps)))
    velocity = np.zeros(len(longitudinal))
    velocity[window:] = (longitudinal[window:] - longitudinal[:-window]) * fps / window
    return velocity


def basic_events(longitudinal, velocity, heading, wrist_height, fps):
    """First sustained frame, shared by planned and executed motion."""
    return dict(
        walk_forward=first_held(velocity >= 0.25, fps) if longitudinal[-1] >= 0.35 else None,
        walk_backward=first_held(velocity <= -0.25, fps) if longitudinal[-1] <= -0.35 else None,
        turn_left=first_held(heading >= 30, fps) if heading[-1] >= 30 else None,
        turn_right=first_held(heading <= -30, fps) if heading[-1] <= -30 else None,
        raise_left=first_held(wrist_height[:, 0] >= 0.02, fps),
        raise_right=first_held(wrist_height[:, 1] >= 0.02, fps),
    )


def motion_metrics(evaluator, extractor, trace, heading):
    """Return numerical motion diagnostics and event times for the HumEnv body."""
    import numpy as np
    from tex2bfm.physics.reference.rotations import quaternion_conjugate, quaternion_multiply, rotate_vectors
    from tex2bfm.physics.controller import BODY_NAMES

    qpos, fps = trace["qpos"], evaluator.fps
    features = extractor.extract(qpos, trace["qvel"], 1 / fps)
    world = features.body_positions[:, evaluator.body_ids]
    body = {name: world[:, i] for i, name in enumerate(BODY_NAMES)}
    root = body["Pelvis"]
    base = quaternion_conjugate(np.full(4, 0.5))
    forward = rotate_vectors(quaternion_multiply(qpos[:, evaluator.root_rotation], base), np.array([1., 0., 0.]))[:, :2]
    forward /= np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-8)
    longitudinal = (root[:, :2] - root[:1, :2]) @ forward[0]
    height_drop = root[0, 2] - root[:, 2]
    wrists = np.stack((body["L_Wrist"], body["R_Wrist"]), axis=1)
    wrist_height = wrists[:, :, 2] - body["Head"][:, None, 2]
    foot_i = [i for i, name in enumerate(extractor.contact_names) if name.endswith(("heel", "toe"))]
    near_floor = features.support_heights[:, foot_i] <= 0.04
    foot_speed = np.linalg.norm(np.diff(features.support_positions[:, foot_i, :2], axis=0), axis=-1) * fps
    support = near_floor[1:] & near_floor[:-1]
    speeds = foot_speed[support]
    displacement = np.linalg.norm(np.diff(root[:, :2], axis=0), axis=-1)
    metrics = dict(
        path_m=float(displacement.sum()), forward_m=float(longitudinal[-1]),
        pelvis_drop_m=float(max(0, height_drop.max())),
        left_wrist_above_head_m=float(wrist_height[:, 0].max()),
        right_wrist_above_head_m=float(wrist_height[:, 1].max()),
        low_foot_fraction=float(support.mean()) if support.size else None,
        low_foot_speed_mps=float(speeds.mean()) if speeds.size else None,
        low_foot_slip_rate=float((speeds > 0.2).mean()) if speeds.size else None,
        foot_penetration_m=float(np.maximum(-features.support_heights[:, foot_i], 0).max()),
        body_accel_rms_mps2=float(np.sqrt(np.mean(np.diff(world, n=2, axis=0) ** 2)) * fps ** 2)
        if len(world) >= 3 else None,
    )
    velocity = locomotion_velocity(longitudinal, fps)
    bend = first_held(height_drop >= 0.14, fps)
    lift, carry = None, None
    if bend is not None:
        lowest = bend + int(np.argmin(root[bend:, 2]))
        raised = ((root[:, 2] - root[lowest, 2] >= 0.12)
                  & (wrists[:, :, 2].mean(axis=1) - wrists[lowest, :, 2].mean() >= 0.20))
        lift = first_held(raised & (np.arange(len(root)) > lowest), fps)
        if lift is not None:
            hands_forward = np.einsum("tki,ti->tk", wrists[:, :, :2] - root[:, None, :2], forward)
            hand_spacing = np.linalg.norm(wrists[:, 0] - wrists[:, 1], axis=-1)
            holding_pose = ((hands_forward > 0.08).all(axis=1) & (hand_spacing >= 0.12) & (hand_spacing <= 0.75)
                            & (wrists[:, :, 2] >= root[:, None, 2] - 0.12).all(axis=1))
            after_lift = np.arange(len(root)) > lift
            if longitudinal[-1] - longitudinal[lift] >= 0.35:
                carry = first_held(after_lift & holding_pose & (velocity >= 0.22), fps, seconds=0.35)
    events = basic_events(longitudinal, velocity, heading, wrist_height, fps)
    events.update(bend=bend, lift=lift, carry=carry)
    return metrics, {name: index / fps if index is not None else None for name, index in events.items()}


def probe_scores(required, events, completed):
    if not required:
        return {"measured_actions_ok": None, "measured_order_ok": None}
    times = [events[name] for name in required]
    all_present = bool(completed and all(value is not None for value in times))
    if len(required) == 1:
        opposite = {"raise_left": "raise_right", "raise_right": "raise_left", "turn_left": "turn_right",
                    "turn_right": "turn_left", "walk_forward": "walk_backward", "walk_backward": "walk_forward"}
        return {"measured_actions_ok": all_present and events.get(opposite.get(required[0])) is None,
                "measured_order_ok": None}
    return {"measured_actions_ok": all_present,
            "measured_order_ok": all_present and all(b - a >= EVENT_ORDER_GAP for a, b in zip(times, times[1:]))}


def reference_event_scores(reference, actual, completed):
    from statistics import mean

    if not reference:
        return {}
    matched = {name: actual[name] for name in reference if actual[name] is not None}
    ordered = sorted(reference, key=reference.__getitem__)
    pairs = [(a, b) for a, b in zip(ordered, ordered[1:]) if reference[b] - reference[a] >= EVENT_ORDER_GAP]
    return {
        "reference_event_recall": len(matched) / len(reference),
        "reference_event_time_mae_s": mean(abs(time - reference[name]) for name, time in matched.items()) if matched else None,
        "reference_event_order_ok": bool(completed and all(
            a in matched and b in matched and matched[b] - matched[a] >= EVENT_ORDER_GAP for a, b in pairs
        )) if pairs else None,
    }


def evaluate_free_prompts(args, evaluator, extractor, builder, heading_fn, aggregate, clips, *,
                          sample_plan=None, text_encoder=None, sample_contexts=None, context_options=None):
    """Run the same probes on latent generators or explicit pose planners."""
    import csv
    import json

    import numpy as np
    import torch

    from tex2bfm.evaluation.text_conditioning import feature_comparison
    from tex2bfm.physics.controller import execute_contexts
    from tex2bfm.evaluation.render import render_comparison
    if sample_contexts is not None and (sample_plan is not None or text_encoder is None):
        raise ValueError("Sampling explicit contexts requires a text encoder and no pose planner")
    if text_encoder is None:
        from tex2bfm.text.cached_features import TextEmbeddingEncoder

        text_device = args.text_device or args.device
        encoder_options = {"load_clip": False} if sample_plan is not None else {}
        encoder = TextEmbeddingEncoder(device=text_device, load_t5=False, local_files_only=True,
                                       qwen_device_map={"": text_device}, **encoder_options)
    env, agent, fps = evaluator.env, evaluator.agent, evaluator.fps
    device = evaluator.device
    probes = getattr(args, "probes", None) or PROBES
    parity = {}
    scale, seed = args.cfg[-1], args.sample_seeds[0]
    for i, (desc, record) in enumerate(clips if text_encoder is None else []):
        category = desc["category"]
        if category in parity:
            continue
        text = record["text"]
        vtxt = encoder.clip_vtxt(text)
        with np.load(args.output_root / f"{i:03d}.npz", allow_pickle=False) as archive:
            cached_z = archive[f"generated_cfg{len(args.cfg) - 1}_seed_{seed}_z"]
        row = {"task_name": desc["task_name"], "seed": seed, "cfg": scale}
        for label, padding in (("compact", False), ("padded", True)):
            tokens, mask = encoder.qwen_ctxt_tokens(text, padding=padding)
            fresh = {"ctxt_qwen": tokens, "mask_qwen": mask, "vtxt": vtxt}
            latent = evaluator.sample(record | fresh, desc["horizon"], seed, guidance_scale=scale)
            z = agent.decode_motion_contexts(latent, desc["horizon"])[0].float().cpu().numpy()
            row[label] = {**feature_comparison(record, fresh),
                          "z_rmse_from_cached": float(np.sqrt(np.mean((z - cached_z) ** 2)))}
        parity[category] = row
    env.reset(seed=args.env_seed)
    neutral = {key: getattr(env.unwrapped.data, key).copy() for key in ("qpos", "qvel")}
    out = args.output_root / "free_prompts"
    out.mkdir()
    rows = []
    with (out / "results.jsonl").open("w", encoding="utf-8") as report:
        for category, pair in probes.items():
            encodings = {}
            for label, (prompt, _) in pair.items():
                if text_encoder is not None:
                    features = text_encoder([prompt])
                    encodings[label] = tuple(features[key].to(device) for key in ("vtxt", "ctxt_qwen", "ctxt_mask"))
                    continue
                tokens, mask = encoder.qwen_ctxt_tokens(prompt, padding=False)
                vtxt = (torch.as_tensor(encoder.clip_vtxt(prompt), dtype=torch.float32, device=device)[None]
                        if sample_plan is None else None)
                encodings[label] = (vtxt,
                                    torch.as_tensor(tokens, dtype=torch.float32, device=device)[None],
                                    torch.as_tensor(mask, dtype=torch.bool, device=device)[None])
            for i, scale in enumerate(args.cfg):
                for seed in args.sample_seeds:
                    name = f"{category}_cfg{i}_seed_{seed}"
                    arrays, tracks = {}, {}
                    pair_rows = []
                    for label, (prompt, required) in pair.items():
                        vtxt, ctxt, mask = encodings[label]
                        random = torch.Generator(device=device).manual_seed(seed)
                        if sample_contexts is not None:
                            options = (context_options or {}).get((category, label), {})
                            sample = sample_contexts(vtxt, args.prompt_steps, scale, seed, **options)
                            z = sample["z"]
                            arrays.update({f"{label}_{key}": value for key, value in sample.items() if key != "z"})
                        elif sample_plan is None:
                            latent = agent.sample_motion_latent(vtxt, ctxt, mask, args.prompt_steps,
                                                                guidance_scale=scale, generator=random)
                            z = agent.decode_motion_contexts(latent, args.prompt_steps)[0].float().cpu().numpy()
                        else:
                            planned, z = sample_plan(ctxt, mask, neutral, args.prompt_steps, scale, random)
                            arrays.update({f"{label}_planned_{key}": value for key, value in planned.items()})
                        trace, status = execute_contexts(env, agent, z, neutral, device, args.env_seed, stop_on_invalid=True)
                        if any(not np.allclose(trace[key][0], neutral[key], atol=1e-5, rtol=0) for key in neutral):
                            raise RuntimeError("Free prompt rollout did not reset to the shared start")
                        heading = heading_fn(trace["qpos"][:, evaluator.root_rotation])
                        measurements, events = motion_metrics(evaluator, extractor, trace, heading)
                        scores = {**status, **measurements, **probe_scores(required, events, status["completed"]),
                                  "coverage": status["steps_executed"] / args.prompt_steps}
                        if sample_plan is not None:
                            planned_heading = heading_fn(planned["qpos"][:, evaluator.root_rotation])
                            planned_metrics, planned_events = motion_metrics(evaluator, extractor, planned, planned_heading)
                            scores.update({f"planned_{key}": value for key, value in
                                           probe_scores(required, planned_events, True).items()})
                            scores["planned_path_m"] = planned_metrics["path_m"]
                            scores["planned_heading_deg"] = float(planned_heading[-round(0.5 * fps):].mean())
                        scores["heading_deg"] = float(heading[-round(0.5 * fps):].mean())
                        if sample_contexts is not None and "root_frames" in sample:
                            nodes = sample["root_xy_yaw"]
                            plan_yaw = np.interp(np.arange(args.prompt_steps + 1), sample["root_frames"], nodes[:, 2])
                            scores["planned_path_m"] = float(np.linalg.norm(np.diff(nodes[:, :2], axis=0), axis=1).sum())
                            scores["planned_heading_deg"] = float(np.rad2deg(plan_yaw[-round(0.5 * fps):].mean()))
                            if status["completed"]:
                                scores["plan_exec_heading_gap_deg"] = abs(
                                    scores["planned_heading_deg"] - scores["heading_deg"])
                        angle = re.search(r"(\d+(?:\.\d+)?)\s*(?:degrees?\b|°)", prompt, re.I)
                        turn = next((e for e in required if e in ("turn_left", "turn_right")), None)
                        if angle and turn:
                            expected = float(angle.group(1)) * (1 if turn == "turn_left" else -1)
                            error = abs(scores["heading_deg"] - expected)
                            if status["completed"] or sample_contexts is None:
                                scores["angle_error_deg"] = error
                            scores["angle_sign_ok"] = bool(status["completed"] and scores["heading_deg"] * expected > 0)
                            scores["angle_hit_30"] = bool(status["completed"] and error <= 30)
                            if "planned_heading_deg" in scores:
                                scores["planned_angle_error_deg"] = abs(scores["planned_heading_deg"] - expected)
                        if len(required) == 1 and required[0] in ("walk_forward", "walk_backward"):
                            scores["false_turn"] = bool(abs(heading).max() >= 30)
                        row = {"category": "order" if category == "order_turn" else category, "probe": category,
                               "variant": label, "prompt": prompt, "expected_events": required, "events_s": events,
                               "seed": seed, "cfg": scale, "scores": scores, "archive": f"{name}.npz",
                               "video": f"{name}.mp4" if builder is not None else ""}
                        pair_rows.append(row)
                        arrays.update({f"{label}_{key}": value for key, value in (
                            ("qpos", trace["qpos"]), ("qvel", trace["qvel"]), ("z", z))})
                        tracks[label] = trace["qpos"], trace["qvel"]
                        if sample_plan is not None:
                            tracks[f"{label}_planned"] = planned["qpos"], planned["qvel"]
                    z_a, z_b = (arrays[f"{label}_z"] for label in pair)
                    z_error = (float(np.sqrt(np.mean((z_a - z_b) ** 2)))
                               if np.isfinite(z_a).all() and np.isfinite(z_b).all() else None)
                    for row in pair_rows:
                        row["scores"]["paired_prompt_z_rmse"] = z_error
                        report.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    rows.extend(pair_rows)
                    np.savez_compressed(out / f"{name}.npz", fps=fps, **arrays)
                    if builder is not None:
                        import mediapy

                        mediapy.write_video(str(out / f"{name}.mp4"), render_comparison(builder, tracks, stride=2), fps=fps / 2)
                    report.flush()
            print(f"Free prompts: {category}", flush=True)

    with (out / "annotations.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ("category", "probe", "variant", "prompt", "cfg", "seed", "video", "action_ok", "order_ok", "notes")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    def report(group):
        result = {}
        for scale in args.cfg:
            samples = [row for row in group if row["cfg"] == scale]
            pairs = defaultdict(list)
            variants = defaultdict(list)
            for row in samples:
                variants[row["variant"]].append(row["scores"])
                pairs[row["probe"], row["seed"]].append(row["scores"])
            pair_success = {}
            for key in ("measured_actions_ok", "measured_order_ok",
                        "planned_measured_actions_ok", "planned_measured_order_ok"):
                trials = [all(score[key] for score in pair) for pair in pairs.values()
                          if all(score.get(key) is not None for score in pair)]
                if trials:
                    pair_success[key] = {"pairs": len(trials), "both_ok_rate": sum(trials) / len(trials)}
            result[str(scale)] = {"rollouts": len(samples), "means": aggregate([row["scores"] for row in samples]),
                                  "variants": {label: aggregate(scores) for label, scores in variants.items()},
                                  "pair_success": pair_success}
        return result

    order_pairs = set()
    for probe, pair in probes.items():
        (_, forward), (_, backward) = pair.values()
        if len(forward) > 1 and tuple(forward) == tuple(reversed(backward)):
            order_pairs.add(probe)
    return {"status": "completed",
            "categories": {category: report([row for row in rows if row["category"] == category])
                           for category in CATEGORIES},
            "probes": {probe: report([row for row in rows if row["probe"] == probe]) for probe in probes},
            "turn_angles": report([row for row in rows if "angle_hit_30" in row["scores"]]),
            "order_pairs": report([row for row in rows if row["probe"] in order_pairs]),
            "caption_cache_parity": parity,
            "results": str(out.relative_to(args.output_root) / "results.jsonl"),
            "annotations": str(out.relative_to(args.output_root) / "annotations.csv")}
