"""Reproduce the Diffusion B audit from exported eval directories, without model weights.

Run from the repository root with python -m scripts.audit_b_quality.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean

import numpy as np

from tex2bfm.evaluation.compare import signed_heading
from tex2bfm.evaluation.probes import first_held, probe_scores


HAND_WALK = {f"raise_{side}_walk_{direction}" for side in ("left", "right")
             for direction in ("forward", "backward")}


def by(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups.values()


def manifest_counts(path, expected_hash):
    digest = sha256()
    texts, phases = {}, []
    angles = Counter()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            if row["split"] != "train":
                continue
            text = row["text"].lower()
            texts[row["shard"], row["local_index"]] = text
            for angle in ("90", "180"):
                angles[angle] += bool(re.search(rf"\b{angle}[ -]?(?:degrees?\b|°)", text))
            if row.get("phases"):
                phases.append(row["phases"])
    if digest.hexdigest() != expected_hash:
        raise ValueError("Manifest differs from evaluation")
    pairs = Counter(tuple(texts[shard, i] for _, _, shard, i in p) for p in phases if len(p) == 2)
    return dict(train=len(texts), captions_with_angle=dict(angles), with_phases=len(phases),
                two_phase_clips=sum(pairs.values()), distinct_ordered_pairs=len(pairs),
                reversible_pairs=sum(a < b and (b, a) in pairs for a, b in pairs),
                train_template=sum(bool(re.search(r"\band then a person\b", t)) for t in texts.values()))


def read_run(directory):
    config = json.loads((directory / "run_config.json").read_text())
    if len(config["cfg"]) != 1 or config["fps"] != 30:
        raise ValueError("Use a single CFG per export and 30 FPS HumEnv")
    root = directory / "free_prompts"
    rows = list(map(json.loads, (root / "results.jsonl").read_text().splitlines()))
    expected = {(p, v, s) for p, pair in config["probes"].items() for v in pair for s in config["sample_seeds"]}
    if len(rows) != len(expected) or {(r["probe"], r["variant"], r["seed"]) for r in rows} != expected:
        raise ValueError(f"Missing, duplicate or unexpected prompts in {directory}")
    for r in rows:
        prefix = r["variant"] + "_"
        if (r["cfg"] != config["cfg"][0] or
                [r["prompt"], r["expected_events"]] != config["probes"][r["probe"]][r["variant"]]):
            raise ValueError("Prompt metadata differs from run_config")
        with np.load(root / r["archive"]) as archive:
            r["plan"] = archive[prefix + "root_xy_yaw"]
            r["frames"] = archive[prefix + "root_frames"]
            r["pose"] = archive[prefix + "qpos"]
    return config, rows


def composition(rows):
    pairs = by(rows, "probe", "seed")
    if any(len(pair) != 2 or pair[0]["expected_events"] != pair[1]["expected_events"][::-1] for pair in pairs):
        raise ValueError("Expected pairs of reversed actions")

    def both(pair, key):
        return all(r["scores"][key] for r in pair)

    def best(group):
        return any(r["scores"]["measured_order_ok"] for r in group)

    return dict(clips=len(rows), actions=sum(r["scores"]["measured_actions_ok"] for r in rows),
                order=sum(r["scores"]["measured_order_ok"] for r in rows),
                order_by_first={g[0]["variant"]: sum(r["scores"]["measured_order_ok"] for r in g)
                                for g in by(rows, "variant")},
                pairs=len(pairs), both_actions=sum(both(p, "measured_actions_ok") for p in pairs),
                strict=sum(both(p, "measured_order_ok") for p in pairs),
                probes=len(by(rows, "probe")), best_per_phrase=sum(best(g) for g in by(rows, "probe", "variant")),
                best_independent_pairs=sum(all(best(g) for g in by(p, "variant")) for p in by(rows, "probe")))


def bend_sensitivity(rows, threshold):
    def rescore(r):
        z = r["pose"][:, 2]
        frame = first_held(z[0] - z >= threshold, 30)
        events = dict(r["events_s"], bend=None if frame is None else frame / 30)
        return probe_scores(r["expected_events"], events, r["scores"]["completed"])["measured_order_ok"]
    return sum(all(map(rescore, pair)) for pair in by(rows, "probe", "seed"))


def turn_stats(rows):
    gaps = []
    for r in rows:
        if not r["scores"]["completed"]:
            continue
        heading = signed_heading(r["pose"][:, 3:7])
        plan = np.rad2deg(np.interp(np.arange(len(heading)), r["frames"], r["plan"][:, 2]))
        if not np.isclose(heading[-15:].mean(), r["scores"]["heading_deg"], atol=1e-4):
            raise ValueError("NPZ heading differs from reported heading")
        gaps.append(np.abs(plan - heading))
    scores = [r["scores"] for r in rows]
    return dict(clips=len(rows), completed=len(gaps),
                plan_hits=sum(s["planned_angle_error_deg"] <= 30 for s in scores),
                hits=sum(s["angle_hit_30"] for s in scores),
                joint_hits=sum(s["angle_hit_30"] and s["planned_angle_error_deg"] <= 30 for s in scores),
                mae=mean(s["angle_error_deg"] for s in scores if s["completed"]) if gaps else None,
                plan_mae=mean(s["planned_angle_error_deg"] for s in scores),
                gap_each_second=np.mean(gaps, axis=0)[30::30].tolist() if gaps else [],
                hits_by_prompt={g[0]["prompt"]: sum(r["scores"]["angle_hit_30"] for r in g)
                                for g in by(rows, "prompt")})


def paired_temporal(rows, probes):
    groups = defaultdict(dict)
    for pair in by(rows, "probe", "seed"):
        probe, seed = pair[0]["probe"], pair[0]["seed"]
        groups[probe][seed] = all(row["scores"]["measured_order_ok"] for row in pair)

    per_probe = {}
    for probe in sorted(probes):
        plain, mix = groups[probe], groups["mix_" + probe]
        if not plain or plain.keys() != mix.keys():
            raise ValueError(f"Temporal masks must use the same seeds as their control for {probe}")
        per_probe[probe] = dict(pairs=len(plain), a_strict=sum(plain.values()), c_strict=sum(mix.values()),
                                c_only=sum(mix[s] and not plain[s] for s in plain),
                                a_only=sum(plain[s] and not mix[s] for s in plain))
    totals = {key: sum(stats[key] for stats in per_probe.values())
              for key in ("pairs", "a_strict", "c_strict", "c_only", "a_only")}
    return dict(totals, by_probe=per_probe)


def report(rows, temporal_probes=()):
    ordered = [r for r in rows if len(r["expected_events"]) == 2]
    result = dict(rollouts=len(rows), completed=sum(r["scores"]["completed"] for r in rows))
    if ordered:
        result["composition"] = composition(ordered)
        result["templates"] = {}
        for name, prefix in (("plain", ""), ("bones", "bones_"), ("mix", "mix_"), ("reverse", "reverse_")):
            probes = {prefix + key for key in (temporal_probes or HAND_WALK)}
            subset = [r for r in ordered if r["probe"] in probes]
            if subset:
                result["templates"][name] = composition(subset)
                if name == "reverse":
                    reversed_rows = []
                    for row in subset:
                        flipped = probe_scores(row["expected_events"][::-1], row["events_s"],
                                               row["scores"]["completed"])
                        reversed_rows.append(dict(row, scores=flipped))
                    result["templates"][name]["strict_reversed"] = composition(reversed_rows)["strict"]
        if temporal_probes:
            result["paired_temporal"] = paired_temporal(ordered, temporal_probes)
        if any("bend" in r["expected_events"] for r in ordered):
            result["strict_by_bend_cm"] = {cm: bend_sensitivity(ordered, cm / 100) for cm in (14, 12, 10, 8)}
        for event, sign in (("walk_forward", 1), ("walk_backward", -1)):
            subset = [r for r in ordered if event in r["expected_events"]]
            planned = [r for r in subset if float(r["plan"][-1, 0]) * sign >= .35]
            hands = [r for r in subset if any(e.startswith("raise_") for e in r["expected_events"])]
            result[event] = dict(clips=len(subset), plan_35cm=len(planned),
                                 detected=sum(r["events_s"][event] is not None for r in subset),
                                 detected_in_plan_hits=sum(r["events_s"][event] is not None for r in planned),
                                 with_hand=composition(hands))
    turns = [r for r in rows if "angle_hit_30" in r["scores"]]
    if turns:
        result["turns"] = turn_stats(turns)
    result["single_actions"] = {
        g[0]["probe"]: dict(clips=len(g), success=sum(r["scores"]["measured_actions_ok"] for r in g),
                            false_turns=sum(r["scores"].get("false_turn", False) for r in g))
        for g in by([r for r in rows if len(r["expected_events"]) == 1 and "angle_hit_30" not in r["scores"]], "probe")
    }
    return result


def reference_stats(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    scores = [r["scores"]["generated_cfg0"] for r in rows]
    metrics = ("rollout_loss", "root_m", "pose_m", "end_heading_error_deg", "reference_event_recall")
    values = {key: [s[key] for s in scores if s.get(key) is not None] for key in metrics}
    return dict(clips=len(rows), with_events=len(values["reference_event_recall"]),
                **{key: mean(items) for key, items in values.items() if items})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path, nargs="*", default=[
        Path("runs/latent_diffusion_b/eval_120_cfg1"), Path("runs/latent_diffusion_b_z_r_bones/paired_base")])
    parser.add_argument("--manifest", type=Path, help="Count training examples against the recorded manifest hash")
    args = parser.parse_args()
    rows, seeds, signature = [], set(), None
    for directory in args.exports:
        config, batch = read_run(directory)
        current = {k: v for k, v in config.items() if k not in ("checkpoint", "sample_seeds")}
        current["encoder"] = {k: v for k, v in config["encoder"].items() if k != "llm2vec_device"}
        if (signature is not None and current != signature) or seeds.intersection(config["sample_seeds"]):
            raise ValueError("Only pool identical evaluation settings and weights with disjoint seeds")
        signature = current
        seeds.update(config["sample_seeds"])
        rows.extend(batch)
    temporal = signature.get("temporal", {})
    temporal_probes = ({name.removeprefix("mix_") for name in temporal["local_prompts"]}
                       if temporal.get("explicit_phases") else ())
    result = report(rows, temporal_probes)
    result["reference_by_export"] = {
        str(d): reference_stats(d / "references/results.jsonl")
        for d in args.exports if (d / "references/results.jsonl").is_file()
    }
    if args.manifest:
        if not (signature.get("manifest") or {}).get("sha256"):
            parser.error("--manifest needs an evaluation with a recorded Bones manifest hash")
        result["manifest"] = manifest_counts(args.manifest, signature["manifest"]["sha256"])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
