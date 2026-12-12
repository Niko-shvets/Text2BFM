"""Match Bones Seed event clips to their blends and export phase annotations."""

import argparse
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import re

import numpy as np
from tqdm.auto import tqdm

from tex2bfm.data.shards import LazyMotionShardDataset


BLEND_NAME = re.compile(r"(?P<timeline>.+)_blend_\d+_size_(?P<size>\d+)_events_(?P<first>\d+)_(?P<last>\d+)")
FRAME_TOLERANCE = 2
POSITION_LIMIT_M = 0.03
ROOT_ROTATION_LIMIT_RAD = 0.10
JOINT_LIMIT_RAD = 0.05


def pose_error(event, blend):
    position = np.sqrt(np.mean(np.sum((event[:, :3] - blend[:, :3]) ** 2, axis=1)))
    root_a, root_b = event[:, 3:7], blend[:, 3:7]
    cosine = np.abs(np.sum(root_a * root_b, axis=1))
    cosine /= np.linalg.norm(root_a, axis=1) * np.linalg.norm(root_b, axis=1)
    rotation = np.sqrt(np.mean((2 * np.arccos(np.clip(cosine, 0, 1))) ** 2))
    delta = event[:, 7:] - blend[:, 7:]
    delta = np.arctan2(np.sin(delta), np.cos(delta))
    joints = np.sqrt(np.mean(delta ** 2))
    errors = {"root_position_rms_m": float(position), "root_rotation_rms_rad": float(rotation),
              "joint_angle_rms_rad": float(joints)}
    relative = max(position / POSITION_LIMIT_M, rotation / ROOT_ROTATION_LIMIT_RAD, joints / JOINT_LIMIT_RAD)
    return float(relative), errors


def read_qpos(dataset, index):
    record = dataset.records[index]
    qpos = dataset[index].get("qpos")
    if qpos is None or qpos.shape != (record.z_length + 1, 76):
        return None
    qpos = qpos.astype(np.float64, copy=False)
    if not np.isfinite(qpos).all() or np.any(np.linalg.norm(qpos[:, 3:7], axis=1) < 1e-8):
        return None
    return qpos


def aligned_phases(blend, events, source_starts=None):
    """Find event starts near the source timeline or cumulative event lengths."""
    # Keep the lowest-error path to each start that follows the preceding event.
    paths = {0: ((0.0, 0), [])}
    nominal_start = 0
    horizon = len(blend) - 1
    previous_steps = 0
    for event_idx, event in enumerate(events):
        expected_start = nominal_start if source_starts is None else source_starts[event_idx]
        event_steps = len(event) - 1
        starts = (0,) if event_idx == 0 else range(max(1, expected_start - FRAME_TOLERANCE),
                                                 min(horizon - 1, expected_start + FRAME_TOLERANCE) + 1)
        options = {}
        for start in starts:
            if event_idx == len(events) - 1 and abs(start + event_steps - horizon) > FRAME_TOLERANCE:
                continue
            predecessors = [(score, phases) for prev, (score, phases) in paths.items()
                            if event_idx == 0 or (start > prev and abs(start - prev - previous_steps) <= FRAME_TOLERANCE)]
            if not predecessors:
                continue
            count = min(len(event), len(blend) - start)
            if count < 2 or len(event) - count > FRAME_TOLERANCE:
                continue
            score, errors = pose_error(event[:count], blend[start:start + count])
            if score <= 1:
                (before, drift), phases = min(predecessors, key=lambda entry: entry[0])
                options[start] = (before + score, drift + abs(start - expected_start)), [*phases, (start, errors)]
        if not options:
            return None
        paths = options
        nominal_start += event_steps
        previous_steps = event_steps
    return min(paths.values(), key=lambda entry: entry[0])[1]


def build_row(dataset, index, lookups, match, max_steps, temporal_labels=None, fps=30):
    blend = dataset.records[index]
    if not 1 <= blend.z_length <= max_steps:
        return "outside_horizon", None
    timeline = match["timeline"]
    first, last = int(match["first"]), int(match["last"])
    if last - first + 1 != int(match["size"]) or last <= first:
        return "invalid_event_range", None
    event_indices = [lookups.get(f"{timeline}_event_{event}") for event in range(first, last + 1)]
    if any(i is None for i in event_indices):
        return "missing_events", None
    records = [dataset.records[i] for i in event_indices]
    texts = [" ".join(record.text.split()) for record in records]
    # The blend builder strips terminal periods before joining event captions.
    joined = " and then ".join(text.rstrip(". ") for text in texts)
    if not all(texts) or joined != " ".join(blend.text.split()).rstrip(". "):
        return "caption_mismatch", None

    source_events = source_starts = None
    if temporal_labels is not None:
        source_events = temporal_labels.get(timeline, [])[first:last + 1]
        if len(source_events) != len(records):
            return "missing_temporal_labels", None
        source_texts = [" ".join(event["description"].split()) for event in source_events]
        if [text.rstrip(". ") for text in source_texts] != [text.rstrip(". ") for text in texts]:
            return "temporal_caption_mismatch", None
        intervals = [(float(event["start_time"]), float(event["end_time"])) for event in source_events]
        if any(not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end) for start, end in intervals):
            return "invalid_source_intervals", None
        if any(abs(next_start - end) * fps > 1 for (_, end), (next_start, _) in zip(intervals, intervals[1:])):
            return "noncontiguous_source_intervals", None
        origin = intervals[0][0]
        duration = round((intervals[-1][1] - origin) * fps)
        if abs(duration - blend.z_length) > FRAME_TOLERANCE:
            return "source_duration_mismatch", None
        source_starts = [round((start - origin) * fps) for start, _ in intervals]
    blend_pose = read_qpos(dataset, index)
    event_poses = [read_qpos(dataset, i) for i in event_indices]
    if blend_pose is None or any(pose is None or len(pose) < 2 for pose in event_poses):
        return "missing_or_invalid_qpos", None
    alignment = aligned_phases(blend_pose, event_poses, source_starts)
    if alignment is None:
        return "pose_mismatch", None

    ends = [*(start for start, _ in alignment[1:]), blend.z_length]
    phases = [{"start_step": start, "end_step_exclusive": end, "text": text,
               "event_record_id": event.record_id, "event_name": event.name, "alignment": errors}
              for (start, errors), end, text, event in zip(alignment, ends, texts, records)]
    if source_events is not None:
        for event_index, (phase, event) in enumerate(zip(phases, source_events), first):
            phase.update(source_event_index=event_index, source_start_s=event["start_time"],
                         source_end_s=event["end_time"])
    source_id = re.sub(r"__A\d+$", "", timeline.removesuffix("_M"))
    return "matched", {"record_id": blend.record_id, "name": blend.name, "timeline_id": timeline,
                       "source_id": source_id, "text": blend.text, "steps": blend.z_length, "phases": phases}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--temporal-labels", type=Path, help="Original Bones Seed timeline JSONL for source timestamps")
    parser.add_argument("--fps", type=float, default=30, help="Control rate of the cached motions")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--shard", action="append", help="Limit blend selection to these shard names")
    parser.add_argument("--max-steps", type=int, default=256)
    args = parser.parse_args(argv)
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be positive and finite")
    if args.output_root.exists():
        parser.error("Choose a new --output-root")

    shards = set(args.shard or ())
    counts = Counter()
    temporal_labels = None
    if args.temporal_labels is not None:
        with args.temporal_labels.open(encoding="utf-8-sig") as stream:
            temporal_labels = {}
            for line in stream:
                if line.strip():
                    timeline = json.loads(line)
                    temporal_labels[timeline["filename"]] = timeline["events"]
    with closing(LazyMotionShardDataset(args.cache_manifest, include_optional_state=True, optional_state_fields=("qpos",),
                                        include_motion_embedding=False, include_text_features=False)) as dataset:
        known_shards = {r.shard for r in dataset.records}
        if shards - known_shards:
            parser.error(f"Unknown shards: {sorted(shards - known_shards)}")
        lookup = {record.name: i for i, record in enumerate(dataset.records)}
        if len(lookup) != len(dataset):
            parser.error("Motion names must be unique for matching event clips")
        blends = []
        for index, record in enumerate(dataset.records):
            if shards and record.shard not in shards:
                continue
            match = BLEND_NAME.fullmatch(record.name)
            if match is not None:
                blends.append((index, match))
        args.output_root.mkdir(parents=True)
        with (args.output_root / "phase_manifest.jsonl").open("w", encoding="utf-8") as report:
            for index, match in tqdm(blends, desc="Aligning phases", unit="clip"):
                counts["blends"] += 1
                status, row = build_row(dataset, index, lookup, match, args.max_steps, temporal_labels, args.fps)
                counts[status] += 1
                if row is not None:
                    report.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    summary = {"counts": dict(counts), "max_steps": args.max_steps, "shards": sorted(shards), "fps": args.fps,
               "temporal_labels": str(args.temporal_labels) if args.temporal_labels is not None else None,
               "frame_tolerance": FRAME_TOLERANCE, "root_position_limit_m": POSITION_LIMIT_M,
               "root_rotation_limit_rad": ROOT_ROTATION_LIMIT_RAD, "joint_angle_limit_rad": JOINT_LIMIT_RAD}
    (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
