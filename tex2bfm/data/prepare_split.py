"""Join aligned phases to Bones records and split by original take."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import re
import sys

from tqdm.auto import tqdm


SUFFIX = re.compile(r"_event_\d+$|_blend_\d+_size_\d+_events_\d+_\d+$")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache-manifest", "phase-manifest", "metadata", "train-split", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--test-split", type=Path, action="append", required=True)
    parser.add_argument("--max-steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-policy", choices=("strict-take", "official-train"), default="strict-take",
                        help="Official train excludes test motions and mirrors. Strict take excludes related takes too.")
    args = parser.parse_args()
    if args.output.resolve().parent != args.cache_manifest.resolve().parent:
        parser.error("--output must be beside the original manifest so shard paths resolve")

    with args.metadata.open(encoding="utf-8-sig", newline="") as stream:
        takes = {r["filename"]: r["take_name"] for r in csv.DictReader(stream)}
    train_names = {Path(p.strip()).stem
                   for p in args.train_split.read_text(encoding="utf-8-sig").splitlines() if p.strip()}
    test_names = {Path(p.strip()).stem for file in args.test_split
                  for p in file.read_text(encoding="utf-8-sig").splitlines() if p.strip()}
    if not test_names:
        parser.error("Test split files contain no motion names")
    missing_test = test_names - takes.keys()
    if missing_test:
        examples = ", ".join(sorted(missing_test)[:5])
        parser.error(f"{len(missing_test)} test motions are missing from the metadata, so their takes "
                     f"cannot be excluded from training. Examples: {examples}")
    missing_train = train_names - takes.keys()
    train_names.intersection_update(takes)
    if not train_names:
        parser.error("No train motion names matched the Bones metadata")
    if missing_train:
        examples = ", ".join(sorted(missing_train)[:5])
        print(f"Skipping {len(missing_train)} train motions missing from the Bones metadata. "
              f"Examples: {examples}", file=sys.stderr, flush=True)
    # Mirror names share the original take even if only one variant is on a test list.
    test_takes = {takes[name] for name in test_names}
    test_originals = {name.removesuffix("_M") for name in test_names}
    eligible = {name for name in train_names
                if takes[name] and name.removesuffix("_M") not in test_originals
                and (args.split_policy == "official-train" or takes[name] not in test_takes)}

    with args.phase_manifest.open(encoding="utf-8") as stream:
        phases = {row["record_id"]: row for row in map(json.loads, stream)}
    with args.cache_manifest.open(encoding="utf-8-sig") as stream:
        lines = tqdm(stream, desc="Reading cache manifest", unit="record", unit_scale=True)
        rows = {row["record_id"]: row for row in map(json.loads, lines)}
    selected = []
    for record_id, row in tqdm(rows.items(), desc="Selecting motions", unit="record", unit_scale=True):
        name = row["name"]
        original = SUFFIX.sub("", name)
        if original not in eligible or not 1 <= row["z_length"] <= args.max_steps:
            continue
        if record_id in phases:
            timeline = phases[record_id]
            intervals = []
            end = 0
            for phase in timeline["phases"]:
                start, stop = phase["start_step"], phase["end_step_exclusive"]
                event = rows[phase["event_record_id"]]
                if start != end or stop <= start or SUFFIX.sub("", event["name"]) != original:
                    raise ValueError(f"{record_id}: invalid phase boundaries or event source")
                intervals.append([start, stop, event["shard"], event["local_index"]])
                end = stop
            if timeline["timeline_id"] != original or end != row["z_length"] or len(intervals) < 2:
                raise ValueError(f"{record_id}: phases do not cover the motion")
            row["phases"] = intervals
        elif not re.search(r"_event_\d+$", name):
            continue
        selected.append((takes[original], row))

    groups = sorted({take for take, _ in selected})
    random.Random(args.seed).shuffle(groups)
    dev = set(groups[:max(1, round(0.1 * len(groups)))])
    counts = Counter(("val" if take in dev else "train", bool(row.get("phases")))
                     for take, row in selected)
    if len(counts) != 4:
        parser.error("Need both aligned blends and single events in train and dev")
    with args.output.open("x", encoding="utf-8") as stream:
        for take, row in tqdm(selected, desc="Writing training manifest", unit="record", unit_scale=True):
            row["split"] = "val" if take in dev else "train"
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    for (split, phase), count in sorted(counts.items()):
        print(f"{split} {'blends' if phase else 'events'}: {count}")


if __name__ == "__main__":
    main()
