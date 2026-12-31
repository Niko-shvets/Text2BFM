"""Read-only EMA diagnostics, separate from the training sampler."""
from collections import defaultdict
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def report_splits(validation_number, final):
    if final:
        return ("val", "train")
    return ("val",) if validation_number % 4 == 0 else ()


def representatives(labels, distance):
    result = {}
    for i, key in enumerate(labels):
        if key not in result or distance[i] < distance[result[key]]:
            result[key] = i
    return result


def report_probes(labels, per_cluster, seed):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    return sorted(int(i) for ids in groups.values()
                  for i in rng.choice(ids, min(per_cluster, len(ids)), replace=False))


def write_summary(out, step, split, dataset, index, indices, errors, checks):
    """Report each split's nearest real clip and average errors over measured clips."""
    labels = getattr(index, split)
    reps = representatives(labels, getattr(index, split + "_distance"))
    measured = defaultdict(list)
    for offset, i in enumerate(indices):
        measured[labels[i]].append(offset)
    failures = defaultdict(list)
    for i, trial in checks:
        failures[labels[i]].append(trial["failed"])
    rows = []
    for label in sorted(reps):
        clip = dataset.records[reps[label]]
        ids = measured[label]
        failed = failures[label]
        rows.append(dict(cluster=label, representative=clip.text, mean_flow=float(errors["flow"][ids].mean()),
                         mean_oracle_flow=float(errors["oracle_flow"][ids].mean()), clips=len(ids),
                         ts_failure_rate=float(np.mean(failed)) if failed else "", ts_trials=len(failed),
                         name=clip.name, record_id=clip.record_id))
    directory = out / "clusters"
    directory.mkdir(exist_ok=True)
    path = directory / f"{split}_{step:09d}.csv"
    with NamedTemporaryFile("w", dir=directory, encoding="utf-8-sig", newline="", delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    Path(f.name).replace(path)
    return path
