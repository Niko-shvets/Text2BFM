"""Check that manifest splits and their referenced shard files are available."""

import argparse
from collections import Counter
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)
    manifest = args.manifest.expanduser().resolve()
    counts = Counter()
    shards = set()
    with manifest.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            counts[row["split"]] += 1
            shards.add(row["shard"])
            shards.update(phase[2] for phase in row.get("phases", ()))
    print("Records by split:", dict(counts))
    missing = sorted(name for name in shards if not (manifest.parent / name).is_file())
    print(f"Shard files present: {len(shards) - len(missing)}/{len(shards)}")
    if missing:
        parser.exit(1, f"Missing shard files, first {min(5, len(missing))}: {', '.join(missing[:5])}\n")
    if not counts["train"] or not counts["val"]:
        parser.exit(1, "The training cache needs records in both train and val.\n")


if __name__ == "__main__":
    main()
