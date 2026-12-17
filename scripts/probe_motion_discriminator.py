"""Cross-validate mocap vs executed motion on archived Bones reference rollouts."""

import argparse
from contextlib import closing
import csv
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from tex2bfm.data.prepare_split import SUFFIX
from tex2bfm.models.motion_discriminator import MotionDiscriminator
from tex2bfm.models.rollout_surrogate.data import ReferenceCollator
from tex2bfm.models.rollout_surrogate.model import masked_mean


def load_clips(directory, manifest, metadata):
    rows = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()]
    wanted = {row["task_name"] for row in rows}
    with manifest.open() as stream:
        names = {r["record_id"]: SUFFIX.sub("", r["name"]) for r in map(json.loads, stream) if r["record_id"] in wanted}
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        takes = {r["filename"]: (r["take_name"], r["take_actor"]) for r in csv.DictReader(stream)}
    groups, clips, losses = [], [], []
    with closing(ReferenceCollator(30)) as collator:
        for row in rows:
            groups.append(takes[names[row["task_name"]]])
            samples = row["generation"]["generated_cfg0"]
            losses.append([sample["scores"]["rollout_loss"] for sample in samples])
            traces = ["reference", "direct", "vae"] + [sample["trace"] for sample in samples]
            with np.load(directory / row["archive"]) as archive:
                if float(archive["fps"]) != 30:
                    raise ValueError("Expected 30 Hz Bones archives")
                motion = [torch.from_numpy(collator.encode(archive[f"{key}_qpos"], archive[f"{key}_qvel"]))
                          for key in traces]
                clips.append(torch.stack(motion, dim=1))
    valid = torch.arange(max(map(len, clips))) < torch.tensor(list(map(len, clips)))[:, None]
    return pad_sequence(clips, batch_first=True).transpose(1, 2), valid, groups, torch.tensor(losses)


def probe(motion, valid, groups, losses, seed, steps):
    # Hold out all crops and mirrors of each take together. Controls never enter training.
    takes = sorted(set(groups))
    if len(takes) < 4 or losses.shape[1] < 2:
        raise ValueError("Need at least four source takes and two generated seeds per clip")
    random.Random(seed).shuffle(takes)
    folds = torch.tensor([takes.index(group) % 4 for group in groups])
    scores = torch.empty(motion.shape[:2])
    torch.manual_seed(seed)
    for fold in range(4):
        train = torch.where(folds != fold)[0]
        test = torch.where(folds == fold)[0]
        std, mean = torch.std_mean(motion[train, 0][valid[train]], dim=0)
        x = (motion - mean) / std.clamp_min(.01)
        model = MotionDiscriminator(x.shape[-1], width=64)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, betas=(0., .9))
        for _ in range(steps):
            batch = train[torch.randint(len(train), (8,))]
            negative = torch.randint(3, x.shape[1], (len(batch),))
            pair = torch.cat((x[batch, 0], x[batch, negative]))
            mask = valid[batch]
            logits, _ = model(pair, mask.repeat(2, 1))
            real, fake = logits.chunk(2)
            loss = masked_mean(F.relu(1 - real) + F.relu(1 + fake), mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            for i in test:
                logits, _ = model(x[i], valid[i].expand(x.shape[1], -1))
                scores[i] = logits[:, valid[i]].mean((1, 2))
    generated = scores[:, 3:]
    left, right = torch.triu_indices(losses.shape[1], losses.shape[1], offset=1)
    gain = (generated[:, left] - generated[:, right]) * (losses[:, right] - losses[:, left])
    return dict(seed=seed, steps_per_fold=steps, takes=len(takes), clips=len(groups),
                gt_above_direct=int((scores[:, 0] > scores[:, 1]).sum()),
                gt_above_vae=int((scores[:, 0] > scores[:, 2]).sum()),
                gt_above_mean_generated=int((scores[:, 0] > generated.mean(1)).sum()),
                agrees_with_lower_rollout_loss=int((gain > 0).sum()), seed_pairs=gain.numel())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("assets/bones/cache_manifest_w05_phases_official_v2.jsonl"))
    parser.add_argument("--metadata", type=Path, default=Path("assets/bones/metadata/seed_metadata_v004.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    clips = load_clips(args.references, args.manifest, args.metadata)
    print(json.dumps(probe(*clips, args.seed, args.steps), indent=2))


if __name__ == "__main__":
    main()
