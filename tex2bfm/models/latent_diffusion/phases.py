"""Resolve Bones phase captions and pack their cached vectors for the denoiser."""

import json

import torch


def phase_captions(manifest, train, val):
    index = {(record.split, record.shard, record.local_index): record.text
             for dataset in (train, val) for record in dataset.records}
    clips = [record for dataset in (train, val) for record in dataset.records if record.phases]
    missing = {(record.split, shard, row) for record in clips for _, _, shard, row in record.phases} - index.keys()
    if missing:
        # A phase source can be longer than the clips retained by the diffusion loader.
        with manifest.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    source = json.loads(line)
                    key = (source.get("split", "train"), source["shard"], source["local_index"])
                    if key in missing:
                        index[key] = source["text"]
    captions = {}
    for record in clips:
        phases = []
        boundary = 0
        for start, stop, shard, row in record.phases:
            text = index.get((record.split, shard, row), "")
            if not text.strip() or start != boundary or not start < stop <= record.z_length:
                raise ValueError(f"{record.record_id}: invalid phase boundaries or missing same-split caption")
            phases.append((start, stop, text))
            boundary = stop
        if boundary != record.z_length:
            raise ValueError(f"{record.record_id}: phases must cover the entire clip")
        captions[record.record_id] = phases
    return captions


def phase_batch(raw, captions, vectors, mode, device):
    annotated = [captions.get(record_id, ()) if not is_v2 else ()
                 for record_id, is_v2 in zip(raw["record_ids"], raw["dataset_v2"], strict=True)]
    count = max(1, max(map(len, annotated)))
    spans = torch.zeros((len(annotated), count, 2), dtype=torch.long)
    indices = torch.zeros((len(annotated), count), dtype=torch.long)
    for i, phases in enumerate(annotated):
        for j, (start, stop, text) in enumerate(phases):
            spans[i, j, 0] = start
            spans[i, j, 1] = stop
            indices[i, j] = vectors.indices[text if mode == "local" else raw["text"][i]]
    return {"phase_spans": spans.to(device), "phase_vectors": vectors.vectors[indices].to(device, dtype=torch.float32)}
