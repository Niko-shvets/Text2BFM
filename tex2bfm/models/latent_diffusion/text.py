"""Cache one frozen LLM2Vec vector per distinct manifest caption."""

from bisect import bisect_left
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from tqdm.auto import tqdm


class CaptionVectors:
    def __init__(self, vectors, captions, metadata):
        self.vectors = vectors
        self.indices = {caption: i for i, caption in enumerate(captions)}
        self.metadata = metadata

    def batch(self, texts, device):
        return self.vectors[[self.indices[text] for text in texts]].to(device, dtype=torch.float32)


def caption_index(captions):
    captions = sorted(set(captions))
    if not captions:
        raise ValueError("Expected captions to encode")
    fingerprint = hashlib.sha256()
    for caption in captions:
        fingerprint.update(json.dumps(caption, ensure_ascii=False).encode("utf-8"))
        fingerprint.update(b"\n")
    return captions, fingerprint.hexdigest()


def lookup_cached_caption(path, captions, caption, expected_metadata, text_dim):
    """Read one row from a training cache using the original set of captions."""
    captions, fingerprint = caption_index(captions)
    if fingerprint != expected_metadata["captions_sha256"]:
        raise ValueError("The manifest caption set does not match the checkpoint's text cache index")
    index = bisect_left(captions, caption)
    if index == len(captions) or captions[index] != caption:
        raise LookupError("Caption is absent from the training text cache")
    with safe_open(path, framework="pt", device="cpu") as source:
        metadata = json.loads((source.metadata() or {}).get("caption_vectors", "{}"))
        if metadata != expected_metadata:
            raise ValueError("Text cache metadata does not match the checkpoint")
        embeddings = source.get_slice("embeddings")
        if embeddings.get_shape() != [len(captions), text_dim]:
            raise ValueError("Text cache has an unexpected embedding shape")
        vector = embeddings[index:index + 1]
    if not torch.isfinite(vector).all():
        raise ValueError("Cached caption vector contains NaN or Inf")
    return vector


def load_or_encode(path, captions, encoder, batch_size):
    captions, fingerprint = caption_index(captions)
    identity = {
        "format": "tex2bfm_llm2vec_v1",
        "captions_sha256": fingerprint,
        "sources": encoder.sources,
        "conditioning": "pooled",
    }
    path = Path(path)
    if path.exists():
        return read_cached_vectors(path, captions, fingerprint, identity, encoder.global_dim)

    metadata = {**identity, "encoder": encoder.metadata,
                "encoder_dtype": str(encoder.dtype(encoder.llm2vec_device)), "cache_dtype": "bfloat16"}
    vectors = torch.empty((len(captions), encoder.global_dim), dtype=torch.bfloat16)
    for start in tqdm(range(0, len(captions), batch_size), desc="Encoding unique captions", unit="batch"):
        texts = captions[start:start + batch_size]
        vectors[start:start + len(texts)] = encoder(texts)["vtxt"].to(device="cpu", dtype=vectors.dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A reader sees either the complete cache or no file.
    with NamedTemporaryFile(dir=path.parent, suffix=".safetensors", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        save_file({"embeddings": vectors}, str(temporary_path),
                  metadata={"caption_vectors": json.dumps(metadata, ensure_ascii=False)})
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return CaptionVectors(vectors, captions, metadata)


def read_cached_vectors(path, captions, fingerprint, expected_metadata, text_dim):
    if fingerprint != expected_metadata["captions_sha256"]:
        raise ValueError(f"{path} belongs to a different set of captions")
    with safe_open(path, framework="pt", device="cpu") as source:
        metadata = json.loads(source.metadata()["caption_vectors"])
        if any(metadata.get(key) != value for key, value in expected_metadata.items()):
            raise ValueError(f"{path} belongs to other captions or encoder sources")
        vectors = source.get_tensor("embeddings")
    if vectors.shape != (len(captions), text_dim) or not torch.isfinite(vectors).all():
        raise ValueError(f"{path} contains invalid caption vectors")
    return CaptionVectors(vectors, captions, metadata)
