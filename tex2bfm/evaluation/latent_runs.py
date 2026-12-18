"""Find inference checkpoints and the exact FB/VAE files recorded at training time."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from pickle import UnpicklingError
import warnings
from zipfile import is_zipfile

import torch

from tex2bfm.artifacts import file_sha256
from tex2bfm.models.latent_diffusion import inference as diffusion
from tex2bfm.models.latent_flow_cross_attention import inference as cross
from tex2bfm.models.latent_flow_matching import inference as flow

LOADERS = {module.CHECKPOINT_FORMAT: module.load_model for module in (diffusion, flow, cross)}


@dataclass
class GeneratorRun:
    name: str
    checkpoint: Path
    meta: dict
    fb: Path
    vae: Path | None
    vae_config: Path | None

    @property
    def space(self):
        return self.meta.get("space", "m")

    def describe(self):
        return dict(checkpoint=str(self.checkpoint), format=self.meta["format"], space=self.space,
                    step=self.meta.get("step"), fb=str(self.fb), vae=str(self.vae) if self.vae else None,
                    vae_config=str(self.vae_config) if self.vae_config else None,
                    codec_hashes=self.meta["codec_hashes"])


def checkpoint_candidates(files):
    """One preferred training snapshot per folder, plus individually named exports."""
    named, snapshots = [], []
    for path in sorted(files):
        step = path.stem.removeprefix("ckpt_step_")
        if path.stem in ("best", "last"):
            snapshots.append((2 if path.stem == "best" else 1, 0, path))
        elif step != path.stem and step.isdecimal():
            snapshots.append((0, int(step), path))
        else:
            named.append(path)
    if snapshots:
        yield max(snapshots)[-1]
    yield from named


def find_generators(root):
    folders = {}
    for path in root.rglob("*"):
        if path.suffix in (".pt", ".pth") and path.is_file():
            folders.setdefault(path.parent, []).append(path)
    for folder in sorted(folders):
        for path in checkpoint_candidates(folders[folder]):
            try:
                payload = torch.load(path, weights_only=True, map_location="meta", mmap=is_zipfile(path))
            except (UnpicklingError, EOFError, RuntimeError, ValueError) as error:
                warnings.warn(f"Skipping {path} ({type(error).__name__})")
                continue
            if isinstance(payload, dict) and payload.get("format") in LOADERS:
                keys = ("format", "space", "step", "model_config", "schema", "codec_hashes",
                        "dataset_v2", "text", "qwen_model")
                yield path, {key: payload[key] for key in keys if key in payload}


def discover_runs(root, fb_source=None, vae_dirs=()):
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    generators = list(find_generators(root))
    if not generators:
        raise ValueError(f"No Diffusion, Flow or Flow Cross checkpoints in {root}")
    fb_dirs = [fb_source] if fb_source else [
        Path("assets/fb"), Path("/home/jovyan/Metamotivo/metamotivo-M-1"),
        *(path.parent for path in sorted(root.rglob("model.safetensors"))),
    ]
    configs = [directory / "vae_model_config.json" for directory in (Path("assets/vae"), Path("runs/vae_bones_m1"))]
    for directory in (*vae_dirs, root):
        configs.extend(sorted(directory.rglob("vae_model_config.json")))
    digest = cache(file_sha256)

    def matches(path, expected):
        return path.is_file() and digest(path) == expected

    runs = []
    for path, meta in generators:
        hashes = meta["codec_hashes"]
        fb = next((p for p in fb_dirs if matches(p / "config.json", hashes["fb_config"])
                   and matches(p / "model.safetensors", hashes["fb_weights"])), None)
        if fb is None:
            raise FileNotFoundError(f"{path}: no matching Meta Motivo files. Supply --fb-source")
        vae = config = None
        if meta.get("space", "m") == "m":
            for candidate in configs:
                if not matches(candidate, hashes["vae_config"]):
                    continue
                vae = next((p for p in sorted(candidate.parent.iterdir()) if p.suffix in (".pt", ".pth")
                            and matches(p, hashes["vae_weights"])), None)
                if vae is not None:
                    config = candidate
                    break
            if vae is None:
                raise FileNotFoundError(f"{path}: no matching VAE config and weights. Supply --vae-dir")
        runs.append(GeneratorRun(str(path.relative_to(root)), path, meta, fb, vae, config))
    return runs
