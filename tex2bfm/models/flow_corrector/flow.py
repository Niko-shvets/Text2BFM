"""Frozen text-to-motion baselines for training on the same inputs as free inference."""

from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from tex2bfm.models.latent_diffusion.model import integrate_root, interval_frames
from tex2bfm.models.latent_diffusion.text import caption_index, read_cached_vectors
from tex2bfm.models.latent_flow_cross_attention import inference as cross
from tex2bfm.models.latent_flow_matching import inference as flow


def uses_qwen(checkpoint):
    if checkpoint is None:
        return False
    header = torch.load(checkpoint, map_location="meta", weights_only=True)
    if header.get("format") not in (cross.CHECKPOINT_FORMAT, flow.CHECKPOINT_FORMAT):
        raise ValueError("Expected a Flow Matching or Flow Cross checkpoint")
    return header["format"] == cross.CHECKPOINT_FORMAT


class FrozenFlow:
    def __init__(self, args, codec, schema, hashes, train, val):
        self.cross = train.include_text_features
        loader = cross if self.cross else flow
        self.model, payload = loader.load_model(args.flow_checkpoint, codec.device)
        if (payload["codec_hashes"] != hashes or payload["schema"] != schema.to_dict()
                or payload.get("space", "m") != args.space or self.model.config.fps != 30
                or self.model.compression != codec.compression or self.model.latent_dim != codec.latent_dim):
            raise ValueError("Incompatible Flow codec, space, FPS or HumEnv schema")
        if self.model.root_head is None:
            raise ValueError("Flow needs a pelvis plan, use variant B, C or D")
        records = [r for ds in (train, val) for r in ds.records]
        if max(r.z_length for r in records) > self.model.config.max_steps:
            raise ValueError("Clips exceed Flow horizon, set --max-steps to match Flow training")
        captions, digest = caption_index(r.text for r in records)
        self.vectors = read_cached_vectors(args.text_cache or Path(payload["text_cache"]),
                                           captions, digest, payload["text"], self.model.text_dim)
        self.codec = codec
        self.steps = args.inference_steps

    @torch.no_grad()
    def predict(self, records, seed):
        device = self.codec.device
        horizons = [r["z_length"] for r in records]
        lengths = torch.tensor(horizons, device=device)
        text = self.vectors.batch([r["text"] for r in records], device)
        options = {}
        if self.cross:
            for name, key in (("text_tokens", "ctxt_qwen"), ("text_mask", "ctxt_mask")):
                options[name] = pad_sequence([torch.as_tensor(r[key]) for r in records], batch_first=True).to(device)
        sample = self.model.sample(text, lengths, steps=self.steps, guidance=1.,
                                   generator=torch.Generator(device=device).manual_seed(seed), **options)
        z = self.codec.decode(sample.latent, horizons).cpu().numpy()
        frames = interval_frames(lengths, sample.root.shape[1], self.codec.compression)
        path = integrate_root(sample.root, frames / self.model.config.fps).cpu().numpy()
        result = []
        for i, size in enumerate(horizons):
            steps = frames[i].cpu().numpy()
            nodes = np.r_[0, steps[steps > 0].cumsum()]
            result.append(dict(z=z[i, :size], root_frames=nodes, root_xy_yaw=path[i, :len(nodes)]))
            if self.codec.vae is not None:
                result[-1]["m"] = sample.latent[i, :len(nodes)-1].cpu().numpy()
        return result
