"""Resident G models for comparing the same prompt, initial state and seeds in a notebook."""
from dataclasses import dataclass
from pathlib import Path

import torch

from tex2bfm.data.shards import LazyMotionShardDataset
from tex2bfm.models.latent_diffusion.data import codec_hashes, humenv_schema, load_codec
from tex2bfm.models.latent_diffusion.motion_plan import load_planner, plan_with_loaded_model
from tex2bfm.physics.controller import execute_contexts, proprio
from tex2bfm.text.online import OnlineTextEncoder

from .inference import events_for_prompt, generate, load_pair, prompt_inputs


@dataclass
class Request:
    prompt: str
    horizon: int
    events: list
    initial: dict
    conditions: dict
    mix: bool
    reference: dict | None


class ValidationSession:
    """Load every selected pair and one shared copy of each frozen model."""

    def __init__(self, checkpoints, fb_source, vae_checkpoint, vae_config, *, device, llm_device,
                 qwen_device, llm_base=None, llm_adapter=None, qwen_model=None,
                 mix_planner=None, planner_device=None, env_seed=42):
        from humenv import HumEnv

        self.device = torch.device(device)
        self.env_seed = env_seed
        self.fps = 30
        self.models = {}
        self.steps = {}
        self.planner_device = planner_device or llm_device
        if not checkpoints:
            raise ValueError("Select at least one pair of G checkpoints")
        paths = (fb_source, vae_checkpoint, vae_config)
        hashes = codec_hashes(*paths)
        sources = None
        for encoder, (motion_path, plan_path) in checkpoints.items():
            motion, meta, planner, other = load_pair(motion_path, plan_path, self.device, hashes)
            if planner is None or motion.config.encoder != encoder or motion.config.fps != self.fps:
                raise ValueError(f"Check the motion/plan pair for {encoder}")
            if sources is None:
                sources = meta["text"]["sources"]
                schema = meta["schema"]
                options = dict(meta["text"]["encoder"], llm2vec_device=llm_device)
            if meta["text"]["sources"] != sources or meta["schema"] != schema:
                raise ValueError("Both pairs must use the same LLM2Vec and HumEnv schema")
            if encoder == "llm2vec_qwen":
                qwen_model = qwen_model or meta["qwen_model"]
                self.qwen_source = meta["qwen_model"]
            self.steps[encoder] = dict(motion=meta["step"], plan=other["step"])
            self.models[encoder] = (motion, planner)
            print(f"{encoder} · motion {meta['step']:,} · plan {other['step']:,}", flush=True)

        self.text_sources = sources
        self.schema = schema
        self.max_horizon = min(m.config.max_steps for pair in self.models.values() for m in pair)
        self.codec = load_codec(*paths, self.device)
        if llm_base:
            options["llm2vec_base"] = str(llm_base)
        if llm_adapter:
            options["llm2vec_adapter"] = str(llm_adapter)
        self.llm = OnlineTextEncoder(**options)
        print(f"LLM2Vec · {llm_device}", flush=True)
        _ = self.llm.llm2vec  # Resolve lazy properties now, before the first validation request.
        self.qwen = None
        if "llm2vec_qwen" in self.models:
            print(f"Qwen Embedding · {qwen_device}", flush=True)
            self.qwen = OnlineTextEncoder(global_encoder="qwen", conditioning="qwen_tokens",
                                          qwen_device=qwen_device, qwen_model=str(qwen_model), local_files_only=True)
            _ = self.qwen.qwen
        self.splitter = None
        if mix_planner:
            print(f"{mix_planner} · {self.planner_device}", flush=True)
            self.splitter = load_planner(mix_planner, self.planner_device)
        self.env = HumEnv(state_init="Default", render_mode=None)
        if humenv_schema(self.env, self.fps).to_dict() != schema:
            self.env.close()
            raise ValueError("HumEnv schema mismatch")

    @torch.inference_mode()
    def prepare(self, prompt, horizon, *, clip=None, mix=False, specification=None):
        """Encode a request once. No reference poses after frame zero are passed to G."""
        if not isinstance(horizon, int) or not 1 <= horizon <= self.max_horizon:
            raise ValueError(f"Expected 1..{self.max_horizon} transitions")
        prompt = prompt.strip()
        if mix and specification == "auto":
            if self.splitter is None:
                raise ValueError("Load a Mix planner in setup or use explicit phases")
            plan = plan_with_loaded_model(prompt, self.fps, horizon, *self.splitter, self.planner_device)
            specification = plan.as_dict(self.fps)
        events = events_for_prompt(prompt, horizon, specification)
        if mix and len(events) < 2:
            raise ValueError("Temporal Mix requires two or more phases. Use 'then' or give an explicit plan.")
        state = None if clip is None else {k: clip[k][0].copy() for k in ("qpos", "qvel")}
        obs, _ = self.env.reset(seed=self.env_seed, options=state)
        initial = {k: getattr(self.env.unwrapped.data, k).copy() for k in ("qpos", "qvel")}
        texts = list(dict.fromkeys([prompt, *(event["text"] for event in events)]))
        values = self.llm(texts)["vtxt"].to(device=self.device, dtype=torch.bfloat16).float()
        vectors = dict(zip(texts, values))
        conditions = {}
        for encoder in self.models:
            qwen = self.qwen if encoder == "llm2vec_qwen" else None
            conditions[encoder] = prompt_inputs(prompt, events, proprio(obs), vectors, qwen, temporal_mix=mix)
        return Request(prompt, horizon, events, initial, conditions, mix, clip)

    @torch.inference_mode()
    def run(self, request, *, seed=12345, plan_seed=12346, steps=50, plan_steps=20, cfg=1.):
        if request.mix and cfg != 1:
            raise ValueError("Temporal Mix requires CFG = 1")
        results = {}
        for encoder, (motion, planner) in self.models.items():
            text, inputs = request.conditions[encoder]
            sample = generate(motion, self.codec, text, inputs, request.horizon, planner=planner,
                              seed=seed, plan_seed=plan_seed, steps=steps, plan_steps=plan_steps,
                              cfg=cfg, temporal_mix=request.mix)
            trace, status = execute_contexts(self.env, self.codec.fb, sample["z"], request.initial,
                                             self.device, self.env_seed, stop_on_invalid=True)
            results[encoder] = dict(sample=sample, trace=trace, status=status)
        return results


class ClipSearch:
    """Index the manifest once and read poses for only the selected clip."""

    def __init__(self, manifest, max_horizon):
        self.dataset = LazyMotionShardDataset(Path(manifest), include_motion_embedding=False,
                                              include_text_features=False, optional_state_fields=("qpos", "qvel"))
        shards = {r.shard for r in self.dataset.records}
        available = {s for s in shards if (self.dataset.cache_dir / s).is_file()}
        self.indices = [i for i, r in enumerate(self.dataset.records)
                        if r.shard in available and 0 < r.z_length <= max_horizon and r.text.strip()]

    def find(self, keyword, split="val"):
        query = " ".join(keyword.casefold().split())
        records = self.dataset.records
        return [i for i in self.indices if (split is None or records[i].split == split)
                and (query in " ".join(records[i].text.casefold().split())
                     or query in records[i].name.casefold() or query in records[i].record_id.casefold())]

    def read(self, index):
        try:
            item = self.dataset[index]
        finally:
            self.dataset.close()
        if any(k not in item or len(item[k]) < item["z_length"] + 1 for k in ("qpos", "qvel")):
            raise ValueError(f"Missing HumEnv poses for {item['record_id']}")
        return item
