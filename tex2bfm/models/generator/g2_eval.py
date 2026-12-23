"""Frozen-motion dev rollouts for G2 checkpoint selection, using precomputed text vectors."""
from types import SimpleNamespace

import numpy as np
import torch

from tex2bfm.evaluation.probes import load_probes
from tex2bfm.models.latent_diffusion.data import codec_hashes, load_codec
from tex2bfm.physics.controller import proprio
from .inference import events_for_prompt, generate, load_pair, prompt_inputs
from .validate import SCRIPTS, PromptAudit
from .validation_report import aggregate, family, group_by

DEV = SCRIPTS / "g2_dev_prompts.json"
DEV_SEEDS = (73109, 73110)


def captions(probes, horizon):
    for pair in probes.values():
        for text, _ in pair.values():
            yield text
            for event in events_for_prompt(text, horizon):
                yield event["text"]


def reserved_texts():
    return {text for path in (DEV, SCRIPTS / "b_quality_probes.json", SCRIPTS / "b_temporal_transfer_prompts.json")
            for text in captions(load_probes(path), 120)}


def selection(rows):
    """Average full successes and same-seed pair successes. Track course separately."""
    stats = aggregate(rows)
    result = dict(success=stats["success"], macro=stats["macro"], strict=stats["strict"],
                  pairs=stats["pairs"], p_success=stats["p_success"], completed=stats["completed"],
                  slip=stats.get("low_foot_slip_rate"), angle_mae=stats.get("angle_error_deg"),
                  low_pelvis=stats.get("low_pelvis_fraction"))
    for prefix, stage in (("p_", "plan"), ("", "prompt")):
        def passes(row):
            s = row["scores"]
            return s[prefix + "success"] and not s[prefix + "course_error"]

        families = group_by(rows, family)
        macro = np.mean([np.mean([passes(r) for r in block]) for block in families.values()])
        pairs = group_by(rows, lambda r: (r["probe"], r["seed"]))
        if any(len(pair) != 2 for pair in pairs.values()):
            raise ValueError("Incomplete G2 validation pairs")
        strict = sum(all(passes(r) for r in pair) for pair in pairs.values())
        result[stage + "_strict_course"] = strict
        result[stage + "_score"] = float(.5 * macro + .5 * strict / len(pairs))
    return result


class DevRollouts(PromptAudit):
    def __init__(self, a, env, device, meta, vectors):
        hashes = codec_hashes(a.fb_source, a.vae_checkpoint, a.vae_config)
        self.motion, source, _, _ = load_pair(a.motion_checkpoint, None, device, hashes,
                                              external_plan=True, horizon=a.dev_horizon)
        if (self.motion.config.encoder != "llm2vec" or source["schema"] != meta["schema"]
                or source["text"]["sources"] != meta["text"]["sources"]):
            raise ValueError("G2 needs the same LLM2Vec, HumEnv and codec as the frozen motion model")
        codec = load_codec(a.fb_source, a.vae_checkpoint, a.vae_config, device)
        session = SimpleNamespace(env=env, device=device, fps=30, env_seed=42, codec=codec)
        super().__init__(SimpleNamespace(output_root=a.output_root, save_traces=False), session)
        self.cfg = a.dev_cfg
        self.seeds = DEV_SEEDS[:a.dev_seeds]
        self.steps = a.dev_steps
        self.plan_steps = a.dev_plan_steps
        self.motion_step = source["step"]
        self.hashes = hashes
        obs, _ = env.reset(seed=42)
        initial = {k: getattr(env.unwrapped.data, k).copy() for k in ("qpos", "qvel")}
        probes = load_probes(DEV)
        texts = list(dict.fromkeys(captions(probes, a.dev_horizon)))
        lookup = dict(zip(texts, vectors.batch(texts, device)))
        self.tasks = []
        for probe, pair in probes.items():
            for variant, (prompt, required) in pair.items():
                events = events_for_prompt(prompt, a.dev_horizon)
                text, inputs = prompt_inputs(prompt, events, proprio(obs), lookup)
                req = SimpleNamespace(prompt=prompt, horizon=a.dev_horizon, initial=initial)
                self.tasks.append((probe, variant, required, req, text, inputs))

    @torch.inference_mode()
    def evaluate(self, planner):
        rows = []
        for probe, variant, required, req, text, inputs in self.tasks:
            for seed in self.seeds:
                sample = generate(self.motion, self.codec, text, inputs, req.horizon, planner=planner,
                                  seed=seed, plan_seed=seed+1, cfg=self.cfg, steps=self.steps, plan_steps=self.plan_steps)
                scores, _, _ = self.measure_prompt(req, required, sample, "dev")
                rows.append(dict(probe=probe, variant=variant, required=required, seed=seed, scores=scores))
        return selection(rows), rows
