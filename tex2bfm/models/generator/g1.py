"""G1: paired phase, CFG and plan-selection experiments with frozen LLM2Vec G."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import re

import numpy as np
import torch
from tqdm import tqdm

from tex2bfm.evaluation.compare import write_json
from tex2bfm.evaluation.probes import load_probes
from tex2bfm.models.latent_diffusion.data import codec_hashes
from tex2bfm.physics.controller import BODY_NAMES
from .g1_report import write_g1_report
from .inference import events_for_prompt, generate, prompt_inputs, sample_plan
from .metrics import plan_events, prompt_scores
from .validate import (SCRIPTS, SEEDS, TRANSFER, PromptAudit, add_model_options,
                       open_session, run_config)

CFG_GRID = ((1., 1.), (1.5, 1.), (2., 1.), (3., 1.),
            (1., 1.5), (1., 2.), (1.5, 1.5), (2., 2.))
EXPERIMENTS = ("phases", "cfg", "candidates")


def split_original(prompt):
    """Verbatim clauses in chronological order for the unresolved transfer templates."""
    for pattern, reverse in ((r"After (.+?), (.+)", False), (r"Before (.+?), (.+)", True),
                             (r"First (.+?)\. Next (.+)", False)):
        match = re.fullmatch(pattern, prompt)
        if match:
            a, b = match.groups()
            return [b, a] if reverse else [a, b]
    raise ValueError(f"No verbatim split for {prompt!r}")


def phase_inputs(session, request, manual):
    """Keep global text and starting state bit-identical across all interventions."""
    _, auto = request.conditions["llm2vec"]
    conditions = {"auto": (auto, request.events)}
    if not manual:
        return conditions
    local = {"known": manual}
    if len(request.events) == 1:
        # The same sentence twice isolates the timeline from the two changes in local text.
        local.update(timing=[request.prompt] * 2, split=split_original(request.prompt))
    texts = list(dict.fromkeys(t for pair in local.values() for t in pair if t != request.prompt))
    values = session.llm(texts)["vtxt"].to(device=session.device, dtype=torch.bfloat16).float()
    vectors = dict(zip(texts, values))
    vectors[request.prompt] = request.conditions["llm2vec"][0][0]
    for name, pair in local.items():
        spec = {"phases": [dict(text=t, weight=1.) for t in pair]}
        events = events_for_prompt(request.prompt, request.horizon, spec)
        _, inputs = prompt_inputs(request.prompt, events, auto["start"][0], vectors)
        conditions[name] = (inputs, events)
    return conditions


def candidate_seed(seed, index):
    # Index zero must match the historical pipeline. Adjacent transfer seeds must not share pools.
    return (seed + 1 + index * 0x9E3779B9) % 2**32


def score_candidates(plans, seeds, request, required, initial_wrists, fps):
    """Privileged diagnostic only. Rank P without using M, the simulator or generated outcomes."""
    candidates = []
    for i, (plan, seed) in enumerate(zip(plans, seeds, strict=True)):
        events, yaw = plan_events(plan, request.horizon, fps, initial_wrists)
        scores = prompt_scores(request.prompt, required, events, yaw, True, fps)
        count = sum(events[k] is not None for k in required)
        candidates.append(dict(index=i, plan_seed=seed, n_actions=count, events=events, **scores))

    def rank(row):
        return (row["success"], not row["opposite"], -row.get("angle_error_deg", 0.),
                row["n_actions"], not row.get("false_turn", False))

    # Stable ties favor the first plan, including the baseline if equally good.
    winner = max(candidates, key=rank)["index"]
    arrays = np.stack(plans).astype(np.float64)
    left, right = np.triu_indices(len(plans), k=1)
    diff = arrays[left] - arrays[right]
    hits = sum(r["success"] for r in candidates)
    stats = dict(candidate_success=hits / len(plans), any_success=bool(hits), selected_index=winner,
                 diversity_xy_m=float(np.sqrt((diff[:, :, :2] ** 2).sum(-1).mean())),
                 diversity_yaw_deg=float(np.rad2deg(np.sqrt((diff[:, :, 2] ** 2).mean()))),
                 diversity_wrist_m=float(np.sqrt((diff[:, :, 7:13].reshape(-1, 3) ** 2).sum(-1).mean())))
    return winner, candidates, stats


class G1Audit(PromptAudit):
    def trials(self, suite, probe, pair, manual, seeds):
        for variant, (prompt, required) in pair.items():
            request = self.session.prepare(prompt, self.args.horizon)
            conditions = phase_inputs(self.session, request, manual[variant] if manual else None)
            with tqdm(seeds, desc=f"{probe} · {variant}", leave=False, unit="seed") as progress:
                for seed in progress:
                    common = dict(suite=suite, encoder="llm2vec", probe=probe, variant=variant, seed=seed,
                                  prompt=prompt, required=required)
                    yield from self.paired_trials(request, conditions, common)

    def paired_trials(self, request, conditions, common):
        motion, planner = self.session.models["llm2vec"]
        text, _ = request.conditions["llm2vec"]
        seed = common["seed"]
        tag = f"{common['variant']}_{seed}"
        plans = {}

        def draw(source="auto", cfg=1., index=0):
            key = source, cfg, index
            if key not in plans:
                plans[key] = sample_plan(planner, text, conditions[source][0], request.horizon,
                                         seed=candidate_seed(seed, index), steps=self.args.plan_steps, cfg=cfg)
            return plans[key]

        def run(mode, p="auto", m="auto", p_cfg=1., m_cfg=1., index=0):
            plan = draw(p, p_cfg, index)
            sample = generate(motion, self.codec, text, conditions[m][0], request.horizon, plan=plan,
                              seed=seed, steps=self.args.inference_steps, cfg=m_cfg)
            scores, planned, observed = self.measure_prompt(request, common["required"], sample, f"{tag}_{mode}")
            return dict(**common, mode=mode, p_cfg=p_cfg, m_cfg=m_cfg, p_source=p, m_source=m,
                        plan_seed=candidate_seed(seed, index), p_events=conditions[p][1], m_events=conditions[m][1],
                        planned=planned, observed=observed, scores=scores)

        yield run("pipeline")
        for source in conditions:
            if source != "auto":
                yield run(source + "_P", p=source)
                yield run(source + "_M", m=source)
                yield run(source + "_PM", p=source, m=source)
        if "cfg" in self.args.experiments:
            for p_cfg, m_cfg in CFG_GRID[1:]:
                yield run(f"cfg_{p_cfg:g}_{m_cfg:g}", p_cfg=p_cfg, m_cfg=m_cfg)
        if "candidates" in self.args.experiments:
            indices = range(self.args.candidates)
            pool = [draw(index=i).cpu().numpy() for i in indices]
            seeds = [candidate_seed(seed, i) for i in indices]
            # Use only the shared starting pose. The last rollout left the env at its final frame.
            xyz = self.rollout.features(request.initial["qpos"][None])[0][0]
            wrists = [xyz[BODY_NAMES.index(name), 2] - xyz[BODY_NAMES.index("Head"), 2]
                      for name in ("L_Wrist", "R_Wrist")]
            index, candidates, stats = score_candidates(pool, seeds, request, common["required"], wrists, self.fps)
            self.store(tag, candidate_plans=np.stack(pool))
            row = run("oracle_k", index=index)
            if row["scores"]["p_success"] != stats["any_success"]:
                raise RuntimeError("Plan scoring differs between candidate pool and execution")
            row["candidates"] = candidates
            row["scores"].update(stats)
            yield row

    def evaluate(self):
        manual = json.loads((SCRIPTS / "b_temporal_transfer_phases.json").read_text())
        for suite, name, seeds in (("plain", "b_quality_probes", SEEDS),
                                   ("transfer", "b_temporal_transfer_prompts", TRANSFER)):
            probes = load_probes(SCRIPTS / f"{name}.json")
            for probe, pair in tqdm(probes.items(), desc=f"G1 · {suite}"):
                labels = manual.get(probe) if "phases" in self.args.experiments else None
                if not labels and self.args.experiments == ["phases"]:
                    continue
                self.case(f"{suite}_{probe}", self.trials, suite, probe, pair, labels, seeds[:self.args.seeds])
            if self.rows:
                write_g1_report(self.out, self.rows)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_model_options(p)
    p.add_argument("--output-root", type=Path, default=Path("reports/generator_g1"))
    p.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    p.add_argument("--candidates", type=int, default=8, help="Number of plans per pool including the baseline")
    p.set_defaults(flow_cross=None, suites=["prompts"], qwen_model=None, qwen_device=None)
    a = p.parse_args(argv)
    if min(a.inference_steps, a.plan_steps) < 1 or a.horizon < 2 or a.candidates < 2:
        p.error("Use positive Euler steps, at least two transitions and at least two candidates")
    if len(set(a.experiments)) != len(a.experiments):
        p.error("Select distinct experiments")
    return a


def main(argv=None):
    a = parse_args(argv)
    checkpoints = {"llm2vec": tuple(a.weights / "llm2vec" / kind / "best.pt" for kind in ("motion", "plan"))}
    hashes = codec_hashes(a.fb_source, a.vae_checkpoint, a.vae_config)
    config = run_config(a, checkpoints, hashes)
    config.update(experiment="G1", cfg=[list(pair) for pair in CFG_GRID] if "cfg" in a.experiments else [[1., 1.]],
                  seeds=dict(plain=SEEDS[:a.seeds], transfer=TRANSFER[:a.seeds]))
    print(f"G1 · {', '.join(a.experiments)} · {a.output_root}", flush=True)
    session = open_session(a, checkpoints, config)
    with closing(session.env), torch.inference_mode():
        if a.horizon > session.max_horizon:
            raise ValueError(f"--horizon exceeds {session.max_horizon}")
        write_json(a.output_root / "checkpoints.json", session.steps)
        G1Audit(a, session).evaluate()
    print(a.output_root / "report.md", flush=True)


if __name__ == "__main__":
    main()
