"""Paired validation of both G pipelines. Run with python -m tex2bfm.models.generator.validate."""
import argparse
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import re
import time
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from tex2bfm.artifacts import file_sha256
from tex2bfm.data.shards import LazyMotionShardDataset
from tex2bfm.evaluation.compare import signed_heading, write_json
from tex2bfm.evaluation.dataset_quality import motion_scores, rmse
from tex2bfm.evaluation.probes import load_probes, motion_metrics, reference_event_scores
from tex2bfm.models.latent_diffusion.data import codec_hashes, make_collator
from tex2bfm.models.latent_diffusion.inference import generate as generate_cross
from tex2bfm.models.latent_diffusion.phases import phase_captions
from tex2bfm.models.latent_flow_cross_attention.inference import load_model as load_cross
from tex2bfm.models.rollout_surrogate.data import ReferenceCollator
from tex2bfm.physics.controller import execute_contexts
from tex2bfm.physics.rollout import RolloutEvaluator
from .data import Geometry, path_targets
from .inference import generate
from .metrics import plan_errors, plan_events, prompt_scores, rotated_plan
from .validation import ValidationSession
from .validation_report import write_report


SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
SEEDS = [12345, 23456, 34567, 46021, 46022, 46023]
TRANSFER = [81451, 81452, 81453, 81454, 81455, 81456]
ENCODERS = ("llm2vec", "llm2vec_qwen")


def select_val(dataset, selection, horizon, benchmark):
    """Preserve historical ids and random seeds. Never replace missing benchmark records."""
    records = dataset.records
    indices = {r.record_id: i for i, r in enumerate(records) if 0 < r.z_length <= horizon}
    if selection == "benchmark":
        with benchmark.open(encoding="utf-8") as f:
            cases = list(csv.DictReader(f))
        if len(cases) != 200 or len(set(c["record_id"] for c in cases)) != 200:
            raise ValueError("Expected 200 distinct validation IDs")
        for c in cases:
            key = c["record_id"]
            if key not in indices:
                raise ValueError(f"{key} missing from eligible val records. Check the manifest and horizon.")
            r = records[indices[key]]
            if int(c["horizon"]) != r.z_length or hashlib.sha256(r.text.encode()).hexdigest() != c["text_sha256"]:
                raise ValueError(f"Benchmark mismatch for {key}")
            yield indices[key], int(c["seed"]), c["take_name"], float(c["flow_cross_b_loss"])
        return
    if not indices:
        raise ValueError("No complete validation clips within the common model horizon")
    order = np.random.default_rng(42).permutation(sorted(indices))
    n = len(order) if selection == "all" else int(selection)
    if not 1 <= n <= len(order):
        raise ValueError(f"Choose between 1 and {len(order)} clips")
    for key in order[:n]:
        i = indices[key]
        take = re.split("_(?:blend|event)_", records[i].name)[0].split("__")[0]
        seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        yield i, seed, take, None


def prefixed(prefix, scores):
    return {prefix + k: v for k, v in scores.items()}


def known_phases(phases, horizon):
    return dict(duration=horizon / 30, phases=[dict(start=a / 30, end=b / 30, text=t) for a, b, t in phases])


class PromptAudit:
    def __init__(self, args, session):
        self.args = args
        self.session = session
        self.codec = session.codec
        self.fps = session.fps
        self.geom = Geometry()
        self.rollout = RolloutEvaluator(session.env, self.codec.fb, session.device, self.fps)
        self.out = args.output_root
        self.rows = []

    def case(self, key, run, *args):
        path = self.out / "cases" / f"{key}.json"
        if path.is_file() and (not self.args.save_traces or (self.out / "traces" / f"{key}.npz").is_file()):
            self.rows.extend(json.loads(path.read_text()))
            return
        self.arrays = {}
        start = time.monotonic()
        rows = list(run(*args))
        if self.args.save_traces:
            np.savez_compressed(self.out / "traces" / f"{key}.npz", **self.arrays)
        for row in rows:
            row.update(case=key, case_seconds=round(time.monotonic() - start, 3))
        tmp = path.with_suffix(".tmp")
        write_json(tmp, rows)
        tmp.replace(path)
        self.rows.extend(rows)

    def store(self, name, **arrays):
        if self.args.save_traces:
            self.arrays.update({f"{name}_{key}": value for key, value in arrays.items()})

    def physical(self, trace):
        heading = signed_heading(trace["qpos"][:, self.rollout.root_rotation])
        if len(heading) < 2:
            return {}, {}, heading
        metrics, events = motion_metrics(self.rollout, self.geom.extractor, trace, heading)
        metrics["low_pelvis_fraction"] = float(np.mean(trace["qpos"][1:, 2] < .45))
        return metrics, events, heading

    def measure_prompt(self, req, required, sample, tag):
        prompt = req.prompt
        trace, status = execute_contexts(self.session.env, self.codec.fb, sample["z"], req.initial,
                                         self.session.device, self.session.env_seed, stop_on_invalid=True)
        actual, events, heading = self.physical(trace)
        if not events:
            events = dict.fromkeys(required)
        scores = dict(status, **actual, coverage=status["steps_executed"] / req.horizon)
        scores.update(prompt_scores(prompt, required, events, heading, status["completed"], self.fps))
        check_course = any(t.startswith("walk_") for t in required) and not any(
            t.startswith("turn_") for t in required)
        scores["course_error"] = bool(check_course and np.abs(heading).max() >= 30)
        planned = {}
        if "plan" in sample:
            xyz = trace["body_positions"][0, self.geom.ids, 2]
            planned, angles = plan_events(sample["plan"], req.horizon, self.fps, xyz[1:3] - xyz[0])
            ps = prompt_scores(prompt, required, planned, angles, True, self.fps)
            scores.update(prefixed("p_", ps))
            scores["p_course_error"] = bool(check_course and np.abs(angles).max() >= 30)
            scores["lost_after_plan"] = bool(ps["success"] and not scores["success"])
            if status["completed"]:
                actual_p = self.geom(trace, path_targets(trace["qpos"]))
                scores.update(prefixed("follow_", plan_errors(actual_p, sample["plan"])))
        self.store(tag, **sample, qpos=trace["qpos"], qvel=trace["qvel"])
        return scores, planned, events


class Audit(PromptAudit):
    def __init__(self, args, session, collator, hashes):
        super().__init__(args, session)
        self.ref = collator
        self.cross = None
        if args.flow_cross:
            self.cross, meta = load_cross(args.flow_cross, session.device)
            if (meta["codec_hashes"] != hashes or meta.get("space", "m") != "m"
                    or self.cross.config.max_steps < session.max_horizon
                    or meta["schema"] != session.schema
                    or meta["text"]["sources"] != session.text_sources
                    or meta["qwen_model"] != session.qwen_source):
                raise ValueError("Flow Cross requires the same codec, schema, text sources and horizon as G")
            session.steps["flow_cross_b"] = dict(motion=meta["step"])
        self.collate = make_collator(self.codec, next(iter(session.models.values()))[0].config,
                                     collator.builder.schema)

    def samples(self, request, seed, mode, plan=None):
        for encoder, (motion, planner) in self.session.models.items():
            text, inputs = request.conditions[encoder]
            use_planner = mode not in ("no_plan", "oracle", "swap")
            external = plan[encoder] if mode == "swap" else plan
            sample = generate(motion, self.codec, text, inputs, request.horizon,
                              planner=planner if use_planner else None, plan=external,
                              seed=seed, plan_seed=(seed + 1) % 2**32, steps=self.args.inference_steps,
                              plan_steps=self.args.plan_steps, temporal_mix=request.mix)
            yield encoder, sample
        if self.cross is not None and mode == "pipeline":
            text, inputs = request.conditions["llm2vec_qwen"]
            yield "flow_cross_b", generate_cross(
                self.cross, self.codec, text, request.horizon, seed=seed, steps=self.args.inference_steps,
                guidance=1., text_tokens=inputs["ctxt_qwen"], text_mask=inputs["ctxt_mask"])

    def bones(self, dataset, index, seed, take, historical, phases):
        record = dataset[index]
        horizon = record["z_length"]
        if len(record["qpos"]) != horizon + 1:
            raise ValueError(f"Incomplete motion {record['record_id']}")
        target = self.rollout.reference(record, horizon)
        target_p = self.geom(record, path_targets(record["qpos"]))
        target_r = self.ref.encode(record["qpos"], record["qvel"])
        gt = self.codec.prepare(self.collate([record]))
        target_z = gt["z"][0, :horizon].cpu().numpy()
        target_m = gt["latent"][0].cpu().numpy()
        reconstructed = self.codec.decode(gt["latent"], [horizon])[0].cpu().numpy()
        gt_metrics, gt_events, gt_heading = self.physical(record)
        gt_events = {k: v for k, v in gt_events.items() if v is not None}
        self.store("gt", qpos=record["qpos"], qvel=record["qvel"], plan=target_p, m=target_m, z=target_z)
        request = self.session.prepare(record["text"], horizon, clip=record)
        common = dict(suite="bones", record_id=record["record_id"], group=record["group"], take=take,
                      horizon=horizon, seed=seed, prompt=record["text"], multi=len(phases) > 1,
                      historical_loss=historical)

        def variants():
            yield "control", "gt_z", {"z": target_z}, []
            yield "control", "vae", {"z": reconstructed}, []
            predicted = {}
            for mode in ("no_plan", "oracle", "pipeline"):
                for enc, sample in self.samples(request, seed, mode, target_p if mode == "oracle" else None):
                    if mode == "pipeline" and "plan" in sample:
                        predicted[enc] = sample["plan"]
                    yield enc, mode, sample, request.events
            if len(predicted) == 2:
                a, b = ENCODERS
                for enc, sample in self.samples(request, seed, "swap", {a: predicted[b], b: predicted[a]}):
                    yield enc, "swap", sample, request.events
            if len(phases) > 1:
                spec = known_phases(phases, horizon)
                for mode in ("known_phases", "known_mix"):
                    req = self.session.prepare(record["text"], horizon, clip=record, mix=mode == "known_mix",
                                               specification=spec)
                    for enc, sample in self.samples(req, seed, mode):
                        yield enc, mode, sample, req.events

        for enc, mode, sample, events in variants():
            scores, trace = self.rollout.execute_contexts(sample["z"], target, self.session.env_seed)
            r = self.ref.encode(trace["qpos"], trace["qvel"])
            scores.update(motion_scores(sample["z"], target_z, r, target_r, self.ref.builder.schema))
            if "m" in sample:
                scores.update(m_rmse=rmse(sample["m"] - target_m))
            if "plan" in sample and mode not in ("oracle", "swap"):
                scores.update(prefixed("p_", plan_errors(sample["plan"], target_p)))
            actual, observed, heading = self.physical(trace)
            scores.update(actual)
            if scores["completed"]:
                actual_p = self.geom(trace, path_targets(trace["qpos"]))
                scores.update(end_yaw_deg=float(abs(heading[-1] - gt_heading[-1])),
                              path_error_m=abs(actual["path_m"] - gt_metrics["path_m"]))
                scores.update(prefixed("exec_", plan_errors(actual_p, target_p)))
                if "plan" in sample:
                    scores.update(prefixed("follow_", plan_errors(actual_p, sample["plan"])))
                scores.update(reference_event_scores(gt_events, observed, True))
            self.store(f"{enc}_{mode}", **sample, qpos=trace["qpos"], qvel=trace["qvel"])
            yield dict(common, encoder=enc, mode=mode, scores=scores, events=events, observed=observed,
                       reference_events=gt_events)

    def prompts(self, suite, probe, pair, manual, seeds):
        for variant, (prompt, required) in pair.items():
            requests = {"pipeline": self.session.prepare(prompt, self.args.horizon)}
            requests["no_plan"] = requests["pipeline"]
            if len(requests["pipeline"].events) > 1:
                requests["mix"] = self.session.prepare(prompt, self.args.horizon, mix=True)
            if manual:
                spec = {"phases": [dict(text=t, weight=1.) for t in manual[variant]]}
                for mode in ("known_phases", "known_mix"):
                    requests[mode] = self.session.prepare(prompt, self.args.horizon, mix=mode == "known_mix",
                                                          specification=spec)
            for seed in seeds:
                for mode, req in requests.items():
                    for enc, sample in self.samples(req, seed, mode):
                        tag = f"{variant}_{seed}_{enc}_{mode}"
                        scores, planned, events = self.measure_prompt(req, required, sample, tag)
                        yield dict(suite=suite, probe=probe, variant=variant, seed=seed, encoder=enc, mode=mode,
                                   prompt=prompt, events=req.events, required=required, observed=events,
                                   planned=planned, scores=scores)

    def control(self, seed):
        prompt = "A person turns in place."
        req = self.session.prepare(prompt, self.args.horizon)
        for enc, (motion, planner) in self.session.models.items():
            text, inputs = req.conditions[enc]
            device = self.session.device
            p = planner.sample(text, torch.tensor([req.horizon], device=device), inputs=inputs,
                               generator=torch.Generator(device=device).manual_seed((seed + 1) % 2**32),
                               steps=self.args.plan_steps).latent[0].cpu().numpy()
            p[:, -4:] = p[:, -4:].clip(0, 1)
            for angle in (-180, -90, 0, 90, 180):
                sample = generate(motion, self.codec, text, inputs, req.horizon, seed=seed,
                                  steps=self.args.inference_steps, plan=rotated_plan(p, req.horizon, angle))
                trace, status = execute_contexts(self.session.env, self.codec.fb, sample["z"], req.initial,
                                                 device, self.session.env_seed, stop_on_invalid=True)
                heading = signed_heading(trace["qpos"][:, self.rollout.root_rotation])
                end = float(heading[-round(.5 * self.fps):].mean())
                if angle == -180:
                    first_z = sample["z"]
                self.store(f"{enc}_{angle}", **sample, qpos=trace["qpos"], qvel=trace["qvel"])
                scores = dict(status, heading_deg=end, z_change=rmse(sample["z"] - first_z),
                              root_head_deg=float(np.rad2deg(sample["root_xy_yaw"][-1, 2])),
                              angle_error_deg=abs(end-angle) if status["completed"] else None)
                yield dict(suite="control", encoder=enc, mode="yaw", seed=seed, prompt=prompt,
                           target_deg=angle, scores=scores)

    def evaluate(self, dataset, cases):
        if "prompts" in self.args.suites:
            manual = json.loads((SCRIPTS / "b_temporal_transfer_phases.json").read_text())
            for suite, name, seeds in (("plain", "b_quality_probes", SEEDS),
                                       ("transfer", "b_temporal_transfer_prompts", TRANSFER)):
                probes = load_probes(SCRIPTS / f"{name}.json")
                for probe, pair in tqdm(probes.items(), desc=suite):
                    self.case(f"{suite}_{probe}", self.prompts, suite, probe, pair, manual.get(probe),
                              seeds[:self.args.seeds])
        if "control" in self.args.suites:
            for seed in tqdm(SEEDS[:self.args.seeds], desc="Yaw intervention"):
                self.case(f"yaw_{seed}", self.control, seed)
        if cases:
            if self.rows:
                # The free-prompt report is usable while a long Bones pass is still running.
                write_report(self.out, self.rows)
            # Resolve labels only for the separate known-phase diagnostics.
            subset = SimpleNamespace(records=[dataset.records[i] for i, *_ in cases])
            labels = phase_captions(self.args.manifest, SimpleNamespace(records=[]), subset)
            for i, seed, take, historical in tqdm(cases, desc="Bones val"):
                key = dataset.records[i].record_id
                self.case(f"bones_{i}", self.bones, dataset, i, seed, take, historical, labels.get(key, ()))
        write_report(self.out, self.rows)


def add_model_options(p):
    p.add_argument("--weights", type=Path, default=Path("runs/generator"))
    p.add_argument("--vae-checkpoint", type=Path, default=Path("runs/vae_bones_m1/best.pt"))
    p.add_argument("--vae-config", type=Path, default=Path("runs/vae_bones_m1/vae_model_config.json"))
    p.add_argument("--fb-source", type=Path, required=True)
    p.add_argument("--seeds", type=int, choices=range(1, 7), default=6, help="Number of prompt/control seeds")
    p.add_argument("--horizon", type=int, default=120, help="Free prompt transitions")
    p.add_argument("--inference-steps", type=int, default=50)
    p.add_argument("--plan-steps", type=int, default=20)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--llm-device")
    p.add_argument("--llm-base")
    p.add_argument("--llm-adapter")
    p.add_argument("--save-traces", action="store_true", help="Write compressed P, M, Z, qpos and qvel archives")
    p.add_argument("--resume", action="store_true", help="Reuse complete cases after checking the run fingerprint")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_model_options(p)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--flow-cross", type=Path, help="Optional original Flow Cross B baseline")
    p.add_argument("--encoders", choices=ENCODERS, nargs="+", default=list(ENCODERS))
    p.add_argument("--plan-checkpoint", type=Path, help="Override the planner for a single encoder, e.g. G2")
    p.add_argument("--suites", choices=("bones", "prompts", "control"), nargs="+",
                   default=["bones", "prompts", "control"])
    p.add_argument("--clips", default="benchmark", help="benchmark (historical 200), all or a positive integer")
    p.add_argument("--qwen-device")
    p.add_argument("--qwen-model")
    a = p.parse_args(argv)
    if "bones" in a.suites and not a.manifest:
        p.error("--manifest is required for Bones")
    if len(set(a.encoders)) != len(a.encoders) or (a.flow_cross and "llm2vec_qwen" not in a.encoders):
        p.error("Use distinct encoders and include llm2vec_qwen for Flow Cross")
    if a.plan_checkpoint and len(a.encoders) != 1:
        p.error("--plan-checkpoint needs exactly one --encoders value")
    if a.clips not in ("benchmark", "all") and not (a.clips.isdecimal() and int(a.clips) > 0):
        p.error("Invalid --clips")
    if min(a.inference_steps, a.plan_steps) < 1 or a.horizon < 2:
        p.error("Positive Euler steps and at least two transitions required")
    return a


def run_config(a, checkpoints, hashes):
    paths = [path for pair in checkpoints.values() for path in pair]
    if a.flow_cross:
        paths.append(a.flow_cross)
    if "bones" in a.suites:
        paths.append(a.manifest)
        if a.clips == "benchmark":
            paths.append(SCRIPTS / "g_bones_val.csv")
    if "prompts" in a.suites:
        paths += [SCRIPTS / name for name in ("b_quality_probes.json", "b_temporal_transfer_prompts.json",
                                              "b_temporal_transfer_phases.json")]
    files = {str(path.resolve()): file_sha256(path) for path in paths}
    return dict(version=1, files=files, codec_hashes=hashes, cfg=1, env_seed=42,
                options={k: str(v.resolve()) if isinstance(v, Path) else v
                         for k, v in vars(a).items() if k != "resume" and not (k == "plan_checkpoint" and v is None)})


def open_session(a, checkpoints, config):
    out = a.output_root
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run_config.json"
    if any(out.iterdir()):
        if not a.resume or not path.is_file() or json.loads(path.read_text()) != config:
            raise ValueError("Choose an empty output directory or use --resume with identical inputs and weights")
    else:
        write_json(path, config)
    (out / "cases").mkdir(exist_ok=True)
    if a.save_traces:
        (out / "traces").mkdir(exist_ok=True)
    session = ValidationSession(checkpoints, a.fb_source, a.vae_checkpoint, a.vae_config, device=a.device,
                                llm_device=a.llm_device or a.device, qwen_device=a.qwen_device or a.device,
                                llm_base=a.llm_base, llm_adapter=a.llm_adapter, qwen_model=a.qwen_model)
    return session


def main(argv=None):
    a = parse_args(argv)
    out = a.output_root
    checkpoints = {enc: (a.weights / enc / "motion/best.pt", a.plan_checkpoint or a.weights / enc / "plan/best.pt")
                   for enc in a.encoders}
    hashes = codec_hashes(a.fb_source, a.vae_checkpoint, a.vae_config)
    config = run_config(a, checkpoints, hashes)
    session = open_session(a, checkpoints, config)
    with closing(session.env), closing(ReferenceCollator(session.fps)) as ref, torch.inference_mode():
        if a.horizon > session.max_horizon and set(a.suites) - {"bones"}:
            raise ValueError(f"--horizon exceeds {session.max_horizon}")
        audit = Audit(a, session, ref, hashes)
        write_json(out / "checkpoints.json", session.steps)
        if "bones" in a.suites:
            with closing(LazyMotionShardDataset(a.manifest, "val", include_motion_embedding=False,
                                               include_text_features=False,
                                               optional_state_fields=("observation", "qpos", "qvel"))) as dataset:
                cases = list(select_val(dataset, a.clips, session.max_horizon, SCRIPTS / "g_bones_val.csv"))
                for shard in sorted({dataset.records[i].shard for i, *_ in cases}):
                    if not (dataset.cache_dir / shard).is_file():
                        raise FileNotFoundError(dataset.cache_dir / shard)
                audit.evaluate(dataset, cases)
        else:
            audit.evaluate(None, [])
    print(out / "report.md")


if __name__ == "__main__":
    main()
