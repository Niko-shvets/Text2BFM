"""Compare frozen G2 planners and original G on the paired G1 prompt suites."""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path

import torch
from tqdm import tqdm

from tex2bfm.artifacts import file_sha256
from tex2bfm.evaluation.probes import load_probes
from tex2bfm.models.latent_diffusion.data import codec_hashes
from .checkpoint import load_model
from .g2_eval import selection
from .inference import generate
from .validate import (SCRIPTS, SEEDS, TRANSFER, PromptAudit, add_model_options,
                       open_session, run_config, write_json)
from .validation_report import aggregate, family, group_by, paired_delta, save_csv, table


def summarize(rows):
    summaries, changes = [], []
    for suite, block in group_by(rows, lambda r: r["suite"]).items():
        for cfg, trials in group_by(block, lambda r: r["cfg"]).items():
            methods = group_by(trials, lambda r: r["mode"])
            for mode, group in methods.items():
                for subset, cases in {"all": group, **group_by(group, family)}.items():
                    summaries.append(dict(suite=suite, cfg=cfg, mode=mode, subset=subset,
                                          **(aggregate(cases) | selection(cases))))
                if mode == "g1":
                    continue
                refs = ["g1"]
                parent = {"a": "control", "b": "a", "c": "b"}.get(mode)
                if parent in methods:
                    refs.append(parent)
                for ref in refs:
                    def index(data):
                        return {(r["probe"], r["variant"], r["seed"]): r for r in data}
                    left, right = index(group), index(methods[ref])
                    if left.keys() != right.keys() or len(left) != len(group):
                        raise ValueError("Incomplete G2 comparison")
                    for metric in ("p_success", "success", "success_course"):
                        diff = [(family(r), int(r["scores"][metric]) - int(right[k]["scores"][metric]))
                                for k, r in left.items()]
                        changes.append(dict(suite=suite, cfg=cfg, a=mode, b=ref, metric=metric,
                                            **paired_delta(diff, macro=True)))
    return summaries, changes


def write_report(out, rows):
    summaries, changes = summarize(rows)
    with (out / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    save_csv(out / "summary.csv", summaries)
    save_csv(out / "paired.csv", changes)
    save_csv(out / "trials.csv", [{**{k: v for k, v in r.items() if not isinstance(v, (list, dict))},
                                  **r["scores"]} for r in rows])
    lines = ["# G2 · Сравнение планировщиков LLM2Vec",
             "g1 использует исходный планировщик. Для каждого CFG зафиксированы Motion, VAE, "
             "контроллер, старт и seed. По курсу дополнительно исключены отклонения таза от 30° "
             "в запросах с ходьбой без поворота. Доли от 0 до 1. Строгая пара требует обеих команд.",
             "Шаги и хеши весов сохранены в checkpoints.json и run_config.json. "
             "Результаты по семействам находятся в summary.csv."]
    for suite, group in group_by(summaries, lambda r: r["suite"]).items():
        lines.extend([f"## {suite}",
                      table([r for r in group if r["subset"] == "all"],
                            [("cfg", "CFG"), ("mode", "P"), ("n", "N"), ("p_success", "Успех P"),
                             ("success", "Итог"), ("macro", "Macro"), ("success_course", "С курсом"),
                             ("strict", "Строгих"), ("prompt_strict_course", "Строгих с курсом"),
                             ("pairs", "Пар"), ("angle_error_deg", "MAE угла"), ("slip", "Скольжение"),
                             ("completed", "Завершено")])])
    lines.extend(["## Парные изменения A − B",
                  "Равные веса семейств, 2 000 повторных выборок семейств. Интервалы при малом числе "
                  "семейств ориентировочные. Парные изменения успеха P приведены в paired.csv.",
                  table([r for r in changes if r["metric"] != "p_success"],
                        [("suite", "Набор"), ("cfg", "CFG"), ("a", "A"), ("b", "B"),
                         ("metric", "Метрика"), ("delta", "Δ"), ("lo", "2,5%"), ("hi", "97,5%")])])
    (out / "report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


class Comparison(PromptAudit):
    def trials(self, suite, probe, pair, seeds, planners):
        motion = self.session.models["llm2vec"][0]
        for variant, (text, required) in pair.items():
            request = self.session.prepare(text, self.args.horizon)
            caption, inputs = request.conditions["llm2vec"]
            for seed in tqdm(seeds, desc=f"{probe} · {variant}", leave=False):
                for cfg in self.args.cfg:
                    for mode, planner in planners.items():
                        sample = generate(motion, self.codec, caption, inputs, request.horizon, planner=planner,
                                          seed=seed, plan_seed=seed+1, steps=self.args.inference_steps,
                                          plan_steps=self.args.plan_steps, cfg=cfg)
                        tag = f"{variant}_{seed}_{mode}_{cfg:g}"
                        scores, planned, observed = self.measure_prompt(request, required, sample, tag)
                        scores["success_course"] = scores["success"] and not scores["course_error"]
                        yield dict(mode=mode, cfg=cfg, suite=suite, probe=probe, variant=variant, seed=seed,
                                   prompt=text, required=required, planned=planned, observed=observed, scores=scores)

    def evaluate(self, planners):
        for suite, name, seeds in (("plain", "b_quality_probes", SEEDS),
                                   ("transfer", "b_temporal_transfer_prompts", TRANSFER)):
            probes = load_probes(SCRIPTS / f"{name}.json")
            for probe, pair in tqdm(probes.items(), desc=suite):
                self.case(f"{suite}_{probe}", self.trials, suite, probe, pair, seeds[:self.args.seeds], planners)
        write_report(self.out, self.rows)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_model_options(p)
    p.add_argument("--g2-root", type=Path, default=Path("runs/generator_g2"))
    p.add_argument("--output-root", type=Path, default=Path("reports/generator_g2"))
    p.add_argument("--variants", nargs="+", choices=("control", "a", "b", "c"), default=["a", "b", "c"])
    p.add_argument("--select", choices=("best_flow", "best_plan", "best_prompt", "last"), default="best_prompt")
    p.add_argument("--cfg", type=float, nargs="+", default=[1.5, 2.])
    p.set_defaults(flow_cross=None, suites=["prompts"], qwen_model=None, qwen_device=None)
    a = p.parse_args(argv)
    if (len(set(a.variants)) != len(a.variants) or len(set(a.cfg)) != len(a.cfg)
            or any(not math.isfinite(c) or c < 1 for c in a.cfg) or a.horizon < 2
            or min(a.plan_steps, a.inference_steps) < 1):
        p.error("Use distinct variants and CFG >= 1, positive steps and at least two transitions")
    return a


def main(argv=None):
    a = parse_args(argv)
    base = tuple(a.weights / "llm2vec" / stage / "best.pt" for stage in ("motion", "plan"))
    extra = {v: a.g2_root / v / f"{a.select}.pt" for v in a.variants}
    hashes = codec_hashes(a.fb_source, a.vae_checkpoint, a.vae_config)
    config = run_config(a, {"llm2vec": base}, hashes)
    config.update(experiment="G2", cfg=a.cfg)
    config["files"].update({str(path.resolve()): file_sha256(path) for path in extra.values()})
    session = open_session(a, {"llm2vec": base}, config)
    with closing(session.env), torch.inference_mode():
        if a.horizon > session.max_horizon:
            raise ValueError("Prompt exceeds original model horizon")
        planners = {"g1": session.models["llm2vec"][1]}
        for v, path in extra.items():
            planner, meta = load_model(path, session.device)
            if (planner.config.g2 != v or meta["schema"] != session.schema
                    or planner.config.max_steps < a.horizon or meta["text"]["sources"] != session.text_sources
                    or meta["g2"]["motion_sha256"] != config["files"][str(base[0].resolve())]
                    or meta["g2"]["frozen_codec"] != hashes):
                raise ValueError(f"{path} does not match the G2 variant, frozen motion or codec")
            planners[v] = planner
            session.steps[v] = dict(plan=meta["step"], selected=meta["best_metric"])
        write_json(a.output_root / "checkpoints.json", session.steps)
        Comparison(a, session).evaluate(planners)
    print(a.output_root / "report.md", flush=True)


if __name__ == "__main__":
    main()
