"""Matched comparisons for G1. Only compare trials sharing prompt, variant and seed."""
import json

from .validation_report import aggregate, family, group_by, paired_delta, save_csv, table


def trial_id(row):
    return row["suite"], row["probe"], row["variant"], row["seed"]


def cohorts(rows):
    """Use a separate baseline for each experiment and each eligible subset."""
    for suite, trials in group_by(rows, lambda r: r["suite"]).items():
        modes = group_by(trials, lambda r: r["mode"])
        base = modes["pipeline"]
        if len({trial_id(r) for r in base}) != len(base):
            raise ValueError("Duplicate baseline trial")
        for name, anchor, prefixes in (
            ("phases", "known_P", ("known_",)),
            ("unresolved", "split_P", ("known_", "timing_", "split_")),
            ("cfg", "cfg_1.5_1", ("cfg_",)),
            ("candidates", "oracle_k", ("oracle_k",)),
        ):
            if anchor not in modes:
                continue
            keys = {trial_id(r) for r in modes[anchor]}
            groups = {"pipeline": base, **{m: g for m, g in modes.items() if m.startswith(prefixes)}}
            selected = {}
            for mode, block in groups.items():
                matched = [r for r in block if trial_id(r) in keys]
                if len(matched) != len(keys) or {trial_id(r) for r in matched} != keys:
                    raise ValueError(f"Unpaired trials in {suite}/{name}/{mode}")
                selected[mode] = matched
            yield suite, name, selected


def comparisons(groups):
    pairs = [(m, "pipeline") for m in groups if m != "pipeline"]
    for source in ("known", "timing", "split"):
        joint = source + "_PM"
        if joint in groups:
            pairs.extend((joint, source + suffix) for suffix in ("_P", "_M"))
    if "timing_P" in groups:
        for suffix in ("_P", "_M", "_PM"):
            pairs.extend([("split" + suffix, "timing" + suffix), ("known" + suffix, "split" + suffix)])
    for a, b in pairs:
        reference = {trial_id(r): r["scores"] for r in groups[b]}
        for metric in ("p_success", "success"):
            diffs = [(family(r), int(r["scores"][metric]) - int(reference[trial_id(r)][metric]))
                     for r in groups[a]]
            yield dict(a=a, b=b, metric=metric, wins=sum(d > 0 for _, d in diffs),
                       losses=sum(d < 0 for _, d in diffs), **paired_delta(diffs, macro=True))


def write_g1_report(out, rows):
    config = json.loads((out / "run_config.json").read_text())
    opts = config["options"]
    steps = json.loads((out / "checkpoints.json").read_text())["llm2vec"]
    pending = "transfer" not in {r["suite"] for r in rows}
    lines = ["# G1 · LLM2Vec" + (" · промежуточный отчёт" if pending else ""),
             f"Чекпоинты P / M — {steps['plan']} / {steps['motion']}. "
             f"Шаги Эйлера — {opts['plan_steps']} / {opts['inference_steps']}. "
             f"Длина — {opts['horizon']} переходов. Seed на фразу — {opts['seeds']}. Строк — {len(rows)}.",
             "Доли от 0 до 1. P проверяется до M. Итог измерен в HumEnv. Строгая пара требует успеха "
             "обеих команд при одном seed. Потеря — доля неудач среди удачных P. "
             "У каждого раздела свой сопоставимый pipeline. Подмножества пересекаются.",
             "В paired.csv приведены A − B с равным весом семейств и 95% интервалы по семействам. "
             "При одном семействе интервал отсутствует. При малом числе семейств оценки неточны. "
             "В summary.csv доступны срезы по семействам, в trials.csv — отдельные испытания."]
    titles = dict(phases="G1.1 · Фазы по сетям", unresolved="G1.1 · Фразы без автоматической границы",
                  cfg="G1.2 · CFG планировщика и Motion", candidates="G1.3 · Выбор плана по разметке")
    notes = dict(
        phases="A = pipeline, B = known_P, C = known_M, D = known_PM. "
               "Ручные фазы с нормализованным текстом получают только указанные сети.",
        unresolved="timing повторяет исходный текст в двух равных интервалах, split использует исходные "
                   "части в хронологическом порядке, known упрощает их текст. Глобальный текст фиксирован.",
        cfg="Первый коэффициент относится к P, второй к M. pipeline соответствует 1 / 1.",
        candidates=f"Первый из {opts['candidates']} планов совпадает с pipeline. Выбор oracle_k видит "
                   "метки задания и только сгенерированные P. Это диагностика, недоступная в обычной генерации. "
                   "Разнообразие измерено попарно по всем узлам плана как RMS.")
    summaries, deltas = [], []
    for suite, exp, groups in cohorts(rows):
        results = []
        for mode, trials in groups.items():
            for subset, cases in {"all": trials, **group_by(trials, family)}.items():
                row = dict(suite=suite, experiment=exp, mode=mode, subset=subset,
                           p_cfg=cases[0]["p_cfg"], m_cfg=cases[0]["m_cfg"], **aggregate(cases))
                summaries.append(row)
                if subset == "all":
                    results.append(row)
        contrasts = list(comparisons(groups))
        deltas.extend(dict(suite=suite, experiment=exp, **r) for r in contrasts)
        lines.extend([f"## {titles[exp]} · {suite}", notes[exp],
                      table(results, [("mode", "Режим"), ("n", "N"), ("p_success", "P ↑"),
                                      ("success", "Итог ↑"), ("macro", "Macro ↑"), ("strict", "Строгих"),
                                      ("pairs", "Пар"), ("lost_given_success", "Потеря ↓"),
                                      ("completed", "Завершено"), ("low_foot_slip_rate", "Скольжение ↓"),
                                      ("body_accel_rms_mps2", "Ускорение RMS"), ("angle_error_deg", "MAE угла, °")])])
        if exp == "candidates":
            lines.append(table([r for r in summaries if r["suite"] == suite and r["mode"] == "oracle_k"],
                               [("subset", "Семейство"), ("candidate_success", "Успех всех P"),
                                ("any_success", "Хотя бы один P"), ("success", "Итог"),
                                ("diversity_xy_m", "XY, м"), ("diversity_yaw_deg", "Курс, °"),
                                ("diversity_wrist_m", "Кисти, м")]))
        lines.append(table([r for r in contrasts if r["metric"] == "success"],
                           [("a", "A"), ("b", "B"), ("wins", "Только A"), ("losses", "Только B"),
                            ("delta", "Δ Macro"), ("lo", "2,5%"), ("hi", "97,5%")]))
    with (out / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    save_csv(out / "summary.csv", summaries)
    save_csv(out / "paired.csv", deltas)
    save_csv(out / "trials.csv", [{**{k: v for k, v in r.items() if not isinstance(v, (list, dict))},
                                   **r["scores"]} for r in rows])
    save_csv(out / "candidates.csv", [dict(suite=r["suite"], probe=r["probe"], variant=r["variant"],
                                          seed=r["seed"], selected=c["index"] == r["scores"]["selected_index"],
                                          **{k: v for k, v in c.items() if k != "events"}, **c["events"])
                                      for r in rows for c in r.get("candidates", [])])
    (out / "report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
