"""Aggregate paired G trials without pooling prompts, privileged inputs and Bones."""
from collections import defaultdict
import csv
import json
from statistics import mean, median

import numpy as np


def group_by(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def family(row):
    name = row["probe"]
    if name.startswith("bones_"):
        return "bones_wording"
    if name.startswith("rephrase_"):
        return "rephrased_walk"
    if name.startswith("raise_"):
        return "gesture_turn" if "_turn_" in name else "gesture_walk"
    if name.startswith("turn_") and name != "turn_control":
        return "angle"
    return name


def aggregate(rows):
    values = defaultdict(list)
    for row in rows:
        for key, value in row["scores"].items():
            if value is not None:
                values[key].append(float(value))
    scores = {key: mean(x) for key, x in values.items()}
    if "success" in scores:
        pairs = group_by(rows, lambda r: (r["probe"], r["seed"]))
        complete = [p for p in pairs.values() if len(p) == 2]
        scores["pairs"] = len(complete)
        scores["strict"] = sum(all(r["scores"]["success"] for r in p) for p in complete)
        scores["macro"] = mean(mean(float(r["scores"]["success"]) for r in g)
                               for g in group_by(rows, family).values())
        planned = sum(values["p_success"])
        if planned:
            scores["lost_given_success"] = sum(values["lost_after_plan"]) / planned
    return dict(n=len(rows), **scores)


def paired_delta(deltas, *, macro=False):
    """Resample takes as clusters for Bones and whole prompt families for language."""
    if not deltas:
        raise ValueError("No matching cases")
    groups = group_by(deltas, lambda x: x[0])
    sums = np.array([sum(x[1] for x in g) for g in groups.values()], dtype=float)
    counts = np.array([len(g) for g in groups.values()])
    if macro:
        sums /= counts
        counts[:] = 1
    result = dict(n=len(deltas), clusters=len(groups), delta=float(sums.sum() / counts.sum()))
    if len(groups) > 1:
        rng = np.random.default_rng(42)
        samples = []
        for _ in range(40):
            ix = rng.integers(len(groups), size=(50, len(groups)))
            samples.extend(sums[ix].sum(1) / counts[ix].sum(1))
        lo, hi = np.quantile(samples, [.025, .975])
        result.update(lo=float(lo), hi=float(hi))
    return result


def contrasts(rows):
    suite = rows[0]["suite"]
    bones = suite == "bones"
    metric = "rollout_loss" if bones else "success"
    groups = group_by(rows, lambda r: (r["encoder"], r["mode"]))
    by_run = {}
    for key, group in groups.items():
        by_run[key] = {(r["record_id"] if bones else (r["probe"], r["variant"], r["seed"])): r
                       for r in group}
    pairs = [(("llm2vec_qwen", mode), ("llm2vec", mode)) for mode in ("pipeline", "oracle", "no_plan")]
    for enc in ("llm2vec", "llm2vec_qwen"):
        pairs.append(((enc, "pipeline"), ("flow_cross_b", "pipeline")))
        for a, b in (("pipeline", "no_plan"), ("oracle", "no_plan"), ("pipeline", "oracle"),
                     ("swap", "pipeline"),
                     ("known_phases", "pipeline"), ("known_mix", "known_phases"), ("mix", "pipeline")):
            pairs.append(((enc, a), (enc, b)))
    for a, b in pairs:
        if a not in by_run or b not in by_run:
            continue
        left, right = by_run[a], by_run[b]
        keys = sorted(left.keys() & right.keys())
        deltas = [(left[k]["take"] if bones else family(left[k]),
                   float(left[k]["scores"][metric]) - float(right[k]["scores"][metric])) for k in keys]
        if deltas:
            yield dict(suite=suite, a="/".join(a), b="/".join(b), metric=metric,
                       **paired_delta(deltas, macro=not bones))
    if bones:
        for (enc, mode), group in groups.items():
            if mode == "pipeline" and all(r.get("historical_loss") is not None for r in group):
                deltas = [(r["take"], r["scores"][metric] - r["historical_loss"]) for r in group]
                yield dict(suite=suite, a=f"{enc}/pipeline", b="Flow Cross B (155k, архив)",
                           metric=metric, **paired_delta(deltas))


def yaw_response(rows):
    for enc, group in group_by(rows, lambda r: r["encoder"]).items():
        spans, monotone = [], 0
        seeds = group_by(group, lambda r: r["seed"])
        for trials in seeds.values():
            trials.sort(key=lambda r: r["target_deg"])
            if len(trials) != 5 or not all(t["scores"]["completed"] for t in trials):
                continue
            angles = [t["scores"]["heading_deg"] for t in trials]
            spans.append(angles[-1] - angles[0])
            monotone += int(np.all(np.diff(angles) > 0))
        yield dict(encoder=enc, seeds=len(seeds), complete=len(spans), monotone=monotone,
                   span=median(spans) if spans else None, **aggregate(group))


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def table(rows, columns):
    keys, labels = zip(*columns)
    lines = ["| " + " | ".join(labels) + " |", "|" + "---|" * len(labels)]
    for row in rows:
        cells = []
        for key in keys:
            value = row.get(key)
            cells.append("—" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(out, rows):
    groups = group_by(rows, lambda r: r["suite"])
    summaries, contrasts_list = [], []
    for suite, trials in groups.items():
        for (encoder, mode), block in group_by(trials, lambda r: (r["encoder"], r["mode"])).items():
            subsets = {"all": block}
            if suite == "bones":
                subsets.update(group_by(block, lambda r: "multi" if r["multi"] else "single"))
                subsets.update(group_by(block, lambda r: "group/" + r["group"]))
            elif suite == "control":
                subsets.update(group_by(block, lambda r: str(r["target_deg"])))
            else:
                subsets.update(group_by(block, family))
            for subset, cases in subsets.items():
                summaries.append(dict(suite=suite, encoder=encoder, mode=mode, subset=subset, **aggregate(cases)))
        if suite != "control":
            contrasts_list.extend(contrasts(trials))

    def select(*suites):
        return [r for r in summaries if r["suite"] in suites and r["subset"] == "all"]

    with (out / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    save_csv(out / "summary.csv", summaries)
    save_csv(out / "paired.csv", contrasts_list)
    save_csv(out / "trials.csv", [{**{k: v for k, v in r.items() if not isinstance(v, (list, dict))},
                                  **r["scores"]} for r in rows])
    meta = json.loads((out / "run_config.json").read_text())["options"]
    steps = json.loads((out / "checkpoints.json").read_text())
    pending = "bones" in meta["suites"] and "bones" not in groups
    title = "# G · промежуточный отчёт до проверки Bones" if pending else "# G · автоматическая валидация"
    lines = [title,
             f"Шаги Эйлера P / M — {meta['plan_steps']} / {meta['inference_steps']}. "
             f"CFG 1. Число прогонов — {len(rows)}. Доли приведены от 0 до 1. Прочерк означает отсутствие измерения.",
             table([dict(encoder=name, **info) for name, info in steps.items()],
                   [("encoder", "Чекпоинты"), ("plan", "Шаг P"), ("motion", "Шаг M")])]
    base = [("encoder", "Модель"), ("mode", "Режим"), ("n", "N")]
    prompts = select("plain", "transfer")
    if prompts:
        lines.extend(["## Свободная генерация из нейтральной стойки",
                      "Главный результат — pipeline. Macro усредняет успех по семействам внутри набора. "
                      "Для строгой пары нужны оба запроса с одним seed. Для заданного угла допуск ±30°. "
                      "Незавершённое движение, обратная сторона и нарушение требуемого порядка считаются ошибками. "
                      "Для прямой ходьбы поворот на 30° и более считается ошибкой.",
                      table([r for r in prompts if r["mode"] == "pipeline"],
                            [("suite", "Набор"), *base, ("macro", "Macro ↑"), ("success", "Успех ↑"),
                             ("strict", "Строгих пар"), ("pairs", "Всего пар"), ("completed", "Завершено"),
                             ("p_success", "Успех P ↑"), ("lost_given_success", "Потеря после P ↓")]),
                      "P оценивается по интерполированным точкам плана до M. Потеря после P — доля неудач "
                      "среди запросов, прошедших детекторы в P. Это диагностика всей цепочки от M до физики.",
                      "### Условия и разметка фаз",
                      "plain — базовые формулировки, transfer — перефразировки и повороты. "
                      "no_plan сохраняет текст и события. mix работает только на автоматически разделённых запросах. "
                      "known_phases и known_mix используют ручную разметку. Сопоставляйте разные N по парной таблице.",
                      table(prompts, [("suite", "Набор"), *base, ("success", "Успех ↑"),
                                      ("measured_actions_ok", "Действия ↑"), ("measured_order_ok", "Порядок ↑"),
                                      ("opposite", "Обратная сторона ↓"), ("angle_hit_30", "Угол ↑"),
                                      ("false_turn", "Лишний поворот ↓"), ("low_foot_slip_rate", "Скольжение ↓"),
                                      ("low_foot_fraction", "Опора")]),
                      "### Выполнение по семействам",
                      table([r for r in summaries if r["suite"] in ("plain", "transfer") and
                             r["mode"] == "pipeline" and r["subset"] != "all"],
                            [("suite", "Набор"), ("subset", "Семейство"), ("encoder", "Модель"), ("n", "N"),
                             ("p_success", "Успех P"), ("success", "Успех"), ("strict", "Строгих пар"),
                             ("pairs", "Всего пар"), ("angle_error_deg", "MAE угла, °")]),
                      "### Физика свободной генерации",
                      "Низкий таз — доля шагов ниже 45 см. По этой метрике стоит вручную проверить возможные падения. "
                      "Скольжение оценивается по точкам стоп вблизи пола со скоростью выше 0.2 м/с.",
                      table([r for r in prompts if r["mode"] == "pipeline"],
                            [("suite", "Набор"), *base, ("numerical_failure", "Сбой"), ("coverage", "Покрытие"),
                             ("low_pelvis_fraction", "Низкий таз"), ("low_foot_slip_rate", "Скольжение"),
                             ("low_foot_fraction", "Опора"), ("foot_penetration_m", "Проникновение, м"),
                             ("body_accel_rms_mps2", "Ускорение RMS, м/с²")])])
    bones = select("bones")
    if bones:
        lines.extend(["## Bones val · исходные длина и старт",
                      "gt_z исполняет эталонные команды. vae добавляет сжатие и декодирование. "
                      "oracle получает истинный P, no_plan скрывает P. pipeline строит P из текста. "
                      "В swap указан получатель M, а P предсказан другим вариантом G при том же seed. "
                      "known_phases и known_mix доступны для клипов с разметкой. Ниже для ошибок меньше — лучше.",
                      table(bones, [*base, ("rollout_loss", "Rollout ↓"), ("pose_m", "Поза, м"),
                                    ("root_m", "Таз, м"), ("end_yaw_deg", "Курс, °"), ("path_error_m", "Путь, м"),
                                    ("coverage", "Покрытие"), ("completed", "Завершено")]),
                      "### Планировщик P до декодирования",
                      table([r for r in bones if "p_xy_m" in r],
                            [*base, ("p_xy_m", "XY, м"), ("p_end_yaw_deg", "Конечный курс, °"),
                             ("p_wrist_m", "Кисти, м"), ("p_peak_m", "Пик кистей, м"),
                             ("p_ankle_m", "Лодыжки, м"), ("p_support_mae", "Опора MAE")]),
                      "### Латенты, команды и соблюдение входного плана",
                      "M и Z сравниваются с эталоном до симуляции. R сравнивается по выполненным переходам. "
                      "Ошибки следования входному P вычисляются на завершённых движениях. "
                      "Rollout учитывает пропущенные шаги. Высокое расхождение с единственным эталоном "
                      "возможно и для другого корректного исполнения фразы.",
                      table(bones, [*base, ("m_rmse", "M RMSE"), ("z_rmse", "Z RMSE"),
                                    ("z_cosine", "Z cos ↑"), ("r_rmse", "R RMSE"),
                                    ("follow_xy_m", "P→XY, м"), ("follow_end_yaw_deg", "P→курс, °"),
                                    ("follow_wrist_m", "P→кисти, м")])])
        worst = sorted((r for r in groups["bones"] if r["mode"] == "pipeline"),
                       key=lambda r: -r["scores"]["rollout_loss"])
        save_csv(out / "worst.csv", [dict(encoder=r["encoder"], record_id=r["record_id"], seed=r["seed"],
                                          case=r["case"], loss=r["scores"]["rollout_loss"], text=r["prompt"])
                                     for r in worst[:50]])
    if "control" in groups:
        response = list(yaw_response(groups["control"]))
        save_csv(out / "yaw.csv", response)
        lines.extend(["## Меняем только курс в P",
                      "Цели −180°, −90°, 0°, 90°, 180°. Остальные каналы P и шум M совпадают. "
                      "Считаем строго возрастающие серии. Размах — медиана разности крайних исполненных углов.",
                      table(response, [("encoder", "Модель"), ("seeds", "Серий"), ("complete", "Полных"),
                                       ("monotone", "Монотонных"), ("span", "Размах, °"), ("angle_error_deg", "MAE, °")]),
                      table([r for r in summaries if r["suite"] == "control" and r["subset"] != "all"],
                            [("encoder", "Модель"), ("subset", "Цель, °"), ("root_head_deg", "Прогноз M, °"),
                             ("heading_deg", "HumEnv, °"), ("z_change", "RMSE Z к −180°")])])
    if contrasts_list:
        lines.extend(["## Парные изменения A − B",
                      "Сравниваем только совпадающие клипы или запросы и seed. Для успеха положительная разница "
                      "в пользу A, для rollout_loss отрицательная. 95% интервалы получены повторной выборкой "
                      "целых дублей или семейств (2000 повторов). При малом числе групп оценка неточна. "
                      "Архивный Flow Cross B воспроизводит прошлый замер, в этой строке старые веса не запускались.",
                      table(contrasts_list, [("suite", "Набор"), ("a", "A"), ("b", "B"), ("metric", "Метрика"),
                                             ("n", "N"), ("clusters", "Групп"), ("delta", "Δ"), ("lo", "2.5%"),
                                             ("hi", "97.5%")])])
    lines.append("Подробности по семействам, точности и физике сохранены в summary.csv. "
                 "В trials.csv одна строка на прогон. Детекторы первого удержания не проверяют стиль или естественность.")
    (out / "report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
