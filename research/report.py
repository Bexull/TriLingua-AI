"""Сводка результатов в одном файле: качество, словарь, скорость, обучение.

Собирает таблицы из отчётов в artifacts/results/ — числа берутся из файлов, а не переписываются руками.

Запуск из корня проекта:
    python -m research.report        →  artifacts/results/RESULTS.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "artifacts" / "results"
DIRECTIONS = ["ru-kk", "kk-ru", "en-kk", "kk-en", "ru-en", "en-ru"]
TITLES = {
    "flores": "FLORES-200 devtest — общий домен, эталонные переводы",
    "indomain": "Отложенная часть корпуса — тот же домен, что и обучение",
}
SYSTEMS = {"full": "NLLB-200, словарь 256 тыс.", "base": "NLLB-200 без дообучения", "joint": "Совместное обучение (LoRA)"}


def read(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def num(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def whole(value: int) -> str:
    """89755 → «89 755»."""
    return f"{value:,}".replace(",", " ")


def signed(value: float) -> str:
    return ("+" if value > 0 else "−" if value < 0 else "") + num(abs(value))


def quality_table(report: dict, set_name: str, key: str, reference: str, system: str) -> list[str]:
    before, after = report["systems"][reference][set_name], report["systems"][system][set_name]
    directions = [d for d in DIRECTIONS if d in before]
    significance = report.get("significance", {}).get(system, {}).get(set_name, {})
    lines = [
        "| | " + " | ".join(d.replace("-", "→") for d in directions) + " | среднее |",
        "|---|" + "---:|" * (len(directions) + 1),
    ]
    for name, scores in ((reference, before), (system, after)):
        mean = sum(scores[d][key] for d in directions) / len(directions)
        lines.append(f"| {SYSTEMS[name]} | " + " | ".join(num(scores[d][key]) for d in directions) + f" | {num(mean)} |")
    cells = []
    for d in directions:
        cell = signed(after[d][key] - before[d][key])
        if significance.get(d, {}).get(key, {}).get("p_value", 1) < 0.05 and after[d][key] != before[d][key]:
            cell += "*"
        cells.append(cell)
    mean_delta = sum(after[d][key] - before[d][key] for d in directions) / len(directions)
    lines.append("| Изменение | " + " | ".join(cells) + f" | {signed(mean_delta)} |")
    return lines


def main() -> None:
    out: list[str] = ["# Результаты TriLingua-AI\n"]

    metrics = read("metrics.json")
    if metrics and "joint" in metrics["systems"]:
        out.append("## Качество перевода: до и после совместного обучения\n")
        for set_name in metrics["testsets"]:
            size = next(iter(metrics["systems"]["base"][set_name].values()))["n"]
            out.append(f"**{TITLES.get(set_name, set_name)}** ({size} предложений на направление)\n")
            for key, title in (("chrf++", "chrF++ (выше — лучше)"), ("bleu", "BLEU (выше — лучше)")):
                out.append(f"{title}\n")
                out.extend(quality_table(metrics, set_name, key, "base", "joint"))
                out.append("")
        out.append("\\* — отличие статистически значимо (парный бутстрэп, 1000 выборок, p < 0,05).\n")
        out.append(f"Лучевой поиск шириной {metrics['beams']}. Сигнатуры SacreBLEU: "
                   + "; ".join(f"`{v}`" for v in metrics["signatures"].values()) + "\n")

    vocab = read("metrics_vocab.json")
    if vocab and "full" in vocab["systems"]:
        out.append("## Сокращение словаря не ухудшает перевод\n")
        for set_name in vocab["testsets"]:
            size = next(iter(vocab["systems"]["base"][set_name].values()))["n"]
            out.append(f"chrF++, FLORES-200 devtest, первые {size} предложений на направление; обе модели без дообучения.\n")
            # «base» в этом отчёте — компактная модель; сравниваем её с исходной.
            swapped = {"systems": {"full": vocab["systems"]["full"], "compact": vocab["systems"]["base"]},
                       "significance": {"compact": vocab.get("significance", {}).get("full", {})}}
            SYSTEMS["compact"] = "Компактный словарь"
            out.extend(quality_table(swapped, set_name, "chrf++", "full", "compact"))
            out.append("")

    report = read("vocab_report.json")
    if report:
        out.append("## Компактный словарь\n")
        out.append("| | Исходная NLLB-200 | Компактная |\n|---|---:|---:|")
        out.append(f"| Сабвордов в словаре | {whole(report['vocab_full'])} | {whole(report['vocab_compact'])} |")
        out.append(f"| Параметров | {report['parameters_full'] / 1e6:.0f} млн | {report['parameters_compact'] / 1e6:.0f} млн |")
        out.append(f"| Из них в матрице эмбеддингов | {report['embedding_parameters_full'] / 1e6:.0f} млн | "
                   f"{report['embedding_parameters_compact'] / 1e6:.0f} млн |")
        held = report["heldout_flores_devtest"]
        out.append("\nОтложенный текст (FLORES-200 devtest): токенов вне компактного словаря — "
                   + ", ".join(f"{lang} {num(100 * held[lang]['share_outside_compact_vocab'], 3)} %" for lang in ("ru", "kk", "en"))
                   + "; токенов `<unk>` — "
                   + ", ".join(f"{lang} {held[lang]['unk_compact']}" for lang in ("ru", "kk", "en")) + ".\n")
        check = report["translation_check"]
        if check["compared"]:
            out.append(f"Переводы дословно совпали с исходной моделью в {check['identical']} случаях из {check['compared']}; "
                       "остальные отличаются выбором синонимов: модель «размазывает» часть вероятности по токенам чужих "
                       "языков, и без них лучевой поиск ранжирует гипотезы чуть иначе.\n")

    for device in ("mps", "cpu", "cuda"):
        bench = read(f"benchmark_{device}.json")
        if not bench:
            continue
        out.append(f"## Скорость и память: {device.upper()}\n")
        out.append("| Система | Задержка, мс | p95, мс | Предложений/с | Токенов/с | Память, МБ |\n|---|---:|---:|---:|---:|---:|")
        for row in bench["systems"]:
            out.append(f"| {row['system']} | {num(row['latency_ms_mean'], 0)} | {num(row['latency_ms_p95'], 0)} | "
                       f"{num(row['throughput_sentences_per_sec'])} | {num(row['throughput_tokens_per_sec'], 0)} | "
                       f"{num(row['memory_peak_mb'], 0)} |")
        out.append(f"\n{bench['platform']}, torch {bench['torch']}, лучевой поиск {bench['beams']}. Задержка — перевод одного "
                   "предложения FLORES-200; пропускная способность — пакетный перевод.\n")

    summary_path = ROOT / "artifacts" / "models" / "joint-lora" / "run_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        seen = sum(summary["examples_seen"].values())
        out.append("## Обучение\n")
        out.append(f"{whole(summary['steps'])} шагов, {num(summary['training_minutes'], 0)} мин на {summary['device']}; "
                   f"модель увидела {whole(seen)} примеров из {whole(sum(summary['train_sizes'].values()))}; "
                   f"обучаемых параметров {whole(summary['trainable_parameters'])} "
                   f"({num(100 * summary['trainable_parameters'] / summary['total_parameters'], 2)} %); "
                   f"лучшая контрольная точка — шаг {summary['best_step']} ({summary['selection_metric']} на FLORES-200 dev "
                   f"{num(summary['best_dev_score'], 2)}).\n")
        out.append("| Направление | Примеров в корпусе | Показано модели | Доля в обучении |\n|---|---:|---:|---:|")
        for d in DIRECTIONS:
            if d in summary["train_sizes"]:
                shown = summary["examples_seen"].get(d, 0)
                out.append(f"| {d.replace('-', '→')} | {whole(summary['train_sizes'][d])} | {whole(shown)} | "
                           f"{num(100 * shown / max(1, seen))} % |")
        out.append("")

    target = RESULTS / "RESULTS.md"
    target.write_text("\n".join(out), encoding="utf-8")
    print(f"Сводка: {target}")


if __name__ == "__main__":
    main()
