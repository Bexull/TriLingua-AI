"""Оценка качества перевода по шести направлениям: BLEU, chrF++, TER.

Сравниваются системы на одних и тех же тестовых предложениях:
    base   — NLLB-200 без дообучения (компактный словарь)
    joint  — та же модель + LoRA-адаптер совместного обучения
    full   — исходная NLLB-200 с полным словарём (--also-full), чтобы убедиться,
             что сокращение словаря не ухудшило перевод

Тестовые наборы:
    flores   — FLORES-200 devtest: 1012 предложений, одни и те же на трёх языках
    indomain — отложенная часть корпуса (datasets/processed/test.jsonl)

Запуск из корня проекта:
    python -m research.evaluate --adapter artifacts/models/joint-lora/best

Результаты: artifacts/results/metrics.json, metrics.md и переводы в artifacts/results/eval/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sacrebleu.metrics import BLEU, CHRF, TER  # noqa: E402

from ai_engine.langs import DIRECTIONS  # noqa: E402
from ai_engine.nllb import DEFAULT_MODEL, resolve_model_path  # noqa: E402
from ai_engine.translator import BASE, JOINT, Translator  # noqa: E402
from research.data import Pairs, load_flores, load_pairs  # noqa: E402

RESULTS = ROOT / "artifacts" / "results"
SYSTEM_TITLES = {
    "full": "NLLB-200 (исходная, словарь 256 тыс.)",
    "base": "NLLB-200 (компактный словарь)",
    "joint": "Совместное дообучение (LoRA)",
}


SIGNATURES: dict[str, str] = {}


def metrics_for(hypotheses: list[str], references: list[str]) -> dict[str, float]:
    scorers = {"bleu": BLEU(), "chrf++": CHRF(word_order=2), "ter": TER()}
    scores = {}
    for name, scorer in scorers.items():
        scores[name] = round(scorer.corpus_score(hypotheses, [references]).score, 2)
        SIGNATURES[name] = str(scorer.get_signature())  # сигнатура известна только после подсчёта
    return scores


def paired_bootstrap(baseline: list[str], system: list[str], references: list[str], samples: int) -> dict:
    """Парный бутстрэп: значима ли разница между системой и базовой моделью."""
    from sacrebleu.significance import PairedTest

    metrics = {"bleu": BLEU(), "chrf++": CHRF(word_order=2)}
    _, scores = PairedTest(
        [("baseline", baseline), ("system", system)], metrics, references=[references],
        test_type="bs", n_samples=samples,
    )()
    # sacrebleu возвращает результаты под собственными названиями метрик («BLEU», «chrF2++»),
    # в том порядке, в котором метрики были переданы.
    results = [values[1] for key, values in scores.items() if key != "System"]
    return {
        name: {"p_value": round(float(result.p_value), 4), "ci": round(float(result.ci), 2)}
        for name, result in zip(metrics, results)
    }


def load_testsets(names: list[str], limit: int | None) -> dict[str, Pairs]:
    testsets: dict[str, Pairs] = {}
    for name in names:
        own_limit = limit
        if ":" in name and name.rsplit(":", 1)[1].isdigit():  # «indomain:500» — свой предел для набора
            name, number = name.rsplit(":", 1)
            own_limit = int(number)
        if name == "flores":
            pairs = load_flores("devtest")
        elif name == "flores-dev":
            pairs = load_flores("dev")  # для подбора настроек; итоговые числа — только по devtest
        elif name == "indomain":
            pairs = load_pairs("datasets/processed/test.jsonl", bidirectional=True)
        else:
            pairs = load_pairs(name, bidirectional=False)
            name = Path(name).stem
        testsets[name] = {d: rows[:own_limit] if own_limit else rows for d, rows in pairs.items() if rows}
    return testsets


def run_system(translator: Translator, variant: str, system: str, testsets: dict[str, Pairs], beams: int) -> dict:
    out: dict = {}
    for set_name, pairs in testsets.items():
        out[set_name] = {}
        for src, tgt in DIRECTIONS:
            rows = pairs.get((src, tgt))
            if not rows:
                continue
            sources = [s for s, _ in rows]
            references = [r for _, r in rows]
            started = time.time()
            hypotheses, n_src, n_tgt = translator.translate_sentences(sources, src, tgt, variant=variant, beams=beams)
            seconds = time.time() - started
            directory = RESULTS / "eval" / system
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{set_name}.{src}-{tgt}.hyp.txt").write_text("\n".join(hypotheses) + "\n", encoding="utf-8")
            refs_dir = RESULTS / "eval" / "_references"
            refs_dir.mkdir(parents=True, exist_ok=True)
            (refs_dir / f"{set_name}.{src}-{tgt}.src.txt").write_text("\n".join(sources) + "\n", encoding="utf-8")
            (refs_dir / f"{set_name}.{src}-{tgt}.ref.txt").write_text("\n".join(references) + "\n", encoding="utf-8")
            scores = metrics_for(hypotheses, references)
            scores.update(
                n=len(rows), seconds=round(seconds, 1), sentences_per_sec=round(len(rows) / seconds, 1),
                output_tokens_per_sec=round(n_tgt / seconds, 1),
            )
            out[set_name][f"{src}-{tgt}"] = scores
            print(
                f"  {system:<6} {set_name:<9} {src}→{tgt}  BLEU {scores['bleu']:5.2f}  chrF++ {scores['chrf++']:5.2f}  "
                f"TER {scores['ter']:6.2f}  ({len(rows)} предл., {scores['sentences_per_sec']} предл./с)",
                flush=True,
            )
    return out


def average(scores: dict[str, dict], key: str) -> float:
    values = [d[key] for d in scores.values()]
    return round(sum(values) / len(values), 2) if values else 0.0


def markdown(report: dict) -> str:
    lines = ["# Качество перевода\n"]
    systems = list(report["systems"])
    for set_name in report["testsets"]:
        lines.append(f"## {report['testset_titles'].get(set_name, set_name)}\n")
        for key, title, better in (("chrf++", "chrF++", "↑"), ("bleu", "BLEU", "↑"), ("ter", "TER", "↓")):
            directions = [f"{s}-{t}" for s, t in DIRECTIONS if f"{s}-{t}" in report["systems"][systems[0]][set_name]]
            lines.append(f"**{title} {better}**\n")
            lines.append("| Система | " + " | ".join(d.replace("-", "→") for d in directions) + " | среднее |")
            lines.append("|---|" + "---:|" * (len(directions) + 1))
            for system in systems:
                scores = report["systems"][system][set_name]
                cells = []
                for d in directions:
                    cell = f"{scores[d][key]:.2f}"
                    sig = report.get("significance", {}).get(system, {}).get(set_name, {}).get(d, {}).get(key)
                    baseline = report["systems"].get("base", {}).get(set_name, {}).get(d, {}).get(key)
                    # Звёздочка — только если оценка действительно отличается от базовой и отличие значимо.
                    if sig and sig["p_value"] < 0.05 and baseline is not None and scores[d][key] != baseline:
                        cell += "*"
                    cells.append(cell)
                lines.append(f"| {SYSTEM_TITLES.get(system, system)} | " + " | ".join(cells) + f" | {average(scores, key):.2f} |")
            lines.append("")
    lines.append("\\* — отличие от базовой модели статистически значимо (парный бутстрэп, p < 0,05).\n")
    lines.append("Сигнатуры метрик: " + "; ".join(f"`{v}`" for v in report["signatures"].values()) + "\n")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="artifacts/models/nllb-ru-kk-en")
    parser.add_argument("--adapter", default=None, help="папка с LoRA-адаптером")
    parser.add_argument("--testsets", nargs="+", default=["flores", "indomain"])
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="взять первые N предложений (для быстрой проверки)")
    parser.add_argument("--also-full", action="store_true", help="дополнительно оценить исходную NLLB-200")
    parser.add_argument("--bootstrap", type=int, default=1000, help="число выборок парного бутстрэпа (0 — отключить)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-memory-gb", type=float, default=6.0)
    parser.add_argument("--output", default="metrics", help="имя файлов отчёта в artifacts/results/")
    args = parser.parse_args()

    testsets = load_testsets(args.testsets, args.limit)
    for name, pairs in testsets.items():
        print(f"Тестовый набор «{name}»:", {f"{s}-{t}": len(r) for (s, t), r in pairs.items()})

    report: dict = {
        "beams": args.beams,
        "testsets": list(testsets),
        "testset_titles": {
            "flores": "FLORES-200 devtest (общий домен, 1012 предложений)",
            "flores-dev": "FLORES-200 dev (валидационная часть)",
            "indomain": "Отложенная часть корпуса (новости, выступления, энциклопедия)",
        },
        "signatures": SIGNATURES,
        "systems": {},
    }

    model_path = resolve_model_path(args.model, ROOT)
    adapter = resolve_model_path(args.adapter, ROOT) if args.adapter else None
    # Словарь названий и имён отключён: метрики измеряют саму модель, а не подстановки.
    translator = Translator(model_path, adapter, device=args.device, max_memory_gb=args.max_memory_gb,
                            num_beams=args.beams, terms=False)
    report["model"] = translator.info()
    report["systems"]["base"] = run_system(translator, BASE, "base", testsets, args.beams)
    if adapter:
        report["systems"]["joint"] = run_system(translator, JOINT, "joint", testsets, args.beams)
    del translator

    if args.also_full:
        full = Translator(DEFAULT_MODEL, None, device=args.device, max_memory_gb=args.max_memory_gb,
                          num_beams=args.beams, terms=False)
        report["systems"] = {"full": run_system(full, BASE, "full", testsets, args.beams), **report["systems"]}
        del full

    if args.bootstrap and len(report["systems"]) > 1:
        print("Парный бутстрэп…", flush=True)
        report["significance"] = {}
        for system in report["systems"]:
            if system == "base":
                continue
            report["significance"][system] = {}
            for set_name in testsets:
                report["significance"][system][set_name] = {}
                for direction in report["systems"][system][set_name]:
                    read = lambda who: (RESULTS / "eval" / who / f"{set_name}.{direction}.hyp.txt").read_text(  # noqa: E731
                        encoding="utf-8").rstrip("\n").split("\n")
                    references = (RESULTS / "eval" / "_references" / f"{set_name}.{direction}.ref.txt").read_text(
                        encoding="utf-8").rstrip("\n").split("\n")
                    report["significance"][system][set_name][direction] = paired_bootstrap(
                        read("base"), read(system), references, args.bootstrap
                    )

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{args.output}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / f"{args.output}.md").write_text(markdown(report), encoding="utf-8")
    print(f"\nОтчёт: {RESULTS / (args.output + '.md')}")
    for set_name in testsets:
        for system, scores in report["systems"].items():
            print(f"  {set_name:<9} {SYSTEM_TITLES.get(system, system):<40} chrF++ {average(scores[set_name], 'chrf++'):.2f}  "
                  f"BLEU {average(scores[set_name], 'bleu'):.2f}")


if __name__ == "__main__":
    main()
