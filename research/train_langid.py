"""Обучение определителя языка «русский / казахский» (наивный Байес по символьным n-граммам).

Английский отделяется по письменности, поэтому статистическая модель нужна только
для двух кириллических языков. Обучающие данные — одноязычные стороны очищенного
параллельного корпуса; проверка — на FLORES-200 devtest, в том числе на коротких
обрывках из 1–5 слов (типичный ввод в переводчике).

Запуск из корня проекта:
    python -m research.train_langid

Результат: ai_engine/resources/langid_model.json, artifacts/results/langid_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine import langid  # noqa: E402
from ai_engine.textnorm import normalize  # noqa: E402
from research.data import load_flores, load_pairs  # noqa: E402


def monolingual(pairs, lang: str) -> list[str]:
    seen: set[str] = set()
    for (src, _), rows in pairs.items():
        if src == lang:
            seen.update(source for source, _ in rows)
    return sorted(seen)


def prefixes(sentences: list[str], words: int) -> list[str]:
    out = []
    for sentence in sentences:
        tokens = [t for t in sentence.split() if any(ch.isalpha() for ch in t)]
        if len(tokens) >= words:
            out.append(" ".join(tokens[:words]))
    return out


def accuracy(samples: dict[str, list[str]], predict) -> tuple[float, dict[str, float]]:
    per_lang = {}
    correct = total = 0
    for lang, texts in samples.items():
        hits = sum(1 for text in texts if predict(text) == lang)
        per_lang[lang] = round(hits / max(1, len(texts)), 4)
        correct += hits
        total += len(texts)
    return round(correct / max(1, total), 4), per_lang


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default="datasets/processed/train.jsonl")
    parser.add_argument("--per-language", type=int, default=80000, help="сколько предложений брать на язык")
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--min-llr", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    print("Чтение корпуса…")
    pairs = load_pairs(args.train, bidirectional=True)
    data = {lang: monolingual(pairs, lang) for lang in ("ru", "kk")}
    for lang in data:
        rng.shuffle(data[lang])
        data[lang] = data[lang][: args.per_language]
        print(f"  {lang}: {len(data[lang]):,} предложений")

    print("Подсчёт n-грамм…")
    counts = {lang: Counter() for lang in data}
    for lang, sentences in data.items():
        for sentence in sentences:
            counts[lang].update(langid.cyrillic_ngrams(sentence))
    vocabulary = {g for lang in counts for g, c in counts[lang].items()
                  if counts["ru"][g] + counts["kk"][g] >= args.min_count}
    totals = {lang: sum(counts[lang][g] for g in vocabulary) for lang in counts}
    alpha = 0.5
    llr: dict[str, float] = {}
    for gram in vocabulary:
        p_kk = (counts["kk"][gram] + alpha) / (totals["kk"] + alpha * len(vocabulary))
        p_ru = (counts["ru"][gram] + alpha) / (totals["ru"] + alpha * len(vocabulary))
        value = math.log(p_kk / p_ru)
        if abs(value) >= args.min_llr:
            llr[gram] = round(value, 3)
    print(f"  n-грамм в модели: {len(llr):,} (из {len(vocabulary):,} с частотой ≥ {args.min_count})")

    model_path = langid.MODEL_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(
        json.dumps({"languages": ["ru", "kk"], "max_n": langid.MAX_N, "llr": llr}, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    langid.reload_model()

    print("Проверка на FLORES-200 devtest (в обучении не участвовал)…")
    flores = load_flores("devtest")
    heldout = {
        "ru": [normalize(s) for s, _ in flores[("ru", "en")]],
        "kk": [normalize(s) for s, _ in flores[("kk", "en")]],
        "en": [normalize(s) for s, _ in flores[("en", "ru")]],
    }

    def heuristic(text: str) -> str:
        cyr, lat, _ = langid.script_counts(text)
        if cyr == 0 or lat / max(1, cyr + lat) >= 0.85:
            return "en"
        return "kk" if langid.kk_score_heuristic(text) >= 0.5 else "ru"

    report: dict = {"ngrams": len(llr), "train_sentences": {lang: len(v) for lang, v in data.items()}, "tests": {}}
    for label, samples in [("полные предложения", heldout)] + [
        (f"первые {n} слов" if n > 1 else "первое слово", {lang: prefixes(v, n) for lang, v in heldout.items()})
        for n in (5, 3, 2, 1)
    ]:
        acc_model, per_model = accuracy(samples, langid.detect_lang)
        acc_rule, per_rule = accuracy(samples, heuristic)
        report["tests"][label] = {
            "samples": {lang: len(v) for lang, v in samples.items()},
            "ngram_model": {"accuracy": acc_model, "per_language": per_model},
            "letters_heuristic": {"accuracy": acc_rule, "per_language": per_rule},
        }
        print(f"  {label:<20} n-граммы {100 * acc_model:6.2f} %  {per_model}   |  только буквы {100 * acc_rule:6.2f} %  {per_rule}")

    results = ROOT / "artifacts" / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "langid_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Модель: {model_path} ({model_path.stat().st_size / 1024:.0f} КБ)")


if __name__ == "__main__":
    main()
