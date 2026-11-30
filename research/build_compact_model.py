"""Сборка компактной трёхъязычной модели из NLLB-200 (сокращение общего словаря).

Считает частоты сабворд-токенов по обучающему корпусу, оставляет в словаре только
нужные русскому, казахскому и английскому языкам, вырезает соответствующие строки
из матрицы эмбеддингов / выходного слоя и сохраняет модель в artifacts/models/.

Запуск из корня проекта:
    python -m research.build_compact_model
    python -m research.build_compact_model --train my_corpus.csv --no-bidirectional

Отчёт: vocab_report.json рядом с моделью (для модели по умолчанию — ещё и в artifacts/results/)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.langs import DIRECTIONS, LANGS  # noqa: E402
from ai_engine.nllb import DEFAULT_MODEL, NllbCodec, count_parameters, limit_memory, load_base_model, load_tokenizer, pick_device  # noqa: E402
from ai_engine.textnorm import normalize  # noqa: E402
from ai_engine.vocab import VocabTrim  # noqa: E402
from research.data import load_flores, load_pairs  # noqa: E402


def count_tokens(tokenizer, sentences: list[str], size: int, lang: str, chunk: int = 20000) -> np.ndarray:
    counts = np.zeros(size, dtype=np.int64)
    for start in range(0, len(sentences), chunk):
        batch = [normalize(s, lang=lang) for s in sentences[start : start + chunk]]
        ids = tokenizer(batch, add_special_tokens=False)["input_ids"]
        flat = np.fromiter((t for seq in ids for t in seq), dtype=np.int64)
        if flat.size:
            counts += np.bincount(flat, minlength=size)[:size]
    return counts


def directory_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20


@torch.no_grad()
def translate(model, codec: NllbCodec, sentences: list[str], src: str, tgt: str, device, beams: int = 4) -> list[str]:
    out: list[str] = []
    for start in range(0, len(sentences), 8):
        tokens = codec.tokenize(sentences[start : start + 8], src)
        inputs = codec.encoder_inputs(tokens, src, device)
        generated = model.generate(
            **inputs, forced_bos_token_id=codec.lang_id[tgt], num_beams=beams,
            max_new_tokens=int(inputs["input_ids"].shape[1] * 1.5) + 16,
        )
        out.extend(codec.decode(generated))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="исходная модель NLLB-200")
    parser.add_argument("--train", default="datasets/processed/train.jsonl", help="корпус для подсчёта частот")
    parser.add_argument("--bidirectional", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--split", default=None, help="значение колонки split, если корпус в одном файле")
    parser.add_argument("--min-count", type=int, default=1, help="минимальная частота токена в корпусе")
    parser.add_argument("--output", default="artifacts/models/nllb-ru-kk-en")
    parser.add_argument("--check", type=int, default=20, help="сколько предложений на направление сверять с полной моделью")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    out_dir = Path(args.output)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    print(f"[1/5] Токенизатор {args.model}")
    tokenizer = load_tokenizer(args.model)
    full_size = len(tokenizer)

    print("[2/5] Частоты токенов по корпусу")
    pairs = load_pairs(args.train, bidirectional=args.bidirectional, split=args.split)
    by_lang: dict[str, set[str]] = {code: set() for code in LANGS}
    for (src, tgt), rows in pairs.items():
        for source_text, _ in rows:
            by_lang[src].add(source_text)
    flores_dev = load_flores("dev")
    for code in LANGS:
        other = next(c for c in LANGS if c != code)
        by_lang[code].update(s for s, _ in flores_dev[(code, other)])
    counts: dict[str, np.ndarray] = {}
    for code, sentences in by_lang.items():
        counts[code] = count_tokens(tokenizer, sorted(sentences), full_size, code)
        print(f"  {code}: {len(sentences):>9,} предложений  {int(counts[code].sum()):>11,} токенов  "
              f"{int((counts[code] > 0).sum()):>6,} разных")
    total_counts = sum(counts.values())

    print("[3/5] Сокращённый словарь")
    trim = VocabTrim.build(
        tokenizer, total_counts, min_count=args.min_count, lang_tokens=[lang.nllb for lang in LANGS.values()],
        meta={"source_model": args.model, "corpus": args.train},
    )
    codec_full = NllbCodec(tokenizer)
    codec_trim = NllbCodec(tokenizer, trim)
    print(f"  {full_size:,} → {len(trim):,} токенов (в {full_size / len(trim):.2f} раза меньше)")

    # Проверка на отложенном тексте: FLORES-200 devtest в подсчёте частот не участвовал.
    flores_test = load_flores("devtest")
    heldout: dict[str, dict] = {}
    for code in LANGS:
        other = next(c for c in LANGS if c != code)
        sentences = [normalize(s, lang=code) for s, _ in flores_test[(code, other)]]
        words = sum(len(s.split()) for s in sentences)
        full_ids = tokenizer(sentences, add_special_tokens=False)["input_ids"]
        trim_ids = [trim.encode(seq) for seq in full_ids]
        n_full = sum(len(s) for s in full_ids)
        n_trim = sum(len(s) for s in trim_ids)
        missing = sum(1 for seq in full_ids for t in seq if not trim.is_kept(t))
        heldout[code] = {
            "sentences": len(sentences),
            "tokens_full_vocab": n_full,
            "tokens_compact_vocab": n_trim,
            "tokens_per_word_full": round(n_full / words, 4),
            "tokens_per_word_compact": round(n_trim / words, 4),
            "tokens_outside_compact_vocab": missing,
            "share_outside_compact_vocab": round(missing / n_full, 6),
            "unk_full": sum(seq.count(tokenizer.unk_token_id) for seq in full_ids),
            "unk_compact": sum(seq.count(codec_trim.unk_id) for seq in trim_ids),
        }
        h = heldout[code]
        print(f"  отложенный текст {code}: вне словаря {missing} из {n_full} токенов "
              f"({100 * h['share_outside_compact_vocab']:.3f} %), <unk>: {h['unk_full']} → {h['unk_compact']}, "
              f"токенов на слово {h['tokens_per_word_full']} → {h['tokens_per_word_compact']}")

    print("[4/5] Сокращение модели")
    device = pick_device(args.device)
    limit_memory(device, 8.0)
    model = load_base_model(args.model)
    _, params_full = count_parameters(model)
    full_embedding = model.get_input_embeddings().weight.numel()
    embedding_dim = model.get_input_embeddings().weight.shape[1]

    reference: dict[str, list[str]] = {}
    samples: dict[str, list[str]] = {}
    if args.check:
        model.to(device).eval()
        for src, tgt in DIRECTIONS:
            samples[f"{src}-{tgt}"] = [s for s, _ in flores_dev[(src, tgt)][: args.check]]
            reference[f"{src}-{tgt}"] = translate(model, codec_full, samples[f"{src}-{tgt}"], src, tgt, device)
        model.to("cpu")

    trim.apply_to_model(model)
    _, params_compact = count_parameters(model)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    trim.save(out_dir)
    del model

    print("[5/5] Проверка сохранённой модели")
    identical, compared, examples = 0, 0, []
    if args.check:
        compact = load_base_model(str(out_dir)).to(device).eval()
        for src, tgt in DIRECTIONS:
            name = f"{src}-{tgt}"
            hyp = translate(compact, codec_trim, samples[name], src, tgt, device)
            for source, a, b in zip(samples[name], reference[name], hyp):
                compared += 1
                if a == b:
                    identical += 1
                elif len(examples) < 5:
                    examples.append({"direction": name, "source": source, "full": a, "compact": b})
        print(f"  переводы совпали с полной моделью: {identical} из {compared}")

    report = {
        "source_model": args.model,
        "output": str(out_dir.relative_to(ROOT)) if out_dir.is_relative_to(ROOT) else str(out_dir),
        "vocab_full": full_size,
        "vocab_compact": len(trim),
        "vocab_reduction": round(full_size / len(trim), 3),
        "min_count": args.min_count,
        "parameters_full": params_full,
        "parameters_compact": params_compact,
        "embedding_parameters_full": full_embedding,
        "embedding_parameters_compact": len(trim) * embedding_dim,
        "size_on_disk_mb": round(directory_size_mb(out_dir), 1),
        "corpus_tokens": {code: int(c.sum()) for code, c in counts.items()},
        "corpus_distinct_tokens": {code: int((c > 0).sum()) for code, c in counts.items()},
        "heldout_flores_devtest": heldout,
        "translation_check": {"compared": compared, "identical": identical, "differences": examples},
        "seconds": round(time.time() - started, 1),
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    report_path = out_dir / "vocab_report.json"
    report_path.write_text(text, encoding="utf-8")
    if out_dir == ROOT / "artifacts" / "models" / "nllb-ru-kk-en":
        # Модель по умолчанию: отчёт дублируется в результаты, откуда его читает приложение.
        results = ROOT / "artifacts" / "results"
        results.mkdir(parents=True, exist_ok=True)
        report_path = results / "vocab_report.json"
        report_path.write_text(text, encoding="utf-8")
    print(f"Параметров: {params_full:,} → {params_compact:,}  |  на диске {report['size_on_disk_mb']} МБ")
    print(f"Модель: {out_dir}\nОтчёт:  {report_path}")


if __name__ == "__main__":
    main()
