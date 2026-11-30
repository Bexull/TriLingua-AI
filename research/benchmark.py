"""Профилирование перевода: задержка, пропускная способность, память.

Сравнивает исходную NLLB-200 (словарь 256 тыс.) и компактную модель (сокращённый
словарь) на одних и тех же предложениях FLORES-200:

    задержка      — время перевода одного предложения (так работает интерфейс)
    пропускная    — предложений и токенов в секунду при пакетной обработке
    память        — прирост памяти процесса после загрузки модели и на пике

Запуск из корня проекта:
    python -m research.benchmark                    # на процессоре
    python -m research.benchmark --device mps       # на GPU Apple Silicon
    python -m research.benchmark --adapter artifacts/models/joint-lora/best

Результат: artifacts/results/benchmark_<устройство>.json и .md
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.nllb import DEFAULT_MODEL, resolve_model_path  # noqa: E402
from ai_engine.translator import Translator  # noqa: E402
from research.data import load_flores  # noqa: E402

RESULTS = ROOT / "artifacts" / "results"
DIRECTIONS = [("ru", "kk"), ("kk", "en"), ("en", "ru")]


def memory_mb(device: torch.device) -> float:
    """Память, занятая процессом (для GPU — память, выделенная драйвером)."""
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    import psutil

    return psutil.Process().memory_info().rss / 2**20


def directory_mb(path: str) -> float | None:
    folder = Path(path)
    if not folder.is_dir():
        return None
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file() and f.suffix in {".safetensors", ".bin"}) / 2**20


def measure(name: str, model: str, adapter: str | None, args, sentences: dict, merged: bool = False) -> dict:
    gc.collect()
    device = torch.device(args.device)
    before = memory_mb(device) if device.type == "cpu" else 0.0
    translator = Translator(model, adapter, device=args.device, num_beams=args.beams, max_memory_gb=args.max_memory_gb,
                            terms=False, merge_adapter=merged)
    loaded = memory_mb(translator.device)
    translator.translate("Проверка.", "ru", "en")  # прогрев

    latencies: list[float] = []
    for src, tgt in DIRECTIONS:
        for sentence in sentences[(src, tgt)][: args.latency_sentences]:
            started = time.perf_counter()
            translator.translate_sentences([sentence], src, tgt)
            latencies.append(time.perf_counter() - started)

    total_sentences = total_tokens = 0
    started = time.perf_counter()
    for src, tgt in DIRECTIONS:
        batch = sentences[(src, tgt)][: args.batch_sentences]
        _, _, produced = translator.translate_sentences(batch, src, tgt)
        total_sentences += len(batch)
        total_tokens += produced
    elapsed = time.perf_counter() - started
    peak = memory_mb(translator.device)

    info = translator.info()
    latencies.sort()
    result = {
        "system": name,
        "model": info["model"],
        "adapter": bool(adapter),
        "device": info["device"],
        "half_precision": info["half_precision"],
        "beams": args.beams,
        "vocab_size": info["vocab_size"],
        "parameters": info["base_parameters"] + info["adapter_parameters"],
        "weights_on_disk_mb": round(directory_mb(model) or 0.0, 1) or None,
        "load_seconds": info["load_seconds"],
        "latency_ms_mean": round(1000 * statistics.fmean(latencies), 1),
        "latency_ms_p50": round(1000 * latencies[len(latencies) // 2], 1),
        "latency_ms_p95": round(1000 * latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))], 1),
        "throughput_sentences_per_sec": round(total_sentences / elapsed, 2),
        "throughput_tokens_per_sec": round(total_tokens / elapsed, 1),
        "memory_after_load_mb": round(loaded - before, 1),
        "memory_peak_mb": round(peak - before, 1),
    }
    print(
        f"  {name:<28} задержка {result['latency_ms_mean']:7.1f} мс (p95 {result['latency_ms_p95']:.0f})  "
        f"{result['throughput_sentences_per_sec']:6.2f} предл./с  {result['throughput_tokens_per_sec']:7.1f} ток./с  "
        f"память {result['memory_peak_mb']:.0f} МБ",
        flush=True,
    )
    del translator
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return result


def markdown(report: dict) -> str:
    rows = report["systems"]
    lines = [
        f"# Профилирование перевода ({report['device']}, beam {report['beams']})\n",
        f"{report['platform']} · {report['processor']} · torch {report['torch']}\n",
        "| Система | Словарь | Параметры | Веса, МБ | Задержка, мс | p95, мс | Предл./с | Токенов/с | Память, МБ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['system']} | {row['vocab_size']:,} | {row['parameters'] / 1e6:.0f} млн | "
            f"{row['weights_on_disk_mb'] or '—'} | {row['latency_ms_mean']} | {row['latency_ms_p95']} | "
            f"{row['throughput_sentences_per_sec']} | {row['throughput_tokens_per_sec']} | {row['memory_peak_mb']:.0f} |".replace(",", " ")
        )
    lines.append("")
    lines.append(
        f"Задержка — перевод одного предложения FLORES-200 ({report['latency_sentences']} предложений × 3 направления); "
        f"пропускная способность — пакетный перевод {report['batch_sentences']} предложений × 3 направления."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", default="artifacts/models/nllb-ru-kk-en")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--latency-sentences", type=int, default=20, help="предложений на направление для замера задержки")
    parser.add_argument("--batch-sentences", type=int, default=64, help="предложений на направление для пакетного замера")
    parser.add_argument("--max-memory-gb", type=float, default=6.0)
    parser.add_argument("--skip-full", action="store_true", help="не замерять исходную NLLB-200")
    parser.add_argument("--merged", action="store_true", help="дополнительно замерить адаптер, влитый в веса")
    args = parser.parse_args()

    flores = load_flores("devtest")
    sentences = {d: [s for s, _ in flores[d]] for d in DIRECTIONS}
    compact = resolve_model_path(args.model, ROOT)
    adapter = resolve_model_path(args.adapter, ROOT) if args.adapter else None

    print(f"Устройство: {args.device}, beam {args.beams}")
    systems = []
    if not args.skip_full:
        systems.append(measure("NLLB-200 (исходная)", DEFAULT_MODEL, None, args, sentences))
    systems.append(measure("Компактный словарь", compact, None, args, sentences))
    if adapter:
        systems.append(measure("Компактный словарь + LoRA", compact, adapter, args, sentences))
        if args.merged:
            systems.append(measure("То же, адаптер влит в веса", compact, adapter, args, sentences, merged=True))

    report = {
        "device": args.device,
        "beams": args.beams,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "latency_sentences": args.latency_sentences,
        "batch_sentences": args.batch_sentences,
        "systems": systems,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = f"benchmark_{args.device}"
    (RESULTS / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / f"{name}.md").write_text(markdown(report), encoding="utf-8")
    print(f"Отчёт: {RESULTS / (name + '.md')}")


if __name__ == "__main__":
    main()
