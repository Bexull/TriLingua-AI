"""Быстрая проверка всех шести направлений перевода одной моделью.

Переводит по одному предложению в каждом направлении и проверяет, что ответ
пришёл на нужном языке. С адаптером показывает рядом перевод базовой модели.

Запуск из корня проекта:
    python -m research.check_directions
    python -m research.check_directions --adapter artifacts/models/joint-lora/best
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine import langid  # noqa: E402
from ai_engine.langs import DIRECTIONS, LANGS  # noqa: E402
from ai_engine.nllb import resolve_model_path  # noqa: E402
from ai_engine.translator import BASE, JOINT, Translator  # noqa: E402

SAMPLES = {
    "ru": "Сегодня в Алматы прошла международная конференция по искусственному интеллекту.",
    "kk": "Бүгін Алматыда жасанды интеллект бойынша халықаралық конференция өтті.",
    "en": "An international conference on artificial intelligence was held in Almaty today.",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="artifacts/models/nllb-ru-kk-en")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    adapter = resolve_model_path(args.adapter, ROOT) if args.adapter else None
    translator = Translator(resolve_model_path(args.model, ROOT), adapter, device=args.device, max_memory_gb=4.0)
    info = translator.info()
    print(f"Модель: {info['model']}  |  адаптер: {info['adapter'] or 'нет'}  |  устройство: {info['device']}  |  "
          f"словарь: {info['vocab_size']:,}\n")

    failed = 0
    for src, tgt in DIRECTIONS:
        result = translator.translate(SAMPLES[src], src, tgt)
        detected = langid.detect(result.text).lang
        ok = detected == tgt
        failed += not ok
        print(f"{'✓' if ok else '✗'} {LANGS[src].native} → {LANGS[tgt].native}   ({result.seconds:.2f} с)")
        print(f"    {result.text}")
        if JOINT in translator.variants:
            base = translator.translate(SAMPLES[src], src, tgt, variant=BASE)
            if base.text != result.text:
                print(f"    без дообучения: {base.text}")
    print(f"\n{'Все шесть направлений работают.' if not failed else f'Направлений с ошибкой: {failed}'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
