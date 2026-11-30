"""Чтение параллельных данных в едином формате.

Каноническая запись: source_lang, target_lang, source_text, target_text
(языки: ru / kk / en). Поддерживаются JSONL, CSV, TSV и Parquet.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.langs import DIRECTIONS, LANGS  # noqa: E402

Pairs = dict[tuple[str, str], list[tuple[str, str]]]

_ALIASES = {
    "source_lang": ("source_lang", "src_lang", "sl"),
    "target_lang": ("target_lang", "tgt_lang", "tl"),
    "source_text": ("source_text", "src_text", "source", "src"),
    "target_text": ("target_text", "tgt_text", "target", "tgt"),
    "split": ("split",),
}
_LANG_ALIASES = {
    "ru": "ru", "rus": "ru", "rus_cyrl": "ru", "russian": "ru",
    "kk": "kk", "kz": "kk", "kaz": "kk", "kaz_cyrl": "kk", "kazakh": "kk",
    "en": "en", "eng": "en", "eng_latn": "en", "english": "en",
}


def _lang(value: str) -> str | None:
    return _LANG_ALIASES.get(str(value).strip().lower())


def _resolve_columns(columns: list[str]) -> dict[str, str]:
    lowered = {c.lower().strip(): c for c in columns}
    resolved = {}
    for canonical, names in _ALIASES.items():
        for name in names:
            if name in lowered:
                resolved[canonical] = lowered[name]
                break
    missing = {"source_lang", "target_lang", "source_text", "target_text"} - set(resolved)
    if missing:
        raise ValueError(f"В данных нет обязательных колонок: {sorted(missing)}. Найдены: {columns}")
    return resolved


def iter_rows(path: Path):
    """Построчно отдаёт словари из файла любого поддерживаемого формата."""
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".json"):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
    elif suffix in (".csv", ".tsv"):
        csv.field_size_limit(10**9)
        with path.open(encoding="utf-8", newline="") as fh:
            yield from csv.DictReader(fh, delimiter="\t" if suffix == ".tsv" else ",")
    elif suffix == ".parquet":
        import pandas as pd

        yield from pd.read_parquet(path).to_dict("records")
    else:
        raise ValueError(f"Неизвестный формат файла: {path}")


def load_pairs(path: str | Path, *, bidirectional: bool, split: str | None = None, limit: int | None = None) -> Pairs:
    """Читает файл и раскладывает примеры по направлениям перевода.

    bidirectional=True: каждая пара предложений даёт два примера (A→B и B→A) —
    для файлов, где пара записана один раз. Если в данных уже есть обе записи
    (шесть направлений в явном виде), нужен bidirectional=False.
    """
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    pairs: Pairs = defaultdict(list)
    columns: dict[str, str] | None = None
    skipped = 0
    for row in iter_rows(path):
        if columns is None:
            columns = _resolve_columns(list(row.keys()))
        if split is not None and "split" in columns:
            if str(row[columns["split"]]).strip().lower() != split:
                continue
        src_lang, tgt_lang = _lang(row[columns["source_lang"]]), _lang(row[columns["target_lang"]])
        src, tgt = row[columns["source_text"]], row[columns["target_text"]]
        if not src_lang or not tgt_lang or src_lang == tgt_lang or not isinstance(src, str) or not isinstance(tgt, str):
            skipped += 1
            continue
        src, tgt = src.strip(), tgt.strip()
        if not src or not tgt:
            skipped += 1
            continue
        pairs[(src_lang, tgt_lang)].append((src, tgt))
        if bidirectional:
            pairs[(tgt_lang, src_lang)].append((tgt, src))
    if skipped:
        print(f"  пропущено некорректных строк: {skipped:,}")
    if limit:
        pairs = defaultdict(list, {d: rows[:limit] for d, rows in pairs.items()})
    return pairs


def load_flores(split: str = "dev", root: Path | None = None) -> Pairs:
    """FLORES-200: одни и те же предложения на трёх языках → все шесть направлений."""
    root = root or ROOT / "datasets" / "flores200"
    sides = {}
    for code in LANGS:
        file = root / f"{split}.{code}.txt"
        if not file.exists():
            raise FileNotFoundError(f"Нет файла {file}. Сначала выполните: python -m research.prepare_data")
        sides[code] = file.read_text(encoding="utf-8").rstrip("\n").split("\n")
    return {(s, t): list(zip(sides[s], sides[t])) for s, t in DIRECTIONS}


def describe(pairs: Pairs) -> dict[str, int]:
    return {f"{s}-{t}": len(pairs.get((s, t), [])) for s, t in DIRECTIONS}
