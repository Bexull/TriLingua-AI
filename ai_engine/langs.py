"""Языки системы и их коды в NLLB-200.

Одна модель обслуживает все шесть направлений: язык источника задаётся
первым токеном входа, язык перевода — первым токеном декодера
(target-language forcing).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Lang:
    code: str      # ISO 639-1, используется в API и данных
    nllb: str      # языковой токен NLLB-200 (FLORES-200 code)
    native: str    # самоназвание
    name_ru: str
    name_kk: str
    name_en: str


LANGS: dict[str, Lang] = {
    "ru": Lang("ru", "rus_Cyrl", "Русский", "Русский", "Орыс тілі", "Russian"),
    "kk": Lang("kk", "kaz_Cyrl", "Қазақша", "Казахский", "Қазақ тілі", "Kazakh"),
    "en": Lang("en", "eng_Latn", "English", "Английский", "Ағылшын тілі", "English"),
}

# Шесть направлений перевода, порядок фиксирован (используется в отчётах).
DIRECTIONS: list[tuple[str, str]] = [
    ("ru", "kk"),
    ("kk", "ru"),
    ("en", "kk"),
    ("kk", "en"),
    ("ru", "en"),
    ("en", "ru"),
]


def nllb_code(lang: str) -> str:
    try:
        return LANGS[lang].nllb
    except KeyError as exc:
        raise ValueError(f"Неподдерживаемый язык: {lang!r}. Доступны: {', '.join(LANGS)}") from exc


def direction_name(src: str, tgt: str) -> str:
    return f"{src}-{tgt}"


def parse_direction(name: str) -> tuple[str, str]:
    src, _, tgt = name.replace("→", "-").replace("_", "-").partition("-")
    nllb_code(src), nllb_code(tgt)
    return src, tgt
