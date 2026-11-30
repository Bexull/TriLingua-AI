"""Нормализация текста перед токенизацией.

Одна и та же функция применяется к обучающему корпусу и к пользовательскому
вводу, чтобы модель на инференсе видела текст в том же виде, что и при обучении.

Для казахского языка это важнее, чем кажется: в реальных текстах специфические
буквы часто набраны похожими символами другой письменности (латинская «i»
вместо «і», «h» вместо «һ», «ə» вместо «ә»). Для сабворд-токенизатора такое
слово распадается на редкие фрагменты — это искусственный источник OOV.
"""

from __future__ import annotations

import re
import unicodedata

# Невидимые и управляющие символы: C0/C1, нулевой ширины, bidi-метки, BOM, мягкий перенос.
_INVISIBLE = re.compile(
    "[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f"
    "­​-‏‪-‮⁠-⁤﻿]"
)
# Все виды пробелов, кроме перевода строки.
_SPACES = re.compile("[\u0009   -   　 ]+")
_LETTER_RUN = re.compile(r"[^\W\d_]+")

_CYR = re.compile("[Ѐ-ӿ]")
_LAT = re.compile("[A-Za-zəƏɵ]")

# Латинские символы, внешне совпадающие с кириллическими.
_LAT2CYR = str.maketrans(
    {
        "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
        "i": "і", "h": "һ",
        "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М",
        "O": "О", "P": "Р", "T": "Т", "X": "Х", "I": "І",
        "ə": "ә", "Ə": "Ә", "ɵ": "ө",
    }
)
_LAT_MAPPABLE = set("aceopxyihABCEHKMOPTXIəƏɵ")

# Обратное направление: кириллические двойники внутри латинского слова.
_CYR2LAT = str.maketrans(
    {
        "а": "a", "с": "c", "е": "e", "о": "o", "р": "p", "х": "x", "у": "y", "і": "i",
        "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "К": "K", "М": "M",
        "О": "O", "Р": "P", "Т": "T", "Х": "X", "І": "I",
    }
)
_CYR_MAPPABLE = set("асеорхуіАВСЕНКМОРТХІ")


def _fix_run(match: re.Match[str]) -> str:
    run = match.group(0)
    cyr = [ch for ch in run if _CYR.match(ch)]
    lat = [ch for ch in run if _LAT.match(ch)]
    if not cyr or not lat:
        return run
    if len(cyr) >= len(lat):
        # Слово в основном кириллическое: чиним только если все латинские буквы — двойники.
        if all(ch in _LAT_MAPPABLE for ch in lat):
            return run.translate(_LAT2CYR)
        return run
    if all(ch in _CYR_MAPPABLE for ch in cyr):
        return run.translate(_CYR2LAT)
    return run


def fix_homoglyphs(text: str) -> str:
    """Исправляет слова со смешением латиницы и кириллицы («Қaзaқстaн» → «Қазақстан»).

    Правка делается только внутри одного слова и только когда все «чужие» буквы
    являются графическими двойниками, поэтому «iPhone», «Wi-Fi», «e-үкімет»,
    «COVID-тің» остаются нетронутыми.
    """
    if not text or not _CYR.search(text) or not _LAT.search(text):
        return text
    return _LETTER_RUN.sub(_fix_run, text)


# Типографские знаки, которых нет в словаре NLLB-200. Корпус NLLB при обучении проходил
# нормализацию пунктуации (Moses), поэтому «ёлочки», тире и фигурный апостроф токенизатор
# превращает в <unk>. В реальных текстах это каждое шестое предложение: без нормализации
# модель при дообучении привыкает выдавать <unk>, и знак в переводе просто пропадает
# («don’t» → «dont»).
_PUNCT = {
    "\u2014": " - ",  # — длинное тире
    "\u2015": " - ",  # ― горизонтальная черта
    "\u2013": "-",    # – короткое тире
    "\u2012": "-",    # ‒ цифровое тире
    "\u2212": "-",    # − минус
    "\u00ab": '"', "\u00bb": '"',                    # « »
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',  # “ ” „ ‟
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",  # ‘ ’ ‚ ‛
    "\u2026": "...",  # …
    "\uff5e": "~",    # ～
    "\u27e8": "<", "\u27e9": ">",
}
_PUNCT_RE = re.compile("[" + "".join(_PUNCT) + "]")

# Знак тенге в словаре отсутствует; заменяется словом на языке текста.
_TENGE = {"ru": "тенге", "kk": "теңге", "en": "tenge", None: "KZT"}
_TENGE_RE = re.compile(r"\s*\u20b8")


def normalize_punctuation(text: str, lang: str | None = None) -> str:
    """Приводит пунктуацию к виду, на котором обучалась NLLB-200."""
    if "\u20b8" in text:
        text = _TENGE_RE.sub(" " + _TENGE.get(lang, _TENGE[None]), text)
    return _PUNCT_RE.sub(lambda m: _PUNCT[m.group(0)], text)


def normalize(text: str, *, keep_newlines: bool = False, lang: str | None = None) -> str:
    """NFC, удаление невидимых символов, нормализация пунктуации, схлопывание пробелов,
    починка двойников."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _INVISIBLE.sub("", text)
    text = normalize_punctuation(text, lang)
    if keep_newlines:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = "\n".join(_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    else:
        text = _SPACES.sub(" ", text.replace("\n", " ").replace("\r", " ")).strip()
    return fix_homoglyphs(text)


_KEY_STRIP = re.compile(r"[\W_]+", re.UNICODE)


def dedup_key(text: str) -> str:
    """Ключ для поиска дубликатов и утечек: регистр и пунктуация не учитываются."""
    return _KEY_STRIP.sub("", unicodedata.normalize("NFKC", text).casefold())


def has_letters(text: str) -> bool:
    return any(ch.isalpha() for ch in text)


# ---------------------------------------------------------------------------
# Обратный шаг: типографика перевода.
# Модель пишет прямые кавычки и дефис с пробелами; в русском и казахском тексте
# приняты «ёлочки» и длинное тире.

_SPACED_HYPHEN = re.compile(r"(?<=\S) - (?=\S)")
_LEADING_HYPHEN = re.compile(r"(?m)^- (?=\S)")
_OPENERS = set(" \t\n([{-\u2014")


def _guillemets(text: str) -> str:
    if text.count('"') == 0 or text.count('"') % 2:
        return text  # непарные кавычки не трогаем: угадать, где открывающая, нельзя
    out: list[str] = []
    opened = False
    for index, ch in enumerate(text):
        if ch != '"':
            out.append(ch)
            continue
        before = text[index - 1] if index else " "
        after = text[index + 1] if index + 1 < len(text) else " "
        if not opened and before in _OPENERS and not after.isspace():
            out.append("\u00ab")
            opened = True
        elif opened and not before.isspace():
            out.append("\u00bb")
            opened = False
        else:
            return text  # кавычки стоят необычно — оставляем как есть
    return "".join(out) if not opened else text


_SPACE_BEFORE_PUNCT = re.compile(r"(?<=\S) +([!?.,;:](?!\S)|[!?.,;:]$)")


def restore_typography(text: str, lang: str, *, leading_dash: bool = False) -> str:
    """Доводит перевод до принятого в языке вида.

    Для всех языков убирается пробел перед знаком препинания («Сәлем !» → «Сәлем!»).
    Для русского и казахского возвращаются «ёлочки» и длинное тире. Дефис в начале
    строки становится тире только при leading_dash=True (так было в оригинале):
    иначе маркеры списка «- пункт» превращались бы в реплики диалога.
    """
    if not text:
        return text
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    if lang not in ("ru", "kk"):
        return text
    text = _SPACED_HYPHEN.sub(" \u2014 ", text)
    if leading_dash:
        text = _LEADING_HYPHEN.sub("\u2014 ", text)
    return _guillemets(text)


_LINE_DASH = re.compile(r"(?m)^\s*[\u2014\u2013\u2015]\s")


def has_leading_dash(text: str) -> bool:
    """Есть ли в тексте строки, начинающиеся с тире (реплики диалога)."""
    return bool(_LINE_DASH.search(text))


def is_all_caps(text: str) -> bool:
    """Предложение набрано заглавными буквами. Короткие слова (НАТО, США) не считаются: это аббревиатуры."""
    letters = [ch for ch in text if ch.isalpha()]
    return len(letters) >= 6 and all(ch.isupper() for ch in letters)
