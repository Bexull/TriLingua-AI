"""Разбиение текста на предложения для русского, казахского и английского.

NLLB-200 обучена на отдельных предложениях: если подать ей абзац целиком, она
пропускает или склеивает его части. Поэтому текст режется на предложения,
каждое переводится отдельно, а затем всё собирается обратно с исходными
разделителями (пробелы, переводы строк, пустые строки между абзацами).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Сокращения, после которых точка не заканчивает предложение (в нижнем регистре, без точки).
_ABBREVIATIONS = {
    # русский
    "т", "е", "д", "п", "к", "н", "э", "г", "гг", "в", "вв", "ул", "пр", "просп", "пер", "пл", "кв", "корп",
    "стр", "им", "рис", "табл", "см", "ср", "напр", "проф", "доц", "акад", "канд", "руб", "коп", "тыс", "млн",
    "млрд", "трлн", "др", "обл", "р", "с", "ст", "чел", "мин", "сек", "ч", "тел", "вкл", "зам", "и.о", "т.е",
    "т.д", "т.п", "т.к", "т.н", "н.э", "до н.э",
    # казахский
    "б", "ж", "жж", "қ", "ғ", "ғғ", "т.б", "т.с.с", "б.з", "б.з.д", "тг", "ауд",
    "т.ғ.к", "т.ғ.д", "ф.ғ.к", "ф.ғ.д",
    # английский
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "u.s", "u.k", "a.m", "p.m",
    "inc", "ltd", "corp", "fig", "approx", "dept", "gov", "lt", "mt", "vol",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}

_TERMINATORS = ".!?…"
_CLOSERS = "\"'»”’)]}"
# Конец предложения: знак(и) завершения, возможные закрывающие кавычки/скобки, затем пробелы.
_BOUNDARY = re.compile(rf"([{re.escape(_TERMINATORS)}]+[{re.escape(_CLOSERS)}]*)(\s+)")
_LAST_WORD = re.compile(r"([^\W\d_][\w.]*)$", re.UNICODE)
_AFTER_DASH = re.compile(r"[—–-]\s*([^\W\d_])", re.UNICODE)


@dataclass(frozen=True)
class Segment:
    text: str   # предложение без окружающих пробелов
    tail: str   # разделитель после него в исходном тексте (пробелы / переводы строк)


def _is_boundary(before: str, punctuation: str, after: str) -> bool:
    """before — текст до знака, punctuation — сам знак, after — текст после пробелов."""
    if not after:
        return True
    # Прямая речь: «Не знаю!» — ответила она. Слова автора после тире остаются в том же предложении.
    speech = _AFTER_DASH.match(after)
    if speech and speech.group(1).islower():
        return False
    following = after[0]
    if punctuation.strip(_CLOSERS) != ".":
        # «!», «?», «…», «...» — граница, если дальше не строчная буква.
        return not following.islower()
    if following.islower():
        return False
    match = _LAST_WORD.search(before)
    if match:
        word = match.group(1)
        lowered = word.lower()
        if lowered in _ABBREVIATIONS:
            return False
        # «No. 5», «№ 5»: сокращение только перед числом, иначе это обычное слово «no».
        if lowered == "no" and following.isdigit():
            return False
        # Инициалы: «А. С. Пушкин», «J. K. Rowling».
        if len(word) == 1 and word.isupper():
            return False
        # Сокращения с внутренними точками: «т.е.», «U.S.», «б.з.д.».
        if "." in word and all(len(part) <= 3 for part in lowered.split(".")):
            return False
    elif before and before[-1].isdigit() and following.isdigit():
        # Нумерация и даты: «1. 2.», «12. 05.».
        return False
    return True


def split_sentences(line: str) -> list[Segment]:
    """Разбивает одну строку (без переводов строк) на предложения."""
    segments: list[Segment] = []
    start = 0
    for match in _BOUNDARY.finditer(line):
        end = match.end(1)
        if _is_boundary(line[start : match.start(1)], match.group(1), line[match.end() :]):
            sentence = line[start:end]
            if sentence.strip():
                segments.append(Segment(sentence.strip(), match.group(2)))
                start = match.end()
    rest = line[start:]
    if rest.strip():
        stripped = rest.rstrip()
        segments.append(Segment(stripped.lstrip(), rest[len(stripped) :]))
    return segments


def split_text(text: str) -> tuple[str, list[Segment]]:
    """Возвращает (начальные пробелы, сегменты). Исходный текст восстанавливается как
    prefix + "".join(s.text + s.tail), с точностью до пробелов в начале строк."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    stripped = text.lstrip()
    prefix = text[: len(text) - len(stripped)]
    segments: list[Segment] = []
    lines = stripped.split("\n")
    for index, line in enumerate(lines):
        newline = "\n" if index < len(lines) - 1 else ""
        parts = split_sentences(line)
        if not parts:
            # Пустая строка: перенос приклеивается к предыдущему сегменту.
            if segments:
                last = segments[-1]
                segments[-1] = Segment(last.text, last.tail + line + newline)
            else:
                prefix += line + newline
            continue
        last = parts[-1]
        parts[-1] = Segment(last.text, last.tail + newline)
        segments.extend(parts)
    return prefix, segments


_SOFT_BREAKS = [re.compile(r"(?<=[;:])\s+"), re.compile(r"(?<=[,—–])\s+"), re.compile(r"\s+")]


def split_long(sentence: str, too_long, depth: int = 0) -> list[str]:
    """Режет предложение, не помещающееся в модель, по «мягким» границам.

    too_long(text) -> bool. Сначала пробуются «;» и «:», затем запятые и тире,
    в крайнем случае — пробелы.
    """
    if not too_long(sentence) or depth >= len(_SOFT_BREAKS):
        return [sentence]
    pieces = [p for p in _SOFT_BREAKS[depth].split(sentence) if p.strip()]
    if len(pieces) < 2:
        return split_long(sentence, too_long, depth + 1)
    # Склеиваем соседние куски, пока результат помещается.
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip()
        if current and too_long(candidate):
            chunks.append(current)
            current = piece
        else:
            current = candidate
    if current:
        chunks.append(current)
    out: list[str] = []
    for chunk in chunks:
        out.extend(split_long(chunk, too_long, depth + 1) if too_long(chunk) else [chunk])
    return out
