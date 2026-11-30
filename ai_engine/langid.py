"""Определение языка текста среди трёх языков системы: ru / kk / en.

Двухступенчатая схема:

1. Письменность. Английский отделяется от русского и казахского по доле
   латинских букв — для этого статистика не нужна.
2. Русский против казахского. Оба языка пишутся кириллицей, а короткая
   казахская фраза может не содержать ни одной специфической буквы
   («Мен мектепке бардым»). Поэтому решение принимает наивный байесовский
   классификатор по символьным n-граммам (n = 1..3 с границами слов)
   и частотным словам, обученный на одноязычных частях параллельного корпуса
   (research/train_langid.py → ai_engine/resources/langid_model.json).

Если файл модели отсутствует, используется эвристика по специфическим буквам —
она же применяется при первичной очистке корпуса, когда модели ещё нет.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "resources" / "langid_model.json"

KK_SPECIFIC = frozenset("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
_CYR = re.compile("[Ѐ-ӿ]")
_LAT = re.compile("[A-Za-z]")
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

MAX_N = 3
# Ограничение вклада одной n-граммы: одно казахское имя в русской фразе
# («Я живу в городе Қызылорда») не должно перевешивать остальной текст.
LLR_CLIP = 4.0
# Целое слово — более надёжное свидетельство, чем буквосочетание, поэтому его вклад может быть больше.
WORD_CLIP = 8.0


@dataclass(frozen=True)
class Detection:
    lang: str                 # "ru" | "kk" | "en" | "und" (в тексте нет букв)
    confidence: float         # 0..1
    probs: dict[str, float]   # распределение по трём языкам
    method: str               # "script" | "ngram" | "heuristic" | "none"


def script_counts(text: str) -> tuple[int, int, int]:
    """(кириллица, латиница, специфические казахские буквы)."""
    cyr = len(_CYR.findall(text))
    lat = len(_LAT.findall(text))
    kk = sum(1 for ch in text if ch in KK_SPECIFIC)
    return cyr, lat, kk


def cyrillic_ngrams(text: str) -> list[str]:
    """Признаки кириллического текста: символьные n-граммы с маркерами границ слова
    и сами слова целиком (признак «=слово»).

    Целые слова нужны для частотной лексики: триграммы не отличают казахское
    «рахмет» от русских слов с теми же буквосочетаниями, а слово целиком — отличает.
    """
    grams: list[str] = []
    for word in _WORD.findall(text.lower()):
        if not _CYR.search(word):
            continue
        padded = f" {word} "
        size = len(padded)
        for n in range(1, MAX_N + 1):
            for i in range(size - n + 1):
                gram = padded[i : i + n]
                if gram != " ":
                    grams.append(gram)
        if len(word) >= 3:
            grams.append("=" + word)
    return grams


@lru_cache(maxsize=1)
def _load_model() -> dict[str, float] | None:
    if not MODEL_PATH.exists():
        return None
    with MODEL_PATH.open(encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload["llr"]


def reload_model() -> None:
    _load_model.cache_clear()


def kk_score_heuristic(text: str) -> float:
    """P(kk) по доле специфических букв; используется без обученной модели."""
    cyr, _, kk = script_counts(text)
    if cyr == 0:
        return 0.5
    share = kk / cyr
    # В казахском тексте специфические буквы составляют в среднем 12–18 % букв,
    # в русском — практически 0 (кроме казахских имён собственных).
    return 1.0 / (1.0 + math.exp(-(share - 0.035) * 140.0))


def kk_score_ngram(text: str) -> float | None:
    """P(kk | кириллический текст) по n-граммной модели; None, если модели нет."""
    llr = _load_model()
    if llr is None:
        return None
    grams = cyrillic_ngrams(text)
    if not grams:
        return 0.5
    total = 0.0
    for gram in grams:
        value = llr.get(gram)
        if value is not None:
            clip = WORD_CLIP if gram[0] == "=" else LLR_CLIP
            total += max(-clip, min(clip, value))
    # Нормировка на число слов: уверенность не должна расти только из-за длины,
    # иначе на длинных текстах вероятность всегда 0 или 1.
    words = max(1, sum(1 for w in _WORD.findall(text) if _CYR.search(w)))
    scaled = total / math.sqrt(words)
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, scaled))))


def detect(text: str) -> Detection:
    cyr, lat, _ = script_counts(text)
    letters = cyr + lat
    if letters == 0:
        return Detection("und", 0.0, {"ru": 1 / 3, "kk": 1 / 3, "en": 1 / 3}, "none")

    lat_share = lat / letters
    # Письменность решается большинством слов: «I love Алматы and бешбармак» — английская фраза,
    # хотя кириллических букв в ней больше, чем латинских.
    words = _WORD.findall(text)
    cyr_words = sum(1 for word in words if _CYR.search(word))
    lat_words = sum(1 for word in words if not _CYR.search(word) and _LAT.search(word))
    if cyr == 0 or lat_share >= 0.85 or (lat_words > cyr_words and lat_words >= 3):
        confidence = min(1.0, 0.6 + 0.4 * lat_share)
        rest = (1.0 - confidence) / 2
        return Detection("en", confidence, {"en": confidence, "ru": rest, "kk": rest}, "script")

    p_kk = kk_score_ngram(text)
    method = "ngram"
    if p_kk is None:
        p_kk = kk_score_heuristic(text)
        method = "heuristic"

    # Доля латиницы — вероятность того, что это английский текст с вкраплениями.
    p_en = lat_share * 0.5 if lat_share > 0.5 else 0.0
    probs = {"kk": p_kk * (1 - p_en), "ru": (1 - p_kk) * (1 - p_en), "en": p_en}
    lang = max(probs, key=probs.get)
    return Detection(lang, probs[lang], probs, method)


def detect_lang(text: str, default: str = "ru") -> str:
    result = detect(text)
    return default if result.lang == "und" else result.lang
