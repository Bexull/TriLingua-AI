"""Проверка настоящей модели (долго: загружаются веса).

По умолчанию пропускается. Запуск:
    TRILINGUA_MODEL_TESTS=1 pytest tests/test_model.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts" / "models" / "nllb-ru-kk-en"
ADAPTER = ROOT / "artifacts" / "models" / "joint-lora" / "best"

pytestmark = pytest.mark.skipif(
    os.environ.get("TRILINGUA_MODEL_TESTS") != "1" or not (MODEL / "config.json").exists(),
    reason="нужны веса модели и TRILINGUA_MODEL_TESTS=1",
)


@pytest.fixture(scope="module")
def translator():
    from ai_engine.translator import Translator

    adapter = str(ADAPTER) if (ADAPTER / "adapter_config.json").exists() else None
    return Translator(str(MODEL), adapter, device=os.environ.get("TRILINGUA_DEVICE", "cpu"), num_beams=2)


SAMPLES = {
    "ru": "Сегодня в Алматы прошла международная конференция по искусственному интеллекту.",
    "kk": "Бүгін Алматыда жасанды интеллект бойынша халықаралық конференция өтті.",
    "en": "An international conference on artificial intelligence was held in Almaty today.",
}


@pytest.mark.parametrize(
    ("src", "tgt"), [("ru", "kk"), ("kk", "ru"), ("en", "kk"), ("kk", "en"), ("ru", "en"), ("en", "ru")]
)
def test_every_direction_answers_in_the_target_language(translator, src, tgt):
    from ai_engine import langid

    result = translator.translate(SAMPLES[src], src, tgt)
    assert result.text and result.text != SAMPLES[src]
    assert langid.detect(result.text).lang == tgt
    assert "Алматы" in result.text or "Almaty" in result.text


def test_auto_detection_and_structure_are_preserved(translator):
    text = "Привет! Это первый абзац.\n\n2024\nЭто второй абзац — с тире и «кавычками»."
    result = translator.translate(text, "auto", "en")
    assert result.source_lang == "ru"
    assert result.text.count("\n") == text.count("\n")       # абзацы на месте
    assert "2024" in result.text.split("\n")                  # строка без букв не «переводится»
    assert "<unk>" not in result.text


def test_typography_of_russian_output(translator):
    result = translator.translate('He said: "Everything will be fine" - and smiled.', "en", "ru")
    assert "«" in result.text and "»" in result.text
    assert " - " not in result.text


def test_same_language_returns_text_unchanged(translator):
    result = translator.translate("Қазақстан — тәуелсіз мемлекет.", "auto", "kk")
    assert result.source_lang == result.target_lang == "kk"
    assert result.text == "Қазақстан — тәуелсіз мемлекет."


def test_base_and_joint_variants(translator):
    if "joint" not in translator.variants:
        pytest.skip("адаптер не подключён")
    joint = translator.translate(SAMPLES["en"], "en", "kk", variant="joint")
    base = translator.translate(SAMPLES["en"], "en", "kk", variant="base")
    assert joint.variant == "joint" and base.variant == "base"
    assert joint.text and base.text


def test_long_text_is_split_not_truncated(translator):
    sentence = "Машинный перевод помогает людям понимать друг друга."
    result = translator.translate(" ".join([sentence] * 30), "ru", "en")
    assert len(result.segments) == 30
    assert all(segment.target for segment in result.segments)


def test_compact_vocabulary_round_trip(translator):
    codec = translator.codec
    if codec.trim is None:
        pytest.skip("модель с полным словарём")
    for text, lang in [("Қазақстан Республикасының Тәуелсіздік күні", "kk"), ("Съешь ещё этих мягких булок", "ru"),
                       ("The quick brown fox jumps over the lazy dog", "en")]:
        ids = codec.tokenize([text], lang)[0]
        assert codec.unk_id not in ids
        assert max(ids) < codec.vocab_size
        assert codec.decode([ids])[0] == text


# ---------------------------------------------------------------- названия и имена (ai_engine/terms.py)


def test_book_title_is_not_translated_word_by_word(translator):
    """«Абай жолы» — «Путь Абая», а не «Острый путь» / "The Easy Way"."""
    text = "Мен «Абай жолы» романын оқып жатырмын."
    ru = translator.translate(text, "kk", "ru")
    en = translator.translate(text, "kk", "en")
    assert "«Путь Абая»" in ru.text
    assert '"The Path of Abai"' in en.text
    assert [(t.source, t.target) for t in ru.terms] == [("Абай жолы", "Путь Абая")]


def test_names_that_are_also_common_words_stay_names(translator):
    ru = translator.translate("Кеше Азат пен Бақыт келді.", "kk", "ru").text
    en = translator.translate("Кеше Азат пен Бақыт келді.", "kk", "en").text
    assert "Азат" in ru and "Бакыт" in ru and "счасть" not in ru.lower() and "свобод" not in ru.lower()
    assert "Azat" in en and "Bakyt" in en and "Happiness" not in en and "Freedom" not in en


def test_russian_case_ending_is_carried_over_to_the_name(translator):
    assert "Азатом" in translator.translate("Мен Азатпен бірге жұмыс істеймін.", "kk", "ru").text


def test_name_confirmed_earlier_in_the_text_or_by_the_user(translator):
    text = "Менің атым Азат. Азат кітап оқып отыр."
    assert translator.translate(text, "kk", "en").text.count("Azat") == 2
    single = "Азат кітап оқып отыр."
    unsure = translator.translate(single, "kk", "en")
    assert unsure.name_hints == ["Азат"]
    assert "Azat" in translator.translate(single, "kk", "en", names=["Азат"]).text


def test_common_words_are_still_translated(translator):
    assert "счасть" in translator.translate("Бақыт деген не?", "kk", "ru").text.lower()
    assert "свобод" in translator.translate("Бұл азат ел.", "kk", "ru").text.lower()
