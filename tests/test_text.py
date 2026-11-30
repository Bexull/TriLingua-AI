"""Тесты обработки текста: нормализация, разбиение на предложения, определение языка."""

from __future__ import annotations

import pytest

from ai_engine import langid
from ai_engine.segment import split_long, split_sentences, split_text
from ai_engine.textnorm import dedup_key, fix_homoglyphs, normalize, restore_typography

# ---------------------------------------------------------------- нормализация


def test_punctuation_is_mapped_to_what_the_model_knows():
    assert normalize("Он сказал: «Привет!» — и ушёл.") == 'Он сказал: "Привет!" - и ушёл.'
    assert normalize("Don’t worry — it’s “fine”…") == "Don't worry - it's \"fine\"..."
    assert normalize("В 1990–1995 годах") == "В 1990-1995 годах"


def test_tenge_sign_becomes_a_word_in_the_text_language():
    assert normalize("Цена 5000 ₸", lang="ru") == "Цена 5000 тенге"
    assert normalize("Бағасы 5000₸", lang="kk") == "Бағасы 5000 теңге"
    assert normalize("Price: 5000 ₸", lang="en") == "Price: 5000 tenge"


def test_invisible_characters_and_spaces():
    assert normalize("  при­вет​, мир \n ") == "привет, мир"
    assert normalize("строка 1  \n\n  строка 2", keep_newlines=True) == "строка 1\n\nстрока 2"


def test_homoglyphs_are_repaired_only_inside_mixed_words():
    assert fix_homoglyphs("Қaзaқстaн") == "Қазақстан"       # латинская «a» внутри кириллицы
    assert fix_homoglyphs("бiлiм") == "білім"               # латинская «i» вместо казахской «і»
    assert fix_homoglyphs("Сhina") == "China"               # кириллическая «С» в английском слове
    for untouched in ("iPhone", "Wi-Fi", "e-үкімет", "COVID-тің", "USB-кабель", "pH"):
        assert fix_homoglyphs(untouched) == untouched


def test_typography_is_restored_for_russian_and_kazakh_only():
    assert restore_typography('Он написал "Евгения Онегина" - роман в стихах.', "ru") == (
        "Он написал «Евгения Онегина» — роман в стихах."
    )
    assert restore_typography("- Сәлем!\n- Қалайсың?", "kk", leading_dash=True) == "— Сәлем!\n— Қалайсың?"
    assert restore_typography('He said "hi" - and left.', "en") == 'He said "hi" - and left.'
    # Непарные кавычки и диапазоны чисел не трогаются.
    assert restore_typography('Экран 5" и 1990-1995 годы', "ru") == 'Экран 5" и 1990-1995 годы'


def test_normalization_round_trip_keeps_meaning():
    original = "«Қазақстан» — тәуелсіз мемлекет."
    assert restore_typography(normalize(original), "kk") == original


def test_dedup_key_ignores_case_and_punctuation():
    assert dedup_key("Привет, мир!") == dedup_key("привет мир")
    assert dedup_key("Привет, мир!") != dedup_key("Привет, мор!")


# ---------------------------------------------------------------- разбиение на предложения


def sentences(text: str) -> list[str]:
    return [segment.text for segment in split_text(text)[1]]


def test_basic_sentence_boundaries():
    assert sentences("Привет! Как дела? Всё хорошо.") == ["Привет!", "Как дела?", "Всё хорошо."]
    assert sentences("Бүгін ауа райы жақсы. Мен мектепке бардым!") == ["Бүгін ауа райы жақсы.", "Мен мектепке бардым!"]


@pytest.mark.parametrize(
    "text",
    [
        "Я живу в г. Алматы, на ул. Абая, д. 5.",
        "А. С. Пушкин родился в 1799 г. в Москве.",
        "Ол б.з.д. 500 ж. өмір сүрген.",
        "Dr. Smith went to the U.S. in 2020.",
        "See Fig. 3 and No. 5 for details, e.g. the table.",
        "Цена 3.14 руб. за штуку.",
        "Это т.е. рядом с центром и т.д. и т.п.",
    ],
)
def test_abbreviations_do_not_split(text):
    assert sentences(text) == [text]


def test_ordinary_words_that_look_like_abbreviations_still_split():
    assert sentences("He said no. Then he left.") == ["He said no.", "Then he left."]
    assert sentences("Бұл менің үй. Ол үлкен.") == ["Бұл менің үй.", "Ол үлкен."]


def test_direct_speech_stays_with_the_author_words():
    assert sentences("«Не знаю!» — ответила она. — А ты?") == ["«Не знаю!» — ответила она.", "— А ты?"]


def test_text_is_restored_exactly_from_segments():
    text = "Первая строка.\nВторая без точки\n\nНовый абзац.   Два пробела.\n"
    prefix, segments = split_text(text)
    assert prefix + "".join(s.text + s.tail for s in segments) == text


def test_long_sentence_is_cut_at_soft_boundaries():
    parts = split_long("один, два, три; четыре пять шесть семь, восемь девять: десять", lambda t: len(t) > 25)
    assert all(len(part) <= 25 for part in parts)
    assert " ".join(parts).replace("  ", " ") == "один, два, три; четыре пять шесть семь, восемь девять: десять"


def test_empty_and_whitespace_input():
    assert split_sentences("") == []
    assert sentences("   \n  ") == []


# ---------------------------------------------------------------- определение языка


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Сегодня в Алматы прошла международная конференция.", "ru"),
        ("Бүгін Алматыда халықаралық конференция өтті.", "kk"),
        ("An international conference was held in Almaty today.", "en"),
        ("Мен мектепке бардым", "kk"),          # казахская фраза без единой специфической буквы
        ("Я пошёл в школу", "ru"),
        ("Я живу в городе Қызылорда", "ru"),    # казахское название не делает фразу казахской
        ("iPhone 15 Pro купить в Алматы", "ru"),
        ("Hello", "en"),
    ],
)
def test_language_detection(text, expected):
    assert langid.detect(text).lang == expected


def test_text_without_letters_is_undetermined():
    result = langid.detect("12 345 — 67,8 %")
    assert result.lang == "und" and result.method == "none"
    assert langid.detect_lang("12345", default="ru") == "ru"


def test_detection_reports_probabilities():
    result = langid.detect("Қазақстан Республикасының астанасы")
    assert result.lang == "kk"
    assert abs(sum(result.probs.values()) - 1.0) < 1e-6
    assert result.confidence == pytest.approx(result.probs["kk"])


def test_heuristic_fallback_without_model(monkeypatch):
    monkeypatch.setattr(langid, "_load_model", lambda: None)
    assert langid.detect("Бүгін ауа райы өте жақсы болды").lang == "kk"
    assert langid.detect("Сегодня была очень хорошая погода").lang == "ru"
    assert langid.detect("Бүгін ауа райы өте жақсы болды").method == "heuristic"


def test_space_before_punctuation_is_removed():
    assert restore_typography("Сәлем !", "kk") == "Сәлем!"
    assert restore_typography("Hello , world .", "en") == "Hello, world."
    assert restore_typography("Версия 2 .5 и адрес example .com", "ru") == "Версия 2 .5 и адрес example .com"


def test_list_bullets_stay_hyphens_unless_source_had_dashes():
    assert restore_typography("- нан\n- сүт", "kk") == "- нан\n- сүт"
    assert restore_typography("- Сәлем!", "kk", leading_dash=True) == "— Сәлем!"


def test_all_caps_detection():
    from ai_engine.textnorm import is_all_caps

    assert is_all_caps("ДОБРО ПОЖАЛОВАТЬ В КАЗАХСТАН")
    assert is_all_caps("ВНИМАНИЕ!")
    assert not is_all_caps("НАТО")                 # короткое слово — аббревиатура
    assert not is_all_caps("Добро пожаловать")
    assert not is_all_caps("12 345")


def test_mostly_english_sentence_with_cyrillic_names_is_english():
    assert langid.detect("I love Алматы and бешбармак").lang == "en"
    assert langid.detect("iPhone 15 Pro купить в Алматы").lang == "ru"
    assert langid.detect("COVID-19 пандемиясы").lang == "kk"
