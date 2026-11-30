"""Тесты защиты названий, имён и реалий (без модели: проверяется подмена и обратная замена)."""

from __future__ import annotations

import pytest

from ai_engine.terms import Terms, decline_ru
from ai_engine.textnorm import normalize


@pytest.fixture(scope="module")
def terms() -> Terms:
    return Terms()


def protect(terms: Terms, text: str, tgt: str, src: str = "kk", **kwargs):
    return terms.protect(normalize(text, lang=src), src, tgt, **kwargs)


# ---------------------------------------------------------------- названия произведений


def test_title_becomes_numeric_placeholder_and_comes_back(terms):
    p = protect(terms, "Мен «Абай жолы» романын оқып жатырмын.", "ru")
    assert p.text == 'Мен "9001" романын оқып жатырмын.'
    assert [(a.source, a.target, a.kind) for a in p.applied] == [("Абай жолы", "Путь Абая", "title")]
    assert terms.restore("Я читаю роман «9001».", p) == "Я читаю роман «Путь Абая»."

    p = protect(terms, "Мен «Абай жолы» романын оқып жатырмын.", "en")
    assert terms.restore('I am reading the novel "9001".', p) == 'I am reading the novel "The Path of Abai".'


def test_unquoted_title_with_case_ending_gets_quotes(terms):
    p = protect(terms, "Мен Абай жолын оқыдым.", "ru")
    assert p.text == 'Мен "9001"-ды оқыдым.'
    assert terms.restore("Я читал 9001.", p) == "Я читал «Путь Абая»."


def test_title_typography_is_kept_in_the_target_language(terms):
    p = protect(terms, "«Қозы Көрпеш – Баян сұлу» — қазақ халқының эпосы.", "ru")
    assert terms.restore("«9001» — эпос казахского народа.", p) == "«Козы Корпеш — Баян сулу» — эпос казахского народа."


def test_two_titles_get_different_placeholders(terms):
    p = protect(terms, "«Абай жолы» мен «Қыз Жібек» — әйгілі шығармалар.", "en")
    assert '"9001"' in p.text and '"9002"' in p.text
    assert terms.restore('"9001" and "9002" are famous works.', p) == '"The Path of Abai" and "Kyz Zhibek" are famous works.'


def test_placeholder_avoids_numbers_already_in_the_text(terms):
    p = protect(terms, "9001 жылы «Абай жолы» романы шықты.", "ru")
    assert '"9002"' in p.text


def test_lost_placeholder_means_protection_failed(terms):
    p = protect(terms, "Мен «Абай жолы» романын оқып жатырмын.", "ru")
    assert terms.restore("Я читаю роман «Острый путь».", p) is None


def test_titles_work_from_russian_and_english_too(terms):
    p = protect(terms, "Я читаю роман «Путь Абая».", "kk", src="ru")
    assert terms.restore("Мен «9001» романын оқып жатырмын.", p) == "Мен «Абай жолы» романын оқып жатырмын."


# ---------------------------------------------------------------- люди и реалии


def test_person_is_substituted_in_the_target_language_with_kazakh_ending(terms):
    p = protect(terms, "Шоқан Уәлихановтың еңбектері әлемге танымал.", "ru")
    assert p.text == "Чокан Валиханов-тың еңбектері әлемге танымал."
    assert p.required == []          # подстановка не требует обратной замены
    p = protect(terms, "Шоқан Уәлихановтың еңбектері әлемге танымал.", "en")
    assert p.text.startswith("Shokan Valikhanov-тың")


def test_realia_including_sentence_initial_capital(terms):
    p = protect(terms, "Дастарқанда бешбармақ, бауырсақ және қымыз болды.", "en")
    assert p.text == "Дастарқанда beshbarmak, baursak және kumis болды."
    p = protect(terms, "Қымыз — ұлттық сусын.", "ru")
    assert p.text.startswith("Кумыс - ")
    p = protect(terms, "Ол домбырада ойнады.", "ru")
    assert p.text == "Ол домбра-да ойнады."


def test_silk_road_is_a_term_not_the_name_zhibek(terms):
    p = protect(terms, "Қазақстан арқылы Ұлы Жібек жолы өткен.", "en")
    assert "Great Silk Road" in p.text
    assert all(a.kind != "name" for a in p.applied)


# ---------------------------------------------------------------- двусмысленные имена


def test_name_in_the_middle_of_a_sentence_is_replaced_by_a_carrier(terms):
    p = protect(terms, "Кеше мен Жұлдызбен кездестім.", "ru")
    assert p.text == "Кеше мен Алинамен кездестім."
    assert terms.restore("Вчера я встретился с Алиной.", p) == "Вчера я встретился с Жулдыз."

    p = protect(terms, "Мен Азатпен бірге оқимын.", "ru")
    assert p.text == "Мен Антонмен бірге оқимын."
    assert terms.restore("Я учусь вместе с Антоном.", p) == "Я учусь вместе с Азатом."

    p = protect(terms, "Мен Азатпен бірге оқимын.", "en")
    assert terms.restore("I study with Anton.", p) == "I study with Azat."


def test_each_name_gets_its_own_carrier_of_the_same_gender(terms):
    p = protect(terms, "Кеше Азат пен Жұлдыз келді, ал Арман келмеді.", "ru")
    assert p.text == "Кеше Антон пен Алина келді, ал Олег келмеді."
    restored = terms.restore("Вчера пришли Антон и Алина, а Олег не пришёл.", p)
    assert restored == "Вчера пришли Азат и Жулдыз, а Арман не пришёл."


def test_sentence_initial_name_needs_a_cue(terms):
    # Без признаков — только подсказка: «Бақыт деген не?» значит «Что такое счастье?»
    p = protect(terms, "Бақыт деген не?", "ru")
    assert p.text == "Бақыт деген не?" and p.hints == ["Бақыт"] and not p.applied

    assert protect(terms, "Азат кітап оқып отыр.", "ru").hints == ["Азат"]
    # Признаки: фамилия, второе имя через союз, обращение.
    assert protect(terms, "Азат Сәрсенбаев кітап оқып отыр.", "ru").text.startswith("Антон Сәрсенбаев")
    assert protect(terms, "Бақыт пен Арман мектепке барды.", "en").text == "Антон пен Олег мектепке барды."
    assert protect(terms, "Азат, сен қайдасың?", "en").text == "Антон, сен қайдасың?"


def test_another_name_in_the_sentence_is_a_cue(terms):
    p = protect(terms, "Қуаныш дүкенге кетті, ал Айгүл үйде қалды.", "ru")
    assert p.text == "Антон дүкенге кетті, ал Алина үйде қалды." and not p.hints


def test_confirmed_names_are_protected_at_sentence_start(terms):
    sentences = [normalize(s, lang="kk") for s in ["Менің атым Азат.", "Азат кітап оқып отыр."]]
    confirmed = terms.confirmed_names(sentences)
    assert confirmed == {"Азат"}
    p = terms.protect(sentences[1], "kk", "ru", confirmed=confirmed)
    assert p.text == "Антон кітап оқып отыр." and not p.hints
    # То же — если имя подтвердил пользователь.
    assert protect(terms, "Азат кітап оқып отыр.", "en", confirmed={"Азат"}).text == "Антон кітап оқып отыр."


def test_common_words_are_left_alone(terms):
    for text in ["Мен бақытты адаммын.", "Бұл азат ел.", "Аспанда жұлдыз көп.", "Армандай әдемі қала."]:
        p = protect(terms, text, "ru")
        assert p.text == normalize(text, lang="kk") and not p.applied and not p.hints


def test_names_are_protected_only_for_kazakh_source(terms):
    p = protect(terms, "Вчера пришли Азат и Жулдыз.", "kk", src="ru")
    assert p.text == "Вчера пришли Азат и Жулдыз." and not p.applied


def test_carrier_already_present_in_the_text_is_not_reused(terms):
    p = protect(terms, "Кеше Антон мен Азат келді.", "ru")
    assert p.text == "Кеше Антон мен Олег келді."


def test_lost_carrier_means_protection_failed(terms):
    p = protect(terms, "Мен Азатпен бірге оқимын.", "ru")
    assert terms.restore("Я учусь вместе со свободой.", p) is None


# ---------------------------------------------------------------- русские окончания


@pytest.mark.parametrize(
    ("name", "gender", "ending", "expected"),
    [
        ("Азат", "m", "", "Азат"), ("Азат", "m", "а", "Азата"), ("Азат", "m", "ом", "Азатом"), ("Азат", "m", "е", "Азате"),
        ("Куаныш", "m", "ом", "Куанышем"),     # после шипящей
        ("Абай", "m", "а", "Абая"), ("Абай", "m", "ом", "Абаем"),
        ("Адиль", "m", "ом", "Адиль"),          # не склоняем то, в чём не уверены
        ("Дана", "f", "ы", "Даны"), ("Дана", "f", "ой", "Даной"), ("Дана", "f", "у", "Дану"),
        ("Дария", "f", "ы", "Дарии"), ("Дария", "f", "у", "Дарию"), ("Дария", "f", "ой", "Дарией"),
        ("Жулдыз", "f", "ой", "Жулдыз"), ("Айгуль", "f", "ы", "Айгуль"), ("Сауле", "f", "е", "Сауле"),
    ],
)
def test_russian_declension_is_transferred(name, gender, ending, expected):
    assert decline_ru(name, gender, ending) == expected


def test_glossary_is_reloaded_when_the_file_changes(tmp_path):
    extra = tmp_path / "glossary.tsv"
    custom = Terms(extra=extra)
    assert not custom.protect("Мен «Ақ кеме» кітабын оқыдым.", "kk", "ru").applied
    extra.write_text("Ақ кеме\tБелый пароход\tThe White Ship\ttitle\n", encoding="utf-8")
    p = custom.protect(normalize("Мен «Ақ кеме» кітабын оқыдым."), "kk", "ru")
    assert [(a.source, a.target) for a in p.applied] == [("Ақ кеме", "Белый пароход")]
