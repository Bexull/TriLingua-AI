"""Тесты исследовательской части: сэмплирование направлений, чтение данных, упаковка батчей."""

from __future__ import annotations

import json
import math
from collections import Counter

import pytest

from research.data import describe, load_pairs
from research.sampling import DirectionSampler
from research.train_joint import lr_factor, pack_by_tokens

SIZES = {"ru-en": 400_000, "en-ru": 400_000, "kk-ru": 70_000, "ru-kk": 70_000, "en-kk": 30_000, "kk-en": 30_000}


# ---------------------------------------------------------------- сэмплирование


def test_proportional_and_uniform_are_the_two_extremes():
    proportional = DirectionSampler(SIZES, strategy="proportional").probabilities()
    uniform = DirectionSampler(SIZES, strategy="uniform").probabilities()
    assert proportional["ru-en"] == pytest.approx(0.4)
    assert proportional["en-kk"] == pytest.approx(0.03)
    assert all(p == pytest.approx(1 / 6) for p in uniform.values())


def test_temperature_formula():
    sampler = DirectionSampler(SIZES, strategy="temperature", temperature=5.0)
    probs = sampler.probabilities()
    weights = {name: size ** (1 / 5.0) for name, size in SIZES.items()}
    total = sum(weights.values())
    for name in SIZES:
        assert probs[name] == pytest.approx(weights[name] / total)
    assert sum(probs.values()) == pytest.approx(1.0)


def test_higher_temperature_gives_more_to_low_resource_directions():
    share = lambda t: DirectionSampler(SIZES, strategy="temperature", temperature=t).probabilities()["en-kk"]  # noqa: E731
    assert share(1) < share(2) < share(5) < share(100) < 1 / 6 + 1e-9


def test_dynamic_schedule_moves_from_start_to_end_temperature():
    sampler = DirectionSampler(SIZES, strategy="dynamic", temperature=1.0, temperature_end=5.0, warmup_steps=1000)
    assert sampler.current_temperature(0) == pytest.approx(1.0)
    assert sampler.current_temperature(500) == pytest.approx(3.0)
    assert sampler.current_temperature(1000) == pytest.approx(5.0)
    assert sampler.current_temperature(10_000) == pytest.approx(5.0)
    early, late = sampler.probabilities(0)["kk-en"], sampler.probabilities(1000)["kk-en"]
    assert late > early * 3  # доля малоресурсного направления выросла в несколько раз


def test_loss_aware_correction_favours_harder_directions():
    sampler = DirectionSampler(SIZES, strategy="dynamic", temperature=5.0, temperature_end=5.0, loss_gamma=1.0)
    baseline = sampler.probabilities(0)
    for name in SIZES:
        sampler.update_loss(name, 3.0 if name == "ru-kk" else 1.5)
    adjusted = sampler.probabilities(0)
    assert adjusted["ru-kk"] > baseline["ru-kk"]
    assert adjusted["ru-en"] < baseline["ru-en"]
    assert sum(adjusted.values()) == pytest.approx(1.0)


def test_loss_correction_waits_until_every_direction_was_observed():
    sampler = DirectionSampler(SIZES, strategy="dynamic", temperature=5.0, temperature_end=5.0, loss_gamma=1.0)
    baseline = sampler.probabilities(0)
    sampler.update_loss("ru-kk", 9.0)
    assert sampler.probabilities(0) == baseline
    sampler.update_loss("ru-kk", math.nan)  # нечисловые потери игнорируются
    assert sampler.losses["ru-kk"] == 9.0


def test_sampling_follows_probabilities_and_is_reproducible():
    make = lambda: DirectionSampler(SIZES, strategy="temperature", temperature=5.0, seed=7)  # noqa: E731
    first, second = make().sample(20_000), make().sample(20_000)
    assert first == second
    observed = Counter(first)
    for name, p in make().probabilities().items():
        assert observed[name] / 20_000 == pytest.approx(p, abs=0.015)


def test_sampler_state_survives_save_and_load():
    sampler = DirectionSampler(SIZES, strategy="dynamic", temperature=1.0, temperature_end=5.0, loss_gamma=0.5, seed=3)
    sampler.sample(100)
    sampler.update_loss("kk-ru", 2.0)
    state = json.loads(json.dumps(sampler.state_dict()))  # состояние должно сериализоваться
    restored = DirectionSampler(SIZES, strategy="dynamic", temperature=1.0, temperature_end=5.0, loss_gamma=0.5, seed=99)
    restored.load_state_dict(state)
    assert restored.sample(50) == sampler.sample(50)
    assert restored.losses == sampler.losses


def test_unknown_strategy_and_empty_data_are_rejected():
    with pytest.raises(ValueError):
        DirectionSampler(SIZES, strategy="magic")
    with pytest.raises(ValueError):
        DirectionSampler({"ru-en": 0})


# ---------------------------------------------------------------- батчи и расписание


def test_batches_respect_token_budget():
    lengths = [3, 5, 5, 8, 12, 20, 20, 40, 64, 120]
    batches = pack_by_tokens(lengths, lambda n: n, max_tokens=128, max_sentences=16)
    assert [n for batch in batches for n in batch] == lengths
    for batch in batches:
        assert len(batch) * max(batch) <= 128 or len(batch) == 1


def test_batch_sentence_limit():
    batches = pack_by_tokens([1] * 10, lambda n: n, max_tokens=1000, max_sentences=4)
    assert [len(batch) for batch in batches] == [4, 4, 2]


def test_learning_rate_schedule():
    assert lr_factor(0, 100, 1000, 0.05) == pytest.approx(0.01)
    assert lr_factor(99, 100, 1000, 0.05) == pytest.approx(1.0)
    assert lr_factor(1000, 100, 1000, 0.05) == pytest.approx(0.05)
    values = [lr_factor(step, 100, 1000, 0.05) for step in range(100, 1001, 50)]
    assert values == sorted(values, reverse=True)


# ---------------------------------------------------------------- чтение данных


def test_load_pairs_from_jsonl_both_directions(tmp_path):
    path = tmp_path / "pairs.jsonl"
    rows = [
        {"source_lang": "kk", "target_lang": "ru", "source_text": "Сәлем", "target_text": "Привет"},
        {"source_lang": "en", "target_lang": "kk", "source_text": "Hello", "target_text": "Сәлем"},
        {"source_lang": "ru", "target_lang": "ru", "source_text": "одинаковые языки", "target_text": "пропуск"},
        {"source_lang": "en", "target_lang": "ru", "source_text": "  ", "target_text": "пустой источник"},
    ]
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    pairs = load_pairs(path, bidirectional=True)
    assert pairs[("kk", "ru")] == [("Сәлем", "Привет")]
    assert pairs[("ru", "kk")] == [("Привет", "Сәлем")]
    assert describe(pairs) == {"ru-kk": 1, "kk-ru": 1, "en-kk": 1, "kk-en": 1, "ru-en": 0, "en-ru": 0}


def test_load_pairs_from_csv_with_split_and_language_aliases(tmp_path):
    path = tmp_path / "corpus.csv"
    path.write_text(
        "source_lang,target_lang,source_text,target_text,split\n"
        'rus_Cyrl,kaz_Cyrl,"Привет, мир",Сәлем әлем,train\n'
        "eng_Latn,rus_Cyrl,Hello,Привет,test\n"
        "KZ,EN,Сәлем,Hello,train\n",
        encoding="utf-8",
    )
    train = load_pairs(path, bidirectional=False, split="train")
    assert train[("ru", "kk")] == [("Привет, мир", "Сәлем әлем")]
    assert train[("kk", "en")] == [("Сәлем", "Hello")]
    assert ("en", "ru") not in train
    assert load_pairs(path, bidirectional=False, split="test")[("en", "ru")] == [("Hello", "Привет")]


def test_missing_columns_are_reported(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="обязательных колонок"):
        load_pairs(path, bidirectional=False)
