"""Общие заготовки тестов: приложение с временной базой данных и моделью-заглушкой.

Заглушка вместо нейросети нужна, чтобы тесты API шли за секунды и не требовали
загруженных весов. Настоящая модель проверяется отдельно (tests/test_model.py).
"""

from __future__ import annotations

import os

import pytest

from ai_engine import langid
from ai_engine.segment import split_text
from ai_engine.textnorm import normalize
from ai_engine.translator import BASE, JOINT, TranslatedSegment, Translation


class FakeTranslator:
    """Повторяет интерфейс Translator; «перевод» — пометка языка перед предложением."""

    def __init__(self, with_adapter: bool = True) -> None:
        self.variants = [JOINT, BASE] if with_adapter else [BASE]
        self.default_variant = self.variants[0]

    def info(self) -> dict:
        return {"model": "fake", "adapter": "fake-adapter" if JOINT in self.variants else None, "device": "cpu",
                "vocab_size": 100, "compact_vocab": True, "base_parameters": 1000, "adapter_parameters": 10,
                "variants": self.variants, "default_variant": self.default_variant, "num_beams": 1,
                "languages": ["ru", "kk", "en"], "load_seconds": 0.0}

    def detect(self, text: str) -> langid.Detection:
        return langid.detect(text)

    def segment(self, text: str, lang: str | None = None):
        return split_text(normalize(text, keep_newlines=True, lang=lang))

    terms = None  # словарь названий в заглушке не используется

    def translate_sentences(self, sentences, src, tgt, *, variant=None, beams=None, on_progress=None,
                            leading_dash=False, names=None, details=None):
        variant = variant or self.default_variant
        return [f"[{variant}:{src}>{tgt}] {s}" for s in sentences], len(sentences), len(sentences)

    def translate(self, text, src, tgt, *, variant=None, beams=None, on_progress=None, names=None) -> Translation:
        detection = None
        if src == "auto":
            detection = self.detect(text)
            src = detection.lang if detection.lang != "und" else "ru"
        variant = variant or self.default_variant
        prefix, segments = self.segment(text)
        if src == tgt:
            return Translation(text=text, source_lang=src, target_lang=tgt, variant=variant, detected=detection,
                               segments=[TranslatedSegment(s.text, s.text, s.tail) for s in segments])
        targets, n_src, n_tgt = self.translate_sentences([s.text for s in segments], src, tgt, variant=variant)
        parts = [TranslatedSegment(s.text, t, s.tail) for s, t in zip(segments, targets)]
        return Translation(text=(prefix + "".join(p.target + p.tail for p in parts)).strip(), source_lang=src,
                           target_lang=tgt, variant=variant, segments=parts, source_tokens=n_src, target_tokens=n_tgt,
                           seconds=0.01, detected=detection)


class FakeManager:
    def __init__(self, translator=None, error: str | None = None) -> None:
        self.translator = translator
        self.error = error

    @property
    def status(self) -> str:
        return "ready" if self.translator else ("error" if self.error else "loading")

    def start(self) -> None:
        pass

    def get(self, timeout: float = 0.0):
        return self.translator


@pytest.fixture()
def make_client(tmp_path, monkeypatch):
    """Фабрика тестовых клиентов: каждому тесту — своя пустая база."""
    from fastapi.testclient import TestClient

    # По умолчанию — временная SQLite. Чтобы прогнать те же тесты на PostgreSQL:
    #   TRILINGUA_TEST_DATABASE_URL=postgresql+psycopg://user:password@host/dbname pytest
    external = os.environ.get("TRILINGUA_TEST_DATABASE_URL")
    monkeypatch.setenv("TRILINGUA_DATABASE_URL", external or f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("TRILINGUA_SECRET_KEY", "test-secret-key-for-unit-tests-only-0123456789")
    monkeypatch.setenv("TRILINGUA_MAX_CHARS", "500")

    from backend import config, db, security

    config.get_settings.cache_clear()
    db.reset_engine()
    security.auth_limiter.reset()
    if external:
        db.Base.metadata.drop_all(db.get_engine())  # каждому тесту — пустая база

    from backend.main import create_app

    clients = []

    def factory(manager=None):
        app = create_app(config.get_settings(), manager or FakeManager(FakeTranslator()))
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return client

    yield factory

    for client in clients:
        client.__exit__(None, None, None)
    db.reset_engine()
    config.get_settings.cache_clear()
    os.environ.pop("TRILINGUA_DATABASE_URL", None)


@pytest.fixture()
def client(make_client):
    return make_client()


# Учётные данные, которые существуют только во временной тестовой базе.
TEST_EMAIL = "tester@example.com"
TEST_PASSWORD = "unit-test-passphrase"


@pytest.fixture()
def auth(client):
    """Регистрирует тестового пользователя и возвращает заголовки авторизации."""
    response = client.post("/api/auth/register", json={"email": TEST_EMAIL, "password": TEST_PASSWORD, "name": "Тест"})
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['token']}"}
