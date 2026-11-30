"""Тесты веб-API: перевод, аккаунты, история, разграничение доступа."""

from __future__ import annotations

import json

from tests.conftest import TEST_EMAIL, TEST_PASSWORD, FakeManager, FakeTranslator


# ---------------------------------------------------------------- служебные маршруты


def test_health_and_info(client):
    assert client.get("/api/health").json() == {"status": "ok", "model": "ready", "error": None}
    info = client.get("/api/info").json()
    assert info["status"] == "ready"
    assert info["model"]["variants"] == ["joint", "base"]
    assert info["limits"]["max_chars"] == 500


def test_languages(client):
    codes = [lang["code"] for lang in client.get("/api/languages").json()["languages"]]
    assert codes == ["ru", "kk", "en"]


def test_model_still_loading_returns_503(make_client):
    client = make_client(FakeManager(None))
    assert client.get("/api/health").json()["model"] == "loading"
    response = client.post("/api/translate", json={"text": "Привет", "target_lang": "en"})
    assert response.status_code == 503


def test_model_load_error_is_reported(make_client):
    client = make_client(FakeManager(None, error="FileNotFoundError: нет весов"))
    response = client.post("/api/translate", json={"text": "Привет", "target_lang": "en"})
    assert response.status_code == 503
    assert "нет весов" in response.json()["detail"]


# ---------------------------------------------------------------- перевод


def test_translate_with_explicit_source(client):
    response = client.post("/api/translate", json={"text": "Привет, мир!", "source_lang": "ru", "target_lang": "kk"})
    assert response.status_code == 200
    body = response.json()
    assert body["translation"] == "[joint:ru>kk] Привет, мир!"
    assert body["source_lang"] == "ru" and body["target_lang"] == "kk"
    assert body["detected"] is None
    assert body["history_id"] is None  # гость: история не ведётся


def test_translate_detects_language(client):
    body = client.post("/api/translate", json={"text": "Бүгін ауа райы өте жақсы.", "target_lang": "ru"}).json()
    assert body["source_lang"] == "kk"
    assert body["detected"]["lang"] == "kk"
    body = client.post("/api/translate", json={"text": "The weather is nice today.", "target_lang": "ru"}).json()
    assert body["source_lang"] == "en"


def test_translate_keeps_paragraphs_and_splits_sentences(client):
    text = "Первое предложение. Второе предложение!\n\nНовый абзац."
    body = client.post("/api/translate", json={"text": text, "source_lang": "ru", "target_lang": "en"}).json()
    assert [s["source"] for s in body["segments"]] == ["Первое предложение.", "Второе предложение!", "Новый абзац."]
    assert "\n\n" in body["translation"]
    assert body["stats"]["sentences"] == 3


def test_translate_base_variant(client):
    body = client.post(
        "/api/translate", json={"text": "Привет", "source_lang": "ru", "target_lang": "en", "variant": "base"}
    ).json()
    assert body["variant"] == "base" and body["translation"].startswith("[base:")


def test_joint_variant_unavailable_without_adapter(make_client):
    client = make_client(FakeManager(FakeTranslator(with_adapter=False)))
    ok = client.post("/api/translate", json={"text": "Привет", "source_lang": "ru", "target_lang": "en"})
    assert ok.status_code == 200 and ok.json()["variant"] == "base"
    bad = client.post(
        "/api/translate", json={"text": "Привет", "source_lang": "ru", "target_lang": "en", "variant": "joint"}
    )
    assert bad.status_code == 400


def test_same_language_is_returned_unchanged(client):
    body = client.post("/api/translate", json={"text": "Привет, мир!", "target_lang": "ru"}).json()
    assert body["source_lang"] == body["target_lang"] == "ru"
    assert body["translation"] == "Привет, мир!"


def test_translate_validation(client):
    assert client.post("/api/translate", json={"text": "   ", "target_lang": "en"}).status_code == 422
    assert client.post("/api/translate", json={"text": "Привет", "target_lang": "de"}).status_code == 422
    assert client.post("/api/translate", json={"text": "Привет", "source_lang": "xx", "target_lang": "en"}).status_code == 422
    assert client.post("/api/translate", json={"text": "я" * 501, "target_lang": "en"}).status_code == 413


def test_detect_endpoint(client):
    assert client.post("/api/detect", json={"text": "Мен мектепке бардым"}).json()["lang"] == "kk"
    assert client.post("/api/detect", json={"text": "Я пошёл в школу"}).json()["lang"] == "ru"
    assert client.post("/api/detect", json={"text": "12345"}).json()["lang"] == "und"


def test_stream_emits_segments_in_order(client, auth):
    text = "Один. Два. Три. Четыре. Пять."
    with client.stream(
        "POST", "/api/translate/stream", json={"text": text, "source_lang": "ru", "target_lang": "en"}, headers=auth
    ) as response:
        assert response.status_code == 200
        events = [json.loads(line) for line in response.iter_lines() if line]
    assert events[0]["type"] == "meta" and events[0]["sentences"] == 5
    segments = [e for e in events if e["type"] == "segment"]
    assert [e["index"] for e in segments] == [0, 1, 2, 3, 4]
    done = events[-1]
    assert done["type"] == "done"
    assert done["translation"] == " ".join(f"[joint:ru>en] {s}" for s in ["Один.", "Два.", "Три.", "Четыре.", "Пять."])
    assert done["history_id"] is not None
    assert client.get("/api/history", headers=auth).json()["total"] == 1


# ---------------------------------------------------------------- аккаунты


def test_register_login_me(client):
    created = client.post("/api/auth/register", json={"email": "  New.User@Example.com ", "password": TEST_PASSWORD})
    assert created.status_code == 201
    assert created.json()["user"]["email"] == "new.user@example.com"

    login = client.post("/api/auth/login", json={"email": "NEW.user@example.com", "password": TEST_PASSWORD})
    assert login.status_code == 200
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {login.json()['token']}"})
    assert me.status_code == 200 and me.json()["email"] == "new.user@example.com"
    assert "password" not in json.dumps(me.json())


def test_duplicate_email_rejected(client, auth):
    response = client.post("/api/auth/register", json={"email": TEST_EMAIL.upper(), "password": TEST_PASSWORD})
    assert response.status_code == 409


def test_registration_validation(client):
    assert client.post("/api/auth/register", json={"email": "not-an-email", "password": TEST_PASSWORD}).status_code == 422
    assert client.post("/api/auth/register", json={"email": "a@b.kz", "password": "short"}).status_code == 422


def test_wrong_password_and_unknown_user_look_the_same(client, auth):
    wrong = client.post("/api/auth/login", json={"email": TEST_EMAIL, "password": "wrong-password-123"})
    unknown = client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "wrong-password-123"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_login_attempts_are_limited(client, auth):
    codes = [
        client.post("/api/auth/login", json={"email": TEST_EMAIL, "password": "bad-password-000"}).status_code
        for _ in range(12)
    ]
    assert 429 in codes and codes[0] == 401


def test_protected_routes_require_valid_token(client):
    assert client.get("/api/history").status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer not-a-token"}).status_code == 401


def test_passwords_are_stored_hashed(client, auth):
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from backend.db import User, get_engine

    with Session(get_engine()) as session:
        user = session.scalar(select(User))
        assert user.password_hash.startswith("$argon2")
        assert TEST_PASSWORD not in user.password_hash


# ---------------------------------------------------------------- история


def _translate(client, headers, text, target="en", **extra):
    payload = {"text": text, "source_lang": "ru", "target_lang": target, **extra}
    response = client.post("/api/translate", json=payload, headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def test_history_is_saved_for_signed_in_user(client, auth):
    first = _translate(client, auth, "Первый текст")
    second = _translate(client, auth, "Второй текст", target="kk")
    assert first["history_id"] and second["history_id"]

    page = client.get("/api/history", headers=auth).json()
    assert page["total"] == 2
    assert [item["source_text"] for item in page["items"]] == ["Второй текст", "Первый текст"]  # новые сверху
    assert page["items"][0]["target_lang"] == "kk"


def test_history_not_saved_when_disabled_or_same_language(client, auth):
    assert _translate(client, auth, "Не сохранять", save=False)["history_id"] is None
    same = client.post("/api/translate", json={"text": "Привет", "target_lang": "ru"}, headers=auth).json()
    assert same["history_id"] is None
    assert client.get("/api/history", headers=auth).json()["total"] == 0


def test_history_search_pagination_favorites(client, auth):
    for word in ["яблоко", "груша", "яблочный пирог", "слива"]:
        _translate(client, auth, word)
    found = client.get("/api/history", params={"q": "ябло"}, headers=auth).json()
    assert found["total"] == 2
    # Знаки % и _ в запросе — обычные символы, а не шаблон.
    assert client.get("/api/history", params={"q": "%"}, headers=auth).json()["total"] == 0

    page = client.get("/api/history", params={"limit": 2, "offset": 2}, headers=auth).json()
    assert page["total"] == 4 and len(page["items"]) == 2

    record_id = found["items"][0]["id"]
    starred = client.patch(f"/api/history/{record_id}", json={"favorite": True}, headers=auth)
    assert starred.status_code == 200 and starred.json()["favorite"] is True
    assert client.get("/api/history", params={"favorite": True}, headers=auth).json()["total"] == 1

    client.delete("/api/history", params={"keep_favorites": True}, headers=auth)
    assert client.get("/api/history", headers=auth).json()["total"] == 1
    client.delete("/api/history", headers=auth)
    assert client.get("/api/history", headers=auth).json()["total"] == 0


def test_history_is_private_between_users(client, auth):
    record_id = _translate(client, auth, "Секрет первого пользователя")["history_id"]
    other = client.post("/api/auth/register", json={"email": "other@example.com", "password": TEST_PASSWORD})
    other_headers = {"Authorization": f"Bearer {other.json()['token']}"}

    assert client.get("/api/history", headers=other_headers).json()["total"] == 0
    assert client.delete(f"/api/history/{record_id}", headers=other_headers).status_code == 404
    assert client.patch(f"/api/history/{record_id}", json={"favorite": True}, headers=other_headers).status_code == 404
    client.delete("/api/history", headers=other_headers)
    assert client.get("/api/history", headers=auth).json()["total"] == 1  # чужая очистка не затронула запись


def test_delete_single_record(client, auth):
    record_id = _translate(client, auth, "Удалить меня")["history_id"]
    assert client.delete(f"/api/history/{record_id}", headers=auth).status_code == 204
    assert client.delete(f"/api/history/{record_id}", headers=auth).status_code == 404


def test_delete_account_removes_history(client, auth):
    _translate(client, auth, "Текст перед удалением аккаунта")
    assert client.delete("/api/auth/me", headers=auth).status_code == 204
    assert client.get("/api/auth/me", headers=auth).status_code == 401

    from sqlalchemy import func, select
    from sqlalchemy.orm import Session

    from backend.db import TranslationRecord, get_engine

    with Session(get_engine()) as session:
        assert session.scalar(select(func.count()).select_from(TranslationRecord)) == 0


def test_manual_history_save_and_deduplication(client, auth):
    record = {"source_lang": "ru", "target_lang": "kk", "source_text": "Привет", "translated_text": "Сәлем"}
    first = client.post("/api/history", json=record, headers=auth)
    assert first.status_code == 201
    # Повторное сохранение того же перевода не создаёт вторую запись.
    second = client.post("/api/history", json={**record, "translated_text": "Сәлеметсіз бе"}, headers=auth)
    assert second.json()["id"] == first.json()["id"]
    page = client.get("/api/history", headers=auth).json()
    assert page["total"] == 1 and page["items"][0]["translated_text"] == "Сәлеметсіз бе"

    assert client.post("/api/history", json={**record, "target_lang": "ru"}, headers=auth).status_code == 422
    assert client.post("/api/history", json=record).status_code == 401


def test_repeated_translation_is_not_duplicated(client, auth):
    for _ in range(3):
        _translate(client, auth, "Один и тот же текст")
    assert client.get("/api/history", headers=auth).json()["total"] == 1


def test_translate_reports_protected_terms_and_accepts_confirmed_names(client):
    body = client.post(
        "/api/translate",
        json={"text": "Азат кітап оқып отыр.", "source_lang": "kk", "target_lang": "ru", "names": [" Азат ", "", "x" * 60]},
    )
    assert body.status_code == 200
    assert body.json()["terms"] == [] and body.json()["name_hints"] == []   # заглушка модели ничего не защищает
    too_many = client.post(
        "/api/translate", json={"text": "Сәлем", "source_lang": "kk", "target_lang": "ru", "names": ["а"] * 51}
    )
    assert too_many.status_code == 422


def test_stream_done_event_carries_terms_and_hints(client):
    with client.stream(
        "POST", "/api/translate/stream", json={"text": "Сәлем. Қалайсың?", "source_lang": "kk", "target_lang": "ru"}
    ) as response:
        events = [json.loads(line) for line in response.iter_lines() if line]
    assert events[-1]["type"] == "done"
    assert events[-1]["terms"] == [] and events[-1]["name_hints"] == []
