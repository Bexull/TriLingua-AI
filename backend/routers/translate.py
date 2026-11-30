"""Перевод текста и определение языка."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from ai_engine import langid
from ai_engine.langs import LANGS
from ai_engine.textnorm import has_leading_dash, restore_typography
from ai_engine.translator import Translation, Translator

from ..config import get_settings
from ..db import User, get_engine, remember_translation
from ..deps import Db, Engine, OptionalUser
from ..schemas import DetectionOut, DetectRequest, SegmentOut, StatsOut, TermOut, TranslateRequest, TranslateResponse

router = APIRouter(prefix="/api", tags=["Перевод"])


def _check_length(text: str) -> None:
    limit = get_settings().max_chars
    if len(text) > limit:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"Текст длиннее {limit} символов. Разделите его на части."
        )


def _variant(translator: Translator, requested: str | None) -> str:
    if requested is None:
        return translator.default_variant
    if requested not in translator.variants:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "Дообученный адаптер не подключён: доступна только базовая модель NLLB-200.",
        )
    return requested


def _detection(result: langid.Detection | None) -> DetectionOut | None:
    if result is None:
        return None
    return DetectionOut(
        lang=result.lang, confidence=round(result.confidence, 4),
        probs={k: round(v, 4) for k, v in result.probs.items()}, method=result.method,
    )


def _save(db: Session, user: User | None, payload: TranslateRequest, result: Translation) -> int | None:
    if user is None or not payload.save or result.source_lang == result.target_lang:
        return None
    record = remember_translation(
        db, user_id=user.id, source_lang=result.source_lang, target_lang=result.target_lang,
        source_text=payload.text.strip(), translated_text=result.text.strip(), variant=result.variant,
        auto_detected=payload.source_lang == "auto", seconds=round(result.seconds, 3),
    )
    return record.id


@router.get("/languages")
def languages() -> dict:
    return {
        "languages": [
            {"code": lang.code, "nllb": lang.nllb, "native": lang.native, "name_ru": lang.name_ru,
             "name_kk": lang.name_kk, "name_en": lang.name_en}
            for lang in LANGS.values()
        ]
    }


@router.post("/detect", response_model=DetectionOut)
def detect(payload: DetectRequest) -> DetectionOut:
    _check_length(payload.text)
    return _detection(langid.detect(payload.text))


@router.post("/translate", response_model=TranslateResponse)
def translate(payload: TranslateRequest, translator: Engine, db: Db, user: OptionalUser) -> TranslateResponse:
    _check_length(payload.text)
    variant = _variant(translator, payload.variant)
    result = translator.translate(
        payload.text, payload.source_lang, payload.target_lang, variant=variant, names=payload.names
    )
    return TranslateResponse(
        translation=result.text,
        source_lang=result.source_lang,
        target_lang=result.target_lang,
        variant=result.variant,
        detected=_detection(result.detected),
        segments=[SegmentOut(source=s.source, target=s.target) for s in result.segments],
        stats=StatsOut(
            seconds=round(result.seconds, 3), sentences=len(result.segments),
            source_tokens=result.source_tokens, target_tokens=result.target_tokens,
        ),
        history_id=_save(db, user, payload, result),
        terms=[TermOut(source=t.source, target=t.target, kind=t.kind) for t in result.terms],
        name_hints=result.name_hints,
    )


def _groups(count: int) -> Iterator[range]:
    """Первые предложения отдаются по одному-два (быстрый отклик), дальше — пачками."""
    start, size = 0, 1
    while start < count:
        yield range(start, min(count, start + size))
        start += size
        size = min(8, size * 2)


@router.post("/translate/stream")
def translate_stream(payload: TranslateRequest, translator: Engine, user: OptionalUser) -> StreamingResponse:
    """Потоковый перевод: предложения отдаются по мере готовности (формат NDJSON).

    События: meta → segment × N → done (или error).
    """
    _check_length(payload.text)
    variant = _variant(translator, payload.variant)
    user_id = user.id if user else None

    def events() -> Iterator[str]:
        def line(event: dict) -> str:
            return json.dumps(event, ensure_ascii=False) + "\n"

        started = time.time()
        try:
            detection = None
            src = payload.source_lang
            if src == "auto":
                detection = translator.detect(payload.text)
                src = detection.lang if detection.lang != "und" else ("en" if payload.target_lang != "en" else "ru")
            prefix, segments = translator.segment(payload.text, src)
            detected = _detection(detection)
            yield line({
                "type": "meta", "source_lang": src, "target_lang": payload.target_lang, "variant": variant,
                "detected": detected.model_dump() if detected else None, "sentences": len(segments), "prefix": prefix,
            })
            if src == payload.target_lang:
                for index, segment in enumerate(segments):
                    shown = restore_typography(segment.text, src)
                    yield line({"type": "segment", "index": index, "source": shown, "target": shown,
                                "tail": segment.tail})
                yield line({"type": "done", "translation": payload.text, "history_id": None, "terms": [], "name_hints": [],
                            "stats": {"seconds": 0.0, "sentences": len(segments), "source_tokens": 0, "target_tokens": 0}})
                return

            targets: list[str] = []
            source_tokens = target_tokens = 0
            terms: list[dict] = []
            hints: list[str] = []
            # Имя, подтверждённое в одном предложении текста, считается именем и в остальных.
            names = set(payload.names)
            if getattr(translator, "terms", None) is not None and src == "kk":
                names |= translator.terms.confirmed_names([segment.text for segment in segments])
            for group in _groups(len(segments)):
                texts = [segments[i].text for i in group]
                details: dict = {}
                translated, n_src, n_tgt = translator.translate_sentences(
                    texts, src, payload.target_lang, variant=variant, leading_dash=has_leading_dash(payload.text),
                    names=names, details=details,
                )
                for item in details.get("terms", []):
                    entry = {"source": item.source, "target": item.target, "kind": item.kind}
                    if entry not in terms:
                        terms.append(entry)
                hints.extend(hint for hint in details.get("hints", []) if hint not in hints and hint not in names)
                source_tokens += n_src
                target_tokens += n_tgt
                for index, target in zip(group, translated):
                    targets.append(target)
                    yield line({"type": "segment", "index": index, "target": target, "tail": segments[index].tail,
                                "source": restore_typography(segments[index].text, src)})

            full = (prefix + "".join(t + s.tail for t, s in zip(targets, segments))).strip()
            seconds = time.time() - started
            history_id = None
            if user_id is not None and payload.save:
                with Session(get_engine(), expire_on_commit=False) as db:
                    history_id = remember_translation(
                        db, user_id=user_id, source_lang=src, target_lang=payload.target_lang,
                        source_text=payload.text.strip(), translated_text=full, variant=variant,
                        auto_detected=payload.source_lang == "auto", seconds=round(seconds, 3),
                    ).id
            yield line({
                "type": "done", "translation": full, "history_id": history_id, "terms": terms, "name_hints": hints,
                "stats": {"seconds": round(seconds, 3), "sentences": len(segments), "source_tokens": source_tokens,
                          "target_tokens": target_tokens},
            })
        except Exception as exc:  # noqa: BLE001 — ошибка должна дойти до клиента, поток уже начат
            yield line({"type": "error", "detail": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(events(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store",
                                                                                 "X-Accel-Buffering": "no"})
