"""История переводов пользователя."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import delete, func, or_, select

from ..db import TranslationRecord, remember_translation
from ..deps import CurrentUser, Db
from ..schemas import HistoryCreate, HistoryItem, HistoryPage, HistoryUpdate

router = APIRouter(prefix="/api/history", tags=["История"])


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@router.get("", response_model=HistoryPage)
def list_history(
    user: CurrentUser,
    db: Db,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
    q: Annotated[str | None, Query(max_length=200)] = None,
    favorite: bool | None = None,
) -> HistoryPage:
    conditions = [TranslationRecord.user_id == user.id]
    if q and q.strip():
        pattern = f"%{_escape_like(q.strip())}%"
        conditions.append(
            or_(
                TranslationRecord.source_text.ilike(pattern, escape="\\"),
                TranslationRecord.translated_text.ilike(pattern, escape="\\"),
            )
        )
    if favorite is not None:
        conditions.append(TranslationRecord.favorite == favorite)
    total = db.scalar(select(func.count()).select_from(TranslationRecord).where(*conditions)) or 0
    rows = db.scalars(
        select(TranslationRecord)
        .where(*conditions)
        .order_by(TranslationRecord.created_at.desc(), TranslationRecord.id.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    return HistoryPage(items=[HistoryItem.model_validate(row) for row in rows], total=total)


@router.post("", response_model=HistoryItem, status_code=status.HTTP_201_CREATED)
def add_record(payload: HistoryCreate, user: CurrentUser, db: Db) -> TranslationRecord:
    if payload.source_lang == payload.target_lang:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Языки источника и перевода совпадают")
    return remember_translation(
        db, user_id=user.id, source_lang=payload.source_lang, target_lang=payload.target_lang,
        source_text=payload.source_text.strip(), translated_text=payload.translated_text.strip(),
        variant=payload.variant, auto_detected=payload.auto_detected, seconds=round(payload.seconds, 3),
    )


def _own_record(db: Db, user: CurrentUser, record_id: int) -> TranslationRecord:
    record = db.get(TranslationRecord, record_id)
    # Чужая запись выглядит так же, как несуществующая: по ответу нельзя узнать, что она есть.
    if record is None or record.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Запись не найдена")
    return record


@router.patch("/{record_id}", response_model=HistoryItem)
def update_record(record_id: int, payload: HistoryUpdate, user: CurrentUser, db: Db) -> TranslationRecord:
    record = _own_record(db, user, record_id)
    record.favorite = payload.favorite
    db.commit()
    return record


@router.delete("/{record_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_record(record_id: int, user: CurrentUser, db: Db) -> None:
    db.delete(_own_record(db, user, record_id))
    db.commit()


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def clear_history(user: CurrentUser, db: Db, keep_favorites: bool = False) -> None:
    statement = delete(TranslationRecord).where(TranslationRecord.user_id == user.id)
    if keep_favorites:
        statement = statement.where(TranslationRecord.favorite.is_(False))
    db.execute(statement)
    db.commit()
