"""Зависимости обработчиков: текущий пользователь, модель, сессия БД."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from ai_engine.translator import Translator

from .db import User, get_db
from .security import decode_token

_bearer = HTTPBearer(auto_error=False)

Db = Annotated[Session, Depends(get_db)]


def optional_user(
    db: Db, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)] = None
) -> User | None:
    if credentials is None:
        return None
    user_id = decode_token(credentials.credentials)
    if user_id is None:
        return None
    return db.get(User, user_id)


def current_user(user: Annotated[User | None, Depends(optional_user)]) -> User:
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Требуется вход в аккаунт", headers={"WWW-Authenticate": "Bearer"}
        )
    return user


def get_translator(request: Request) -> Translator:
    manager = request.app.state.models
    translator = manager.get()
    if translator is None:
        detail = f"Модель не загрузилась: {manager.error}" if manager.error else "Модель ещё загружается, повторите через несколько секунд"
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail)
    return translator


OptionalUser = Annotated[User | None, Depends(optional_user)]
CurrentUser = Annotated[User, Depends(current_user)]
Engine = Annotated[Translator, Depends(get_translator)]
