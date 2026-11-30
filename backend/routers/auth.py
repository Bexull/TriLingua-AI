"""Регистрация и вход."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from ..db import User
from ..deps import CurrentUser, Db
from ..schemas import AuthResponse, LoginRequest, RegisterRequest, UserOut
from ..security import auth_limiter, create_token, hash_password, verify_dummy, verify_password

router = APIRouter(prefix="/api/auth", tags=["Аккаунт"])


def _throttle(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    if not auth_limiter.allow(client):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Слишком много попыток. Повторите через несколько минут.")


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, request: Request, db: Db) -> AuthResponse:
    _throttle(request)
    user = User(email=payload.email, name=payload.name, password_hash=hash_password(payload.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "Пользователь с таким адресом уже зарегистрирован") from None
    return AuthResponse(token=create_token(user.id), user=UserOut.model_validate(user))


@router.post("/login", response_model=AuthResponse)
def login(payload: LoginRequest, request: Request, db: Db) -> AuthResponse:
    _throttle(request)
    user = db.scalar(select(User).where(User.email == payload.email.strip().lower()))
    if user is None:
        verify_dummy()
    if user is None or not verify_password(payload.password, user.password_hash):
        # Одно и то же сообщение для неизвестного адреса и неверного пароля.
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Неверный адрес или пароль")
    return AuthResponse(token=create_token(user.id), user=UserOut.model_validate(user))


@router.get("/me", response_model=UserOut)
def me(user: CurrentUser) -> User:
    return user


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
def delete_account(user: CurrentUser, db: Db) -> None:
    """Удаляет аккаунт вместе со всей историей переводов."""
    db.delete(user)
    db.commit()
