"""Форматы запросов и ответов API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, field_validator


def _utc_iso(value: datetime) -> str:
    # SQLite возвращает время без часового пояса; в базе оно всегда хранится в UTC.
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


UtcDatetime = Annotated[datetime, PlainSerializer(_utc_iso, return_type=str)]

LangCode = Literal["ru", "kk", "en"]
SourceLang = Literal["auto", "ru", "kk", "en"]
Variant = Literal["joint", "base"]


# ---- перевод


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1)
    source_lang: SourceLang = "auto"
    target_lang: LangCode
    variant: Variant | None = None      # None — вариант по умолчанию (дообученная модель, если есть)
    save: bool = True                   # сохранять ли в историю (для вошедших пользователей)
    names: list[str] = Field(default_factory=list, max_length=50)   # слова, подтверждённые как имена

    @field_validator("names")
    @classmethod
    def short_names(cls, value: list[str]) -> list[str]:
        return [name.strip() for name in value if 0 < len(name.strip()) <= 40]

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Текст для перевода пуст")
        return value


class DetectRequest(BaseModel):
    text: str = Field(min_length=1)


class DetectionOut(BaseModel):
    lang: str
    confidence: float
    probs: dict[str, float]
    method: str


class SegmentOut(BaseModel):
    source: str
    target: str


class TermOut(BaseModel):
    source: str
    target: str
    kind: str   # title | person | term | name


class StatsOut(BaseModel):
    seconds: float
    sentences: int
    source_tokens: int
    target_tokens: int


class TranslateResponse(BaseModel):
    translation: str
    source_lang: LangCode
    target_lang: LangCode
    variant: Variant
    detected: DetectionOut | None = None
    segments: list[SegmentOut]
    stats: StatsOut
    history_id: int | None = None
    terms: list[TermOut] = []           # названия и имена, защищённые от «перевода»
    name_hints: list[str] = []          # слова в начале предложения, которые могут быть именами


# ---- пользователи


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)
    name: str = Field(default="", max_length=80)

    @field_validator("email")
    @classmethod
    def valid_email(cls, value: str) -> str:
        value = value.strip().lower()
        local, _, domain = value.partition("@")
        if not local or "." not in domain or " " in value or domain.startswith(".") or domain.endswith("."):
            raise ValueError("Некорректный адрес электронной почты")
        return value

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        return " ".join(value.split())


class LoginRequest(BaseModel):
    email: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    name: str
    created_at: UtcDatetime


class AuthResponse(BaseModel):
    token: str
    user: UserOut


# ---- история


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source_lang: str
    target_lang: str
    source_text: str
    translated_text: str
    variant: str
    auto_detected: bool
    favorite: bool
    seconds: float
    created_at: UtcDatetime


class HistoryCreate(BaseModel):
    """Запись, которую клиент сохраняет сам (после автоперевода, когда текст перестал меняться)."""

    source_lang: LangCode
    target_lang: LangCode
    source_text: str = Field(min_length=1, max_length=20000)
    translated_text: str = Field(min_length=1, max_length=60000)
    variant: Variant = "joint"
    auto_detected: bool = False
    seconds: float = Field(default=0.0, ge=0, le=3600)


class HistoryPage(BaseModel):
    items: list[HistoryItem]
    total: int


class HistoryUpdate(BaseModel):
    favorite: bool
