"""База данных: пользователи и история переводов.

По умолчанию SQLite (ничего устанавливать не нужно). Для PostgreSQL достаточно
задать TRILINGUA_DATABASE_URL=postgresql+psycopg://user:password@host:5432/trilingua
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, create_engine, event, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from .config import get_settings


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(80), default="")
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    translations: Mapped[list["TranslationRecord"]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )


class TranslationRecord(Base):
    __tablename__ = "translations"
    __table_args__ = (Index("ix_translations_user_created", "user_id", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    source_lang: Mapped[str] = mapped_column(String(8))
    target_lang: Mapped[str] = mapped_column(String(8))
    source_text: Mapped[str] = mapped_column(Text)
    translated_text: Mapped[str] = mapped_column(Text)
    variant: Mapped[str] = mapped_column(String(16), default="joint")
    auto_detected: Mapped[bool] = mapped_column(Boolean, default=False)
    favorite: Mapped[bool] = mapped_column(Boolean, default=False)
    seconds: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    user: Mapped[User] = relationship(back_populates="translations")


_engine = None
_session_factory: sessionmaker[Session] | None = None


def get_engine():
    global _engine, _session_factory
    if _engine is None:
        url = get_settings().resolved_database_url()
        kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {"pool_pre_ping": True}
        _engine = create_engine(url, **kwargs)
        if url.startswith("sqlite"):
            # SQLite не проверяет внешние ключи, пока это не включено для соединения:
            # без этого удаление пользователя оставило бы его историю в базе.
            @event.listens_for(_engine, "connect")
            def _enable_foreign_keys(connection, _record) -> None:
                cursor = connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

        _session_factory = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def init_db() -> None:
    Base.metadata.create_all(get_engine())


def reset_engine() -> None:
    """Для тестов: забыть текущее подключение (после смены TRILINGUA_DATABASE_URL)."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None


def get_db() -> Iterator[Session]:
    get_engine()
    assert _session_factory is not None
    with _session_factory() as session:
        yield session


def remember_translation(
    session: Session, *, user_id: int, source_lang: str, target_lang: str, source_text: str, translated_text: str,
    variant: str, auto_detected: bool, seconds: float,
) -> TranslationRecord:
    """Добавляет запись в историю. Повтор последнего перевода не плодит дубликаты:
    запись обновляется и поднимается наверх."""
    latest = session.scalar(
        select(TranslationRecord)
        .where(TranslationRecord.user_id == user_id)
        .order_by(TranslationRecord.created_at.desc(), TranslationRecord.id.desc())
        .limit(1)
    )
    if (
        latest is not None
        and latest.source_text == source_text
        and latest.source_lang == source_lang
        and latest.target_lang == target_lang
        and latest.variant == variant
    ):
        latest.translated_text = translated_text
        latest.seconds = seconds
        latest.created_at = utcnow()
        session.commit()
        return latest
    record = TranslationRecord(
        user_id=user_id, source_lang=source_lang, target_lang=target_lang, source_text=source_text,
        translated_text=translated_text, variant=variant, auto_detected=auto_detected, seconds=seconds,
    )
    session.add(record)
    session.commit()
    return record
