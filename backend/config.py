"""Настройки приложения. Любой параметр можно задать переменной окружения
с префиксом TRILINGUA_ или в файле .env в корне проекта."""

from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]
STORAGE = ROOT / "storage"

COMPACT_MODEL = ROOT / "artifacts" / "models" / "nllb-ru-kk-en"
DEFAULT_ADAPTER = ROOT / "artifacts" / "models" / "joint-lora" / "best"
ORIGINAL_MODEL = "facebook/nllb-200-distilled-600M"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TRILINGUA_", env_file=str(ROOT / ".env"), extra="ignore")

    # --- модель
    model: str = Field(default="", description="папка или имя модели; пусто — выбрать автоматически")
    adapter: str = Field(default="", description="папка LoRA-адаптера; пусто — выбрать автоматически; 'none' — без адаптера")
    device: str = "auto"                 # auto | cuda | mps | cpu
    num_beams: int = 4
    max_memory_gb: float | None = 4.0    # потолок памяти GPU на Apple Silicon
    half_precision: bool | None = None   # None — включить на GPU, выключить на процессоре
    max_chars: int = 5000
    glossary: bool = True                # защита названий и имён (ai_engine/terms.py)
    merge_adapter: bool = False          # влить адаптер в веса: быстрее, но без «Сравнить с базовой»

    # --- хранилище
    database_url: str = ""               # пусто — SQLite в storage/trilingua.db
    secret_key: str = ""                 # пусто — создать и сохранить в storage/secret.key
    token_ttl_hours: int = 24 * 7

    # --- сеть
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    def resolved_model(self) -> str:
        if self.model:
            path = Path(self.model)
            if not path.is_absolute() and (ROOT / path).exists():
                return str(ROOT / path)
            return self.model
        return str(COMPACT_MODEL) if (COMPACT_MODEL / "config.json").exists() else ORIGINAL_MODEL

    def resolved_adapter(self) -> str | None:
        if self.adapter.lower() in ("none", "off", "-"):
            return None
        if self.adapter:
            path = Path(self.adapter)
            return str(path if path.is_absolute() else ROOT / path)
        return str(DEFAULT_ADAPTER) if (DEFAULT_ADAPTER / "adapter_config.json").exists() else None

    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        STORAGE.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{STORAGE / 'trilingua.db'}"

    def resolved_secret_key(self) -> str:
        """Ключ подписи токенов. Если не задан, создаётся один раз и хранится локально,
        чтобы сессии пользователей переживали перезапуск сервера."""
        if self.secret_key:
            return self.secret_key
        STORAGE.mkdir(parents=True, exist_ok=True)
        key_file = STORAGE / "secret.key"
        if not key_file.exists():
            key_file.write_text(secrets.token_urlsafe(48), encoding="utf-8")
            key_file.chmod(0o600)
        return key_file.read_text(encoding="utf-8").strip()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
