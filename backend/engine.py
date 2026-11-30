"""Жизненный цикл модели перевода внутри веб-приложения.

Модель грузится в фоновом потоке: сервер начинает отвечать сразу, а интерфейс
показывает состояние «модель загружается», пока идёт загрузка весов.
"""

from __future__ import annotations

import logging
import threading

from ai_engine.terms import Terms
from ai_engine.translator import Translator

from .config import STORAGE, Settings

log = logging.getLogger("trilingua")


class ModelManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.translator: Translator | None = None
        self.error: str | None = None
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def status(self) -> str:
        if self.translator is not None:
            return "ready"
        return "error" if self.error else "loading"

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._load, name="model-loader", daemon=True)
            self._thread.start()

    def _load(self) -> None:
        settings = self.settings
        try:
            self.translator = Translator(
                settings.resolved_model(),
                settings.resolved_adapter(),
                device=settings.device,
                max_memory_gb=settings.max_memory_gb,
                num_beams=settings.num_beams,
                half_precision=settings.half_precision,
                # Свои записи словаря — в storage/glossary.tsv: перечитывается на лету.
                terms=Terms(extra=STORAGE / "glossary.tsv") if settings.glossary else False,
                merge_adapter=settings.merge_adapter,
            )
            # Прогрев: первый вызов на GPU компилирует ядра и идёт заметно дольше остальных.
            self.translator.translate("Проверка связи.", "ru", "en")
        except Exception as exc:  # noqa: BLE001 — причина показывается пользователю в интерфейсе
            log.exception("Не удалось загрузить модель")
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self._ready.set()

    def get(self, timeout: float = 120.0) -> Translator | None:
        """Ждёт окончания загрузки (не дольше timeout секунд)."""
        self._ready.wait(timeout)
        return self.translator
