"""TriLingua-AI: веб-сервис нейросетевого перевода RU / KK / EN.

Запуск из корня проекта:
    python -m uvicorn backend.main:app --port 8000
или одной командой вместе с интерфейсом:
    python run.py
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT, Settings, get_settings
from .db import init_db
from .engine import ModelManager
from .routers import auth, history, system, translate

FRONTEND_DIST = ROOT / "frontend" / "dist"


def create_app(settings: Settings | None = None, models: ModelManager | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_db()
        app.state.models.start()
        yield

    app = FastAPI(
        title="TriLingua-AI",
        description="Нейросетевой машинный перевод с совместным обучением для языков: русский, казахский, английский.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.models = models or ModelManager(settings)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    for router in (system.router, translate.router, auth.router, history.router):
        app.include_router(router)

    _mount_frontend(app, FRONTEND_DIST)
    return app


def _mount_frontend(app: FastAPI, dist: Path) -> None:
    """Раздаёт собранный интерфейс (frontend/dist), если он есть."""
    index = dist / "index.html"
    if not index.exists():
        @app.get("/", include_in_schema=False)
        def no_frontend() -> dict:
            return {
                "service": "TriLingua-AI",
                "docs": "/docs",
                "hint": "Интерфейс не собран. Выполните: cd frontend && npm install && npm run build",
            }
        return

    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path.startswith("api/"):
            raise HTTPException(404, "Не найдено")
        candidate = (dist / path).resolve()
        if path and candidate.is_file() and dist.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


app = create_app()
