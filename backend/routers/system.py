"""Состояние сервиса и сведения о модели."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Request

from ai_engine.langs import DIRECTIONS

from ..config import ROOT, get_settings

router = APIRouter(prefix="/api", tags=["Система"])
RESULTS = ROOT / "artifacts" / "results"


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _quality() -> dict | None:
    """Сводка измеренного качества (если оценка уже запускалась): chrF++ и BLEU по направлениям."""
    report = _read_json(RESULTS / "metrics.json")
    if not report:
        return None
    out: dict = {"beams": report.get("beams"), "testsets": {}}
    for set_name in report.get("testsets", []):
        rows = {}
        for system, by_set in report.get("systems", {}).items():
            scores = by_set.get(set_name) or {}
            rows[system] = {
                direction: {"chrf": scores[direction]["chrf++"], "bleu": scores[direction]["bleu"],
                            "n": scores[direction]["n"]}
                for direction in (f"{s}-{t}" for s, t in DIRECTIONS)
                if direction in scores
            }
        out["testsets"][set_name] = {"title": report.get("testset_titles", {}).get(set_name, set_name), "systems": rows}
    return out


@router.get("/health")
def health(request: Request) -> dict:
    manager = request.app.state.models
    return {"status": "ok", "model": manager.status, "error": manager.error}


@router.get("/info")
def info(request: Request) -> dict:
    manager = request.app.state.models
    settings = get_settings()
    vocab = _read_json(RESULTS / "vocab_report.json")
    training = _read_json(ROOT / "artifacts" / "models" / "joint-lora" / "run_summary.json")
    return {
        "status": manager.status,
        "error": manager.error,
        "model": manager.translator.info() if manager.translator else None,
        "limits": {"max_chars": settings.max_chars},
        "quality": _quality(),
        "vocabulary": {
            "full": vocab["vocab_full"], "compact": vocab["vocab_compact"],
            "parameters_full": vocab["parameters_full"], "parameters_compact": vocab["parameters_compact"],
        } if vocab else None,
        "training": {
            "steps": training["steps"], "best_step": training["best_step"],
            "minutes": training["training_minutes"], "trainable_parameters": training["trainable_parameters"],
            "examples_seen": training["examples_seen"], "train_sizes": training["train_sizes"],
            "sampling": training["config"]["sampling"],
        } if training else None,
    }
