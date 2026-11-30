"""Собирает архив с кодом для загрузки в Kaggle как Dataset.

    python -m research.kaggle.pack        →  trilingua-code.zip в корне проекта

В архив попадают только исходники (ai_engine, research) — без данных и весов.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INCLUDE = ["ai_engine", "research"]
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints"}


def main() -> None:
    target = ROOT / "trilingua-code.zip"
    count = 0
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for folder in INCLUDE:
            for path in sorted((ROOT / folder).rglob("*")):
                if path.is_dir() or SKIP_DIRS & set(path.parts) or path.suffix in {".pyc", ".zip"}:
                    continue
                archive.write(path, path.relative_to(ROOT).as_posix())
                count += 1
    print(f"{target} — файлов: {count}, размер: {target.stat().st_size / 1024:.0f} КБ")


if __name__ == "__main__":
    main()
