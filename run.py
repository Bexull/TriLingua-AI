"""Запуск TriLingua-AI одной командой.

    python run.py                 # сервер на http://127.0.0.1:8000 и интерфейс
    python run.py --device cpu    # принудительно на процессоре
    python run.py --no-adapter    # базовая NLLB-200 без дообученного адаптера
    python run.py --port 9000 --no-browser

При первом запуске собирает веб-интерфейс (нужен Node.js). Если Node.js нет,
сервер всё равно стартует: API доступно по адресу /docs.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"


def build_frontend(force: bool) -> None:
    dist = FRONTEND / "dist" / "index.html"
    if dist.exists() and not force:
        sources = [p for p in (FRONTEND / "src").rglob("*") if p.is_file()] + [FRONTEND / "index.html"]
        if max(p.stat().st_mtime for p in sources) <= dist.stat().st_mtime:
            return
    npm = shutil.which("npm")
    if npm is None:
        if not dist.exists():
            print("⚠  Node.js не найден — интерфейс не собран. API доступно на /docs.")
        return
    print("Сборка интерфейса…")
    if not (FRONTEND / "node_modules").exists():
        subprocess.run([npm, "install", "--no-audit", "--no-fund"], cwd=FRONTEND, check=True)
    subprocess.run([npm, "run", "build"], cwd=FRONTEND, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--no-adapter", action="store_true", help="не подключать LoRA-адаптер совместного обучения")
    parser.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    parser.add_argument("--rebuild", action="store_true", help="пересобрать интерфейс")
    args = parser.parse_args()

    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if args.device:
        os.environ["TRILINGUA_DEVICE"] = args.device
    if args.no_adapter:
        os.environ["TRILINGUA_ADAPTER"] = "none"

    build_frontend(args.rebuild)

    import uvicorn

    url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}"
    print(f"TriLingua-AI: {url}")
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run("backend.main:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
