#!/bin/sh
# Запуск TriLingua-AI двойным щелчком (macOS) или командой ./start.command (Linux).
# Работает из любой папки: сам переходит в папку проекта.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "Первый запуск: создаю окружение и ставлю зависимости (несколько минут)…"
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt || { echo "Не удалось установить зависимости."; exit 1; }
fi
exec .venv/bin/python run.py "$@"
