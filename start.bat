@echo off
rem Запуск TriLingua-AI двойным щелчком (Windows).
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Первый запуск: создаю окружение и ставлю зависимости...
  py -3 -m venv .venv || goto :error
  .venv\Scripts\python -m pip install -r requirements.txt || goto :error
)
.venv\Scripts\python run.py %*
goto :eof
:error
echo Не удалось подготовить окружение.
pause
