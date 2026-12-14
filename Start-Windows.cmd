@echo off
cd /d "%~dp0"
set "PATH=%CD%\bin;%PATH%"
set "PYTHONUTF8=1"
where uv >nul 2>&1 || (echo Install uv with winget install --id astral-sh.uv -e and reopen this window & pause & exit /b 1)
uv run --no-project --python 3.12 python studio.py %*
if errorlevel 1 (
  if not defined CI pause
  exit /b 1
)
