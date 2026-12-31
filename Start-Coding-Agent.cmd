@echo off
setlocal
cd /d "%~dp0"
where codex >nul 2>&1
if errorlevel 1 (
  for /f "delims=" %%D in ('dir /b /ad /o-d "%LOCALAPPDATA%\OpenAI\Codex\bin" 2^>nul') do (
    if not defined A3_CODEX_BIN if exist "%LOCALAPPDATA%\OpenAI\Codex\bin\%%D\codex.exe" set "A3_CODEX_BIN=%LOCALAPPDATA%\OpenAI\Codex\bin\%%D"
  )
)
if defined A3_CODEX_BIN set "PATH=%A3_CODEX_BIN%;%PATH%"
where codex >nul 2>&1 || (echo Codex CLI is required. Run codex login first. & pause & exit /b 1)
codex login status || (echo Run codex login first. & pause & exit /b 1)
if /i "%~1"=="--check-login" exit /b 0
set "A3_CODING_AGENT=1"
set "A3_RECOVERY_AGENT=1"
if not defined A3_RUA_MONITOR set "A3_RUA_MONITOR=codex"
echo RUA monitor: %A3_RUA_MONITOR%. Codex inspection uses public robot views and sensor readings.
echo Coding Agent receives policy code only after rule and plugin failure.
if exist ".venv_demo\Scripts\python.exe" (
  ".venv_demo\Scripts\python.exe" -X utf8 studio.py %*
) else (
  call "%~dp0Start-Windows.cmd" %*
)
exit /b %ERRORLEVEL%
