@echo off
rem Owner: Abdallah
rem Double-click to start the DialectGuard website. Close this window to stop it.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The project environment is missing. See README.md, "Set up".
    pause
    exit /b 1
)
set HF_HUB_OFFLINE=1
echo Starting DialectGuard. The browser opens in about half a minute...
".venv\Scripts\python.exe" app\app.py --open
pause
