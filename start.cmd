@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" tools\launch.py --open
) else (
    python tools\launch.py --open
)
if errorlevel 1 pause
