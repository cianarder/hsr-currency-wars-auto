@echo off
cd /d "%~dp0"
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Requesting Administrator privileges for Honkai: Star Rail automation...
    powershell -NoProfile -Command "Start-Process -FilePath '%~dp0.venv\Scripts\pythonw.exe' -ArgumentList '\"%~dp0run.py\" gui' -WorkingDirectory '%~dp0' -Verb RunAs"
    exit /b
)
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0run.py" gui
