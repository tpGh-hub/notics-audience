@echo off
cd /d "%~dp0"
title LuminaCount DOOH Server (http://127.0.0.1:8000)

echo Starting LuminaCount DOOH...
echo Browser will open automatically in a few seconds.
echo Press Ctrl+C or close this window to stop the server and release the webcam.
echo.

start "" /b cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8000"
".\.venv\Scripts\python.exe" main.py

if errorlevel 1 (
    echo.
    echo Server exited with an error.
    pause
)
