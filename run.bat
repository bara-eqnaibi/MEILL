@echo off
REM One-click launcher for the image MCP server (Windows).
REM Installs Python deps on first run, then starts the server.
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [error] Python not found on PATH. Install Python 3.10+ from python.org
    pause
    exit /b 1
)

python -m pip install --quiet -r requirements.txt

echo Starting image MCP server at http://127.0.0.1:8765/mcp ...
python server.py
pause
