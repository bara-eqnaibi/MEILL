@echo off
REM One-click launcher for the image MCP server (Windows).
REM Creates a project-local environment, installs dependencies, then starts the server.
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [error] Python not found on PATH. Install Python 3.10+ from python.org
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 (
        echo [error] Could not create the virtual environment.
        pause
        exit /b 1
    )
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo [error] Could not activate the virtual environment.
    pause
    exit /b 1
)

python -m pip install --quiet --disable-pip-version-check -e .
if errorlevel 1 (
    echo [error] Could not install MEILL or its dependencies.
    pause
    exit /b 1
)

echo Starting image MCP server at http://127.0.0.1:8765/mcp ...
python -m image_mcp.server
pause
