#!/usr/bin/env bash
# One-click launcher for the image MCP server (Linux/macOS).
set -e
cd "$(dirname "$0")"

command -v python3 >/dev/null 2>&1 || { echo "[error] python3 not found"; exit 1; }

python3 -m pip install --quiet -r requirements.txt

echo "Starting image MCP server at http://127.0.0.1:8765/mcp ..."
python3 server.py
