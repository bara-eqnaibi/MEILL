#!/usr/bin/env bash
# One-click launcher for the image MCP server (Linux/macOS).
set -e
cd "$(dirname "$0")"

command -v python3 >/dev/null 2>&1 || { echo "[error] python3 not found"; exit 1; }

if [ ! -x ".venv/bin/python" ]; then
    python3 -m venv .venv
fi

. .venv/bin/activate
python -m pip install --quiet --disable-pip-version-check -e .

echo "Starting image MCP server at http://127.0.0.1:8765/mcp ..."
python -m image_mcp.server
