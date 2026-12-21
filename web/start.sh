#!/usr/bin/env bash
# Start the Kernel-inference web console (dashboard + playground).
#
# Usage (from anywhere):
#   ./web/start.sh
#
# Environment:
#   HOST            bind address (default: 0.0.0.0)
#   PORT            listen port (default: 8090)
#   FT_ENGINE_URL   engine origin; otherwise probes 1919 then 30000
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV="${ROOT}/.venv/bin/uvicorn"
if [[ ! -x "$VENV" ]]; then
  printf 'error: %s not found; create the venv first (uv venv && uv pip install -e ".[accel]")\n' "$VENV" >&2
  exit 1
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8090}"

printf 'web console http://%s:%s  (engine: %s)\n' \
  "$HOST" "$PORT" "${FT_ENGINE_URL:-http://127.0.0.1:1919 then :30000}"

exec "$VENV" web.app:app --host "$HOST" --port "$PORT"
