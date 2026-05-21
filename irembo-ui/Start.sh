#!/usr/bin/env bash
# ============================================================
# start.sh — launches backend (FastAPI) + frontend (React dev)
# Usage: bash start.sh
# ============================================================
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"

echo "🚀 Starting Irembo Voice Assistant UI"
echo "   Backend  → http://localhost:8000"
echo "   Frontend → http://localhost:3000"
echo ""

# ── Backend ──────────────────────────────────────────────────
(
  cd "$ROOT/backend"
  if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt --quiet
  else
    source .venv/bin/activate
  fi
  uvicorn server:app --host 0.0.0.0 --port 8000 --reload
) &
BACKEND_PID=$!

# ── Frontend ─────────────────────────────────────────────────
(
  cd "$ROOT/frontend"
  if [ ! -d "node_modules" ]; then
    npm install --silent
  fi
  npm start
) &
FRONTEND_PID=$!

# ── Cleanup on exit ───────────────────────────────────────────
trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null" EXIT
wait