#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p web/jobs logs
if [ -f web/web.pid ] && kill -0 "$(cat web/web.pid)" 2>/dev/null; then
  echo "web ja rodando (pid $(cat web/web.pid))"
  exit 0
fi
nohup .venv/bin/python -u webapp.py >> logs/web.log 2>&1 &
echo $! > web/web.pid
sleep 1
echo "web: http://127.0.0.1:${WEB_PORT:-8000} (pid $(cat web/web.pid))"
