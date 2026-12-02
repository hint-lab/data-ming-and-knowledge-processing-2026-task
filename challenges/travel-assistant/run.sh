#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export PYTHONUTF8=1
if [ ! -x .venv/bin/python ]; then
  python3 tools/bootstrap.py --setup
fi
if ! .venv/bin/python -c 'import fastapi,uvicorn,sqlmodel,httpx,dotenv,chromadb,PIL' >/dev/null 2>&1; then
  python3 tools/bootstrap.py --setup
fi
exec .venv/bin/python tools/bootstrap.py
