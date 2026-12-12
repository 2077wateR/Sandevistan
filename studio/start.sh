#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x node_modules/.bin/vite || package-lock.json -nt node_modules/.package-lock.json ]]; then
  npm ci --include=dev --no-audit --no-fund
fi
npm run build
cd ..
python_bin=python3
if [[ -x .venv/bin/python ]]; then python_bin=.venv/bin/python; fi
exec "${SDV_PYTHON:-$python_bin}" -m studio "$@"
