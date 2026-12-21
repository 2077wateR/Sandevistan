#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
node launch.mjs --build-only
cd ..
python_bin=python3
if [[ -x .venv/bin/python ]]; then python_bin=.venv/bin/python; fi
exec "${SDV_PYTHON:-$python_bin}" -m studio "$@"

