#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
usage() { echo 'Usage: ./install-linux.sh [--no-check]  (Linux x86-64, CPython 3.12, CUDA 12.8)'; }
if (( $# > 1 )); then usage >&2; exit 2; fi
case "${1-}" in
  --help|-h) usage; exit 0 ;;
  --no-check|'') ;;
  *) usage >&2; exit 2 ;;
esac

check_python() {
  "$1" -c 'import platform, sys
if not (sys.platform == "linux" and platform.machine() in ("x86_64", "amd64")
        and sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12)
        and sys.maxsize > 2**32):
    raise SystemExit("Use CPython 3.12 (64-bit) on Linux x86-64.")'
}

py=.venv/bin/python
if [[ ! -x "$py" ]]; then
  if [[ -e .venv || -L .venv ]]; then
    echo 'An incompatible .venv already exists. Extract into a fresh folder.' >&2
    exit 1
  fi
  base=python3.12
  if ! command -v "$base" >/dev/null; then base=python3; fi
  check_python "$base"
  "$base" -m venv .venv
fi
check_python "$py"
"$py" -c 'import pathlib, sys
if sys.prefix == sys.base_prefix or pathlib.Path(sys.prefix).resolve() != pathlib.Path(".venv").resolve():
    raise SystemExit("Expected a virtual environment at .venv.")'
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.11.0+cu128'
shopt -s nullglob
wheels=(wheels/sandevistan-*.whl)
if (( ${#wheels[@]} == 1 )); then
  # Different previews can share a version. Always install this archive's wheel.
  "$py" -m pip install --no-deps --force-reinstall "${wheels[0]}"
  "$py" -m pip install 'triton==3.6.0' "${wheels[0]}[io]"
elif [[ -f pyproject.toml && ! -d wheels ]]; then
  "$py" -m pip install 'triton==3.6.0' '.[io]'
else
  echo 'Expected one Sandevistan wheel. Extract the entire kit into a fresh folder.' >&2
  exit 1
fi
"$py" -m pip check
if [[ "${1-}" != --no-check ]]; then "$py" -I -m sandevistan.check; fi
echo 'Sandevistan is ready. Run ./studio/start.sh to start Studio.'
