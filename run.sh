#!/usr/bin/env bash
# Start Scene Finder & Trimmer. The Python environment is created on the first run.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
if [ ! -x .venv/bin/python ]; then
    if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then
        echo "Scene Finder & Trimmer needs Python 3.12 or newer; found: $(python3 --version 2>&1)." >&2
        exit 1
    fi
    echo "Setting up the Python environment (first run only)…"
    python3 -m venv .venv
    .venv/bin/python -m pip install --quiet --upgrade pip
    .venv/bin/python -m pip install --quiet -r requirements.txt
fi
exec .venv/bin/python -m scenetrim "$@"
