#!/bin/sh
# Set up a private Python environment, then run the whole pipeline.
# Options are passed on, for example: ./run.sh --iters 200
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/python -m pip install -q -r requirements.txt
exec .venv/bin/python run.py "$@"
