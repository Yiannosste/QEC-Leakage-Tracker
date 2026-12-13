#!/usr/bin/env bash
# Quick end-to-end check on a synthetic d = 3 memory, about 15 s: simulate, calibrate, track, decode, print numbers.
# Usage: scripts/smoke_test.sh            (activate the conda env first: conda activate qec)
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/smoke_test.py "$@"
