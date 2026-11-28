#!/bin/bash
# Privileged turn-by-turn lookahead in elite/boss fights (diagnostic only).
# Same 8 worlds x 2 players as the whole-fight panel; no training, labels or promotion.
# Expected about 2-4 hours; the module caps the whole panel at 6 hours. Close STS2 first.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
exec uv run --no-sync python -B -m spireshift.native_lookahead_control_v2 panel
