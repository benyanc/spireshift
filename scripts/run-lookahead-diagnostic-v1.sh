#!/bin/bash
# Privileged best-of-8 fight lookahead vs the plain frozen model (diagnostic only).
# 8 fresh worlds x 2 players x 2 arms; no training, labels or promotion.
# Expected 1-3 hours; the module caps the whole panel at 6 hours. Close STS2 first.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
exec uv run --no-sync python -B -m spireshift.native_lookahead_control_v1 panel
