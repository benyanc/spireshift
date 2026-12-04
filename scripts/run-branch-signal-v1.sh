#!/bin/bash
# Paired branch advantages at rest sites, card rewards and shop removals (measurement only).
# 6 fresh worlds x 2 players, 8 shared sampling streams per option; no training or labels.
# Expected 30-60 minutes; the module caps the whole run at 3 hours. Close STS2 first.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
exec uv run --no-sync python -B -m spireshift.native_branch_signal_v1 panel
