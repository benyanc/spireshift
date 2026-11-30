#!/bin/bash
# Entity transformer player trained from scratch with PPO (see src/spireshift/entity_training.py).
#   scripts/run-entity-learning-v1.sh train control   # short pipeline check (~10-20 min)
#   scripts/run-entity-learning-v1.sh baseline main   # frozen old player on the 128-world dev panel
#   scripts/run-entity-learning-v1.sh train main      # long run; rerun the same command to resume
#   scripts/run-entity-learning-v1.sh final main --checkpoint PATH   # sealed final test, once
# Needs PyTorch: uv sync --extra entity. Close STS2 first.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
exec uv run --no-sync python -B -m spireshift.entity_training "$@"
