#!/bin/bash
# Entity player: headless simulator vs the real game through Act 1 elites and bosses.
# Diagnostic only (docs/entity-official-check-v1.md): no training data, no weight changes.
# Run only when no training run and no STS2 is running; it refuses otherwise.
#   scripts/check-entity-official-v1.sh scan                # ~10 min: replay the round-150 test panel, pick cases
#   scripts/check-entity-official-v1.sh official --limit 1  # ~15 min shakedown on the first case
#   scripts/check-entity-official-v1.sh official            # ~2 h: all chosen cases; rerun to resume
# Needs PyTorch in the project environment: uv pip install torch==2.15.0
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
if ! uv run --no-sync python -c "import torch" 2>/dev/null; then
  echo "PyTorch is missing. Run: uv pip install torch==2.15.0" >&2
  exit 1
fi
exec uv run --no-sync python -B -m spireshift.entity_official_check_v1 "$@"
