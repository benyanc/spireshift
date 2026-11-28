#!/bin/bash
# Full-fight elite/boss curriculum: PPO on copies from complete fights (64 attempts per
# boss start, 16 per elite start), then held-out fights and fresh full runs vs the frozen
# original, in 12 worker processes. No whole-run time limit; each fight has its own
# watchdog. Writes artifacts/native-fight-curriculum/panel-v2[-pN]. Close STS2 first.
# Optional: --players 3 (or 2) to train one player.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
exec uv run --no-sync python -B -m spireshift.native_fight_curriculum_v1 panel "$@"
