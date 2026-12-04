#!/bin/bash
# Short boss-only test: continue training the finished player 3 fight-curriculum copy
# (artifacts/native-fight-curriculum/panel-v2-p3, round 40, with its full Adam) on
# boss starts only, 16 starts x 64 attempts per round for 24 rounds, with a 3x actor
# learning rate. Then 33 held-out bosses x 32 paired attempts compare the starting
# copy with the final one. No full runs. Writes artifacts/native-fight-curriculum/boss-v1.
# Rerun the same command to resume after an interruption. Close STS2 first.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
exec uv run --no-sync python -B -m spireshift.native_fight_curriculum_v1 boss "$@"
