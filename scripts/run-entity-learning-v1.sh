#!/bin/bash
# Entity transformer player trained from scratch with PPO (see src/spireshift/entity_training.py).
#   scripts/run-entity-learning-v1.sh train control   # short pipeline check (~10-20 min)
#   scripts/run-entity-learning-v1.sh baseline main   # frozen old player on the 128-world dev panel
#   scripts/run-entity-learning-v1.sh train main      # first long run (stopped after round 5)
#   scripts/run-entity-learning-v1.sh train main-v2   # fresh long run, winnable boss practice; rerun to resume
#   scripts/run-entity-learning-v1.sh train main-v3   # like main-v2, HP paid at fight end, lambda 0.98
#   scripts/run-entity-learning-v1.sh train main-v4   # main-v2 reward, lambda 0.98, from a main-v2 copy
#   scripts/run-entity-learning-v1.sh train main-v5 --processes 10   # main-v4 + two-level credit
#   scripts/run-entity-learning-v1.sh train main-v6 --processes 10   # main-v5 + overlapped rounds
#   scripts/run-entity-learning-v1.sh train main-v7 --processes 8    # main-v6 + card numbers (projection v4, host v61, game build v62)
#   scripts/run-entity-learning-v1.sh train main-v8 --processes 8    # main-v7 + adapter fixes (encoder v2, projection v5, game build v63, add-on v2)
#   scripts/run-entity-learning-v1.sh train main-v9 --processes 8    # main-v8 + own-run practice, value units x10, paired branches
#   scripts/run-entity-learning-v1.sh train control-v10 --processes 8 # 2-min check of main-v10 (needs main-v9 stopped)
#   scripts/run-entity-learning-v1.sh train main-v10 --processes 8   # main-v8 r60 + own practice, branches (cap 16), value scale 1, rate held
#   scripts/run-entity-learning-v1.sh train control-v11 --processes 8 # short check of main-v11 (needs main-v10 stopped)
#   scripts/run-entity-learning-v1.sh train main-v11 --processes 8   # main-v10 + 4,096-decision batches, separate critic, fight entropy 0.003, game build v64
#   scripts/run-entity-learning-v1.sh train control-v12 --processes 8 # short check of main-v12 (needs main-v11 stopped)
#   scripts/run-entity-learning-v1.sh train main-v12 --processes 8   # main-v11 + whole-game branches, entropy 0.02 / lambda 0.998 outside fights, choice log, cosine rate, act map, potion pairs, Discard entropy 0.01, kept records
#   scripts/run-entity-learning-v1.sh train control-v13 --processes 8 # short check of main-v13 (needs main-v12 stopped)
#   scripts/run-entity-learning-v1.sh train main-v13 --processes 8   # main-v12 + removal pairs, early-scored replayed potion pairs, Discard entropy 0.003, cap 32 for potion/removal pairs
#   scripts/run-entity-learning-v1.sh train control-v14 --processes 10 # short check of main-v14 (needs main-v13 stopped)
#   scripts/run-entity-learning-v1.sh control-check control-v14          # did the check pass (exit 1 if not)
#   scripts/run-entity-learning-v1.sh train main-v14 --processes 10  # main-v13 + rate restart, card-pick pairs, held drink pairs, loss-weighted boss practice, high-HP rest pairs, endings, short console
#   (scripts/start-entity-v14.sh runs control-v14, checks it, then starts main-v14)
#   (scripts/start-entity-v31.sh does the same for the newest run, main-v31)
#   scripts/run-entity-learning-v1.sh trace main-v5 --checkpoint PATH --games 16 --processes 8   # greedy menu trace
#   scripts/run-entity-learning-v1.sh screens main-v7 --checkpoint PATH --games 2 --fights 4   # keep every screen, count card numbers, play practice fights
#   scripts/run-entity-learning-v1.sh handoff main-v7 --checkpoint PATH --games 4   # card-reward hand-off check (host v61)
#   scripts/run-entity-learning-v1.sh speed-check main-v13 --checkpoint PATH --runs 12 --processes 4   # same games on the old and the sped-up path, compared
#   scripts/run-entity-learning-v1.sh final main --checkpoint PATH   # sealed final test, once
# Needs PyTorch in the project environment: uv pip install torch==2.15.0
# (kept out of pyproject.toml and uv.lock, which frozen recipes fingerprint). Close STS2 first.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
if ! uv run --no-sync python -c "import torch" 2>/dev/null; then
  echo "PyTorch is missing. Run: uv pip install torch==2.15.0" >&2
  exit 1
fi
exec uv run --no-sync python -B -m spireshift.entity_training "$@"
