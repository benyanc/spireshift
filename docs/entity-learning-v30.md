# main-v30: fixes being prepared

main-v30 is not planned or started yet: there is no `PLANS["main-v30"]`, and more fixes will
be added. main-v29 keeps running unchanged. Ready so far:

1. **Game build v67** (`docs/game-build-v67-queue-lock.md`), with add-on declaration v6
   (`GAME_BUILD_V67`, `ADAPTER_V6` in `entity_training`): two threads can no longer take from
   the host's queue at the same moment, which stopped games with "Queue empty".

Checked, nothing to change:

- **The critic's optimizer after a rejected stretch of updates.** main-v29 already goes back
  to the whole optimizer state of the best check: both running averages and the step count
  of every parameter (`fit_critic`). Over its rounds 1 to 16 the critic's step count rose by
  216, exactly the updates that were kept. No other training phase goes back to earlier
  weights (the player, the shadow critic's pair head), and the shadow critic uses the same
  `fit_critic`.
