# main-v10: main-v9's practice fights without the value rescale

main-v9 (docs/entity-learning-v9.md) switched on three changes together from main-v8
round 60. Over 38 rounds its training floor fell from about 23.7 to 19.5, policy
entropy rose from 0.44 to 0.57 and the judge's big-picture explained variance fell
from 0.40 to about 0.15. Its three tests (rounds 10/20/30) averaged 25.32 against
main-v8's last three 26.30, both per fixed game.

## Cause

A diagnostic (not training) measured how hard each loss term pulls on the shared
layers, on 12 sampled games per player (artifacts/entity-learning/diagnose-v10):

| weights | value scale | value / policy pull on shared layers | total gradient norm | kept by clip 1.0 |
|---|---|---|---|---|
| main-v8 r60 | 1 | 0.03 | 1.02 | 95% |
| main-v8 r60 | 10 (main-v9 start) | 10.8 | 15.3 | 7% |
| main-v9 r39 | 10 | 10.3 | 8.1 | 13% |

Scale 10 multiplies both the value error and the rescaled output weights by 10, so the
value term's pull on the trunk grows about 100x and more, not 10x. After clipping, the
policy step was about one fifteenth of main-v8's. The value term dominated the shared
layers, the policy drifted (entropy up) and play got worse.

## What changes (each a plan switch)

- **Starts again from main-v8 round 60** (`continue_from` round 60, inheriting its
  schedule: learning rate 3.75e-5, 384 runs a round). main-v9's weights are not used.
- **Value scale back to 1** (`ppo.value_scale` 1.0), main-v8's setting.
- **Learning rate held** (`plateau_rounds` = `NEVER`). The automatic halving judged
  noisy sampled training floors and fired in both main-v8 and main-v9 without a real
  plateau. The rate changes only by hand.
- **Branch weight capped at 16** (`ppo.branch_weight_cap` 16, was 64): each branch
  decision weighs at most as much as 16 ordinary big-picture decisions. With the
  declared 10% share main-v9 hit about 60.
- **Branch reports per menu**: each round's `branches` adds `by_menu` (pairs compared
  and mean result gap per menu kind) and `compared_pairs` (menu, better answer, worse
  answer, gap). Reports only.
- **Three-test average**: each test records `last_3_tests`, the per-game mean floor of
  the last three tests (failed games out), shown on the TEST line. One test resolves
  about 2 floors (95%); three about 1.3.

Own-run practice fights and paired branches (drawn without replacement, unbiased pair
credit) stay as in main-v9.

## Judging

Compare main-v10's three-test averages to main-v8's last three (26.30). Healthy signs:
entropy near 0.45 and big-picture explained variance at 0.4 or above. A clear fall by
round 20 stops the run.

## Check

`control-v10` is control-v9b on the main-v10 settings, starting from main-v8 round 60:
two tiny rounds checking the start, the cap and the new reports live.
