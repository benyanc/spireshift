# main-v24: a larger, live share of the learning outside fights for pairs

## Why

main-v21 to main-v23 have stayed at about 33 floors on the 256 fixed test games for about
45 rounds. main-v23's three tests were 32.69, 33.22 and 31.82 (3-test average 32.56):
compared game by game, the average is -0.33 ± 1.21 floors against main-v22's two tests and
-0.12 ± 1.17 against main-v21's. Act 2 bosses stay at about 57% and Act 3 bosses at about
25%.

Fights learn well (the critic explains about 0.87 of fight results on new games). Choices
outside fights do not have a usable signal from ordinary games:

- The credit check (main-v17) compares the credit an ordinary game gave a choice with
  that choice's own pair result. Over main-v23's first 26 rounds (4,478 starts) the credit
  in use (lambda 0.998, critic) agreed in sign with the pair 51% of the time (correlation
  0.05). The best candidate (lambda 0.98) reached 0.07.
- The critic explains 0.15 to 0.28 of results outside fights on new games, and its own
  phase kept its starting weights in 15 of 26 rounds.

Pairs compare two answers from one menu on shared draws, so their result is a direct
measure of an answer. With `branch_share` 0.1 they took 8.6% of the policy loss outside
fights (their weight multiplier was about 11.6, under its cap of 25).

What the pairs already show (reports, not rules): with main-v23's committed upgrades,
Rest beat Smith at campfires (127 to 86 decided pairs in rounds 2-31, -0.040 ± 0.035),
mostly at 40-69% HP (59 to 32, -0.074 ± 0.069). From 70% HP up the two are close
(68 to 54, -0.015 ± 0.033), which matches how the player already behaves (it rests at 40-69% HP and
smiths about half the time from 70%). Skip-or-take and removal pairs show no difference.

## Change

Everything is declared in `PLANS["main-v24"]`: main-v23 with

1. `branch_share` 0.1 -> 0.3: pairs take 30% of the policy loss outside fights. Ordinary
   choices keep 70%, so menus without pairs still learn.
2. `branch_weight_cap` 25 -> 64 and `group_weight_cap` 32 -> 64, so the share is not cut
   short. At main-v23's round sizes the multiplier becomes about 45.
3. `branch_share` is live in `tuning.json` (bounds 0 to 0.6), read between rounds like the
   other live settings (`entity_tuning.V24_SETTINGS`), so it can be raised or lowered
   without a new version.

Pair counts and kinds, their scoring (half at the next elite or boss, half at the game's
end), randomness, boss practice, the critic and the learning rates are unchanged. The
policy learning rate continues held at 7.5e-5. The update-size limits (clip 0.2, target KL
0.03) still apply; main-v23's rounds moved 0.007 to 0.027, so there is room.

It continues from main-v23's latest saved state, with new training worlds
(`SP1RESH1FTA8FD`) and the same 256 fixed test games.

## What to watch

- `fit.branch.share_of_big_picture_loss` near 0.3 (replays keep it a little under).
- KL per round: if rounds start stopping at the KL limit, the larger pair weight is moving
  the policy faster than before.
- Pair menus' behaviour in tests (smith rate by HP, skip rate, removals) and the test
  floor, judged on the 3-test average paired with main-v23's and main-v22's tests.

## Running

`scripts/start-entity-v24.sh` runs the short check `control-v24` (main-v23's latest state,
two tiny rounds from saves with the new share), then starts main-v24 detached only if the
check passes. The check also asks that every round recorded the live `branch_share` and
that pairs took at least half the declared share of the last round's loss outside fights.
With `STOP_V23=1` it first asks main-v23 to stop after the round now playing and waits for
a clean stop; if the check then fails, it resumes main-v23 instead.
