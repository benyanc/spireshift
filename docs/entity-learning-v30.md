# main-v30: main-v29 continued, with the way comparisons teach replaced

main-v29's tests stayed level for 50 rounds: 31.9, 33.2, 34.4, 32.4 and 33.6 floors, and 25,
15, 19, 13 and 21 wins of the same 256 games. Its record pointed at how it learned outside
fights, more than at what it was shown. main-v30 continues it from its latest finished round
with eight changes, all declared in `PLANS["main-v30"]`. None of them makes a choice for the
player.

1. **Comparisons teach directly** (`direct_pairs`, `entity_direct`). Two games that differ in
   one answer used to teach through the policy gradient, which multiplies the result by the
   answers' own probabilities. At a menu the player was sure of, a comparison then taught
   almost nothing, and the scaling that gave every kind of comparison an equal share made up
   for it by magnifying whole kinds, two of them by about 100 million. When such an answer
   became likely the loss exploded (rounds 34 and 48). A comparison now pushes one number, how
   much likelier one answer is than the other, toward the answer that did better. The push
   grows with the gap between the results, on one scale for all comparisons, has a largest
   size (`pair_gap_clip`), and stops once the better answer is 19 times as likely or has moved
   by `move_limit` in this round. Each comparison counts for `pair_weight` ordinary choices.
   `branch_share`, `branch_weight_cap` and `group_weight_cap` no longer do anything here.
2. **Less certainty, smaller jumps outside fights.** In main-v29 about 80% of the campfire
   answers above 70% HP were over 99.99% certain, so games stopped trying the alternatives,
   and habits swung between rounds (the wish to upgrade: 0.62, 0.23 and 0.45 in rounds 10, 42
   and 50 on the same 500 menus). An answer past `certainty_cap` (99%) is now pushed back with
   a constant strength, and what it gives up goes to the other answers in proportion to their
   own probability. An answer that moved by more than a factor `exp(move_limit)` in one round
   is pushed back too. Tests play the likeliest answer, so this changes what training tries,
   not how a test picks. Being sure not to discard a potion is left alone.
   Trying it on the whole of main-v29's round 51 also found the old formula behind the loss
   blow-ups: the push on an ordinary answer grew with how many times likelier it had become,
   without end. A few answers are tried on purpose although the player gives them almost no
   chance (the 5% removal trials); one that became possible again overflowed. Past ten times
   (`ratio_cap`) the push now stays where it was, and an update without a finite size stops the
   run instead of reaching the player.
3. **Test Subject's later forms count** (`enemy_hp_rule`). It comes back twice, with 111, 212
   and 313 HP. A loss is credited by the share of enemy HP removed, and only the form on the
   screen was counted, so reaching the second form looked worse than doing no damage.
4. **A skipped card reward stays skipped** (`no_reclaim_all`). main-v27 did this for the
   skip-or-take comparisons; ordinary card-reward comparisons now do it as well.
5. **Game build v67** (`docs/game-build-v67-queue-lock.md`), with add-on declaration v6: two
   threads can no longer take from the host's queue at once ("Queue empty"). Build v66
   already held the Lord's Parasol repair.
6. **No potions in comparisons about something else** (`no_potion_pairs`). At maps,
   campfires, events (Ancients too) and the card menus they open, both answers are drawn among
   those that neither drink nor discard a potion. Potions keep their own comparisons.
7. **Every test's player is kept** (`keep_ema_every` 10).
8. **A test cut off by a stop is played again** on restart (`rerun_missing_tests`), before the
   next round starts.

`pair_weight`, `certainty_weight`, `certainty_cap`, `move_weight` and `move_limit` are live in
`tuning.json`. Every round's record has a `direct` report under `fit`: how many comparisons
taught, how far they moved, how many answers are near certain and the size of the update.

Left out on purpose: forcing rarely picked answers, fewer kinds of comparison, more work on
the predictor, and the Queen.

Checked, nothing to change:

- **The critic's optimizer after a rejected stretch of updates.** main-v29 already goes back
  to the whole optimizer state of the best check: both running averages and the step count
  of every parameter (`fit_critic`). Over its rounds 1 to 16 the critic's step count rose by
  216, exactly the updates that were kept. No other training phase goes back to earlier
  weights (the player, the shadow critic's pair head), and the shadow critic uses the same
  `fit_critic`.

## How the strengths were chosen

One whole update on main-v29's round 51 (1,078 games, 90 updates) from its own starting point,
with 50 clear comparisons (a gap of at least half the usual one) that still had something to
teach:

| `pair_weight` | clear comparisons moved the right way | largest update | over 99.99% certain after (0.58 without the limits) |
|---|---|---|---|
| 0, no limits | 24% | 0.6 | 58% |
| 12 | 64% | 16.9 | 50% |
| 24 | 70% | 33.7 | 49% |
| 64 | 72% | 89.7 | 49% |

12 is used: the differences above it are within luck, and it moves the rest of the play least.
`move_weight` is 4, because at 1 about 8% of the choices still moved past the limit (5% at 4).
This shows the comparisons are learned, not that the player gets stronger; the tests decide.

## What it is judged against

main-v29's own tests on the same 256 fixed games (above), and its training blocks of ten
rounds. One test's wins vary by about 4 or 5 either way by luck, so single tests decide little.
