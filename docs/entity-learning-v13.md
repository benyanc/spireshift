# main-v13: tries for card removal and potions

Through round 10, main-v12 improved fights and deck choices, but card removal and potion
use did not move. Removal is rarely opened (about 0.5% of shop choices), so the player
almost never sees what removing a card is worth. Potion pairs played to the end of the
game mostly tie: one drink or discard is a small change in a long run, and the many
later draws drown it out.

main-v13 continues from main-v12's latest saved state and changes four things, all in
`PLANS["main-v13"]`. Nothing chooses for the player: no card or choice rules.

## Changes

1. **Removal pairs.** About 8 shop menus a round that offer the card removal (and
   another answer) become grouped pairs, like the potion pairs: one side draws the
   removal, the other side draws from everything else, both from the player's own
   policy restricted to its group, then they play on to the end of the game with shared
   draws. The credit is unbiased: side 0 gets P(removal)·(R₀ − c), side 1
   (1 − P(removal))·(R₁ − c), with c the critic's value of the menu. After the removal
   opens, the player picks the card itself; only the shop answer is credited.
   (`removal_pairs: 8`, group `"remove"`, `entity_policy.removal_answers`.)
2. **Potion pairs scored after the next elite or boss fight.** A potion pair's score is
   now its rewards up to the first menu after the next elite or boss fight ends (the
   current fight counts when the pair starts in one), plus the critic's value of that
   menu (`potion_score: "elite_boss"`). Each potion start is played 3 times
   (`potion_replays: 3`) with different draws: the first replay still plays on to the
   end of the game, the other two stop at the scoring menu. The three replays share the
   start's weight (each counts a third). A side whose game ended before such a fight
   ends keeps its whole result.
   The first replay records both scores, so each round reports how often the early
   score and the whole-game result order the two sides the same way (`score_check` in
   the round's branch report: pairs, ties, same order, mean gaps).
3. **Less Discard randomness outside fights.** The Discard entropy weight outside fights
   goes from 0.01 to 0.003 (`ppo.discard_entropy`). The other entropy weights are
   unchanged (0.02 outside fights, 0.003 in fights).
4. **Higher weight cap for potion and removal pairs.** Grouped pairs' per-step weight
   multiplier may reach 32 (`ppo.group_weight_cap`); card, shop and other branch pairs
   stay capped at 16 (`branch_weight_cap`). The fit report gives the grouped multiplier
   and the share of the big-picture loss from potion and removal steps
   (`group_weight_multiplier`, `potion_share_of_big_picture_loss`,
   `removal_share_of_big_picture_loss`), so the update sizes can be watched.

The learning-rate cosine continues from main-v12's last round instead of restarting
(`learning_rate_decay.continue`): main-v13's round 1 uses main-v12's next rate.

main-v13 also plays with the game speedups (`speedups: "entity_game_speedups_v1"`,
docs/entity-game-speedups-v1.md): a faster screen converter (v18) and faster
bookkeeping around each choice, checked to give exactly the same inputs, answers and
records as before.

## Logging and time cost

Each change is reported on its own:

* Removal pairs: `fit.branch.removal_steps`, `removal_advantage_rms`, and the
  `removal` row of the branch report's `by_menu`.
* Early potion scores: `branches.score_check`.
* Weights: `fit.branch.group_weight_multiplier` and the loss shares.
* Time: the branch games report `seconds_by_menu` (summed game seconds by menu kind,
  including `potion_drink`, `potion_discard` and `removal`), so the extra cost of the
  removal pairs and potion replays is measured directly. The replays that stop at the
  scoring menu are shorter than whole games.

## Checks

`PLANS["control-v13"]` is a short live check from main-v12's latest state: two tiny
rounds of 8 runs, with 2 drink, 1 discard and 2 removal pairs, so round 2 plays removal
pairs and replayed, early-scored potion pairs. Nothing is promoted.

Unit tests: `tests/test_entity_v13.py`.
