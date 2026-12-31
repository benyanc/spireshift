# main-v38: deck lessons that leave the other choices alone

main-v37 taught Act 1 card offers behind several decks in a step of its own after each round's
update (`docs/entity-learning-v37.md`). It worked: over ten rounds the player's reaction to the
deck went from 0.02 to 0.43 of agreement with the forecasts, and its favourite card changed with
the deck in 6.7% of cases instead of 1.0% (the forecast's: 19%).

## What went wrong

The step also made the player less sure of choices it was not about. On the same saved menus,
main-v37's round 11 player against main-v36's round 30 player (mean entropy):

| Choice | main-v36 r30 | main-v37 r11 |
|---|---|---|
| Fights, Act 1 | 0.40 | 0.48 |
| Fights, Act 2 | 0.31 | 0.41 |
| Fights, Act 3 | 0.28 | 0.36 |
| Card rewards, Act 2 (not taught) | 0.30 | 0.62 |
| Shops, Act 2 | 0.49 | 0.66 |

Training games are played by those odds. They averaged 32.7 floors in rounds 2 to 10, against 34.6
in main-v36. The round 10 test plays favourites only: 38.2 floors (level) and 48 wins (main-v36's
tests: 63, 64, 64).

One lesson step from main-v36's player reproduces it: shops +0.09, later card rewards +0.24 at once,
and fights about +0.01 every round, which the round's own update does not take back. The anchors
were drawn at random, so few were shops or later card rewards. In fights a small divergence each
round is allowed, it always leans to the less sure side, and the next round starts from there.

## What changes

1. **Every kind of choice is held in equal numbers:** early fights, later fights, shops, later card
   rewards, and the rest (`anchors_by_kind`), twice as many per update, twice as firmly
   (`deck_anchor` 10).
2. **Becoming less sure has a price.** A rise in a kind's mean entropy is a cost of its own
   (`deck_steady` 0.25). See the trials below for its size.
3. **The learning rate fades out** over the step, and `deck_closing` (40) last updates only put the
   other choices back.
4. **It is measured on choices the step never held** (a fifth of the anchors):
   `fit.decks.other_choices_looser`, by kind.

## Trials on saved games

984 lessons from 150 of main-v37's round 11 games, taught to main-v36's round 30 player for several
rounds in a row, measured on about 1,700 choices the step never held (change in mean entropy; the
game's own round update is not part of this):

| Step | Rounds | Early fights | Later fights | Shops | Later card rewards | Reaction to the deck |
|---|---|---|---|---|---|---|
| main-v37's (other sample) | 2 | +0.012 | +0.013 | +0.080 | +0.265 | 0.26 |
| `deck_steady` 1 | 6 | -0.020 | -0.029 | -0.017 | -0.008 | 0.37 |
| `deck_steady` 0.4 | 6 | -0.014 | -0.015 | -0.015 | -0.016 | 0.39 |
| **`deck_steady` 0.25** | 6 | -0.009 | -0.008 | -0.003 | +0.004 | 0.40 |

At 0.25 the favourite changed with the deck in 3.3% of cases after six rounds over the same
lessons (1.0% before). Two other rules were tried and dropped: charging a change either way learned
half as fast and still let fights loosen by 0.004 a round, and steering by a running average
swung back and forth.

## Start

From main-v36's round 30 again, not from main-v37: nothing in training makes the loosened fights
surer again. main-v37 stays saved. `scripts/start-entity-v38.sh` runs control-v38 first.
`deck_steady` and `deck_closing` can be changed while it runs; `deck_steady` 0 is main-v37's step.

## How to judge it

- `other_choices_looser` near zero every round, and the round's fight entropy near main-v36's
  (0.50 to 0.54; main-v37 reached 0.58).
- Training floors near main-v36's 34.6.
- `before.favourite_changes` rising as in main-v37 (6.7% at round 10).
- Tests against main-v36's. The deck part is worth about a third of a floor to one floor per run,
  so one test cannot show it.
