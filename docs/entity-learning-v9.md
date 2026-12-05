# main-v9: own-run practice, value units and paired branches

main-v8 stopped improving after about round 16: the training mean floor stayed near
23.5 and the 128-game test near 25-26.5 at both learning rates. Three findings from
the plateau investigation (2026-12-04) motivate main-v9:

- **Practice was on the wrong fights.** Practice fights came from an old player's
  games: Act 1 starts almost only (307 Act 1 bosses, 6 Act 2, none in Act 3). main-v8
  dies mostly at the Act 1 and Act 2 bosses (137 and 148 of 640 test deaths) and wins
  the Act 2 boss only about 30% of the time.
- **The value signal was unmeasured.** Its loss (about 0.008) is on the raw reward
  scale, while policy advantages are normalized, so the value term pulls on the shared
  layers roughly ten times less hard than the policy term. Nothing showed how well it fits.
- **The run-level choices are not learning.** Across 216 rounds of v6-v8 the deck at
  the first boss stayed at about 21 cards with 10 starter cards and fewer than 2
  upgrades. A card pick or a campfire choice gets credit only through a long chain
  ending in noisy fight results.

main-v9 is main-v8 with one change for each. Every change is a switch in the plan
(`PLANS["main-v9"]` in `src/spireshift/entity_training.py`). No rule makes a game
choice: every choice after a start is the player's own sampled answer.

## 1. Practice from the player's own games

`own_fight_starts` / `own_fight_attempts` (set `"own_fight_starts": {}` to turn off).

After each round, the trainer picks elite and boss fight starts from that round's own
full runs: per act and fight type, a declared number drawn at random among every such
fight the runs reached (`src/spireshift/entity_sources.py`). The next round plays each
start (bosses twice, elites once) from that exact game state with that game's own deck.

To reach the start, the worker replays the recorded game's answers with no model call
(`ReplayChooser`). Every recorded menu is checked against its recorded digest, so a
replay that drifts stops the game with an error instead of practicing a different
state. The cycle guard sees exactly the same menus and answers as in the recorded
game, so its memory at the start is the recorded game's memory. The practice ends
when the fight ends; the last step takes the value of the state after the fight, like
the old practice fights.

The plan asks per round for Act 1/2/3 bosses 8/8/4 (each played twice) and elites
6/8/4 (each once), 58 fights at most. Act 3 fights are rare (about 14 of 384 runs clear
Act 2), so that act's shortfall is recorded each round and never refilled. The old
player's practice fights are turned off (`"fight_starts": {}`).

**Found while building this:** the old practice kind ("fight") starts the player at a
fight's first menu but only begins recording fights from the next one, so each old
practice game ran through the practiced fight and on to the end of the following
fight. That data was still valid experience, just longer than intended. main-v9's own
practice records the practiced fight itself. The old kind is left unchanged so that
main-v8 behaves the same if it is resumed.

## 2. Value units, and measuring the fit

`ppo.value_scale` (10; set 1.0 to turn off).

Every reward is multiplied by 10 before credit, so the value is learned on a ten
times larger scale. Advantages are normalized per level either way, so the policy's
direction is unchanged; what changes is how strongly the value error trains the
shared layers. When main-v9 starts from main-v8's weights, the value output (and
Adam's moments for it) is rescaled once by 10, so its first predictions equal main-v8's
in the new units (`convert_value_head`, recorded in `progress.json`
`value_head_conversion`). The side predictions are unchanged.

Every round now records `fit.value_check`: for big-picture choices and for fight
moves, explained variance of the played values against their targets (1 = perfect,
0 = no better than a constant), the target spread and the error. It also records
`runs.deck` choice rates: card rewards offered and the skip rate, shop removals
offered, opened, done and cancelled.

## 3. Paired branches at choices outside fights

`branch_points` (per menu kind) and `ppo.branch_share` (set `"branch_points": {}` to
turn off).

After each round, the trainer picks 32 menus outside fights from that round's own runs:
12 card rewards, 6 campfires, 6 shop screens, 4 events and 4 map choices, each with
at least two answers. For each one, the next round plays two games that replay the
same recorded game to that menu. There the pair's two answers are drawn from the
policy without replacement, so they always differ (`PairChooser`): side 0's is the
ordinary draw from its stream, side 1's a draw with side 0's answer removed. Both
then play on with one shared stream, to the end of the next boss fight (or a death or
a win). The end value is the judge's value of the state after that boss.

Each side's result is the sum of its rewards plus that end value. Answer a's
advantage is `w * (R_a - R_b)` and b's is the negative, with
`w = 1 / (1/(1 - p_a) + 1/(1 - p_b))` from the two answers' policy probabilities. This
is the unordered-set policy-gradient estimator with its built-in baseline (Kool, van
Hoof and Welling, ICLR 2020) for a set of two: an unbiased policy-gradient estimate.
A test checks this exactly over every possible pair. Only the branch decision is
learned from a branch game: none of its later moves are, and it has no value target.
Only single-menu answers are branch points (multi-part card selections are left out).

**Found by the first live check:** control-v9 first let each side draw independently.
All 4 pairs drew the same answer (the policy is very sure at most of these menus), so
nothing was compared. control-v9b, with pairs drawn without replacement, compared
6 of 6.

Branch decisions are normalized as their own group and get `branch_share` = 10% of
the round's big-picture policy loss. With about 38,000 ordinary big-picture steps and
up to 64 branch steps a round, each branch step weighs about 66 ordinary steps,
capped at 64 (`branch_weight_cap`).

## How the three fit together

They are built to run together without double-counting or crowding out:

- **Full runs are unchanged.** There are still 384 runs a round (the inherited
  schedule). Practice fights and branches are added on top, chosen from the previous
  round's runs. Round 1 has none yet.
- **Separate credit.** Practice fights use the normal two-level credit. A branch
  decision gets only its pair's comparison, never the judge's advantage. The
  recorded prefix games are never experience, so no move is counted twice.
- **The value scale applies to everything.** Run, practice and branch results are all
  in the same units. Branch results use the same bootstrap judge, but only as an end
  value shared by both sides.
- **Each mechanism has its own report.** Each round records `own_fights` (fights and
  wins per type and act), `branches` (pairs, compared, same answer, missing side,
  mean result gap, and how the branch games ended), `fit.branch` (the weight actually
  used), `fit.value_check`, `seconds_by_kind`, `sources_played` and `sources_taken`
  (with shortfalls).

## Compute split

These estimates come from main-v8 round 52's timings: about 23 game-seconds per full
run, and about 0.06 s per replayed menu.

| Work | Games per round | Share of game time |
|---|---|---|
| Full runs | 384 | about 75% |
| Own practice fights | up to 58 (replays of 200-650 menus each) | about 13% |
| Paired branches | 64 (32 pairs) | about 11% |

Dropping the old practice fights (about 1,500 game-seconds) pays for most of this.
Rounds should be about 10-15% longer than main-v8's. `seconds_by_kind` records the
actual split every round.

## Judging it

The test is unchanged: the same 128 greedy development games every 10 rounds,
compared seed by seed with main-v8 (excluding failed games). The first checks are:

- `own_fights` Act 2 boss win rate should rise over the rounds.
- `fit.value_check` explained variance should stay positive and rise.
- `branches.compared` should be all 32 pairs (fewer only if a branch game fails).
- Deck stats should start to move: starter cards at the first boss, upgrades, skip
  and removal rates.

A failed practice or branch game counts toward the existing 5% failure stop, so a
replay that does not reproduce stops the run early instead of training on the wrong
states.

## Run

main-v8 must be stopped first; main-v9 starts from its latest saved round, with its
learning-rate schedule:

```bash
caffeinate -i scripts/run-entity-learning-v1.sh train main-v9 --processes 8 >> artifacts/entity-learning/main-v9/train.log 2>&1
```

(`mkdir -p artifacts/entity-learning/main-v9` first if the log folder does not exist.)
Tests: `tests/test_entity_v9.py`.
