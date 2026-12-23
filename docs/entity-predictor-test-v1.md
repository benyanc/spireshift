# The predictor test: how well could any predictor compare two answers?

## Question

The player learns most deck and path choices through the critic, which predicts the rewards
still to come. In main-v24 to main-v28 the critic's credit agreed with the winners of paired
games at a correlation of only 0.05 to 0.19. Before improving it, this test measures how much
of a choice's result can be known at all.

## The games (`entity_predictor_test`)

- 99 choices from main-v28's saved round-11 games, at most one per game: card rewards, skip
  or take, map moves, campfires, upgrades, removals, shops, events and Ancients.
- Both answers of each choice, drawn once from the player, then fixed. Sixteen replays each,
  played to the end of the game by main-v28's player (`weights/play-r0012.pt`).
- Replays differ in the player's later draws and in the game's own luck. On the first move on
  the map after the answer the room is entered from a save with fresh random streams and a new
  order of the unseen events, elites and relics (`with_new_luck`). Without this, all sixteen
  replays would meet the same hidden shuffle, which no player can see, and a perfect predictor
  would look better than one can be. The coming normal fights, the maps of later acts and the
  bosses stay fixed, so the ceiling is still slightly generous.
- Measurement only. The games are not training data for the player.

## The comparison (`entity_predictors`)

A predictor is asked at the first map screen after each answer, the rewards paid until then
are added, and the difference between the two sides is compared with the average difference
over the replays. `ceiling` splits the measured spread into true differences and luck.

- **formula**: a ridge regression on HP, max HP, floor, gold, deck size, upgrades, basic
  cards, curses, relics and potions, per act.
- **critic of main-v28**: today's.
- **own** and **human-own**: critics from main-v28's playing network with a fresh value
  output, taught by the kept choices of recent rounds, without and with 100,000 states from
  36,000 human Ironclad runs first.

## Files

Each game is reduced to a small row when it ends and its files are deleted. What stays is
about 42 MB in `artifacts/entity-learning/predictor-test-v1`.

`python -m spireshift.entity_predictors clean` deletes the candidates' weights once they are
compared; their reports and `assessment.json` stay.

## Results (2026-12-23)

3,168 games, 34 of them without a result (one shop choice could not be replayed, two games
stopped), 98 choices judged. Results are in reward units.

**What can be known.** The two answers of a choice truly differ by about 0.07 (at most 0.10,
95% bound), while luck moves a single replay's difference by 0.41. So:

- Even a perfect predictor would agree with single paired games at a correlation of only
  about 0.17 (at most 0.23), and with sixteen-replay averages at about 0.56.
- The 0.05 to 0.19 seen in main-v24 to main-v28 is therefore close to what one paired game
  per choice can show. It says little about how good the critic is.
- 13% of the choices had a clear winner after sixteen replays; about 5% would by luck alone.
- By kind the samples are small (4 to 14 choices). Removals, upgrades at a campfire and
  Ancients showed the largest differences, card rewards none that could be measured
  (at most 0.02).
- A nearer result, HP after the next elite or boss, is less noisy (0.26 against one replay)
  but agrees with the whole game's average at only 0.24, so it is not a substitute.

**The predictors**, asked at the next map screen. "States" is the share of the spread of
results explained on 4,139 map screens of main-v28 games that no critic trained on.

| Predictor | Correlation with the average difference (90% range) | States |
| --- | --- | --- |
| Simple formula | 0.03 (-0.16 to 0.20) | 10.1% |
| Critic of main-v28 | 0.23 (0.07 to 0.38) | 14.3% |
| New critic, own games | -0.13 (-0.32 to 0.05) | 9.0% |
| New critic, human games first | -0.10 (-0.29 to 0.08) | 9.9% |
| Highest possible | about 0.56 | not measured on these screens |

On the 196 replayed states a perfect predictor would explain 33% of the spread of results
and main-v28's critic explains 16%, so there is room to improve the worth of a state.

**Improvements tried, in the agreed order**

1. *Averages of many replays*: a correction on the critic's own features learned from the
   replays, every choice predicted with its fold left out, gives 0.20 to 0.23. No gain; 98
   choices are too few to teach from.
2. *Nearer results*: main-v28's critic trained further on 148,269 kept choices, also
   predicting the next elite or boss fight. Its held-back error only rose, so the best
   version is the unchanged start.
3. *Human runs*: 100,000 states from all 36,453 eligible runs. No measurable gain over the
   same training without them. More states per run were not tried.
4. *Averaging the critics*: 0.03 to 0.11, below today's critic alone.
5. *A bigger predictor*: not tried. It was last in the order.

**Limits.** The predictors' ranges overlap, so only large differences would show. The new
critics were trained once each, for three passes over twelve rounds of games, while
main-v28's critic has learned across many runs. The new
critics' stopping points were chosen on screens that overlap the state check, which favours
them there, and they still scored lower. The formula was fitted on the other half of those
games. The test's own games were left out of all of this. Averaging the critics was tried
once in a throwaway script.

**Decision.** No candidate beat main-v28's critic, so main-v29 keeps it and starts with the
six repairs alone.
