# Paired branch advantages at between-fight decisions: result

The owner ran `scripts/run-branch-signal-v1.sh` on November 28, 2026. It took
61 minutes of wall time; the 10,400-second figures are probe time summed over
six parallel workers. It produced 12 verified source games and 70 decision
points. Every option at a decision used the same 8 sampling streams, a total
of 1,816 replays.

Checks:
- The report was written only after every frozen-state check passed.
- No failed-probe directory remains.
- At every point, the unforced replay reproduced the source game.
- Zero optimizer updates or labels.

The outcomes use privileged branch futures, so this is a measurement only.

The outcome horizon is the end of Act 1 or death. The score is Act 1 clear
first, then floor reached, then HP. Every choice after the forced option,
including which card Smith upgrades, is the frozen model's own sample. The
intervals below are decision-clustered bootstraps (4,000 resamples) over
these points.

| Comparison | Points | Act 1 clears (of 8 per point) | Streams better / worse | Mean outcome difference [95%] |
| --- | ---: | --- | --- | --- |
| Smith vs Rest (model picked Rest at all 18) | 18 | Rest 51, Smith 21 | 8 / 77 | −22.3 [−36.4, −9.9] |
| Shop removal vs model's own pick | 16 | Pick 33, removal 23 | 39 / 60 | −8.2 [−18.4, 2.0] |
| Card reward Skip vs model's own pick | 33 | Pick 10, Skip 14 | 61 / 69 | +1.6 [−1.8, 5.6] |

By HP at the rest site, Rest vs Smith Act 1 clears were:
- below 50% HP: 28 vs 13 (10 sites);
- 50–90% HP: 15 vs 0 (4 sites);
- at 90% HP or more: 8 vs 8 (4 sites).

Among card rewards, the model's own pick had the best mean outcome at 14 of
36 points. The differences between cards are mostly within one floor.

## Reading

- Under this model's own downstream play and an Act 1 horizon, Rest is
  clearly better than Smith. The healing buys survival in fights it plays
  poorly, and its upgrades don't pay off before the run ends. The 99.5% Rest
  preference matches the measured signal, so it is not an obvious learning
  failure. Only at near-full HP is there no measured cost to Smith.
- Removal and skipping show no measured gain within Act 1.
- This reverses the earlier hypothesis that deck building is the main lever.
  The between-fight choices measured here are roughly locally right for how
  the model fights. The bottleneck is combat in elites and bosses. The two
  lookahead panels show that sampling the model's own actions almost never
  finds a boss win. The model's combat distribution itself has to improve.
- Limits:
  - It is only 18 rest sites and 6 worlds.
  - The Act 1 horizon undervalues long-term deck value. That only starts to
    matter once runs survive Act 1.
  - The model picks which card to upgrade.

## Next step

Test whether a broader combat search, not limited to the model's own
samples, can win the bosses these decks reach. At each elite or boss turn,
candidate turns would come from uniform play over the full legal menu as
well as from the model. The search would keep its best line from earlier
turns. If boss survival rises well above 1 in 10, an expert-iteration loop
becomes viable: search proposes, the model is trained toward search choices.
If it does not, combat search needs a learned value estimate before
distillation.

Evidence: [native-branch-signal-result-v1.json](evidence/native-branch-signal-result-v1.json).
