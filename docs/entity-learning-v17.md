# main-v17: the critic learns on its own, credit outside fights, a 256-game test

## Why

main-v16 fixed the training games' randomness outside fights (training floors back to
about 26), but its fixed test stayed flat: 27.305 at round 10, −1.0 ± 2.7 floors paired
with main-v15 round 20. The critic still forecasts little: on games it had never seen,
its values explain about 4–6% of how runs end for choices outside fights. Those choices
take their credit from that critic, so their learning signal is mostly noise.

At Ascension 8 and above, what a choice does in the next few floors matters a lot (an
expensive card cannot wait for energy or synergy later). So credit for choices outside
fights should be able to look nearer, if the evidence says a nearer horizon ranks
choices better.

## Changes

Everything is declared in `PLANS["main-v17"]`. It continues from main-v16's latest saved
state with new training worlds (`SP1RESH1FTA8E8`). Nothing chooses for the player.

1. **The critic's own phase.** After each round's policy update (which no longer moves
   the critic), the critic trains separately:
   * on this round's fight choices, plus a 25% sample of choices outside fights from
     this round and from earlier rounds, up to `critic_rounds` (6) rounds back. Samples
     are kept in `critic-history/rNNNN.pkl` (the last 12);
   * with 10% of this round's games held back (`critic_holdout`), checked 4 times per
     pass;
   * for at most `critic_epochs` (2) passes. It stops when `critic_patience` (2) checks
     in a row bring no gain, and keeps its best weights.
   * Each round records it in `critic_phase`: steps, updates, stop reason, and held-back
     error and R² before and at best.
2. **The critic's targets stay long-range.** The critic always learns values for
   `critic_lam` 0.998, so changing `run_lam` live changes only the player's credit, never
   what the critic is fitted to.
3. **The per-floor fallback.** For each act, the round compares the critic's error on its
   choices outside fights (read before the update, so unseen) with the error of a plain
   table: the average result by act and floor over the last `critic_rounds` rounds
   (floors with fewer than 20 choices use the act's average). If the critic's error is
   more than `floor_fallback` (1.0) times the table's, with at least 50 choices, that act's
   choices outside fights take their credit from the table instead. Only the credit chain
   outside fights changes; fights keep the critic. Each round records `credit.acts`
   (errors and which source each act used).
4. **The credit check.** Pair starts already replay one choice two ways and keep the
   result of each. At this round's pair starts, the round saves what each candidate
   credit (lambda 0.8, 0.9, 0.95, 0.98, 0.998; critic or floor table) says about the
   original choice (`credit-check/rNNNN.json.gz`). The next round compares them with the
   pair results. `credit_check` in each round has the cumulative correlation and sign
   agreement per candidate, and `best`. Saved past games lack the values and rewards
   needed to do this offline, so the check runs online from the start of main-v17.
   `run_lam` starts unchanged at 0.998 and is lowered live only when a nearer lambda is
   clearly better here.
5. **A 256-game test.** The fixed test now has 256 games (ED0001–ED0256). The first 128
   are the same games as before; the banner also shows their mean (`first 128 games`),
   and the paired comparison with main-v16 uses them. A test takes about twice as long.

## Live settings

As in main-v16 (`docs/entity-learning-v16.md`), `tuning.json` is read once per round,
between rounds. main-v17 adds:

| Setting | Meaning | Bounds |
| --- | --- | --- |
| `critic_rounds` | Rounds of history the critic trains on, and the floor table covers | 1 to 12 |
| `critic_holdout` | Share of this round's games held back for early stopping | 0.02 to 0.3 |
| `critic_epochs` | Most passes per round | 1 to 4 |
| `critic_patience` | Checks without gain before stopping | 1 to 8 |
| `floor_fallback` | Fall back to the floor table where the critic's error is above this × the table's | 0 to 10 |

`run_lam` stays live (0.5 to 1). Both rate schedules start with `"continue"`, from
main-v16's current rates, falling over 30 rounds to 5e-5 (player) and 1.5e-5 (critic).
The test size, `critic_lam`, value scale, model and inputs are not live.

## Control and start

`control-v17` uses main-v16's latest state for two tiny rounds, with `critic_rounds` 2.
Beyond the earlier checks, every round must record a critic phase with held-back games
and updates, a policy fit that left the critic alone, credit by act, floor targets and
the new live settings; the last round must have used critic history and a credit check.

`scripts/start-entity-v17.sh` runs control-v17, control-check and then main-v17. Run it
after main-v16 has stopped and the main checkout has pulled this change. If the control
fails, main-v16 resumes from its last saved round.

## Tests

`tests/test_entity_v17.py` covers the plans, the new live settings (v16 files
unchanged), critic targets fixed when `run_lam` changes, the fallback reaching only the
credit chain outside fights, credits recorded at pair starts, the credit check against
numpy, the floor table, the critic phase keeping its best weights without touching the
player, a fake three-round run, the 256-game banner and the console line.
