# main-v16: calmer choices outside fights, its own critic rate, live settings

## Why

The fixed 128-game test has been flat near 29 for about 50 rounds: 29.7, 27.4, 29.4,
29.6, 30.6 and 28.3 at main-v13 round 20 through main-v15 round 20. The training games
meanwhile fell from about 27.5 to about 24.

* **Training games got more random outside fights.** The policy's mean entropy at
  choices outside fights rose from about 0.33 (main-v13) to 0.38 (main-v14 round 20) and
  0.42 (main-v15). Across 77 rounds, that entropy and the training floor correlate at
  −0.66, which accounts for about 2.2 of the lost floors. The bonus for that entropy was
  0.02, about 7× the in-fight bonus (0.003). The learning signal for those choices is
  mostly noise, so the bonus won once main-v14 raised the learning rate again
  (1.2e-4, from main-v13's decayed 3e-5).
* **The critic stopped forecasting runs.** For choices outside fights, the critic's
  values (read on each round's games before the update, so on games it had never seen)
  explained 10–20% of how runs ended late in main-v13 and about 0% in main-v15. The
  critic used the player's learning rate, so main-v14's restart sped it up as well.

## Changes

Everything is declared in `PLANS["main-v16"]`. It continues from main-v15's latest saved
state, with new training worlds (`SP1RESH1FTA8E6`) and the same 128 test games, so
tests pair game by game with main-v15's. Nothing chooses for the player.

1. **Entropy bonus outside fights 0.02 → 0.007** (`ppo.entropy`). The in-fight (0.003)
   and discard (0.003) bonuses are unchanged.
2. **The critic's own learning-rate schedule.** It starts at 3e-5 and falls to 1.5e-5
   over 50 rounds. The player's schedule continues from main-v15's current rate (no
   jump) and falls to 5e-5 over 50 rounds.
3. **Live settings** (`entity_tuning`), below.
4. **Critic accuracy reports** (`critic_accuracy` in each round of `progress.json`):
   * `unseen`: the critic's forecast for this round's choices outside fights, read before
     the round's update, so on games it has never been fitted on. Reported overall, by
     act, by floor band and by menu kind (groups under 20 choices are left out).
   * `seen_sample`: up to 4,096 of those choices, before and after the update on them. A
     large gain after the update with little unseen accuracy means the critic fits
     games but does not forecast new ones.

## Live settings

The run keeps `artifacts/entity-learning/main-v16/tuning.json`. It writes the file when
it first starts, with the plan's values, and reads it once per round, between rounds:
after the round's games come back, before that round's practice and pair starts are
chosen and before its update. A change never applies in the middle of a round.

| Setting | Meaning | Bounds |
| --- | --- | --- |
| `learning_rate` | The player's rate schedule (below) | rates 1e-6 to 5e-4 |
| `critic_learning_rate` | The critic's rate schedule (below) | rates 1e-6 to 5e-4 |
| `entropy` | Entropy bonus outside fights | 0 to 0.1 |
| `fight_entropy` | Entropy bonus in fights | 0 to 0.1 |
| `discard_entropy` | Entropy bonus for potion discards | 0 to 0.1 |
| `branch_weight_cap`, `group_weight_cap` | Pair weight caps | 1 to 128 |
| `run_lam` | How far back credit reaches for choices outside fights | 0.5 to 1 |
| `target_kl` | Update-size cap: a round's update stops past this change | 0.002 to 0.2 |
| `clip` | Update-size cap per choice (PPO clip) | 0.05 to 0.5 |
| `branch_points`, `pick_pairs`, `potion_pairs` | Pairs per round, by menu kind | 0 to 64 each |
| `removal_pairs` | Removal pairs per round | 0 to 64 |
| `boss_practice` | `loss_rate` (weighted toward bosses it loses to) or `uniform` | |
| `boss_starts` | Boss practice starts per act (`"1"`, `"2"`, `"3"`) | 0 to 32 each |

The value scale, minibatch size, model, inputs and game build are not live. Changing
them still needs a new plan.

**Rate schedules.** Each schedule is
`{"start": rate, "rounds": n, "floor": rate, "hold": false}`. The run works out each
round's rate as a cosine from `start` down to `floor` over `n` rounds, then holds it.
* Editing `rounds` or `floor` starts the new cosine from the current rate, so the rate
  does not jump.
* Editing `start` jumps to the new start on purpose.
* `"hold": true` keeps the current rate.
* `"hold": 4e-5` sets that rate.
* Setting `"hold": false` again continues the cosine from wherever the rate then is.

**Safeguards.**
* Each field is checked on its own. A missing, mistyped or out-of-bounds field keeps its
  last value, and the problem is recorded.
* An unreadable file keeps every value.
* Unknown fields are ignored and reported.
* Nothing in the file can stop the run.

**Record.**
* Every round records the values it used, the file's SHA-256, what changed since the last
  round and any problems (`tuning` in each round), plus both rates.
* The console prints a `settings rN:` line whenever something changed or the file has a
  problem.

**When to change.** Change settings just after a test, so each 10-round test block runs
on one set of values and the paired tests stay comparable.

## Control and start

`control-v16` is the short live check. It uses main-v15's latest state and two tiny
rounds of 8 runs, with the same live settings and reports, and it promotes nothing.
Beyond the earlier checks, it requires every round to apply its settings cleanly with
both rates recorded, and a critic accuracy report.

`scripts/start-entity-v16.sh` runs control-v16, then control-check, then main-v16 in the
background. Run it after main-v15 has stopped and the main checkout has pulled this
change. If the control fails, main-v15 resumes from its last saved round.

## Tests

`tests/test_entity_v16.py` covers:
* plans and the first settings file;
* valid edits, bad fields and unreadable files;
* bounds;
* how live values reach settings and the plan;
* rate schedules: decay, edits without a jump, a deliberate jump, and hold and release;
* the critic report;
* a fake three-round run whose file is edited mid-run (applied at the next round
  boundary, the bad field kept and reported);
* the console lines.
