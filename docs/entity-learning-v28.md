# main-v28: the Smith's cancel learned in pairs, behaviour alarms, a v24 start

## Why

The main-v27 assessment (2026-12-20) found:

- **Every Smith was cancelled.** From main-v26 round 19 on, and in every main-v27 round,
  the player chose Smith at a campfire, then "Cancel selection" at the card menu, then
  rested (main-v27 round 16: 390 of 390 Smiths; its round-10 test: 0 of 191). Upgraded
  cards in the deck at the first boss fell from about 1.9-2.1 (main-v24) to 1.2. Training
  games upgraded about 93% of Smiths in main-v24, 89% in main-v25 and 86% in main-v26's
  first round.
- **Why it happened.** Since main-v22 (PR 185) a campfire pair's Smith side cannot cancel:
  it must upgrade a card. That made Rest-against-Smith pairs honest, but it also meant no
  pair ever compared the card menu's own Cancel with an upgrade. That choice was learned
  only from ordinary games, through the critic. Resting pays a sure HP reward at once; an
  upgrade pays later, in fights, with much noise, and the critic outside fights is weak
  (its credit agrees with pair winners at a correlation of about 0.1). Cancel then Rest
  looked better and drifted to always. At P(Cancel) near 1, pairs starting from those
  weights would teach it back only very slowly.
- **Tests fell after main-v24.** main-v24's four tests averaged 32.72 floors. main-v26's
  were 31.16 and 29.76, main-v27's 29.49 (paired against main-v24's average: -3.12 ±
  1.48). Training floors stayed about flat. The shadow critic did not beat the critic
  (pair correlation about +0.005), so it cost 3-14 minutes a round for nothing.
- **Nobody saw it for 20 rounds.** The upgrade rate was in every round's record, but
  nothing pointed at it.

## Change

Everything is declared in `PLANS["main-v28"]`: main-v27 with

1. **Cancel-or-upgrade pairs** (`cancel_pairs` 16 a round, live). Each starts at the card
   menu right after a campfire's Smith (`entity_sources.cancel_menu`: the step after a
   rest site, a card selection asking to upgrade, offering a cancel and a card). It is a
   grouped pair, group "cancel", menu "upgrade_or_cancel":
   - side 0 draws from the policy over the cancel answers;
   - side 1 draws from the policy over the cards (every answer that neither cancels nor
     uses a potion) and then finishes its upgrade, as a campfire pair's Smith side does;
   - the weight is w = P(cancel) / (P(cancel) + P(cards)), and the credit baseline
     w R_a + (1 - w) R_b gives the two sides opposite advantages w (1 - w) (R_a - R_b),
     as in main-v27's Smith-only campfire pairs (`entity_ppo.branch_credit`).

   After its cancel, side 0 is back at the same campfire, where the cycle guard withholds
   Smith (it was taken from that identical screen), so it rests or does something else
   there: the pair compares "upgrade the card the policy picks" with "what the policy does
   instead". Both sides are played to the game's end and scored half after the next boss
   fight (the same fight on both sides, `campfire_mark_boss`) and half at the end, like
   campfire pairs. The model still makes every choice; the pairs only teach it.
2. **Behaviour alarms** (`behaviour_alarms`, reports only). Each round's training games and
   each test report a few rates with the number of menus they come from: Smiths that
   upgraded a card, Smith chosen when offered, card rewards skipped, shop removals opened
   and potions used in boss fights. A round (or test) prints `ALERT` lines when fewer than
   half of the Smiths upgraded, when a rate fell below half of the run's first round (first
   test), or when the skip rate doubled. Only rates read from at least 30 menus are
   compared. Recorded under `behaviour` in each round and test.
3. **Favourites** (reports only). Each branch game records the policy's probabilities of
   the pair's two first answers (or groups). The pair report's `favourites` gives, per pair
   kind, how often the answer the policy preferred won its pair, lost it or tied. At card
   rewards, pairs of two cards (`card_reward_selection:cards`) are kept apart from take or
   skip (`card_reward_selection:take_or_skip`): a won share well above 0.5 for two-card
   pairs means the policy's card taste agrees with the results.
4. **No shadow critic** (`shadow_critic` false). main-v27's per-level update check stays,
   and its two settings stay live (`live_kl_levels`: `kl_measure`,
   `big_picture_target_kl`); the shadow's own settings are not offered (there is nothing to
   switch to).
5. **Start from main-v24 round 40** (`continue_from` with `weights`, `weights_start`).

## Why start from main-v24 round 40

The decision rests on the four checks a rollback needs:

- **Tests.** main-v24's tests (33.74, 32.25, 32.25, 32.65; average 32.72) are the best of
  any run. Every run after it tested lower: main-v26 31.16 and 29.76, main-v27 29.49.
  main-v25 had no test.
- **Behaviour.** main-v24 upgraded about 93% of its Smiths; main-v26's later rounds and
  main-v27 upgraded none, and removals at tests were 0 in both. Weights that cancel every
  upgrade would teach the new pairs back only slowly (w (1 - w) is near 0 there).
- **What would be lost.** main-v25's 6, main-v26's 23 and main-v27's 16 rounds of
  training. Their fixes (shared luck, honest skip and campfire pairs, per-level update
  limits) are code and plan changes that main-v28 keeps; only their weights are left.
- **Hyperparameters.** Unchanged from main-v27 (learning rate 7.5e-5 held, critic 1.5e-5,
  update limits 0.03 in fights and 0.1 outside).

main-v24's trainer state was removed when finished runs were compacted (PR 197); its
weights files stay. So the start is built from:

- **The playing network:** `main-v24/weights/play-r0041.pt` (id `sha256:eb622b…`), the
  weights main-v24 had launched its round 41 with before it stopped. Rounds overlap, so
  these come from round 39's update; the round-40 update lived only in the trainer state
  (main-v25 started from it: `sha256:de44cb…`, no longer kept).
- **The EMA:** `main-v24/weights/ema-r0040.pt` (id `sha256:236fcf…`), the weights main-v24's
  round-40 test played (32.65), the same EMA main-v25 started from.
- **The critic and its optimizer:** main-v27's round-16 trainer state, the most trained
  critic (its pair correlation 0.11-0.19 against main-v26's 0.06-0.11).
- **The player's optimizer:** main-v27's, with its momentum zeroed and its per-weight step
  sizes kept (a fresh optimizer's first steps would be full-size on every weight).

Both file ids are declared in the plan and checked when loading, and the network shapes
must match. The start (and its record in `progress.json`) names main-v24 and round 40, so
the first test's paired comparison is against main-v24's last test. At start the run keeps
main-v27's trainer state (it is the critic's source) when compacting earlier runs.

## Checks

`control-v28` plays two tiny rounds from the same start (4 cancel pairs a round). Besides
every earlier control check, a cancel-or-upgrade pair must be compared, no cancel pair's
card side may leave its upgrade unfinished, every round must report behaviour rates and
favourites and measure its update per level, the v28 settings must be live, and the run
must have started from the declared weights files (`v28_problems`). Unit tests in
`tests/test_entity_v28.py` cover the plans and live settings, the cancel answers and
sources, the cancel chooser (both sides, potions left out, the weight, a card side that
selects before confirming), its credit and scale group, the favourites report, the
alarms and the weights start.

## Starting

```bash
nohup caffeinate -i scripts/start-entity-v28.sh >> artifacts/entity-learning/start-v28.log 2>&1 &
```

It refuses to start while another entity run is running, runs control-v28 and its check,
and starts main-v28 only if the check passes. New training worlds (prefix
SP1RESH1FTA8FL); the same 256 fixed tests; first test at round 10. Stop with
`pkill -TERM -g <process group>` (printed in start-v28.log) or `stop_after_round` in
`artifacts/entity-learning/main-v28/tuning.json`.
