# main-v20: closer boss tries, campfire and skip pairs to the act's end, side-only human games

## Why

main-v19 stopped during round 24 (rounds 1–23 recorded). Its saved logs showed:

* Repeated Act 2 boss tries taught little. Of 276 Act 2 boss starts with more than one
  try (rounds 2–23), 121 lost every try and 98 won every try; only 57 had both. A loss
  counted the same however close it came, so most groups had no better or worse side.
* Campfires and card rewards stayed one-sided. In round 22 it chose Smith at 1 of 690
  campfires at 40–69% HP and 327 of 1,001 at 70% or more, and skipped 5.3% of card
  rewards. Rest-or-Smith pairs started only at 70% HP and stopped at the next elite or
  boss, before most of an upgrade's value shows.
* Human games as value targets were switched off live at round 6 (`human_share` 0),
  because humans win far more often than the player and pulled its value estimates up.

## Changes

Everything is declared in `PLANS["main-v20"]`. It continues from main-v19's latest saved
state and both its rates, with new training worlds (`SP1RESH1FTA8F4`) and the same 256
fixed test games. Nothing chooses for the player: every pair starts at a recorded menu
chosen from public facts, and both sides' answers come from the policy. There is no
search or lookahead player.

1. **Boss tries scored by how close they came** (`ppo.practice_close` 1.0). Within a
   start's group of tries, a lost try's result also gets the boss fight's declared
   reward (0.15) times the share of the enemies' HP it removed (public enemy HP at its
   first menu and its last combat turn). So a loss that leaves the boss at 10 HP counts
   as better than a quick loss, while every win still counts above every loss: a win
   earns the whole reward plus the HP it keeps and the critic's value after it, so a
   win with more HP left counts above one with less. Only the practice-group credit
   changes; the critic's targets do not. Reported in `credit.practice_groups`
   (`close`, `losses_credited`, `mean_enemy_hp_removed`).
2. **More randomness in repeated boss tries only** (`boss_temperature` 1.5). Tries of a
   boss start with more than one try draw from the policy at sampling temperature 1.5
   (each log-probability divided by 1.5, renormalized). The recorded probability is the
   tempered one, so the update weighs each step by policy / tempered, like the removal
   exploration. The entropy bonuses, the removal exploration, single-try practice,
   training runs and the greedy test are unchanged. Reported as `tempered` in
   `own_fights` and `temperature` in the practice log.
3. **Campfire pairs from 40% HP, judged at the end of the act.** `rest_site_hp` 0.7 →
   0.4: rest-or-Smith pairs start at campfires at 40% HP or more (below full), and 70%
   of the ordinary campfire pairs too. Both kinds are played to the end of their next
   boss fight (the act's end) and scored by their rewards to there plus the critic's
   value there (`act_end_pairs`), instead of stopping at the next elite or boss.
4. **Potions at every fight.** Every fight record keeps the potions held at its start
   (as before) and at its end or last turn (`potions_end`). Run summaries add
   `deck.fight_potions` by act and fight type (fights, mean held, share holding none,
   mean used), next to main-v19's `boss_potions_by_act`; the choice log keeps every
   fight's row (`fight_potions`).
5. **Human games for the critic's side predictions only** (`ppo.human_value` false,
   `human_share` 0.5). Human examples train only the critic's side outputs (how far the
   run gets and whether it is won), never its main value. Their rows are left out of the
   value term and each level's value weights are scaled back to its share, so the value
   learns from the run's own games exactly as if the human rows were not there. The
   critic still keeps its best weights by the held-back error on its own games.
   Reported as `critic_phase.human.teaches` (`side_only`).
6. **Skip-or-take card-reward pairs** (`skip_pairs`, 12 a round), at card rewards whose
   answers are Skip and cards only: a grouped pair, side 0 skips and side 1 takes a card
   (drawn from the policy restricted to the cards), credited against the critic like
   the rest-or-Smith pairs and scaled on their own (`skip_*` in `fit.branch`). Judged at
   the end of the act (`act_end_pairs`). Reported as `skip_or_take`.

All new settings are live (`tuning.json`): `practice_close` (0–3), `boss_temperature`
(1–3), `skip_pairs` (0–64) and `act_end_pairs` (menu names). A menu in both
`act_end_pairs` and `scored_pairs` is followed to the end of the act. They exist only in
runs whose plan declares them, so older settings files are read exactly as before.

## Measurement: human win rates for Ancient picks

`scripts/measure-ancient-picks-v1.py` compares each Ancient offer (Neow in Act 1, the
Ancients at the start of Acts 2 and 3) between human Ironclad A8–A10 runs and main-v19's
picks in its round 10 and 20 tests and its training rounds 14–23. Reports only; nothing
in training reads it. Results: `docs/entity-v20-ancient-picks.md`.

## Live check and start

`control-v20` plays two tiny rounds from main-v19's latest state with close-scored,
tempered boss tries, skip-or-take and campfire pairs judged at the act's end, potions
per fight and side-only human examples. `control-check` also requires that the last
round credited practice groups by closeness, drew a boss try at its temperature,
compared a skip-or-take pair, reported potions per fight, that human examples taught
side predictions only, and that the v20 settings were live in every round.

`scripts/start-entity-v20.sh` refuses to start while main-v19 runs, runs control-v20 and its
check (it returns at once when the control has already finished), then starts main-v20
in the background. If the check fails it stops and starts nothing.

## Judging it

Its fixed tests against main-v19's tests on the same 256 games, paired game by game, alongside the share of repeated boss starts whose
tries differ, the practice log's win rate per boss, campfire Smith rates by HP band,
card-reward skip rate, and the pairs' result gaps by menu. No candidate is promoted
automatically.
