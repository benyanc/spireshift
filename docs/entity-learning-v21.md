# main-v21: partial credit on every death, two-point deck pairs, per-boss tests

## Why

main-v20 was stopped during round 35 (rounds 1–34 recorded). Its tests reached a mean
floor of 30.99, 31.35 and 32.30 at rounds 10, 20 and 30 (12, 14 and 20 wins of 256).
Its saved logs showed:

* About 22% of all pairs tied exactly (13% of card-reward pairs, 25% of skip-or-take,
  21–31% of campfire pairs, up to 65% of reward claims). Two sides that died on the same
  floor after the same fights scored the same, however close each came. v20's closeness
  credit covered only repeated boss tries.
* Reports labelled a tied pair's first side as the better one, so tied skip and campfire
  pairs read as wins for Skip and Rest.
* Deck choices (skip or take, rest or Smith) were judged at the act's end, where a death
  before then wiped out their difference, while their value mostly shows later.
* Of 396 repeated Act 2 boss starts, 77 were won by some tries and lost by others; the
  lost tries in those starts had already removed 79% of the boss's HP on average.
  Crusher and Rocket ended 32–33 test games per test.

## Changes

Everything is declared in `PLANS["main-v21"]`. It continues from main-v20's latest saved
state (round 34) and both its rates, with new training worlds (`SP1RESH1FTA8F6`) and the
same 256 fixed test games. Nothing chooses for the player: pairs start at recorded menus
chosen from public facts and both answers come from the policy. There is no search or
lookahead player, and randomness is unchanged (entropy bonuses, removal exploration,
boss-try temperature 1.5).

1. **Partial credit on every death** (`ppo.death_credit` 1.0). A game that dies inside a
   fight gets, on its last decision, the fight's declared reward (boss 0.15, elite 0.03,
   a normal fight one floor's 0.01) times how close it came:
   `closeness = share of the enemies' HP removed + 0.5 HP x min(turns, 20)/20 / starting
   enemy HP`. Enemy HP comes from the public fight record (at its first menu and its
   latest combat turn); HP an enemy regains or a revived enemy has counts as standing,
   and the share is clamped to [0, 1]. Turns survived only break ties: they are worth
   less than one more enemy HP removed. Closeness stays below 0.999 and the weight is at
   most 1, so every death scores below a win, which earns the whole reward, the HP it
   keeps and the critic's value after it. It applies through `episode_rewards` to
   ordinary runs, practice fights and both sides of every pair, and to the critic's
   targets. main-v20's practice-only closeness credit is off (`practice_close` 0), so
   nothing is counted twice. Reported in `credit.death_credit` and
   `branches.death_credit` (deaths, closeness and credit by game kind and fight type).
2. **Wins** still score by the player's HP left (unchanged).
3. **Enemy HP only.** No points for gold, potions or relics, and no weighting by enemy.
4. **The critic predicts how close each fight was** (`critic_extra_heads` 1). The critic
   gets one more side output, `fight_enemy_left`: the share of the enemies' HP left when
   each fight ended (0 for a win). It starts from main-v20's critic with every earlier
   output and optimizer moment kept and the new output at zero (a 50% prediction). The
   playing network is unchanged. Steps recorded without the column (human examples)
   leave it unknown. Rounds report `critic_side_outputs`.
5. **Deck pairs scored at two points** (`two_point_pairs`, `ppo.two_point_split` 0.5).
   Card-reward pairs, skip-or-take pairs, rest-or-Smith pairs and ordinary campfire pairs
   are played to the end of the game. Each side scores half at the menu after its next
   elite or boss fight (rewards to there plus the critic's value there) and half at the
   game's end (its whole result, with the death credit). A side whose game ends before
   that fight is scored at its end alone. `skip_pairs` 12 → 48. The other scored pairs
   (card selections, picks, removal, shop, Ancients) still stop at their next elite or
   boss. Reported as `branches.games.two_point` and, for the agreement of the two
   scores, `branches.score_check`.
6. **Ties are reported as ties.** `branches.ties` and each menu's `ties` count tied pairs
   by kind: `both_died` (both sides died with the same score) and `same_state` (both
   still playing at their scoring point, with the same value). A tied row in
   `compared_pairs` names its two answers without calling either better. Grouped pairs
   (drink, discard, keep, remove, buy, rest, skip) report `group_answer`: how often the
   group's answer scored higher, lower or the same, and the mean signed gap (group's
   answer minus the other) with its 95% range.
7. **Tests report each boss.** Run summaries and tests add `bosses`: per act and per boss,
   fights, wins, win rate and the mean share of the boss's HP left in lost fights. Each
   test game keeps its boss fights (`games_detail[].bosses`). The test report adds a
   `bosses:` line and a `paired bosses:` line: per act, the test games that reached that
   act's boss in both tests, wins before and now, and the mean change in the share of
   boss HP removed with its 95% range. Against main-v20's tests, which kept no boss HP,
   the paired line compares wins only.
8. **More Act 2 boss practice.** Act 2 boss starts 12 → 18 a round (5 tries each, as
   before); Crusher and Rocket weighted x3 (was x2).

The death credit's weight (0–1), the two-point split (0–1) and the two-point menus are
live in `tuning.json`, next to the earlier settings. They exist only in runs whose plan
declares two-point pairs, so older settings files are read exactly as before. The
training reward is recorded as `entity-progress-reward-v1+death-closeness-v1`. Full-run
victory stays the primary objective and evaluation outcome; the death credit is part
of the learner's training score only.

Cost: the two-point pairs play about 190 side games a round to the end of the game
instead of to their next elite, boss or act's end, and Act 2 boss practice grows by
half. Rounds should take roughly a fifth longer than main-v20's (about 45–50 minutes
instead of about 40).

## Live check and start

`control-v21` plays two tiny rounds from main-v20's latest state with every change.
`control-check` also requires that the last round credited a run's death by closeness,
reported death credit for pairs, that the critic predicted the enemy HP left, that a
two-point deck pair was played and compared, that ties and grouped signed gaps were
reported, that the rounds reported each boss, and that the v21 settings were live in
every round. main-v20's closeness check on practice groups is not required, since the
death credit replaces it.

`scripts/start-entity-v21.sh` refuses to start while main-v20 runs, runs control-v21 and
its check (it returns at once when the control has already finished), then starts
main-v21 in the background. If the check fails it stops and starts nothing.

## Judging it

Its fixed tests against main-v20's tests on the same 256 games, paired game by game, with
the per-boss wins and boss HP removed; the share of tied pairs by menu and kind; the
signed gaps of skip, rest and the other grouped answers; and the two-point score check.
No candidate is promoted automatically.

## Saved games and the stop switch (added after round 24)

Each finished game of a round is saved as it returns (`src/spireshift/entity_round_games.py`,
plan field `game_journal`). A run stopped between a round's games and its saved update
continues that round on the next start: every saved game is used as it is (failed games
stay failed) and only the jobs without a saved game play again, each exactly as declared
(same world, same random streams, from its beginning). Nothing a cut-off game did is ever
read; its leftover probe folder is moved to `probes-cut-off/` unread. The next round,
played one update behind, continues the same way. A round stopped by too many failed games
is retired as before. Each round's folder (`round-games/<label>/`: about 2.5 MB per normal run,
0.3 MB per practice fight and 15 KB per pair game, so roughly 1 GB per main-v21 round and
at most two rounds at a time) is deleted once its update is saved; a folder the restart cannot
use is moved to `round-games-set-aside/`, never deleted. Rounds 25 and 26, stopped before
this existed, were retired as before.

`tuning.json` also accepts `"stop_after_round"`: `true` stops once the round now playing
is saved (and set back to `false` by the run), a round number stops after exactly that
round. The round whose games come back with the request starts no next round, so nothing
is left half played. It is a request, not a setting: nothing else in the file can stop
the run.

`scripts/check-round-games-v1.py` checks both on `control-journal-v1` (four tiny rounds
from main-v21's latest state): it stops the run with SIGTERM after round 2's games are
saved and before its update is, restarts with a stop after round 3, then finishes round 4,
and checks that round 2 used exactly the saved games and played none again, that round 3
played only its unfinished games, that no round was retired and that every saved round's
folder was deleted.

The check passed on 2026-12-14: stopped with round 2's 68 games saved and round 3 at 1 of
68; the restart used all 68 (none played again), played round 3's other 67 from their
declarations (10 cut-off probe folders moved aside), stopped after round 3 as asked, and
the third start finished round 4. No round was retired, round 2's recorded runs matched
the saved copy exactly, and no saved-games folder was left.
