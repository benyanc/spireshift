# main-v14: card picks, held potions and practice where it loses

main-v13's tests sat near floor 28 through round 30. Its logs pointed at a few
choices that barely improved:

* **Card removal.** Removal pairs compared "remove a card" with "do something else"
  (removal better 61, worse 90, tied 64), but the card the player removed was never
  compared. From round 10, its own removals threw out Strike or Defend 26% of the time,
  cancelled 10% and removed a good card 64%. It never removed a curse in 58 chances.
* **Potions.** 63% of drink pairs tied: the side that did not drink usually drank the
  same potion a turn later, so the pair asked "now or next turn", not "now or save it".
* **Act 2.** Act 2 ended 69 of 128 test games. Act 2 boss practice won about 36%, flat;
  Crusher and Rocket won 6 of 24 in the round 30 test.
* **Rest sites.** Rest-vs-smith pairs favoured resting (70 to 33, 54 tied), but 31 of 260
  rest-site pairs started at full HP, where resting does nothing.

The removal and upgrade card menus are told apart in the player's input: the public
prompt ("Choose a card to Remove." or "Choose a card to Upgrade.") is encoded, and
changing only the prompt changes the encoding. The upgrade menu also shows each card's
upgraded text. So the fix is more training signal, not a new input.

main-v14 continues from main-v13's latest saved state. Everything is declared in
`PLANS["main-v14"]`. Nothing chooses for the player: there are no card or choice rules.
Every change picks where comparisons start, or how a comparison's second side plays.
The player's own policy draws every answer.

## Changes

1. **A slower learning-rate restart.** A new cosine from 1.2e-4 to 5e-5 over 100 rounds,
   then held (main-v13: 1.5e-4 to 3e-5 over 60, continued from main-v12). Round 31 is at
   about 1.06e-4. `ppo.learning_rate: 1.2e-4`,
   `learning_rate_decay: {"to": 5e-5, "rounds": 100}`.
2. **Card-pick pairs.** Each round, 6 card menus that ask to remove a card and 8 that ask
   to upgrade one become ordinary pairs. The two sides take two different cards, both
   drawn from the policy without replacement. Both play on to the end of the game, with
   the usual unbiased pair credit and weight cap 16. The menus come from the round's own
   runs, chosen by the public prompt only (`entity_sources.pick_menu`; transform and other
   card menus are left out). `pick_pairs: {"remove": 6, "upgrade": 8}`, reported as
   `pick_remove` and `pick_upgrade` in the branch report's `by_menu`.
   Removal menus are rare in the runs (about 3 a round), so `pick:remove` usually falls
   short. A shortfall is recorded, never refilled. The generic `card_selection` pairs
   (6 a round, any card menu) stay.
3. **Drink now or save it.** In a drink pair, side 0 drinks a potion as before. Side 1
   now draws from every other answer except that potion's discard. From then on, side 1
   is never offered that potion until the end of its next elite or boss fight. That is
   the fight the pair is scored at (`potion_score: "elite_boss"`), and it includes the
   current fight when the pair starts in an elite or boss fight. The hold covers the
   potion's drink, discard or any other answer on it. Potions are matched by their public
   definition id, so a second copy is kept too. The first menu after that fight ends the
   hold. After it, every answer is the plain policy again, which matters for the replay
   that plays on to the end of the game.
   On each menu, side 1 still samples from its own policy over the remaining answers,
   with the shared stream. If a menu offers only the held potion's answers, it is
   answered unchanged. That cannot happen on a combat turn, which always offers End
   turn. The credit is main-v13's unchanged: side 0 gets P(drink)·(R₀ − c), side 1
   (1 − P(drink))·(R₁ − c), with c the critic's value of the menu. Side 1's result is now
   that of the held policy, not the plain one. This makes the comparison a declared
   design ("drink now" against "keep it through the scored fight") rather than an
   unbiased estimate of the plain policy's gradient. It is the same kind of choice as
   restricting each side to its group. `potion_hold: true` (`entity_policy.HoldPairChooser`).
   In addition, 75% of drink pairs start in elite or boss fights, where potions matter
   most (`drink_elite_boss_share: 0.75`). The rest start in any fight. A short group is
   filled from the other.
4. **Practice where it loses.** Boss practice starts are now 6, 12 and 4 in Acts 1, 2
   and 3 (was 8, 8 and 4). Elite practice is unchanged. Within each act, a boss's starts
   are drawn in proportion to its smoothed loss rate in the round's own runs:
   (losses + 1) / (reached + 2), per boss (its public enemy ids). This is a whole-round
   tally per boss, never one start's own outcome. It only picks what to practise.
   Practice fights are played and credited as before. `boss_practice: "loss_rate"`. Each
   round's saved sources list the tally (`boss_practice`).
5. **Rest-site pairs at high HP.** Rest-site pairs never start at full HP, and 70% of
   them start at 70% HP or more, where the rest-or-smith choice is closest
   (`rest_site_hp: {"at_least": 0.7, "share": 0.7}`). A short tier is filled from the
   other. They are still played to the end of the game. Scoring them early would favour
   resting, which pays off in the next fight, over upgrades, which pay off over many.

6. **Game build v65.** A fight entered from the map is waited for until it starts, never
   taken for a finished fight with its rewards offered. This removes main-v13's most
   common failure: potion enablement, "Combat rewards are not ready" and map queue errors.
   `game_build: GAME_BUILD_V65`, `adapter: ADAPTER_V4`; see
   `docs/game-build-v65-combat-start.md`.

## Reports

* **What ended each game.** Each lost game names the fight it died in: type, act, floor,
  enemies and HP at the fight's start. A death outside fights gives just the floor. The
  round's `runs.endings` and each test's `endings` give deaths by act and fight type,
  plus the 8 enemy groups that ended the most games, with the mean HP fraction they were
  met at. The choice log has each game's `ending`, and the test's `games_detail` has it
  per game. Each fight now records its act. A fight already won stays won if the game
  later ends outside fights; before, the game's last fight was marked lost even when it
  had been won. This was a report-only error: no reward or credit reads it.
* **Held drink pairs.** The branch report's `hold` gives side-1 games that kept a potion,
  how many were offered it again (so the hold removed answers), and the total of such
  menus. The usual `score_check` still compares the early score with the whole result.
* **One line per round.** The console prints one short line per round: time, minutes,
  training floor, Act 1 and 2 clears, wins, practice wins by type, pairs compared,
  learning rate, failures and the next round's expected time. Everything else stays in
  `progress.json` (`console: "short"`).
* **Paired tests.** Each test is compared game by game with the one before. The first
  test is compared with the last test of the run it continues (the same 128 fixed games).
  The report gives the mean floor difference, its 95% range (1.96 standard errors of the
  per-game differences), and how many games went higher, lower or stayed the same
  (`paired_vs_previous`). The console prints it under the test banner, with the deaths
  by act and fight type. Pairing removes most of the luck of which worlds are easy; one
  unpaired 128-game test resolves only about 2 floors.

## Time cost

The new pairs add about 14 whole-game pairs a round (fewer when removal menus fall
short), and boss practice adds 4 own-fight attempts net. That is about +1 minute on a
~24-minute round at 10 processes. The branch report's `seconds_by_menu` shows the cost
of each kind of pair.

## Control and start

`control-v14` is the short live check: main-v13's latest state, two tiny rounds of 8 runs,
so round 2 plays a held drink pair, an upgrade pick pair (a removal pick pair when a run
offers one), loss-weighted boss practice and high-HP rest pairs. It writes to
`artifacts/entity-learning/control-v14` and promotes nothing.

`scripts/start-entity-v14.sh` runs control-v14 and then starts main-v14 only if the
control passes. It must start after main-v13 has stopped, because the Mac has no room
for both: swap was 15.9 of 16 GB while main-v13 ran. To pass, the control needs:

* Both rounds finished.
* Round 2 compared at least one held drink pair and one card-pick pair.
* At most 2 failed games, none from a Python error in the new code.

main-v14 then runs in the background, logging to `artifacts/entity-learning/main-v14/train.log`.
