# main-v22: two-point credit for every choice outside fights, more Ancient pairs

## Why

main-v21 was stopped after round 24 (test at round 20: mean floor 33.645, +1.94 ± 1.77
over round 10). Its saved logs (rounds 1–25) showed:

* Choices that last the whole run were judged only at the menu after their next elite
  or boss fight: the rewards to there plus the critic's value there. The critic explains
  about a third of what happens on unseen games (held-out R² 0.32–0.35), and an upgrade
  or removal changes one or two fights before that point by a small margin, so their
  long-term value reached the update only weakly.
* On main-v21's two-point pairs, the early and whole-game scores agreed on the better
  side in about 85% of decided pairs, with the early gap about half the size: the early
  score shows the same picture with less luck. Pairs scored at the game's end alone
  (map, events, reward claims, opening the shop) had none of it; reward-claim pairs tied
  49% of the time, map pairs 14%.
* Upgrade-pick pairs: powers won 63% (beat other attacks 35–14), skills 57%, other
  attacks 47%, Strike/Defend/Bash 38%, cancelling 39%. Smith-or-Rest pairs were even
  (83–85, 9 ties), but did not record the card the Smith side upgraded.
* The 4 boss-relic branch points a round were never filled: this game has no boss-relic
  menu (`relic_choice`); Ancients at each act's start take its place. Ancient relic
  offers came up about 780 times a round; only 4 were compared.

## Changes

Everything is declared in `PLANS["main-v22"]`. It continues from main-v21's latest saved
state (round 24) with new training worlds (`SP1RESH1FTA8F8`) and the same 256 fixed test
games. Its learning rate continues held at main-v21's 7.5e-5 (`hold: true`); the critic's
schedule is unchanged. Learning, rewards and randomness are otherwise main-v21's. Nothing
chooses for the player: pairs start at recorded menus chosen from public facts and both
answers come from the policy. There is no search or lookahead player.

1. **Run-long choices also scored at the game's end.** Upgrade picks, removal picks,
   shop removals, Ancient offers, shop buys and buy-or-not, and other card selections
   (e.g. event card picks) move from `scored_pairs` to `two_point_pairs`: they play to
   the game's end and are scored half at the menu after their next elite or boss fight
   and half at the end (`two_point_split` 0.5, live). A side that dies before its next
   elite or boss is scored at its end alone (main-v21's rule).
2. **Run-end choices also take the early score.** Map, event, reward-claim and
   shop-opening pairs, which already played to the end, are added to `two_point_pairs`:
   no extra game time.
3. **Ancient offer pairs 4 → 12 a round** (`ancient_pairs`, live), and the boss-relic
   menu's 4 branch points are removed (`branch_points`).
4. **Smith-or-Rest pairs record the Smith side's card** (reports only). A branch game
   that answers Smith at its branch menu records the card it then upgraded
   (`smith_card`, `"cancel"` if it cancelled). Each compared campfire pair names it, and
   each round's `branches.by_menu.rest_or_smith.smith_cards` (and `rest_site`) counts per
   card how often Smith did better, the other answer did better, or they tied.

Potion pairs keep their own scoring (at the next elite or boss; keep-for-boss pairs at
the boss). `scored_pairs` is empty; it stays a live setting.

Cost: about 92 pairs a round (184 games) now play to the end instead of stopping at
their next elite or boss, and 8 more Ancient pairs, roughly 6–10% more round time.

## Live settings

All of main-v21's live settings remain (`artifacts/entity-learning/main-v22/tuning.json`),
including `two_point_pairs`, `scored_pairs`, `ancient_pairs`, `two_point_split` and the
stop switch `"stop_after_round"`. Saved games are kept as they finish
(`game_journal`), so a stopped round continues on restart.

## Running

`scripts/start-entity-v22.sh` runs the short check `control-v22` (main-v21's latest
state, two tiny rounds, every pair outside fights at two points), then starts main-v22
detached only if the check passes.
