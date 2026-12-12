# main-v19: repeated boss tries, scored deck pairs, human games for the critic

## Why

main-v18's fixed test (256 games) reached 30.567, 30.68, 30.781 and 32.125 mean floors
at rounds 10–40. In training rounds near round 49:

* The Act 2 boss ended most lost games; Crusher and Rocket beat the player in about 64%
  of the training runs that reached them, and Act 3 bosses were almost never beaten in
  practice.
* Each update used about a seventh of its allowed size (approximate KL 0.0045 against a
  target of 0.03) at the floor learning rate 5e-5.
* The critic explained about 20% of results outside fights.
* The shop's card removal was almost never chosen by the policy.
* About half the deck-choice pairs played to the end of the game ended with equal
  results, so they taught nothing and only diluted the pair weights.

## Changes

Everything is declared in `PLANS["main-v19"]`. It continues from main-v18's latest saved
state with new training worlds (`SP1RESH1FTA8F2`) and the same 256 fixed test games.
Nothing chooses for the player: every pair starts at a recorded menu chosen from public
facts, and both sides' answers come from the policy.

1. **Repeated boss tries.** Boss practice starts per act 4/14/4 → 3/12/3, each played
   2/5/2 times (`boss_attempts`, by act) with different draws. Starts are still drawn by
   each boss's smoothed loss rate, with Crusher and Rocket's weight doubled
   (`boss_focus`, fixed in the plan). A try's fight steps learn from the critic's
   advantage mixed half-and-half (`ppo.practice_group_mix` 0.5) with the try's result
   minus the mean result of the other tries from the same start (a leave-one-out
   baseline, `entity_ppo.practice_baselines`; reported as `credit.practice_groups`).
2. **Every practice fight's result is saved**: `practice/rNNNN.jsonl.gz`, one line per
   fight (start, try, boss, HP before and after, won or not, enemy HP left, time).
3. **Learning rate 1e-4**, decaying (cosine) to 5e-5 over 60 rounds (`live_tuning`).
   The critic keeps main-v18's schedule.
4. **The critic also learns from human games.** Its own phase adds human Ironclad
   examples (Spire Codex v0.111.0 export, built by a separate step into
   `artifacts/human-runs/critic-examples-v1.pkl`) at `ppo.human_share` (0.5) times its
   own examples outside fights. Its held-back check stays on this round's own games.
   The examples are written in the shape of this run's own map menus, which each round
   saves (`templates/rNNNN.pkl`, 160 a round, the last 6 rounds kept). Until the file
   exists, the critic phase reports `human.missing` and uses no human data. Human games
   never reach the player's own learning.
5. **Deck pairs are scored at the next elite or boss.** Pairs at the menus in
   `scored_pairs` (card rewards, card selections, removals, upgrades, relic choices,
   rest sites, shops and Ancients) stop after the next elite or boss fight and are
   scored by their rewards to there plus the critic's value there (status `horizon`).
   Reported as `branches.games.horizons`.
6. **More trying outside fights.** Entropy 0.007 → 0.01. In training runs, a shop menu
   that offers the card removal draws it with probability at least 5%
   (`explore_removal`): the draw is from (1 − 0.05) × policy + 0.05 × policy restricted
   to the removal, and the recorded probability is that of this mixture, so the update
   weighs the step by policy / mixture like any other off-policy step. Test games are
   greedy and unaffected.
7. **About twice the deck pairs, without ties.** Card rewards 16 → 32, card selections
   6 → 12, removal picks 6 → 12, upgrade picks 8 → 16, buy and buy-or-not 6 → 12 each,
   removal pairs 8 → 16. Ordinary pairs with equal results are left out
   (`ppo.drop_tied_pairs`; counted per menu as `branches.tied_dropped`).
8. **Keep-for-the-boss potion pairs** (`potion_pairs.save`, 6 a round): at a combat turn
   outside boss fights, side 0 drinks a potion now; side 1 keeps that potion through the
   next boss fight. Both play on to the end of that boss fight. Reported as
   `potion_save`.
9. **Rest-or-Smith pairs** (`rest_pairs`, 8 a round) at campfires offering both, at 70%
   HP or more and below full HP: a grouped pair, side 0 Rest and side 1 anything else,
   credited against the critic like the shop's buy-or-not pairs and scaled on its own
   (`rest_*` in `fit.branch`). Reported as `rest_or_smith`.

All new settings are live (`tuning.json`): `practice_group_mix` (0–1), `human_share`
(0–2), `boss_attempts` (acts → 1–8), `boss_focus` (`act<N>:<BOSS>` → 0–10),
`scored_pairs` (menu names), `rest_pairs` (0–64), `explore_removal` (0–0.3), and
`potion_pairs.save`. They exist only in runs whose plan declares them, so older
settings files are read exactly as before.

## Live check and start

`control-v19` plays two tiny rounds from main-v18's latest state with repeated boss tries,
keep-for-the-boss and rest pairs, scored deck pairs, a raised removal exploration (0.3, so
a tiny round meets it), the practice log and templates. `control-check` additionally
requires that the last round grouped at least one start's tries, compared a
keep-for-the-boss and a rest-or-Smith pair, stopped a deck pair at its next elite or boss,
and that the v19 settings were live in every round.

`scripts/start-entity-v19.sh` waits until main-v18 has stopped, runs control-v19 and its
check, then starts main-v19 in the background; if the check fails, main-v18 resumes from
its last saved round.

## Judging it

The average of three fixed tests (rounds 10, 20 and 30) against main-v18's latest three
tests on the same 256 games, paired game by game, alongside per-act clears, the Act 2
boss's share of endings, the practice log's win rate per boss, and the pairs' result gaps
by menu. No candidate is promoted automatically.

## Building the human examples

`python -m spireshift.entity_human` (after main-v19 has saved a few rounds of map menus)
reads the export twice: first it lists the eligible runs (single-player standard Ironclad,
Ascension 8–10, v0.111.0, no modifiers, finished by a death or a win, not abandoned), then
it rebuilds about 1.3 × 40,000 / 8 randomly chosen runs, up to 8 menus each, and cuts the
examples to 40,000 at random. For each chosen room it rebuilds the deck (undoing later
removals, transforms and upgrades from the final deck), relics, potions, HP, gold, floor,
act and the act's boss, and writes them into one of the run's own map menus from the same
act and the nearest floor, using the public facts this run's own menus showed for each
card, relic, potion, act and boss. Examples with a card, relic or act the run never showed
are left out and counted (`left_out`); unknown potions are dropped from the state and
counted; a boss the human never reached keeps the template's boss. Enchantments are not
rebuilt. The target is the run's discounted result from that menu with the declared
rewards (potential HP), discounting each room by gamma ** 4.7 (main-v18 made about 4.7
choices outside fights per floor). The file is written atomically with a JSON report next
to it (`critic-examples-v1.json`); the trainer picks it up at its next critic phase.
