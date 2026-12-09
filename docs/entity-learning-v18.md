# main-v18: shop purchase pairs, Ancient pairs, more map pairs, Act 2 boss practice

## Why

main-v17's fixed test (256 games) reached 29.383, 30.122 and 30.191 mean floors at
rounds 10, 20 and 30 (+0.02 ± 1.47 floors from round 20 to 30, paired game by game).
Its credit check found no credit range that predicts pair results from a single game, so
choices outside fights learn mostly from paired comparisons. Those pairs were thin where
they matter:

* Pairs carried 5.8% of the learning outside fights, not the intended 10%: the pair
  weight cap (16) held them back.
* Shop pairs started at the shop menu and drew both answers from the policy. Over 30
  rounds they compared buying one item with buying another 67 times and buying with
  leaving 20 times; most compared leaving with opening the shop, or opening the card
  removal with buying.
* About 10,300 map choices a round had about 4 pairs.
* Neow and the later acts' Ancients were drawn with every other event (about 6 event
  pairs a round from about 3,150 event choices).
* 68 of 255 test games at round 30 ended at the Act 2 boss.

## Changes

Everything is declared in `PLANS["main-v18"]`. It continues from main-v17's latest saved
state and both its learning-rate schedules, with new training worlds (`SP1RESH1FTA8E9`)
and the same 256 fixed test games. Nothing chooses for the player: every new pair starts
at a recorded menu chosen from public facts, and both sides' answers come from the policy.

1. **Pair weight cap 16 → 25** (`ppo.branch_weight_cap`), so pairs can carry their
   intended share (`branch_share` 0.1) of the learning outside fights.
2. **Shop purchase pairs** (`shop_pairs`), at shop menus that sell something. A purchase
   is an answer whose subject is a card, relic or potion for sale, labelled "Buy … for N
   gold" (`entity_policy.purchase_answers`); a potion's Use or Discard, the card removal
   and closing the shop are not purchases.
   * `buy` (6 a round): an ordinary pair at a menu with at least two purchases. Both
     sides draw from the policy, the second excluding the first's answer.
   * `buy_or_not` (6 a round): a grouped pair, like removal pairs. Side 0 draws among the
     purchases, side 1 among everything else (leave, open the removal, a potion action),
     each from the policy restricted to its group. It is credited against the critic,
     weighted by the policy's probability of buying, and scaled on its own
     (`purchase_*` in each round's `fit.branch`).
   * Plain shop pairs (`branch_points.shop_inventory`) drop from 8 to 2 a round.
   * In each round's `branches.by_menu`: `shop_buy` and `shop_buy_or_not`.
3. **Map pairs 4 → 12 a round** (`branch_points.map_navigation`).
4. **Ancient pairs** (`ancient_pairs`, 4 a round): ordinary pairs at an Ancient's offer
   (Neow at the start of a run, another Ancient at the start of a later act: the event's
   public context says `ancient`), with at least two answers. Reported as
   `ancient_event`. Other events keep their own pairs (6 a round).
5. **Boss practice toward the Act 2 boss**: boss starts per act 6/12/4 → 4/14/4, still
   weighted by each boss's loss rate.

All of these are live settings (`tuning.json`, read once per round between rounds):
`branch_weight_cap`, `branch_points`, `boss_starts`, and the new `shop_pairs` (keys `buy`,
`buy_or_not`; whole numbers 0–64) and `ancient_pairs` (a whole number 0–64). The new
fields exist only in runs whose plan declares them, so main-v16 and main-v17 settings
files are read exactly as before.

## Live check and start

`control-v18` plays two tiny rounds from main-v17's latest state with 2+2 shop pairs and
2 Ancient pairs. `control-check` additionally requires that the last round compared an
Ancient pair and a shop purchase pair, and that the new counts were live in every round.

`scripts/start-entity-v18.sh` waits until main-v17 has stopped, runs control-v18 and its
check, then starts main-v18 in the background; if the check fails, main-v17 resumes from
its last saved round.

## Judging it

Three fixed tests (rounds 10, 20 and 30), paired game by game with main-v17's round 30
test on the same 256 games, alongside per-act clears, the Act 2 boss's share of endings,
and the new pairs' result gaps by menu.
