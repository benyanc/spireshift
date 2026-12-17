# main-v25: pairs that compare real choices, more of them where play was weakest

## Why

main-v24's three tests were 33.74, 32.25 and 32.25 (3-test average 32.75): compared game by
game, +0.19 ± 1.15 floors against main-v23's tests and -0.15 ± 1.22 against main-v22's.
Elite deaths fell and Act 2/3 bosses rose (Act 2 57% -> 61%, Act 3 21% -> 28%), but Act 2
normal-fight deaths rose (15/17/14 -> 21/25/28 per test). The player enters those fights at
about a third of its HP.

An audit of main-v24's rounds 26 to 36 found that many pairs did not compare the choice
they were named for:

- Shop card removal was opened 617 times in training games and cancelled 585 times (95%).
  A removal pair's "remove" side could open the removal and cancel it, so the pair compared
  two ways of not removing.
- Card-pick pairs had a Cancel side in 205 of 399 removal picks (Cancel won 125 to 80) and
  in 101 of 547 upgrade picks; 59 of 354 card-selection pairs and 99 of 369 shop "which
  item" pairs had a Cancel or Close side.
- Campfire pairs, potion, skip, map and event pairs were clean.

Rest and removal choices also had few comparisons (8 campfire pairs a round, about one of
them at 90%+ HP), while Smith at 90%+ HP fell from 64% to 42% in tests even though pairs
there favour Smith (+0.055 ± 0.043). Removals in tests are about 0.

## Change

Everything is declared in `PLANS["main-v25"]`: main-v24 with

1. **Removals are finished** (`finish_removals`). A removal pair's side that opens the
   shop's card removal then draws its card from the policy over the answers that do not
   cancel, until it confirms, as main-v23's Smith sides do. The model still picks the card.
2. **Card-pick pairs compare two real cards** (`real_card_pairs`). At a card menu offering a
   cancel (which card to remove or upgrade, and card-selection pairs), both sides draw from
   the answers that do not cancel and take different cards (`card_identity`). The pair's
   weight is `pair_weight`'s closed form on the two cards' probabilities renormalized over
   those answers. With opposite advantages the normalizer's gradient cancels, so the pair
   is an unbiased estimate of the gradient of the policy restricted to real cards. Pairs
   start only at menus offering two different real cards.
3. **Shop "which item" pairs compare two purchases** (`buy_vs_buy`). Buy-or-leave pairs
   keep their own type.
4. **Training games' removal exploration finishes too.** The 5% `explore_removal` draw is
   followed by the same no-cancel card draw. Its recorded probability is the restricted
   draw's, so the update weighs those steps by policy / restricted, as for the mixture.
5. **About 4x the campfire (70%+ HP) and removal comparisons.** Rest pairs 8 -> 16 and
   removal pairs 16 -> 32, all three-way (below), so each compares its group and two cards.
   Rest pairs now start at 70% HP or more (`rest_pair_hp`; main-v24's came from 40%). The
   side games come from the kinds that taught least: skip pairs 48 -> 24, card reward pairs
   32 -> 24, reward claim 4 -> 0, shop menu 2 -> 0, potion discard 6 -> 4 and keep 6 -> 4
   (pair kinds with the smallest result gaps, or whose signed gap stayed at zero). A round
   plays about the same number of side games (544 -> 540).
6. **Three options at a campfire or removal** (`three_way`). A three-way pair plays Rest,
   Smith one card and Smith another; or no removal, removing one card and removing another.
   Side 2 repeats the partner's first answer (Smith, or the removal), then takes a
   different card than the partner, drawn from the policy over the other cards
   (`PairChooser.pick`). The partner's card is its own policy draw on the shared stream.
   For two cards drawn without replacement, `p_A R_A + (1 - p_A) R_B` (`p_A`: the
   partner's card probability) is an unbiased estimate of the Smith or removal answer's
   result. The partner's first step takes the `p_A` part of its credit and side 2's the
   rest, on the same answer. The two card picks also form an ordinary pair of their own
   ("removal:card", "rest_or_smith:card"). Without a second different card, side 2 plays
   the partner's card and only the group comparison is used.
7. **Each pair type gets its own weight** (`type_weights`). The pairs' share of the loss
   outside fights (0.3) is split equally between the pair types present (each menu, and
   each three-way card pick), then over each type's steps, at most the weight cap per step.
   Advantages are scaled within each type. Common types no longer drown out rare ones.
8. **Scoring is unchanged**: half at the menu after the next elite or boss fight, half at
   the end of the game. Side games still start from saves of their own source game.
9. **Act 3 boss practice from Act 1's**: boss practice starts per act 3/18/3 -> 2/18/5
   (live as `boss_starts`).
10. **Follow-through is recorded.** Each pair side that committed to a removal, an upgrade
    or a card reports whether it confirmed (`branches.follow_through` per menu).
11. **HP at each fight's start** is reported per act and fight type
    (`runs.deck.fight_entry_hp`), for tests and training rounds.

Every other setting (pair share 0.3, caps 64, entropy, learning rates, critic) is
unchanged. The policy learning rate continues held at 7.5e-5. It continues from main-v24's
latest saved state, with new training worlds (`SP1RESH1FTA8FF`) and the same 256 fixed
test games.

Normal games and tests keep the full menu: the restrictions apply only inside pair side
games and the declared removal exploration of training games.

## Judging

- The test floor: the 3-test average against main-v24's 32.75, paired game by game.
- The removal rate in tests (`deck.removal_done` of `deck.removal_offered`) and the Smith rate at 90%+ HP
  (`deck.campfire_by_hp`).
- Pair reports: `follow_through` with no unfinished sides, the three-way card pairs'
  results, and the per-type weights in `fit.branch.types`.

## Running

`scripts/start-entity-v25.sh` runs the short check `control-v25` (main-v24's latest state,
two tiny rounds from saves with three-way, real-card and buy-vs-buy pairs and per-type
weights), then starts main-v25 detached only if the check passes. The check asks that a
three-way pair compared two cards, that every committed side finished, that no card or
shop pair had a cancel or close side, that HP at fight starts was reported, and that the
fit reported per-type weights. With `STOP_V24=1` it first asks main-v24 to stop after the
round now playing, waits for the stop to be saved, and ends main-v24's process if it does
not exit (main-v24 runs code from before the stop fix of PR 192, which can hang after a
requested stop). If the check fails, it resumes main-v24 instead.
