# main-v15: different cards in pick pairs, and no division by zero

main-v14's round 10 test (29.41, paired +2.02 ± 2.30 floors against main-v13 round 30)
showed two defects in its branch pairs. main-v15 fixes both and changes nothing else.

## 1. Card-pick pairs compared copies of one card

44 of 49 removal pick pairs in main-v14 rounds 1–10 tied. Most compared "Confirm
Defend" with "Confirm Defend", "Confirm Defend, Defend" with the same, or two Strikes.
The pair drew side 1's answer from the policy with only side 0's own answer removed.
That removes one physical copy, so side 1 usually removed another copy of the same
card. Both games then played the same deck, and the pair taught nothing.

`entity_policy.PickPairChooser` draws side 1 from the answers that pick a different
card:

* Side 0's draw is unchanged: the plain policy on its own stream.
* A card is identified by its public facts (`entity_policy.card_identity`): every
  public property of each card the answer picks, without its slot or selection state.
  So two Defends are one card, and Defend and Defend+ (or an enchanted Defend) are two.
  An answer that picks no card is identified by its verb and label.
* Side 1 draws from the policy restricted to answers whose card differs from side 0's.
* The pair is two cards drawn from the policy without replacement. Its weight is the
  same closed form as an ordinary pair (`pair_weight`), on the two cards' probabilities,
  each the sum over its copies. The step learns on the copy each side took. Copies are
  drawn in proportion to their probability, so this is an unbiased estimate of the
  card's gradient. When every card on the menu is unique, the draws and weight are an
  ordinary pair's.
* Pairs start only at removal or upgrade menus offering at least two different cards
  (`entity_sources.distinct_pick_menu`). A menu offering one card is refused in the
  chooser too, so a mismatch fails loudly in the control check.

Upgrade pick pairs had the same defect (52 of 71 decided), so they use the same chooser.
The plan flag is `pick_distinct: true`; branch jobs carry `distinct: true`.

## 2. Act 3 map pairs divided by zero

Two pair games failed with `ZeroDivisionError: float division by zero`: main-v13 r0034
(Act 3 floor 42) and main-v14 r0008-b028 (Act 3 floor 33), both at map menus. The model
was so sure of one map answer that its float32 log-probability was exactly 0. Side 1's
draw renormalized the rest by `1 - p = 0`. Both sides compute both draws, so both games
of the pair failed.

`entity_policy.sample` now handles this case:

* When the rest's probability `1 - p` is below `1e-9`, it sums the other answers'
  probabilities directly instead. That is the same renormalized policy, without the
  lost digits.
* When that sum is 0 too, it takes the other answer the policy rates highest.
* `sample_within` does the same when its allowed answers all have probability 0.
* Rounding can leave the running sum just under the draw. The fallback answer used to
  be the last slot, which could be a padded slot. It is now the last answer with
  nonzero probability.

Draws with a usable remainder are unchanged: 500 random menus give the same answers as
main-v14's code. The pair's weight is then about 1e-12, so it teaches almost nothing.
That is correct: the policy already takes that answer every time.

## Plan

`PLANS["main-v15"]` is main-v14 with:

* `continue_from: main-v14, round latest`;
* `learning_rate_decay: {..., "continue": true}`, so the 1.2e-4 to 5e-5 cosine continues
  where main-v14 stopped instead of restarting;
* `pick_distinct: true`;
* new training worlds (`train_prefix` `SP1RESH1FTA8E4`), and the same 128 fixed test
  games, so tests pair game by game with main-v14's.

`control-v15` is control-v14 with `pick_distinct` and main-v14's latest state. It uses
new worlds (`SP1RESH1FTA8E3`) and promotes nothing. Its check adds one condition: not
every card-pick pair may show the same label on both sides. Two different cards can
share a label (an enchanted copy), so one such pair alone does not fail it.

## Start

`scripts/start-entity-v15.sh` runs control-v15, then control-check, then main-v15 in the
background. Run it after main-v14 has stopped and the main checkout has pulled this
change, never while main-v14 runs: its workers would load the new code. If the control
fails, main-v14 resumes from its last saved round, so the Mac is not left idle.

## Tests

`tests/test_entity_v15.py` covers:

* the certain-first-answer draw, which old code divided by zero on;
* unchanged usable draws;
* no padded slots drawn;
* different-card pairs and their weight;
* unique-card menus matching an ordinary pair;
* the one-card refusal;
* fast and original paths in lockstep;
* the fast trial copy;
* source selection;
* plans and the control check.
