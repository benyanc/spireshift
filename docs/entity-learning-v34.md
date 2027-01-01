# main-v34: main-v33 with a floor under the odds of unlikely answers

main-v33 tried answers more often at card rewards and campfires so that the player could learn
about cards it ignores. Its tests stayed level with main-v32 and its habits became harder. The
cause is a flaw that came in with main-v32's `tried_weight`.

**The flaw.** A training game sometimes gives an answer the player itself would almost never
give. Since main-v32 such a try counts in full, because otherwise it would teach nothing. After
a bad result the update pushes that answer's odds down. An ordinary push fades as the odds
shrink; this one did not, and the rule against fast moves ignores everything under 1%. So each
bad try took the odds further down without end. On the same 700 saved card rewards, the least
likely answer was at 1 in 10^4 in main-v32's round 50, 1 in 10^15 in main-v33's round 20 and
1 in 10^69 in its round 30. No number of good results brings such an answer back.

It showed most at card rewards, in nearly half of shop menus and in a quarter of event menus.
Campfires and map menus kept healthy odds once potion Discards, which are never tried, are left
out.

**The change** (live in `tuning.json`; 0 gives main-v33 back). Only menus outside fights, and
only what the update does; no answer is chosen for the player.

1. `odds_floor` 0.001. A bad try of an answer already under 1 in 1,000 no longer counts in
   full. A good one still does, at any odds.
2. `lift_weight` 0.02. An answer under the floor is lifted toward it with a constant strength,
   however far below it is. This brings back what main-v33 had ruled out.
3. `hold_fights` 1. The lift has to move the network a long way at first, and fights share that
   network. While more than a tenth of the menus hold an answer under 1 in a million, a fight
   choice's drift from its odds at the start of the round costs a little. It switches itself off
   once the odds are back.
4. Each round records how unlikely the least likely answers are (`fit.direct.odds_before`),
   and the log raises an alarm when more than a tenth of the menus hold an answer under 1 in a
   million. main-v33 did this unnoticed for 30 rounds.

Tests play the player's best answer, so the floor itself changes nothing there. main-v33's
shares of tried answers, the 80/20 credit and everything else are kept.

## Start

main-v34 continues from main-v33's round 40, as Ben asked. From round 37 on, main-v33 ran
with `tried_weight` 0 (set live), so its odds stopped being pushed down before the switch.

## Check on saved choices before the start

A copy of main-v33's round 35 went through the real update on its own choices of rounds 32 to 35
(about four rounds' worth each time). Saved menus of round 34, potion Discards left out:

| | round 35 | 1 pass, no fix | 1 pass | 2 passes | 3 passes |
|---|---|---|---|---|---|
| Card rewards: least likely answer | 10^-97 | 10^-85 | 10^-6.8 | 10^-5.3 | 10^-4.2 |
| Card rewards: over 99% sure | 45% | 45% | 43% | 33% | 19% |
| Card rewards: menus under 1 in a million | 93% | 89% | 62% | 33% | 6% |
| Shops: menus under 1 in a million | 45% | 45% | 40% | 33% | 17% |
| Events: menus under 1 in a million | 27% | 25% | 16% | 10% | 2% |

The favourite stayed the same in about 94% to 97% of these menus after three passes.

The lift alone also shifted fight answers. With 14,315 recorded fight choices added (their credit
is made up, so only the arms compare), the favourite in 932 other fight menus stayed the same in
94.2% after a pass without the fix, 93.8% with the lift, and 94.6% with the lift and the hold.

## What it is judged against

main-v32's and main-v33's tests on the same 256 fixed games (37 to 38 floors, 47 to 56 wins).

- `odds_before`: the share of menus under 1 in a million should fall below a tenth within a few
  rounds and stay there.
- Cards main-v33 ignored should be taken more often in tests, and the favourite should change
  more often when the deck does (98% the same in main-v33).
- Training floors should not fall more than about one below main-v33's 33.3 for long.
