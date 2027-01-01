# main-v33: main-v32 with more variety at card rewards and campfires

main-v32's last two tests are its best (37.8 floors and 54 wins of 256 at rounds 40 and 50),
but its decks have not changed: about 20 cards, half of them starters. A card the player never
picks teaches it nothing. main-v33 continues from main-v32's latest round with one learning
change, declared in `PLANS["main-v33"]` and live in `tuning.json`.

1. **Answers are tried more often at card rewards and campfires** (`explore_menus`; off:
   `{}`). In training games main-v32's draw is an even pick among a menu's answers at one menu
   in 40 (`explore_any` 0.025). At card rewards it is now one in 20 (`card_reward_selection`
   0.05) and at campfires one in 10 (`rest_site` 0.1). Every other menu keeps one in 40. Tests
   never do this, and the recorded probability is the one actually drawn from, as before.

   A game has about 18 card rewards with four answers, so about 0.9 tried card rewards a game
   instead of 0.45, and each single card is tried at about one offer in 80. It has 5 to 6
   campfires with a choice, so about 0.6 tried campfires a game instead of 0.14.

   Campfires carry the larger share because trying is cheap there: main-v32's own replays rate
   resting and upgrading about even, while the player rests at a third of the campfires it
   reaches at full HP.

2. **Leftover game helper files are swept** (`entity_retire.sweep_monomod_helpers`, PR 203).
   Every game process leaves a copy of a helper library in `/tmp`; copies more than an hour old
   are deleted at the start of a run and after each round.

3. **Recorded screens take a third of the memory again** (`entity_encoder.Packed`). The
   compact form holds 16-bit table rows, and the damage facts added in main-v31 use rows past
   that, so main-v31 and main-v32 kept about two screens in three whole. They now fit too:
   on 11,848 saved main-v32 screens the total is 2.7 times smaller and every one rebuilds
   byte for byte. What the player sees and learns from is unchanged. A Mac round is learning
   and playing at once, and learning ran 2 to 5 times slower than alone while the Mac was
   compressing and swapping memory, so rounds may get shorter; the run will show by how much.

No cards are blocked and nothing pushes the player toward a card. Removals and skips are left
alone: main-v32's replays still rate more of either as worse.

## What it is judged against

main-v32's tests from round 10 on the same 256 fixed games. One test varies by about 0.65
floors and 4 wins by luck, so several tests are needed. Watch:

- **Training floors.** Loosening every choice in main-v30 went with a drop of about 4.5 floors.
  main-v32's rounds 31 to 50 averaged 33.3. If main-v33's rounds average more than about one
  floor less, set `card_reward_selection` back to 0.025.
- **Whether cards it used to ignore get picked** by the player itself in tests, and whether the
  pick changes when the deck does (the deck swap check; the favourite stayed the same 97% of
  the time in main-v32).
- **Campfire upgrades** in tests (27.5% and 29.5% at main-v32's rounds 40 and 50).
