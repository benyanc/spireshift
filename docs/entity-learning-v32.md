# main-v32: the same player, faster, with two learning changes

main-v31's tests reached 36.4 and 35.5 floors with 39 and 45 wins of 256 at rounds 90 and 100,
the most of any run. A round takes about 34 minutes. main-v32 continues from main-v31's
latest round with the changes below, declared in `PLANS["main-v32"]`. None of them makes a
choice for the player. Changes 2 to 5 are live in `tuning.json`, each with its own off value.

1. **One game program for many games** (speedups v3, `entity_pooled_game`). Every game used to
   start two helpers and its own copy of the game, and to pass each screen between them. Now
   each of the ten game processes keeps one helper with one game program and plays its games
   one after another; each choice is one exchange. A game that fails takes its program with
   it, and a program is replaced after 40 games. Game build v69 lets a used program also load
   a save, which games that start from a save need (`backend-patches/headless-load-reset-v1`).
2. **Each choice is learned from once** (`epochs` 1, `policy_minibatch` 2048; off: 2 and 4096).
   A round read its choices twice in updates of 4,096. Once in updates of 2,048 makes as many
   updates and gives each choice the same total push, for half the work.
3. **Most very sure fight choices are skipped** (`sure_share` 0.2; off: 1). About a third of
   the fight choices with more than one answer were over 99% sure. One in five of those is
   read and counts for five, which is the same update on average. A rare answer to such a
   menu is always read. The critic still learns from all of them.
4. **Credit outside fights is 80% near-term, 20% whole-run** (`near_share` 0.8; main-v31: 0.5).
   Both parts are the same formula and both include the critic's forecast of the rest of the
   run; the near part fades by half about every 22 choices, the whole-run part about every 230.
   main-v31's own check compares each kind of credit with replayed comparisons: over 3,692
   starts the near-term credits agree best (correlation 0.08 to 0.09), the even mix gives 0.06
   and the whole-run credit 0.04. All are weak, and the check leans toward the near term: half
   of most comparisons' score is taken just after the next elite or boss fight. The forecast is
   only 7 to 14% better than each floor's average, so some whole-run credit is kept.
5. **Training games try any answer outside fights now and then** (`explore_any` 0.025; off:
   0). At card rewards, card menus, events, the map, campfires and shops, one draw in forty is
   an even pick among the menu's answers, potions left out. That is one or two choices a game.
   The recorded probability is the one actually drawn from. Tests never do this.

   Trying alone would teach nothing about an answer the player has given up: the update
   counted a choice by how likely the player itself was to make it, which is almost nothing
   there. So outside fights a tried answer now counts in full (`tried_weight` 1; off: 0). It
   also applies to the shop removals that training games already try.

## Checks

**Replays** (`speed-check main-v32`, main-v31's round 100 weights): 202 pairs of games were
played on main-v31's path and on the new one with the same worlds and draws, 41,811 choices.
All 202 are identical in every recorded step and ending. They cover whole training games, test
games, capped games, practice fights and every kind of comparison, each side game both played
in full and started from a save, in programs that had played other games before.

| games | pairs | new time / old time |
| --- | --- | --- |
| whole training games | 10 | 0.68 |
| test games | 4 | 0.64 |
| side games in full | 93 | 0.56 |
| side games from saves | 93 | 0.45 |

The first try had 6 of 192 pairs differ, and that is what the replay check is for:

- Three were the game's own progress record. It counts visits to the Ancients and wins across
  games, and a load kept the last game's record. Some events then offered different text, one
  more line of the Architect's dialogue, or different values. Build v69 installs a fresh
  record at every such load, as every normal start does.
- One was a race in the host that a faster helper makes more likely: a card choice was
  announced before it could be answered. Fixed in build v69 as well.
- Two starts passed the 15 second limit while the Mac was busy with other checks (in one of
  the pairs on the old path too). A program start now has 35 seconds, and starts are rare.

**Memory** stayed level over 35 games in one program: about 200 MB for the helper.

**The learning changes** are covered by `tests/test_entity_v32.py`: the skipped choices leave
the average update the same, a tried answer's recorded probability is the one drawn from, and
the off values give back main-v31's settings.

## What a round should take

main-v31 plays one round while it learns from the one before, 34 minutes on average over
rounds 98 to 105: playing took 28 to 39 minutes and learning 25 to 37. With playing at about
two thirds of that and the player's own learning at about 40%, a round should take 20 to 25
minutes. This is an estimate from the parts; `control-v32` and the first rounds will show it.

## What it is judged against

main-v31's tests on the same 256 fixed games, at equal hours as well as equal rounds. One test
varies by about 0.65 floors and 4 wins by luck. The speed changes should not change results.
The learning changes can: watch the wins, the Act 1 clears and how often each event answer is
taken. If tests fall, `near_share`, `explore_any` and `tried_weight` can be turned off live.

## Left out

Choosing moves for many games at once on the graphics chip. Learning no longer keeps the chip
busy for the whole round, so this may pay off now. Decide after main-v32's real round times.
