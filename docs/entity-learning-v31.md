# main-v31: taught by its own games alone, with credit that also looks nearby

main-v30 stayed level with main-v29: 33.5, 33.7, 34.7 and 33.4 floors and 20, 23, 28 and 26
wins of the same 256 games at rounds 10 to 40. About half of its playing time went into
side-by-side comparisons, and a check in December showed that a single comparison is mostly
luck (at best about 0.17 correlation with the truth). main-v31 starts from the same player as
main-v30 (main-v29's round 51) with the changes below, declared in `PLANS["main-v31"]`. None
of them makes a choice for the player.

Everything changes at once, so a gain or a loss cannot be put down to one of them.

1. **Comparisons only measure** (`pairs_teach` false). 42 a round instead of about 250, used
   for the reports and the credit check. The player learns from ordinary games and boss and
   elite practice. `pair_weight` and the other comparison strengths no longer do anything.
2. **Half the credit outside fights is near-term** (`near_share` 0.5, `near_lam` 0.97). A
   choice was credited with everything up to the end of the game, which is fair but noisy.
   Now half its credit is as before and half fades by half about every 22 choices, 4 to 5
   floors. Both are live in `tuning.json`; near_share 0 is main-v30's credit. The critic's
   targets and the credit inside fights do not change.
3. **Card removals.** main-v30's tests opened 72 to 105 shop removals and backed out of every
   one. Training forced a removal it had opened to be finished, so the menu's own Cancel was
   never drawn there and never learned about. Now a training game finishes at least half of
   them (`finish_rate`) and plays its own choice otherwise, and both ends teach. Tests play
   the player's own choice, as before. This lets the player learn what backing out costs; it
   does not say that removals are good. Comparisons so far put them slightly behind.
4. **The run stops itself** (`stop_smith_cancel` 0.2, live; 1 turns it off) when more than
   20% of campfire upgrades were backed out of in each of the last five rounds and the share
   is still rising. main-v26 went from 13% to all of them in 18 rounds.
5. **Damage is shown** (`damage_facts`, game build v68, `docs/game-build-v68-damage-preview.md`).
   Every attack says what it does to its target and whether it kills; "End turn" and the
   player's own facts say how much damage is coming and what the block leaves of it. These
   facts have rows of their own in the player's table that start at zero (`fact_rows`), so
   the player starts out choosing exactly as before and learns to use them.
6. **Faster games** (speedups v2). The screen conversion is rewritten (converter v19: the
   same output on 29,484 saved screens, about three times as fast), and a menu with one
   possible answer is neither scored nor trained on. 113 games of every kind the run plays
   (whole games, tests, practice fights, comparisons) replayed identically, 24,980 choices.
   The conversion took 59% less time there and the games 12% less; three whole games timed
   on their own took about 25% less.

## Speedups that were looked at and left out

- **Choosing moves for many games at once on the graphics chip.** With fewer comparisons and
  faster games, learning is what a round waits for, and it already keeps that chip busy.
  Games would slow it down.
- **Game start-up** is about 1.3 seconds of a 35 second game. Only a small setting changed
  (.NET's profiling is off).

## The short live check

`control-v31` played two small rounds from the same start and passed. Its first try found
that the helper job behind games started from saves did not show them the damage facts, so
all 82 such games fell back to a full replay of their source game. That is fixed, and the
second try started all 82 from saves and ended with the same results as the first.

## What it is judged against

main-v29's and main-v30's tests on the same 256 fixed games, at equal hours rather than equal
rounds, because these rounds hold different amounts of play. One test varies by about 0.65
floors and 4 wins by luck.
