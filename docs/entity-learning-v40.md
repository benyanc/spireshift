# main-v40: the same lessons in less time

## Why

A round of main-v39 takes about 16 minutes: 15 of playing and 15 of learning, side by side.
Its boss practice changed nothing (the boss test moved by 0.7 points, range -0.6 to 2.0, after
5,700 fights), and some of the rest buys nothing either.

## What changes

1. **Compared pairs every fifth round** (`pairs_every`, live; 1 plays them every round). Since
   main-v31 they only measure (`pairs_teach` false), and cost 12% of a round's playing. Pairs
   due in round 5 start from round 4's games. The credit check fills five times as slowly.
2. **The critic stops at its first check without a new best** (`critic_patience` 1, live). With
   2, it always threw away its last 30 updates or so, and in 37 of 83 rounds all of them.
3. **No practice with human decks.** main-v39's own boss practice stays.
4. **Each screen is read faster** (speedups v4, `entity_reading_fast`): the encoder, the input
   check and the layout for the network do the same with less bookkeeping. The results are the
   same bytes; any screen of an unusual kind goes to the original check.
   Checked on 14,269 saved screens and 204 games played twice. One game differed, in a number
   the game itself draws without a seed (the Trial event's "Entrant 342"), which also changes
   between two plays on the old path. A choice takes about 8% less time with nothing else running.
5. **The learner holds less memory.** A game's encodings are kept side by side, so the memory
   around them can be given back; the GPU's unused buffers go back every 2 updates instead of
   8 (`drain_every`) and between phases; the loaded checkpoint is let go of after the start.
   Learning round 24 of main-v39 again on copies, with games playing alongside, took 648 s
   instead of 680 (peak 15.1 GB instead of 16.1). The hoped-for 3 minutes are not there, so
   memory is not what slows the learner most.

No change touches how a choice is credited or taught. Items 4 and 5 do the same arithmetic as
before. (The Mac's GPU itself repeats a round only to about seven digits.)

## Start

From main-v39's latest finished round. main-v39 stays whole and can be continued.
`scripts/start-entity-v40.sh` runs control-v40 first: three tiny rounds, of which the second
plays no pairs and the third does.

## How to judge it

- Minutes a round against main-v39's, over at least five rounds (one of them with pairs).
- The 256-game tests should stay level with main-v39's (37.7 and 38.3 floors, 63 and 59 wins).
- The critic's held-back error should not get worse for stopping sooner.
