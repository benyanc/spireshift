# main-v39: Act 3 boss practice with human decks

## Why

main-v38's three tests are level with main-v36's (+0.6 floors, range -0.5 to +1.7; two fewer
wins in 100). Its deck lessons taught matching, but no test showed a gain.

The boss test (`entity_boss_decks`, 2,700 fights from 150 Act 3 boss starts of main-v38) says
where the limit is:

| Brought to the boss | Won |
| --- | --- |
| Its own deck, relics and HP | 37% |
| A human's deck, its own relics and HP | 48% |
| A human's deck, relics and HP | 37% |
| The same humans, with those builds | 81% |

Better decks add about 12 points. Fighting with a good build is worth much more, and the player
rarely meets one: its Act 3 bosses are few, and always with decks it built itself.

## What changes

- 50 of each round's own Act 3 boss starts are fought again with three human decks each, twice
  per deck: 300 fights a round, against about 10 before. Bosses are drawn by loss rate, as the
  other boss practice is.
- Half the decks come with the player's own relics and HP, half with the human's.
- Every fight has shuffles of its own, and the player makes every choice, as in a real game.
  The two tries with one deck are judged half against each other (`practice_group_mix`).
- main-v38's deck lessons are off. They cost about two minutes a round and changed no test.

Everything else is main-v38: the same games, tests, learning steps and other practice.
`lent_starts` can be changed while it runs; 0 plays none of these fights.

## Keeping the boss test fair

- The test uses Ascension 8 runs. Practice uses 2,563 other runs, from Ascensions 5, 6, 7 and
  9, and `make_pool` stops if the two share a run.
- Practice starts come from main-v39's own games, whose worlds are new. The test's 150 starts
  are from main-v38's worlds, so they are never practiced here. main-v38 itself practiced some
  of them with its own decks, which is the same for both sides of the comparison.

A lent fight exists only from its save. If that fails it counts as failed; it is never played
again in full, because that would be the player's own deck.

## Start

From main-v38's latest finished round. main-v38 stays whole and can be continued.
`scripts/start-entity-v39.sh` runs control-v39 first. Its few games seldom reach Act 3, so its
four boss starts are ones main-v38 saved.

## How to judge it

- `own_fights.lent.act3`: the share won should rise over the rounds. It starts near 40%.
- The boss test again after 20 rounds: own deck 36.6%, human deck 48.3%, human build 36.6%.
- The 256-game tests against main-v38's and main-v36's: wins first, then floors.
- Risk: more learning from Act 3 bosses could loosen other choices. Watch Act 1 and Act 2
  clears and the fight entropy (0.50 to 0.54).
