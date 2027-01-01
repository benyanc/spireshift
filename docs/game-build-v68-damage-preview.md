# Game build v68: the game's own damage numbers on attacks in hand

## Why

A player of the real game holds an attack over an enemy and sees the number it will do to
that enemy, with Vulnerable, Weak, Strength and everything else counted in. The host sent
only the number printed on the card, so our player had to learn that arithmetic from
results.

## What changes

`backend-patches/headless-damage-preview-v1/damage-preview.patch`, over game build v67, adds
to each attack in hand, for each enemy it could hit: the damage of one hit, the number of
hits, the HP that enemy would lose behind its block and the HP it would have left. The host
asks the game for them: the same call the game makes while a card is held over an enemy, then
the game's own rules for how much HP a hit takes. No rule, choice or random draw changes.

A number the game does not fix before the card is played is left out: random targets, a
number of hits that depends on something still to happen, and enemies that cap, cancel or
harden against single hits of a multi-hit attack.

`src/spireshift/entity_damage.py` then moves these numbers to the choice they belong to
("Play Bash on Nibbit": hit, hits, HP lost, HP left, whether it dies), and adds to "End turn"
and to the player's own facts how much damage the enemies' shown intents add up to, how much
passes the block held now and the HP that would leave. It adds and removes no choice.

Build v68 compiles twice to the same bytes. The helper add-on is re-pinned in declaration v7
(`configs/entity-learning/headless-adapter-repinned-v7.json`); every v6 host's add-on
rebuilds byte for byte. main-v31 is the first run to play it.

## Checks

Twelve whole games by main-v30's player, on six worlds used only for checks. Each number was
compared with the HP the enemy really had on the next screen.

| | first six games | second six games |
|---|---|---|
| aimed attacks right | 831 of 831 | 671 of 682 |
| attacks on all enemies right | 48 of 48 | 28 of 29 |

Attacks that ended the fight, opened another choice or hit one of two identical enemies
cannot be compared this way and are not counted. All 12 misses are the same case: the enemy
lost exactly 6 HP more than the number said, in the two games whose player held Kusarigama,
which hits a random enemy for 6 after every third attack. The number shown is the one the
game itself shows, and the game does not count that relic in it either.

"End turn" is a sum of intents, not a prediction. Effects at the end of a turn (regeneration,
burns, more block, cards that play themselves) are not in it. It matched the player's next HP
in 321 of 379 turns of the first six games and 265 of 344 of the second.

Eight more whole games (3,172 choices) were played on build v67 without the numbers and on
v68 with them, by the same player with its new table rows still at zero: every choice, its
probability and every ending are the same.

These games are checks: they are not training data and say nothing about strength.
