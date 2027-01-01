# Attacks in hand carry the game's damage number against each enemy

Applied after `headless-queue-lock-v1`, over host v61, to make game build v68 for the entity
player (main-v31). One source file changes, `src/Sts2Headless/RunSimulator.cs`.

**The gap.** The game shows what an attack will do to an enemy while the card is held over
it. The host exported only the number printed on the card, so a player of the host saw less
than a player of the game.

**The change.** `AddAttackPreviews` adds four numbers per enemy to an attack in hand:
`on_<i>_hit` (one hit), `on_<i>_hits` (how many), `on_<i>_loss` (HP lost behind its block) and
`on_<i>_left` (HP left), where `<i>` is the enemy's place in the fight. They come from the
game's own preview call for that card and enemy and its own rule for the HP a hit takes. The
preview is put back afterwards, as the game does when the card is let go.

Left out, because the game does not fix them before the card is played: random targets, a
number of hits that is not known yet, and multi-hit attacks on enemies that cap, cancel or
harden against single hits.

No rule, choice, order or random draw changes: on the same worlds and answers, games play out
as on build v67 (`docs/game-build-v68-damage-preview.md`).
