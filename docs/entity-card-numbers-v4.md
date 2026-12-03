# Deck-card numbers for the entity player (projection v4, main-v7)

## What was missing

The game (sts2-cli, patched) sends a number block for most cards: damage,
block, cards drawn, and so on, plus what an upgrade would change. Whether those
numbers reach the model depends on where the card is shown. Counted on 513
screens saved by main-v6 game r0159-run-099 (frozen projection v3, converter v16):

| Where the card is shown | Game sends numbers | Model sees numbers |
|---|---|---|
| Hand, in fights | yes | yes (1,434 of 1,666; the rest have none, e.g. Ascender's Bane, Havoc) |
| Offered cards (rewards, shop, card choices) | yes | yes |
| **Run deck** (every screen) | yes (10,387 of 11,895) | **no: 0 of 11,895** |
| Draw, discard and exhaust piles | no (0 of 6,677) | no |
| Pick-a-pack screen (Scroll Boxes) | no | no |
| Relic card previews, event tooltip cards | no | no |

So the run deck is the one place where the game's numbers were dropped on the
way to the model. The cause is in the STS2-headless projection
(`managed-player-environment.mjs`): offered cards are copied by `cardProperties`,
which keeps `stats` and `after_upgrade`, but the run deck is copied by
`visibleCombatCard`, which leaves both out. The converter then fills the missing
fields with nulls, so the model saw `stats=null` on every deck card, the same
signal as a card with no numbers at all. Hand cards are fine because a later
fight surface (`engine-combat-surface-v6.mjs`) rebuilds them with the numbers.

## The fix

`patches/engine/sts2-headless-public-card-projection-v4.patch` is v3 plus one
change: `visibleCombatCard` copies `stats` and `after_upgrade` when the game
sent them for that card. Where the game sends no such field (piles, relic
previews, tooltips), nothing is added, so "not reported" stays distinct from the
game's own "no numbers". The frozen v3 patch, its cache and every frozen recipe
are unchanged.

`configs/entity-learning/sts2-headless-public-card-projection-v4.json` declares
the swap: it names the exact v3 patch it replaces and the v4 patch and patched
file hashes. `src/spireshift/entity_projection.py` checks both and replaces only
the patch pin, in memory, in each game process. The worker's existing checks
then build and verify a new fingerprinted copy under
`artifacts/engine-runtime-code/`. `main-v7` is main-v6 with this projection,
continuing from main-v6's player at the round main-v6 stops after, with new
training worlds (prefix `SP1RESH1FTA8EH`). The progress file records the
projection and a resume refuses a different one.

## Checks on real saved games

Every main-v6 game that stopped with a failure keeps its raw game transcript and
the screens it showed. These were replayed offline through the real v3 and v4
projection code, with the production surface and read projectors
(`scripts/replay-entity-projection-v1.mjs`, `scripts/compare-entity-projection-v1.py`).

- 246 games, 46,985 screens (5 more could not be rebuilt offline under either
  version: merchant map screens needing state the transcript lacks).
- **v3 replay equals the live run on every screen**, screen and reads, so the
  replay is faithful.
- **v4 changes nothing but the run deck**: every screen's interaction, hand,
  piles and other reads are identical; on the deck, each card gains exactly
  `stats` and `after_upgrade`, all other fields and the order unchanged.
- **Deck numbers equal the game's own on every screen** (multiset of name,
  upgrade, numbers and upgrade preview against the raw deck).
- 784,643 of 854,436 deck card entries (92%) now carry numbers; the rest are
  cards without numbers.

The model input was then built from the same screens with converter v16 and the
entity encoder (`scripts/convert-entity-projection-pairs-v1.mjs`,
`scripts/encode-entity-projection-pairs-v1.py`), on 12 games, 1,904 screens:
same tokens in the same order on every screen; only deck-card tokens change,
replacing `stats=null` / `after_upgrade=null` with the numbers; no state or
attribute cap is reached (largest state 161 of 384 tokens). Deck numbers use the
same labels the model already learns from for hand and offered cards
(`public_card_views/view/stats/damage`, ...).

## Live check before main-v7

The offline checks use real game states but not a live v4 worker. After main-v6
stops (the command refuses while other games run), play two greedy diagnostic
games that keep every screen and count numbers per place, once with each plan:

```bash
scripts/run-entity-learning-v1.sh screens main-v6 --checkpoint artifacts/entity-learning/main-v6/weights/ema-rNNNN.pt --games 2 --processes 2
scripts/run-entity-learning-v1.sh screens main-v7 --checkpoint artifacts/entity-learning/main-v6/weights/ema-rNNNN.pt --games 2 --processes 2
```

Expected: `run deck` near 0% with numbers under main-v6 and about 90% under
main-v7; hand and offered cards unchanged; piles 0% under both (see below).
About 10-15 minutes in all. Then `train main-v7`.

## Not fixed here: gaps in the game's own output

These need a new patched game build (sts2-cli `RunSimulator.cs`), a bigger
frozen-rule step than a projection version:

1. **Draw, discard and exhaust piles.** `VisiblePile` computes each card's
   numbers and then never writes them out. Adding `stats` to its output, and
   the projection keeping it (v4 already does when present), would cover about
   6,700 pile entries per game.
2. **Pick-a-pack (Scroll Boxes) cards.** `bundle_select` builds each card with
   `VisibleSelectionCard(card, false)`, which skips numbers and the upgrade
   preview. This is the Iron Wave / Headbutt gap seen in saved main-v5 menus
   (one bundle screen each). Passing `true`, as card rewards do, would fix it.
3. **Relic card previews and event tooltip cards** carry no numbers. Small;
   descriptions still show the numbers as text.
