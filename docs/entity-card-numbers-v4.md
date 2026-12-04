# Card numbers for the entity player (projection v4, game build v62, main-v7)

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

## Game build v62: pick-a-pack and pile numbers

Two gaps were in the game's own output, so a projection version could not fix them.
`backend-patches/headless-card-numbers-v1/card-numbers.patch` changes one file
(`RunSimulator.cs`) of host v61, which is build 60 plus the card-reward hand-off
repair main-v7 also takes (docs/entity-card-reward-handoff-v61.md), in two places
(details in that folder's README):

1. **Pick-a-pack (Scroll Boxes) cards** were built with
   `VisibleSelectionCard(card, false)`, which leaves out the numbers and upgrade
   preview. The original sts2-cli code sent numbers here; our transition-views patch
   (v46) moved the screen onto the shared helper with the switch off. v62 passes
   `true`, as card rewards and the shop do, and falls back to the old plain view for a
   card whose numbers cannot be read, so the screen cannot crash on this change.
   This is the Iron Wave / Headbutt gap. It is rare: 35 of 60,725 decisions in 338
   saved main-v6 games, every pack card new (none upgraded or enchanted).
2. **Draw, discard and exhaust piles.** `VisiblePile` computed each card's numbers
   and never wrote them out. v62 writes `stats` with the numbers the card shows in
   its pile, read the same way as hand cards. Projection v4 already keeps `stats` on
   pile cards when the game sends it. The live check found that the game applies the
   player's Weak and Frail only to cards in hand. A pile card shows its printed
   number (Strike 6, Defend 5), and the hand copy shows the reduced number (Strike 4,
   Defend 3). The pile numbers always equal the pile card's own description, which
   is what the game shows in its pile view. So pile numbers mean "the card's number
   before this turn's debuffs", and the hand gives the current one.

`src/spireshift/entity_game_build.py` builds v62 the way v60 and v61 were built:
two copies of v61 with the patch, compiled with the pinned compiler, which must agree
byte for byte; the game DLL and Godot support DLL must be unchanged, and v61 is
checked unchanged before and after. `configs/entity-learning/sts2-cli-card-numbers-game-build-v62.json`
declares the swap. It names v61's report and pins, and pins v62's report id once
built (null until then, and a plan using it refuses to start). Each game process
swaps build 60 for host v61 (entity_host), then v61 for v62, replacing only the
candidate folder and the build pins, in memory. The patch was written against v61's
source and also applies to build 60 (only line offsets differ: the two patches touch
different parts of the file).

## Practice fights under main-v7

A practice fight replays the frozen source model up to a verified start and checks
that the model input at the start is identical to the recorded one. With more numbers
on screen that check would fail on every practice fight. `entity_frozen_view` gives
the source model, and the start check, the input as the frozen setup showed it:
`stats` and `after_upgrade` back to null on run-deck and pile cards, and on pack cards
on the pick-a-pack screen. Nothing else changes; from the start on, the entity player
sees the numbers. The start check still compares the whole input, so any difference
the view missed stops the fight.

## Offline checks of v62 and the frozen view

The game build cannot run in the cloud or the Mac's Linux shell, so v62's output was
simulated on saved main-v6 games: each raw game state got placeholder numbers on
pile and pack cards, then went through the real v4 projection, surface projectors,
converter v16 and entity encoder (`scripts/simulate-entity-card-numbers-v1.mjs`,
`scripts/convert-entity-simulated-pairs-v1.mjs`, `scripts/check-entity-frozen-view-v1.py`).
73 games (all 34 with a pick-a-pack screen, plus 39 others), 12,859 screens:

- Pile and pack numbers reach the model with the same labels as hand and offered
  cards (`public_card_views/view/stats/...`).
- **The frozen view returns exactly the frozen model input on all 12,859 screens**,
  and leaves frozen input unchanged on all of them.
- Encoder, 18 games, 3,109 screens: every screen encodes; token layout unchanged
  except on pick-a-pack screens, which gain the 18 number tokens a card reward screen
  already has; no state or attribute cap reached (largest state 250 of 384 tokens).

## Live check before main-v7

After main-v6 stops (these commands refuse while other games run), on the Mac:

```bash
uv run python -m spireshift.entity_game_build   # builds artifacts/entity-learning/game-build-v62
# then pin the new report_id in configs/entity-learning/sts2-cli-card-numbers-game-build-v62.json
uv run python -m spireshift.entity_adapter      # builds artifacts/entity-learning/adapter-repinned-v1
# then pin its report_id in configs/entity-learning/headless-adapter-repinned-v1.json
scripts/run-entity-learning-v1.sh screens main-v6 --checkpoint artifacts/entity-learning/main-v6/weights/ema-rNNNN.pt --games 2 --processes 2
scripts/run-entity-learning-v1.sh screens main-v7 --checkpoint artifacts/entity-learning/main-v6/weights/ema-rNNNN.pt --games 4 --fights 8 --processes 4
scripts/run-entity-learning-v1.sh handoff main-v7 --checkpoint artifacts/entity-learning/main-v6/weights/ema-rNNNN.pt --games 4 --processes 4
```

The add-on build needs the hand-off check's two slow test hosts already built; if one
is missing it stops (do not build hosts as part of it). Run it with the same
OMP/OPENBLAS/VECLIB_MAXIMUM/MKL_NUM_THREADS=1 variables as the game build, then run
`uv run pytest -q tests/test_entity_adapter.py tests/test_entity_learning.py` and
commit only the pinned report_id. The checks used ema-r0160. If a check refuses
because a folder from the crashed first attempt exists, move that folder aside to a
name ending `-crashed-adapter` (failed attempts are kept, never deleted). Report the
add-on build's printed JSON (`unchanged_copy_reproduces_frozen`, per-host sha256),
the full output of both checks and the first line of any game error. Never start
`train main-v7` from these steps.

Expected under main-v7: run deck about 90% with numbers, piles about 90%, pack cards
numbered when a pack screen comes up, and every practice fight past its start check.

Result (2026-12-04, ema-r0160): deck 94%, draw 95%, discard 99%, exhaust 36% (mostly
Ascender's Bane), pick-a-pack 12 of 12; 8 of 8 practice fights past the start check;
hand-off verdict as expected. `pile_numbers_against_hand` was 63% (3,369 of 5,360).
`scripts/compare-entity-pile-hand-numbers-v1.py` found that only damage and block
numbers differ. In all 40 examples it printed, the pile card was at its printed
number and the hand copy was reduced by 25%, as Weak or Frail do. Each pile card's
numbers matched its own description.

## The helper add-on, re-pinned (found by the first live check)

The first main-v7 live check stopped every game at startup: the helper add-on that
loads next to the host program (deferred potion discards, potion queue, merchant
overlay, card-choice cleanup) checks that the host is byte for byte host60 and aborts
otherwise ("Deferred potion acknowledgement requires frozen host60/game"). Host v61
and v62 both differ, so both aborted; so would the hand-off check's slow test hosts.
The main-v6 control, on host60, played normally.

`src/spireshift/entity_adapter.py` builds one copy of the add-on per newer host (v61,
v62, test-v60-slow, test-v61-slow). Each copy differs from the frozen add-on only in
the host hash it accepts: the single host60 hash in `DeferredPotions.cs`,
`PotionQueue.cs` and `MerchantOverlay.cs` is replaced by that host's hash, in a copy
of the sources in a new folder, compiled twice to the same bytes. The build first
compiles the unchanged copy and records whether it reproduces the frozen add-on.
None of the host methods the add-on hooks are touched by the v61 or v62 patches.
Each game process loads the copy for its host after the host and game build swaps
(`entity_game.init_worker`); host60 keeps the frozen add-on. Declared in
`configs/entity-learning/headless-adapter-repinned-v1.json`; runs record it as
`adapter`.

## Still without numbers

Relic card previews and event tooltip cards. Small; their descriptions still show
the numbers as text.
