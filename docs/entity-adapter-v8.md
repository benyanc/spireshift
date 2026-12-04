# Adapter fixes for main-v8 (encoder v2, projection v5, game build v63)

The adapter check (`docs/entity-adapter-check-v1.md`) found nine ways the model's input
was weaker than the game's data. main-v8 fixes all of them except "the map is only shown
on map screens" (see the end). Every fix is a new, labelled version; the frozen game,
frozen projection, frozen add-on, original checkpoints and main-v7's own files are not
changed, and main-v7 keeps playing exactly as before.

| Check item | Fixed in | What changes for the model |
|---|---|---|
| 1. Actions lose their name | encoder v2 | An action reads `verb`, `label`, `subject` first. Whole entities nested in an action's arguments become links to their own tokens, so no action reaches the 96-fact limit (largest now 88). |
| 2. Loose card pieces | encoder v2 | A card's views that repeat the same facts are read once (`view`), different views as `view2`...; the detail reads stay on their card. On the 1,805 live-check screens the largest screen drops from 258 to 117 tokens. |
| 3. Slot numbers leak in | encoder v2 | Any `public_slot` is a link, never a number (0 number attributes left). |
| 4. Event numbers only in the sentence | game build v63 + encoder v2 | The game now sends each event's number table (gold, HP, cards...), and the encoder reads the numbers inside any text as numbers (`description/n0#8`) next to the text with its digits masked (`description~=Lose # HP.`). |
| 5. Offered relics and reward items have no id | game build v63 + projection v5 | Event relic offers carry `relic_definition_id`; potion and relic rewards carry `definition_id`; gold rewards carry `amount`. |
| 6. Big numbers are blurry | encoder v2 | Exact tokens for -20..120 as before; above that a size band (powers of two) plus a tens band (`d15` = 150..159) and a linear value, so 150 and 250 HP are clearly apart. |
| 7. Relic and potion numbers dropped | projection v5 | Owned relics and potions keep the game's number table (`variables`, numbers only). |
| 8. Lists without ids merged | encoder v2 | Map links (row, column) point to the map node itself; other id-less lists of records get one combined summary per list instead of merged bags. |
| 9. Card description sentences | encoder v2 | Same text rule as 4: a sentence is read as its wording with the numbers masked, plus the numbers, so one card's sentence at different numbers is one wording. |

## The pieces

- **Encoder v2** (`src/spireshift/entity_encoder_v2.py`, id `entity-public-items-v2`).
  Same table, slots, token layout and limits as v1, so the model's shape is unchanged.
  A model records its encoder in its configuration (`ModelConfig.encoder`); v1 models
  keep their exact recorded identities. Checked on the 1,805 live-check screens and 498
  projection v5 screens: no token at the 96-fact limit, every action keeps its verb and
  label, no slot numbers, the same input always gives the same encoding, at most 176
  of 384 state tokens. 92% of v1's state facts are unchanged, so main-v7's weights still
  fit most of what they see.
- **Projection v5** (`patches/engine/sts2-headless-public-card-projection-v5.patch`,
  declared in `configs/entity-learning/sts2-headless-public-card-projection-v5.json`).
  v4 plus the facts in rows 5 and 7. Replayed on main-v7 game r0005-run-323: 498 of 498
  screens rebuilt, and the only differences from v4 are additions (relic numbers on
  3,411 relic views, potion numbers on 113, 34 gold amounts, 23 reward ids); the
  converter (v16) accepts all of them.
- **Game build v63** (`backend-patches/headless-event-facts-v1/`, declared in
  `configs/entity-learning/sts2-cli-event-facts-game-build-v63.json`). Host v61 plus the
  v62 card-numbers patch and then the event-facts patch. One file, the event screen only:
  each option carries the event's number table and the offered relic's id. If reading
  the numbers fails, the option is sent exactly as before. Built by
  `python -m spireshift.entity_game_build v63`, two agreeing builds, like v62.
- **Helper add-on v2** (`configs/entity-learning/headless-adapter-repinned-v2.json`).
  The same re-pin as v1 for one more host (v63). Built by
  `python -m spireshift.entity_adapter v2`.
- **Practice fights** replay the frozen source model on the input as the frozen setup
  showed it (`entity_frozen_view`). The view now also removes `variables`,
  `relic_definition_id`, and gold `amount` / item `definition_id` on rewards. On the 498
  replayed screens, the view of each v5 input equals the main-v7 view of its v4 input,
  and the new rules change nothing on v4 input.
- **Screen check** (`screens`) also counts the new facts (`new_facts`), and can read
  main-v7's weights with the plan's encoder (a converted copy is kept in the check's
  folder), so main-v8's whole input can be checked live before training.

## main-v8

`PLANS["main-v8"]` is main-v7 with encoder v2, projection v5, game build v63 and add-on
v2, and new training worlds (`SP1RESH1FTA8EJ`). It continues from a copy of main-v7's
player at the round main-v7 was stopped after, with main-v7's learning rate and games
per round. The weights load unchanged (same shape); expect the first rounds to dip a
little while the player adjusts to the inputs that changed.

## Steps on the Mac

The two builds can run while main-v7 still trains, from a separate checkout of this
branch (a git worktree next to the playing tree), at low priority. The outputs land in
the playing tree's ignored `artifacts/`; no tracked file there changes. Run from the
playing tree (`$V8` is the worktree):

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=$V8/src nice -n 19 uv run --no-sync python $V8/src/spireshift/entity_game_build.py v63
# pin its report_id in $V8/configs/entity-learning/sts2-cli-event-facts-game-build-v63.json
PYTHONPATH=$V8/src nice -n 19 uv run --no-sync python $V8/src/spireshift/entity_adapter.py v2
# pin its report_id in $V8/configs/entity-learning/headless-adapter-repinned-v2.json
```

After main-v7 is stopped and this branch (with both pins) is merged and pulled into
the playing tree:

```bash
scripts/run-entity-learning-v1.sh screens main-v8 --checkpoint artifacts/entity-learning/main-v7/weights/ema-rNNNN.pt --games 4 --fights 8 --processes 4
caffeinate -i scripts/run-entity-learning-v1.sh train main-v8 --processes 8
```

The screen check should show event numbers and relic ids on event screens, reward
amounts and ids, relic numbers, every card place numbered as in main-v7, and all
practice fights starting (a frozen-view miss stops a fight with a start-check error
instead of passing).

## Not changed

- **The map on every screen.** The map is still shown only on map screens. Adding it
  everywhere would add dozens of tokens to every screen (slower training) for a
  small gain: the next map choice shows the whole map anyway.
- **Pile numbers vs hand numbers.** Piles show printed numbers, the hand shows numbers
  after Weak, Frail and similar effects. That is the game's own rule, not a loss.
