# What the model actually sees: adapter check (2026-12-04)

Checked on saved real screens, read only. Nothing in the repo, the frozen files or the
main-v7 run was changed. All work ran in the Mac's Linux shell on copies, at low load.

## How it was checked

- **What the model gets:** the 1,805 exact model inputs saved by the main-v7 live check
  (`artifacts/entity-learning/main-v7/screens-ema-r0160/game-0001..0012.json`, projection v4 +
  game build v62), run through the real encoder (`src/spireshift/entity_encoder.py`) to see the
  final tokens, including what the 96-items-per-token and 384-token limits cut.
- **Game data vs model input:** 2,725 screens from 6 saved games that kept the game's raw
  output (main-v7: r0005-run-323, r0005-run-212, r0001t2-run-371; main-v6: r0153-run-165,
  r0108-run-165, r0117-run-002). Each raw game state was matched to its screen (all matched)
  and every raw value was looked for in the model input under the same field name.
- **Same screen twice:** each screen converted twice (second time with the reads in reverse
  order), and each model input encoded twice and once more with every field shuffled.

## Gaps, most likely to matter first

1. **Some actions lose their name before the model sees them.** Each action is one token
   with room for 96 facts. "Use <potion>" on yourself carries the whole player, hand
   included, so it overflows and the verb ("use"), the label ("Use Speed Potion") and which
   potion it is are cut. Only the hidden link to the potion's slot survives. Same for
   "Confirm" on multi-card choices. Seen on 33 of 1,209 fight screens (live check) and
   39 of 1,760 (saved games), and 1,066 "Confirm" actions on 33 card-choice screens.
   *Encoder limit, our code.*
2. **Card-choice screens carry a pile of loose, unlinked card pieces.** Every card reward
   screen (58 of 58) and card selection screen (29 of 29) has one detail read per offered
   card. The encoder splits each into about 7 separate tokens (stats, upgrade preview,
   description...) with no link to the card they describe. The same facts are also present,
   properly linked, on the card itself, so nothing is lost, but it adds noise: on a
   "Transform" screen offering 27 cards, 183 of 258 tokens are these loose pieces.
   *Encoder, our code.*
3. **Slot handles leak in as numbers.** The encoder's own rule is that slot ids are links,
   never meaningful numbers, but every action carries `subject/public_slot#N` (and
   `arguments/entity/public_slot#N`) as a number, and so do the loose pieces above. Slot
   numbers follow screen order, so this is a meaningless position signal the model can
   latch onto. *Encoder, our code.*
4. **Event choices: the important numbers are only in the sentence.** 51 of 107 event
   options say things like "Lose 8 HP", "Pay 125 Gold", "Raise your Max HP by 11". The model
   gets each sentence as one opaque label, so it cannot compare "Pay 125 Gold" with its 99
   gold or weigh 8 HP against its current HP. The game itself sends no separate numbers
   here. *Game output.*
5. **Relic and potion offers have no id.** Neow and other ancient relic offers, and relic
   and potion rewards, show only the name and description text, no `definition_id`. Once
   owned, the same relic appears by id, so the model cannot connect "Golden Pearl" on offer
   to GOLDEN_PEARL it already knows. Gold rewards are only text ("9 Gold"). *Game/projection.*
6. **Big numbers are blurry.** Exact number tokens exist only from -20 to 120. Above that
   (boss and elite HP, gold) the model gets a log-scale value: 150 and 250 HP share a bucket
   and differ only slightly in the scale value. Low HP (where kill math matters) stays
   exact. *Encoder.*
7. **Relic and potion numbers are dropped.** The game sends them (e.g. Black Blood heal 12,
   Pendulum every 3 turns); the frozen upstream projection strips them (`vars` in
   `withoutDeck`). They are fixed per relic, so the id mostly covers it. *Projection.*
8. **Lists without ids are merged into one bag.** Map node children lose which column goes
   with which room type (recoverable by matching against the child nodes); an event option
   with two tooltip cards mixes their facts; the visited path loses its row/column pairs.
   *Encoder.*
9. **Smaller:** card descriptions are whole-sentence labels (333 different sentences for
   109 cards; the numbers are also given separately, so this is noise, not loss); the map
   is only shown on map screens, not at rest sites or shops; pile cards show printed
   numbers while hand cards show the after-Weak/Frail numbers (known, the game's own rule).

## Checked and correct

- **Same screen, same input, every time:** converter 2,725 of 2,725 identical (also with
  the reads in reverse order); encoder 361 of 361 identical, also with all fields shuffled.
- **Nothing else from the game is lost.** Apart from the items above, every raw value
  reached the model (others only renamed, e.g. shop `cost` = `price`, matched exactly).
- **Fights:** hand cards with current numbers and playability; enemies with HP, block,
  intents (type, damage, hits, total) and powers with amounts, each power tied to the right
  enemy; player HP, block, energy, powers, pile counts; deck (v4) and piles (v62) numbered.
- **Shop:** every price, sale flag, affordability and the removal price equal the game's.
- **Map:** all nodes with type and state, the current position, the boss.
- **Limits:** the largest screen used 258 of 384 tokens; no state token hit the
  96-fact limit (largest 86, the map). The skipped "referents" list only repeats names.

## Screens to check by eye

All in `artifacts/entity-learning/main-v7/screens-ema-r0160/game-0001.json`, `trace[N]`
(`public` is zlib + base64 JSON):

| trace | Screen | What to look for |
|---|---|---|
| 31 | Fight, floor 4, holding Speed Potion | "Use Speed Potion" token is full at 96 facts, all from the hand; no verb, no label, no potion name |
| 0 | Neow, relic offers | Golden Pearl / Nutritious Oyster / Dowsing Rod: name and text only, no relic id |
| 27 | Event "Slowly Find an Exit" | "Lose 8 HP" exists only inside the sentence |
| 53 | Rewards | "9 Gold" is text; "Potion of Binding" has no potion id |
| 90 | Terror Eel, 150 HP | HP and max HP both shown as bucket `e7` (127-254) |
| 296 | "Choose a card to Enchant", 16 cards | 112 of 169 tokens are loose card pieces with no link to their card, incl. `public_slot#N` as a number |

## If you want to fix these

All are input changes (no scripted game choices). Any change alters the model input, so,
like v4, it needs a new run (practice-fight start checks would need the frozen view again).
Cheapest wins, in one encoder version: keep `verb`/`label`/`subject` first and stop folding
whole entities into action arguments (a slot link is enough); treat any `public_slot` key as
a link, never a number; drop or link the per-card detail reads; add exact tokens above 120.
Projection side: keep relic/potion `vars`, give offered relics and reward potions their id.
