# Save starts: side games load their source game's room-entry save

## What changes

Branch sides and own practice fights start at a step of a recorded source game. Until
now every such side game replayed the source game's whole recorded prefix in its own fresh
game: about 190,000 replayed screens a round, roughly a quarter of all game time.

With `save_starts` (main-v23 from a round boundary, `entity_save_start`):

* One **prefix job** per source game replays the longest of its side games' prefixes once.
  On the map screen before each side game's room it writes the game's continue save.
* That save becomes the save the game itself writes when it enters a map point
  (`RunManager.EnterMapPointInternal` calls `ToSave` and `SaveRun` before the room is made):
  the chosen point is added to the visited map coordinates and no finished room is pending.
* Each side game loads that save in a fresh process
  (`scripts/engine-qualified-learning-save-worker-v1.mjs`, the learning worker plus `save` and
  `load`). The game enters the room as its own Continue does. The side game replays only the
  rest of that room up to its start.
* The replay bookkeeping at the save point travels with the save: the recorded replay's
  position and cycle guard, the act-map memory and the in-fight tracking. The model and the
  screen-id memo are the side game's own.

Starts in the first room, starts whose map answer was not a map move, and every start of a
prefix job that failed replay in full as before. A side game that fails after a load is set
aside under `save-start-failures/` and plays again in full: the round keeps exactly the game
and record it has without save starts. A round's record names
`save_starts: {version, prefix_jobs, from_saves, in_full, prefix_failed,
failed_from_save_then_in_full}`.

## What a load does not set up

A loaded game's process skips what only a normal start installs (checked in the headless
host's `StartRun` and `LoadSave`, and every reader of the player profile in the game
assembly):

* The benchmark player profile. Inside a run it is cosmetic: card, relic and potion pools
  come from the unlock state stored in the save, and the only profile readers during play are
  a relic icon name, a boss title from lifetime kills (zero in both) and the tutorial room
  check, which test mode skips.
* The crystal grid event's screen. Without it the event fails on its first choice, so such a
  side game falls back to a full replay. (Starting the normal game first and loading over it
  is refused by the game: a run is already set up, and the host's only clean-up ends the
  process.)

## Why it plays the same games

* Every screen replayed after a load is still checked against the recorded answer digests,
  and the start screen against the recorded start. A loaded game that differs fails loudly
  and is never retried.
* A save written on a screen inside a room is not a continuation. The game rebuilds the room
  when it loads (fights redeal from the advanced shuffle stream, pending rewards come back), and
  about half such saves failed to load. Only the room-entry save is used.
* Whole games of main-v23's round 3 (27 runs) were replayed continuously and reloaded from
  map saves at up to 4 sampled map screens each. Every reload showed the same public input on
  every screen to the same ending as the continuous replay (see Evidence).
* Real side games of round 3, one of each kind (practice boss fight, card reward, card
  selection, event, rest, reward claim, shop, potion in a fight), were played in full and from a
  save with the same stream. Their records are identical apart from timings. The event game
  met the crystal grid after its load and fell back to a full replay, as designed.

The Trial event stays random either way: it numbers its entrant from the game's clock
(`Rng.Chaotic`, seeded with the process start second; see entity-learning-v11), and the player
sees that number. Four full replays of one side game showed four different numbers, and one
of them played on differently. Loaded games draw the same kind of number, so save starts add
no randomness the full replays lack.

## Evidence

* Whole-game reloads (27 round-3 runs, 108 reload points): 86 matched the continuous replay
  screen for screen to the same ending. 11 met the crystal grid after loading (the full-replay
  fallback covers them). 8 differed on the entry screen of an Act 3 event, as The Trial does in
  continuous replays too: in one of the two games, two continuous replays already differed from
  each other there. 3 were probe-script failures to parse a map label, which production does
  not do.
* Side games of each kind: identical records from a save and in full, apart from timings and
  The Trial (above).
* ``control-v23s`` (control-v23 with save starts, two rounds) must pass before main-v23 takes
  them up: its second round's side games start from saves and no prefix job fails.

The wall-clock limit is the only thing that can tell the two apart: a side game that replays
less is less likely to reach it.

## Expected effect

From round 3's declaration: 188,071 replayed screens become about 57,000 in prefix jobs plus
the rest of each room, about 5–6 minutes of a 43-minute round.
