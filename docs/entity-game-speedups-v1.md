# Game speedups v1 (main-v13)

`entity_game_speedups_v1` makes each game decision cheaper without changing anything the
player sees, draws or records. main-v13 and control-v13 declare it
(`PLANS[...]["speedups"]`); every older plan plays exactly as before. Each round's record
and each game's result name the speedups used.

In 88 paired live games (14,628 decisions, played alongside main-v12 training), the
screen converter's time fell 47% (1,160 s to 617 s), the choice step's (input encoding,
model and bookkeeping) 14% (625 s to 539 s), and whole games took 20% less time
(3,400 s to 2,735 s); the game's own time was unchanged.

## What changed

### Screen converter: engine-shared-input-v18 (layout v14)

The converter turns each game screen into the player's input. v18 is v17 with the same
steps computed faster; the output is the same text, and any error is the same error.

* `engine-json-fast-v1.mjs` replaces three canonical-JSON idioms with exact equivalents:
  `sameJson(a, b)` for `stableJson(a) === stableJson(b)` (a direct tree comparison),
  `jsonCopy(v)` for `JSON.parse(stableJson(v))` (a direct copy, sorted keys,
  `__proto__` kept as a key), and `sortBy(items, key)` for a sort that recomputed both
  keys on every comparison (each key now computed once; sorting is stable, so ties keep
  the same order; holes and `undefined` go last as `Array.prototype.sort` puts them).
  Anything outside plain JSON data (a `Date`, a `Map`, a `toJSON` method, a class
  instance, a bigint) falls back to the original `stableJson` computation.
* Layout v14 builds the canonical text of the input once and checks the rebuilt input
  against it once (v13 rebuilt and serialized it again).
* The input digest is computed once per screen.
* Answers can leave out the two audit fields (`layout_evidence`,
  `scalar_normalization_evidence`) that the learner never reads: a request with
  `"evidence": "digest"` gets the frame without them plus `evidence_digest`, the sha256
  of exactly that evidence (`answerFrame`). A request without the flag gets v17's answer
  byte for byte. The full frame is still kept for the commit.

### Python side of each choice: `entity_choice_fast`

* **Trial copy.** Before each choice the core copies its chooser, so an unconfirmed
  choice can be dropped. `copy.deepcopy` copied the cycle guard's whole memory and the
  previous choice's scored input. `trial_copy` copies only what a choice can change:
  the guard's two memories (dicts of sets) and the chooser's scalar fields. It refuses a
  chooser or guard with any field it does not know, so new state can never be copied in
  part.
* **Screen ids.** Each decision hashed the same screen up to four times. `ScreenIds`
  remembers the last few results by object identity (holding each object, so an id is
  never reused while remembered) and is emptied before and after every choice. The
  cycle guard hashes each answer only when it withholds something at that screen.
* **Replay digests.** A replayed menu was checked with `effective_digest(pack(menu))`
  (compress, decompress, hash). `json_digest` hashes the same JSON bytes directly.
* **Converter bridge.** `EntityConverterBridge` launches v18, asks for the digest
  answer, and refuses any answer that carries the evidence fields or lacks a well-formed
  digest.

Runs, own practice fights, every kind of branch pair and the test panels use the fast
path. A guard handed over at a start is rebound to the game's own id memo. Practice
fights that replay the frozen source player keep its guard and the original core.

## Not done

Skipping the converter on replayed starts was dropped: the converter's navigation
memory and the switch's start check need every replayed screen converted.

## Checks

1. **Helpers** (`scripts/engine-json-fast-v1.test.mjs`): 200,000 generated pairs for
   `sameJson`, 200,000 trees for `jsonCopy` (canonical text, key order, prototypes,
   own keys, no shared objects), 25,000 sorts, and fixed edge cases (-0, NaN, ±Infinity,
   `undefined`, functions, symbols, sparse arrays, integer-like and `__proto__` keys, lone
   surrogates, 500-level nesting, exotic objects). Five planted bugs are each caught.
2. **Converter** (`scripts/engine-shared-input-v18.test.mjs`): every registered family
   and 8,000 generated variations (extra and duplicate cards, detail reads, reordered
   reads, duplicate referents, random deletions and value changes) give v17's frame text
   or v17's error. Layout v14 equals v13 on 2,000 inputs, and refuses changed evidence
   with v13's message. The processes: v18 without the flag writes v17's bytes.
3. **Python** (`tests/test_entity_speedups.py`): whole games played in lockstep by the
   original and fast cores (sampled and greedy, cycle-guard withholding, a dropped
   choice, replays and a changed replayed menu, starts inside a recorded game with the
   guard handed over, ordinary and grouped branch pairs, answers in several parts),
   comparing every answer, the guard memory, the chooser state and every recorded step.
   The fast guard against cycle guard v3 on 300 random screen walks; `json_digest`
   against `effective_digest(pack(...))`, Trial menus and non-ASCII text included.
   Planted bugs (shared guard memory, no withholding, a kept id memo, a different JSON
   encoding, a kept scored input) are each caught.
4. **Saved screens** (`scripts/check-shared-input-v18-saved-v1.mjs`): every screen of
   the kept training games, in game order, through v17 and v18 with each delivered
   answer committed to both, and a sample of games through the two converter processes
   with the worker's own requests. Result: 811 games, 215,791 screens and 214,979
   commits, with no difference in any frame, error, input object, commit or navigation
   state; 21 games (9,831 answer lines) byte-identical through the processes. v18 took
   13.2 ms a screen against v17's 22.2 ms (six checks alongside main-v12 training).
   Results: `artifacts/entity-learning/speed-check-v1/saved-screens/`.
5. **Live games** (`entity_training speed-check`, `entity_speed_check`): each game
   played twice with the same weights, world and draw streams, once per path, with every
   remembered screen id recomputed and compared; the results must be identical except
   for tags and timings. Result, with main-v12's play-r0015 weights: 88 pairs (12
   sampled runs, 4 greedy test runs, 2 capped runs, 12 own practice fights, 28 card,
   shop, rest-site, event, map, reward and selection branch games, 24 potion drink and
   discard pair games with their replays and early scores, 6 removal pair games), 86
   identical. The other two failed in the game itself, at a point that does not depend
   on the player's code: one world failed on both paths after the same 111 decisions
   (a native "Queue empty" on the old path and a native potion-state error one decision
   later on the new), and one branch's old-path replay saw a different second screen
   from the game. Both errors also occur in training on the original path (main-v10 to
   main-v12). Played again, all three games were identical on both paths. Results:
   `artifacts/entity-learning/speed-check-v1/play-r0015/` (`summary.json`, `again.json`).
