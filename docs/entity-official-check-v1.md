# Entity player: simulator vs real game in Act 1 elite and boss fights (prepared, not run)

Backlog item 4. The training numbers all come from the headless simulator. No elite or
boss fight has ever been played in the real game for comparison: the earlier paired
runs died on floors 7–9. This check asks one question: when the new entity player
fights the same Act 1 elites and bosses in the real game, do the fights go exactly the
same way, through the boss's death, the reward screen and the move to Act 2?

It is diagnostic only. It makes no weight update, produces no training data and
promotes nothing. The frozen player makes every choice in both games; no choice is
made by a rule.

## What it uses

- **Player:** main-v2's development EMA weights from round 150
  (`ema-r0150.pt`, sha256 `04f36ed9…1469`, model id `d0e9065d…17cc`). This is the best
  development round so far (28 Act 1 boss wins out of 128) and its file is kept by the
  run's pruning rule. The check copies it into its own folder first.
- **Worlds:** the 128 development worlds `SP1RESH1FTA8ED0001–0128`, already played and
  disclosed by the training run. The sealed final-test worlds are never touched.
- **Real game:** the frozen v0.111.0 working app, Connector36, started headless with an
  isolated profile and the existing integrity, profile and clean-shutdown checks.
- **Inputs:** the same shared-input converter (v16) the entity player trains with, in
  both games.

## Stages

`scripts/check-entity-official-v1.sh` runs these in order. Each stage saves its result
and is skipped when rerun; a stopped case is kept as it is and never retried.

1. **Scan (headless, ~10 min).** Replay the whole round-150 development panel and check
   that every game reproduces its saved floor, outcome and act clears. This proves the
   replay is exact and names each world's Act 1 boss and the fight that ended it.
2. **Choose cases (instant, rule fixed in advance).** For each Act 1 boss, the first two
   worlds where the player beat it and the first one where it died to it; then the three
   elite fights that ended the most runs, one world each. At most 14 cases, boss wins
   first. Only exactly reproduced games are eligible.
3. **Headless record (~1 min per case).** Play each case again and save every input and
   choice. A boss win is recorded until the first decision of Act 2, so the boss's death,
   the reward screen and the act change are all included. A death is recorded to the end.
4. **Real game (~8–10 min per case).** Start the same seed in the real game and let the
   same player choose. Every input is compared with the headless input at the same step.
   A difference in what is shown is recorded and play continues. If the player's
   *choice* differs, the two games are no longer on the same line, so that case stops
   there and the report says where.

## What the report shows

For each case (`artifacts/entity-official-check/v1/cases/<case>/official/comparison.json`):

- how many states matched exactly, and the first one that did not, with the exact fields;
- whether and where the player's choice diverged;
- each elite and boss fight turn by turn (HP, block, energy, enemy HP) in both games;
- the boss's death and everything after it up to Act 2;
- any enemy HP of 100,000 or more (the Waterfall Giant 999,999,999 question).

## When to run it

Not while a training run is going. Both the training run and this check refuse to start
while the other's game processes are running, and the Mac is already short on memory
during training (about 6 GB free and 22 GB of swap at main-v2 round 176). The natural
time is the switch from main-v2 to main-v3: stop main-v2, run this (about 2–2.5 hours),
then start main-v3. Main-v2 can also be stopped and resumed later; an interrupted round
is simply played again with new worlds.

Suggested order: `scan`, then `official --limit 1` as a shakedown (this code has not yet
run against the real game), then `official` for the rest.

## Limits

- The real-game client is new: the natural start of the earlier natural-ending client
  combined with the Connector36 client that supports compact card answers. It has only
  been syntax-checked so far; the shakedown case is its first real test.
- Known earlier projection gaps (for example the locked event option and shop relic
  counter in the [lifecycle ending result](native-action-lifecycle-ending-result.md))
  may show up as recorded differences before the first elite. They stop a case only if
  they change the player's choice.
- A handful of cases shows whether these fights match; it is not a full parity proof.
