# Game build v67: the host's queue is safe for two threads

## What went wrong

The review of main-v29's round 10 found that build v66 still stopped some games with
"Queue empty": prepared Lord's Parasol shops on a reward answer, and training games on a map
move. Through round 16 that message stopped three of main-v29's training games (`r0002-run-238`, `r0013-run-122`,
`r0014-run-337`) and one of main-v28's (`r0009-run-165`).

The host keeps game steps that wait their turn in a queue. The thread that handles the
player's answers empties it, and so does any other thread on which a game task finishes.
Neither used a lock, so both could go for the same last step. If the loser was the
answering thread, the answer was refused. On any other thread nothing catches the error and
the whole game program ends. That is a likely, not proven, cause of the round 10 test game
whose program exited in a Lord's Parasol shop: its message was not saved.

## The fix

`backend-patches/headless-queue-lock-v1/queue-lock.patch`, over game build v66, changes only
the queue's own class. Looking for a step and taking it are one operation under a lock. The
steps still run outside it, because some wait for the player's next answer.

Build v67 compiles twice to the same bytes. The helper add-on is re-pinned in declaration v6
(`configs/entity-learning/headless-adapter-repinned-v6.json`); every v5 host's add-on
rebuilds byte for byte. No run plays v67 yet: it is for main-v30.

## Checks

`scripts/check-host-queue-v67.py` compiles the queue class of both builds into a small
program, without a game:

| | v66 | v67 |
|---|---|---|
| order of 122,812 records on one thread | same | same |
| rounds of 300 with lost or repeated steps, two threads | 235 | 0 |
| errors, two threads | 5,496 | 0 |

`scripts/check-lords-parasol-v66.py 10 --builds v66,v67 --prefix PARASOLQUEUE --processes 2`
plays the same ten prepared shops on both builds, for 60 answers each:

| | v66 | v67 |
|---|---|---|
| games stopped by an error | 3 | 0 |
| merchant shown before everything was bought | 0 | 0 |

Two of v66's three stops were "Queue empty"; the third said only that the answer's delivery
was unknown. The prepared games are diagnostics: they are not training data and say nothing
about strength. No failed game was replayed.

## What it does not cover

Two threads can still run different steps at the same time, as before. The patch protects the
queue, not the game's own state. Other rare stops, such as "Incomplete current legal menu" and
`native_potion_merchant_target`, have other causes and are not addressed.
