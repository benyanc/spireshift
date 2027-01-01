# A save can be loaded in a program that already played a game

Applied after `headless-damage-preview-v1`, over host v61, to make game build v69 for the
entity player (main-v32). Two source files change, `src/Sts2Headless/Program.cs` and
`src/Sts2Headless/RunSimulator.cs`.

**Loading after another game.** `reset_run` ends the running game and starts a new one in the
same program. `load_save` had no such option, so every game that starts from a save needed a
program of its own. It now takes an optional `"reset": true`: the running game is ended and a
new simulator made with the same two statements `reset_run` uses, the benchmark progress is
installed afresh as every benchmark start does, and the save is then loaded as before.
Without it the command does what it did.

The fresh progress matters: the game's progress counts visits to the Ancients and wins across
runs, and their options and the Architect's dialogue read those counts. The first replay
check found games that differed because of it.

**A choice is announced once it can be answered.** The selector for card choices published its
pending choice, wrote a log line, and then returned the choice's task by reading the same
field again. A fast answer in between cleared the field and the game failed. The task is now
kept in a local variable and published last, for card choices and for pack choices.

No rule, choice, order or random draw changes (`docs/entity-learning-v32.md`, "Checks").
