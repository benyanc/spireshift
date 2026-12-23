# Game build v66: Lord's Parasol finishes before the player acts

## What went wrong

Seven of main-v28's games stopped in or just after a shop entered with the relic Lord's
Parasol, with errors such as "The observed merchant control is not current", "Rest options
are not the active interaction" or a fight's card choice replaced by the shop's.

The relic buys everything in the shop for free and then removes one card. The game starts
that as a task nobody awaits, and blocks the shop, the deck and the map until it is done.
The host did not know about it: once a reward the purchases offered was answered (Orrery's
cards, Cauldron's potions, a potion with a full belt), the rest continued on another thread
while the host already showed the merchant. The player could act, leave and even start a
fight in between.

A second defect showed up while checking: after the relic's own card removal the shop still
offered its paid removal, which the real shop marks as used.

## The fix

`backend-patches/headless-lords-parasol-v1/lords-parasol.patch`, over game build v65. The
host keeps the purchases' task, and shows nothing before it is done or asks for a choice of
its own (five seconds, then a loud error). Shop actions and travel are refused while it
runs. When the removal completes, the service is marked used, as the shop's screen does.
What is bought, in which order and with which choices is unchanged.

Build v66 compiles twice to the same bytes. The helper add-on is re-pinned in declaration v5
(`configs/entity-learning/headless-adapter-repinned-v5.json`); every v4 host rebuilds byte
for byte.

## Live check

`scripts/check-lords-parasol-v66.py` prepares shops from fresh saves (Lord's Parasol added,
and a third relic that offers rewards when bought) and plays the same save on both builds
for 60 answers. Eight shops each:

| | v65 | v66 |
|---|---|---|
| merchant shown before everything was bought | 8 | 0 |
| games stopped by an error | 7 | 0 |

v65 stopped with the same messages as main-v28's games. The prepared games are diagnostics:
they are not training data and say nothing about strength. No failed game was replayed.
