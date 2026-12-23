# Lord's Parasol finishes its purchases before the player acts

Applied after `headless-card-numbers-v1`, `headless-event-facts-v1`,
`headless-reward-release-v1` and `headless-combat-start-v1`, over host v61, to make game
build v66 for the entity player (main-v29). One source file changes,
`src/Sts2Headless/RunSimulator.cs`.

**The defect.** On entering a shop, the relic Lord's Parasol buys everything in it for
free and then removes one card. The game starts that as a task nobody awaits, and blocks
the shop, the deck and the map on screen until it is done. The host did not know about the
task. Once a reward the purchases had offered was answered (a relic's cards, a potion with
a full belt), the rest went on in another thread while the host already offered the shop or
the map. The player could buy, leave or start the next fight in between. Seven of
main-v28's games stopped that way: the merchant control was no longer current, a rest site
had no options, or the relic's card removal replaced a fight's own card choice.

**The change.** The host keeps the purchases' task. Before it shows anything it waits until
the task is done or asks for a choice of its own, which is shown as before (five seconds,
then a loud error). Buying, opening, closing or leaving the shop and travelling are refused
while it runs. When the relic's card removal completes, the shop's removal service is
marked used, as the shop's screen does on the same event.

No game rule changes: what is bought, in which order and with which choices is the game's
own code.
