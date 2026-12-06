# Finished reward sets are released, never shown again

Applied after `headless-card-numbers-v1/card-numbers.patch` and
`headless-event-facts-v1/event-facts.patch`, over host v61, to make game build v64 for
the entity player (main-v11). One source file changes, `src/Sts2Headless/RunSimulator.cs`.

**The crash.** 19 games in main-v8 to main-v10 (18 in Act 3) stopped with
"Tried to sync reward for local player, but they are not currently viewing any reward
set!". Each one: a fight inside a "?" room event (mostly Battleworn Dummy), some
rewards claimed, "Skip remaining rewards and continue", a map move, and then the old
reward screen shown again on the next floor. Choosing from it failed.

The host's reward selector waits for the player's next reward choice in a loop that
ends when the game's reward synchronizer marks the set finished. A map move wakes
the loop once. When the room exit (which skips unclaimed rewards) finishes the set
after that wake, the loop is already waiting again, so the host keeps offering a set
the game has closed.

**The change.**

1. A set the game's synchronizer has finished never counts as awaiting a choice, and
   the host refuses to pick or skip in it.
2. After a map move, and before every observation, every waiting selection whose set
   is finished is woken so its loop ends (`ReleaseCompleted`).
3. A combat reward operation released after the player left its room no longer marks
   the next room's rewards as processed (a map-move counter).

No game rule, reward or choice changes: the game had already skipped those rewards.
