# Game build v65: fights are waited for until they start

## What went wrong

When the player moved on the map into a fight, the host sometimes looked at the room
before its fight had started. It saw no combat in progress, took the fight for a
finished one, and offered the fight's rewards. The combat then started underneath the
reward screen.

* With a combat-only potion held, that potion turned usable on the reward screen and
  the projection stopped the game: "Incomplete public state:
  native_noncombat_potion_enablement". That is 15 of main-v13's failed games.
* The same entry also gave "Combat rewards are not ready" on proceed (3 games) and map
  errors.
* Without a potion held, the reward screen could still be shown while the fight started
  underneath it.

Every case logs `Post-combat: RoomType=..., IsPreFinished=False` right after
`Moving to map coord`. In main-v13's kept logs, all 4,177 real ends of a won combat
show `IsPreFinished=True`. The other `False` lines are deaths, and one event fight
(Battleworn Dummy) whose combat was already seen running.

## The fix

`backend-patches/headless-combat-start-v1/combat-start.patch`, over game build v64.
A room's combat counts as ended only when:

* the player died, or
* native combat is not in progress, and the room's combat was either marked finished
  by the game (`IsPreFinished`) or seen in progress by the host.

A room whose combat has neither started nor finished goes to the host's existing wait
for the next real player decision. That wait lasts five seconds and then fails loudly,
never silently.

Game build v65 compiles twice to the same bytes. The helper add-on is re-pinned to it in
declaration v4 (`configs/entity-learning/headless-adapter-repinned-v4.json`). Every
host already in v3 rebuilds byte for byte in v4. The game's own DLL and the Godot
support DLL are unchanged.

## Live check

`scripts/check-combat-start-v65.py` replays main-v13 games on v64 and on v65, with the
weights and random stream each was played with. It scans every transcript for map moves
into fight rooms and what the host answered. Results are in
`artifacts/entity-learning/check-v65/replays/report.json`, plus three more test worlds
in `artifacts/entity-learning/check-v65/report.json`.

* **r0033-run-239 and r0033-run-299** (a potion error and "Combat rewards are not
  ready" in main-v13) do not hit the race again on either build. Both play to a normal
  death on v64 and v65, with the same floors and fight counts. The race depends on
  timing, so it cannot be replayed on demand.
* **Round 20 test game 1** reaches its Act 3 floor 2 fight with Fur Coat (enemies at 1 HP)
  and Festive Popper (9 damage to all at combat start). The fight really ends before the
  first turn. Both builds offer its rewards, as the game does. So v65 keeps offering the
  rewards of a fight that really ended at once.
* Three more test worlds play to a normal death on v65, with no fight entered as
  rewards.

The fix itself rests on the saved logs: the defect and only the defect has
`IsPreFinished=False` without the combat having been seen. Its live effect shows in
main-v14's failure counts. main-v13 lost about 1 game a round to the race (potion
enablement, "Combat rewards are not ready", map queue errors). A fight that never starts
within five seconds now fails loudly instead.

The paired comparison of main-v14's first test with main-v13's round 30 test spans the
build change, which can change only a game that met the race.
