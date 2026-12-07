# A fight is waited for until it starts

Applied after `headless-card-numbers-v1`, `headless-event-facts-v1` and
`headless-reward-release-v1`, over host v61, to make game build v65 for the entity
player (main-v14). One source file changes, `src/Sts2Headless/RunSimulator.cs`.

**The defect.** After a map move into a fight room, the host's combat-room check ran
`DetectPostCombatState` whenever native combat was not in progress. Sometimes the map
vote returns before the room's combat has started. The host then took the fight for a
finished one and generated and offered its rewards (log: `Post-combat: RoomType=Monster,
IsPreFinished=False` right after `Moving to map coord`). The combat then started under
the reward screen. With a combat-only potion held, the potion became usable on the
reward screen and the projection stopped the game ("Incomplete public state:
native_noncombat_potion_enablement"); otherwise the fight could be skipped with its
rewards taken.

**The change.** A room's combat counts as ended only when the player died, or when
native combat is not in progress and the room's combat either was marked finished by
the game (`IsPreFinished`, set when a combat is won) or was seen in progress by this
host. A room whose combat has neither started nor finished goes to the existing wait
for the next real player decision (five seconds, then a loud error). The seen room is
cleared at each map move and at run cleanup.

No game rule, reward or choice changes.
