# Event numbers and offered relic ids on event options

Applied after `headless-card-numbers-v1/card-numbers.patch`, over host v61 (build 60
plus the card-reward hand-off repair), to make game build v63 for the entity player
(main-v8). One source file changes, `src/Sts2Headless/RunSimulator.cs`, in one place,
the event screen (`EventChoiceState`):

1. **Event numbers.** Each option's `vars` was always null, so the numbers written
   into an option's text (gold paid, HP lost, cards removed and so on) reached the
   player only inside the sentence. Each option now carries the current event's
   number table (`DynamicVars`, name to whole-number base value), the same table the
   option texts are filled from. If reading it throws, `vars` stays null (the old
   output); an empty table is also sent as null, as before.
2. **Offered relic id.** Options that give a relic carried its name and description
   but not its id, so the player could not link it to the relics it already knows.
   They now carry `relic_id` (the relic's id entry, as the relic export uses), null
   when the option offers no relic.

Nothing else changes: no game rule, no choice, no other screen. The projection
(v5) passes both on: `variables` and `relic_definition_id` on event options.
