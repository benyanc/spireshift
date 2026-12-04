# Card numbers on pick-a-pack and combat pile cards

Applied over host v61 (build 60 plus the card-reward hand-off repair,
`artifacts/native-win-curriculum/card-reward-handoff-build-v61-t2`) to make game
build v62 for the entity player (main-v7). One source file changes,
`src/Sts2Headless/RunSimulator.cs`, in two places:

1. **Pick-a-pack (Scroll Boxes) screen.** Each pack card was built with
   `VisibleSelectionCard(card, false)`, which leaves out the card's number block
   (`stats`) and upgrade preview (`after_upgrade`). The original sts2-cli code did
   send numbers here; our transition-views patch (v46) moved the screen onto the
   shared helper with the switch off. It now passes `true`, as card rewards and the
   shop do. If reading a card's numbers throws, that card falls back to the plain
   view (the old output), so the screen can never crash because of this change.
2. **Draw, discard and exhaust piles.** `VisiblePile` computed each card's numbers
   and never wrote them out. It now writes `stats` with the numbers the card shows
   at that moment (current powers included), read the same way as hand cards
   (`PreviewValue` under the normal preview, lower-case names). A failure to read
   them leaves `stats` null; the existing preview cleanup still always runs.

Nothing else changes: no game rule, no choice, no other screen.
