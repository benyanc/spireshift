# Card-reward hand-off repair (host build v61)

Applies to support build 60's `src/Sts2Headless/RunSimulator.cs` (the MIT
`wuhao21/sts2-cli` host with our patches). The game assembly (`sts2.dll`) is not
touched.

The host's `HeadlessCardSelector.GetSelectedCardReward` blocks the game thread on a
wait handle and clears its pending card reward only after that thread wakes. Build 60
answered a card reward (`select_card_reward`, `skip_card_reward`,
`select_card_reward_alternative`) by signalling the handle, sleeping a fixed 50 ms
and reading the screen. When the game thread had not woken within 50 ms (a busy
Mac), the host read the old reward back as current and returned the same screen;
the first answer still landed, and the player's next answer failed with
"No native card reward selection is pending" or "No exact reward alternative is
pending".

- `card-reward-handoff.patch` (production): each of the three answers notes the
  pending reward's wait handle before signalling it and then waits, up to five
  seconds, until that exact pending reward is gone, instead of the fixed nap. A
  newer reward installed afterwards is a new decision. Nothing else changes.
- `slow-game-thread-test.patch` (test only): the game thread sleeps 250 ms after
  being signalled, as on a busy machine. Built only into the
  `card-reward-handoff-test-*` workspaces, whose reports say
  `training_allowed: false`; `entity_host` refuses them outside the hand-off check.

Build: `src/spireshift/entity_host_build.py` (two independent builds must agree;
pinned SDK, compiler bytes, Godot stub and game assembly checked). Evidence and the
check: `docs/entity-card-reward-handoff-v61.md`.
