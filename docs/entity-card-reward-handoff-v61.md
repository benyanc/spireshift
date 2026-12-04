# Card-reward hand-off: cause, impact and host v61 (2026-12-03)

## Symptom

main-v6 games stop at a card reward with `Native select_card_reward: No native card
reward selection is pending` (or, after Skip, `select_card_reward_alternative: No
exact reward alternative is pending`). Round 160's development panel lost 9 of 128
games this way (earlier panels 0-1); training rounds lose 0-2 of 384 normally and
9-13 in the busiest rounds (141, 155, 157, 161).

## Cause

All 190 card-reward failures saved under `artifacts/entity-learning/main-v6/probes/`
(128 pick, 62 skip; development and training) follow one pattern in the worker's
private transcript:

1. The player answers a card reward (pick or Skip).
2. The host replies with the same card-reward screen (185 byte-identical, 5 identical
   apart from player fields).
3. The player answers again; the host errors, because nothing is pending.

In build 60's `RunSimulator.cs`, `GetSelectedCardReward` runs on the game thread,
blocks on a `ManualResetEventSlim` and clears `PendingRewardCards` / `_rewardWait`
only after it wakes. `DoSelectCardReward`, `DoSkipCardReward` (upstream sts2-cli code)
and `DoSelectCardRewardAlternative` (our patch, same pattern) signal the handle,
`Thread.Sleep(50)`, then pump and read the screen. `AdvancePendingHostOperation` and
`WaitForActionExecutor` return early while `HasPendingReward` is true, so nothing
else waits for the hand-off. On a loaded Mac the game thread wakes after 50 ms: the
host reads the old reward as current, the first answer then lands, and the next
answer fails. Load explains the rise (round 160's panel ran with swap at 21-23 GB;
round 161 was the slowest round so far). The other card selection path
(`ResolvePending`) clears its state synchronously and is not affected; these are the
only fixed-nap hand-offs in the file.

## Impact

- Development panels leave failed games out of `mean_floor` and the clear counts.
  r160's 28.41 / 85 / 20 is over 119 games. The 9 missing worlds were above average
  in earlier panels (r150: 31.1 against 26.6 overall), so leaving them out does not
  flatter r160. On the same 119 worlds, r160 beats r150 by +2.2 floors (se 1.1) and
  85 against 78 Act 1 clears.
- Training drops failed games whole. The failure does not depend on the choice:
  91% of the card-reward answers that triggered it were picks, the same as the pick
  rate over all card-reward answers in those games. Games with more card rewards are
  slightly more exposed (about 0.5% of games on average). Rounds over 5% failures stop
  and are retried on new worlds. Net effect: lost games and time, no meaningful bias.

## Repair (host v61)

`backend-patches/card-reward-handoff-v1/card-reward-handoff.patch`: each answer notes
the pending reward's wait handle (`PendingRewardToken`) before signalling and then
waits, up to five seconds, until that exact pending reward is gone, instead of
sleeping 50 ms. Game rules, the player's choices and `sts2.dll` are unchanged.
`src/spireshift/entity_host_build.py` builds it over build 60 (two independent builds
must agree; pinned SDK, compiler, Godot stub and game assembly). `entity_host` swaps
build 60 for v61 in memory, per game process, only for plans that declare
`configs/entity-learning/sts2-cli-card-reward-handoff-v61.json` (main-v7). main-v6 and
all earlier plans keep build 60.

## Check

`uv run python -m spireshift.entity_training handoff main-v7 --checkpoint <weights>
--games N` plays the same N diagnostic worlds (trace worlds 201+) greedily on build 60,
v61, and two test-only builds whose game thread wakes 250 ms late
(`slow-game-thread-test.patch`). Expected: build 60 slow fails at a card reward with
the old error; v61 slow and v61 fail nothing; v61 plays every world exactly as
build 60 (same answers, probabilities and facts) and v61 slow exactly as v61. Like
the `screens` check it refuses while other games run, so it runs once main-v6 stops.

## Build (2026-12-03, Mac)

| variant | report | report_id | Sts2Headless.dll sha256 |
|---|---|---|---|
| production v61 | `artifacts/native-win-curriculum/card-reward-handoff-build-v61-t2/report.json` | `sha256:5e00257a…a406` | `52ce0051…14f9` |
| test v60 slow | `artifacts/native-win-curriculum/card-reward-handoff-test-v60-slow/report.json` | `sha256:f4ea4a32…44a0` | `5ee709b7…9456` |
| test v61 slow | `artifacts/native-win-curriculum/card-reward-handoff-test-v61-slow/report.json` | `sha256:624f0f52…0576` | `cea7e2f1…7dd` |

Both independent builds of each variant agree (sha256 and MVID); `sts2.dll`
(`9cb4f1ad…`) and the Godot stub (`02111b7c…`) are build 60's; build 60's candidate is
unchanged. The first production attempt (`card-reward-handoff-build-v61`, kept) stopped
before compiling: `git apply` inside the ignored artifacts tree found the outer
repository and skipped the patch while exiting 0, and the build's changed-file check
refused it. The script now stops git discovery at the workspace and keeps stopped
attempts, building the next one in a `-tN` folder.

Check results: pending (runs once main-v6 stops).
