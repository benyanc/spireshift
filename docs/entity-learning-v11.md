# main-v11: larger learning steps, a separate value network and two game fixes

main-v10 (docs/entity-learning-v10.md) held its test at about 27 floors (last three
tests 27.02) while its training floor slipped and policy entropy rose to about 0.49.
Two recent papers that play the same game well (arXiv 2611.12088 and 2611.31076)
learn with much larger minibatches, a value network kept apart from the policy and
less randomness inside fights than outside them. main-v11 takes those three changes
and fixes two game-side problems that stopped games. Nothing else changes: same
rewards, same credit, same practice fights and branches, same model shape.

## What changes (each a plan switch)

- **Minibatches of 4,096 decisions** (`ppo.minibatch_steps` 4096, was 256). A round of
  about 119,000 decisions now gives about 58 updates instead of about 930. Each update
  still learns its minibatch in pieces, so memory per piece is unchanged.
- **Learning rate 1.5e-4** (`ppo.learning_rate`, not inherited). main-v10 played at
  3.75e-5; 16x the batch takes the square root, 4x the rate. It stays held
  (`plateau_rounds` = `NEVER`).
- **Test-weights average 0.92 per update** (`ppo.ema_decay`, was 0.995): 0.995 over
  ~930 updates and 0.92 over ~58 cover about the same share of a round.
- **A separate value network** (`ppo.separate_critic`). The critic has the playing
  network's shape and starts as a copy of main-v10's network, with that network's
  optimizer moments. It learns the value and auxiliary terms with its own optimizer
  and gradient clip; the playing network learns only the policy and entropy terms.
  When a round is prepared, every step's value is the critic's, read on the step's
  recorded menu (the playing network's value outputs are no longer trained), and the
  practice and branch bootstraps use it too. Trainer state saves and resumes both.
- **Entropy 0.003 in fights** (`ppo.fight_entropy`), 0.01 for every other choice.
- **Game build v64** (`backend-patches/headless-reward-release-v1/`, declared in
  `configs/entity-learning/sts2-cli-reward-release-game-build-v64.json`) with
  **add-on v3** (`configs/entity-learning/headless-adapter-repinned-v3.json`): see
  below.
- **Trial-safe replay identity** (`entity_policy.effective_digest`): see below.

It continues from main-v10's latest saved state (`continue_from` round `latest`), with
384 runs a round and new training worlds (`SP1RESH1FTA8EP`).

## Fix 1: the Act 3 reward stop

18 games in main-v8 to main-v10, all in Act 3, stopped with "Tried to sync reward
for local player, but they are not currently viewing any reward set!". In each, a
fight in a "?" room was won, some rewards were claimed, the player chose "Skip
remaining rewards and continue", moved on the map, and the next floor showed the old
reward screen again. Choosing from it failed.

The host's reward selector waits for the next choice in a loop that ends once the
game marks the set finished. A map move wakes it once; when the room exit (which
skips unclaimed rewards) finishes the set after that wake, the loop is already
waiting again and the host keeps offering a closed set. Build v64 never counts a
finished set as waiting for a choice, wakes every waiting selection whose set is
finished before each observation and while it waits for a host operation, and keeps
a released operation from marking the next room's rewards as processed. No rule or
reward changes: the game had already skipped those rewards.

Check (`scripts/verify-reward-release-v1.py`, no model, no learning): each failed
game is replayed step by step from its recorded native actions. On build v63 the
replay of r0018-run-146 stops with the same error at the same step. On v64 all 18
replay every recorded step identically and then show the actual next room (a fight,
event, rest site or treasure) instead of the old reward screen.

## Fix 2: The Trial in replays

57 of main-v10's 59 practice-replay failures stopped at The Trial. The event numbers
its entrant from the game's clock-seeded cosmetic random source
(`Trial.CalculateVars` uses `Rng.Chaotic`, seeded with the current time), so a
replayed game shows another number than the recorded one, in the event text
("Entrant N") and in each option's `EntrantNumber`. The verdicts use the seeded
event random source, so the game itself is the same. The replay identity of a Trial
menu now masks that number; every other menu keeps exactly its old identity (the
hash of its packed bytes). The player still sees the number as before.

## Judging

Compare main-v11's three-test averages to main-v10's last three (27.02). Watch the
learning lines: approximate KL per epoch near or under 0.03 (a stop at the target
after epoch 1 every round means the rate is too high), the critic's explained
variance (big picture 0.4 or above) and entropy. A clear fall by round 20 stops the
run.

## Check

`control-v11` is control-v10 on the main-v11 settings, from main-v10's latest state:
two tiny rounds, checking the critic's start and save, the new batches and build v64
live.
