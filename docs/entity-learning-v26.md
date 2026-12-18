# main-v26: pair comparisons that share their luck and are scored like for like

## Why

An audit of main-v25's round 5 (231 pairs) found four problems with how pairs and scores
are measured:

- **Luck drifted apart.** After a branch's first answer, both sides drew from one shared
  random stream, keyed by a running count of draws. As soon as one side took an extra step
  (a Smith's card pick, a removal's confirmation, an extra potion discard), every later
  draw on that side used a different number than the other side's draw in the same
  situation. By the next map screen the luck was shifted in 16/16 campfire pairs, 11/12
  potion discard pairs, 20/22 skip/take pairs, 16/21 removal pairs,
  12/12 buy-or-leave pairs and 12/18 event pairs. On three-way pairs, sides still in step
  ended on the same floor 60% of the time against 49% for shifted sides, and their floor
  gaps were 3.7 against 5.5. The outcome correlation was 0.70 against 0.39: about twice the
  noise in each comparison.
- **Map comparisons were scored after different fights.** The two-point score's first half
  is taken at the menu after the next elite or boss fight. Two map routes often meet a
  different first elite, so 7 of 12 map pairs were scored on different floors.
- **Max HP gains could score nothing.** HP is scored as a share of max HP. A max HP gain
  usually raises current HP by the same amount, so the share rises, but at full HP (53 of
  527 gains in round 5) the share is unchanged and the gain scored zero.
- **Save-start failures filled the disk.** 41 of 638 save starts in round 5 fell back to a
  full replay; 96% of all fallbacks are the Crystal Sphere event, whose loaded save fails
  at its options (a native NullReferenceException). Each failure kept its game logs
  (about 4 MB), never read again.

## Change

Everything is declared in `PLANS["main-v26"]`: main-v25 with

1. **Situated draws** (`situated_draws`). After a branch side's first answer, each draw is
   keyed by its situation: act, floor, menu kind, the combat round in a fight, and how
   many draws the side already made in that situation on this floor
   (`entity_policy.situation`, `Chooser.situated`). The two sides use the same random
   number again from the next floor or fight turn, whatever extra steps one of them took.
   Each step records its situation (`facts["draw"]`). Training runs and tests keep their
   running-count draws; the policy and every probability are unchanged, only which
   uniform number a draw uses.
2. **Map pairs are scored after the next boss** (`map_mark_boss`): both routes are scored
   after the same fight. Other two-point pairs keep the next elite or boss.
3. **Max HP is paid** (`ppo.max_hp_reward` = 0.1 / 80 = 0.00125 per point: one max HP is
   worth one HP at 80 max HP), added to the HP share's change at every step where max HP
   changes. The reward id gains `+max-hp-0.00125`.
4. **Crystal Sphere rooms start in full** (`entity_save_start.UNSAFE_SAVE_EVENTS`): a side
   game whose room is that event replays from the start instead of from a save, so it
   does not fail first. Each round deletes earlier rounds' save-failure game logs, keeping
   each failure.json (`tidy_save_failures`).

The pair report gains `luck`: for each pair menu, the share of side 0's draws after its
first answer that side 1 drew with the same number. "By situation" is what the situated
draws share; "by count" is what the main-v25 running count would have shared (the same
situation at the same position). Continues from main-v25's latest saved state; new training
worlds (prefix SP1RESH1FTA8FH); the same 256 fixed tests.

## Checks

`control-v26` plays two tiny rounds from main-v25's latest state. Besides every earlier
control check, it must record situated draws, and those must share at least half of each
pair's luck and more than the running count would have. Unit tests in
`tests/test_entity_v26.py` cover situated keys lining up after an extra step, per-situation
counts, independent trial copies, unchanged training-run draws, the luck report, the max-HP
reward, the Crystal Sphere skip and the log tidying.

After a few main-v26 rounds, compare the pairs' outcome correlation (in-step sides were
0.70, shifted sides 0.39 in main-v25 round 5) to measure the noise reduction directly.

## Starting

```bash
STOP_V25=1 nohup caffeinate -i scripts/start-entity-v26.sh >> artifacts/entity-learning/start-v26.log 2>&1 &
```

It asks main-v25 to stop after the round now playing, waits, runs control-v26 and its
check, then starts main-v26. If the control fails, main-v25 resumes.
