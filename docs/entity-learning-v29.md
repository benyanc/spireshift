# main-v29: main-v28 continued, with its review's findings repaired

main-v29 continues main-v28 from its latest finished round. It teaches nothing new: each
change repairs something the review of 2026-12-22 found. Everything is declared in
`PLANS["main-v29"]`.

1. **Paused runs are safe** (`entity_retire`). Starting a run used to clear the saved state
   of any run idle for twelve hours, paused or not. Now a run is cleared only when it played
   all its rounds, was retired by name (`replaces` in a plan, or
   `run-entity-learning-v1.sh retire <run> --reason "..."`), or cannot be resumed anyway.
   main-v29 retires main-v27. A run another one still starts from is always kept.
2. **A stop between the two saves loses nothing.** A round's record is written beside the
   trainer's state first (`progress-next.json`), and a resume settles which one counts.
3. **The critic's optimizer goes back with its weights.** The critic keeps its best weights
   on held-back games; its optimizer used to keep the momentum of the updates that were
   thrown away.
4. **Choices a fight asks for before its first turn belong to the fight** (`fight_rule`
   `combat_owner_v1`, `entity_fight`): Toolbox, Gambling Chip and the like. 126 choices in 17
   of round 11's 384 games were credited across the whole run instead.
5. **Unfinished pairs do not teach** (`finished_pairs_only`). A pair whose side did not finish
   its upgrade, removal or pick, or recorded nothing about it, is left out and counted
   (`unfinished_dropped`). A card that was only selected no longer counts as finished, and a
   potion used on the card menu no longer ends the count.
6. **Alarms see past forced draws.** Training games open 5% of the shop's removals whatever
   the policy wants, which hid that it wanted 0.1%. Rates now read the policy's own wish
   (`policy_shares`), and anything it almost never does (under 1% of at least 100 menus)
   raises an alarm by itself, from the first round. An alarm is printed when it is new and
   every tenth round; every round's record keeps it.
7. **Game build v66** (`docs/game-build-v66-lords-parasol.md`).
8. **Files.** Game logs of rounds older than six are dropped (`keep_probe_rounds`); a failed
   game's reason stays. The finished control's bulky files go when main-v29 starts.

## Checks

`control-v29` plays two tiny rounds from the same start. Besides every earlier check, each
round must record the policy's own rates, and no pair side may lack its follow-through record
(`v29_problems`). `tests/test_entity_v29.py` and `tests/test_entity_retire.py` cover the rest.

## Starting

```bash
nohup caffeinate -i scripts/start-entity-v29.sh >> artifacts/entity-learning/start-v29.log 2>&1 &
```
