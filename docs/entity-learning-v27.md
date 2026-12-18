# main-v27: per-level update limits, honest skip and campfire pairs, and a shadow critic

## Why

An assessment of main-v26 (2026-12-18) found:

- **The update stopped after one pass.** The early stop compares the policy's change
  (approximate KL) with `target_kl` 0.03. Since main-v24 the pair steps count with their
  weight (38-64) in that measure, so it tripped after the first of two passes in 12 of 14
  v26 rounds. Fight play, which makes up most steps, then moved about half as far as in
  v21-v23 (fight KL about 0.006 against 0.010). main-v26 now runs with `target_kl` 0.2
  (live, from round 20), but one limit for both levels is still blunt.
- **Skip sides took the card anyway.** On a skip/take pair the skip side often went back
  to the reward list, reopened the card reward and took a card, so both sides played the
  same game (15-20 of 24 skip pairs per round were exact ties once luck was shared).
- **About 5% of campfire "Smith" sides were not Smith.** The other side of a Rest pair
  could be any campfire answer (Dig, Train, Kindle, discarding a potion and then
  resting), and it was scored at the next elite or boss, which two routes may meet on
  different floors.
- **The critic is weak outside fights.** Its credit agrees with pair winners at a
  correlation of about 0.06-0.11, and in about half of recent rounds its own phase keeps
  the old weights because the held-back error never improves (v26: 10 of 19 rounds). Most
  choices outside fights get their credit from it, not from pairs.

## Change

Everything is declared in `PLANS["main-v27"]`: main-v26 with

1. **Separate update limits per level** (`ppo.kl_measure` "levels"). After each pass
   the change is measured without weights, separately for fight steps and for steps
   outside fights. The update stops when fights pass `target_kl` (0.03) or the big
   picture passes `big_picture_target_kl` (0.1). The fit report gains `level_kls_by_pass`
   and `stop_kls`. Both limits are live settings; "weighted" brings back the old measure.
2. **Skip means skip** (`no_reclaim`). After a skip side's skip, it can no longer claim a
   card reward again: the card claim is withheld from the reward list until the side
   leaves it. The tally counts reopened, retaken and re-skipped rewards
   (`card_reward_reopened`), and choice rates gain `real_skips`. The pair report shows
   how many claims were withheld (`no_reclaim`).
3. **Campfire pairs are Rest against Smith** (`smith_only`). The other side of a Rest
   pair is drawn only among Smith answers, with its weight renormalised to
   P(Rest) / (P(Rest) + P(Smith)) so the baseline still cancels; the credit baseline is
   the two answers' weighted mean. Campfire pairs are scored after the next boss, like map
   pairs, so both sides are scored after the same fight (`campfire_mark_boss`).
4. **A shadow critic** (`shadow_critic`, `entity_shadow.py`). A second value network
   learns beside the critic, only on steps outside fights, with the same held-back check.
   - It starts from a pretraining pass (`python -m spireshift.entity_shadow pretrain`):
     main-v26's latest critic, trained on up to 100,000 human-run examples (v2, built by
     `entity_human --v2`, three per run) that teach its value and side predictions, then
     on main-v26's own recent choices.
   - It also predicts, at each choice outside fights, whether the run wins its next elite
     or boss fight and the HP share left after it (two new side outputs, also on human
     examples).
   - Its otherwise unused answer scores become a **which-is-better head**, trained on the
     last 16 rounds of pair results (the score gap of a pair's two answers against their
     result gap; only that layer learns). Each round it is first checked on the new pairs.
   - Live `credit_critic` ("main" or "shadow") picks which critic gives credit outside
     fights; live `pair_head_mix` (0-1) mixes the head into the credit of ordinary choices
     outside fights. Both start at the old behaviour ("main", 0), so until they are
     switched nothing the shadow says changes what the player learns.
5. **Scorecards every round** (reports only). The credit check scores the shadow's credit
   beside the critic's against the next round's pair winners; the head reports its winner
   agreement and correlation on unseen pairs; `hp_check` reads both critics' values at 256
   menus outside fights with HP raised by a tenth of max HP (more HP should be worth
   more). The console prints one `shadow` line per round.

Live settings added to `tuning.json`: `kl_measure`, `big_picture_target_kl`,
`credit_critic`, `pair_head_mix`, `shadow_epochs` (0 switches the shadow phase off) and
`shadow_patience`. Continues from main-v26's latest saved state; new training worlds
(prefix SP1RESH1FTA8FJ); the same 256 fixed tests.

## When to switch the shadow in

After the round 10 test and again after round 20: if the shadow's pair correlation is
clearly above the critic's over those rounds and its HP check is at least as sensible,
set `credit_critic` to "shadow". If the head's winner agreement on unseen pairs stays
clearly above half, try `pair_head_mix` 0.25. Each switch is made right after a test so
the next test measures it.

## Checks

`control-v27` plays two tiny rounds from main-v26's latest state. Besides every earlier
control check, each round must measure its update per level, run the shadow phase on
held-back games, check the head and both critics' HP reading, have the shadow read
choices and have the v27 settings live; the credit check must score the shadow, the head
must learn from pairs, skip sides must report withheld rewards and a Rest-or-Smith pair
must be compared (`v27_problems`). Unit tests in `tests/test_entity_v27.py` cover the
plans and settings, the per-level stop, next elite/boss targets (games and human runs),
the skip chooser and tally, the Smith-only chooser and its credit, the campfire mark, the
shadow's credit and switch, the head mix, the head's maths and training (the trunk is
unchanged), the HP check and the console line.

## Starting

```bash
STOP_V26=1 nohup caffeinate -i scripts/start-entity-v27.sh >> artifacts/entity-learning/start-v27.log 2>&1 &
```

It asks main-v26 to stop after the round now playing and waits. It then builds the human
v2 examples (about 40 minutes, once) and pretrains the shadow critic; if either fails,
the shadow starts from the critic's weights instead. Then it runs control-v27 and its
check, and starts main-v27. If the control fails, main-v26 resumes.

## Control check: Crystal Sphere fallbacks (added after the first control-v27)

The first control-v27 passed every v27 check but failed the save-start check: 22 of 74
side games started from saves fell back to a full replay, all at EVENT.CRYSTAL_SPHERE. A
game loaded from any earlier save fails at that event's options when it later reaches it
(main-v26 only skipped starts in that room), and the tiny control's few worlds met it
often (main-v26 rounds: about 5% of starts). Such a game replays in full, the same game it
would have been. The control check now counts these apart
(`entity_save_start.unsafe_fallbacks`, from each fallback's failure.json); any other
fallbacks must still stay under a quarter of save starts.
