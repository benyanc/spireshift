# Turn-by-turn elite/boss lookahead: result

The owner ran `scripts/run-turn-lookahead-diagnostic-v1.sh` on November 27–28,
2026 (16 games, about 86 minutes, 2,128 probes). The run ended cleanly:
- The report was written only after every frozen-state check passed (game,
  runtime, SDK, archive, localization, all four full states with Adam).
- No probe failed: no failed-probe directories remain, and no processes are
  left running.
- Every game was independently re-verified.
- The main games reached all 250 chosen-probe boundaries exactly.
- No optimizer updates or labels were produced.

This is a privileged diagnostic outside the whole-run objective, never a
policy-strength result.

Same worlds (`SP1RESH1FTA8LKA101`–`108`) and players (round-64 raw finals of
players 2 and 3) as the [whole-fight panel](native-lookahead-diagnostic-result-v1.md):

| 16 games each | Wins | Act 1 clears | Reached Act 1 boss | Mean final floor |
| --- | ---: | ---: | ---: | ---: |
| Plain model | 0 | 0 | 5 | 11.7 |
| Whole-fight best-of-8 | 0 | 1 | 10 | 14.0 |
| Turn best-of-8 in elite/boss fights | 0 | 1 | 9 | 14.8 |

| Fights survived, turn arm | Survived / entered |
| --- | ---: |
| Normal (whole-fight search) | 78 / 80 |
| Elite (turn search) | 11 / 16 |
| Boss (turn search) | 1 / 10 |

The one clear (player 2, world 104, Vantom) died to the Act 2 boss at 80 HP.
Turn search lost to Lagavulin Matriarch from 91/91 HP, to Waterfall Giant from
80/80 and to Vantom from 87/87. With 16 games per arm, 0 versus 1 clear is not
a measurable difference. No search arm improved elite or boss survival.

A design limitation: the turn search re-samples fresh streams each turn and
does not keep the previously chosen continuation as a candidate. In two
fatal fights (Vantom, Phrog Parasite) an earlier search had found a surviving
line that later turns did not keep. Keeping the incumbent would make the
search non-worsening. That alone is unlikely to change the boss picture,
where most searches found no surviving sample at all.

## The decks reaching the boss

At the nine turn-arm Act 1 boss entries:
- Decks still hold 8–10 starter Strikes/Defends/Bash plus Ascender's Bane.
- Seven of the nine have zero upgraded cards.
- Only two dropped any starter card (to 8 and 9).

The saved development games show why. In the 256 raw-correction development
games (128 worlds, both players) the model chose Rest at 410 of the 414 rest
sites that offered Smith (Smith once, Dig three times).
That includes 60 rests at 90% HP or more, with a mean probability of 0.993
on Rest. The only Smith chosen was at below 90% HP, and shop removal was never
bought.

## Assessment

- Local combat search over the model's own action distribution cannot beat
  Act 1 bosses with these decks. Whole-fight and turn-level best-of-8 both
  survive 1 of 10 bosses. More combat search alone is unlikely to be a
  useful distillation teacher.
- The decks are a demonstrated strategic weakness: no upgrades, no removal,
  resting at full HP. This is a learning bottleneck in noncombat decisions,
  not an interface defect. Rest, Smith and the upgrade preview are all
  offered and verified on both hosts. Resting at full HP has almost no effect,
  yet terminal-only credit has not taught the model to avoid it.
- What remains unknown is whether better decks make these bosses beatable
  with this combat play plus search. That is the next cheap discriminating
  test.

Evidence: [native-turn-lookahead-result-v1.json](evidence/native-turn-lookahead-result-v1.json).
