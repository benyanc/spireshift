# Privileged fight-lookahead diagnostic: result

The owner ran `scripts/run-lookahead-diagnostic-v1.sh` on November 27, 2026.
It finished all 32 games in about 28 minutes. Every frozen-state check passed
(game, runtime, SDK, archive, localization, all four full states with Adam),
and there were zero optimizer updates or labels. Each lookahead game was
independently re-verified from its recorded sampling schedule. It also
reproduced every chosen surviving fight exactly. The lookahead used privileged
future outcomes. It is not a policy-strength result and is outside the
128-CPU-second objective.

Design: before every fight, 8 exact replays of the run so far each played the
fight with the frozen round-64 raw-correction final under a different
sampling stream. The main game then followed the stream that survived with
the most HP. Worlds `SP1RESH1FTA8LKA101`–`108`, players 2 and 3, each also
played plainly. It used 816 probes, 5,241 probe-seconds and 1,278 native CPU
seconds.

| Arm (16 games each) | Wins | Act 1 clears | Mean final floor |
| --- | ---: | ---: | ---: |
| Plain frozen model | 0 | 0 | 11.7 |
| Best-of-8 fight lookahead | 0 | 1 | 14.0 |

| Searched fights | Fights | Any of 8 samples survives | Mean survival per sample |
| --- | ---: | ---: | ---: |
| Normal | 74 | 74 | 98% |
| Elite | 18 | 11 | 43% |
| Boss | 10 | 1 | 4% |

Lookahead fixed hallway HP loss (about +5.7 HP per fight when the base sample
also survived) and carried 10 of 16 runs to the Act 1 boss, against 5 plain.
Then no sample survived 9 of the 10 bosses, including Lagavulin Matriarch at
91 HP and Waterfall Giant at 80 HP. The one Act 1 clear (player 3, world 107,
Vantom, 3 of 8 samples) died at an Act 2 elite. The other six fatal fights
were Act 1 elites: Bygone Effigy, Phantasmal Gardener and Phrog Parasite.

## Reading

- Sampling more from the model's own action distribution does not reach boss
  wins. Its boss lines are almost never winning even from full HP, so
  whole-fight best-of-N is too weak a search operator to distill.
- This does not separate weak combat play from a deck the model built badly.
  Together with the [interface audit](native-decision-interface-audit-v1.md)
  (truthful displayed state, consistent menus), it points to policy quality in
  elite and boss fights, not to an interface defect.
- Next, test a finer-grained search: per-turn lookahead inside elite and boss
  fights, where each turn picks the best of N sampled turns by rollout to the
  fight's end. If that wins bosses from these decks, a search teacher exists
  for distillation. If it doesn't, deck building and strategy are the
  bottleneck.

Evidence: [native-lookahead-diagnostic-result-v1.json](evidence/native-lookahead-diagnostic-result-v1.json).
