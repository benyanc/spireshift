# Decision-interface audit (saved-only)

The owner approved this bounded audit on November 27, 2026. Its question: are
there silent defects in what the model sees or may choose that fail-closed
execution and native/official pairing cannot catch? It launched no game, made
no optimizer update and changed no recipe, state file or historical evidence.

`scripts/audit-decision-interface-v1.py` streams the 879 sealed journals of the
normalization continuation (149,959 delivered decisions, including all 768 fresh
development games). It encodes sampled combat frames with the exact round-64
normalized player-2 final. The run took 373 s wall and 350 s CPU. Unsealed and
failed cells are excluded and remain preserved.

## Results

| Check | Result |
| --- | --- |
| Exporter-declared missing HUD fields | none in any frame |
| Hand `can_play` vs offered plays (88,340 combat frames) | 0 differences |
| Numeric intent label vs damage | 0 differences |
| Displayed attacks minus block vs HP actually lost (19,058 end-turns) | exact on 91.4%; 9 turns off by 10+ HP |
| Numeric values ≥ 100,000 | Waterfall Giant HP/max HP 999,999,999 during Steam Eruption; "any number" `max_select` 999,999,999 |
| Single-option decisions | 24.4% (shop inventory 77%, map 39%, events 35%, combat 22%) |
| Where development runs end | 737 of 768 in Act 1: last combat elite 312, normal 243, boss 213 |

The large HP-loss surprises inspected have visible causes the simple rule ignores:
Wriggler's Infection status cards deal 3 damage each at end of turn, and Steam
Eruption deals delayed damage while the intent shows Stun. Weak, Vulnerable and
potions explain smaller gaps. These checks found no new menu, delivery or
effect inconsistency. They compare the headless host with itself, so they do
not establish official parity.

### What the actor input carries

Held-out (every fifth game) ridge decodability from the exact final actor row
of the End turn candidate, 12,041 frames across 128 games:

| Fact | R² |
| --- | ---: |
| Player HP | 0.94 |
| Energy | 0.92 |
| Player block | 0.84 |
| Enemy HP (sum, sentinels excluded) | 0.65 |
| Round | 0.65 |
| Incoming announced attack damage | 0.63 |

A separate probe of the base 512-slot hash found 86% of combat tokens and 97%
of map and shop-inventory tokens sharing a slot with another token. Delayed or
indirect damage (Steam Eruption, Infection) exists only as status or card text.
Linear decodability is a proxy; a nonlinear actor may recover more.

## Assessment

- **Framework defects:** none new in the checked families. Whether the official
  host also exports the 999,999,999 values is not verified here.
- **Learning hypothesis (#143):** incoming and delayed damage, which drive block
  and End turn decisions in Act 1 elite and boss fights, are carried less clearly
  than the player's own resources. A named threat summary would need its own
  training test on copies and owner approval.
- **Coverage:** most runs end in Act 1 elite or boss fights. A quick search of
  saved evidence found no native/official paired check of those encounters; the
  natural ending pairs stopped on floors 7–9. Act 2–3 parity is lower priority.
- **Reference player:** the best hand-written native teachers cleared Act 1 on
  about one world in eight and the learned policies about 4%. No player has yet
  shown routine A8 Act 1 clears through this interface.

## Proposed next steps (not started)

1. Owner-run paired native/official checks from saved Act 1 elite and boss
   positions, starting with the encounters that end the most runs.
2. A privileged fixed-budget lookahead Act 1 control on fresh worlds, diagnostic
   only and supplying no labels, to test whether winning lines are reachable.
3. Depending on 2, a threat-summary input inside the planned search-distillation
   comparison.

Evidence: [native-decision-interface-audit-v1.json](evidence/native-decision-interface-audit-v1.json).
