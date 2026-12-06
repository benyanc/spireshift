# main-v12: learning the choices outside fights

main-v11 improved fights (training floor about 22 to 26, Act 2 clears about 15 to 45 per
384 games), but its choices outside fights barely moved from main-v8 to main-v11: about
10 starter cards and 1.7 upgrades at each boss, about 12 removals per 700 offers, and
card picks in almost the same order. It took a card 95% of the time, rarely took block,
upgrade or exhaust cards (Body Slam 3%, True Grit 2%, Armaments 10%, Shrug It Off
27%), and its paired branches only played to the next boss, so a choice that pays off
later could not show its worth. TESTs were 28.76 (round 10) and 27.38 (round 20);
training floors were flat at about 26 from round 16. main-v11 was stopped during round
29 (its state is round 28).

main-v12 continues from main-v11's latest saved state and changes nine things, all in
`PLANS["main-v12"]`. Nothing chooses for the player: no card or choice rules.

## Changes

1. **Whole-game branches at more menus.** A paired branch replays a recorded game to a
   menu outside fights; the two sides draw different answers, then play on with shared
   draws. In main-v12 both sides play **to the end of the game** (`branch_horizon:
   "run"`), not to the end of the next boss fight, so each answer is judged by how the
   whole run went, without the value estimate. There are 56 pairs a round, not 32
   (`BRANCH_KINDS_V12`): card rewards 16, rest sites 8, shops 8, events 6, card picks
   for removal, upgrades and transforms 6, map 4, relic choices 4, reward claims 4.
   Only single-menu answers are credited, as before; a kind with too few menus in a
   round is recorded as a shortfall.
2. **More exploration outside fights.** Entropy weight 0.02 for choices outside fights
   (main-v11: 0.01). Fights keep 0.003. The fit report now gives the mean entropy of
   each level (`big_picture_mean_entropy`, `fight_mean_entropy`).
3. **Longer credit outside fights.** Lambda per choice outside fights 0.998 (main-v11:
   0.99), gamma unchanged at 0.999. With about 117 such choices in a game, the share of
   the ending's credit that reaches the first one rises from about 27% to about 70%.
   Fight credit is unchanged.
4. **Choice log (reports only).** Every training game and test game writes, to
   `artifacts/entity-learning/main-v12/choice-log/`, each menu outside fights of the
   logged kinds (card rewards, card picks, generated card choices, relic choices,
   events, rest sites, shops, reward claims, chests): act, floor, the answers offered,
   the cards shown and the answer given; and, at each boss, the deck and relics by
   name, HP and whether the boss was beaten; plus the game's ending and floor. Training
   rounds are `rNNNN.json.gz`; tests are `dev-ema-rNNNN.json.gz`. Nothing in the log
   is an input or a training target.
5. **Fixed learning-rate schedule.** Cosine from 1.5e-4 (round 1) to 3e-5 (round 61),
   then held. It is set in advance and never reacts to training floors or tests.

6. **The act map on every screen (encoder v3).** The game shows the map only on the
   map screen. The player now remembers what that screen last showed and where its own
   map choices took it (`entity_map.MapMemory`), and every other screen of the act gets
   one more read: outside fights, `map_memory` (its position, floors to the boss and
   every room it can still reach, each with its row, column, type and the reachable
   rooms it leads to); in fights, one `map_summary` item (floors to the boss, and for
   elites, rest sites, shops, treasure and unknown rooms whether one can still be
   reached and the nearest distance). Reachability follows the map's paths, or, while
   Winged Boots has charges left (its public counter), any later room. Only public
   facts are used. Measured on saved games: about 17 extra items per screen outside
   fights (at most 68; largest screen 307 of 384), one in fights, about 10% more
   inference and 20% more learning time.
   Encoder v3 also fixes an input-limit risk found while checking: each item keeps at
   most 96 facts, and the largest real items had 91 (enemies with many statuses, and
   actions whose target carried all its statuses). Extra facts would have been dropped
   silently, starting with the action's history and target role. v3 keeps an action
   target's own items (statuses, relics) on that target's own item, keeping only the
   count on the action, and puts verb, label, history and subject first. The largest
   real item is now 81 facts. main-v11's weights load unchanged.
7. **Paired tries at potion choices.** Two new pair kinds per round: drink now versus
   keep (8 pairs, at fight turns with a usable potion) and keep versus throw away
   (6 pairs, at menus outside fights offering Discard). One side draws from the
   player's own answers in the potion group, the other from the rest; both play to the
   end of the game. Each side's credit is its group's probability times (its result
   minus the critic's value of the menu), which is unbiased; potion pairs are scaled
   on their own (no shift).
8. **Normal exploration for Discard.** Outside fights the entropy bonus is 0.02 (item
   2), which also pushed up Discard (the player threw away 55% of its potions, 93% with
   a free slot). Discard answers now get the old 0.01 weight: the group's share of the
   entropy is weighted 0.01, the rest of the menu keeps 0.02.
9. **Full records for a few games.** Each round keeps the full game record of its
   first 4 training games and first 2 test games, whatever the ending, under the
   round's probe folder (records are otherwise deleted when a game ends normally).
   Reports only; not an input or a training target.

Everything else is main-v11's: 384 runs a round, 4,096-decision minibatches, separate
critic, own practice fights, game build v64 and add-on v3, Trial-safe replay identity.

## Cost

Branch games were about 7% of main-v11's game time (about 790 of 11,700 game-seconds
a round). Playing them to the end of the game at 56 pairs should take about 2,400
game-seconds, about 13% more game time a round: rounds of about 22 to 25 minutes
instead of about 22. The 14 potion pairs add about 600 more game-seconds, and the
map reads about 10% to inference and 20% to learning, so rounds of about 25 to 28
minutes. The choice log adds a few hundred kilobytes a round; the kept records a few
megabytes.

## Judging

Bar: main-v11's TESTs 28.76 (round 10) and 27.38 (round 20); training floor about 26.
Look first at the deck numbers in each round's `runs.deck` (starter cards and upgrades
at bosses, removals, skip rate, Smith rate by HP) and at the choice log, then at
TESTs. Because exploration is higher outside fights, training floors may dip at first;
TESTs use the greedy average weights.

## Check

`control-v12` (two rounds of 8 runs, round 2 plays own practice and whole-game
branches) must show: branch games ending as died or victory (not horizon), compared
pairs for the new menu kinds and both potion kinds, the choice-log files, per-level
entropy, the round-2 learning rate on the cosine, map reads in the kept records and the
kept record folders.

## Start

From the spireshift folder:

```bash
mkdir -p artifacts/entity-learning/main-v12
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v12 --processes 8 >> artifacts/entity-learning/main-v12/train.log 2>&1 &
```
