# main-v36: main-v35 with card rewards taught by the forecast for every offered card

After 50 rounds of themed games the player's card picks still ignore the deck. Put matching cards
behind a saved card reward instead of unrelated ones and the odds of the matching card do not move
(-0.06 ± 0.08 points out of 11.7), and the favourite stays the same 99.6 times in 100. The critic's
forecast has begun to see matches: in real games of rounds 39 to 50 a matching pair was worth
1.21 ± 0.85 floors, and 0.91 ± 0.40 in the forecast.

The player cannot learn this from its own games fast enough. A game tries one answer per reward,
and the luck of the rest of the run hides the little that one card added. The critic can be asked
about every offered card instead, with everything else equal.

Whether it is right enough to teach was checked on 12,113 card rewards the critic had not learned
from. The slope of the real result on the forecast's gap (1: right, 0: worthless) was 1.20 ± 0.54
in Act 1, 0.51 ± 0.76 in Act 2 and -0.61 ± 0.67 in Act 3. So it teaches in Acts 1 and 2 only.

## The change

All live in `tuning.json`; `score_weight` 0 gives main-v35 back. The themed games stay as they are.

1. **Every answer is forecast.** After a card reward the next map screen shows the deck with the
   chosen card. That screen is asked again with each other offered card in its place, and with none
   for Skip (`entity_scores`). Nothing else on it changes. Rewards left and opened again count at
   their last answer; rewards with a fight before the next map screen, or with a card no deck has
   shown yet, are left out. Cards' texts are kept in the run's `card-texts.json`.
2. **The odds are pulled toward the better forecasts.** An answer forecast `score_temperature`
   (0.05) above the player's own average is to become e times likelier against the rest, and no
   answer is asked to move more than that in one round. The pull is a term of its own beside the
   usual credit, which stays, with weight `score_weight` (10) against an ordinary choice.
3. **Acts 1 and 2 only** (`score_last_act` 2). Act 3 learns as in main-v35.

This happens in training only. The critic is read before it learns from the round, no forecast is
read while a game is played, and the player gives every answer itself.

The weight was tried on saved games, one small update of 22 steps, read on 291 rewards of games
the update did not see. The best the player could gain by always answering as the forecast would
was 0.0095 per reward. Weight 0 gained 0.00003 ± 0.00006, 10 gained 0.00028 ± 0.00008, 30 gained
0.00031 ± 0.00010 and 100 gained 0.00040 ± 0.00020 with twice the disturbance.

Each round records how many rewards were scored (`credit.scores`), how often the player's favourite
was the forecast's and how much forecast its answers gave up (`fit.direct.scores_before`).

## Start

main-v36 continues from main-v35's latest finished round, after its round 60 test.

## What it is judged against

Tests on the same 256 fixed games: main-v35's rounds 10 to 60 and main-v34's.

- `forecast_given_up` should fall over the first ten rounds. If it does not, the pull is too weak.
- Every ten rounds the deck behind saved card rewards is swapped again: the odds of a matching card
  should rise with the deck.
- A higher forecast is not a win. If the forecast's favourites are taken more often and tests do not
  improve by rounds 20 to 30, the forecast is not good enough to teach from and it is switched off.
