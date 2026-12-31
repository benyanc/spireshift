# main-v37: card offers taught behind several decks

main-v36 taught card rewards with the critic's forecast for every offered card. After 20 rounds the
player knew better what cards are worth on average, and still nothing about the deck. With another
deck behind the same offer the forecast changed its favourite in 21 to 26 of 100 cases, the player
in 1 to 2.

## What was tested on saved games

A copy of main-v36's round 20 player was taught on 3,161 card rewards of round 21 and read on 984
rewards of other games, each behind its own deck and decks of other games. All Act 1:

| Lesson | Player's change with the deck agrees with the forecast's | Favourite changes with the deck |
|---|---|---|
| Before | 0.01 | 1.3% |
| main-v36's pull, with other decks added, 5 passes | 0.02 | 0.9% |
| The change between two decks taught directly, 8 passes | 0.51 | 2.2% |
| The same, and odds held to the forecasts' own size, 11 passes | 0.51 | 11.9% |

So the pull does not teach the deck even when it is shown other decks. The difference has to be
asked for. And the player had grown surer of cards' average worth than the forecasts are (its
favourite led by 5.1 in log-probability), so a learned change could not alter a pick until the
odds were tied to the size of the forecasts.

**Which forecasts to trust.** Three critics (main-v34 round 30, main-v35 round 60, main-v36 round
20) were asked about the same decks. In Act 1 they agree on what a deck changes (correlation 0.68
to 0.81). In Act 2 they hardly do (0.11 to 0.25), and one critic's favourites are no better by
another's forecast than the player's own. So the lessons stay in Act 1.

**What it can be worth.** By the other two critics' favourites, choosing with the deck in view
beats choosing without it by 0.0004 to 0.0011 per Act 1 reward (0.01 is one floor), about a third
of a floor to one floor in a run of eight or nine such rewards. One 256-game test cannot show that
reliably.

## The change

All live in `tuning.json`; `deck_rate` 0 turns it off. The themed games stay.

1. **Lessons** (`entity_decks`). Each round up to `deck_offers` (1000) card rewards of Act 1 are
   shown behind their own deck and `deck_others` (2) decks of other games at about the same floor.
   For each deck the next map screen is asked again with every offered card in it, and with none.
2. **Three forecasters, averaged:** the run's own critic and the last critics of main-v35 and
   main-v34, copied into the run's folder (`deck-judges.pt`) when it starts.
3. **A step of its own after the round's update** (`deck_rate`), with its own optimizer. Mixed into
   the round's update the lessons' gradient was four times the rest's and crowded it out. It asks
   for odds in proportion to e to the power forecast / `deck_temperature` (0.005: half a floor is
   worth a factor e), and for the change in the odds between decks that the forecasts ask for
   (`deck_change_weight`). Other choices of the round are held where they are (`deck_anchor`).
4. **main-v36's pull is off** (`score_weight` 0), so Act 2 card rewards learn from the games alone.

Training only. No forecast is read while a game is played, and the player gives every answer.

Each round records the lessons (`credit.decks`) and, on offers the player has not learned from yet,
how often its favourite changes with the deck and how far that agrees with the forecasts
(`fit.decks.before`).

**How strongly.** Tried on 991 lessons from 300 saved games, four rounds' worth over the same
lessons, read on 395 offers of other games. At rate 5e-5 with the other choices held firmly
(`deck_anchor` 5) and small batches, the favourite changed with the deck in 1.1% of cases before and
2.0, 3.4, 3.2 and 4.2% after each round, and the other choices moved by 0.010, 0.007, 0.004 and
0.005 (KL divergence; the round's own update moves them 0.003 to 0.007). Twice the rate moved them
0.015 to 0.023 in the first round alone. New offers every round should teach a little faster. The
step and its lessons add one to two minutes to a round.

## Start

main-v37 continues from main-v36's latest finished round, after its round 30 test.

## What it is judged against

Tests on the same 256 fixed games: main-v36's rounds 10 to 30 and main-v35's.

- `favourite_changes` should rise from about 1% toward 10% over the first ten to fifteen rounds,
  and `change_agrees` toward 0.4. If they do not, the lessons are too weak beside the games.
- `other_choices_moved` should stay small, and play in fights unchanged.
- Card picks become less certain in training games, so training floors may dip a little. Tests take
  the favourite answer.
- If picks follow the deck by round 20 and tests do not improve by round 30, matching decks as the
  forecasts see it is not worth much, and the next step is elsewhere.
