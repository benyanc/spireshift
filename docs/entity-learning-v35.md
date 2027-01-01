# main-v35: main-v34 with training games built around a card theme

The player's card picks ignore the deck: swap the deck behind a saved card reward and its
favourite stays the same 98 times in 100. Its decks match no better than chance. One reason is
that it seldom holds a matching deck, so it seldom sees what one is worth. Another is that the
critic, whose forecast makes up most of the credit, sees almost nothing of matching cards: from
main-v31 to main-v33 a matching pair was worth 0.010 ± 0.005 in results and 0.003 ± 0.003 in the
forecast.

This version plays some training games with a theme, to see whether that has a positive effect.
Ben chose to start with three themes.

## The change

All live in `tuning.json`; `theme_share` 0 gives main-v34 back.

1. **Themed games.** A quarter of a round's training games (`theme_share` 0.25: 96 of 384) get one
   theme each for the whole game, drawn at random and spread evenly: self-damage, block or
   exhaust (`entity_themes.THEMES`). When a card reward shows cards of the theme, a coin decides
   (`theme_rate` 0.5). Heads: the game takes one of them, picked evenly. Tails: the player answers
   as always. Each reward is tossed once, even if it is left and opened again. Shops, events,
   upgrades, removals and fights stay the player's own, and tests never have a theme.
2. **True odds.** The recorded probability is that of the whole mixture, so the update knows how
   the answer came about. At these rewards every answer counts once at most; main-v34's floor
   under unlikely answers still holds.
3. **Judged by the whole run.** At these rewards the credit is the whole run's result
   (`theme_near_share` 0) and not the 80/20 mix, because the near-term part leans on the forecast.
4. **Compared fairly.** A themed game is expected to go worse than the critic forecasts, since more
   cards will be forced on it later. So in each act its choices are measured against the themed
   games' own average (theme rewards against theirs), moved to the ordinary games' average. What
   is left is whether taking the theme's card went better or worse than the player's own answer.
   The critic's own targets are what really happened.
5. **Reported apart.** The round's headline, the behaviour alarms and the automatic stop read the
   ordinary games only (288 of 384). Themed games have their own line and record (`themes`):
   floors, wins, forced picks and how many decks match. Tests report how far their decks match
   each theme (`theme_matching`).

The critic learns from themed games as from any other. Its floor averages, and the choice between
it and them, still come from ordinary games.

A deck matches when it holds at least two matching pairs at the end of the game: makers held times
payoffs held, a card never paired with itself, starter cards not counted.

For later checks, the choice log keeps each game's theme and last deck and marks the theme rewards
"forced" or "own", and `critic-history/rNNNN.themes.json` names the seed and theme of each game in
the kept critic examples.

## Start

main-v35 continues from main-v34's latest finished round, after its round 30 test.

## What it is judged against

Tests on the same 256 fixed games: main-v34's rounds 10, 20 and 30 and main-v33's.

- Rounds 10, 20 to 30 and 40 to 50 are looked at; it is stopped early only for clear harm.
- Tests' decks should match more often, and the favourite card should change with the deck more
  than 2 times in 100.
- The critic's forecast should begin to see matching pairs after about a day of themed games. If
  it still sees none, the themes are dropped.
- Themed games are expected to score lower than ordinary ones at first.
