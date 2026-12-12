# Ancient picks: main-v19 against human win rates (measurement only)

Made by `scripts/measure-ancient-picks-v1.py` for docs/entity-learning-v20.md. Nothing in
training reads it, and no pick is changed because of it.

Humans: 36,453 three-act Ironclad runs at A8–A10 (1,899 at A8). main-v19:
its greedy tests at rounds 10 and 20 (1,073 Ancient menus) and training rounds 14–23
(7,538 menus). An Ancient menu is the first event choice of each act.

**Caution.** A human win rate when an option is picked is not that option's effect: it mixes
in who picks it and in which runs. Treat the gaps as questions, not answers.

## Summary

Where at least two options had 30 or more human picks, main-v19 took the option with the
highest human win rate when picked:

| | Menus compared | Took humans' best | Mean gap to humans' best |
|---|---|---|---|
| Tests (rounds 10, 20) | 1,073 | 489 (46%) | 3.5 points |
| Training (rounds 14–23) | 7,536 | 3,188 (42%) | 3.8 points |

Options in main-v19's tests that never appear in the human runs: Venom Glass (9), Gear Glass (7), Lich Glass (5), Noble Glass (3).

## Every option in main-v19's tests

Human columns: how often it is picked when offered, the win rate when picked and the win
rate when offered but not picked.

### Act 1

| Option | main-v19 picked | Humans pick | Humans win, picked | Humans win, not picked |
|---|---|---|---|---|
| Arcane Scroll | 2/90 | 44.7% | 18.5% | 24.8% |
| Booming Conch | 31/56 | 26.5% | 27.6% | 20.7% |
| Cursed Pearl | 33/60 | 59.4% | 23.3% | 20.1% |
| Dowsing Rod | 0/42 | 31.2% | 20.2% | 23.1% |
| Fishing Rod | 28/62 | 18.4% | 16.5% | 21.8% |
| Golden Pearl | 28/42 | 40.9% | 23.9% | 19.0% |
| Hefty Tablet | 0/42 | 51.7% | 13.8% | 25.4% |
| Kaleidoscope | 8/60 | 46.8% | 19.3% | 22.4% |
| Large Capsule | 40/46 | 57.1% | 21.5% | 22.1% |
| Lava Rock | 1/10 | 21.2% | 28.4% | 20.3% |
| Lead Paperweight | 48/80 | 40.0% | 23.0% | 19.9% |
| Leafy Poultice | 0/62 | 50.3% | 23.5% | 22.2% |
| Lost Coffer | 11/42 | 18.4% | 20.8% | 21.8% |
| Neow's Bones | 0/60 | 51.5% | 17.4% | 22.2% |
| Neow's Sacrifice | 0/58 | 23.4% | 27.4% | 20.2% |
| Neow's Talisman | 45/48 | 25.0% | 26.3% | 21.0% |
| Neow's Torment | 17/88 | 15.9% | 27.7% | 20.8% |
| New Leaf | 4/58 | 32.5% | 23.2% | 22.0% |
| Nutritious Oyster | 31/34 | 9.9% | 14.1% | 22.9% |
| Phial Holster | 3/58 | 19.7% | 25.4% | 20.7% |
| Pomander | 14/34 | 14.8% | 17.3% | 22.0% |
| Precarious Shears | 0/52 | 23.1% | 19.7% | 21.1% |
| Precise Scissors | 8/54 | 8.7% | 20.3% | 21.7% |
| Scroll Boxes | 19/78 | 25.9% | 18.3% | 22.6% |
| Silken Tress | 26/44 | 70.0% | 23.4% | 25.1% |
| Silver Crucible | 30/44 | 51.7% | 21.2% | 22.8% |
| Small Capsule | 36/40 | 42.0% | 23.9% | 22.8% |
| Stone Humidifier | 32/34 | 14.5% | 21.2% | 21.9% |
| Winged Boots | 15/52 | 15.9% | 21.5% | 20.8% |

### Act 2

| Option | main-v19 picked | Humans pick | Humans win, picked | Humans win, not picked |
|---|---|---|---|---|
| Alchemical Coffer | 2/23 | 20.5% | 43.5% | 30.0% |
| Archaic Tooth | 44/58 | 69.8% | 32.0% | 35.0% |
| Astrolabe | 0/10 | 57.9% | 38.7% | 51.4% |
| Biiig Hug | 0/30 | 21.0% | 38.1% | 35.0% |
| Black Star | 0/11 | 37.0% | 26.8% | 38.9% |
| Calling Bell | 1/20 | 39.5% | 27.2% | 43.8% |
| Driftwood | 2/35 | 11.5% | 23.5% | 31.7% |
| Dusty Tome | 0/14 | 24.4% | 41.0% | 38.2% |
| Ectoplasm | 10/13 | 12.3% | 31.0% | 40.2% |
| Electric Shrymp | 0/35 | 26.4% | 34.7% | 32.3% |
| Empty Cage | 0/8 | 26.7% | 20.5% | 41.7% |
| Gear Glass | 0/7 | – | – | – |
| Glass Eye | 0/42 | 26.5% | 25.6% | 31.3% |
| Golden Compass | 17/28 | 16.9% | 27.7% | 39.1% |
| Lich Glass | 0/5 | – | – | – |
| Noble Glass | 0/3 | – | – | – |
| Nutritious Soup | 30/30 | 54.4% | 38.2% | 42.8% |
| Pael's Blood | 51/51 | 59.8% | 46.7% | 27.8% |
| Pael's Claw | 1/49 | 27.8% | 34.5% | 37.2% |
| Pael's Eye | 0/45 | 20.1% | 30.5% | 31.4% |
| Pael's Flesh | 25/41 | 39.0% | 29.9% | 40.2% |
| Pael's Growth | 0/15 | 25.2% | 28.8% | 38.3% |
| Pael's Horn | 11/50 | 21.0% | 35.6% | 35.3% |
| Pael's Legion | 31/35 | 48.8% | 41.6% | 32.3% |
| Pael's Tears | 11/40 | 35.7% | 32.8% | 37.7% |
| Pael's Tooth | 1/33 | 14.9% | 28.0% | 38.0% |
| Pael's Wing | 0/34 | 29.8% | 23.0% | 39.1% |
| Pandora's Box | 2/8 | 50.6% | 46.5% | 37.3% |
| Philosopher's Stone | 1/6 | 37.3% | 37.0% | 44.2% |
| Prismatic Gem | 18/18 | 49.2% | 44.3% | 33.6% |
| Pumpkin Candle | 20/26 | 25.4% | 45.3% | 36.3% |
| Radiant Pearl | 8/35 | 27.5% | 41.7% | 32.0% |
| Runic Pyramid | 2/9 | 57.1% | 61.2% | 34.0% |
| Sand Castle | 20/26 | 27.3% | 30.0% | 28.8% |
| Seal of Gold | 24/37 | 25.8% | 40.6% | 38.7% |
| Snecko Eye | 12/13 | 25.6% | 69.9% | 38.5% |
| Sozu | 10/12 | 19.5% | 21.0% | 43.3% |
| Storybook | 0/36 | 19.0% | 35.9% | 36.4% |
| Toasty Mittens | 0/36 | 53.8% | 50.2% | 33.9% |
| Touch of Orobas | 25/61 | 26.6% | 23.2% | 33.5% |
| Toy Box | 9/11 | 21.1% | 39.9% | 37.3% |
| Velvet Choker | 6/8 | 21.2% | 40.6% | 39.8% |
| Venom Glass | 0/9 | – | – | – |
| Very Hot Cocoa | 2/39 | 37.2% | 31.8% | 40.9% |
| Yummy Cookie | 0/33 | 45.4% | 27.3% | 44.5% |

### Act 3

| Option | main-v19 picked | Humans pick | Humans win, picked | Humans win, not picked |
|---|---|---|---|---|
| Astrolabe | 0/1 | 43.2% | 61.1% | 58.4% |
| Beautiful Bracelet | 2/18 | 31.7% | 60.5% | 57.2% |
| Black Star | 0/7 | 26.4% | 35.7% | 57.7% |
| Blessed Antler | 2/14 | 30.1% | 52.5% | 58.7% |
| Blood-Soaked Rose | 0/16 | 16.8% | 42.4% | 58.0% |
| Brilliant Scarf | 6/17 | 34.1% | 62.7% | 57.0% |
| Calling Bell | 2/2 | 35.3% | 33.3% | 67.5% |
| Choices Paradox | 0/5 | 38.0% | 48.6% | 52.7% |
| Claws | 0/9 | 32.0% | 54.3% | 63.0% |
| Crossbow | 8/10 | 40.9% | 71.9% | 59.9% |
| Delicate Frond | 6/10 | 20.6% | 62.9% | 56.9% |
| Diamond Diadem | 18/22 | 50.3% | 60.0% | 56.3% |
| Distinguished Cape | 0/6 | 22.7% | 52.8% | 55.7% |
| Dusty Tome | 1/9 | 22.9% | 56.4% | 55.1% |
| Empty Cage | 0/6 | 34.5% | 52.5% | 63.8% |
| Fiddle | 0/12 | 22.4% | 63.1% | 57.0% |
| Fur Coat | 1/17 | 18.3% | 45.2% | 57.5% |
| Glitter | 0/20 | 41.0% | 52.0% | 59.8% |
| Iron Club | 4/6 | 34.2% | 65.1% | 58.2% |
| Jeweled Mask | 16/16 | 69.2% | 56.6% | 53.6% |
| Jewelry Box | 0/25 | 27.6% | 57.6% | 57.2% |
| Looming Fruit | 22/22 | 25.9% | 57.3% | 58.5% |
| Lord's Parasol | 12/13 | 26.2% | 56.9% | 55.2% |
| Meat Cleaver | 0/19 | 25.6% | 62.5% | 58.4% |
| Music Box | 8/8 | 50.6% | 62.4% | 55.6% |
| Pandora's Box | 1/3 | 38.8% | 54.7% | 54.0% |
| Preserved Fog | 0/15 | 35.3% | 55.1% | 52.0% |
| Runic Pyramid | 1/6 | 63.3% | 75.8% | 54.9% |
| Sai | 23/23 | 59.9% | 68.5% | 59.8% |
| Sere Talon | 0/21 | 41.4% | 60.3% | 56.3% |
| Signet Ring | 4/18 | 51.5% | 59.2% | 57.5% |
| Snecko Eye | 6/6 | 18.0% | 72.9% | 55.7% |
| Spiked Gauntlets | 6/19 | 22.4% | 48.9% | 64.5% |
| Tanx's Whistle | 4/12 | 19.6% | 51.0% | 62.7% |
| Throwing Axe | 1/7 | 26.0% | 54.1% | 61.5% |
| Tri-Boomerang | 2/21 | 55.7% | 59.6% | 63.7% |
| Velvet Choker | 5/8 | 15.0% | 58.8% | 56.5% |
| War Hammer | 0/18 | 15.3% | 49.0% | 59.7% |
| Whispering Earring | 6/14 | 22.0% | 41.5% | 55.6% |
