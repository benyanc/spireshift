"""Train the entity player from scratch: full runs plus practice fights, PPO with GAE.

Each round plays fresh normal-start full runs on new training worlds (no world
is played twice) and practice fights from the verified elite and boss starts of
the earlier fight curriculum's training worlds. The learner re-encodes every
recorded menu, gives each decision its own credit from the learned value, and
runs clipped PPO. A smoothed copy of the weights (EMA) is kept for evaluation.
When training progress stalls, the learning rate halves and the number of full
runs per round doubles (a declared schedule, recorded in the progress file).

Evaluation is separate. The development panel is played greedily with the EMA
weights every few rounds to track progress; it never feeds training. The
final-test panel is sealed: only the ``final`` command plays it, with a
checkpoint the owner names. Nothing is promoted automatically. The frozen game,
the original and source checkpoints with their full Adam state, and earlier
curriculum evidence are checked unchanged before and after.

Usage (from the repository root, STS2 closed):
    uv run --no-sync python -B -m spireshift.entity_training train control
    uv run --no-sync python -B -m spireshift.entity_training train main
    uv run --no-sync python -B -m spireshift.entity_training baseline main
    uv run --no-sync python -B -m spireshift.entity_training final main --checkpoint PATH
Rerun the same command to resume after an interruption.
"""

from __future__ import annotations

import argparse
import base64
import copy
import gzip
import json
import math
import multiprocessing
import os
import pickle
import random
import shutil
import statistics
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spireshift import (
    entity_boss_decks,
    entity_decks,
    entity_scores,
    entity_themes,
    entity_tuning,
)
from spireshift.entity_adapter import identity as adapter_identity
from spireshift.entity_choice_fast import SPEEDUPS_V2, SPEEDUPS_V3, SPEEDUPS_V4
from spireshift.entity_encoder import (
    ENCODER_ID,
    ENCODER_V2,
    ENCODER_V3,
    FACT_ROWS,
    TABLE_ROWS,
    Packed,
    encoder_for,
    side_by_side,
)
from spireshift.entity_game import HP_BUCKETS, start_key
from spireshift.entity_game_build import identity as game_build_identity
from spireshift.entity_host import handoff_verdict, played
from spireshift.entity_host import identity as host_identity
from spireshift.entity_model import (
    EXTRA_HEADS,
    VALUE_HEADS,
    EntityPolicy,
    ModelConfig,
    model_identity,
    new_model,
)
from spireshift.entity_pooled_game import tidy as tidy_programs
from spireshift.entity_ppo import (
    Prepared,
    Settings,
    credit_check,
    credit_summary,
    critic_accuracy,
    enemy_left_share,
    fit,
    fit_critic,
    fit_quality,
    prepare,
    reward_id,
    value_function,
)
from spireshift.entity_projection import identity as projection_identity
from spireshift.entity_retire import (
    compact_earlier_runs,
    retire,
    retirement,
    sweep_monomod_helpers,
    tidy_probes,
)
from spireshift.entity_round_games import FOLDER as ROUND_GAMES_FOLDER
from spireshift.entity_round_games import SCHEMA as ROUND_GAMES_SCHEMA
from spireshift.entity_round_games import (
    GameWriter,
    RoundGames,
    SavedGame,
    difference,
    move_cut_off_probe,
    set_aside,
    unpack,
)
from spireshift.entity_save_start import SAVE_STARTS, rename_earlier_failure, tidy_failures
from spireshift.entity_shadow import (
    PAIR_DIR,
    PAIR_LEARNING_RATE,
    SHADOW_HEADS,
    check_head,
    fit_head,
    head_parameters,
    hp_check,
    load_pairs,
    pair_examples,
    save_pairs,
    scores,
)
from spireshift.entity_sources import (
    BRANCH_KINDS,
    load_sources,
    pairs_due,
    save_sources,
    select_sources,
    summarize_own,
)
from spireshift.memory_watch import MemoryWatch, learner_holdings, release_free_memory

SCHEMA = "entity-learning-v1"
SOURCE_STARTS = "artifacts/native-fight-curriculum/panel-v2-p3/p3-train-starts.json"
SOURCE_REPORT = "artifacts/native-fight-curriculum/panel-v2-p3/report.json"
SOURCE_PLAYER = 3
MAX_FAILED_FRACTION = 0.05
PROJECTION_V4 = "configs/entity-learning/sts2-headless-public-card-projection-v4.json"
HOST_V61 = "configs/entity-learning/sts2-cli-card-reward-handoff-v61.json"
GAME_BUILD_V62 = "configs/entity-learning/sts2-cli-card-numbers-game-build-v62.json"
PROJECTION_V5 = "configs/entity-learning/sts2-headless-public-card-projection-v5.json"
GAME_BUILD_V63 = "configs/entity-learning/sts2-cli-event-facts-game-build-v63.json"
ADAPTER_V2 = "configs/entity-learning/headless-adapter-repinned-v2.json"
GAME_BUILD_V64 = "configs/entity-learning/sts2-cli-reward-release-game-build-v64.json"
ADAPTER_V3 = "configs/entity-learning/headless-adapter-repinned-v3.json"
GAME_BUILD_V65 = "configs/entity-learning/sts2-cli-combat-start-game-build-v65.json"
ADAPTER_V4 = "configs/entity-learning/headless-adapter-repinned-v4.json"
GAME_BUILD_V66 = "configs/entity-learning/sts2-cli-lords-parasol-game-build-v66.json"
ADAPTER_V5 = "configs/entity-learning/headless-adapter-repinned-v5.json"
# main-v30: the host's queue is safe for two threads (docs/game-build-v67-queue-lock.md).
GAME_BUILD_V67 = "configs/entity-learning/sts2-cli-queue-lock-game-build-v67.json"
ADAPTER_V6 = "configs/entity-learning/headless-adapter-repinned-v6.json"
# main-v31: attacks in hand carry the game's own damage number against each enemy
# (docs/game-build-v68-damage-preview.md).
GAME_BUILD_V68 = "configs/entity-learning/sts2-cli-damage-preview-game-build-v68.json"
ADAPTER_V7 = "configs/entity-learning/headless-adapter-repinned-v7.json"
# main-v32: a save can be loaded in a program that already played a game
# (backend-patches/headless-load-reset-v1).
GAME_BUILD_V69 = "configs/entity-learning/sts2-cli-load-reset-game-build-v69.json"
ADAPTER_V8 = "configs/entity-learning/headless-adapter-repinned-v8.json"


# A plateau window no run reaches: the learning rate is held (changed only by hand).
NEVER = 10**9


def worlds(prefix: str, first: int, count: int, digits: int) -> list[str]:
    return [f"{prefix}{i:0{digits}d}" for i in range(first, first + count)]


PLANS: dict[str, dict[str, Any]] = {
    # Pipeline and timing check: tiny rounds, a tiny development panel.
    "control": {
        "area": "artifacts/entity-learning/control-v1",
        "train_prefix": "SP1RESH1FTA8EC",
        "development_worlds": worlds("SP1RESH1FTA8ECD", 1, 2, 4),
        "final_worlds": [],
        "rounds": 2,
        "runs_per_round": 2,
        "max_runs_per_round": 4,
        "fight_starts": {"boss": 1, "elite": 1},
        "fight_attempts": {"boss": 2, "elite": 2},
        "development_every": 2,
        "run_maximum_decisions": 800,
        "processes": 4,
        "model": {},
        "ppo": {"minibatch_steps": 64},
        "plateau_rounds": 1000,
        "keep_every": 1,
        "keep_ema_every": 1,
    },
    # Main from-scratch run. Open-ended: stop it any time; every round is resumable.
    "main": {
        "area": "artifacts/entity-learning/main-v1",
        "train_prefix": "SP1RESH1FTA8ET",
        "development_worlds": worlds("SP1RESH1FTA8ED", 1, 128, 4),
        "final_worlds": worlds("SP1RESH1FTA8EF", 1, 1024, 4),
        "rounds": 2000,
        "runs_per_round": 48,
        "max_runs_per_round": 384,
        "fight_starts": {"boss": 4, "elite": 8},
        "fight_attempts": {"boss": 8, "elite": 4},
        "development_every": 10,
        "run_maximum_decisions": 3000,
        "processes": 12,
        "model": {},
        "ppo": {},
        "plateau_rounds": 30,
        "keep_every": 100,
        "keep_ema_every": 50,
    },
}
# Fresh from-scratch run: same model, credit, dev and sealed final panels as main, new
# training worlds, and boss practice only from starts that are neither hopeless nor trivial.
PLANS["main-v2"] = {
    **PLANS["main"],
    "area": "artifacts/entity-learning/main-v2",
    "train_prefix": "SP1RESH1FTA8EV",
    "boss_start_filter": {
        "report": "artifacts/native-fight-curriculum/boss-v1/report.json",
        "player": "3",
        "minimum_win_rate": 0.05,
        "maximum_win_rate": 0.90,
    },
}
# main-v3's HP-at-fight-end reward charged only HP lost inside a fight, so entering a
# fight hurt cost nothing extra: it learned to Smith even at low HP and reached far
# fewer bosses. main-v4 keeps main-v2's HP reward (all HP changes, so healing is paid
# back when HP is lost later) and changes one thing, the credit horizon (lambda 0.98),
# continuing from a copy of main-v2's round-221 player (same reward, so its judge fits).
PLANS["main-v4"] = {
    **PLANS["main-v2"],
    "area": "artifacts/entity-learning/main-v4",
    "train_prefix": "SP1RESH1FTA8EX",
    "ppo": {"lam": 0.98, "learning_rate": 0.00015},
    "runs_per_round": 96,
    "continue_from": {"area": "artifacts/entity-learning/main-v2", "round": 221},
}
# Two-level credit: each fight is its own credit chain over its card plays, ended by
# the judge's value of the state after the fight; big-picture choices (map, rest site,
# rewards, events, shop) form a second chain where a whole fight is one step, so a boss
# result reaches the last campfire in a few steps instead of through 100+ card plays.
# Each minibatch gives the big-picture choices half the loss. Everything else is main-v4:
# same reward, lambda 0.98 inside fights, same copy of main-v2's round-221 player, so
# main-v4 is the paired comparison. Training worlds are new.
PLANS["main-v5"] = {
    **PLANS["main-v4"],
    "area": "artifacts/entity-learning/main-v5",
    "train_prefix": "SP1RESH1FTA8EY",
    "ppo": {
        "lam": 0.98,
        "learning_rate": 0.00015,
        "credit": "two_level",
        "run_lam": 0.99,
        "run_share": 0.5,
    },
}
# main-v5 with overlapped rounds: the next round's games start as soon as this round's
# games end, with the weights from before this round's update, so the game processes
# never wait for the learner. Play is always exactly one update behind (never more,
# whatever the timing), and decoupled PPO corrects for it: the clip uses the weights at
# the start of each update, and each step is weighted by how much likelier those weights
# make its answer than the weights that played it (capped at 2). It continues from a copy
# of main-v5's player at the round main-v5 was stopped after (recorded when main-v6
# starts), with main-v5's learning rate and games per round at that point. Training
# worlds are new (the EZ prefix is the trace tool's diagnostic worlds).
PLANS["main-v6"] = {
    **PLANS["main-v5"],
    "area": "artifacts/entity-learning/main-v6",
    "train_prefix": "SP1RESH1FTA8EG",
    "continue_from": {
        "area": "artifacts/entity-learning/main-v5",
        "round": "latest",
        "inherit_schedule": True,
    },
    "overlap": True,
    "ppo": {**PLANS["main-v5"]["ppo"], "decoupled": True, "stale_weight_cap": 2.0},
    # Rest sites have no exit control, so guard v2 never cut greedy Smith/Cancel loops
    # (5 of 128 main-v5 r40 dev games capped); v3 cuts a proven loop while 1+ action is left.
    "cycle_guard": "v3",
}
# main-v6 with deck-card numbers: the game already sends each deck card's number block
# (damage, block, ...) and upgrade preview, but the frozen projection (public-card v3)
# dropped them for the run deck, so the model saw "stats=null" on every deck card and
# numbers only on offered and hand cards. Projection v4 keeps them (declared and checked
# in configs/entity-learning/, evidence in docs/entity-card-numbers-v4.md). Everything
# else is main-v6: it continues from a copy of main-v6's player at the round main-v6 was
# stopped after, with main-v6's schedule at that point. Training worlds are new.
PLANS["main-v7"] = {
    **PLANS["main-v6"],
    "area": "artifacts/entity-learning/main-v7",
    "train_prefix": "SP1RESH1FTA8EH",
    "continue_from": {
        "area": "artifacts/entity-learning/main-v6",
        "round": "latest",
        "inherit_schedule": True,
    },
    "projection": PROJECTION_V4,
    # Game host v61: build 60 answered a card reward, slept a fixed 50 ms and could read
    # the old reward back on a busy Mac, so the player's next answer failed ("No native
    # card reward selection is pending": 9 of 128 r160 dev games, up to 13 of 384
    # training games a round). v61 waits for that exact reward to be taken. Game rules,
    # game choices and sts2.dll are unchanged (docs/entity-card-reward-handoff-v61.md).
    "host": HOST_V61,
    # Game build v62 (made from host v61): pick-a-pack cards and draw/discard/exhaust pile
    # cards carry numbers too (v60 and v61 leave them out). Practice fights replay the
    # source model on the input as the frozen setup showed it (entity_frozen_view),
    # checked by the start's identity (docs/entity-card-numbers-v4.md).
    "game_build": GAME_BUILD_V62,
}
# main-v7 with the adapter check's fixes (docs/entity-adapter-v8.md). The encoder (v2)
# reads numbers as sizes (exact small numbers, rough size bands for large ones), keeps
# numbers inside texts, links repeated cards and map spots instead of copying them, and
# never cuts a token short. Projection v5 keeps relic and potion numbers, gold reward
# amounts and reward item ids; game build v63 (v62 plus the event-facts patch) sends
# event numbers and the id of a relic an event offers; the helper add-on v2 adds the
# re-pin for v63. Same model shape, so it continues from a copy of main-v7's player at
# the round main-v7 was stopped after, with main-v7's schedule. Practice fights replay
# the source model on the frozen view, which hides every new fact. Training worlds are new.
PLANS["main-v8"] = {
    **PLANS["main-v7"],
    "area": "artifacts/entity-learning/main-v8",
    "train_prefix": "SP1RESH1FTA8EJ",
    "continue_from": {
        "area": "artifacts/entity-learning/main-v7",
        "round": "latest",
        "inherit_schedule": True,
    },
    "model": {**PLANS["main-v7"]["model"], "encoder": ENCODER_V2},
    "projection": PROJECTION_V5,
    "game_build": GAME_BUILD_V63,
    "adapter": ADAPTER_V2,
}
# main-v8 with three changes, each a switch in this plan (docs/entity-learning-v9.md):
# 1. Own practice ("own_fight_starts"/"own_fight_attempts"): elite and boss fights from
#    this run's own games of the round before, by act, replayed exactly from the recorded
#    answers, replace the old player's Act 1 starts ("fight_starts": {} turns those off).
# 2. Value units ("value_scale"): rewards are learned on a 10x scale so the value term
#    pulls on the shared layers about as hard as the policy term; every round reports how
#    well values fit (explained variance per level) and the card-skip/removal rates.
# 3. Paired branches ("branch_points", "branch_share"): two games from the same recorded
#    menu outside fights each draw their own answer, then play on with shared draws to the
#    end of the next boss fight; each answer is credited by its result minus the other's.
# Full runs stay at the inherited count; practice and branches are added on top. It
# continues from a copy of main-v8's player where main-v8 was stopped, with its schedule.
PLANS["main-v9"] = {
    **PLANS["main-v8"],
    "area": "artifacts/entity-learning/main-v9",
    "train_prefix": "SP1RESH1FTA8EK",
    "continue_from": {
        "area": "artifacts/entity-learning/main-v8",
        "round": "latest",
        "inherit_schedule": True,
    },
    "fight_starts": {},
    "own_fight_starts": {
        "boss": {"1": 8, "2": 8, "3": 4},
        "elite": {"1": 6, "2": 8, "3": 4},
    },
    "own_fight_attempts": {"boss": 2, "elite": 1},
    "branch_points": dict(BRANCH_KINDS),
    "ppo": {**PLANS["main-v8"]["ppo"], "value_scale": 10.0, "branch_share": 0.1},
}
# Short live check of main-v9's three changes together (about 5 minutes): main-v8's
# latest weights, two tiny rounds of 8 runs, so round 2 plays own practice fights and
# paired branches chosen from round 1. Its own area and worlds; nothing is promoted.
PLANS["control-v9"] = {
    **PLANS["main-v9"],
    "area": "artifacts/entity-learning/control-v9",
    "train_prefix": "SP1RESH1FTA8EQ",
    "continue_from": {"area": "artifacts/entity-learning/main-v8", "round": "latest"},
    "rounds": 2,
    "runs_per_round": 8,
    "max_runs_per_round": 8,
    "development_every": 1000,
    "own_fight_starts": {"boss": {"1": 2, "2": 1}, "elite": {"1": 1, "2": 1}},
    "own_fight_attempts": {"boss": 1, "elite": 1},
    "branch_points": {"card_reward_selection": 2, "rest_site": 1, "shop_inventory": 1},
    "plateau_rounds": 1000,
}
# control-v9's live check found every branch pair drawing the same answer (the policy is
# peaked at most menus), so no pair compared anything. Pairs now draw two different
# answers (PairChooser). Same short check on new worlds, with a few more pairs.
PLANS["control-v9b"] = {
    **PLANS["control-v9"],
    "area": "artifacts/entity-learning/control-v9b",
    "train_prefix": "SP1RESH1FTA8ER",
    "branch_points": {
        "card_reward_selection": 3,
        "rest_site": 1,
        "shop_inventory": 1,
        "event_option": 1,
    },
}
# main-v10 (docs/entity-learning-v10.md): main-v9 with the value scale undone (it made
# the value term pull about 11x harder than the policy on the shared layers, against 3%
# in main-v8), each branch decision capped at 16 ordinary ones, and the learning rate
# held: no automatic halving, which judged sampled training floors. Starts again from
# main-v8's round 60 (its best test), not from main-v9's weights.
PLANS["main-v10"] = {
    **PLANS["main-v9"],
    "area": "artifacts/entity-learning/main-v10",
    "train_prefix": "SP1RESH1FTA8EM",
    "continue_from": {
        "area": "artifacts/entity-learning/main-v8",
        "round": 60,
        "inherit_schedule": True,
    },
    "plateau_rounds": NEVER,
    "ppo": {**PLANS["main-v9"]["ppo"], "value_scale": 1.0, "branch_weight_cap": 16.0},
}
# Short live check of main-v10 (about 2 minutes), like control-v9b: new area and worlds.
PLANS["control-v10"] = {
    **PLANS["control-v9b"],
    "area": "artifacts/entity-learning/control-v10",
    "train_prefix": "SP1RESH1FTA8EN",
    "continue_from": {"area": "artifacts/entity-learning/main-v8", "round": 60},
    "ppo": PLANS["main-v10"]["ppo"],
}
# main-v11 (docs/entity-learning-v11.md): main-v10 with larger learning steps and a
# separate value network, and two fixes in the games.
# 1. Minibatches of 4,096 decisions (16x) with the learning rate x4 (square root of
#    the batch growth, 3.75e-5 to 1.5e-4) and the test-weights average kept over the
#    same share of a round (0.995 per update at ~920 updates becomes 0.92 at ~58).
# 2. A separate value network (the critic), a copy of main-v10's network with its own
#    optimizer, learns the value and auxiliary terms; the playing network learns only
#    the policy. Step values for credit come from the critic.
# 3. Entropy 0.003 in fights and 0.01 elsewhere.
# 4. Game build v64 (add-on v3): a reward set the game already finished is never shown
#    again (the Act 3 "not currently viewing any reward set" stop).
# 5. Replays compare The Trial's menus without its clock-random entrant number.
# Continues from main-v10's latest saved state, with these settings (not its schedule).
PLANS["main-v11"] = {
    **PLANS["main-v10"],
    "area": "artifacts/entity-learning/main-v11",
    "train_prefix": "SP1RESH1FTA8EP",
    "continue_from": {"area": "artifacts/entity-learning/main-v10", "round": "latest"},
    "runs_per_round": 384,
    "game_build": GAME_BUILD_V64,
    "adapter": ADAPTER_V3,
    "ppo": {
        **PLANS["main-v10"]["ppo"],
        "learning_rate": 1.5e-4,
        "minibatch_steps": 4096,
        "ema_decay": 0.92,
        "fight_entropy": 0.003,
        "separate_critic": True,
    },
}
# Short live check of main-v11 (a few minutes): main-v10's latest state, two tiny
# rounds of 8 runs, so round 2 plays own practice and branches. Nothing is promoted.
PLANS["control-v11"] = {
    **PLANS["control-v10"],
    "area": "artifacts/entity-learning/control-v11",
    "train_prefix": "SP1RESH1FTA8ES",
    "continue_from": {"area": "artifacts/entity-learning/main-v10", "round": "latest"},
    "game_build": GAME_BUILD_V64,
    "adapter": ADAPTER_V3,
    "ppo": PLANS["main-v11"]["ppo"],
}
# main-v12 (docs/entity-learning-v12.md): main-v11 with five changes aimed at the
# choices outside fights, where main-v8 to main-v11 barely changed (deck building).
# 1. Paired branches are played to the end of the game ("branch_horizon": "run"), not
#    the next boss, at more menus (56 pairs a round, not 32), including card picks for
#    removal and upgrades, relic choices and reward claims.
# 2. More exploration outside fights: entropy 0.02 there (fights keep 0.003).
# 3. Longer credit for choices outside fights: lambda per choice 0.998 (was 0.99), so a
#    floor-2 pick keeps about 70% of the credit for how the run ends (was about 27%).
# 4. A per-game choice log (reports only): offers and answers outside fights, and the
#    deck and relics at each boss, for every training game and test game.
# 5. A fixed learning-rate schedule: cosine from 1.5e-4 to 3e-5 over 60 rounds, then
#    held. It never reacts to results.
# 6. Encoder v3 with the act map: outside fights the rooms still reachable from the
#    player's position, in fights a one-item summary (floors to the boss; for elites,
#    rest sites, shops, treasure and unknown rooms, reachable or not and the nearest),
#    remembered from the map screen and following Winged Boots' remaining charges
#    (entity_map). v3 also stops copying an action target's items (statuses, hand,
#    relics) into the action, which could pass the 96-fact cap (entity_encoder_v2).
# 7. Potion pairs, played to the end of the game: drink a potion now or do something
#    else (8 a round, in fights), discard a potion or do something else (6 a round,
#    outside fights); credited against the critic (entity_ppo.branch_credit).
# 8. The Discard part of a big-picture menu's entropy keeps main-v11's weight 0.01.
# 9. The first 4 training runs and 2 test games of each round keep their whole record.
# Continues from main-v11's latest saved state; everything else is main-v11's.
BRANCH_KINDS_V12 = {
    "card_reward_selection": 16,
    "rest_site": 8,
    "shop_inventory": 8,
    "event_option": 6,
    "card_selection": 6,
    "map_navigation": 4,
    "relic_choice": 4,
    "reward_claim": 4,
}
PLANS["main-v12"] = {
    **PLANS["main-v11"],
    "area": "artifacts/entity-learning/main-v12",
    "train_prefix": "SP1RESH1FTA8EU",
    "continue_from": {"area": "artifacts/entity-learning/main-v11", "round": "latest"},
    "branch_points": dict(BRANCH_KINDS_V12),
    "potion_pairs": {"drink": 8, "discard": 6},
    "branch_horizon": "run",
    "choice_log": True,
    "kept_records": 4,
    "kept_test_records": 2,
    "learning_rate_decay": {"to": 3e-5, "rounds": 60},
    "model": {**PLANS["main-v11"]["model"], "encoder": ENCODER_V3},
    "ppo": {
        **PLANS["main-v11"]["ppo"],
        "entropy": 0.02,
        "run_lam": 0.998,
        "discard_entropy": 0.01,
    },
}
# Short live check of main-v12: main-v11's latest state, two tiny rounds of 8 runs, so
# round 2 plays own practice and whole-game branches. Nothing is promoted. Its area is
# control-v12b: control-v12 holds the check of main-v12's first five switches.
PLANS["control-v12"] = {
    **PLANS["control-v11"],
    "area": "artifacts/entity-learning/control-v12b",
    "train_prefix": "SP1RESH1FTA8EB",
    "continue_from": {"area": "artifacts/entity-learning/main-v11", "round": "latest"},
    "branch_points": {
        "card_reward_selection": 2,
        "rest_site": 1,
        "shop_inventory": 1,
        "card_selection": 1,
        "relic_choice": 1,
        "reward_claim": 1,
    },
    "potion_pairs": {"drink": 1, "discard": 1},
    "branch_horizon": "run",
    "choice_log": True,
    "kept_records": 1,
    "kept_test_records": PLANS["main-v12"]["kept_test_records"],
    "learning_rate_decay": PLANS["main-v12"]["learning_rate_decay"],
    "model": PLANS["main-v12"]["model"],
    "ppo": PLANS["main-v12"]["ppo"],
}
# main-v12's next step, after its round 20 test (main-v12's choices about card removal
# and potions had not changed: removal is chosen at about 0.5% of shop menus, so pairs
# drawn from the policy almost never try it, and 87 of 126 potion pairs tied when played
# to the end of the game). Four changes, each reported on its own:
# 1. Removal pairs: 8 a round at shop menus offering card removal; one side opens the
#    removal (and picks the card itself), the other does anything else; to the end of the
#    game, credited against the critic like potion pairs (entity_ppo.branch_credit).
# 2. Potion pairs are scored at the menu after the next elite or boss fight: rewards up
#    to there plus the critic's value of that menu. Each start plays 3 pairs: the first
#    still plays on to the end of the game (its whole result is compared with the score,
#    reports only), the other two stop there. The three share the start's weight.
# 3. The Discard part of a big-picture menu's entropy: weight 0.003 (fights' weight).
# 4. Weight cap 32 for potion and removal pair steps (other pairs keep 16).
# Continues from main-v12's latest saved state, and continues its learning-rate cosine
# from that round; everything else is main-v12's. Its games use the game speedups
# (entity_choice_fast, converter v18): exact, so no choice, input or record changes.
PLANS["main-v13"] = {
    **PLANS["main-v12"],
    "area": "artifacts/entity-learning/main-v13",
    "speedups": "entity_game_speedups_v1",
    "train_prefix": "SP1RESH1FTA8EL",
    "continue_from": {"area": "artifacts/entity-learning/main-v12", "round": "latest"},
    "removal_pairs": 8,
    "potion_score": "elite_boss",
    "potion_replays": 3,
    "learning_rate_decay": {**PLANS["main-v12"]["learning_rate_decay"], "continue": True},
    "ppo": {
        **PLANS["main-v12"]["ppo"],
        "discard_entropy": 0.003,
        "group_weight_cap": 32.0,
    },
}
# Short live check of main-v13: main-v12's latest state, two tiny rounds of 8 runs, so
# round 2 plays removal pairs and replayed, early-scored potion pairs. Nothing is promoted.
PLANS["control-v13"] = {
    **PLANS["control-v12"],
    "area": "artifacts/entity-learning/control-v13",
    "speedups": PLANS["main-v13"]["speedups"],
    "train_prefix": "SP1RESH1FTA8EE",
    "continue_from": {"area": "artifacts/entity-learning/main-v12", "round": "latest"},
    "potion_pairs": {"drink": 2, "discard": 1},
    "removal_pairs": 2,
    "potion_score": PLANS["main-v13"]["potion_score"],
    "potion_replays": PLANS["main-v13"]["potion_replays"],
    "learning_rate_decay": PLANS["main-v13"]["learning_rate_decay"],
    "ppo": PLANS["main-v13"]["ppo"],
}
# main-v13's next step (docs/entity-learning-v14.md), after its round 30 test (floors
# flat near 28, 63% of drink pairs tied, removals mostly threw out good cards, Act 2
# ended 69 of 128 test games). Seven changes, each reported on its own:
# 1. A new, slower learning-rate cosine: 1.2e-4 to 5e-5 over 100 rounds, then held.
# 2. Card-pick pairs: 6 a round at card menus asking to remove a card and 8 at menus
#    asking to upgrade one (read from the public prompt); two different picks drawn from
#    the policy, ordinary pair credit. The generic card_selection pairs stay.
# 3. Drink pairs: the side that does not drink keeps that potion until the end of its
#    next elite or boss fight, the fight the pair is scored at (HoldPairChooser), and 75%
#    of drink pairs start in elite or boss fights.
# 4. Boss practice: 6 / 12 / 4 starts in Acts 1 / 2 / 3 (was 8 / 8 / 4), each act's
#    starts drawn in proportion to each boss's smoothed loss rate in the round's runs.
# 5. Rest-site pairs never start at full HP; 70% of them start at 70% HP or more.
# 6. Reports: the fight that ended each lost game (type, act, floor, enemies, HP).
# 7. A one-line console per round, and each test paired game by game with the one before.
# 8. Game build v65: a fight entered from the map is waited for until it starts.
# Continues from main-v13's latest saved state; everything else is main-v13's.
PLANS["main-v14"] = {
    **PLANS["main-v13"],
    "area": "artifacts/entity-learning/main-v14",
    "train_prefix": "SP1RESH1FTA8EA",
    "continue_from": {"area": "artifacts/entity-learning/main-v13", "round": "latest"},
    "learning_rate_decay": {"to": 5e-5, "rounds": 100},
    "pick_pairs": {"remove": 6, "upgrade": 8},
    "potion_hold": True,
    "drink_elite_boss_share": 0.75,
    "boss_practice": "loss_rate",
    "own_fight_starts": {
        **PLANS["main-v13"]["own_fight_starts"],
        "boss": {"1": 6, "2": 12, "3": 4},
    },
    "rest_site_hp": {"at_least": 0.7, "share": 0.7},
    "console": "short",
    "ppo": {**PLANS["main-v13"]["ppo"], "learning_rate": 1.2e-4},
    # Game build v65 (docs/game-build-v65-combat-start.md): a fight entered from the map
    # is waited for until it starts, never taken for a finished one with its rewards.
    "game_build": GAME_BUILD_V65,
    "adapter": ADAPTER_V4,
}
# Short live check of main-v14: main-v13's latest state, two tiny rounds of 8 runs, so
# round 2 plays card-pick pairs, held drink pairs and weighted boss practice, and a tiny
# test panel. Nothing is promoted.
PLANS["control-v14"] = {
    **PLANS["control-v13"],
    "area": "artifacts/entity-learning/control-v14",
    "train_prefix": "SP1RESH1FTA8E2",
    "continue_from": {"area": "artifacts/entity-learning/main-v13", "round": "latest"},
    "branch_points": {"rest_site": 1, "card_selection": 1},
    "potion_pairs": {"drink": 2},
    "removal_pairs": 1,
    "pick_pairs": {"remove": 1, "upgrade": 1},
    "potion_hold": True,
    "drink_elite_boss_share": PLANS["main-v14"]["drink_elite_boss_share"],
    "boss_practice": "loss_rate",
    "rest_site_hp": PLANS["main-v14"]["rest_site_hp"],
    "console": "short",
    "learning_rate_decay": PLANS["main-v14"]["learning_rate_decay"],
    "ppo": PLANS["main-v14"]["ppo"],
    "game_build": PLANS["main-v14"]["game_build"],
    "adapter": PLANS["main-v14"]["adapter"],
}
# main-v14's two fixes (docs/entity-learning-v15.md), after its round 10 test:
# 1. Card-pick pairs compare two different cards: side 1 draws from the answers that
#    pick another card than side 0's (entity_policy.PickPairChooser), not another copy
#    of the same card (44 of 49 removal pairs tied in main-v14), at menus offering at
#    least two different cards. Upgrade pairs too (same defect).
# 2. A pair whose first answer the policy is certain of (probability 1 in float32; seen
#    at Act 3 map menus) no longer divides by zero: side 1 renormalizes over the rest,
#    or takes the rest's most likely answer (entity_policy.sample).
# Continues from main-v14's latest saved state and its learning-rate schedule (the
# cosine is not restarted); new training worlds; everything else is main-v14's.
PLANS["main-v15"] = {
    **PLANS["main-v14"],
    "area": "artifacts/entity-learning/main-v15",
    "train_prefix": "SP1RESH1FTA8E4",
    "continue_from": {"area": "artifacts/entity-learning/main-v14", "round": "latest"},
    "learning_rate_decay": {**PLANS["main-v14"]["learning_rate_decay"], "continue": True},
    "pick_distinct": True,
}
# Short live check of main-v15: main-v14's latest state, two tiny rounds of 8 runs with
# card-pick pairs of different cards. Nothing is promoted.
PLANS["control-v15"] = {
    **PLANS["control-v14"],
    "area": "artifacts/entity-learning/control-v15",
    "train_prefix": "SP1RESH1FTA8E3",
    "continue_from": {"area": "artifacts/entity-learning/main-v14", "round": "latest"},
    "learning_rate_decay": PLANS["main-v15"]["learning_rate_decay"],
    "pick_distinct": True,
}
# main-v16 (docs/entity-learning-v16.md), after main-v15's round 20 test: the fixed test
# has been flat near 29 for about 50 rounds, while training games got more random
# outside fights (entropy there 0.33 in main-v13, 0.42 in main-v15) and the critic's
# forecast of how runs end fell to about 0% explained. Four changes:
# 1. Entropy bonus outside fights 0.02 -> 0.007.
# 2. The critic has its own learning-rate schedule, from 3e-5 (it shared the player's).
# 3. Live settings (entity_tuning): a tuning.json in the run's area, read between rounds,
#    for both rate schedules, the three entropy bonuses, pair weight caps, pair counts,
#    run_lam, the update-size caps and boss practice. Every round records its values.
# 4. Critic accuracy reports: on this round's games before its update (unseen), by act,
#    floor band and menu kind, plus a sample before and after the update (seen).
# The player's schedule continues from main-v15's current rate down to 5e-5 over 50
# rounds. Continues from main-v15's latest saved state; new training worlds; the same
# 128 fixed test games.
LIVE_TUNING_V16 = {
    "learning_rate": {"start": "continue", "rounds": 50, "floor": 5e-5, "hold": False},
    "critic_learning_rate": {"start": 3e-5, "rounds": 50, "floor": 1.5e-5, "hold": False},
}
PLANS["main-v16"] = {
    **PLANS["main-v15"],
    "area": "artifacts/entity-learning/main-v16",
    "train_prefix": "SP1RESH1FTA8E6",
    "continue_from": {"area": "artifacts/entity-learning/main-v15", "round": "latest"},
    "learning_rate_decay": None,
    "ppo": {**PLANS["main-v15"]["ppo"], "entropy": 0.007},
    "live_tuning": LIVE_TUNING_V16,
    "critic_report": True,
}
# Short live check of main-v16: main-v15's latest state, two tiny rounds of 8 runs with
# live settings and the critic reports. Nothing is promoted.
PLANS["control-v16"] = {
    **PLANS["control-v15"],
    "area": "artifacts/entity-learning/control-v16",
    "train_prefix": "SP1RESH1FTA8E5",
    "continue_from": {"area": "artifacts/entity-learning/main-v15", "round": "latest"},
    "learning_rate_decay": None,
    "ppo": PLANS["main-v16"]["ppo"],
    "live_tuning": LIVE_TUNING_V16,
    "critic_report": True,
}
# main-v17 (docs/entity-learning-v17.md), after main-v16's first tests: training games
# recovered, but the critic still forecast about 5% of how runs end on games it had not
# seen (65% on games it had just fitted), so credit for choices outside fights stayed
# mostly noise. Three changes, all declared here and the first two live:
# 1. The critic learns in its own phase after the policy's update, from this round's
#    fights and an equal sample of choices outside fights from each of the last 6 rounds
#    (about 2,300 games instead of 384), and stops on held-back games (10% of each
#    round's runs) when they stop improving; it keeps its best weights.
# 2. Credit outside fights: per act, each floor's average result over recent rounds
#    stands in for the critic's values when the critic forecasts worse than it. The
#    critic's own targets stay at lambda 0.998 (close to the actual result). The policy's
#    credit range (run_lam) starts unchanged at 0.998; every round compares candidate
#    ranges and baselines with the pair results at the next round's starts, and run_lam
#    is lowered (live) only when a shorter range is clearly better.
# 3. The fixed test has 256 games: the same 128 and 128 more, so a test resolves about
#    1.4x finer; tests still pair game by game with main-v16's on the first 128.
# Continues from main-v16's latest saved state and both its rates; new training worlds.
LIVE_TUNING_V17 = {
    "learning_rate": {"start": "continue", "rounds": 30, "floor": 5e-5, "hold": False},
    "critic_learning_rate": {
        "start": "continue",
        "rounds": 30,
        "floor": 1.5e-5,
        "hold": False,
    },
}
PPO_V17 = {
    **PLANS["main-v16"]["ppo"],
    "critic_lam": 0.998,
    "floor_fallback": 1.0,
    "critic_epochs": 2,
    "critic_rounds": 6,
    "critic_holdout": 0.1,
    "critic_patience": 2,
}
PLANS["main-v17"] = {
    **PLANS["main-v16"],
    "area": "artifacts/entity-learning/main-v17",
    "train_prefix": "SP1RESH1FTA8E8",
    "continue_from": {"area": "artifacts/entity-learning/main-v16", "round": "latest"},
    "development_worlds": worlds("SP1RESH1FTA8ED", 1, 256, 4),
    "ppo": PPO_V17,
    "live_tuning": LIVE_TUNING_V17,
}
# Short live check of main-v17: main-v16's latest state, two tiny rounds of 8 runs with
# the critic's own phase, its history, the fallback and the credit check. Nothing is
# promoted.
PLANS["control-v17"] = {
    **PLANS["control-v16"],
    "area": "artifacts/entity-learning/control-v17",
    "train_prefix": "SP1RESH1FTA8E7",
    "continue_from": {"area": "artifacts/entity-learning/main-v16", "round": "latest"},
    "ppo": {**PPO_V17, "critic_rounds": 2},
    "live_tuning": LIVE_TUNING_V17,
}
# main-v18 (docs/entity-learning-v18.md), after main-v17's round 30 test. Its credit
# check found that no credit range predicts pair results from a single game, so choices
# outside fights learn mostly from the pairs. Five changes, all live:
# 1. Pairs carry their intended share: the pair weight cap 16 -> 25 (pairs were held to
#    5.8% of the learning outside fights instead of 10%).
# 2. Shop pairs at menus that sell something (``shop_pairs``): "buy" (two draws from the
#    policy, at a menu with two purchases or more) and "buy_or_not" (one side buys, the
#    other does anything else, credited against the critic like removal pairs). Most
#    old shop pairs compared leaving with opening the shop; those drop from 8 to 2.
# 3. Map pairs 4 -> 12 per round (about 10,300 map choices a round had 4 pairs).
# 4. Pairs at Ancients' offers (Neow and the later acts' Ancients), 4 per round, apart
#    from the other events (``ancient_pairs``).
# 5. Boss practice toward the Act 2 boss (68 of 255 test games ended there): starts per
#    act 6/12/4 -> 4/14/4.
# Continues from main-v17's latest saved state and both its rates (main-v17's schedules,
# 30 more rounds from where they are); new training worlds; the same 256 fixed test games.
PPO_V18 = {**PPO_V17, "branch_weight_cap": 25.0}
PLANS["main-v18"] = {
    **PLANS["main-v17"],
    "area": "artifacts/entity-learning/main-v18",
    "train_prefix": "SP1RESH1FTA8E9",
    "continue_from": {"area": "artifacts/entity-learning/main-v17", "round": "latest"},
    "ppo": PPO_V18,
    "branch_points": {
        **PLANS["main-v17"]["branch_points"],
        "shop_inventory": 2,
        "map_navigation": 12,
    },
    "shop_pairs": {"buy": 6, "buy_or_not": 6},
    "ancient_pairs": 4,
    "own_fight_starts": {
        **PLANS["main-v17"]["own_fight_starts"],
        "boss": {"1": 4, "2": 14, "3": 4},
    },
}
# Short live check of main-v18: main-v17's latest state, two tiny rounds of 8 runs with
# both shop pairs and Ancient pairs. Nothing is promoted.
PLANS["control-v18"] = {
    **PLANS["control-v17"],
    "area": "artifacts/entity-learning/control-v18",
    "train_prefix": "SP1RESH1FTA8E1",
    "continue_from": {"area": "artifacts/entity-learning/main-v17", "round": "latest"},
    "ppo": {**PPO_V18, "critic_rounds": 2},
    "branch_points": {**PLANS["control-v17"]["branch_points"], "map_navigation": 1},
    "shop_pairs": {"buy": 2, "buy_or_not": 2},
    "ancient_pairs": 2,
}
# main-v19 (docs/entity-learning-v19.md), after main-v18's round 50 test. The Act 2 boss
# ended most lost test games (Crusher and Rocket won 35% in training), the player's
# updates used about a quarter of their allowed size at the floor rate 5e-5, the critic
# explained about 20% of results outside fights, card removal was never chosen, and
# about half the deck-choice pairs played to the end of the game tied. Nine changes:
# 1. Boss practice: Act 2 boss starts get 5 tries each (Acts 1 and 3: 2), drawn by loss
#    rate with Crusher and Rocket weighted x2; each try's fight steps also learn from
#    its result against the other tries' mean (practice_group_mix 0.5).
# 2. Every practice fight's own result is saved (practice/rNNNN.jsonl.gz).
# 3. The player's learning rate jumps to 1e-4 and decays slowly (cosine to 5e-5 over 60
#    rounds).
# 4. The critic's own phase also learns from Ironclad A8-A10 human games (Spire Codex
#    v0.111.0 export, entity_human), checked on held-back own games as before; it starts
#    when the examples file is built from this run's own map menus (``human_templates``).
# 5. Deck-choice pairs are scored after the next elite or boss fight plus the critic's
#    value there, and stop there (``scored_pairs``).
# 6. More trying outside fights: entropy 0.007 -> 0.01, and training runs open the
#    shop's card removal at least 5% of the time when offered (``explore_removal``).
# 7. About twice the deck-choice pairs; ordinary pairs that tie are left out.
# 8. Keep-for-the-boss potion pairs: drink now, or keep that potion through the next
#    boss fight (``potion_pairs.save``).
# 9. Rest-or-Smith pairs at campfires at 70% HP or more (``rest_pairs``).
# Continues from main-v18's latest saved state; new training worlds; the same 256 tests.
LIVE_TUNING_V19 = {
    "learning_rate": {"start": 1e-4, "rounds": 60, "floor": 5e-5, "hold": False},
    "critic_learning_rate": LIVE_TUNING_V17["critic_learning_rate"],
}
PPO_V19 = {
    **PPO_V18,
    "entropy": 0.01,
    "practice_group_mix": 0.5,
    "drop_tied_pairs": True,
    "human_share": 0.5,
}
SCORED_PAIRS_V19 = [
    "ancient_event",
    "card_reward_selection",
    "card_selection",
    "pick_remove",
    "pick_upgrade",
    "relic_choice",
    "removal",
    "rest_or_smith",
    "rest_site",
    "shop_buy",
    "shop_buy_or_not",
]
HUMAN_EXAMPLES_V1 = "artifacts/human-runs/critic-examples-v1.pkl"
# main-v27: every eligible human run, with next elite/boss targets (entity_human v2), and
# the shadow critic's pretrained starting weights (entity_shadow pretrain).
HUMAN_EXAMPLES_V2 = "artifacts/human-runs/critic-examples-v2.pkl"
SHADOW_START_V27 = "artifacts/entity-learning/shadow-start-v27.pt"
PLANS["main-v19"] = {
    **PLANS["main-v18"],
    "area": "artifacts/entity-learning/main-v19",
    "train_prefix": "SP1RESH1FTA8F2",
    "continue_from": {"area": "artifacts/entity-learning/main-v18", "round": "latest"},
    "ppo": PPO_V19,
    "live_tuning": LIVE_TUNING_V19,
    "branch_points": {
        **PLANS["main-v18"]["branch_points"],
        "card_reward_selection": 32,
        "card_selection": 12,
    },
    "pick_pairs": {"remove": 12, "upgrade": 16},
    "potion_pairs": {"drink": 8, "discard": 6, "save": 6},
    "shop_pairs": {"buy": 12, "buy_or_not": 12},
    "removal_pairs": 16,
    "rest_pairs": 8,
    "own_fight_starts": {
        **PLANS["main-v18"]["own_fight_starts"],
        "boss": {"1": 3, "2": 12, "3": 3},
    },
    "boss_attempts": {"1": 2, "2": 5, "3": 2},
    "boss_focus": {"act2:CRUSHER+ROCKET": 2.0},
    "scored_pairs": SCORED_PAIRS_V19,
    "explore_removal": 0.05,
    "practice_log": True,
    "human_templates": True,
    "human_examples": HUMAN_EXAMPLES_V1,
}
# Short live check of main-v19: main-v18's latest state, two tiny rounds of 8 runs with
# repeated boss tries, scored deck pairs, keep-for-the-boss and rest pairs, the removal
# exploration (raised so a tiny round meets it), the practice log and templates.
PLANS["control-v19"] = {
    **PLANS["control-v18"],
    "area": "artifacts/entity-learning/control-v19",
    "train_prefix": "SP1RESH1FTA8F1",
    "continue_from": {"area": "artifacts/entity-learning/main-v18", "round": "latest"},
    "ppo": {**PPO_V19, "critic_rounds": 2},
    "live_tuning": LIVE_TUNING_V19,
    "potion_pairs": {"drink": 1, "save": 2},
    "removal_pairs": 1,
    "rest_pairs": 2,
    "own_fight_starts": {**PLANS["control-v18"]["own_fight_starts"], "boss": {"1": 1, "2": 2}},
    "boss_attempts": {"1": 2, "2": 3},
    "boss_focus": PLANS["main-v19"]["boss_focus"],
    "scored_pairs": SCORED_PAIRS_V19,
    "explore_removal": 0.3,
    "practice_log": True,
    "human_templates": True,
    "human_examples": HUMAN_EXAMPLES_V1,
}
# main-v20 (docs/entity-learning-v20.md), after main-v19's round 20 test. About 80% of
# repeated boss starts taught nothing, because every try lost (or every try won) and a
# loss counted the same however close it came; the tries also played nearly the same
# moves. Outside fights, the campfire and card-skip choices were furthest from human play
# (Smith 0-39% vs humans' 70-92% at 40% HP or more; card skips 5.5% vs 21%). Changes:
# 1. A lost practice try is credited with the boss fight's reward in proportion to the
#    share of the boss's HP it removed (``practice_close``), in its practice group only;
#    a win keeps counting above every loss, and a win with more HP above one with less.
# 2. Repeated boss tries draw at a sampling temperature 1.5 (``boss_temperature``), so
#    the tries test different plans. Everything else keeps the policy's own randomness.
# 3. Rest-or-Smith pairs (and ordinary campfire pairs) from 40% HP, not 70%, judged at
#    the end of the act instead of the next elite or boss (``act_end_pairs``).
# 4. Potions at every fight, start and end, in the run summaries and choice logs.
# 5. Human games teach the critic's side predictions only (run floor and win), never its
#    main value (``human_value`` False), at ``human_share`` 0.5 again.
# 6. Skip-or-take card-reward pairs (``skip_pairs``, 12 a round), judged at the end of the
#    act.
# Continues from main-v19's latest saved state and both its rates; new training worlds;
# the same 256 fixed tests.
LIVE_TUNING_V20 = {
    "learning_rate": {"start": "continue", "rounds": 40, "floor": 5e-5, "hold": False},
    "critic_learning_rate": LIVE_TUNING_V17["critic_learning_rate"],
}
PPO_V20 = {
    **PPO_V19,
    "practice_close": 1.0,
    "human_value": False,
}
SCORED_PAIRS_V20 = [m for m in SCORED_PAIRS_V19 if m not in ("rest_or_smith", "rest_site")]
ACT_END_PAIRS_V20 = ["rest_or_smith", "rest_site", "skip_or_take"]
PLANS["main-v20"] = {
    **PLANS["main-v19"],
    "area": "artifacts/entity-learning/main-v20",
    "train_prefix": "SP1RESH1FTA8F4",
    "continue_from": {"area": "artifacts/entity-learning/main-v19", "round": "latest"},
    "ppo": PPO_V20,
    "live_tuning": LIVE_TUNING_V20,
    "rest_site_hp": {"at_least": 0.4, "share": 0.7},
    "scored_pairs": SCORED_PAIRS_V20,
    "act_end_pairs": ACT_END_PAIRS_V20,
    "skip_pairs": 12,
    "boss_temperature": 1.5,
}
# Short live check of main-v20: main-v19's latest state, two tiny rounds of 8 runs with
# close-scored and tempered boss tries, skip-or-take and low-HP rest pairs judged at the
# act's end, potions per fight and side-only human examples. Nothing is promoted.
PLANS["control-v20"] = {
    **PLANS["control-v19"],
    "area": "artifacts/entity-learning/control-v20",
    "train_prefix": "SP1RESH1FTA8F3",
    "continue_from": {"area": "artifacts/entity-learning/main-v19", "round": "latest"},
    "ppo": {**PPO_V20, "critic_rounds": 2},
    "live_tuning": LIVE_TUNING_V20,
    "rest_site_hp": PLANS["main-v20"]["rest_site_hp"],
    "scored_pairs": SCORED_PAIRS_V20,
    "act_end_pairs": ACT_END_PAIRS_V20,
    "skip_pairs": 2,
    "boss_temperature": PLANS["main-v20"]["boss_temperature"],
}
# main-v21 (docs/entity-learning-v21.md), after main-v20's round 30 test. About 22% of all
# pairs tied, mostly because every death scored the same however close it came; deck
# choices were judged at the act's end, where a death wiped out their differences; and
# lost Act 2 boss fights had often removed most of the boss's HP. Changes:
# 1. Every death in a fight (runs, practice fights, both sides of every pair) is credited
#    with the fight's declared reward times how close it came: the share of the enemies'
#    HP removed, then turns survived to break ties (``death_credit``, entity_ppo). It
#    replaces main-v20's practice-only closeness credit (``practice_close`` 0).
# 2. Wins keep scoring by the player's HP left; enemy HP only, no other fixed points.
# 3. The critic also predicts the share of the enemies' HP left when each fight ends
#    (one extra side output, ``critic_extra_heads``).
# 4. Deck-choice pairs (card picks, skip or take, rest or Smith, campfire pairs) are
#    played to the end of the game and scored half at the menu after their next elite or
#    boss fight and half at the game's end (``two_point_pairs``, ``two_point_split``,
#    both live). Skip-or-take pairs: 12 -> 48 a round.
# 5. Reports count tied pairs apart (both died, or the same state) and give each grouped
#    answer's signed result gap; tests report each boss's win rate and the boss HP left in
#    lost boss fights, also paired game by game with the earlier test.
# 6. More Act 2 boss practice: 18 starts a round (was 12), Crusher and Rocket weighted x3.
# Randomness is unchanged. Continues from main-v20's latest saved state and both its
# rates; new training worlds; the same 256 fixed tests.
LIVE_TUNING_V21 = {
    "learning_rate": {"start": "continue", "rounds": 40, "floor": 5e-5, "hold": False},
    "critic_learning_rate": LIVE_TUNING_V17["critic_learning_rate"],
}
PPO_V21 = {
    **PPO_V20,
    "practice_close": 0.0,
    "death_credit": 1.0,
    "two_point_split": 0.5,
}
TWO_POINT_PAIRS_V21 = ["card_reward_selection", "rest_or_smith", "rest_site", "skip_or_take"]
SCORED_PAIRS_V21 = [m for m in SCORED_PAIRS_V20 if m not in TWO_POINT_PAIRS_V21]
PLANS["main-v21"] = {
    **PLANS["main-v20"],
    "area": "artifacts/entity-learning/main-v21",
    "train_prefix": "SP1RESH1FTA8F6",
    "continue_from": {"area": "artifacts/entity-learning/main-v20", "round": "latest"},
    "ppo": PPO_V21,
    "live_tuning": LIVE_TUNING_V21,
    "scored_pairs": SCORED_PAIRS_V21,
    "act_end_pairs": [],
    "two_point_pairs": TWO_POINT_PAIRS_V21,
    "skip_pairs": 48,
    "own_fight_starts": {
        **PLANS["main-v20"]["own_fight_starts"],
        "boss": {"1": 3, "2": 18, "3": 3},
    },
    "boss_focus": {"act2:CRUSHER+ROCKET": 3.0},
    "critic_extra_heads": 1,
    "boss_report": True,
}
# Short live check of main-v21: main-v20's latest state, two tiny rounds of 8 runs with
# death credit everywhere, the critic's enemy-HP output, two-point deck pairs played to
# the game's end and the new pair and test reports. Nothing is promoted.
PLANS["control-v21"] = {
    **PLANS["control-v20"],
    "area": "artifacts/entity-learning/control-v21",
    "train_prefix": "SP1RESH1FTA8F5",
    "continue_from": {"area": "artifacts/entity-learning/main-v20", "round": "latest"},
    "ppo": {**PPO_V21, "critic_rounds": 2},
    "live_tuning": LIVE_TUNING_V21,
    "scored_pairs": SCORED_PAIRS_V21,
    "act_end_pairs": [],
    "two_point_pairs": TWO_POINT_PAIRS_V21,
    "skip_pairs": 2,
    "boss_focus": PLANS["main-v21"]["boss_focus"],
    "critic_extra_heads": 1,
    "boss_report": True,
}
# Each round's finished games are saved as they return, so a stopped main-v21 continues
# its stopped round instead of playing a new one (entity_round_games). Learning, games
# and records are otherwise unchanged; added between rounds 24 and 25.
PLANS["main-v21"]["game_journal"] = True
# Kill-and-resume check of saved games: main-v21's latest state (read only), four tiny
# rounds on new worlds. The check stops it on purpose after a round's games are saved
# and before its update is, then reruns the same command. Nothing is promoted.
PLANS["control-journal-v1"] = {
    **PLANS["control-v21"],
    "area": "artifacts/entity-learning/control-journal-v1",
    "train_prefix": "SP1RESH1FTA8F7",
    "rounds": 4,
    "continue_from": {"area": "artifacts/entity-learning/main-v21", "round": "latest"},
    "game_journal": True,
}
# main-v22 (docs/entity-learning-v22.md): main-v21 with every pair outside fights scored
# at two points (``two_point_pairs``): half at the menu after its next elite or boss fight,
# half at the game's end.
# 1. Choices that last the whole run (upgrades, removals, Ancient offers, shop buys and
#    buy-or-not, event card picks) were scored at the next elite or boss alone; they now
#    play to the game's end and also take its result.
# 2. Choices scored at the game's end alone (the map, events, reward claims, opening the
#    shop) also take the early score; they already played to the end.
# 3. Ancient offer pairs: 4 -> 12 a round. The boss-relic menu ("relic_choice") is not
#    in this game (Ancients take its place): its 4 unfilled branch points are removed.
# 4. Smith-or-Rest pairs record the card the Smith side upgraded (reports only).
# Potion pairs keep their own scoring. Randomness is unchanged. Continues from main-v21's
# latest saved state at its held learning rate 7.5e-5 (held); new training worlds; the
# same 256 fixed tests.
LIVE_TUNING_V22 = {
    "learning_rate": {"start": "continue", "rounds": 40, "floor": 5e-5, "hold": True},
    "critic_learning_rate": LIVE_TUNING_V21["critic_learning_rate"],
}
RUN_END_PAIRS_V22 = ["event_option", "map_navigation", "reward_claim", "shop_inventory"]
TWO_POINT_PAIRS_V22 = sorted(
    {*TWO_POINT_PAIRS_V21, *SCORED_PAIRS_V21, *RUN_END_PAIRS_V22} - {"relic_choice"}
)
BRANCH_POINTS_V22 = {
    k: v for k, v in PLANS["main-v21"]["branch_points"].items() if k != "relic_choice"
}
PLANS["main-v22"] = {
    **PLANS["main-v21"],
    "area": "artifacts/entity-learning/main-v22",
    "train_prefix": "SP1RESH1FTA8F8",
    "continue_from": {"area": "artifacts/entity-learning/main-v21", "round": "latest"},
    "live_tuning": LIVE_TUNING_V22,
    "scored_pairs": [],
    "two_point_pairs": TWO_POINT_PAIRS_V22,
    "branch_points": BRANCH_POINTS_V22,
    "ancient_pairs": 12,
}
# Short live check of main-v22: main-v21's latest state, two tiny rounds with every
# pair outside fights scored at two points. Nothing is promoted.
PLANS["control-v22"] = {
    **PLANS["control-v21"],
    "area": "artifacts/entity-learning/control-v22",
    "train_prefix": "SP1RESH1FTA8F9",
    "continue_from": {"area": "artifacts/entity-learning/main-v21", "round": "latest"},
    "live_tuning": LIVE_TUNING_V22,
    "scored_pairs": [],
    "two_point_pairs": TWO_POINT_PAIRS_V22,
    "branch_points": {
        k: v for k, v in PLANS["control-v21"]["branch_points"].items() if k != "relic_choice"
    },
    "game_journal": True,
}
# main-v23 (docs/entity-learning-v23.md): main-v22 with campfire pairs whose Smith side
# finishes its upgrade (``smith_commit``): after answering Smith at the pair's campfire,
# its card menus draw from the policy over the answers that do not cancel, so every
# Smith-or-Rest pair compares a real upgrade (the policy's card) with resting. In
# main-v22, 14 of 71 Smith sides cancelled and rested, comparing two rests under the
# label Smith. Nothing else changes. Continues from main-v22's round 20 state at its
# held rate; new training worlds; the same 256 fixed tests.
PLANS["main-v23"] = {
    **PLANS["main-v22"],
    "area": "artifacts/entity-learning/main-v23",
    "train_prefix": "SP1RESH1FTA8FA",
    "continue_from": {"area": "artifacts/entity-learning/main-v22", "round": "latest"},
    "smith_commit": True,
    # Side games start from their source game's room-entry saves (entity_save_start): the
    # same games and records, fewer replayed screens. Taken up at a round boundary.
    "save_starts": True,
}
# Short live check of main-v23: main-v22's latest state, two tiny rounds with more
# campfire pairs. Nothing is promoted.
PLANS["control-v23"] = {
    **PLANS["control-v22"],
    "area": "artifacts/entity-learning/control-v23",
    "train_prefix": "SP1RESH1FTA8FB",
    "continue_from": {"area": "artifacts/entity-learning/main-v22", "round": "latest"},
    "rest_pairs": 4,
    "smith_commit": True,
}
# Short live check of save starts before main-v23 takes them up: control-v23 with
# save_starts. Its second round's side games come from its first round's games, so they
# start from saves. Nothing is promoted.
PLANS["control-v23s"] = {
    **PLANS["control-v23"],
    "area": "artifacts/entity-learning/control-v23s",
    "train_prefix": "SP1RESH1FTA8FC",
    "save_starts": True,
}
# main-v24 (docs/entity-learning-v24.md): main-v23 with a larger share of the policy
# loss outside fights for pair decisions (``branch_share`` 0.1 -> 0.3; both weight caps
# 25/32 -> 64 so the share is not cut short), live in ``tuning.json``. Over main-v23's
# first 26 rounds, the credit an ordinary game gave a choice outside fights agreed in
# sign with that choice's own pair result 51% of the time (correlation 0.05, 4,478
# starts), while pairs, which compare two answers from one menu on shared draws, took
# 8.6% of that loss. Pair counts, scoring, randomness and every other setting are
# unchanged. Continues from main-v23's latest saved state at its held rate 7.5e-5; new
# training worlds; the same 256 fixed tests.
PAIR_SHARE_V24 = {"branch_share": 0.3, "branch_weight_cap": 64.0, "group_weight_cap": 64.0}
PPO_V24 = {**PLANS["main-v23"]["ppo"], **PAIR_SHARE_V24}
PLANS["main-v24"] = {
    **PLANS["main-v23"],
    "area": "artifacts/entity-learning/main-v24",
    "train_prefix": "SP1RESH1FTA8FD",
    "continue_from": {"area": "artifacts/entity-learning/main-v23", "round": "latest"},
    "ppo": PPO_V24,
    "live_branch_share": True,
}
# Short live check of main-v24: main-v23's latest state, two tiny rounds from saves with
# the larger pair share. Nothing is promoted.
PLANS["control-v24"] = {
    **PLANS["control-v23s"],
    "area": "artifacts/entity-learning/control-v24",
    "train_prefix": "SP1RESH1FTA8FE",
    "continue_from": {"area": "artifacts/entity-learning/main-v23", "round": "latest"},
    "ppo": {**PLANS["control-v23s"]["ppo"], **PAIR_SHARE_V24},
    "live_branch_share": True,
}
# main-v25 (docs/entity-learning-v25.md): main-v24 with pairs that compare real
# choices and more of them where play was weakest. A removal pair's removing side
# finishes its removal, as a Smith side finishes its upgrade (``finish_removals``; so do
# training runs that take the shop's removal). Card-pick pairs (which card to remove,
# upgrade or take at a card menu) compare two different real cards, with no cancel side
# (``real_card_pairs``). Shop "which item" pairs compare two purchases (``buy_vs_buy``;
# buy-or-leave pairs stay). Rest and removal pairs play three sides (``three_way``): Rest,
# Smith one card, Smith another; or no removal, removing one card, removing another. Rest
# pairs start at 70% HP or more (``rest_pair_hp``; main-v24's came from 40%). Rest and
# removal comparisons are about 4x main-v24's (16 and 32 three-way pairs: each compares its
# group and, between the two cards, a card pair), paid for by the pair kinds that taught
# least (skip, card reward, reward claim, shop menu, potion discard and keep), so the
# round plays about the same number of side games. Each pair type gets its own weight
# (``type_weights``). Act 3 boss practice grows from Act 1's (boss starts 3/18/3 ->
# 2/18/5). Scoring, the pair share and every other setting are unchanged. Continues from
# main-v24's latest saved state at its held rate 7.5e-5; new training worlds; the same 256
# fixed tests.
PPO_V25 = {**PPO_V24, "type_weights": True}
V25_FLAGS = {
    "finish_removals": True,
    "real_card_pairs": True,
    "buy_vs_buy": True,
    "three_way": ["remove", "rest"],
    "rest_pair_hp": 0.7,
}
PLANS["main-v25"] = {
    **PLANS["main-v24"],
    **V25_FLAGS,
    "area": "artifacts/entity-learning/main-v25",
    "train_prefix": "SP1RESH1FTA8FF",
    "continue_from": {"area": "artifacts/entity-learning/main-v24", "round": "latest"},
    "ppo": PPO_V25,
    "branch_points": {
        **PLANS["main-v24"]["branch_points"],
        "card_reward_selection": 24,
        "reward_claim": 0,
        "shop_inventory": 0,
    },
    "potion_pairs": {**PLANS["main-v24"]["potion_pairs"], "discard": 4, "save": 4},
    "skip_pairs": 24,
    "rest_pairs": 16,
    "removal_pairs": 32,
    "own_fight_starts": {
        **PLANS["main-v24"]["own_fight_starts"],
        "boss": {**PLANS["main-v24"]["own_fight_starts"]["boss"], "1": 2, "3": 5},
    },
}
# Short live check of main-v25: main-v24's latest state, two tiny rounds from saves with
# the three-way, real-card and buy-vs-buy pairs and per-type weights. Nothing is promoted.
PLANS["control-v25"] = {
    **PLANS["control-v24"],
    **V25_FLAGS,
    "area": "artifacts/entity-learning/control-v25",
    "train_prefix": "SP1RESH1FTA8FG",
    "continue_from": {"area": "artifacts/entity-learning/main-v24", "round": "latest"},
    "ppo": {**PLANS["control-v24"]["ppo"], "type_weights": True},
    "rest_pairs": 3,
    "removal_pairs": 3,
}
# main-v26 (docs/entity-learning-v26.md): main-v25 with pair comparisons that share their
# luck and are scored like for like. After a branch's first answer, each side's draws are
# keyed by the situation (act, floor, menu kind, combat round and the draw's count there)
# instead of a running count (``situated_draws``): main-v25's sides drifted onto unrelated
# luck as soon as one took an extra step (a Smith's card pick, a removal's confirmation),
# which roughly doubled a comparison's noise; now they line up again at the next floor or
# fight turn. Map pairs are scored after their next boss fight, the same fight on both
# sides (``map_mark_boss``). A max-HP change is paid (``max_hp_reward``: one max HP is worth
# one HP at 80 max HP); the HP share alone scored gains at full HP as nothing. Save starts
# skip rooms with the Crystal Sphere event (its loaded save fails at the options; 96% of
# fallbacks), and earlier rounds' save-start failure game logs are deleted, keeping what
# failed (``tidy_save_failures``). Continues from main-v25's latest saved state; new
# training worlds; the same 256 fixed tests.
PPO_V26 = {**PPO_V25, "max_hp_reward": 0.1 / 80}
V26_FLAGS = {
    "situated_draws": True,
    "map_mark_boss": True,
    "tidy_save_failures": True,
}
PLANS["main-v26"] = {
    **PLANS["main-v25"],
    **V26_FLAGS,
    "area": "artifacts/entity-learning/main-v26",
    "train_prefix": "SP1RESH1FTA8FH",
    "continue_from": {"area": "artifacts/entity-learning/main-v25", "round": "latest"},
    "ppo": PPO_V26,
}
# Short live check of main-v26: main-v25's latest state, two tiny rounds from saves with
# situated draws, boss-marked map pairs and the max-HP reward. Nothing is promoted.
PLANS["control-v26"] = {
    **PLANS["control-v25"],
    **V26_FLAGS,
    "area": "artifacts/entity-learning/control-v26",
    "train_prefix": "SP1RESH1FTA8FI",
    "continue_from": {"area": "artifacts/entity-learning/main-v25", "round": "latest"},
    "ppo": {**PLANS["control-v25"]["ppo"], "max_hp_reward": 0.1 / 80},
}
# main-v27 (docs/entity-learning-v27.md): main-v26 with its comparison bugs fixed, the
# update's size measured per level, and a shadow critic learning beside the critic.
# 1. Since main-v24/v25 the update's size was measured with every step's loss weight, and a
#    pair step counts up to 64 times, so most updates stopped after one pass (44 instead
#    of about 88 updates; fight KL about 0.006 against v21-v23's 0.010). Now each level's
#    plain mean KL is checked: fights against ``target_kl`` 0.03 and choices outside
#    fights against ``big_picture_target_kl`` 0.1 (``kl_measure`` "levels"; both live).
# 2. A skip pair's skip side can no longer reopen the card reward it skipped from the
#    reward list (``no_reclaim``; main-v26's often did, so both sides played the same
#    game). Runs and tests report reopened rewards and a skip rate counting each reward once.
# 3. Campfire pairs compare Rest with Smith only (``smith_only``: the other side no longer
#    drinks or discards a potion and rests, or takes a relic's option) and are scored after
#    the next boss fight, the same fight on both sides (``campfire_mark_boss``), like maps.
# 4. A shadow critic (``shadow_critic``, entity_shadow): started from the critic, pretrained
#    on every eligible human run (``shadow_start``), then fine-tuned each round on the
#    choices outside fights; it also predicts the next elite or boss fight's result. Its
#    answer scores are trained on pair results as a which-is-better head. Reports only
#    until switched in live (``credit_critic`` "shadow", ``pair_head_mix`` above 0): its
#    credit check beside the critic's, the head's winner agreement on new pairs, and both
#    critics' value change with 10% more HP. Continues from main-v26's latest saved state;
#    new training worlds; the same 256 fixed tests.
PPO_V27 = {
    **PPO_V26,
    "kl_measure": "levels",
    "target_kl": 0.03,
    "big_picture_target_kl": 0.1,
    "credit_critic": "main",
    "pair_head_mix": 0.0,
    "shadow_epochs": 1,
    "shadow_patience": 4,
}
V27_FLAGS = {
    "no_reclaim": True,
    "smith_only": True,
    "campfire_mark_boss": True,
    "shadow_critic": True,
    "shadow_start": SHADOW_START_V27,
}
PLANS["main-v27"] = {
    **PLANS["main-v26"],
    **V27_FLAGS,
    "area": "artifacts/entity-learning/main-v27",
    "train_prefix": "SP1RESH1FTA8FJ",
    "continue_from": {"area": "artifacts/entity-learning/main-v26", "round": "latest"},
    "ppo": PPO_V27,
}
# Short live check of main-v27: main-v26's latest state, two tiny rounds from saves with
# the per-level update check, the skip and campfire fixes and the shadow critic. Nothing
# is promoted.
PLANS["control-v27"] = {
    **PLANS["control-v26"],
    **V27_FLAGS,
    "area": "artifacts/entity-learning/control-v27",
    "train_prefix": "SP1RESH1FTA8FK",
    "continue_from": {"area": "artifacts/entity-learning/main-v26", "round": "latest"},
    "ppo": {**PLANS["control-v26"]["ppo"], **{k: PPO_V27[k] for k in PPO_V27 if k not in PPO_V26}},
    "skip_pairs": 4,
}
# main-v28 (docs/entity-learning-v28.md): main-v27 with the Smith's cancel compared in pairs,
# behaviour alarms, a favourites report, no shadow critic, started from main-v24 round 40.
# 1. Cancel-or-upgrade pairs at the card menu after a campfire's Smith (``cancel_pairs``,
#    group "cancel", menu "upgrade_or_cancel"): side 0 cancels, side 1 upgrades a card the
#    policy picks among the cards, credited like the Smith-only campfire pairs and scored
#    after the next boss fight on both sides. Since main-v22 the campfire pairs' Smith sides
#    could not cancel, so this menu's Cancel was learned only from ordinary games (through
#    the critic), and it drifted to every time: main-v26 from round 19 and all of main-v27
#    upgraded no card at any Smith. The model still makes the choice; the pairs teach it.
# 2. Behaviour alarms (``behaviour_alarms``, reports only): each round and test compares
#    Smith upgrades, Smith choices, card skips, removals opened and boss potions used with
#    the run's first round (first test) and prints ALERT lines.
# 3. Favourites (reports only): per pair kind, how often the answer the policy preferred
#    won its pair (at card rewards, card-against-card pairs apart).
# 4. No shadow critic (main-v27's did not beat the critic): about 3-14 minutes a round and
#    some memory saved. The per-level update check stays live (``live_kl_levels``).
# 5. Starts from main-v24 round 40 (best tests: 32.72 over four; every later run tested
#    lower, and main-v26/v27's weights cancel every upgrade). main-v24's trainer state was
#    compacted, so the start takes its playing network from the weights main-v24 saved for
#    round 41 (round 39's update: the round-40 one only lived in the trainer state) and its
#    EMA from the round-40 test file, the critic from main-v27 round 16
#    (``weights_start``). New training worlds; the same 256 fixed tests.
V28_START = {
    "area": "artifacts/entity-learning/main-v24",
    "round": 40,
    "weights": {
        "model": "weights/play-r0041.pt",
        "model_id": "sha256:eb622b15384e9198586f51174a5d6d580be29f0060c148504214dc84fcfca752",
        "ema": "weights/ema-r0040.pt",
        "ema_id": "sha256:236fcf6d3746975eca543b1d9b2c5d6c9f4a018b09ccf7e3501d2fbdff60347d",
    },
    "state_from": {"area": "artifacts/entity-learning/main-v27", "round": 16},
}
V28_FLAGS = {
    "cancel_pairs": 16,
    "behaviour_alarms": True,
    "shadow_critic": False,
    "shadow_start": None,
    "live_kl_levels": True,
}
PLANS["main-v28"] = {
    **PLANS["main-v27"],
    **V28_FLAGS,
    "area": "artifacts/entity-learning/main-v28",
    "train_prefix": "SP1RESH1FTA8FL",
    "continue_from": V28_START,
    "two_point_pairs": sorted([*PLANS["main-v27"]["two_point_pairs"], "upgrade_or_cancel"]),
}
# Short live check of main-v28: the same start, two tiny rounds with cancel pairs, alarms
# and favourites, no shadow critic. Nothing is promoted.
PLANS["control-v28"] = {
    **PLANS["control-v27"],
    **V28_FLAGS,
    "area": "artifacts/entity-learning/control-v28",
    "train_prefix": "SP1RESH1FTA8FM",
    "continue_from": V28_START,
    "two_point_pairs": PLANS["main-v28"]["two_point_pairs"],
    "cancel_pairs": 4,
}
# main-v29 (docs/entity-learning-v29.md): main-v28 continued from its latest round, with what
# its review found repaired. Nothing new is taught.
# 1. A choice a fight asks for before its first turn counts as inside it (``fight_rule``,
#    entity_fight): its credit ends with the fight.
# 2. Game build v66: Lord's Parasol finishes its purchases before the player acts.
# 3. Pairs teach only when every side finished what it began (``finished_pairs_only``).
# 4. Behaviour alarms read what the policy wants where training forces draws, and speak up
#    about anything it almost never does (the code of ``behaviour_rates``).
# 5. Files: the run retires main-v27, which it replaces, and drops its own old game logs
#    (``keep_probe_rounds``). A paused run that nobody retired is never touched.
V29_FLAGS = {
    "fight_rule": "combat_owner_v1",
    "game_build": GAME_BUILD_V66,
    "adapter": ADAPTER_V5,
    "keep_probe_rounds": 6,
}
V29_START = {"area": "artifacts/entity-learning/main-v28", "round": "latest"}
PLANS["main-v29"] = {
    **PLANS["main-v28"],
    **V29_FLAGS,
    "area": "artifacts/entity-learning/main-v29",
    "train_prefix": "SP1RESH1FTA8FN",
    "continue_from": V29_START,
    "replaces": ["main-v27"],
    "control_run": "control-v29",
    "ppo": {**PLANS["main-v28"]["ppo"], "finished_pairs_only": True},
}
# Short live check of main-v29: the same start, two tiny rounds. Nothing is promoted.
PLANS["control-v29"] = {
    **PLANS["control-v28"],
    **V29_FLAGS,
    "area": "artifacts/entity-learning/control-v29",
    "train_prefix": "SP1RESH1FTA8FO",
    "continue_from": V29_START,
    "ppo": {**PLANS["control-v28"]["ppo"], "finished_pairs_only": True},
}
# main-v30 (docs/entity-learning-v30.md): main-v29 continued, with the way comparisons teach
# replaced and limits on how certain, and how fast, choices outside fights become.
# 1. A pair pushes the margin between its two answers directly, on one scale for every pair
#    and with a fixed largest size (``direct_pairs``, entity_direct); no per-type scaling.
# 2. Outside fights, an answer past 99% is pushed back, and so is one that moved by more
#    than a factor e in one round (``certainty_weight``, ``move_weight``).
# 3. Test Subject's later forms count as HP still standing (``enemy_hp_rule``).
# 4. An ordinary card-reward pair's Skip side cannot reopen the reward (``no_reclaim_all``).
# 5. Game build v67: two threads can no longer break the host's queue.
# 6. Map, campfire, event and card-menu pairs draw no potion answer (``no_potion_pairs``).
# 7. Every test's averaged weights are kept (``keep_ema_every``).
# 8. A test cut off by a stop is played again on restart (``rerun_missing_tests``).
V30_FLAGS = {
    "enemy_hp_rule": "all_forms_v1",
    "no_reclaim_all": True,
    "no_potion_pairs": True,
    "game_build": GAME_BUILD_V67,
    "adapter": ADAPTER_V6,
    "rerun_missing_tests": True,
    # The pairs' weight and the two limits are live; the pair share no longer applies.
    "live_pair_limits": True,
    "live_branch_share": False,
}
V30_PPO = {
    "direct_pairs": True,
    "type_weights": False,
    "pair_weight": 12.0,
    "pair_gap_clip": 3.0,
    "certainty_weight": 0.02,
    "certainty_cap": 0.99,
    "move_weight": 4.0,
    "move_limit": 1.0,
    "ratio_cap": 10.0,
}
V30_START = {"area": "artifacts/entity-learning/main-v29", "round": "latest"}
PLANS["main-v30"] = {
    **PLANS["main-v29"],
    **V30_FLAGS,
    "area": "artifacts/entity-learning/main-v30",
    "train_prefix": "SP1RESH1FTA8FP",
    "continue_from": V30_START,
    "replaces": ["main-v28"],
    "control_run": "control-v30",
    "keep_ema_every": PLANS["main-v29"]["development_every"],
    "ppo": {**PLANS["main-v29"]["ppo"], **V30_PPO},
}
# Short live check of main-v30: the same start, two tiny rounds. Nothing is promoted.
PLANS["control-v30"] = {
    **PLANS["control-v29"],
    **V30_FLAGS,
    "area": "artifacts/entity-learning/control-v30",
    "train_prefix": "SP1RESH1FTA8FQ",
    "continue_from": V30_START,
    "ppo": {**PLANS["control-v29"]["ppo"], **V30_PPO},
}
# main-v31 (docs/entity-learning-v31.md): the player main-v30 started from, taught by
# ordinary games alone, credited partly by what happens soon after a choice.
# 1. Compared pairs only measure (``pairs_teach``): about 40 a round, for the credit check.
# 2. Half the credit outside fights fades by half about every 22 choices (``near_share``,
#    ``near_lam``); the other half is the whole-run credit as before. Both live.
# 3. A removal a training run opens is finished at least half the time, not always
#    (``finish_rate``), so the menu's own Cancel is played and learned about too.
# 4. The run stops itself when backing out of campfire upgrades stays high and keeps
#    climbing (``stop_smith_cancel``, live; 1 turns it off).
# 5. The screens say what each attack does to its target and what the enemies intend
#    (``damage_facts``; game build v68, table rows of their own that start at zero).
# 6. Speedups v2: a faster exact screen conversion, and no scoring of single answers.
V31_FLAGS = {
    "speedups": SPEEDUPS_V2,
    "damage_facts": True,
    "game_build": GAME_BUILD_V68,
    "adapter": ADAPTER_V7,
    "model": {**PLANS["main-v30"]["model"], "fact_rows": FACT_ROWS},
    "live_near_credit": True,
    "stop_smith_cancel": 0.2,
    "finish_rate": 0.5,
}
V31_PPO = {
    "near_share": 0.5,
    "near_lam": 0.97,
    "pairs_teach": False,
    "skip_forced": True,
}
PLANS["main-v31"] = {
    **PLANS["main-v30"],
    **V31_FLAGS,
    "area": "artifacts/entity-learning/main-v31",
    "train_prefix": "SP1RESH1FTA8FR",
    "continue_from": V30_START,
    "replaces": [],
    "control_run": "control-v31",
    # Measured only: 42 pairs a round where main-v30 taught from about 250.
    "branch_points": {
        **PLANS["main-v30"]["branch_points"],
        "card_reward_selection": 6,
        "rest_site": 0,
        "event_option": 2,
        "card_selection": 2,
        "map_navigation": 4,
    },
    "pick_pairs": {"remove": 2, "upgrade": 3},
    "potion_pairs": {"drink": 2, "discard": 0, "save": 0},
    "removal_pairs": 5,
    "shop_pairs": {"buy": 2, "buy_or_not": 2},
    "ancient_pairs": 2,
    "rest_pairs": 4,
    "skip_pairs": 3,
    "cancel_pairs": 3,
    "ppo": {**PLANS["main-v30"]["ppo"], **V31_PPO},
}
# Short live check of main-v31: the same start, two tiny rounds. Nothing is promoted.
PLANS["control-v31"] = {
    **PLANS["control-v30"],
    **V31_FLAGS,
    "area": "artifacts/entity-learning/control-v31",
    "train_prefix": "SP1RESH1FTA8FS",
    "continue_from": V30_START,
    "ppo": {**PLANS["control-v30"]["ppo"], **V31_PPO},
}
# main-v32 (docs/entity-learning-v32.md): main-v31's player and rules, faster, with two
# learning changes. Each has its own live switch.
# 1. Speedups v3: one game program and one lighter helper per game process, kept from game
#    to game (entity_pooled_game; game build v69 lets it load saves too). Same games.
# 2. Each round's choices are read once, in updates half as big, instead of twice
#    (``epochs``, ``policy_minibatch``).
# 3. Of the fight choices the player was over 99% sure of, one in five is read and counts
#    for five (``sure_share``; 1 reads all).
# 4. The credit outside fights is 80% what happens soon after a choice and 20% the whole
#    run (``near_share`` 0.8; 0.5 is main-v31's mix). Both parts hold the critic's forecast.
# 5. Training games try any answer outside fights now and then (``explore_any``, 0: off),
#    and a tried answer counts in full (``tried_weight``, 0: main-v31's rule).
V32_FLAGS = {
    "speedups": SPEEDUPS_V3,
    "game_build": GAME_BUILD_V69,
    "adapter": ADAPTER_V8,
    "live_faster_learning": True,
    "explore_any": 0.025,
}
V32_PPO = {
    "epochs": 1,
    "sure_share": 0.2,
    "near_share": 0.8,
    "tried_weight": 1.0,
}
V32_START = {"area": "artifacts/entity-learning/main-v31", "round": "latest"}
PLANS["main-v32"] = {
    **PLANS["main-v31"],
    **V32_FLAGS,
    "area": "artifacts/entity-learning/main-v32",
    "train_prefix": "SP1RESH1FTA8FT",
    "continue_from": V32_START,
    "control_run": "control-v32",
    "ppo": {**PLANS["main-v31"]["ppo"], **V32_PPO, "policy_minibatch": 2048},
}
# Short live check of main-v32: the same start, two tiny rounds. Nothing is promoted.
PLANS["control-v32"] = {
    **PLANS["control-v31"],
    **V32_FLAGS,
    "area": "artifacts/entity-learning/control-v32",
    "train_prefix": "SP1RESH1FTA8FU",
    "continue_from": V32_START,
    "ppo": {**PLANS["control-v31"]["ppo"], **V32_PPO, "policy_minibatch": 512},
}
# main-v33 (docs/entity-learning-v33.md): main-v32 with more variety where decks are made.
# In training games the draw is an even pick among the answers at one card reward in 20 and
# one campfire in 10 (``explore_menus``); every other menu keeps main-v32's one in 40. Both
# are live; {} gives main-v32 back. Tests never do this.
V33_FLAGS = {"explore_menus": {"card_reward_selection": 0.05, "rest_site": 0.1}}
V33_START = {"area": "artifacts/entity-learning/main-v32", "round": "latest"}
PLANS["main-v33"] = {
    **PLANS["main-v32"],
    **V33_FLAGS,
    "area": "artifacts/entity-learning/main-v33",
    "train_prefix": "SP1RESH1FTA8FV",
    "continue_from": V33_START,
    "control_run": "control-v33",
}
# Short live check of main-v33: the same start, two tiny rounds. Nothing is promoted.
PLANS["control-v33"] = {
    **PLANS["control-v32"],
    **V33_FLAGS,
    "area": "artifacts/entity-learning/control-v33",
    "train_prefix": "SP1RESH1FTA8FW",
    "continue_from": V33_START,
}
# main-v34 (docs/entity-learning-v34.md): main-v33 with a floor under the odds of answers
# outside fights (``odds_floor``, ``lift_weight``; both live, 0: main-v33). Below 1 in 1,000
# a bad try no longer pushes an answer down in full, and the answer is lifted back. While
# many answers are far under it, fight choices are held near their odds (``hold_fights``).
V34_FLAGS = {"live_odds_floor": True}
V34_PPO = {"odds_floor": 0.001, "lift_weight": 0.02, "hold_fights": 1.0}
V34_START = {"area": "artifacts/entity-learning/main-v33", "round": "latest"}
PLANS["main-v34"] = {
    **PLANS["main-v33"],
    **V34_FLAGS,
    "area": "artifacts/entity-learning/main-v34",
    "train_prefix": "SP1RESH1FTA8FX",
    "continue_from": V34_START,
    "control_run": "control-v34",
    "ppo": {**PLANS["main-v33"]["ppo"], **V34_PPO},
}
# Short live check of main-v34: the same start, two tiny rounds. Nothing is promoted.
PLANS["control-v34"] = {
    **PLANS["control-v33"],
    **V34_FLAGS,
    "area": "artifacts/entity-learning/control-v34",
    "train_prefix": "SP1RESH1FTA8FY",
    "continue_from": V34_START,
    "ppo": {**PLANS["control-v33"]["ppo"], **V34_PPO},
}
# main-v35 (docs/entity-learning-v35.md): main-v34 with training games built around a card
# theme (entity_themes): a quarter of a round's games have one of three themes, and at a card
# reward showing it a coin takes one of its cards half the time. Those rewards are judged by
# the whole run (``theme_near_share`` 0). All live; theme_share 0 gives main-v34 back.
V35_FLAGS = {
    "themes": ["self-damage", "block", "exhaust"],
    "theme_share": 0.25,
    "theme_rate": 0.5,
}
V35_PPO = {"theme_near_share": 0.0}
V35_START = {"area": "artifacts/entity-learning/main-v34", "round": "latest"}
PLANS["main-v35"] = {
    **PLANS["main-v34"],
    **V35_FLAGS,
    "area": "artifacts/entity-learning/main-v35",
    "train_prefix": "SP1RESH1FTA8FZ",
    "continue_from": V35_START,
    "control_run": "control-v35",
    "ppo": {**PLANS["main-v34"]["ppo"], **V35_PPO},
}
# Short live check of main-v35: the same start, two tiny rounds. Nothing is promoted. Half of
# its few games have a theme, so that every theme is played.
PLANS["control-v35"] = {
    **PLANS["control-v34"],
    **V35_FLAGS,
    "theme_share": 0.5,
    "area": "artifacts/entity-learning/control-v35",
    "train_prefix": "SP1RESH1FTA8GA",
    "continue_from": V35_START,
    "ppo": {**PLANS["control-v34"]["ppo"], **V35_PPO},
}
# main-v36 (docs/entity-learning-v36.md): main-v35 with card rewards in Acts 1 and 2 also
# taught by the critic's forecast for every offered answer (entity_scores), not only by how
# the game went after the one taken. All live; score_weight 0 gives main-v35 back.
# The weight is large because these are one choice in a hundred and the pull is gentle: on
# saved games 1 did nothing, and 30 or 100 moved the odds little further than 10.
V36_FLAGS = {"card_scores": True}
V36_PPO = {"score_weight": 10.0, "score_temperature": 0.05, "score_last_act": 2}
V36_START = {"area": "artifacts/entity-learning/main-v35", "round": "latest"}
PLANS["main-v36"] = {
    **PLANS["main-v35"],
    **V36_FLAGS,
    "area": "artifacts/entity-learning/main-v36",
    "train_prefix": "SP1RESH1FTA8GB",
    "continue_from": V36_START,
    "control_run": "control-v36",
    "ppo": {**PLANS["main-v35"]["ppo"], **V36_PPO},
}
# Short live check of main-v36: the same start, two tiny rounds. Nothing is promoted.
PLANS["control-v36"] = {
    **PLANS["control-v35"],
    **V36_FLAGS,
    "area": "artifacts/entity-learning/control-v36",
    "train_prefix": "SP1RESH1FTA8GC",
    "continue_from": V36_START,
    "ppo": {**PLANS["control-v35"]["ppo"], **V36_PPO},
}
# main-v37 (docs/entity-learning-v37.md): main-v36 with Act 1 card offers taught behind their
# own deck and other games' decks (entity_decks), by the average of the critic's forecasts and
# the last critics' of main-v35 and main-v34. The earlier pull (score_weight) is off: it
# taught cards' average worth only, and in Act 2 forecasters do not agree with each other.
V37_FLAGS = {
    "deck_lessons": True,
    "deck_judges": ("artifacts/entity-learning/main-v35", "artifacts/entity-learning/main-v34"),
}
V37_PPO = {
    "score_weight": 0.0,
    "deck_rate": 5e-5,
    "deck_temperature": 0.005,
    "deck_change_weight": 0.3,
    "deck_anchor": 5.0,
    "deck_offers": 1000,
    "deck_others": 2,
    "deck_passes": 2,
    "deck_last_act": 1,
}
V37_START = {"area": "artifacts/entity-learning/main-v36", "round": "latest"}
PLANS["main-v37"] = {
    **PLANS["main-v36"],
    **V37_FLAGS,
    "area": "artifacts/entity-learning/main-v37",
    "train_prefix": "SP1RESH1FTA8GD",
    "continue_from": V37_START,
    "control_run": "control-v37",
    "ppo": {**PLANS["main-v36"]["ppo"], **V37_PPO},
}
# Short live check of main-v37: the same start, two tiny rounds. Nothing is promoted.
PLANS["control-v37"] = {
    **PLANS["control-v36"],
    **V37_FLAGS,
    "area": "artifacts/entity-learning/control-v37",
    "train_prefix": "SP1RESH1FTA8GE",
    "continue_from": V37_START,
    "ppo": {**PLANS["control-v36"]["ppo"], **V37_PPO},
}
# main-v38 (docs/entity-learning-v38.md): main-v37 again from the same start, with a lesson
# step that leaves the other choices as sure as they were. main-v37's made the player less
# sure in fights, shops and later card rewards, and its training games got worse.
V38_FLAGS = {"deck_steady": True}
V38_PPO = {"deck_anchor": 10.0, "deck_steady": 0.25, "deck_closing": 40}
PLANS["main-v38"] = {
    **PLANS["main-v37"],
    **V38_FLAGS,
    "area": "artifacts/entity-learning/main-v38",
    "train_prefix": "SP1RESH1FTA8GF",
    "control_run": "control-v38",
    "ppo": {**PLANS["main-v37"]["ppo"], **V38_PPO},
}
# Short live check of main-v38: the same start, two tiny rounds. Nothing is promoted.
PLANS["control-v38"] = {
    **PLANS["control-v37"],
    **V38_FLAGS,
    "area": "artifacts/entity-learning/control-v38",
    "train_prefix": "SP1RESH1FTA8GG",
    "ppo": {**PLANS["control-v37"]["ppo"], **V38_PPO},
}
# main-v39 (docs/entity-learning-v39.md): main-v38 without its deck lessons, which changed no
# test, and with much more practice against the Act 3 bosses: 50 of a round's boss starts
# are fought again with three human decks each, twice per deck, every fight with new
# shuffles (entity_boss_decks). The human runs are from other Ascensions than 8, whose decks
# the boss test uses. ``lent_starts`` is live; 0 plays none.
V39_FLAGS = {
    "deck_lessons": False,
    "deck_steady": False,
    "lent_starts": 50,
    "lent_decks": 3,
    "lent_tries": 2,
    "lent_pool": entity_boss_decks.POOL,
}
V39_START = {"area": "artifacts/entity-learning/main-v38", "round": "latest"}
PLANS["main-v39"] = {
    **PLANS["main-v38"],
    **V39_FLAGS,
    "area": "artifacts/entity-learning/main-v39",
    "train_prefix": "SP1RESH1FTA8GH",
    "continue_from": V39_START,
    "control_run": "control-v39",
}
# Short live check of main-v39: the same start, two tiny rounds. Nothing is promoted. Its few
# games seldom reach Act 3, so its boss starts are ones main-v38 saved.
PLANS["control-v39"] = {
    **PLANS["control-v38"],
    **V39_FLAGS,
    "lent_starts": 4,
    "lent_from": entity_boss_decks.CONTROL_STARTS,
    "area": "artifacts/entity-learning/control-v39",
    "train_prefix": "SP1RESH1FTA8GI",
    "continue_from": V39_START,
}
# main-v40 (docs/entity-learning-v40.md): main-v39 with the same lessons in less time. The
# compared pairs, which only measure, are played in every fifth round (``pairs_every``,
# live); the critic stops at its first check without a new best (``critic_patience``, live);
# the practice with human decks is gone; each screen is read faster, to the same bytes
# (speedups v4); and the learner gives unused GPU memory back more often.
V40_FLAGS = {"speedups": SPEEDUPS_V4, "pairs_every": 5}
V40_PPO = {"critic_patience": 1, "drain_every": 2}
V40_START = {"area": "artifacts/entity-learning/main-v39", "round": "latest"}
PLANS["main-v40"] = {
    **{k: v for k, v in PLANS["main-v39"].items() if not k.startswith("lent_")},
    **V40_FLAGS,
    "area": "artifacts/entity-learning/main-v40",
    "train_prefix": "SP1RESH1FTA8GJ",
    "continue_from": V40_START,
    "control_run": "control-v40",
    "ppo": {**PLANS["main-v39"]["ppo"], **V40_PPO},
}
# Short live check of main-v40: the same start, three tiny rounds, of which the second plays
# no pairs and the third does. Nothing is promoted.
PLANS["control-v40"] = {
    **{k: v for k, v in PLANS["control-v39"].items() if not k.startswith("lent_")},
    **V40_FLAGS,
    "pairs_every": 3,
    "rounds": 3,
    "area": "artifacts/entity-learning/control-v40",
    "train_prefix": "SP1RESH1FTA8GK",
    "continue_from": V40_START,
    "ppo": {**PLANS["control-v39"]["ppo"], **V40_PPO},
}
# Like main-v2, with campfire-friendly credit: HP is paid only when a fight ends, and
# credit reaches further back (GAE lambda 0.98), so later boss outcomes can reach
# earlier deck choices. New training worlds; same dev and sealed final panels.
PLANS["main-v3"] = {
    **PLANS["main-v2"],
    "area": "artifacts/entity-learning/main-v3",
    "train_prefix": "SP1RESH1FTA8EW",
    "ppo": {"lam": 0.98, "hp_reward": "fight_end"},
}


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def clock(at: float | None = None) -> str:
    """Local wall-clock time as printed on the console (the Mac's own time zone)."""
    return time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(at))


def decayed_rate(start: float, decay: dict[str, Any], r: int, offset: int = 0) -> float:
    """The declared learning rate for round ``r`` (from 1): cosine from ``start`` to
    ``decay["to"]`` over ``decay["rounds"]`` rounds, then held. Fixed in advance.
    ``offset`` counts rounds already done under the same schedule by the run this one
    continues (``decay["continue"]``, main-v13)."""
    done = min(max(r - 1 + offset, 0), int(decay["rounds"])) / int(decay["rounds"])
    return float(decay["to"]) + (start - float(decay["to"])) * 0.5 * (1 + math.cos(math.pi * done))


def write_choice_log(path: Path, games: list[dict[str, Any]]) -> None:
    """Each game's choice log, bosses and ending, one compressed file (reports only)."""
    rows = [
        {
            "seed": g.get("seed"),
            "status": g.get("status"),
            "won": g.get("won"),
            "maximum_floor": g.get("maximum_floor"),
            "completed_acts": g.get("completed_acts"),
            "ending": ending_fight(g),
            "choices": g.get("choice_log"),
            # main-v35: a themed training game's theme, and the deck at the game's end.
            **({"theme": g["theme"]} if g.get("theme") else {}),
            **({"final_deck": g["final_deck"]} if g.get("final_deck") else {}),
            # main-v20: every fight's act, floor, type, potions held at its start and at
            # its end (or its last turn), and whether it was won (reports only).
            "fight_potions": [
                [
                    f.get("act"),
                    f.get("floor"),
                    f.get("type"),
                    f.get("potions"),
                    f.get("potions_end"),
                    f.get("won"),
                ]
                for f in g.get("fights", [])
            ],
            "bosses": [
                {
                    k: f.get(k)
                    for k in (
                        "floor",
                        "enemies",
                        "won",
                        "hp",
                        "potions",
                        "deck_cards",
                        "relic_names",
                    )
                }
                for f in g.get("fights", [])
                if f.get("type") == "boss"
            ],
        }
        for g in games
        if g.get("status") != "failed"
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(rows, separators=(",", ":")).encode()))
    tmp.replace(path)


def write_practice_log(path: Path, results: list[dict[str, Any]], kinds: list[str]) -> None:
    """main-v19: one JSON line per practice fight this round (own starts): its start,
    boss, try, HP before and after and whether it won. Reports only."""
    rows = []
    for result, kind in zip(results, kinds, strict=True):
        if not kind.startswith("own-"):
            continue
        fight = (result.get("fights") or [{}])[0]
        tag = str(result.get("tag"))
        rows.append(
            {
                "tag": tag,
                "kind": kind,
                "start": result.get("start"),
                "try": tag.rsplit("-", 1)[-1],
                "temperature": result.get("temperature", 1.0),
                "status": result.get("status"),
                "won": result.get("status") == "fight_won",
                "type": fight.get("type"),
                "act": fight.get("act"),
                "floor": fight.get("floor"),
                "enemies": fight.get("enemies"),
                "hp_start": fight.get("hp_start"),
                "hp_end": fight.get("hp_end"),
                "max_hp": fight.get("max_hp", fight.get("max_hp_start")),
                "enemy_hp_start": fight.get("enemy_hp_start"),
                "enemy_hp_left": fight.get("enemy_hp_left"),
                "decisions": result.get("decisions"),
                "seconds": round(float(result.get("seconds") or 0.0), 1),
                "error": None
                if result.get("status") != "failed"
                else str(result.get("error"))[:200],
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
    tmp.replace(path)


TEMPLATES_PER_ROUND = 160
TEMPLATES_KEEP = 6


def write_templates(folder: Path, label: str, runs: list[dict[str, Any]], r: int) -> None:
    """main-v19: up to ``TEMPLATES_PER_ROUND`` map menus outside fights from this round's
    runs, as recorded (packed public input, act, floor), chosen with a declared stream;
    rounds older than ``TEMPLATES_KEEP`` are removed."""
    found = [
        (g, t)
        for g in runs
        if g.get("status") != "failed"
        for t, step in enumerate(g.get("steps") or [])
        if step["facts"].get("kind") == "map_navigation"
        and not step["facts"].get("in_fight")
        and len(step["factors"]) == 1
    ]
    rng = random.Random(f"entity-templates-{label}")
    chosen = rng.sample(found, min(TEMPLATES_PER_ROUND, len(found)))
    rows = [
        {
            "act": g["steps"][t]["facts"].get("act"),
            "floor": g["steps"][t]["facts"].get("floor"),
            "public": g["steps"][t]["factors"][0][0],
        }
        for g, t in chosen
    ]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"r{r:04d}.pkl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(rows, handle, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    old = folder / f"r{r - TEMPLATES_KEEP:04d}.pkl"
    if old.exists():
        old.unlink()


def atomic_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as handle:
        handle.write(json.dumps(value, indent=1) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


# A finished round's record, written before the trainer state that goes with it and removed
# once progress.json holds it too.
NEXT_PROGRESS = "progress-next.json"


def settled_progress(folder: Path, progress: dict[str, Any], state_round: int) -> dict[str, Any]:
    """The record that matches the saved trainer state, after a stop between the two saves.

    A round ends with three writes: its record beside the old one (``NEXT_PROGRESS``), the
    trainer state, then the record itself. Stopped after the second, the state is one round
    ahead of progress.json and the waiting record is the one that belongs to it. Stopped
    before it, the waiting record's round was never saved and is dropped: the round is
    learned from again. Anything else is left as it is, for the caller to refuse."""
    waiting = folder / NEXT_PROGRESS
    if not waiting.exists():
        return progress
    done = len(progress["rounds"])
    if state_round == done:
        waiting.unlink()
        return progress
    try:
        following: dict[str, Any] = json.loads(waiting.read_text())
        matches = (
            state_round == done + 1
            and len(following["rounds"]) == state_round
            and following["rounds"][:done] == progress["rounds"]
            and following["plan"] == progress["plan"]
            and following["started"] == progress["started"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return progress
    if not matches:
        return progress
    following.setdefault("recovered_saves", []).append({"round": state_round, "at": now()})
    atomic_json(folder / "progress.json", following)
    waiting.unlink()
    print(f"Round {state_round}'s record was recovered from its unfinished save", flush=True)
    return following


def save_weights(path: Path, model: EntityPolicy) -> str:
    identity = model_identity(model)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "schema_version": "entity-weights-v1",
            "config": model.config.__dict__,
            "weights": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model_id": identity,
        },
        tmp,
    )
    os.replace(tmp, path)
    return identity


def weights_start(root: Path, origin: dict[str, Any]) -> dict[str, Any]:
    """main-v28: a start state built from an earlier run's saved weights files, for a run
    whose optimizer and critic state is no longer kept (entity_retire drops a finished
    run's trainer-state.pt; its weights files stay).

    ``origin["weights"]`` names the playing network's and the EMA's files (paths in the
    earlier run's area) and their recorded identities, which must match. The critic, its
    optimizer and the player's optimizer come from another run's saved state
    (``origin["state_from"]``: its area and the round it must be at), whose network must
    have the same shape. The player's optimizer keeps that state's per-weight step sizes
    (second moments and step counts) but not its momentum (first moments, zeroed), which
    pointed along another network's gradients; a fresh optimizer's first steps would be
    full-size steps on every weight."""
    area = root / origin["area"]
    declared = origin["weights"]
    files = {}
    for part in ("model", "ema"):
        saved = torch.load(area / declared[part], map_location="cpu", weights_only=False)
        if saved.get("model_id") != declared[f"{part}_id"]:
            raise ValueError(f"The {part} weights file is not the declared one")
        files[part] = saved
    if files["model"]["config"] != files["ema"]["config"]:
        raise ValueError("The declared weights files have different shapes")
    source = origin["state_from"]
    state = torch.load(
        root / source["area"] / "trainer-state.pt", map_location="cpu", weights_only=False
    )
    if state["round"] != source["round"]:
        raise ValueError("The critic's run is not at the declared round")
    if state["config"] != files["model"]["config"]:
        raise ValueError("The critic's run has another network shape")
    optimizer = copy.deepcopy(state["optimizer"])
    for moments in optimizer["state"].values():
        if "exp_avg" in moments:
            moments["exp_avg"] = torch.zeros_like(moments["exp_avg"])
    out: dict[str, Any] = {
        "config": files["model"]["config"],
        "model": files["model"]["weights"],
        "ema": files["ema"]["weights"],
        "optimizer": optimizer,
        "round": int(origin["round"]),
    }
    if "critic" in state:
        out["critic"] = state["critic"]
        out["critic_optimizer"] = state["critic_optimizer"]
    return out


def pick_device() -> torch.device:
    """Prefer the Mac GPU when every op the learner needs works there."""
    if torch.backends.mps.is_available():
        try:
            probe = new_model(ModelConfig(width=32, layers=1, heads=2, feedforward=64), 0)
            device = torch.device("mps")
            probe.to(device)
            from spireshift.entity_encoder import encode

            public = {
                "context": {"interaction": {"kind": "probe"}, "persistent": {}},
                "candidates": [{"verb": "end_turn"}, {"verb": "play", "label": "x"}],
            }
            from spireshift.entity_model import collate

            logits, values = probe(collate([encode(public)]).to(device))
            (logits[0, 0] + values.sum()).backward()
            return device
        except Exception:  # noqa: BLE001 - fall back to the CPU learner
            pass
    return torch.device("cpu")


def memory(device: torch.device) -> dict[str, float]:
    """Learner and machine memory in GiB, to see growth or swapping between rounds."""
    import psutil

    gib = 1024**3
    system, swap = psutil.virtual_memory(), psutil.swap_memory()
    out = {
        "learner_resident": round(psutil.Process().memory_info().rss / gib, 2),
        "system_available": round(system.available / gib, 2),
        "swap_used": round(swap.used / gib, 2),
    }
    if device.type == "mps":
        out["mps_allocated"] = round(torch.mps.current_allocated_memory() / gib, 2)
        out["mps_driver"] = round(torch.mps.driver_allocated_memory() / gib, 2)
    return out


def run_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    finished = [r for r in results if r["status"] in {"died", "victory", "capped"}]
    floors = [r["maximum_floor"] or 0 for r in finished]
    return {
        "games": len(results),
        "failed": sum(r["status"] == "failed" for r in results),
        "capped": sum(r["status"] == "capped" for r in results),
        "wins": sum(r["status"] == "victory" for r in results),
        "act1_clears": sum((r.get("completed_acts") or 0) >= 1 for r in finished),
        "act2_clears": sum((r.get("completed_acts") or 0) >= 2 for r in finished),
        "bosses_reached": sum(any(f["type"] == "boss" for f in r["fights"]) for r in finished),
        "mean_floor": round(statistics.fmean(floors), 3) if floors else None,
        "decisions": sum(r.get("decisions", 0) for r in results),
        "deck": deck_summary(finished),
        "endings": ending_summary(finished),
        "bosses": boss_summary(finished),
    }


def boss_summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """main-v21 (reports only): every boss fight the games finished, per act and per boss:
    how many, how many won, and in the lost ones the mean share of the boss's HP (all its
    enemies, as the fight began) still standing at its latest turn."""
    rows: dict[str, dict[str, Any]] = {}
    for r in runs:
        for f in r.get("fights") or []:
            if f.get("type") != "boss" or f.get("won") is None:
                continue
            name = "+".join(f.get("enemies") or [])
            for key in (f"act{f.get('act')}", f"act{f.get('act')} {name}"):
                row = rows.setdefault(key, {"fights": 0, "won": 0, "left": []})
                row["fights"] += 1
                row["won"] += bool(f["won"])
                left = None if f["won"] else enemy_left_share(f)
                if left is not None:
                    row["left"].append(left)
    return {
        k: {
            "fights": v["fights"],
            "won": v["won"],
            "win_rate": round(v["won"] / v["fights"], 3),
            "boss_hp_left_in_losses": round(statistics.fmean(v["left"]), 3) if v["left"] else None,
        }
        for k, v in sorted(rows.items(), key=lambda kv: (kv[0].split(" ")[0], -kv[1]["fights"]))
    }


def game_bosses(result: dict[str, Any]) -> list[list[Any]]:
    """main-v21: a test game's boss fights, as [act, won, share of boss HP left]."""
    out: list[list[Any]] = []
    for f in result.get("fights") or []:
        if f.get("type") == "boss" and f.get("won") is not None:
            left = 0.0 if f["won"] else enemy_left_share(f)
            out.append([f.get("act"), bool(f["won"]), None if left is None else round(left, 4)])
    return out


def boss_outcomes(game: dict[str, Any]) -> dict[int, tuple[bool, float | None]]:
    """A test game's result at each act's boss it reached: (won, boss HP left share).
    Tests before main-v21 kept no boss list: a boss counts as won when its act was
    completed and lost when the game ended in that act's boss fight (HP left unknown)."""
    if "bosses" in game:
        return {int(a): (bool(w), left) for a, w, left in game["bosses"]}
    out: dict[int, tuple[bool, float | None]] = {}
    acts = int(game.get("completed_acts") or 0)
    for act in range(1, acts + 1):
        out[act] = (True, 0.0)
    ending = game.get("ending") or {}
    if ending.get("in_fight") and ending.get("type") == "boss" and ending.get("act"):
        out[int(ending["act"])] = (False, None)
    return out


def paired_bosses(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any] | None:
    """main-v21: per act, the test games that reached that act's boss in both tests: boss
    wins before and now, and, where both kept the boss's HP, the mean change in the
    share of its HP removed (1 for a win) with its 95% range. The HP change needs both
    tests' boss lists (main-v21 on): earlier tests know no lost fight's boss HP."""
    earlier = {g["seed"]: boss_outcomes(g) for g in before.get("games_detail", [])}
    listed = {g["seed"] for g in before.get("games_detail", []) if "bosses" in g}
    out: dict[str, Any] = {}
    for act in (1, 2, 3):
        both = []
        removed = []
        for g in after.get("games_detail", []):
            now = boss_outcomes(g).get(act)
            then = earlier.get(g["seed"], {}).get(act)
            if now is None or then is None:
                continue
            both.append((then, now))
            if g["seed"] in listed and "bosses" in g and None not in (now[1], then[1]):
                removed.append((1.0 - float(now[1])) - (1.0 - float(then[1])))  # type: ignore[arg-type]
        if not both:
            continue
        half = (
            1.96 * statistics.stdev(removed) / math.sqrt(len(removed)) if len(removed) > 1 else None
        )
        out[f"act{act}"] = {
            "games": len(both),
            "wins_before": sum(t[0] for t, _ in both),
            "wins_now": sum(n[0] for _, n in both),
            "won_only_before": sum(t[0] and not n[0] for t, n in both),
            "won_only_now": sum(n[0] and not t[0] for t, n in both),
            **(
                {
                    "hp_removed_games": len(removed),
                    "mean_hp_removed_change": round(statistics.fmean(removed), 3),
                    "range_95": None if half is None else round(half, 3),
                }
                if removed
                else {}
            ),
        }
    return out or None


def ending_fight(result: dict[str, Any]) -> dict[str, Any] | None:
    """What ended a lost game (main-v14, reports only): the fight it died in (type, act,
    floor, enemies, HP at its start) or, for a death outside fights, the floor."""
    if result.get("status") != "died":
        return None
    fights = result.get("fights") or []
    if fights and fights[-1].get("won") is False:
        f = fights[-1]
        return {
            "in_fight": True,
            **{k: f.get(k) for k in ("type", "act", "floor", "enemies", "hp_start")},
            "max_hp": f.get("max_hp_start"),
        }
    return {"in_fight": False, "floor": result.get("maximum_floor")}


def ending_summary(runs: list[dict[str, Any]], top: int = 8) -> dict[str, Any]:
    """Lost games by the fight that ended them: per act and fight type, and the enemy
    groups that ended the most games with the mean HP fraction they were met at."""
    where: Counter[str] = Counter()
    groups: dict[str, list[float]] = {}
    for r in runs:
        end = ending_fight(r)
        if end is None:
            continue
        if not end["in_fight"]:
            where["outside_fights"] += 1
            continue
        where[f"act{end['act']}:{end['type']}"] += 1
        name = f"act{end['act']} {end['type']} {'+'.join(end['enemies'] or [])}"
        groups.setdefault(name, []).append((end["hp_start"] or 0) / max(1, end["max_hp"] or 1))
    ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:top]
    return {
        "deaths": sum(where.values()),
        "by_act_and_type": dict(sorted(where.items())),
        "top_enemies": [
            {"enemies": k, "deaths": len(v), "hp_fraction_at_start": round(statistics.fmean(v), 3)}
            for k, v in ranked
        ],
    }


HEADLINE = ("mean_floor", "act1_clears", "act2_clears", "wins", "failed", "games")


def headline(summary: dict[str, Any]) -> dict[str, Any]:
    return {k: summary.get(k) for k in HEADLINE}


def round_line(entry: dict[str, Any]) -> dict[str, Any]:
    """A round as printed: the floors and clears first, in the same place every round."""
    interval = entry.get("round_interval_seconds")
    hidden = {"round", "finished_at", "failed", "memory_detail"}
    rest = {k: v for k, v in entry.items() if k not in hidden}
    finished = entry.get("finished_at")
    return {
        "round": entry["round"],
        "finished": None if finished is None else clock(finished),
        # The next round usually takes about as long as this one did.
        "next_round_about": None
        if finished is None or interval is None
        else clock(finished + interval),
        **headline(entry["runs"]),
        "minutes": None if interval is None else round(interval / 60, 1),
        **rest,
    }


def test_line(development: dict[str, Any]) -> dict[str, Any]:
    """A development test as printed: the same headline first, without the per-game list."""
    hidden = {"round", "games_detail", "memory_detail", "finished_at"}
    rest = {k: v for k, v in development.items() if k not in hidden}
    finished = development.get("finished_at")
    return {
        "test_round": development["round"],
        "finished": None if finished is None else clock(finished),
        **headline(development),
        "development": rest,
    }


def test_banner(development: dict[str, Any]) -> str:
    """A plain-text line that makes a development test easy to spot among the rounds."""
    d = development
    finished = "" if d.get("finished_at") is None else f" [{clock(d['finished_at'])}]"
    return (
        f"=== TEST round {d['round']}{finished} ({d.get('games')} fixed games): "
        f"mean floor {d.get('mean_floor')} | Act 1 clears {d.get('act1_clears')} | "
        f"Act 2 clears {d.get('act2_clears')} | wins {d.get('wins')} | "
        f"failed {d.get('failed')}{last_three(d)}{first_line(d)} ==="
    )


def first_line(development: dict[str, Any]) -> str:
    first = development.get("first_128")
    if not first or first.get("mean_floor") is None:
        return ""
    return f" | first 128 games {first['mean_floor']}"


FIRST_TEST_GAMES = 128  # the fixed test games every run since main-v1 has played


def first_games(development: dict[str, Any]) -> dict[str, Any]:
    """main-v17: the test's results on the first 128 fixed games alone, comparable
    with every earlier 128-game test."""
    first = set(worlds("SP1RESH1FTA8ED", 1, FIRST_TEST_GAMES, 4))
    games = [
        g
        for g in development.get("games_detail", [])
        if g.get("seed") in first and g.get("maximum_floor") is not None
    ]
    return {
        "games": len(games),
        "mean_floor": round(statistics.fmean(g["maximum_floor"] for g in games), 3)
        if games
        else None,
    }


def last_three(development: dict[str, Any]) -> str:
    recent = development.get("last_3_tests")
    if not recent or recent.get("mean_floor") is None:
        return ""
    first, last = recent["rounds"][0], recent["rounds"][-1]
    return f" | last 3 tests (rounds {first}-{last}) {recent['mean_floor']}"


def recent_tests(developments: list[dict[str, Any]], count: int = 3) -> dict[str, Any] | None:
    """Mean floor of the last ``count`` tests, averaged per fixed game (failed games out).

    One 128-game test resolves about 2 floors (95%); the average of three about 1.3.
    """
    recent = developments[-count:]
    if len(recent) < count:
        return None
    floors: dict[str, list[int]] = {}
    for d in recent:
        for g in d.get("games_detail", []):
            if g.get("maximum_floor") is not None:
                floors.setdefault(g["seed"], []).append(g["maximum_floor"])
    complete = [statistics.fmean(v) for v in floors.values() if len(v) == count]
    return {
        "rounds": [d["round"] for d in recent],
        "games": len(complete),
        "mean_floor": round(statistics.fmean(complete), 3) if complete else None,
    }


def paired_difference(
    before: dict[str, Any], after: dict[str, Any], label: str | None = None
) -> dict[str, Any] | None:
    """Per fixed test game, the floor reached now minus at the earlier test (main-v14).

    Pairing by game removes most of the luck of which worlds are easy: the 95% range is
    1.96 standard errors of the per-game differences. Failed or missing games are left
    out of both."""
    earlier = {
        g["seed"]: g["maximum_floor"]
        for g in before.get("games_detail", [])
        if g.get("maximum_floor") is not None
    }
    diffs = [
        g["maximum_floor"] - earlier[g["seed"]]
        for g in after.get("games_detail", [])
        if g.get("maximum_floor") is not None and g["seed"] in earlier
    ]
    if len(diffs) < 2:
        return None
    mean = statistics.fmean(diffs)
    half = 1.96 * statistics.stdev(diffs) / math.sqrt(len(diffs))
    return {
        "against": label or f"round {before.get('round')}",
        "games": len(diffs),
        "mean_floor_difference": round(mean, 2),
        "range_95": round(half, 2),
        "higher": sum(d > 0 for d in diffs),
        "lower": sum(d < 0 for d in diffs),
        "same": sum(d == 0 for d in diffs),
    }


def short_round(entry: dict[str, Any]) -> str:
    """One console line per round (main-v14); the whole round is in progress.json."""
    runs = entry["runs"]
    finished, interval = entry.get("finished_at"), entry.get("round_interval_seconds")
    when = "" if finished is None else clock(finished)
    minutes = "" if interval is None else f" | {interval / 60:.1f} min"
    following = (
        "" if finished is None or interval is None else f" | next ~{clock(finished + interval)}"
    )
    practice = []
    for kind, acts in sorted((entry.get("own_fights") or {}).items()):
        fights = sum(a["fights"] for a in acts.values())
        won = sum(a["won"] for a in acts.values())
        if fights:
            practice.append(f"{kind} {won}/{fights}")
    pairs = (entry.get("branches") or {}).get("compared")
    critic_rate = entry.get("critic_learning_rate")
    critic = "" if critic_rate is None else f" critic {critic_rate:.3g}"
    return (
        f"r{entry['round']} {when}{minutes} | floor {runs.get('mean_floor')} | "
        f"Act1 {runs.get('act1_clears')} Act2 {runs.get('act2_clears')} "
        f"wins {runs.get('wins')} / {runs.get('games')}"
        f"{' | practice ' + ', '.join(practice) if practice else ''}"
        f"{'' if pairs is None else f' | pairs {pairs}'}"
        f" | lr {entry['learning_rate']:.3g}"
        f"{critic}"
        f" | failed {runs.get('failed')}{following}"
    )


def tuning_line(entry: dict[str, Any]) -> str:
    """The live settings a round changed, and any problems with the file (main-v16)."""
    tuned = entry["tuning"]
    parts = [f"{name} {old!r} -> {new!r}" for name, (old, new) in tuned["changed"].items()]
    text = f"  settings r{entry['round']}: " + ("; ".join(parts) if parts else "unchanged")
    if tuned["problems"]:
        text += " | problems: " + "; ".join(tuned["problems"])
    return text


# The critic's seen-games check: at most this many choices outside fights per round.
CRITIC_SAMPLE = 4096
TUNING_FILE = "tuning.json"


def critic_sample(
    steps: list[Any], exclude: set[int] | None = None
) -> tuple[list[Any], np.ndarray, np.ndarray]:
    """An even sample of the round's ordinary choices outside fights, with their
    targets and the critic's values before the update (main-v16, reports only).
    main-v17: held-back games (``exclude``, by episode) are left out."""
    pool = [
        s
        for s in steps
        if s.big_picture and s.value_mask and not s.branch and s.episode not in (exclude or ())
    ]
    chosen = pool[:: max(1, len(pool) // CRITIC_SAMPLE)][:CRITIC_SAMPLE]
    return (
        [s.factors[0][0].encoded() for s in chosen],
        np.array([s.target for s in chosen], dtype=float),
        np.array([s.behavior_value for s in chosen], dtype=float),
    )


def sample_after_update(
    sample: tuple[list[Any], np.ndarray, np.ndarray], value_of: Any
) -> dict[str, Any]:
    """How well the critic fits the sampled choices before and after this round's update
    on them: the gap from the unseen check shows fitting versus forecasting."""
    encoded, target, before = sample
    if len(target) < 2:
        return {}
    after = np.array(value_of(encoded), dtype=float)
    return {
        "before_update": fit_quality(target, before),
        "after_update": fit_quality(target, after),
    }


# main-v17: each round keeps this share of its choices outside fights (from runs it did
# not hold back) for the critic's next rounds; files older than HISTORY_KEEP rounds go.
HISTORY_SHARE = 0.25
HISTORY_KEEP = 12
# A run stops cleanly between rounds when its disk has less than this many GB free.
MIN_FREE_GB = 20.0
LOW_DISK = "low_disk"
# main-v31: the run stopped itself (``drift_stop``), judged over this many rounds.
DRIFT = "smith_cancel_drift"
DRIFT_ROUNDS = 5
HISTORY_DIR = "critic-history"


def save_themes(folder: Path, r: int, episodes: Sequence[dict[str, Any]]) -> None:
    """main-v35 (reports only): beside a round's kept critic examples, which name their game by
    its number in the round, each full run's seed and card theme ("": none). Kept as long."""
    rows = {
        str(i): {"seed": e.get("seed"), "theme": e.get("theme") or ""}
        for i, e in enumerate(episodes)
        if e.get("kind") == "run"
    }
    folder.mkdir(exist_ok=True)
    atomic_json(folder / f"r{r:04d}.themes.json", rows)


CREDIT_DIR = "credit-check"
CARD_TEXTS = "card-texts.json"  # main-v36 (entity_scores)
FLOOR_MINIMUM = 20  # choices a floor needs for its own average (else its act's)


def floor_table(progress: dict[str, Any], rounds: int) -> Any:
    """Each floor's average result outside fights over the last ``rounds`` finished
    rounds (main-v17): a function of (act, floor), None where too few choices."""
    floors: dict[str, list[float]] = {}
    acts: dict[str, list[float]] = {}
    for entry in progress["rounds"][-rounds:]:
        for key, (n, total) in (entry.get("floor_targets") or {}).items():
            row = floors.setdefault(key, [0.0, 0.0])
            row[0] += n
            row[1] += total
            act = acts.setdefault(key.split(":")[0], [0.0, 0.0])
            act[0] += n
            act[1] += total

    def value(act: Any, floor: Any) -> float | None:
        row = floors.get(f"{act}:{floor}")
        if row and row[0] >= FLOOR_MINIMUM:
            return row[1] / row[0]
        whole = acts.get(str(act))
        if whole and whole[0] >= FLOOR_MINIMUM:
            return whole[1] / whole[0]
        return None

    return value


def critic_line(entry: dict[str, Any]) -> str:
    """The critic's phase, the fallback per act and the credit check, in one line."""
    phase = entry.get("critic_phase") or {}
    acts = (entry.get("credit") or {}).get("acts") or {}
    uses = ", ".join(f"act{a} {v['uses']}" for a, v in sorted(acts.items())) or "no floor data"
    check = entry.get("credit_check") or {}
    best = check.get("best")
    credit = f"credit check {check.get('starts_total', 0)} starts" + (
        "" if best is None else f", best {best['credit']} corr {best['correlation']}"
    )
    return (
        f"  critic r{entry['round']}: held-back R2 {phase.get('holdout_r2_before')} -> "
        f"{phase.get('holdout_r2_best')} after {phase.get('best_update')} of "
        f"{phase.get('updates')} updates ({phase.get('stop_reason')}) | {uses} | {credit}"
    )


def shadow_line(entry: dict[str, Any]) -> str | None:
    """main-v27: the shadow critic's phase, the credit check of both critics (lambda
    0.998), the which-is-better head on new pairs and the HP check, in one line."""
    shadow = (entry.get("critic_phase") or {}).get("shadow")
    if shadow is None:
        return None
    summary = ((entry.get("credit_check") or {}).get("cumulative")) or {}

    def corr(name: str) -> Any:
        return (summary.get(name) or {}).get("correlation")

    head = ((entry.get("pair_head") or {}).get("unseen")) or {}
    hp = entry.get("hp_check") or {}
    hp_text = ", ".join(
        f"{k} {v['mean_change']:+.4f} rose {v['rose']:.0%}"
        for k, v in hp.items()
        if isinstance(v, dict) and "mean_change" in v
    )
    return (
        f"  shadow r{entry['round']}: held-back R2 {shadow.get('holdout_r2_before')} -> "
        f"{shadow.get('holdout_r2_best')} after {shadow.get('best_update')} of "
        f"{shadow.get('updates')} | pair corr critic {corr('0.998/critic')} shadow "
        f"{corr('0.998/shadow')} | head on new pairs: winner {head.get('winner_agreement')} "
        f"corr {head.get('correlation')} ({head.get('pairs', 0)}) | HP +10%: {hp_text or 'n/a'}"
    )


def short_test(development: dict[str, Any]) -> str:
    """The test's paired comparison and where its games ended, in two short lines."""
    paired = development.get("paired_vs_previous")
    first = (
        "paired: no earlier test"
        if paired is None
        else (
            f"paired vs {paired['against']}: {paired['mean_floor_difference']:+.2f} "
            f"± {paired['range_95']:.2f} floors ({paired['games']} games; "
            f"higher {paired['higher']}, lower {paired['lower']}, same {paired['same']})"
        )
    )
    endings = development.get("endings") or {}
    where = ", ".join(f"{k} {v}" for k, v in (endings.get("by_act_and_type") or {}).items())
    return f"{first}\ndeaths: {where or 'none'}{boss_lines(development)}"


def boss_lines(development: dict[str, Any]) -> str:
    """main-v21: each boss's wins and the boss HP left in losses, and the paired boss
    comparison, as extra lines of the test report (empty for earlier tests)."""
    bosses = development.get("bosses") or {}
    if not bosses:
        return ""
    parts = []
    for name, row in bosses.items():
        if " " not in name:
            continue
        left = row["boss_hp_left_in_losses"]
        parts.append(
            f"{name} {row['won']}/{row['fights']}"
            + ("" if left is None else f" (lost with {left:.0%} boss HP left)")
        )
    text = "\nbosses: " + ("; ".join(parts) or "none")
    paired = development.get("paired_bosses")
    if paired:
        rows = []
        for act, row in paired.items():
            change = row.get("mean_hp_removed_change")
            rows.append(
                f"{act} {row['games']} games: wins {row['wins_before']} -> {row['wins_now']}"
                + (
                    ""
                    if change is None
                    else f", boss HP removed {change:+.1%} ± {row['range_95'] or 0:.1%}"
                )
            )
        text += "\npaired bosses: " + "; ".join(rows)
    return text


def mean_of(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 2) if values else None


def deck_summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Deck building, read from public state: rest-site use and the deck at the first boss."""
    rest = [r.get("rest_sites") or {} for r in runs]
    offered = sum(x.get("smith_offered", 0) for x in rest)
    arrivals = [
        next(f for f in r["fights"] if f["type"] == "boss")
        for r in runs
        if any(f["type"] == "boss" for f in r["fights"])
    ]
    arrivals = [f for f in arrivals if "deck_size" in f]
    return {
        "smith_offered": offered,
        "smith_chosen": sum(x.get("smith", 0) for x in rest),
        "rest_chosen_when_smith_offered": sum(x.get("rest_over_smith", 0) for x in rest),
        "smith_upgraded": sum(x.get("smith_upgraded", 0) for x in rest),
        "smith_cancelled": sum(x.get("smith_cancelled", 0) for x in rest),
        "smith_rate": round(sum(x.get("smith", 0) for x in rest) / offered, 3) if offered else None,
        "boss_arrivals": len(arrivals),
        "boss_hp_fraction": mean_of([f["hp_start"] / max(1, f["max_hp_start"]) for f in arrivals]),
        "boss_deck_size": mean_of([f["deck_size"] for f in arrivals]),
        "boss_deck_upgraded": mean_of([f["upgraded"] for f in arrivals]),
        "boss_deck_starter_cards": mean_of([f["basic"] for f in arrivals]),
        "boss_relics": mean_of([f["relics"] for f in arrivals]),
        "boss_potions_by_act": boss_potions(runs),
        "fight_potions": fight_potions(runs),
        "fight_entry_hp": fight_entry_hp(runs),
        **choice_rates(runs),
        **({"policy_shares": shares} if (shares := policy_shares(runs)) else {}),
        "campfire_by_hp": {
            band: {
                what: sum(x.get(f"{band}:{what}", 0) for x in rest)
                for what in ("offered", "smith", "rest")
            }
            for _, band in HP_BUCKETS
        },
    }


# main-v28 (reports only): behaviour alarms. Main-v26 and v27 cancelled every Smith's
# upgrade for 20+ rounds before anyone looked. Each round (and each test) compares a few
# behaviour rates with the run's first round (first test) and prints an ALERT line when one
# has halved (or a skip rate doubled), or when fewer than half of the Smiths finish an
# upgrade. Only rates read from enough menus are compared. Nothing here changes what the
# player does: the alarms are for people to read.
# main-v29: two gaps closed. A run that starts out never doing something has a first round to
# match, so a rate of almost nothing now alerts by itself. And training games open 5% of the
# shop's card removals whatever the policy wants (``explore_removal``), so counting them
# showed about 5% while the policy wanted 0.1%: rates now read what the policy itself wanted
# (``Chooser.shares``) wherever draws are forced.
ALARM_MIN_MENUS = 30
SMITH_UPGRADE_FLOOR = 0.5
NEVER_MIN_MENUS = 100
NEVER_RATE = 0.01
ALMOST_NEVER = {
    "smith_chosen": "upgrades at a campfire",
    "rest_wanted": "rests at a campfire",
    "card_skipped": "skips a card reward",
    "removal_opened": "removes a card at a shop",
    "removal_wanted": "removes a card at a shop",
    "purchase_wanted": "buys anything at a shop",
    "boss_potions_used": "uses a potion in a boss fight",
}


def policy_shares(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """main-v29: how often the policy itself wanted each watched answer, over the games'
    menus offering it (``Chooser.shares``); empty for games recorded without it."""
    totals: dict[str, list[float]] = {}
    for r in runs:
        for name, (menus, share) in (r.get("policy_shares") or {}).items():
            row = totals.setdefault(name, [0.0, 0.0])
            row[0] += menus
            row[1] += share
    return {
        k: {"rate": round(share / menus, 4), "menus": int(menus)}
        for k, (menus, share) in sorted(totals.items())
        if menus
    }


def drift_stop(progress: dict[str, Any], limit: float) -> str | None:
    """main-v31: a run stops itself when its ordinary games back out of the Smith more and
    more: the share of Smith choices cancelled was above ``limit`` in each of the last
    ``DRIFT_ROUNDS`` rounds, and on average higher than in the ``DRIFT_ROUNDS`` before them
    (main-v26 went from 13% to all of them this way in 18 rounds). Rounds from before such
    a stop are not read again, so a deliberate restart goes on."""
    after = max(
        (int(s["after_round"]) for s in progress.get("stops") or () if s["request"] == DRIFT),
        default=0,
    )
    shares = []
    for entry in progress["rounds"]:
        deck = (entry.get("runs") or {}).get("deck") or {}
        chosen = deck.get("smith_chosen") or 0
        if entry["round"] > after and chosen >= ALARM_MIN_MENUS:
            shares.append((deck.get("smith_cancelled") or 0) / chosen)
    last, before = shares[-DRIFT_ROUNDS:], shares[-2 * DRIFT_ROUNDS : -DRIFT_ROUNDS]
    if limit >= 1 or len(last) < DRIFT_ROUNDS or min(last) <= limit:
        return None
    if before and statistics.fmean(last) <= statistics.fmean(before):
        return None
    return (
        f"{statistics.fmean(last):.0%} of campfire upgrades were backed out of over the last "
        f"{DRIFT_ROUNDS} rounds, and rising"
    )


def behaviour_rates(deck: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The rates the alarms watch, each with the number of menus it was read from."""
    out: dict[str, dict[str, Any]] = {}

    def put(name: str, part: float, whole: float) -> None:
        if whole > 0:
            out[name] = {"rate": round(part / whole, 3), "menus": int(whole)}

    put("smith_upgraded", deck.get("smith_upgraded") or 0, deck.get("smith_chosen") or 0)
    put("smith_chosen", deck.get("smith_chosen") or 0, deck.get("smith_offered") or 0)
    offers = deck.get("card_rewards_offered") or 0
    skip = deck.get("card_reward_real_skip_rate", deck.get("card_reward_skip_rate"))
    if skip is not None and offers:
        out["card_skipped"] = {"rate": float(skip), "menus": int(offers)}
    shares = deck.get("policy_shares") or {}
    if "removal" in shares:
        out["removal_wanted"] = dict(shares["removal"])
    else:
        put("removal_opened", deck.get("removal_opened") or 0, deck.get("removal_offered") or 0)
    for name in ("purchase", "rest"):
        if name in shares:
            out[f"{name}_wanted"] = dict(shares[name])
    boss = [
        (v["fights"], v["mean_used"])
        for k, v in (deck.get("fight_potions") or {}).items()
        if k.endswith(":boss") and v.get("mean_used") is not None
    ]
    fights = sum(n for n, _ in boss)
    if fights:
        used = math.fsum(n * u for n, u in boss) / fights
        out["boss_potions_used"] = {"rate": round(used, 3), "menus": fights}
    return out


def named_alarms(
    rates: dict[str, dict[str, Any]], first: dict[str, dict[str, Any]] | None
) -> dict[str, str]:
    """ALERT texts for ``rates``, by what each is about: against the run's first ones, and
    (main-v29) for anything the player has all but stopped doing."""
    alarms: dict[str, str] = {}
    smith = rates.get("smith_upgraded")
    if smith and smith["menus"] >= ALARM_MIN_MENUS and smith["rate"] < SMITH_UPGRADE_FLOOR:
        alarms["smith_upgraded:floor"] = (
            f"only {smith['rate']:.0%} of {smith['menus']} Smiths upgraded a card "
            "(the rest cancelled)"
        )
    for name, now_ in sorted(rates.items()):
        if name in ALMOST_NEVER and now_["menus"] >= NEVER_MIN_MENUS and now_["rate"] < NEVER_RATE:
            alarms[f"{name}:never"] = (
                f"the player almost never {ALMOST_NEVER[name]} "
                f"({now_['rate']:.1%} of {now_['menus']})"
            )
        then = (first or {}).get(name)
        if not then or min(now_["menus"], then["menus"]) < ALARM_MIN_MENUS:
            continue
        if then["rate"] > 0 and now_["rate"] < then["rate"] / 2:
            alarms[f"{name}:fell"] = f"{name} fell to {now_['rate']} (first: {then['rate']})"
        elif name == "card_skipped" and then["rate"] > 0 and now_["rate"] > 2 * then["rate"]:
            alarms[f"{name}:rose"] = f"{name} rose to {now_['rate']} (first: {then['rate']})"
    return alarms


def behaviour_alarms(
    rates: dict[str, dict[str, Any]], first: dict[str, dict[str, Any]] | None
) -> list[str]:
    return list(named_alarms(rates, first).values())


def behaviour_report(deck: dict[str, Any], first: dict[str, Any] | None) -> dict[str, Any]:
    """A round's (or test's) behaviour rates and alarms against the first ones."""
    rates = behaviour_rates(deck)
    alarms = named_alarms(rates, None if first is None else first.get("rates"))
    return {"rates": rates, "alarms": list(alarms.values()), "alarm_names": list(alarms)}


def odds_alarm(report: dict[str, Any], fitted: dict[str, Any]) -> dict[str, Any]:
    """main-v34: a round's behaviour report, with an alarm when the answers the player likes
    least are losing all their odds (what main-v33 did unnoticed for 30 rounds)."""
    from spireshift.entity_direct import collapsed

    odds = (fitted.get("direct") or {}).get("odds_before") or {}
    if not collapsed(odds):
        return report
    share = f"{odds['under_1_in_a_million']:.0%}"
    text = f"{share} of the menus outside fights have an answer under 1 in a million"
    return {
        **report,
        "alarms": [*report["alarms"], text],
        "alarm_names": [*report["alarm_names"], "odds:collapsing"],
    }


ALARM_REPEAT = 10


def shown_alarms(rounds: list[dict[str, Any]]) -> list[str]:
    """The newest round's alarms worth printing: new since the round before, and every
    ``ALARM_REPEAT`` rounds all that still stand (each round's record keeps them all)."""
    if not rounds:
        return []
    report = rounds[-1].get("behaviour") or {}
    alarms = list(report.get("alarms") or ())
    names = report.get("alarm_names")
    if names is None or len(rounds) < 2 or rounds[-1].get("round", 0) % ALARM_REPEAT == 0:
        return alarms
    before = set((rounds[-2].get("behaviour") or {}).get("alarm_names") or ())
    return [text for name, text in zip(names, alarms, strict=True) if name not in before]


def boss_potions(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Potions held when each act's boss fight begins: fights, mean held and the share
    holding none, by act (reports only)."""
    held: dict[str, list[int]] = {}
    for r in runs:
        for f in r["fights"]:
            if f["type"] == "boss" and "potions" in f:
                held.setdefault(f"act{f.get('act')}", []).append(int(f["potions"]))
    return {
        act: {
            "fights": len(v),
            "mean": mean_of([float(x) for x in v]),
            "none": round(sum(x == 0 for x in v) / len(v), 3),
        }
        for act, v in sorted(held.items())
    }


def fight_entry_hp(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """main-v25: HP when each fight begins, by act and fight type: fights and the mean
    share of max HP (main-v24's Act 2 normal-fight deaths came at about a third). Reports
    only."""
    rows: dict[str, list[float]] = {}
    for r in runs:
        for f in r["fights"]:
            top = f.get("max_hp_start")
            if isinstance(top, int) and top > 0 and isinstance(f.get("hp_start"), int):
                key = f"act{f.get('act')}:{f.get('type')}"
                rows.setdefault(key, []).append(f["hp_start"] / top)
    return {
        key: {"fights": len(v), "mean_hp_fraction": round(statistics.fmean(v), 3)}
        for key, v in sorted(rows.items())
    }


def fight_potions(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """main-v20: potions at every fight, by act and fight type: fights, mean held at the
    start, the share holding none, and the mean used (held at the start minus held at
    the end or the last turn; potions gained during a fight lower it). Reports only."""
    rows: dict[str, list[tuple[int, int | None]]] = {}
    for r in runs:
        for f in r["fights"]:
            if "potions" in f:
                end = f.get("potions_end")
                key = f"act{f.get('act')}:{f.get('type')}"
                rows.setdefault(key, []).append(
                    (int(f["potions"]), None if end is None else int(end))
                )
    out: dict[str, Any] = {}
    for key, v in sorted(rows.items()):
        used = [a - b for a, b in v if b is not None]
        out[key] = {
            "fights": len(v),
            "mean_held": mean_of([float(a) for a, _ in v]),
            "none": round(sum(a == 0 for a, _ in v) / len(v), 3),
            "mean_used": mean_of([float(x) for x in used]) if used else None,
        }
    return out


def choice_rates(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Card-reward skips and shop card removals the players chose (reports only)."""
    tally: Counter[str] = Counter()
    for r in runs:
        tally.update(r.get("choices") or {})
    offered, menus = tally["card_reward_offered"], tally["removal_menus"]
    return {
        "card_rewards_offered": offered,
        "card_reward_skip_rate": round(tally["card_reward_skipped"] / offered, 3)
        if offered
        else None,
        "removal_offered": menus,
        "removal_opened": tally["removal_opened"],
        "removal_done": tally["removal_done"],
        "removal_cancelled": tally["removal_cancelled"],
        **(real_skips(tally) if "card_reward_reopened" in tally else {}),
    }


def real_skips(tally: Counter[str]) -> dict[str, Any]:
    """main-v27 (reports only): card rewards reopened after a Skip, and the skip rate
    counting each reward once, with a Skip that was later taken as a take: skips less
    re-skips and retakes, over offers less reopenings."""
    reopened = tally["card_reward_reopened"]
    offers = tally["card_reward_offered"] - reopened
    skips = (
        tally["card_reward_skipped"] - tally["card_reward_reskipped"] - tally["card_reward_retaken"]
    )
    return {
        "card_reward_reopened": reopened,
        "card_reward_retaken": tally["card_reward_retaken"],
        "card_reward_real_skip_rate": round(skips / offers, 3) if offers > 0 else None,
    }


def branch_summary(results: list[dict[str, Any]], kinds: list[str]) -> dict[str, Any] | None:
    """Branch games by menu kind and how each ended (reports only)."""
    group = [r for r, k in zip(results, kinds, strict=True) if k == "branch"]
    if not group:
        return None
    ends = Counter(r["status"] for r in group)
    menus = Counter(r["branch"]["menu"] for r in group if "branch" in r)
    # Game seconds per menu kind (failed games included): what each kind of pair costs.
    seconds: Counter[str] = Counter()
    for r, job_menu in zip(group, branch_menus(results, kinds), strict=True):
        seconds[job_menu] += r.get("seconds", 0.0)
    held = [r["hold"] for r in group if r.get("hold") and r["hold"].get("kept")]
    return {
        "games": len(group),
        "ended": dict(ends),
        "menus": dict(menus),
        # main-v19: games stopped after their next fight, by how they are scored
        # ("elite_boss": a scored pair; "boss": a pair followed to the next boss).
        "horizons": dict(
            Counter(
                (r["branch"].get("score") or "boss")
                for r in group
                if r["status"] == "horizon" and "branch" in r
            )
        ),
        "seconds_by_menu": {k: round(v, 1) for k, v in sorted(seconds.items())},
        # main-v21: two-point pairs (deck choices) played to the game's end, how they
        # ended and how many reached the menu after their next elite or boss fight.
        **two_point_summary(group),
        # main-v14 held drink pairs: side-1 games that kept a potion, and how many of
        # them were later offered it (so the hold removed answers) at least once.
        **(
            {
                "hold": {
                    "kept": len(held),
                    "offered_again": sum(h["withheld_menus"] > 0 for h in held),
                    "withheld_menus": sum(h["withheld_menus"] for h in held),
                }
            }
            if held
            else {}
        ),
    }


def two_point_summary(group: list[dict[str, Any]]) -> dict[str, Any]:
    """main-v21 (reports only): the two-point branch games of a round."""
    games = [r for r in group if (r.get("branch") or {}).get("score") == "two_point"]
    if not games:
        return {}
    return {
        "two_point": {
            "games": len(games),
            "ended": dict(Counter(r["status"] for r in games)),
            "scored_at_next_elite_or_boss": sum(bool(r.get("checkpoint")) for r in games),
        }
    }


def branch_menus(results: list[dict[str, Any]], kinds: list[str]) -> list[str]:
    """Each branch game's menu kind; a failed game, which reports no branch, is
    "failed"."""
    return [
        str((r.get("branch") or {}).get("menu", "failed"))
        for r, k in zip(results, kinds, strict=True)
        if k == "branch"
    ]


def seconds_by_kind(results: list[dict[str, Any]], kinds: list[str]) -> dict[str, float]:
    """Summed game seconds per job kind: how the round's compute was split."""
    out: Counter[str] = Counter()
    for r, k in zip(results, kinds, strict=True):
        family = "own_fight" if k.startswith("own-") else k if k in {"run", "branch"} else "fight"
        out[family] += r.get("seconds", 0.0)
    return {k: round(v, 1) for k, v in sorted(out.items())}


def convert_value_head(
    model: EntityPolicy, optimizer: torch.optim.Optimizer | None, factor: float
) -> None:
    """Rescale the run-value output by ``factor`` so its predictions are unchanged in the
    new value units (``Settings.value_scale``); Adam's moments for those weights follow
    (first moment by factor, second by its square). Side predictions are untouched."""
    last = model.values[-1]
    assert isinstance(last, torch.nn.Linear)
    with torch.no_grad():
        for param in (last.weight, last.bias):
            param[0].mul_(factor)
            state = {} if optimizer is None else optimizer.state.get(param, {})
            if "exp_avg" in state:
                state["exp_avg"][0].mul_(factor)
                state["exp_avg_sq"][0].mul_(factor * factor)


def widen_value_head(
    network: EntityPolicy, state: dict[str, Any], optimizer: dict[str, Any] | None
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """main-v21: an earlier network's weights (and its optimizer state) for ``network``
    when ``network`` has more value-head outputs (extra side predictions): the earlier
    outputs are kept exactly, each new output starts at zero weight and bias (a 50%
    prediction), with zero optimizer moments. Anything else is returned unchanged."""
    names = [n for n, _ in network.named_parameters()]
    last = len(network.values) - 1
    keys = (f"values.{last}.weight", f"values.{last}.bias")
    wanted = network.config.outputs
    have = int(state[keys[1]].shape[0])
    if have == wanted:
        return state, optimizer
    if have > wanted:
        raise ValueError("The saved network predicts more than this one")
    state = dict(state)
    for key in keys:
        old = state[key]
        pad = torch.zeros((wanted - have, *old.shape[1:]), dtype=old.dtype, device=old.device)
        state[key] = torch.cat([old, pad])
    if optimizer is None:
        return state, None
    optimizer = copy.deepcopy(optimizer)
    order = [p for g in optimizer["param_groups"] for p in g["params"]]
    if len(order) != len(names):
        raise ValueError("The saved optimizer does not match the network's parameters")
    for key in keys:
        moments = optimizer["state"].get(order[names.index(key)]) or {}
        for name in ("exp_avg", "exp_avg_sq"):
            if name in moments:
                old = moments[name]
                pad = torch.zeros(
                    (wanted - have, *old.shape[1:]), dtype=old.dtype, device=old.device
                )
                moments[name] = torch.cat([old, pad])
    return state, optimizer


def grow_facts(saved: dict[str, Any], count: int) -> dict[str, Any]:
    """main-v31: an earlier run's state with ``count`` table rows for added facts after the
    hashed ones in every network, all zero with zero optimizer moments: until they are
    trained, every network answers exactly as it did. Rows it already has are kept."""
    if not count:
        return saved
    out = {**saved, "config": {**saved["config"], "fact_rows": count}}
    for name in ("model", "ema", "critic", "shadow"):
        if name not in saved or saved[name] is None:
            continue
        table = saved[name]["table.weight"]
        if table.shape[0] == TABLE_ROWS + count:
            continue
        if table.shape[0] != TABLE_ROWS:
            raise ValueError("The saved network's table is not the declared one")
        pad = torch.zeros((count, table.shape[1]), dtype=table.dtype, device=table.device)
        out[name] = {**saved[name], "table.weight": torch.cat([table, pad])}
        key = "optimizer" if name == "model" else f"{name}_optimizer"
        if saved.get(key) is None:
            continue
        state = {
            index: {
                k: torch.cat([v, torch.zeros_like(pad)])
                if isinstance(v, torch.Tensor) and v.shape == table.shape
                else v
                for k, v in moments.items()
            }
            for index, moments in saved[key]["state"].items()
        }
        out[key] = {**saved[key], "state": state}
    return out


def value_conversion(earlier: dict[str, Any], settings: Settings) -> dict[str, Any] | None:
    """The value-output rescale a continued run applies once (None when units agree)."""
    before = float(earlier.get("value_scale", 1.0))
    if before == settings.value_scale:
        return None
    return {
        "from_scale": before,
        "to_scale": settings.value_scale,
        "factor": settings.value_scale / before,
    }


def fight_summary(results: list[dict[str, Any]], kinds: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kind in ("boss", "elite"):
        group = [r for r, k in zip(results, kinds, strict=True) if k == kind]
        if group:
            out[kind] = {
                "fights": len(group),
                "failed": sum(r["status"] == "failed" for r in group),
                "won": sum(r["status"] == "fight_won" for r in group),
            }
    return out


def timing(results: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("native", "project", "model", "commit")
    total = {k: math.fsum(r.get("timing", {}).get(k, 0.0) for r in results) for k in keys}
    seconds = math.fsum(r.get("seconds", 0.0) for r in results)
    decisions = sum(r.get("decisions", 0) for r in results)
    prefix = sum(r.get("prefix_decisions", 0) for r in results)
    return {
        "episode_seconds_summed": round(seconds, 1),
        **{f"{k}_seconds": round(v, 1) for k, v in total.items()},
        "trained_decisions": decisions,
        "replayed_prefix_choices": prefix,
    }


def check_failures(results: list[dict[str, Any]], what: str) -> list[dict[str, Any]]:
    failed = [
        {k: r.get(k) for k in ("tag", "stream", "error")}
        for r in results
        if r["status"] == "failed"
    ]
    if len(failed) > MAX_FAILED_FRACTION * len(results) and len(failed) > 1:
        raise ValueError(f"{len(failed)}/{len(results)} {what} episodes failed; preserved, stop")
    return failed


def filter_starts(
    found: list[dict[str, Any]], measured: dict[str, Any], rule: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop boss starts whose measured practice win rate is outside the declared band.

    Measured outcomes only choose which starts are practiced; no game choice changes.
    Unmeasured boss starts and every elite start stay.
    """
    tally: dict[str, list[int]] = {}
    for entry in measured["players"][rule["player"]]["rounds"]:
        for start in entry["starts"]:
            won_total = tally.setdefault(start["start"], [0, 0])
            won_total[0] += start["won"]
            won_total[1] += start["attempts"] - start["failed"]
    kept, dropped = [], {"hopeless": 0, "trivial": 0}
    for start in found:
        counts = tally.get(start_key(start))
        if start["type"] == "boss" and counts and counts[1]:
            rate = counts[0] / counts[1]
            if rate < rule["minimum_win_rate"]:
                dropped["hopeless"] += 1
                continue
            if rate > rule["maximum_win_rate"]:
                dropped["trivial"] += 1
                continue
        kept.append(start)
    bosses = [s for s in kept if s["type"] == "boss"]
    record = {
        **rule,
        "report_id": measured["report_id"],
        "boss_starts_kept": len(bosses),
        "boss_starts_measured_kept": sum(start_key(s) in tally for s in bosses),
        "boss_starts_dropped": dropped,
    }
    return kept, record


def tidy(game: dict[str, Any]) -> dict[str, Any]:
    """The same game with its choices' encodings side by side in memory (main-v40)."""
    steps = [s for s in game.get("steps") or [] if isinstance(s, dict) and s.get("encoded")]
    if all(isinstance(e, Packed) for s in steps for e in s["encoded"]):
        moved = iter(side_by_side([e for s in steps for e in s["encoded"]]))
        for s in steps:
            s["encoded"] = [next(moved) for _ in s["encoded"]]
    return game


def tidy_steps(steps: list[Prepared]) -> list[Prepared]:
    """The same for a round's choices read back for the critic."""
    moved = iter(side_by_side([e for s in steps for e, _ in s.factors]))
    for s in steps:
        s.factors = [(next(moved), action) for _, action in s.factors]
    return steps


@dataclass
class Launched:
    """A round whose episodes are submitted to the game processes."""

    round: int
    label: str
    play_id: str
    first: int
    count: int
    kinds: list[str]
    futures: list[Future[Any]]
    began: float
    sources: dict[str, Any] | None = field(default_factory=dict)
    # game_journal plans: the round's saved games (entity_round_games) and their writer.
    games: RoundGames | None = None
    writer: GameWriter | None = None
    resumed: dict[str, Any] | None = None

    def results(self) -> list[dict[str, Any]]:
        # Games return compressed (entity_game.packed_episode); saved games read back on
        # a restart are already whole.
        results = [
            tidy(self.whole_game(i, r)) if isinstance(r, bytes | SavedGame) else r
            for i, r in enumerate(f.result() for f in self.futures)
        ]
        self.finish_writing()
        return results

    def whole_game(self, index: int, held: bytes | SavedGame) -> dict[str, Any]:
        """The game ``held`` in memory; when that copy no longer matches its checksum, the
        same game's saved file, which must match its own. Neither whole: the run stops."""
        if isinstance(held, SavedGame):
            if self.games is None:
                raise ValueError("a saved game without its round's folder")
            return self.games.whole(held.index)
        try:
            return unpack(held)
        except ValueError:
            if self.games is None:
                raise
            self.finish_writing()
            saved = self.games.packed(index)
            result = unpack(saved)
            print(
                f"ALERT {self.label}: game {index} was damaged in memory, its saved file is "
                f"whole and was used instead ({difference(held, saved)})",
                flush=True,
            )
            return result

    def finish_writing(self) -> None:
        """Wait until every returned game is on disk (or recorded as not saved)."""
        if self.writer is not None:
            self.writer.join()


class Trainer:
    def __init__(self, root: Path, name: str) -> None:
        self.root, self.name = root, name
        self.plan = PLANS[name]
        self.out = root / self.plan["area"]
        self.settings = Settings(**self.plan["ppo"])
        self.config = ModelConfig(**self.plan["model"])
        self.start_filter: dict[str, Any] | None = None
        # main-v9: practice fights and branch points from this run's own recent games.
        self.own_sources = any(
            self.plan.get(key)
            for key in (
                "own_fight_starts",
                "branch_points",
                "potion_pairs",
                "removal_pairs",
                "shop_pairs",
                "ancient_pairs",
            )
        )

    def guards(self, others_running: bool = False) -> tuple[Any, Any, Any]:
        """Frozen inputs and the personal profile, checked again at the end. No other game
        may run, except for a reports-only check that says so (``others_running``: its
        games, like training games, each have their own worker and fresh profile)."""
        from spireshift.engine_native import _running_games, _shared_snapshot
        from spireshift.native_a8_boss_checks import SHARED_PROFILE
        from spireshift.native_a8_tactical_session import frozen
        from spireshift.native_normalization_inputs_v2 import context, load

        if not others_running and _running_games():
            raise ValueError("Close STS2 and other native workers first")
        cfg = load(self.root)
        base = context(self.root, cfg)
        self.source_path = self.root / cfg["workspace"] / "chunks" / "fit-p3-raw-r064/shared.json"
        return (
            frozen(self.root, base),
            _shared_snapshot(Path.home() / SHARED_PROFILE),
            (base, frozen, _shared_snapshot, SHARED_PROFILE),
        )

    def check_guards(self, before: Any, profile: Any, tools: Any) -> None:
        base, frozen, snapshot, shared = tools
        if frozen(self.root, base) != before or snapshot(Path.home() / shared) != profile:
            raise ValueError("Frozen inputs or personal profile changed")

    def starts(self) -> list[dict[str, Any]]:
        from spireshift.engine_learning import identified
        from spireshift.native_normalized_actor_v1 import load as load_state

        report = identified(self.root / SOURCE_REPORT)
        recorded = report["players"][str(SOURCE_PLAYER)]["source_state_id"]
        if load_state(self.source_path)[1] != recorded:
            raise ValueError("The fight starts came from a different source state")
        found = [dict(s) for s in json.loads((self.root / SOURCE_STARTS).read_text())]
        rule = self.plan.get("boss_start_filter")
        if rule is None:
            return found
        measured = identified(self.root / rule["report"])
        kept, self.start_filter = filter_starts(found, measured, rule)
        return kept

    def pool(self, hosts: tuple[str | None, str | None] | None = None) -> ProcessPoolExecutor:
        """Game processes; ``hosts`` (declared host, test host report) is for the hand-off check."""
        from spireshift.entity_game import init_worker

        host, test_host = (self.plan.get("host"), None) if hosts is None else hosts
        # The declared game build is made from the declared host: the hand-off check,
        # which compares hosts, plays them without it.
        game_build = self.plan.get("game_build") if hosts is None else None
        return ProcessPoolExecutor(
            self.plan["processes"],
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
            initargs=(
                str(self.root),
                self.plan.get("projection"),
                host,
                test_host,
                game_build,
                self.plan.get("adapter"),
            ),
        )

    def train(self) -> dict[str, Any]:
        before, profile, tools = self.guards()
        starts = self.starts()
        pools = {k: [s for s in starts if s["type"] == k] for k in ("boss", "elite")}
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "weights").mkdir(exist_ok=True)
        # main-v32: folders of game programs whose processes a stop or crash ended.
        tidy_programs(self.out)
        if self.out.parent.name == "entity-learning":
            # Earlier runs that are finished or retired drop their optimizer state, critic
            # history, game saves and failed-game logs (records and weights stay); a paused
            # run keeps everything until a plan ``replaces`` it (entity_retire).
            origin_plan = self.plan.get("continue_from") or {}
            origin_area = origin_plan.get("area")
            keep = [self.out] + ([self.root / origin_area] if origin_area else [])
            # main-v28: and the run whose saved state a weights start takes its critic from.
            state_area = (origin_plan.get("state_from") or {}).get("area")
            keep += [self.root / state_area] if state_area else []
            self.retire_replaced(keep)
            compacted, freed, _ = compact_earlier_runs(
                self.out.parent, keep, PLANS, finished_check=self.plan.get("control_run")
            )
            if compacted:
                print(
                    f"compacted {len(compacted)} earlier runs, freed {freed / 1e9:.1f} GB",
                    flush=True,
                )
            files, freed = sweep_monomod_helpers()
            if files:
                print(f"removed {files} leftover game helper files, {freed / 1e9:.1f} GB")
            free = shutil.disk_usage(self.out).free
            if free < float(self.plan.get("min_free_gb", MIN_FREE_GB)) * 1e9:
                raise ValueError(f"Only {free / 1e9:.1f} GB free on disk; free space first")
        progress_path = self.out / "progress.json"
        state_path = self.out / "trainer-state.pt"
        device = pick_device()
        if progress_path.exists():
            if (why := retirement(self.out)) is not None:
                raise ValueError(f"{self.name} was retired ({why}); it is not resumed")
            progress = json.loads(progress_path.read_text())
            if state_path.exists():
                saved = torch.load(state_path, map_location="cpu", weights_only=False)
            else:
                saved = self.start_state(progress)
            model = EntityPolicy(ModelConfig(**saved["config"]))
            model.load_state_dict(saved["model"])
            ema = EntityPolicy(ModelConfig(**saved["config"]))
            ema.load_state_dict(saved["ema"])
            if state_path.exists():
                progress = settled_progress(self.out, progress, int(saved["round"]))
            if saved["round"] != len(progress["rounds"]):
                raise ValueError("Trainer state and progress record disagree")
            progress.setdefault("resumes", []).append(now())
            if progress.get("boss_start_filter") != self.start_filter:
                raise ValueError("The practice-start filter differs from this run's record")
            if progress.get("cycle_guard", "v2") != self.plan.get("cycle_guard", "v2"):
                raise ValueError("The cycle guard differs from this run's record")
            if progress.get("projection") != projection_identity(
                self.root, self.plan.get("projection")
            ):
                raise ValueError("The player projection differs from this run's record")
            if progress.get("host") != host_identity(self.root, self.plan.get("host")):
                raise ValueError("The game host build differs from this run's record")
            if progress.get("game_build") != game_build_identity(
                self.root, self.plan.get("game_build")
            ):
                raise ValueError("The game build differs from this run's record")
            if progress.get("adapter") != adapter_identity(
                self.root, self.plan.get("host"), self.plan.get("adapter")
            ):
                raise ValueError("The helper add-on differs from this run's record")
            if progress["settings"].get("value_scale", 1.0) != self.settings.value_scale:
                raise ValueError("The value scale differs from this run's record")
            converted = not state_path.exists()  # restarted from the earlier run's state
        else:
            model = new_model(self.config, seed=20261130)
            ema = new_model(self.config, seed=20261130)
            ema.load_state_dict(model.state_dict())
            saved = None
            origin = self.plan.get("continue_from")
            if origin is not None:
                # A copy of an earlier run's trained player; the earlier run is only read.
                source_area = self.root / origin["area"]
                earlier = json.loads((source_area / "progress.json").read_text())
                if origin.get("weights"):
                    # main-v28: an earlier run's saved weights files, with another run's
                    # critic (``weights_start``).
                    saved = weights_start(self.root, origin)
                else:
                    saved = torch.load(
                        source_area / "trainer-state.pt", map_location="cpu", weights_only=False
                    )
                if origin["round"] == "latest":
                    # The round the earlier run was stopped after; recorded below.
                    origin = {**origin, "round": saved["round"]}
                    if len(earlier["rounds"]) != saved["round"]:
                        raise ValueError("The earlier run's state and progress disagree")
                if saved["round"] != origin["round"] or len(earlier["rounds"]) < origin["round"]:
                    raise ValueError("The earlier run is not at the declared round")
                saved = grow_facts(saved, self.config.fact_rows)
                model.load_state_dict(saved["model"])
                ema.load_state_dict(saved["ema"])
                if self.settings.separate_critic and "critic" not in saved:
                    # The critic starts as a copy of the earlier run's network (whose
                    # value outputs it continues), with that network's optimizer moments.
                    saved = {
                        **saved,
                        "critic": saved["model"],
                        "critic_optimizer": saved["optimizer"],
                    }
            converted = origin is not None
            decay = self.plan.get("learning_rate_decay")
            offset = int(origin["round"]) if decay and decay.get("continue") and origin else 0
            schedule = {
                "learning_rate": self.settings.learning_rate
                if decay is None
                else decayed_rate(self.settings.learning_rate, decay, 1, offset),
                "runs_per_round": self.plan["runs_per_round"],
                "best_floor": None,
                "best_round": 0,
                "changes": [],
                **({"round_offset": offset} if offset else {}),
            }
            if origin is not None and self.plan.get("live_tuning"):
                # main-v16: the player's schedule continues from the rate the earlier run
                # had reached (its next round's), with no jump; see entity_tuning.
                schedule["learning_rate"] = float(earlier["schedule"]["learning_rate"])
                if earlier["schedule"].get("critic_learning_rate") is not None:
                    # main-v17: so does the critic's, when its schedule says "continue".
                    schedule["critic_learning_rate"] = float(
                        earlier["schedule"]["critic_learning_rate"]
                    )
            if origin is not None and origin.get("inherit_schedule"):
                # Continue the earlier run's declared schedule where it stood at that round.
                inherited = earlier["schedule"]
                if (
                    earlier["rounds"][origin["round"] - 1]["learning_rate"]
                    != (inherited["learning_rate"])
                    or len(earlier["rounds"]) != origin["round"]
                ):
                    raise ValueError("The earlier run's schedule moved past the declared round")
                schedule.update(
                    learning_rate=inherited["learning_rate"],
                    runs_per_round=inherited["runs_per_round"],
                    best_floor=inherited["best_floor"],
                )
                schedule["changes"].append(
                    {
                        "after_round": 0,
                        "inherited_from": origin["area"],
                        "learning_rate": inherited["learning_rate"],
                        "runs_per_round": inherited["runs_per_round"],
                        "level": inherited["best_floor"],
                    }
                )
            progress = {
                "schema_version": SCHEMA,
                "plan": self.name,
                "started": now(),
                "encoder_id": self.config.as_dict()["encoder_id"],
                "reward_id": reward_id(self.settings),
                "model_config": self.config.as_dict(),
                "parameters": model.parameter_count(),
                "settings": self.settings.__dict__,
                "schedule": schedule,
                "boss_start_filter": self.start_filter,
                "cycle_guard": self.plan.get("cycle_guard", "v2"),
                "projection": projection_identity(self.root, self.plan.get("projection")),
                "host": host_identity(self.root, self.plan.get("host")),
                "game_build": game_build_identity(self.root, self.plan.get("game_build")),
                "adapter": adapter_identity(
                    self.root, self.plan.get("host"), self.plan.get("adapter")
                ),
                "continued_from": None
                if origin is None
                else {**origin, "model_id": model_identity(model), "ema_id": model_identity(ema)},
                "value_head_conversion": None
                if origin is None
                else value_conversion(earlier["settings"], self.settings),
                "next_world": 1,
                "interrupted_rounds": [],
                "rounds": [],
                "development": [],
            }
        model.to(device)
        ema.to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=progress["schedule"]["learning_rate"],
            weight_decay=self.settings.weight_decay,
        )
        if saved is not None:
            optimizer.load_state_dict(saved["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = progress["schedule"]["learning_rate"]
        critic, critic_optimizer = self.critic(saved, model, optimizer, progress, device)
        shadow, shadow_optimizer, head_optimizer = self.shadow_critic(
            saved, critic, progress, device
        )
        if self.plan.get("live_tuning"):
            self.start_tuning(progress)
        conversion = progress.get("value_head_conversion")
        if converted and conversion is not None:
            # The earlier run's value output in this run's value units (recorded at start).
            convert_value_head(model, optimizer, conversion["factor"])
            convert_value_head(ema, None, conversion["factor"])
            if (model_identity(model), model_identity(ema)) != (
                conversion.get("model_id", model_identity(model)),
                conversion.get("ema_id", model_identity(ema)),
            ):
                raise ValueError("The converted value output differs from this run's record")
            conversion.update(model_id=model_identity(model), ema_id=model_identity(ema))
        # game_journal plans: a stopped round whose games were saved one by one picks up
        # where it stopped (entity_round_games); any other is retired as before.
        self.resuming = self.resumable(progress, model)
        for key in ("round_in_progress", "round_ahead"):
            if progress.get(key) and progress[key]["round"] not in self.resuming:
                # An interrupted round's worlds stay used; its episodes never become experience.
                progress["interrupted_rounds"].append(progress.pop(key))
        self.tidy_round_games(progress)
        atomic_json(progress_path, progress)
        if self.plan.get("deck_lessons"):
            # main-v37: older critics whose forecasts are averaged with this run's own.
            entity_decks.keep_judges(
                self.out / entity_decks.JUDGES, [self.root / x for x in self.plan["deck_judges"]]
            )
        overlap = bool(self.plan.get("overlap"))
        if overlap and not self.settings.decoupled:
            raise ValueError("Overlapped rounds need decoupled PPO")
        pool = self.pool()
        # The loaded copies of every network and optimizer (0.6 GB) have done their work.
        saved = None
        watch = MemoryWatch().start()
        last_end: float | None = None
        ahead: Launched | None = None
        stopped_after: int | None = None
        try:
            if (cut_off := self.missing_test(progress)) is not None:
                # The saved state's averaged weights are that round's.
                print(f"The test of round {cut_off} was cut off; playing it again", flush=True)
                label = f"dev-ema-r{cut_off:04d}"
                for folder in sorted((self.out / "probes").glob(f"{label}-*")):
                    move_cut_off_probe(self.out, label, folder.name)
                self.run_test(pool, progress, progress_path, ema, cut_off, watch)
            while len(progress["rounds"]) < self.plan["rounds"]:
                r = len(progress["rounds"]) + 1
                launched = ahead or self.launch(pool, progress, progress_path, model, pools, r)
                ahead = None
                watch.phase = "waiting_for_games"
                if launched.round != r:
                    raise ValueError("Rounds launched out of order")
                results = launched.results()
                launched.futures.clear()  # the raw episodes now live only in ``results``
                played = time.monotonic() - launched.began
                watch.mark("results_received")
                watch.phase = "preparing"
                taken = None
                # main-v16: the live settings for this round's sources, credit and update,
                # read once between rounds (entity_tuning); other plans use their own.
                settings, plan, tuned = self.settings, self.plan, None
                if self.plan.get("live_tuning"):
                    settings, plan, tuned = self.tune(progress, r, optimizer, critic_optimizer)
                if shadow_optimizer is not None:
                    # main-v27: the shadow critic learns at the critic's rate.
                    for group in shadow_optimizer.param_groups:
                        group["lr"] = float(
                            progress["schedule"].get("critic_learning_rate")
                            or progress["schedule"]["learning_rate"]
                        )
                # main-v17: the critic learns in its own phase (entity_ppo.fit_critic).
                own_phase = critic is not None and settings.critic_epochs > 0
                pair_starts: dict[tuple[str, int], str] = {}
                if self.own_sources:
                    # This round's own runs give the next round's practice fights and branch
                    # points (chosen from public facts with a declared stream, never outcomes).
                    own_runs = [
                        x for x, k in zip(results, launched.kinds, strict=True) if k == "run"
                    ]
                    sources = select_sources(
                        own_runs,
                        plan,
                        random.Random(f"entity-{self.name}-sources-{launched.label}"),
                        r,
                    )
                    save_sources(self.out / "sources", sources)
                    if own_phase:
                        # main-v17: this round's pair starts, for the credit check.
                        pair_starts = {
                            (s["seed"], int(s["index"])): start_key(s) for s in sources["branches"]
                        }
                    taken = {
                        "own_fights": len(sources["own_fights"]),
                        "branches": len(sources["branches"]),
                        "shortfall": sources["shortfall"],
                    }
                    del own_runs, sources
                # A requested stop after this round (tuning.json "stop_after_round") starts
                # no next round, so nothing is left half played.
                stop_here = self.stop_requested(r) is not None
                if overlap and r < self.plan["rounds"] and not stop_here:
                    # The next round starts now with the weights from before this update:
                    # always exactly one update behind, however long either side takes.
                    ahead = self.launch(pool, progress, progress_path, model, pools, r + 1, True)
                began, play_id, kinds = launched.began, launched.play_id, launched.kinds
                schedule = progress["schedule"]
                first, count = launched.first, launched.count
                try:
                    failed = check_failures(results, f"round {r}")
                except ValueError:
                    # Keep what the machine looked like and what the failed games said, with
                    # the stopped round, so the next resume retires it with this record.
                    stopped = progress["round_in_progress"]
                    stopped["memory_detail"] = watch.report()
                    stopped["failure_errors"] = dict(
                        Counter(
                            str(x.get("error"))[:160] for x in results if x["status"] == "failed"
                        ).most_common()
                    )
                    atomic_json(progress_path, progress)
                    raise
                if any(x["status"] != "failed" and x["model_id"] != play_id for x in results):
                    raise ValueError("An episode was played by different weights")
                # Summaries first, so the raw episodes can be let go of as soon as they are
                # prepared rather than being held through the update.
                runs = [x for x, k in zip(results, kinds, strict=True) if k == "run"]
                fights = [(x, k) for x, k in zip(results, kinds, strict=True) if k != "run"]
                # main-v35: the headline is the ordinary games'; themed games have their own.
                summaries: dict[str, Any] = {
                    "runs": run_summary([x for x in runs if not x.get("theme")]),
                    "fights": fight_summary([x for x, _ in fights], [k for _, k in fights]),
                    "timing": timing(results),
                }
                if self.plan.get("themes"):
                    summaries["themes"] = entity_themes.theme_report(runs, self.plan["themes"])
                if self.plan.get("choice_log"):
                    write_choice_log(self.out / "choice-log" / f"{launched.label}.json.gz", runs)
                if self.plan.get("practice_log"):
                    # main-v19: every practice fight's own result, one line each.
                    write_practice_log(
                        self.out / "practice" / f"{launched.label}.jsonl.gz", results, kinds
                    )
                if self.plan.get("human_templates"):
                    # main-v19: a sample of this round's map menus, the shapes the human
                    # games' examples are written in (entity_human); reports only.
                    write_templates(self.out / "templates", launched.label, runs, r)
                if self.own_sources:
                    summaries.update(
                        own_fights=summarize_own(results, kinds),
                        branch_games=branch_summary(results, kinds),
                        seconds_by_kind=seconds_by_kind(results, kinds),
                    )
                clean = [x for x in results if x["status"] != "failed"]
                del runs, fights, results
                hp_report = None
                if shadow is not None and critic is not None:
                    # main-v27 (reports only): both critics' values with more HP.
                    hp_report = self.hp_report(clean, critic, shadow, device, r)
                t = time.monotonic()
                pairing: dict[str, Any] = {}
                accuracy: list[tuple[Any, Any, Any, float, float]] | None = (
                    [] if self.plan.get("critic_report") else None
                )
                credits: dict[str, Any] = {}
                credit_report: dict[str, Any] = {}
                pair_results: list[dict[str, Any]] = []
                # main-v36: every card's text as decks show it, kept from round to round.
                library = (
                    entity_scores.load_library(self.out / CARD_TEXTS)
                    if self.plan.get("card_scores")
                    else None
                )
                steps = prepare(
                    clean,
                    value_function(model if critic is None else critic, device),
                    settings,
                    encoder_for(self.config.encoder),
                    pairing,
                    accuracy=accuracy,
                    floor_value=floor_table(progress, settings.critic_rounds)
                    if own_phase
                    else None,
                    starts=pair_starts if own_phase else None,
                    credits=credits if own_phase else None,
                    credit_report=credit_report if own_phase else None,
                    pair_results=pair_results if own_phase else None,
                    shadow=None if shadow is None else scores(shadow, device),
                    policy_scores=scores(model, device)
                    if shadow is not None and settings.pair_head_mix > 0.0
                    else None,
                    library=library,
                )
                lessons, held_menus, lesson_work = self.deck_lessons(
                    clean, critic, settings, library, device, r
                )
                if lesson_work is not None:
                    credit_report["decks"] = lesson_work
                if library:
                    atomic_json(self.out / CARD_TEXTS, library)
                holdout: set[int] = set()
                if own_phase and self.plan.get("themes"):
                    save_themes(self.out / HISTORY_DIR, r, clean)
                if own_phase:
                    runs_here = [i for i, e in enumerate(clean) if e.get("kind") == "run"]
                    held = max(1, round(settings.critic_holdout * len(runs_here)))
                    holdout = set(
                        random.Random(f"entity-{self.name}-holdout-{r}").sample(
                            runs_here, min(held, len(runs_here))
                        )
                    )
                sample = (
                    None if accuracy is None or critic is None else critic_sample(steps, holdout)
                )
                episodes, prepared_steps = len(clean), len(steps)
                del clean
                checked_credit = None
                new_pairs: list[Any] = []
                head_report: dict[str, Any] | None = None
                if own_phase:
                    checked_credit = self.check_credit(progress, r, credits, pair_results)
                    if shadow is not None:
                        # main-v27: this round's pairs, checked by the head before it
                        # learns from them (pairs it has never seen).
                        new_pairs = pair_examples(pair_results, r)
                        head_report = {"unseen": check_head(shadow, new_pairs, device)}
                    del credits, pair_results
                prepared_seconds = time.monotonic() - t
                # The round's raw episodes are gone; give their memory back to the Mac
                # before learning needs the room.
                if device.type == "mps":
                    torch.mps.empty_cache()  # the forecasts' buffers fit no update
                watch.mark("prepared", release_free_memory())
                watch.phase = "learning"
                t = time.monotonic()
                work = fit(
                    model,
                    ema,
                    optimizer,
                    steps,
                    settings,
                    device,
                    seed=r,
                    critic=critic,
                    critic_optimizer=critic_optimizer,
                    train_critic=not own_phase,
                )
                if lessons:
                    # main-v37: card offers behind several decks, in a step of their own.
                    draw = random.Random(f"entity-{self.name}-anchors-{r}")
                    if not settings.deck_steady:
                        held_menus = entity_decks.anchors_of(steps, entity_decks.ANCHORS, draw)
                    work["decks"] = entity_decks.fit_lessons(
                        model, ema, lessons, held_menus, settings, device, seed=r
                    )
                    if device.type == "mps":
                        # The lessons' cached GPU buffers fit no later step: kept, they
                        # sat under the critic's own and raised main-v38's peak by 1-4 GB.
                        torch.mps.empty_cache()
                del lessons, held_menus
                critic_work = None
                if own_phase and critic is not None and critic_optimizer is not None:
                    policy_seconds = time.monotonic() - t
                    if device.type == "mps":
                        torch.mps.empty_cache()
                    train_steps, held_steps = self.critic_data(steps, holdout, r, settings)
                    del steps
                    watch.phase = "critic"
                    critic_work = fit_critic(
                        critic,
                        critic_optimizer,
                        train_steps,
                        held_steps,
                        settings,
                        device,
                        seed=r,
                    )
                    critic_work["history_rounds"] = self.history_rounds(r, settings.critic_rounds)
                    if getattr(self, "human_report", None) is not None:
                        critic_work["human"] = self.human_report
                    critic_work["policy_seconds"] = round(policy_seconds, 1)
                    critic_work["seconds"] = round(time.monotonic() - t - policy_seconds, 1)
                    if shadow is not None and shadow_optimizer is not None:
                        watch.phase = "shadow_critic"
                        shadow_work = self.fit_shadow(
                            shadow, shadow_optimizer, train_steps, held_steps, settings, device, r
                        )
                        if head_optimizer is not None and head_report is not None:
                            folder = self.out / PAIR_DIR
                            save_pairs(folder, r, new_pairs)
                            head_report["fit"] = fit_head(
                                shadow, head_optimizer, load_pairs(folder, r), device, seed=r
                            )
                        critic_work["shadow"] = shadow_work
                    del train_steps, held_steps
                    self.prune_history(r)
                else:
                    del steps
                fit_seconds = time.monotonic() - t
                report_accuracy = None
                if accuracy is not None:
                    report_accuracy = {"unseen": critic_accuracy(accuracy)}
                    if sample is not None and critic is not None:
                        report_accuracy["seen_sample"] = sample_after_update(
                            sample, value_function(critic, device)
                        )
                    del accuracy, sample
                if device.type == "mps":
                    torch.mps.empty_cache()
                watch.mark("fitted", release_free_memory())
                watch.phase = "recording"
                entry = {
                    "round": r,
                    **({"speedups": self.plan["speedups"]} if self.plan.get("speedups") else {}),
                    **self.save_start_record(launched.label),
                    "play_model_id": play_id,
                    "label": launched.label,
                    "worlds": [first, first + count - 1],
                    "runs": summaries["runs"],
                    **({"themes": summaries["themes"]} if "themes" in summaries else {}),
                    "fights": summaries["fights"],
                    "fit": work,
                    "timing": summaries["timing"],
                    "learning_rate": schedule["learning_rate"],
                    "play_seconds": round(played, 1),
                    "prepare_seconds": round(prepared_seconds, 1),
                    "fit_seconds": round(fit_seconds, 1),
                    "memory": memory(device),
                    "memory_detail": watch.report(
                        learner_holdings(
                            model, ema, optimizer, episodes=episodes, prepared_steps=prepared_steps
                        )
                    ),
                    "round_seconds": round(time.monotonic() - began, 1),
                    "finished_at": round(time.time(), 1),
                    "round_interval_seconds": None
                    if last_end is None
                    else round(time.monotonic() - last_end, 1),
                    "overlapped": overlap,
                    "failed": failed,
                    "device": str(device),
                }
                if tuned is not None:
                    entry["critic_learning_rate"] = schedule.get("critic_learning_rate")
                    entry["tuning"] = tuned
                if launched.games is not None:
                    entry["saved_games"] = {
                        "saved": launched.writer.saved if launched.writer else 0,
                        "not_saved": launched.writer.problems if launched.writer else [],
                        **({"resumed": launched.resumed} if launched.resumed else {}),
                    }
                if report_accuracy is not None:
                    entry["critic_accuracy"] = report_accuracy
                if critic is not None and critic.config.extra_heads:
                    # main-v21: the critic's side predictions, extra heads included.
                    entry["critic_side_outputs"] = [
                        *VALUE_HEADS[1:],
                        *EXTRA_HEADS[: critic.config.extra_heads],
                    ]
                if hp_report is not None:
                    entry["hp_check"] = hp_report
                if head_report is not None:
                    entry["pair_head"] = head_report
                if own_phase:
                    entry["critic_phase"] = critic_work
                    entry["credit"] = credit_report
                    entry["credit_check"] = checked_credit
                    entry["holdout_games"] = len(holdout)
                    entry["floor_targets"] = credit_report.pop("floor_targets", {})
                if self.own_sources:
                    entry.update(
                        own_fights=summaries["own_fights"],
                        branches={**pairing, "games": summaries["branch_games"]},
                        seconds_by_kind=summaries["seconds_by_kind"],
                        sources_played=launched.sources,
                        sources_taken=taken,
                    )
                self.update_schedule(progress, entry, optimizer, critic_optimizer)
                if self.plan.get("behaviour_alarms"):
                    # main-v28 (reports only): behaviour rates against the first round's.
                    first_rates = next(
                        (x["behaviour"] for x in progress["rounds"] if "behaviour" in x), None
                    )
                    entry["behaviour"] = odds_alarm(
                        behaviour_report((entry.get("runs") or {}).get("deck") or {}, first_rates),
                        entry.get("fit") or {},
                    )
                progress["rounds"].append(entry)
                progress.pop("round_in_progress", None)
                if "round_ahead" in progress:
                    progress["round_in_progress"] = progress.pop("round_ahead")
                last_end = time.monotonic()
                # The state and the record are two files: the record is written beside the
                # old one first, so a crash between the two loses neither (settled_progress).
                atomic_json(self.out / NEXT_PROGRESS, progress)
                self.save_state(
                    state_path,
                    model,
                    ema,
                    optimizer,
                    r,
                    critic,
                    critic_optimizer,
                    shadow,
                    shadow_optimizer,
                    head_optimizer,
                )
                self.prune(r)
                if self.out.parent.name == "entity-learning":
                    # The game processes' leftover /tmp helper copies (entity_retire).
                    sweep_monomod_helpers()
                if self.plan.get("tidy_save_failures"):
                    # main-v26: earlier rounds' save-start failure game logs (the reasons stay).
                    tidy_failures(self.out, r)
                if self.plan.get("keep_probe_rounds"):
                    # main-v29: older rounds' kept and failed game logs (each reason stays).
                    tidy_probes(self.out, r - int(self.plan["keep_probe_rounds"]))
                atomic_json(progress_path, progress)
                (self.out / NEXT_PROGRESS).unlink(missing_ok=True)
                if launched.games is not None:
                    launched.games.remove()  # the update that used them is saved
                if self.plan.get("console") == "short":
                    print(short_round(entry), flush=True)
                    if any(row["games"] for row in (entry.get("themes") or {}).values()):
                        print(entity_themes.theme_line(entry["themes"]), flush=True)
                    for alarm in shown_alarms(progress["rounds"]):
                        print(f"  ALERT r{r}: {alarm}", flush=True)
                    if tuned is not None and (tuned["changed"] or tuned["problems"]):
                        print(tuning_line(entry), flush=True)
                    if own_phase:
                        print(critic_line(entry), flush=True)
                        extra = shadow_line(entry)
                        if extra is not None:
                            print(extra, flush=True)
                else:
                    print(json.dumps(round_line(entry)), flush=True)
                if r % self.plan["development_every"] == 0:
                    self.run_test(pool, progress, progress_path, ema, r, watch)
                request = self.stop_requested(r)
                if request is None and (drift := self.drifting(progress)) is not None:
                    print(f"  ALERT r{r}: {drift}; stopping after this round", flush=True)
                    request = DRIFT
                if request is not None and len(progress["rounds"]) < self.plan["rounds"]:
                    stopped_after = r
                    progress.setdefault("stops", []).append(
                        {"after_round": r, "at": now(), "request": request}
                    )
                    atomic_json(progress_path, progress)
                    break
        finally:
            watch.stop()
            # Games already running finish (and are saved); games not yet started are not.
            pool.shutdown(wait=True, cancel_futures=True)
            if ahead is not None:
                ahead.finish_writing()
        if stopped_after is not None:
            self.clear_stop_request(stopped_after)
            left = (
                ""
                if ahead is None or ahead.writer is None
                else (f"; {ahead.writer.saved} games of round {ahead.round} saved for the restart")
            )
            why = {
                LOW_DISK: "because the disk is nearly full (free space, then rerun)",
                DRIFT: "because it backs out of more and more campfire upgrades",
            }.get(progress["stops"][-1]["request"], "as asked (tuning.json stop_after_round)")
            print(
                f"Stopped after round {stopped_after} {why}"
                f"{left}. Rerun the same command to continue.",
                flush=True,
            )
        self.check_guards(before, profile, tools)
        finished: dict[str, Any] = progress
        return finished

    def run_test(
        self,
        pool: ProcessPoolExecutor,
        progress: dict[str, Any],
        progress_path: Path,
        ema: EntityPolicy,
        r: int,
        watch: MemoryWatch,
    ) -> None:
        """Round r's test: the averaged weights play the fixed test games."""
        path = self.out / "weights" / f"ema-r{r:04d}.pt"
        save_weights(path, ema)
        watch.phase = "development_panel"
        development = self.panel(pool, path, self.plan["development_worlds"], "dev")
        development["round"] = r
        development["finished_at"] = round(time.time(), 1)
        if len(self.plan["development_worlds"]) > FIRST_TEST_GAMES:
            development["first_128"] = first_games(development)
        development["memory_detail"] = watch.report()
        development["last_3_tests"] = recent_tests([*progress["development"], development])
        if self.plan.get("console") == "short":
            earlier, label = self.previous_test(progress)
            development["paired_vs_previous"] = (
                None if earlier is None else paired_difference(earlier, development, label)
            )
            if self.plan.get("boss_report") and earlier is not None:
                development["paired_bosses"] = paired_bosses(earlier, development)
        if self.plan.get("behaviour_alarms"):
            # main-v28 (reports only): the test's behaviour against the first test.
            first_test = next(
                (d["behaviour"] for d in progress["development"] if "behaviour" in d),
                None,
            )
            development["behaviour"] = behaviour_report(development["deck"], first_test)
        progress["development"].append(development)
        self.prune_ema(progress)
        atomic_json(progress_path, progress)
        print(f"\n{test_banner(development)}", flush=True)
        if self.plan.get("console") == "short":
            print(f"{short_test(development)}\n", flush=True)
            for alarm in (development.get("behaviour") or {}).get("alarms") or ():
                print(f"  ALERT test r{r}: {alarm}\n", flush=True)
        else:
            print(f"{json.dumps(test_line(development))}\n", flush=True)

    def missing_test(self, progress: dict[str, Any]) -> int | None:
        """main-v30 (``rerun_missing_tests``): the saved round whose test was cut off, if
        any. A test runs after its round is saved, so a stop during it left no trace of it
        and the restart went on to the next round without it."""
        r = len(progress["rounds"])
        if not self.plan.get("rerun_missing_tests") or r == 0:
            return None
        if r % self.plan["development_every"] != 0:
            return None
        return None if any(d["round"] == r for d in progress["development"]) else r

    def retire_replaced(self, keep: list[Path]) -> None:
        """Retire the paused runs this plan says it ``replaces`` (entity_retire)."""
        kept = {p.resolve() for p in keep}
        for name in self.plan.get("replaces") or ():
            folder = self.out.parent / name
            if folder.resolve() in kept:
                raise ValueError(f"{self.name} starts from {name}, so it cannot retire it yet")
            if folder.is_dir() and retire(folder, self.name, f"replaced by {self.name}"):
                print(f"retired {name}: replaced by {self.name}", flush=True)

    def launch(
        self,
        pool: ProcessPoolExecutor,
        progress: dict[str, Any],
        progress_path: Path,
        model: EntityPolicy,
        pools: dict[str, list[dict[str, Any]]],
        r: int,
        ahead: bool = False,
    ) -> Launched:
        """Save this round's play weights, declare its worlds and submit its episodes."""
        began = time.monotonic()
        key = "round_ahead" if ahead else "round_in_progress"
        if r in getattr(self, "resuming", {}):
            return self.relaunch(pool, progress, progress_path, key, self.resuming.pop(r))
        play_path = self.out / "weights" / f"play-r{r:04d}.pt"
        play_id = save_weights(play_path, model)
        schedule = progress["schedule"]
        count = schedule["runs_per_round"]
        first = progress["next_world"]
        train_worlds = worlds(self.plan["train_prefix"], first, count, 5)
        progress["next_world"] = first + count
        progress[key] = {"round": r, "worlds": [first, first + count - 1]}
        atomic_json(progress_path, progress)
        # A round retried after an interruption gets its own label, so no stream,
        # sample or probe folder of the interrupted try is ever played again.
        retry = 1 + sum(x["round"] == r for x in progress["interrupted_rounds"])
        label = f"r{r:04d}" if retry == 1 else f"r{r:04d}t{retry}"
        progress[key]["label"] = label
        atomic_json(progress_path, progress)
        rng = random.Random(f"entity-{self.name}-round-{label}")
        themed = self.themed_games(progress, count, label)
        jobs: list[dict[str, Any]] = []
        kinds: list[str] = []
        for i, seed in enumerate(train_worlds):
            jobs.append(
                {
                    "kind": "run",
                    "seed": seed,
                    "stream": f"{seed}|entity-{label}",
                    "tag": f"{label}-run-{i:03d}",
                    "model_path": str(play_path),
                    "out": str(self.out),
                    "maximum_decisions": self.plan["run_maximum_decisions"],
                    "cycle_guard": self.plan.get("cycle_guard", "v2"),
                    **self.speedups(),
                    **self.fight_rule(),
                    "choice_log": bool(self.plan.get("choice_log")),
                    **self.exploration(progress),
                    **themed[i],
                    # main-v12: the first few runs of a round keep their whole record.
                    "keep_record": i < self.plan.get("kept_records", 0),
                }
            )
            kinds.append("run")
        for kind, wanted in self.plan["fight_starts"].items():
            chosen = rng.sample(pools[kind], min(wanted, len(pools[kind])))
            for s in chosen:
                for a in range(self.plan["fight_attempts"][kind]):
                    jobs.append(
                        {
                            "kind": "fight",
                            "seed": s["seed"],
                            "start": s,
                            "source_path": str(self.source_path),
                            "stream": f"{s['seed']}#{s['index']}|entity-{label}-a{a:02d}",
                            "tag": f"{label}-{kind}-{s['seed'][-4:]}-{s['index']}-{a:02d}",
                            "model_path": str(play_path),
                            "out": str(self.out),
                            **self.speedups(),
                            **self.fight_rule(),
                        }
                    )
                    kinds.append(kind)
        played = self.own_jobs(jobs, kinds, r, label, play_path) if self.own_sources else None
        taken = [j["tag"] for j in jobs if (self.out / "probes" / j["tag"]).exists()]
        if taken:
            raise ValueError(f"Probe folders already exist, refusing to reuse: {taken[:3]}")
        games = None
        if self.plan.get("game_journal"):
            # Declared before any game starts; the record names it only once it exists.
            games = RoundGames.create(self.out, label, r, play_id, jobs, kinds, played)
            progress[key].update(play_id=play_id, saved_games=ROUND_GAMES_SCHEMA)
            atomic_json(progress_path, progress)
        submitted = self.submit(pool, dict(enumerate(jobs)), label)
        futures = [submitted[i] for i in range(len(jobs))]
        writer = None
        if games is not None:
            writer = GameWriter(games, {f: i for i, f in enumerate(futures)}, futures)
            writer.start()
        return Launched(
            r, label, play_id, first, count, kinds, futures, began, played, games, writer
        )

    def submit(
        self, pool: ProcessPoolExecutor, jobs: dict[int, dict[str, Any]], label: str
    ) -> dict[int, Future[Any]]:
        """Submit declared jobs ({index: job}); a future for each index.

        With save starts (entity_save_start) side games start from their source game's
        room-entry saves; every job plays and records exactly as declared otherwise."""
        from spireshift.entity_game import packed_episode
        from spireshift.entity_save_start import (
            SaveStartDispatch,
            episode_from_save,
            prefix_saves,
        )

        if not self.plan.get("save_starts"):
            return {i: pool.submit(packed_episode, job) for i, job in jobs.items()}
        dispatch = SaveStartDispatch(pool, packed_episode, prefix_saves, episode_from_save)
        self.dispatches = [*getattr(self, "dispatches", [])[-3:], (label, dispatch)]
        return dispatch.submit(jobs, label)

    def save_start_record(self, label: str) -> dict[str, Any]:
        """What the round's record names about save starts (none without them)."""
        if not self.plan.get("save_starts"):
            return {}
        stats = {"prefix_jobs": 0, "from_saves": 0, "in_full": 0, "prefix_failed": 0}
        fell_back = 0
        for name, dispatch in getattr(self, "dispatches", []):
            if name == label:
                for key in stats:
                    stats[key] += dispatch.stats[key]
                fell_back += dispatch.fell_back()
        stats["failed_from_save_then_in_full"] = fell_back
        return {"save_starts": {"version": SAVE_STARTS, **stats}}

    def relaunch(
        self,
        pool: ProcessPoolExecutor,
        progress: dict[str, Any],
        progress_path: Path,
        key: str,
        found: tuple[dict[str, Any], RoundGames, dict[str, Any]],
    ) -> Launched:
        """A stopped round again: its saved games as they are, every other job from its
        declaration (same world and streams, from the beginning). See entity_round_games."""
        began = time.monotonic()
        record, games, declaration = found
        saved, aside = games.load(declaration)
        jobs, kinds = declaration["jobs"], declaration["kinds"]
        futures: list[Future[Any]] = []
        fresh: dict[Future[Any], int] = {}
        moved = 0
        again: dict[int, dict[str, Any]] = {}
        for index, job in enumerate(jobs):
            if index not in saved:
                moved += move_cut_off_probe(self.out, record["label"], job["tag"])
                # main-v27: its save-start failure from the stopped try is renamed too, so
                # the replay records (and the round counts) only its own fall-backs.
                rename_earlier_failure(self.out, job["tag"])
                again[index] = job
        submitted = self.submit(pool, again, record["label"])
        for index in range(len(jobs)):
            if index in saved:
                done: Future[dict[str, Any]] = Future()
                done.set_result(saved[index])
                futures.append(done)
                continue
            future = submitted[index]
            fresh[future] = index
            futures.append(future)
        del saved
        resumed = {
            "at": now(),
            "saved_games_used": len(jobs) - len(fresh),
            "played_again": len(fresh),
            "cut_off_probe_folders_moved": moved,
            "set_aside": aside,
        }
        record.setdefault("resumes", []).append(resumed)
        progress[key] = record
        atomic_json(progress_path, progress)
        writer = GameWriter(games, fresh, futures)
        writer.start()
        first, last = record["worlds"]
        print(
            f"Round {record['round']} ({record['label']}) continues: "
            f"{resumed['saved_games_used']} saved games used, {len(fresh)} played again"
            + (f", {len(aside)} damaged files set aside" if aside else ""),
            flush=True,
        )
        return Launched(
            int(record["round"]),
            record["label"],
            declaration["play_id"],
            first,
            last - first + 1,
            kinds,
            futures,
            began,
            declaration["sources"],
            games,
            writer,
            resumed,
        )

    def resumable(
        self, progress: dict[str, Any], model: EntityPolicy
    ) -> dict[int, tuple[dict[str, Any], RoundGames, dict[str, Any]]]:
        """The stopped rounds that can continue from their saved games, by round."""
        found: dict[int, tuple[dict[str, Any], RoundGames, dict[str, Any]]] = {}
        if not self.plan.get("game_journal"):
            return found
        done = len(progress["rounds"])
        for key, expected in (("round_in_progress", done + 1), ("round_ahead", done + 2)):
            record = progress.get(key)
            if not record or record.get("saved_games") != ROUND_GAMES_SCHEMA:
                continue  # a round launched without saved games
            if record["round"] != expected or "failure_errors" in record:
                continue  # stopped by too many failures: retired, as always
            if key == "round_ahead" and expected - 1 not in found:
                continue  # its round before is played again: it would be two updates behind
            games = RoundGames(self.out, record["label"])
            try:
                declaration = games.declaration()
            except (OSError, ValueError, KeyError):
                continue
            if (
                declaration["round"] != record["round"]
                or declaration["play_id"] != record["play_id"]
            ):
                continue
            play_path = self.out / "weights" / f"play-r{record['round']:04d}.pt"
            if not play_path.exists():
                continue
            weights = torch.load(play_path, map_location="cpu", weights_only=False)
            if weights.get("model_id") != record["play_id"]:
                continue
            if key == "round_ahead" and record["play_id"] != model_identity(model):
                continue  # the next round always plays the weights before this update
            if not self.plan.get("overlap") and record["play_id"] != model_identity(model):
                continue
            found[int(record["round"])] = (record, games, declaration)
        return found

    def tidy_round_games(self, progress: dict[str, Any]) -> None:
        """Delete saved games of rounds whose update is saved; set any other unused
        folder aside, unread (entity_round_games)."""
        folder = self.out / ROUND_GAMES_FOLDER
        if not folder.exists():
            return
        keep = {record["label"] for record, _, _ in self.resuming.values()}
        for path in sorted(folder.iterdir()):
            if not path.is_dir() or path.name in keep:
                continue
            try:
                declared = json.loads((path / "round.json").read_text())
                n = int(declared["round"])
                entry = progress["rounds"][n - 1] if 1 <= n <= len(progress["rounds"]) else {}
                # Used: the saved round with this label, played by these weights.
                used = (
                    declared.get("label") == path.name
                    and entry.get("label") == path.name
                    and entry.get("play_model_id") == declared.get("play_id")
                )
            except (OSError, ValueError, KeyError, TypeError):
                used = False
            if used:
                shutil.rmtree(path)
            else:
                set_aside(self.out, path, "not used by the restart")

    def stop_requested(self, r: int) -> bool | int | str | None:
        """The tuning.json stop request that applies after round r, if any; or "low_disk"
        when the disk holding a run's folder has less than ``min_free_gb`` free (default
        20 GB), so the run stops cleanly between rounds instead of filling the disk."""
        if self.out.parent.name == "entity-learning":
            free = shutil.disk_usage(self.out).free
            if free < float(self.plan.get("min_free_gb", MIN_FREE_GB)) * 1e9:
                print(f"Only {free / 1e9:.1f} GB free on disk; stopping after this round")
                return LOW_DISK
        if not self.plan.get("live_tuning"):
            return None
        request, problem = entity_tuning.stop_request(self.out / TUNING_FILE)
        if problem is not None:
            print(f"tuning.json: {problem}; no stop", flush=True)
        if request is True or request == r:
            return request
        return None

    def drifting(self, progress: dict[str, Any]) -> str | None:
        """main-v31: why the run should stop itself (``drift_stop``), if it should."""
        if "stop_smith_cancel" not in self.plan:
            return None
        applied = (progress.get("live_tuning") or {}).get("applied") or {}
        limit = float(applied.get("stop_smith_cancel", self.plan["stop_smith_cancel"]))
        return drift_stop(progress, limit)

    def clear_stop_request(self, r: int) -> None:
        """A ``true`` request is used once: set back to false, so the restart goes on."""
        path = self.out / TUNING_FILE
        try:
            raw = json.loads(path.read_text())
        except (OSError, ValueError):
            return
        if isinstance(raw, dict) and raw.get(entity_tuning.STOP_FIELD) is True:
            raw[entity_tuning.STOP_FIELD] = False
            atomic_json(path, raw)

    def themed_games(
        self, progress: dict[str, Any], count: int, label: str
    ) -> list[dict[str, Any]]:
        """main-v35: what each of a round's training games plays by (entity_themes): most
        play as always, ``theme_share`` of them have a card theme."""
        if not self.plan.get("themes"):
            return [{} for _ in range(count)]
        live = (progress.get("live_tuning") or {}).get("applied") or {}
        share = float(live.get("theme_share", self.plan["theme_share"]))
        rate = float(live.get("theme_rate", self.plan["theme_rate"]))
        given = entity_themes.assign(
            self.plan["themes"], share if rate else 0.0, count, f"{self.name}-{label}"
        )
        return [
            {"final_deck": True, **({"theme": name, "theme_rate": rate} if name else {})}
            for name in given
        ]

    def exploration(self, progress: dict[str, Any]) -> dict[str, Any]:
        """main-v19: a training run's removal exploration (Chooser.explore_removal), the
        live value last applied (the declared one before round 1); none for older plans."""
        if "explore_removal" not in self.plan:
            return {}
        live = (progress.get("live_tuning") or {}).get("applied") or {}
        value = float(live.get("explore_removal", self.plan["explore_removal"]))
        # main-v25: a removal a training run takes is finished (Chooser.finish_removal).
        finish: dict[str, Any] = (
            {"finish_removal": True} if self.plan.get("finish_removals") else {}
        )
        if self.plan.get("finish_rate"):
            # main-v31: finished at least this often, not always (Chooser.finish_rate).
            finish = {"finish_rate": float(self.plan["finish_rate"])}
        if self.plan.get("explore_any") is not None:
            # main-v32: every answer outside fights now and then (Chooser.explore_any).
            tried = float(live.get("explore_any", self.plan["explore_any"]))
            finish = {**finish, **({"explore_any": tried} if tried else {})}
        if self.plan.get("explore_menus") is not None:
            # main-v33: more often at some menus (Chooser.explore_menus).
            menus = dict(live.get("explore_menus", self.plan["explore_menus"]))
            finish = {**finish, **({"explore_menus": menus} if menus else {})}
        return {"explore_removal": value, **finish} if value else finish

    def speedups(self) -> dict[str, Any]:
        """The game speedups a job declares (entity_choice_fast); none for older plans.
        They change no choice, input or record, so a run may switch at a round boundary;
        each round's record names the speedups its games used."""
        value = self.plan.get("speedups")
        return {} if not value else {"speedups": value}

    def fight_rule(self) -> dict[str, Any]:
        """main-v29: which choices a job counts as inside a fight; main-v30: how it counts
        the enemies' HP (entity_fight); main-v31: whether every screen also says what
        attacks do and what the enemies intend (entity_damage)."""
        names = ("fight_rule", "enemy_hp_rule")
        facts: dict[str, Any] = {"damage_facts": True} if self.plan.get("damage_facts") else {}
        return {k: str(self.plan[k]) for k in names if self.plan.get(k) is not None} | facts

    def lent_pool(self) -> dict[str, list[dict[str, Any]]]:
        """main-v39: the human builds lent to practice fights, read once."""
        if not hasattr(self, "lent_builds"):
            self.lent_builds = entity_boss_decks.load_pool(self.root / self.plan["lent_pool"])
        return self.lent_builds

    def own_jobs(
        self, jobs: list[dict[str, Any]], kinds: list[str], r: int, label: str, play_path: Path
    ) -> dict[str, Any] | None:
        """Practice fights and paired branches from the newest earlier round's own runs.

        Returns which saved sources were used (None before any round has saved some).
        """
        sources = load_sources(self.out / "sources", r)
        if sources is None:
            return None
        common = {
            "model_path": str(play_path),
            "out": str(self.out),
            "cycle_guard": self.plan.get("cycle_guard", "v2"),
            **self.speedups(),
            **self.fight_rule(),
        }
        attempts = self.plan.get("own_fight_attempts") or {}
        for j, s in enumerate(sources["own_fights"]):
            # main-v19: a start may name its own number of tries (boss_attempts by act).
            for a in range(int(s.get("attempts") or attempts.get(s["type"], 1))):
                jobs.append(
                    {
                        **common,
                        "kind": "own_fight",
                        "seed": s["seed"],
                        "start": s,
                        "stream": f"{start_key(s)}|entity-{label}-own-a{a:02d}",
                        "tag": f"{label}-own-{s['type']}-{j:03d}-{a:02d}",
                        # main-v20: a repeated boss start's tries draw at its temperature.
                        **({"temperature": s["temperature"]} if s.get("temperature") else {}),
                    }
                )
                kinds.append(f"own-{s['type']}:{s['act']}")
        if self.plan.get("lent_pool"):
            starts = sources.get("lent_fights") or []
            if self.plan.get("lent_from"):  # the control run's: main-v38's saved starts
                saved = json.loads((self.root / self.plan["lent_from"]).read_text())
                starts = saved["starts"][: self.plan["lent_starts"]]
            lent = entity_boss_decks.lent_jobs(
                starts,
                self.lent_pool(),
                int(self.plan["lent_decks"]),
                int(self.plan["lent_tries"]),
                f"{self.name}-{label}",
                label,
            )
            jobs.extend({**common, **job} for job in lent)
            kinds.extend("own-lent:3" for _ in lent)
        horizon = self.plan.get("branch_horizon", "boss")
        # main-v13: potion pairs are scored at the end of the next elite or boss fight plus
        # the critic's value there ("potion_score": "elite_boss"), with "potion_replays"
        # pairs per start: the first still plays to the end of the game (to check the
        # score against the real outcome), the others stop at that fight.
        potion_score = self.plan.get("potion_score")
        potion_replays = int(self.plan.get("potion_replays", 1))
        # main-v19: pairs at these menus are scored at the menu after their next elite or
        # boss fight (rewards to there plus the critic's value there) and stop there. The
        # menus played are the ones the sources (chosen with the live values) declare.
        scored_menus = set(sources.get("scored_pairs") or ())
        # main-v20: pairs at these menus are followed to the end of the act (the end of
        # their next boss fight), and scored there with the critic's value there.
        act_end_menus = set(sources.get("act_end_pairs") or ())
        # main-v21: pairs at these menus (deck choices) are played to the end of the game
        # and scored at two points: at the menu after their next elite or boss fight and
        # at the game's end (entity_ppo.Settings.two_point_split).
        two_point_menus = set(sources.get("two_point_pairs") or ())
        for j, s in enumerate(sources["branches"]):
            menu = (
                f"potion_{s['potion']}"
                if s.get("potion")
                else "removal"
                if s.get("group") == "remove"
                else "rest_or_smith"
                if s.get("group") == "rest"
                else "skip_or_take"
                if s.get("group") == "skip"
                else "upgrade_or_cancel"
                if s.get("group") == "cancel"
                else "shop_buy_or_not"
                if s.get("group") == "buy"
                else "shop_buy"
                if s.get("shop") == "buy"
                else "ancient_event"
                if s.get("ancient")
                else f"pick_{s['pick']}"
                if s.get("pick")
                else s["kind"]
            )
            # main-v14: in a drink pair, the side that does not drink keeps that potion
            # through the scored fight (entity_policy.HoldPairChooser).
            hold = (s.get("potion") == "drink" and bool(self.plan.get("potion_hold"))) or s.get(
                "potion"
            ) == "save"
            replays = potion_replays if s.get("potion") else 1
            # main-v25: a three-way pair (rest or removal) plays a third side, which
            # repeats the Smith (rest pairs: side 1) or the removal (side 0) and takes a
            # different card (entity_policy.PairChooser.pick).
            partner = (0 if s.get("group") == "remove" else 1) if s.get("triple") else None
            sides = (0, 1, 2) if s.get("triple") else (0, 1)
            for k in range(replays):
                pair = f"{label}-b{j:03d}" + (f"-r{k}" if replays > 1 else "")
                scored = potion_score if s.get("potion") else None
                horizon_here = horizon
                if s.get("potion") == "save":
                    # main-v19: a keep-for-the-boss pair ends after the next boss fight
                    # and bootstraps from the critic's value there (status "horizon").
                    scored, horizon_here = None, "boss"
                elif menu in two_point_menus:
                    scored, horizon_here = "two_point", "run"
                elif menu in act_end_menus:
                    scored, horizon_here = None, "boss"
                elif menu in scored_menus:
                    scored, horizon_here = "elite_boss", "elite_boss"
                elif scored and k > 0:
                    horizon_here = scored
                for side in sides:
                    jobs.append(
                        {
                            **common,
                            "kind": "branch",
                            "seed": s["seed"],
                            "start": s,
                            "stream": f"{start_key(s)}|entity-{pair}-x{side}",
                            "common_stream": f"{start_key(s)}|entity-{pair}-common",
                            "pair_streams": [f"{start_key(s)}|entity-{pair}-x{x}" for x in (0, 1)],
                            "branch": {
                                "pair": pair,
                                "side": side,
                                "start": start_key(s),
                                "menu": menu,
                                "act": s["act"],
                                "floor": s["floor"],
                                **({"potion": s["potion"]} if s.get("potion") else {}),
                                **({"group": s["group"]} if s.get("group") else {}),
                                # main-v23: a campfire pair's Smith side finishes its
                                # upgrade (entity_policy.PairChooser.commit_upgrade).
                                **(
                                    {"commit_upgrade": True}
                                    if self.plan.get("smith_commit")
                                    and menu in ("rest_or_smith", "rest_site")
                                    else {}
                                ),
                                **({"pick": s["pick"]} if s.get("pick") else {}),
                                **({"distinct": True} if s.get("distinct") else {}),
                                # main-v25 (docs/entity-learning-v25.md).
                                **({"card_pick": True} if s.get("card_pick") else {}),
                                **({"partner": partner} if partner is not None else {}),
                                # main-v27: campfire pairs compare Rest with Smith only;
                                # a skip side cannot reopen the reward it skipped.
                                **(
                                    {"smith_only": True}
                                    if self.plan.get("smith_only") and s.get("group") == "rest"
                                    else {}
                                ),
                                **(
                                    {"no_reclaim": True}
                                    if self.plan.get("no_reclaim")
                                    and (s.get("group") == "skip" or s.get("no_reclaim"))
                                    else {}
                                ),
                                **({"no_potions": True} if s.get("no_potions") else {}),
                                **(
                                    {"commit_removal": True}
                                    if self.plan.get("finish_removals")
                                    and s.get("group") == "remove"
                                    else {}
                                ),
                                **(
                                    {"no_cancel": True}
                                    if self.plan.get("real_card_pairs")
                                    and (s.get("pick") or s.get("card_pick"))
                                    else {}
                                ),
                                **(
                                    {"among": "buy"}
                                    if self.plan.get("buy_vs_buy") and s.get("shop") == "buy"
                                    else {}
                                ),
                                **({"hold": True} if hold else {}),
                                **({"hold_until": s["hold_until"]} if s.get("hold_until") else {}),
                                **({"score": scored} if scored else {}),
                                # main-v26: a map pair is scored after its next boss
                                # fight, the same fight on both sides.
                                **(
                                    {"mark": "boss"}
                                    if scored == "two_point"
                                    and (
                                        (
                                            self.plan.get("map_mark_boss")
                                            and menu == "map_navigation"
                                        )
                                        # main-v27: campfire pairs too, so a Rest side and a
                                        # Smith side are scored after the same fight
                                        # (main-v28: and the Smith's cancel-or-upgrade pairs).
                                        or (
                                            self.plan.get("campfire_mark_boss")
                                            and menu
                                            in ("rest_or_smith", "rest_site", "upgrade_or_cancel")
                                        )
                                    )
                                    else {}
                                ),
                                **({"replay": k, "replays": replays} if replays > 1 else {}),
                            },
                            # main-v26: later draws keyed by the situation (Chooser.situated).
                            **({"situated_draws": True} if self.plan.get("situated_draws") else {}),
                            "tag": f"{pair}-x{side}",
                            "branch_horizon": horizon_here,
                            "record": "branch",
                            "maximum_decisions": self.plan["run_maximum_decisions"],
                        }
                    )
                    kinds.append("branch")
        return {
            "from_round": sources["from_round"],
            "own_fights": len(sources["own_fights"]),
            "branch_pairs": len(sources["branches"]),
        }

    def panel(
        self, pool: ProcessPoolExecutor, path: Path, seeds: list[str], label: str
    ) -> dict[str, Any]:
        from spireshift.entity_game import episode

        weights = torch.load(path, map_location="cpu", weights_only=False)
        jobs = [
            {
                "kind": "run",
                "seed": seed,
                "stream": f"{seed}|entity-{label}",
                "tag": f"{label}-{path.stem}-{i:04d}",
                "model_path": str(path),
                "out": str(self.out),
                "greedy": True,
                "record": False,
                "maximum_decisions": self.plan["run_maximum_decisions"],
                "cycle_guard": self.plan.get("cycle_guard", "v2"),
                **self.speedups(),
                **self.fight_rule(),
                "choice_log": bool(self.plan.get("choice_log")),
                "keep_record": i <= self.plan.get("kept_test_records", 0),
                **({"final_deck": True} if self.plan.get("themes") else {}),
            }
            for i, seed in enumerate(seeds, 1)
        ]
        results = list(pool.map(episode, jobs))
        if self.plan.get("choice_log"):
            write_choice_log(self.out / "choice-log" / f"{label}-{path.stem}.json.gz", results)
        return {
            "weights": str(path.relative_to(self.root)),
            "model_id": weights["model_id"],
            "panel": label,
            **run_summary(results),
            # main-v35: how far the test's decks match each theme (tests never have one).
            **(
                {
                    "theme_matching": {
                        name: entity_themes.matching(results, name) for name in self.plan["themes"]
                    }
                }
                if self.plan.get("themes")
                else {}
            ),
            "games_detail": [
                {
                    **{
                        k: x.get(k)
                        for k in ("seed", "status", "maximum_floor", "completed_acts", "error")
                    },
                    **({"ending": ending_fight(x)} if self.plan.get("console") == "short" else {}),
                    **({"bosses": game_bosses(x)} if self.plan.get("boss_report") else {}),
                }
                for x in results
            ],
        }

    def previous_test(self, progress: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        """The test a new one is paired with: this run's last, or for its first test the
        last test of the run it continues (same fixed games)."""
        if progress["development"]:
            return progress["development"][-1], None
        origin = progress.get("continued_from")
        if not origin:
            return None, None
        path = self.root / origin["area"] / "progress.json"
        if not path.exists():
            return None, None
        earlier = json.loads(path.read_text()).get("development") or []
        if not earlier:
            return None, None
        last = earlier[-1]
        return last, f"{Path(origin['area']).name} round {last.get('round')}"

    def update_schedule(
        self,
        progress: dict[str, Any],
        entry: dict[str, Any],
        optimizer: torch.optim.Optimizer,
        critic_optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        """Halve the learning rate and double the runs when training floors stop improving;
        or, with a declared ``learning_rate_decay``, set the next round's fixed rate."""
        schedule = progress["schedule"]
        if self.plan.get("live_tuning"):
            return  # main-v16: each round's rates come from the live schedules (``tune``)
        decay = self.plan.get("learning_rate_decay")
        if decay is not None:
            rate = decayed_rate(
                self.settings.learning_rate,
                decay,
                entry["round"] + 1,
                int(schedule.get("round_offset", 0)),
            )
            schedule["learning_rate"] = rate
            for opt in (optimizer, critic_optimizer):
                for group in [] if opt is None else opt.param_groups:
                    group["lr"] = rate
            return
        recent = [e["runs"]["mean_floor"] for e in progress["rounds"][-9:]]
        recent.append(entry["runs"]["mean_floor"])
        recent = [x for x in recent if x is not None]
        if not recent:
            return
        level = statistics.fmean(recent)
        r = entry["round"]
        if schedule["best_floor"] is None or level > schedule["best_floor"] + 0.25:
            schedule["best_floor"], schedule["best_round"] = level, r
        elif r - schedule["best_round"] >= self.plan["plateau_rounds"]:
            schedule["learning_rate"] /= 2
            schedule["runs_per_round"] = min(
                self.plan["max_runs_per_round"], 2 * schedule["runs_per_round"]
            )
            schedule["best_round"] = r
            schedule["changes"].append(
                {
                    "after_round": r,
                    "learning_rate": schedule["learning_rate"],
                    "runs_per_round": schedule["runs_per_round"],
                    "level": level,
                }
            )
            for opt in (optimizer, critic_optimizer):
                for group in [] if opt is None else opt.param_groups:
                    group["lr"] = schedule["learning_rate"]

    def history_rounds(self, r: int, rounds: int) -> list[int]:
        """The earlier rounds whose kept choices the critic learns from this round."""
        return [
            k
            for k in range(max(1, r - rounds + 1), r)
            if (self.out / HISTORY_DIR / f"r{k:04d}.pkl").exists()
        ]

    def critic_data(
        self, steps: list[Prepared], holdout: set[int], r: int, settings: Settings
    ) -> tuple[list[Prepared], list[Prepared]]:
        """main-v17: the critic phase's steps and its held-back steps.

        Learned from: this round's fight steps and a ``HISTORY_SHARE`` sample of its
        choices outside fights (both from games not held back), plus the samples kept
        by the last ``critic_rounds`` - 1 rounds. Held back: the choices outside fights
        of this round's held-back runs. This round's sample is saved for later rounds."""
        own = [s for s in steps if s.value_mask and not s.branch and s.episode >= 0]
        fights = [s for s in own if not s.big_picture and s.episode not in holdout]
        big = [s for s in own if s.big_picture and s.episode not in holdout]
        held = [s for s in own if s.big_picture and s.episode in holdout]
        rng = random.Random(f"entity-{self.name}-history-{r}")
        kept = rng.sample(big, round(HISTORY_SHARE * len(big)))
        folder = self.out / HISTORY_DIR
        folder.mkdir(exist_ok=True)
        path = folder / f"r{r:04d}.pkl"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            pickle.dump(kept, handle, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)
        earlier: list[Prepared] = []
        for k in self.history_rounds(r, settings.critic_rounds):
            with (folder / f"r{k:04d}.pkl").open("rb") as handle:
                earlier.extend(tidy_steps(pickle.load(handle)))
        human = self.human_steps(len(kept) + len(earlier), r, settings)
        return [*fights, *kept, *earlier, *human], held

    def human_steps(self, own_big: int, r: int, settings: Settings) -> list[Prepared]:
        """main-v19: ``human_share`` x ``own_big`` examples drawn from the human games'
        prepared examples (``human_examples``, entity_human), when the file exists. The
        held-back check is never on them. Recorded in ``self.human_report``."""
        self.human_report: dict[str, Any] | None = None
        path_name = self.plan.get("human_examples")
        if not path_name or not settings.human_share:
            return []
        path = self.root / path_name
        if not path.exists():
            self.human_report = {"share": settings.human_share, "missing": str(path_name)}
            return []
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        if getattr(self, "_human_key", None) != key:
            with path.open("rb") as handle:
                loaded = pickle.load(handle)
            self._human_key, self._human = key, loaded
        pool: list[Prepared] = self._human["steps"]
        count = min(len(pool), round(settings.human_share * own_big))
        chosen = random.Random(f"entity-{self.name}-human-{r}").sample(pool, count)
        self.human_report = {
            "share": settings.human_share,
            "file": str(path_name),
            "file_id": self._human.get("id"),
            "available": len(pool),
            "used": count,
            "teaches": "value_and_side" if settings.human_value else "side_only",
        }
        out = [copy.copy(s) for s in chosen]
        if not settings.human_value:
            # main-v20: human examples teach only the critic's side predictions (how far
            # the run gets, whether it is won), never its main value.
            for s in out:
                s.value_mask = 0.0
        return out

    def prune_history(self, r: int) -> None:
        """The critic's kept choices from rounds older than ``HISTORY_KEEP`` go."""
        old = self.out / HISTORY_DIR / f"r{r - HISTORY_KEEP:04d}.pkl"
        if old.exists():
            old.unlink()
        old.with_suffix(".themes.json").unlink(missing_ok=True)

    def check_credit(
        self,
        progress: dict[str, Any],
        r: int,
        credits: dict[str, Any],
        pair_results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """main-v17: compare the last round's candidate credits at its pair starts with
        this round's pair results there, add them up over the run, and save this round's
        credits for the next (``entity_ppo.credit_check``; reports only)."""
        folder = self.out / CREDIT_DIR
        folder.mkdir(exist_ok=True)
        before = folder / f"r{r - 1:04d}.json.gz"
        sums: dict[str, list[float]] = {}
        if before.exists():
            with gzip.open(before, "rt") as handle:
                sums = credit_check(json.load(handle), pair_results)
        # The run's totals: every recorded round's sums plus this round's.
        total: dict[str, list[float]] = {}
        for entry in [*progress["rounds"], {"credit_check": {"sums": sums}}]:
            for name, row in ((entry.get("credit_check") or {}).get("sums") or {}).items():
                kept = total.setdefault(name, [0.0] * 8)
                total[name] = [a + b for a, b in zip(kept, row, strict=True)]
        path = folder / f"r{r:04d}.json.gz"
        with gzip.open(path, "wt") as handle:
            json.dump(credits, handle)
        summary = credit_summary(total)
        ranked = [
            (v["correlation"], name) for name, v in summary.items() if v["correlation"] is not None
        ]
        best = max(ranked) if ranked else None
        return {
            "starts_this_round": int(max((row[0] for row in sums.values()), default=0)),
            "starts_total": int(max((row[0] for row in total.values()), default=0)),
            "credits_saved": len(credits),
            "sums": sums,
            "cumulative": summary,
            "best": None if best is None else {"credit": best[1], "correlation": best[0]},
        }

    def start_tuning(self, progress: dict[str, Any]) -> None:
        """main-v16: the live settings file and its record, made when the run first
        starts. An existing file is kept (it is read and checked at round 1)."""
        if "live_tuning" in progress:
            return
        critic_rate = progress["schedule"].get("critic_learning_rate")
        declared = entity_tuning.defaults(
            self.plan,
            self.settings,
            float(progress["schedule"]["learning_rate"]),
            None if critic_rate is None else float(critic_rate),
        )
        path = self.out / TUNING_FILE
        if not path.exists():
            atomic_json(path, declared)
        progress["live_tuning"] = {
            "file": TUNING_FILE,
            "declared": declared,
            "applied": declared,
            "schedules": {},
            "rates": {},
        }

    def tune(
        self,
        progress: dict[str, Any],
        r: int,
        optimizer: torch.optim.Optimizer,
        critic_optimizer: torch.optim.Optimizer | None,
    ) -> tuple[Settings, dict[str, Any], dict[str, Any]]:
        """Round r's live settings (entity_tuning): read the file once, keep the last
        values of any field it gets wrong, set both optimizers' rates from their
        schedules, and return the round's settings, plan and record."""
        live = progress["live_tuning"]
        values, problems, digest = entity_tuning.read(self.out / TUNING_FILE, live["applied"])
        changed = entity_tuning.changes(live["applied"], values)
        rates: dict[str, float] = {}
        for name, opt in (
            ("learning_rate", optimizer),
            ("critic_learning_rate", critic_optimizer),
        ):
            rate, state = entity_tuning.schedule_rate(
                values[name], live["schedules"].get(name), r, live["rates"].get(name)
            )
            live["schedules"][name], live["rates"][name], rates[name] = state, rate, rate
            for group in [] if opt is None else opt.param_groups:
                group["lr"] = rate
        progress["schedule"]["learning_rate"] = rates["learning_rate"]
        progress["schedule"]["critic_learning_rate"] = rates["critic_learning_rate"]
        live["applied"] = values
        if "runs_per_round" in values:
            # main-v31: from the next round launched.
            progress["schedule"]["runs_per_round"] = values["runs_per_round"]
        settings, plan = entity_tuning.apply(self.settings, self.plan, values)
        record = {
            "file_sha256": digest,
            "values": values,
            "changed": changed,
            "problems": problems,
            "rates": rates,
        }
        return settings, plan, record

    def critic(
        self,
        saved: dict[str, Any] | None,
        model: EntityPolicy,
        optimizer: torch.optim.Optimizer,
        progress: dict[str, Any],
        device: torch.device,
    ) -> tuple[EntityPolicy | None, torch.optim.Optimizer | None]:
        """The separate value network and its optimizer (None, None without one).

        A saved state that holds no critic yet (a continued run's first round) starts it
        as a copy of the playing network and its optimizer state, as saved.
        """
        if not self.settings.separate_critic:
            return None, None
        # main-v21: the critic may predict more than the playing network (extra heads).
        extra = int(self.plan.get("critic_extra_heads") or 0)
        critic = EntityPolicy(replace(model.config, extra_heads=extra))
        start = model.state_dict() if saved is None else saved.get("critic", saved["model"])
        optimizer_state = (
            None if saved is None else saved.get("critic_optimizer", saved["optimizer"])
        )
        start, optimizer_state = widen_value_head(critic, start, optimizer_state)
        critic.load_state_dict(start)
        critic.to(device)
        critic_optimizer = torch.optim.AdamW(
            critic.parameters(),
            lr=progress["schedule"]["learning_rate"],
            weight_decay=self.settings.weight_decay,
        )
        if optimizer_state is not None:
            critic_optimizer.load_state_dict(optimizer_state)
        for group in critic_optimizer.param_groups:
            group["lr"] = progress["schedule"]["learning_rate"]
        progress.setdefault("critic", {"start_id": model_identity(critic)})
        return critic, critic_optimizer

    def deck_lessons(
        self,
        games: list[dict[str, Any]],
        critic: EntityPolicy | None,
        settings: Settings,
        library: dict[str, Any] | None,
        device: torch.device,
        r: int,
    ) -> tuple[list[entity_decks.Lesson], list[entity_decks.Anchor], dict[str, Any] | None]:
        """main-v37: this round's card offers behind several decks, and a report on them.
        main-v38 (``deck_steady``): with them, choices of every kind to hold."""
        if not self.plan.get("deck_lessons") or not settings.deck_rate or critic is None:
            return [], [], None
        began = time.monotonic()
        judges = entity_decks.load_judges(self.out / entity_decks.JUDGES, critic.config, device)
        lessons, report = entity_decks.make_lessons(
            games,
            [value_function(x, device) for x in (critic, *judges)],
            encoder_for(self.config.encoder),
            {} if library is None else library,
            settings,
            f"entity-{self.name}-decks-{r}",
        )
        anchors: list[entity_decks.Anchor] = []
        if settings.deck_steady and lessons:
            anchors = entity_decks.anchors_by_kind(
                games,
                encoder_for(self.config.encoder),
                settings.deck_last_act,
                entity_decks.ANCHORS_PER_KIND,
                random.Random(f"entity-{self.name}-anchors-{r}"),
            )
        report["seconds"] = round(time.monotonic() - began, 1)
        return lessons, anchors, report

    def shadow_critic(
        self,
        saved: dict[str, Any] | None,
        critic: EntityPolicy | None,
        progress: dict[str, Any],
        device: torch.device,
    ) -> tuple[EntityPolicy | None, torch.optim.Optimizer | None, torch.optim.Optimizer | None]:
        """main-v27: the shadow critic, its optimizer and its which-is-better head's
        optimizer (None each without ``shadow_critic``). It continues from this run's saved
        state; at a run's start, from the pretrained file (``shadow_start``) when it was
        made from the same earlier state, else from the critic's weights, widened to every
        side prediction (each new output starts at zero)."""
        if not self.plan.get("shadow_critic") or critic is None:
            return None, None, None
        shadow = EntityPolicy(replace(critic.config, extra_heads=SHADOW_HEADS))
        optimizer_state = None
        source = "critic"
        if saved is not None and "shadow" in saved:
            start, optimizer_state = saved["shadow"], saved.get("shadow_optimizer")
            source = "saved"
        else:
            start = critic.state_dict()
            path = self.root / str(self.plan.get("shadow_start") or "")
            if self.plan.get("shadow_start") and path.exists():
                pretrained = torch.load(path, map_location="cpu", weights_only=False)
                origin = self.plan.get("continue_from") or {}
                if pretrained["report"].get("from") != origin.get("area"):
                    raise ValueError("The pretrained shadow critic came from another run")
                start, optimizer_state = pretrained["shadow"], pretrained["shadow_optimizer"]
                source = str(self.plan["shadow_start"])
            start, _ = widen_value_head(shadow, start, None)
        shadow.load_state_dict(start)
        shadow.to(device).eval()
        rate = float(
            progress["schedule"].get("critic_learning_rate")
            or progress["schedule"]["learning_rate"]
        )
        shadow_optimizer = torch.optim.AdamW(
            shadow.parameters(), lr=rate, weight_decay=self.settings.weight_decay
        )
        if optimizer_state is not None:
            shadow_optimizer.load_state_dict(optimizer_state)
            for group in shadow_optimizer.param_groups:
                group["lr"] = rate
        head_optimizer = torch.optim.AdamW(head_parameters(shadow), lr=PAIR_LEARNING_RATE)
        if saved is not None and saved.get("head_optimizer") is not None:
            head_optimizer.load_state_dict(saved["head_optimizer"])
        progress.setdefault("shadow", {"start": source, "start_id": model_identity(shadow)})
        return shadow, shadow_optimizer, head_optimizer

    def fit_shadow(
        self,
        shadow: EntityPolicy,
        optimizer: torch.optim.Optimizer,
        train: list[Prepared],
        held: list[Prepared],
        settings: Settings,
        device: torch.device,
        r: int,
    ) -> dict[str, Any]:
        """main-v27: the shadow critic's own phase on the critic phase's choices outside
        fights (own and human; human ones teach side predictions only, as the critic's),
        with the same held-back check. ``shadow_epochs`` 0 skips it."""
        if settings.shadow_epochs <= 0:
            return {"stop_reason": "off"}
        began = time.monotonic()
        work = fit_critic(
            shadow,
            optimizer,
            [s for s in train if s.big_picture],
            held,
            replace(
                settings,
                critic_epochs=settings.shadow_epochs,
                critic_patience=settings.shadow_patience,
            ),
            device,
            seed=r,
        )
        work["seconds"] = round(time.monotonic() - began, 1)
        return work

    def hp_report(
        self,
        episodes: list[dict[str, Any]],
        critic: EntityPolicy,
        shadow: EntityPolicy,
        device: torch.device,
        r: int,
    ) -> dict[str, Any]:
        """main-v27 (reports only): ``entity_shadow.hp_check`` on menus outside fights of
        this round's runs, for the critic and the shadow critic."""
        from spireshift.entity_policy import unpack as unpack_public

        rng = random.Random(f"entity-{self.name}-hp-{r}")
        found = [
            step["factors"][0][0]
            for e in episodes
            if e.get("kind") == "run"
            for step in e["steps"]
            if step.get("factors") and not step["facts"].get("in_fight")
        ]
        publics = [unpack_public(blob) for blob in rng.sample(found, min(len(found), 1024))]
        return hp_check(
            publics,
            encoder_for(self.config.encoder),
            {"critic": value_function(critic, device), "shadow": value_function(shadow, device)},
            seed=r,
        )

    def start_state(self, progress: dict[str, Any]) -> dict[str, Any]:
        """The state a continued run started from, when it stopped before round 1 ended.

        Trainer state is first saved after a round. A continued run interrupted during
        its first round restarts from the earlier run's saved state, checked to be the
        exact weights recorded in ``continued_from``; that interrupted round is then
        retired like any other (its worlds stay used, its games are never experience).
        """
        origin = progress.get("continued_from")
        if progress["rounds"] or origin is None:
            raise ValueError("Progress without trainer state: preserved, refuse to resume")
        saved: dict[str, Any] = (
            weights_start(self.root, origin)
            if origin.get("weights")
            else torch.load(
                self.root / origin["area"] / "trainer-state.pt",
                map_location="cpu",
                weights_only=False,
            )
        )
        # The earlier run's weights under this run's configuration: a run may read the
        # same weights with a newer encoder (main-v8), which the identity check covers.
        config = {**saved["config"], "encoder": self.config.encoder}
        if ModelConfig(**config) != self.config:
            raise ValueError("The earlier run's model shape differs from this run's")
        model = EntityPolicy(ModelConfig(**config))
        model.load_state_dict(saved["model"])
        ema = EntityPolicy(ModelConfig(**config))
        ema.load_state_dict(saved["ema"])
        if (
            saved["round"] != origin["round"]
            or model_identity(model) != origin["model_id"]
            or model_identity(ema) != origin["ema_id"]
        ):
            raise ValueError("The earlier run's saved state is not the one this run started from")
        return {**saved, "config": config, "round": 0}

    def save_state(
        self,
        path: Path,
        model: EntityPolicy,
        ema: EntityPolicy,
        optimizer: torch.optim.Optimizer,
        r: int,
        critic: EntityPolicy | None = None,
        critic_optimizer: torch.optim.Optimizer | None = None,
        shadow: EntityPolicy | None = None,
        shadow_optimizer: torch.optim.Optimizer | None = None,
        head_optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        tmp = path.with_suffix(".tmp")
        state: dict[str, Any] = {
            "config": model.config.__dict__,
            "model": {k: v.cpu() for k, v in model.state_dict().items()},
            "ema": {k: v.cpu() for k, v in ema.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "round": r,
        }
        if critic is not None and critic_optimizer is not None:
            state["critic"] = {k: v.cpu() for k, v in critic.state_dict().items()}
            state["critic_optimizer"] = critic_optimizer.state_dict()
        if shadow is not None and shadow_optimizer is not None:
            # main-v27: the shadow critic, its optimizer and its head's optimizer.
            state["shadow"] = {k: v.cpu() for k, v in shadow.state_dict().items()}
            state["shadow_optimizer"] = shadow_optimizer.state_dict()
            if head_optimizer is not None:
                state["head_optimizer"] = head_optimizer.state_dict()
        with tmp.open("wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    def prune(self, r: int) -> None:
        """Keep play weights for the last two rounds and every ``keep_every`` round."""
        keep = self.plan["keep_every"]
        old = r - 2
        if old >= 1 and old % keep:
            path = self.out / "weights" / f"play-r{old:04d}.pt"
            if path.exists():
                path.unlink()

    def prune_ema(self, progress: dict[str, Any]) -> None:
        """Keep development EMA weights every ``keep_ema_every`` rounds, the best and the latest."""
        panels = progress["development"]
        best = max(
            panels, key=lambda d: (d["wins"], d["act2_clears"], d["act1_clears"], d["mean_floor"])
        )
        keep = {best["round"], panels[-1]["round"]}
        for d in panels:
            path = self.out / "weights" / f"ema-r{d['round']:04d}.pt"
            if d["round"] in keep or d["round"] % self.plan["keep_ema_every"] == 0:
                continue
            if path.exists():
                path.unlink()
        progress["best_development_round"] = best["round"]

    def baseline(self) -> dict[str, Any]:
        """The frozen round-64 player on the development panel, for a paired comparison."""
        from spireshift import native_fight_curriculum_v1 as curriculum
        from spireshift.native_cycle_guard_v2 import using_cycle_guard
        from spireshift.native_normalized_actor_v1 import using_correction_scoring

        before, profile, tools = self.guards()
        out = self.out / "baseline-development"
        out.mkdir(parents=True, exist_ok=True)
        jobs = [
            (str(out / f"game-{i:04d}"), str(self.source_path), seed, i, SOURCE_PLAYER, False)
            for i, seed in enumerate(self.plan["development_worlds"], 1)
        ]
        pool = ProcessPoolExecutor(
            self.plan["processes"],
            mp_context=multiprocessing.get_context("spawn"),
            initializer=curriculum.init_worker,
            initargs=(str(self.root),),
        )
        try:
            with using_correction_scoring(), using_cycle_guard():
                games = [g["game"] for g in pool.map(curriculum.game_job, jobs)]
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        self.check_guards(before, profile, tools)
        report = {"source": str(self.source_path), **curriculum.full_run_summary(games)}
        atomic_json(out / "summary.json", report)
        return report

    def trace(
        self, checkpoint: Path, games: int, dev_capped: bool = False, guard: str | None = None
    ) -> dict[str, Any]:
        """Greedy diagnostic games with a per-choice trace (never experience, never a panel).

        Plays ``games`` fresh trace worlds with the named weights, exactly as the
        development panel plays (greedy, cycle guard on), and keeps every choice's
        menu, input ids and withheld count, so a menu loop can be seen and explained.
        With ``dev_capped`` it instead replays, with the same weights, the development
        worlds that this checkpoint's own panel left capped: greedy play is
        deterministic, so the same games and their stuck menus come back. Results
        are reports only; the recorded panel is not changed. ``guard`` replaces the
        plan's cycle guard for this trace only (to check a guard change on the same games).
        """
        from spireshift.entity_game import episode

        before, profile, tools = self.guards()
        guard = guard or self.plan.get("cycle_guard", "v2")
        suffix = ("-dev-capped" if dev_capped else "") + (
            "" if guard == self.plan.get("cycle_guard", "v2") else f"-guard-{guard}"
        )
        # A finished trace is never replayed. An attempt that stopped before its
        # summary is kept as it is, and the next attempt gets its own folder and tags.
        attempt = 1
        while True:
            label = f"trace-{checkpoint.stem}{suffix}" + ("" if attempt == 1 else f"-t{attempt}")
            target = self.out / label
            if (target / "summary.json").exists():
                raise ValueError("These weights already have a trace; preserved, not replayed")
            if not target.exists():
                break
            attempt += 1
        seeds = worlds(TRACE_PREFIX, 1, games, 4)
        if dev_capped:
            progress = json.loads((self.out / "progress.json").read_text())
            panels = [
                d for d in progress["development"] if Path(d["weights"]).stem == checkpoint.stem
            ]
            if not panels:
                raise ValueError("No development panel was played with these weights")
            seeds = [g["seed"] for g in panels[-1]["games_detail"] if g["status"] == "capped"]
            if not seeds:
                raise ValueError("That development panel has no capped games")
        target.mkdir(parents=True)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=False)
        jobs = [
            {
                "kind": "run",
                "seed": seed,
                "stream": f"{seed}|entity-trace",
                "tag": f"{label}-{i:04d}",
                "model_path": str(checkpoint),
                "out": str(self.out),
                "greedy": True,
                "record": False,
                "trace": True,
                "maximum_decisions": self.plan["run_maximum_decisions"],
                **self.fight_rule(),
                "cycle_guard": guard,
            }
            for i, seed in enumerate(seeds, 1)
        ]
        pool = self.pool()
        try:
            results = list(pool.map(episode, jobs))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        self.check_guards(before, profile, tools)
        for i, result in enumerate(results, 1):
            final = result.get("final_public")
            if isinstance(final, bytes):  # a capped game's last menu, compressed
                result = {**result, "final_public": base64.b64encode(final).decode()}
            atomic_json(target / f"game-{i:04d}.json", result)
        report = {
            "weights": str(checkpoint),
            "cycle_guard": guard,
            "model_id": weights["model_id"],
            **run_summary(results),
            "trace": trace_summary(results),
        }
        atomic_json(target / "summary.json", report)
        return report

    def screens(self, checkpoint: Path, games: int, fights: int = 0) -> dict[str, Any]:
        """Greedy diagnostic games that keep every screen whole, then count card numbers.

        Plays ``games`` diagnostic worlds (trace worlds from 101 on: never trained on,
        not development or final) with this plan's projection and game build, keeps up
        to SCREEN_FRAMES model inputs per game, fights included, and counts, for each
        place a card is shown (hand, run deck, draw/discard/exhaust piles, offered
        cards), how many cards carry the game's number block. It also plays ``fights``
        greedy practice fights from the first verified starts (alternating boss and
        elite), which replay the frozen source model and check each start's identity.
        Weights saved for another encoder (main-v7's, checked before main-v8 starts)
        are read with this plan's encoder: a copy under the plan's configuration is
        kept in the check's folder. It also counts the facts main-v8 adds.
        Reports only: nothing is trained or recorded as experience.
        """
        from spireshift.entity_game import episode

        before, profile, tools = self.guards()
        target = self.out / f"screens-{checkpoint.stem}"
        if target.exists():
            raise ValueError("These weights already have a screen check; preserved")
        target.mkdir(parents=True)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["config"].get("encoder", ENCODER_ID) != self.config.encoder:
            config = {**saved["config"], "encoder": self.config.encoder}
            if ModelConfig(**config) != self.config:
                raise ValueError("The weights' model shape differs from this plan's")
            module = EntityPolicy(ModelConfig(**config))
            module.load_state_dict(saved["weights"])
            checkpoint = target / f"{checkpoint.stem}-{self.config.encoder}.pt"
            save_weights(checkpoint, module)
        jobs = [
            {
                "kind": "run",
                "seed": seed,
                "stream": f"{seed}|entity-screens",
                "tag": f"screens-{checkpoint.stem}-{i:04d}",
                "model_path": str(checkpoint),
                "out": str(self.out),
                "greedy": True,
                "record": False,
                "trace": "screens",
                "maximum_decisions": self.plan["run_maximum_decisions"],
                **self.fight_rule(),
                "cycle_guard": self.plan.get("cycle_guard", "v2"),
            }
            for i, seed in enumerate(worlds(TRACE_PREFIX, 101, games, 4), 1)
        ]
        if fights:
            pools = {
                kind: sorted(
                    (s for s in self.starts() if s["type"] == kind),
                    key=lambda s: (s["seed"], s["index"]),
                )
                for kind in ("boss", "elite")
            }
            chosen = [pools[("boss", "elite")[i % 2]][i // 2] for i in range(fights)]
            jobs += [
                {
                    "kind": "fight",
                    "seed": s["seed"],
                    "start": s,
                    "source_path": str(self.source_path),
                    "stream": f"{s['seed']}#{s['index']}|entity-screens",
                    "tag": f"screens-{checkpoint.stem}-{s['type']}-{s['seed'][-4:]}-{s['index']}",
                    "model_path": str(checkpoint),
                    "out": str(self.out),
                    "greedy": True,
                    "record": False,
                    "trace": "screens",
                }
                for s in chosen
            ]
        pool = self.pool()
        try:
            results = list(pool.map(episode, jobs))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        self.check_guards(before, profile, tools)
        for i, result in enumerate(results, 1):
            final = result.get("final_public")
            if isinstance(final, bytes):
                result = {**result, "final_public": base64.b64encode(final).decode()}
            atomic_json(target / f"game-{i:04d}.json", result)
        report = {
            "weights": str(checkpoint),
            "projection": projection_identity(self.root, self.plan.get("projection")),
            "host": host_identity(self.root, self.plan.get("host")),
            "game_build": game_build_identity(self.root, self.plan.get("game_build")),
            "adapter": adapter_identity(self.root, self.plan.get("host"), self.plan.get("adapter")),
            "games": [
                {k: r.get(k) for k in ("seed", "status", "maximum_floor", "decisions", "error")}
                for r in results[:games]
            ],
            "practice_fights": [
                {"tag": job["tag"], **{k: r.get(k) for k in ("status", "error")}}
                for job, r in zip(jobs[games:], results[games:], strict=True)
            ],
            "card_numbers": card_numbers(results),
            "new_facts": new_facts(results),
        }
        atomic_json(target / "summary.json", report)
        return report

    def handoff(self, checkpoint: Path, games: int) -> dict[str, Any]:
        """Show the card-reward hand-off failure on demand, and that v61 removes it.

        Plays the same ``games`` diagnostic worlds (trace worlds from 201 on: never
        trained on, not development or final) greedily with the named weights on four
        hosts: build 60, this plan's v61, and the two test-only builds whose game thread
        wakes 250 ms late after a card-reward answer (as on a busy Mac). Expected:
        build 60 slow fails at its first card reward with the old error; v61 slow plays
        every game exactly as v61 does; v61 plays exactly as build 60 (same choices,
        same probabilities, same floors), so only the timing changed. Reports only;
        the model is never trained on these games.
        """
        from spireshift.entity_game import episode
        from spireshift.entity_host_build import finished

        if self.plan.get("host") is None:
            raise ValueError("This plan declares no repaired host")
        before, profile, tools = self.guards()
        target = self.out / f"handoff-{checkpoint.stem}"
        if target.exists():
            raise ValueError("These weights already have a hand-off check; preserved")
        target.mkdir(parents=True)
        hosts: dict[str, tuple[str | None, str | None]] = {
            "v60": (None, None),
            "v61": (self.plan["host"], None),
            "v60-slow": (None, finished(self.root, "test-v60-slow")),
            "v61-slow": (None, finished(self.root, "test-v61-slow")),
        }
        seeds = worlds(TRACE_PREFIX, 201, games, 4)
        report: dict[str, Any] = {
            "weights": str(checkpoint),
            "projection": projection_identity(self.root, self.plan.get("projection")),
            "host": host_identity(self.root, self.plan.get("host")),
            "adapter": adapter_identity(self.root, self.plan.get("host"), self.plan.get("adapter")),
            "seeds": seeds,
            "hosts": {},
        }
        for name, chosen in hosts.items():
            jobs = [
                {
                    "kind": "run",
                    "seed": seed,
                    "stream": f"{seed}|entity-handoff",
                    "tag": f"handoff-{checkpoint.stem}-{name}-{i:04d}",
                    "model_path": str(checkpoint),
                    "out": str(self.out),
                    "greedy": True,
                    "maximum_decisions": self.plan["run_maximum_decisions"],
                    "cycle_guard": self.plan.get("cycle_guard", "v2"),
                }
                for i, seed in enumerate(seeds, 1)
            ]
            pool = self.pool(chosen)
            try:
                results = list(pool.map(episode, jobs))
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
            report["hosts"][name] = [played(r) for r in results]
            atomic_json(target / f"{name}.json", report["hosts"][name])
        self.check_guards(before, profile, tools)
        report["verdict"] = handoff_verdict(report["hosts"])
        atomic_json(target / "summary.json", report)
        return report

    def final(self, checkpoint: Path) -> dict[str, Any]:
        """Sealed final-test panel for one owner-named checkpoint; never used for training."""
        if not self.plan["final_worlds"]:
            raise ValueError("This plan declares no final-test panel")
        before, profile, tools = self.guards()
        target = self.out / f"final-{checkpoint.stem}.json"
        if target.exists():
            raise ValueError("This checkpoint already has a sealed final-test result")
        pool = self.pool()
        try:
            report = self.panel(pool, checkpoint, self.plan["final_worlds"], "final")
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        self.check_guards(before, profile, tools)
        report["promotion_allowed"] = False
        atomic_json(target, report)
        return report


TRACE_PREFIX = "SP1RESH1FTA8EZ"  # diagnostic worlds: never trained on, not dev or final


def new_facts(games: list[dict[str, Any]]) -> dict[str, Any]:
    """How often the facts main-v8 adds appear on the kept screens, with an example each.

    Relic and potion number tables, event-option number tables and offered relic ids
    (game build v63, projection v5), and gold amounts and item ids on rewards. Under
    main-v7 all counts are zero; the frozen view (entity_frozen_view) removes them all.
    """
    from spireshift.entity_frozen_view import REWARD_FACTS, REWARD_KEYS, REWARD_KINDS
    from spireshift.entity_policy import unpack

    counts: Counter[str] = Counter()
    examples: dict[str, Any] = {}
    screens = 0

    def note(name: str, example: Any) -> None:
        counts[name] += 1
        examples.setdefault(name, example)

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("variables"), dict):
                place = "event option" if "title" in node else "relic or potion"
                note(f"{place} numbers", {k: node.get(k) for k in ("name", "title", "variables")})
            if node.get("relic_definition_id"):
                note("event relic id", {k: node.get(k) for k in ("title", "relic_definition_id")})
            if node.get("kind") in REWARD_KINDS and node.keys() - set(REWARD_FACTS) == REWARD_KEYS:
                for key in REWARD_FACTS:
                    if key in node:
                        note(f"{node['kind']} reward {key}", node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for game in games:
        for row in game.get("trace", []):
            if "public" in row:
                screens += 1
                walk(unpack(base64.b64decode(row["public"]))["context"])
    return {"screens": screens, "counts": dict(sorted(counts.items())), "examples": examples}


def card_numbers(games: list[dict[str, Any]]) -> dict[str, Any]:
    """Per place a card is shown: screens, cards, and cards carrying a number block.

    A card carries numbers when its own ``stats`` or any of its screen views'
    ``stats`` is a non-empty mapping. Cards whose effect has no numbers (Havoc,
    curses, ...) never do, so a place reaches 100% only if all its cards have numbers.
    """
    from spireshift.entity_policy import unpack

    def numbers(card: dict[str, Any]) -> Any:
        views = [card, *(card.get("public_card_views") or {}).values()]
        return next((v["stats"] for v in views if isinstance(v, dict) and v.get("stats")), None)

    def numbered(card: dict[str, Any]) -> bool:
        return numbers(card) is not None

    def same_card(card: dict[str, Any]) -> str:
        return json.dumps(
            [card.get(k) for k in ("definition_id", "is_upgraded", "cost", "existing_enchantment")]
        )

    places: dict[str, Counter[str]] = {}
    missing: Counter[str] = Counter()
    # Pile cards against a hand card of the same kind on the same fight screen: both
    # show the card's current numbers, so they should agree (per-card changes aside).
    against_hand: Counter[str] = Counter()

    def count(place: str, cards: list[Any]) -> None:
        tally = places.setdefault(place, Counter())
        tally["screens"] += 1
        for card in cards:
            if isinstance(card, dict) and "definition_id" in card:
                tally["cards"] += 1
                if numbered(card):
                    tally["with_numbers"] += 1
                else:
                    missing[f"{place}: {card.get('name')}"] += 1

    for game in games:
        for row in game.get("trace", []):
            if "public" not in row:
                continue
            public = unpack(base64.b64decode(row["public"]))
            interaction = public["context"]["interaction"]
            content = interaction.get("content", {})
            hand_numbers: dict[str, Any] = {}
            if interaction["kind"] == "combat_turn":
                hand = content.get("context", {}).get("player", {}).get("hand", [])
                count("hand", hand)
                for card in hand:
                    if isinstance(card, dict) and numbered(card):
                        hand_numbers.setdefault(same_card(card), numbers(card))
            surface = content.get("surface") or {}
            offered = [c.get("card", c) for c in surface.get("cards", []) if isinstance(c, dict)]
            offered += [c for b in surface.get("bundles", []) for c in b.get("cards", [])]
            if offered:
                count(f"offered ({interaction['kind']})", offered)
            for read in public["context"].get("reads", []):
                body = read.get("content", {})
                if body.get("kind") == "run_deck":
                    count("run deck", body.get("cards", []))
                elif body.get("kind") == "combat_piles":
                    for zone in body.get("zones", []):
                        count(f"{zone.get('zone')} pile", zone.get("cards", []))
                        for card in zone.get("cards", []):
                            seen = hand_numbers.get(same_card(card))
                            if isinstance(card, dict) and seen is not None and numbered(card):
                                against_hand["compared"] += 1
                                against_hand["agree"] += numbers(card) == seen
    return {
        "places": {k: dict(v) for k, v in sorted(places.items())},
        "cards_without_numbers": dict(missing.most_common(40)),
        "pile_numbers_against_hand": dict(against_hand),
    }


def trace_summary(games: list[dict[str, Any]]) -> dict[str, Any]:
    """What the traced games did at rest sites and selection menus, and what changed.

    A rest-site menu that comes back on the same floor with a new public input id
    is one the cycle guard cannot prove to be a round trip; the changed paths say why.
    """
    from collections import Counter

    out: dict[str, Any] = {"games": len(games), "per_game": []}
    changed: Counter[str] = Counter()
    for game in games:
        rows = [r for r in game.get("trace", []) if not r["in_fight"]]
        rest = [r for r in rows if r["kind"] == "rest_site"]
        chosen = [r["candidates"][r["action_index"]][1] for r in rest]
        floors = Counter(r["floor"] for r in rest)
        for r in rows:
            for path in r.get("changed_since_last_visit", []):
                changed[f"{r['kind']}: {path}"] += 1
        out["per_game"].append(
            {
                "seed": game.get("seed"),
                "status": game.get("status"),
                "maximum_floor": game.get("maximum_floor"),
                "decisions": game.get("decisions"),
                "rest_site_menus": len(rest),
                "rest_site_floors": len(floors),
                "most_menus_on_one_rest_floor": max(floors.values(), default=0),
                "distinct_rest_site_inputs": len({r["public_input_id"] for r in rest}),
                "rest_site_menus_with_actions_withheld": sum(bool(r["withheld"]) for r in rest),
                "rest_site_choices": dict(Counter(chosen)),
                "error": game.get("error"),
            }
        )
    out["changed_paths_on_return"] = dict(changed.most_common(40))
    return out


# Failures that point at the new code rather than the game: a Python error, or one of
# the held drink pair's own refusals. Native game failures (incomplete public state,
# operations that did not finish) are counted but do not fail a control.
CODE_ERRORS = (
    "TypeError",
    "KeyError",
    "AttributeError",
    "NameError",
    "IndexError",
    "AssertionError",
    "ZeroDivisionError",
    "UnboundLocalError",
    "RecursionError",
)
CODE_MESSAGES = (
    "Only a drink pair holds a potion",
    "not played by a holding chooser",
    "must offer two different cards",
)


def v27_problems(
    plan: dict[str, Any], rounds: list[dict[str, Any]], last: dict[str, Any]
) -> list[str]:
    """main-v27's control checks: every round measured its update per level, ran the
    shadow critic's phase, checked the which-is-better head on new pairs and both
    critics' HP reading, with the v27 settings live; the credit check scored the shadow;
    skip sides reported withheld rewards and campfire pairs compared Rest with Smith."""
    problems: list[str] = []
    for entry in rounds:
        r = entry.get("round")
        fit = entry.get("fit") or {}
        if fit.get("kl_measure") != "levels" or not fit.get("level_kls_by_pass"):
            problems.append(f"round {r}: the update's size was not measured per level")
        shadow = (entry.get("critic_phase") or {}).get("shadow") or {}
        if not shadow.get("updates") or not shadow.get("holdout_steps"):
            problems.append(f"round {r}: no shadow critic phase on held-back games")
        if "unseen" not in (entry.get("pair_head") or {}):
            problems.append(f"round {r}: no which-is-better head check")
        hp = entry.get("hp_check") or {}
        if not hp.get("menus") or "critic" not in hp or "shadow" not in hp:
            problems.append(f"round {r}: no HP check for both critics")
        if not ((entry.get("credit") or {}).get("shadow") or {}).get("choices_read"):
            problems.append(f"round {r}: the shadow critic read no choices")
        values = (entry.get("tuning") or {}).get("values") or {}
        if not all(name in values for name in entity_tuning.V27_FIELDS):
            problems.append(f"round {r}: the v27 settings are not live")
    if len(rounds) >= 2:
        names = ((last.get("credit_check") or {}).get("cumulative")) or {}
        if not any(name.endswith("/shadow") for name in names):
            problems.append("the credit check did not score the shadow critic")
        if not ((last.get("pair_head") or {}).get("fit") or {}).get("pairs"):
            problems.append("the which-is-better head learned from no pairs")
    menus = (last.get("branches") or {}).get("by_menu") or {}
    if (menus.get("skip_or_take") or {}).get("compared") and not (last.get("branches") or {}).get(
        "no_reclaim"
    ):
        problems.append("skip sides reported no withheld rewards")
    if plan.get("rest_pairs") and not any(
        ((entry.get("branches") or {}).get("by_menu") or {}).get("rest_or_smith")
        for entry in rounds
    ):
        problems.append("no Rest-or-Smith pair compared")
    return problems


def v28_problems(
    plan: dict[str, Any], progress: dict[str, Any], rounds: list[dict[str, Any]]
) -> list[str]:
    """main-v28's control checks: cancel-or-upgrade pairs were compared and their card
    sides finished the upgrade; every round reported behaviour rates and favourites; the
    per-level update check and the cancel pairs' count were live; a weights start began
    from the declared files."""
    problems: list[str] = []
    menus = [((e.get("branches") or {}).get("by_menu") or {}) for e in rounds]
    if plan.get("cancel_pairs"):
        if not any((m.get("upgrade_or_cancel") or {}).get("compared") for m in menus):
            problems.append("no cancel-or-upgrade pair compared")
        ends: Counter[str] = Counter()
        for e in rounds:
            follow = (e.get("branches") or {}).get("follow_through") or {}
            ends.update(follow.get("upgrade_or_cancel") or {})
        compared = sum((m.get("upgrade_or_cancel") or {}).get("compared", 0) for m in menus)
        if ends["unfinished"]:
            problems.append(
                f"{ends['unfinished']} cancel pairs' card sides did not finish the upgrade"
            )
        if ends["finished"] < compared:
            # main-v29's fix: a side without a record passed as finished.
            problems.append(
                f"only {ends['finished']} of {compared} compared cancel pairs recorded a "
                "finished upgrade"
            )
    for entry in rounds:
        r = entry.get("round")
        if plan.get("behaviour_alarms") and "rates" not in (entry.get("behaviour") or {}):
            problems.append(f"round {r}: no behaviour rates")
        pairs = entry.get("branches") or {}
        if pairs.get("compared") and not pairs.get("favourites"):
            problems.append(f"round {r}: no favourites report")
        values = (entry.get("tuning") or {}).get("values") or {}
        live = [*entity_tuning.V28_PLAN] if "cancel_pairs" in plan else []
        live += [*entity_tuning.V28_KL] if plan.get("live_kl_levels") else []
        if not all(name in values for name in live):
            problems.append(f"round {r}: the v28 settings are not live")
        fit = entry.get("fit") or {}
        if plan.get("live_kl_levels") and not fit.get("level_kls_by_pass"):
            problems.append(f"round {r}: the update's size was not measured per level")
    declared = (plan.get("continue_from") or {}).get("weights")
    if declared:
        started = progress.get("continued_from") or {}
        if (started.get("model_id"), started.get("ema_id")) != (
            declared["model_id"],
            declared["ema_id"],
        ):
            problems.append("the run did not start from the declared weights files")
    return problems


def v29_problems(plan: dict[str, Any], rounds: list[dict[str, Any]]) -> list[str]:
    """main-v29's control checks: the training games reported what the policy wanted, and
    every pair side that had to finish something recorded whether it did."""
    problems: list[str] = []
    for entry in rounds:
        r = entry.get("round")
        deck = (entry.get("runs") or {}).get("deck") or {}
        if plan.get("behaviour_alarms") and not deck.get("policy_shares"):
            problems.append(f"round {r}: the policy's own rates were not recorded")
        follow = (entry.get("branches") or {}).get("follow_through") or {}
        missing = sum(int(states.get("missing", 0)) for states in follow.values())
        if missing:
            problems.append(f"round {r}: {missing} pair sides recorded no follow-through")
    return problems


def v30_problems(plan: dict[str, Any], rounds: list[dict[str, Any]]) -> list[str]:
    """main-v30's control checks: pairs taught directly with a bounded push, the certainty
    and movement limits were measured, and no ordinary map, campfire, event or card-menu
    pair compared a potion answer."""
    problems: list[str] = []
    taught = [((entry.get("fit") or {}).get("direct") or {}).get("pairs") or {} for entry in rounds]
    teach = plan["ppo"].get("pairs_teach", True)
    if teach and not any(row.get("pairs") for row in taught):
        problems.append("no pair taught by direct comparison")
    if not teach and any(row.get("pairs") for row in taught):
        problems.append("a pair taught in a run that only measures them")
    cap = float(plan["ppo"]["pair_gap_clip"])
    if any(row.get("largest_push", 0.0) > cap + 1e-6 for row in taught):
        problems.append("a pair pushed harder than its limit")
    for entry in rounds:
        direct = (entry.get("fit") or {}).get("direct") or {}
        if not (direct.get("certainty_before") or {}).get("menus"):
            problems.append(f"round {entry.get('round')}: certainty outside fights not measured")
        values = (entry.get("tuning") or {}).get("values") or {}
        if not all(name in values for name in entity_tuning.V30_FIELDS):
            problems.append(f"round {entry.get('round')}: the v30 settings are not live")
    kinds = {"map_navigation", "rest_site", "event_option", "ancient_event"}
    kinds |= {"card_selection", "pick_remove", "pick_upgrade"}
    potions = [
        p
        for entry in rounds
        for p in (entry.get("branches") or {}).get("compared_pairs") or []
        if plan.get("no_potion_pairs")
        and str(p.get("menu")) in kinds
        and any(
            str(label or "").split(" ")[0] in ("Discard", "Use")
            for label in [p.get("better"), p.get("worse"), *(p.get("answers") or [])]
        )
    ]
    if potions:
        problems.append(f"{len(potions)} pairs compared a potion answer at another menu")
    return problems


def v31_problems(plan: dict[str, Any], rounds: list[dict[str, Any]]) -> list[str]:
    """main-v31's control checks: the near-term credit was mixed in and measured, single
    answers were left out of the update, the new settings were live, and every game used
    the declared speedups."""
    problems: list[str] = []
    for entry in rounds:
        r = entry.get("round")
        values = (entry.get("tuning") or {}).get("values") or {}
        if not all(name in values for name in entity_tuning.V31_FIELDS):
            problems.append(f"round {r}: the v31 settings are not live")
        if (entry.get("credit") or {}).get("near_share") != plan["ppo"]["near_share"]:
            problems.append(f"round {r}: the near-term credit was not mixed in")
        if not (entry.get("fit") or {}).get("forced_steps_left_out"):
            problems.append(f"round {r}: single answers were not left out of the update")
        if entry.get("speedups") != plan["speedups"]:
            problems.append(f"round {r}: the games did not use the declared speedups")
    return problems


def v32_problems(plan: dict[str, Any], rounds: list[dict[str, Any]]) -> list[str]:
    """main-v32's control checks: its settings were live, very sure fight choices were left
    out of the update, and the choices were read once."""
    problems: list[str] = []
    for entry in rounds:
        r, fitted = entry.get("round"), entry.get("fit") or {}
        values = (entry.get("tuning") or {}).get("values") or {}
        if not all(name in values for name in entity_tuning.V32_FIELDS):
            problems.append(f"round {r}: the v32 settings are not live")
        if not fitted.get("sure_steps_left_out"):
            problems.append(f"round {r}: no sure fight choice was left out of the update")
        if len(fitted.get("level_kls_by_pass") or ()) != plan["ppo"]["epochs"]:
            problems.append(f"round {r}: the choices were not read {plan['ppo']['epochs']} time")
    return problems


def v33_problems(plan: dict[str, Any], rounds: list[dict[str, Any]]) -> list[str]:
    """main-v33's control checks: every round used the declared shares of tried answers."""
    problems: list[str] = []
    for entry in rounds:
        values = (entry.get("tuning") or {}).get("values") or {}
        if values.get("explore_menus") != plan["explore_menus"]:
            problems.append(f"round {entry.get('round')}: the v33 setting is not live")
    return problems


def v34_problems(plan: dict[str, Any], rounds: list[dict[str, Any]]) -> list[str]:
    """main-v34's control checks: the odds floor was live, and answers under it were lifted."""
    problems: list[str] = []
    for entry in rounds:
        r, direct = entry.get("round"), (entry.get("fit") or {}).get("direct") or {}
        values = (entry.get("tuning") or {}).get("values") or {}
        if any(values.get(name) != plan["ppo"][name] for name in entity_tuning.V34_SETTINGS):
            problems.append(f"round {r}: the odds floor is not live")
        if "mean_lift_loss" not in direct or not (direct.get("odds_before") or {}).get("menus"):
            problems.append(f"round {r}: no menu was read for the odds floor")
    return problems


def v35_problems(plan: dict[str, Any], rounds: list[dict[str, Any]]) -> list[str]:
    """main-v35's control checks: the theme settings were live, themed games were played and
    took cards of their theme, and their rewards were judged by the whole run."""
    problems: list[str] = []
    for entry in rounds:
        r = entry.get("round")
        values = (entry.get("tuning") or {}).get("values") or {}
        if any(name not in values for name in entity_tuning.V35_FIELDS):
            problems.append(f"round {r}: the theme settings are not live")
        themes = entry.get("themes") or {}
        if set(themes) != set(plan["themes"]) or not all(x["games"] for x in themes.values()):
            problems.append(f"round {r}: not every theme was played")
        if not any(x.get("decks") for x in themes.values()):
            problems.append(f"round {r}: no themed game recorded its deck")
        credit = (entry.get("credit") or {}).get("themes") or {}
        if credit.get("near_share") != plan["ppo"]["theme_near_share"]:
            problems.append(f"round {r}: the theme rewards had no credit of their own")
    rows = [x for entry in rounds for x in (entry.get("themes") or {}).values()]
    forced, own = (sum(x[k] for x in rows) for k in ("forced_picks", "own_answers"))
    if not forced or not own:
        problems.append(f"theme rewards: {forced} forced picks and {own} answers of its own")
    return problems


def v36_problems(plan: dict[str, Any], rounds: list[dict[str, Any]]) -> list[str]:
    """main-v36's control checks: the settings were live, most card rewards of the first acts
    were scored, and the update read them."""
    problems: list[str] = []
    for entry in rounds:
        r, direct = entry.get("round"), (entry.get("fit") or {}).get("direct") or {}
        values = (entry.get("tuning") or {}).get("values") or {}
        if any(values.get(name) != plan["ppo"][name] for name in entity_tuning.V36_FIELDS):
            problems.append(f"round {r}: the card scores are not live")
        made = (entry.get("credit") or {}).get("scores") or {}
        if not made.get("scored") or not made.get("mean_spread"):
            problems.append(f"round {r}: no card reward was scored")
        if "mean_score_loss" not in direct or not (direct.get("scores_before") or {}).get(
            "rewards"
        ):
            problems.append(f"round {r}: the update read no scored card reward")
    return problems


def v37_problems(plan: dict[str, Any], rounds: list[dict[str, Any]]) -> list[str]:
    """main-v37's control checks: the settings were live, card offers were taught behind
    several decks by every judge and learned from, and the other choices stayed put."""
    problems: list[str] = []
    for entry in rounds:
        r, work = entry.get("round"), (entry.get("fit") or {}).get("decks") or {}
        values = (entry.get("tuning") or {}).get("values") or {}
        if any(values.get(name) != plan["ppo"][name] for name in entity_tuning.V37_FIELDS):
            problems.append(f"round {r}: the deck lessons are not live")
        made = (entry.get("credit") or {}).get("decks") or {}
        if not made.get("lessons") or made.get("decks", 0) <= made.get("lessons", 0):
            problems.append(f"round {r}: no card offer was shown behind another deck")
        if made.get("judges") != 1 + len(plan["deck_judges"]):
            problems.append(f"round {r}: not every forecaster was asked")
        if not work.get("updates") or "favourite_changes" not in (work.get("before") or {}):
            problems.append(f"round {r}: no deck lesson was learned from")
        elif not work.get("anchors") or work["other_choices_moved"] > 0.05:
            problems.append(f"round {r}: the deck lessons moved the other choices too far")
    return problems


def v38_problems(plan: dict[str, Any], rounds: list[dict[str, Any]]) -> list[str]:
    """main-v38's control checks: choices of every kind were held, the step closed by
    putting them back, and none became much surer or less sure."""
    problems: list[str] = []
    for entry in rounds:
        r, work = entry.get("round"), (entry.get("fit") or {}).get("decks") or {}
        values = (entry.get("tuning") or {}).get("values") or {}
        if any(values.get(name) != plan["ppo"][name] for name in entity_tuning.V38_FIELDS):
            problems.append(f"round {r}: the steadying settings are not live")
        if work.get("closing_updates") != plan["ppo"]["deck_closing"]:
            problems.append(f"round {r}: the deck lessons did not close as declared")
        looser = work.get("other_choices_looser") or {}
        if len(looser) < 5:
            problems.append(f"round {r}: not every kind of choice was held")
        if any(abs(x) > 0.05 for x in looser.values()):
            problems.append(f"round {r}: the deck lessons made other choices surer or less sure")
    return problems


def v39_problems(plan: dict[str, Any], rounds: list[dict[str, Any]]) -> list[str]:
    """main-v39's control checks: the declared fights with human decks were played, none
    failed, and some were neither all won nor all lost by failing to fight."""
    wanted = plan["lent_starts"] * plan["lent_decks"] * plan["lent_tries"]
    played = [
        row
        for entry in rounds
        if (row := ((entry.get("own_fights") or {}).get("lent") or {}).get("act3"))
    ]
    if not played:
        return ["no practice fight was played with a human deck"]
    problems = []
    if played[-1]["fights"] != wanted:
        problems.append(f"{played[-1]['fights']} fights with human decks, not {wanted}")
    if any(row["failed"] for row in played):
        problems.append("a practice fight with a human deck failed")
    if any((entry.get("fit") or {}).get("decks") for entry in rounds):
        problems.append("the deck lessons still ran")
    return problems


def v40_problems(plan: dict[str, Any], rounds: list[dict[str, Any]]) -> list[str]:
    """main-v40's control checks: pairs were played in the rounds due for them and in no
    other, no fight with a human deck was played, and the critic stopped at its first check
    without a new best."""
    problems: list[str] = []
    for entry in rounds:
        r = int(entry["round"])
        # The first round has no earlier games to start pairs from.
        played = bool((entry.get("branches") or {}).get("compared"))
        if r > 1 and played != pairs_due(plan, r):
            problems.append(f"round {r}: pairs {'played' if played else 'missing'}")
        if (entry.get("own_fights") or {}).get("lent"):
            problems.append(f"round {r}: a fight with a human deck was played")
        checks = [error for _, error in (entry.get("critic_phase") or {}).get("checks") or []]
        if any(b >= min(checks[: i + 1]) for i, b in enumerate(checks[1:-1])):
            problems.append(f"round {r}: the critic went on after a check without a new best")
        values = (entry.get("tuning") or {}).get("values") or {}
        if "pairs_every" not in values:
            problems.append(f"round {r}: the pairs' rounds are not live")
    return problems


def v26_problems(rounds: list[dict[str, Any]]) -> list[str]:
    """main-v26's control checks: pairs recorded the situations of their draws, and those
    draws shared more of each pair's luck than a running count would have."""
    problems: list[str] = []
    rows: list[dict[str, Any]] = [
        luck for entry in rounds if (luck := (entry.get("branches") or {}).get("luck"))
    ]
    if not rows:
        return ["no pair recorded the situations of its draws"]
    pairs = sum(int(r["pairs"]) for r in rows)
    by_count = sum(r["same_luck_by_count"] * r["pairs"] for r in rows) / pairs
    by_situation = sum(r["same_luck_by_situation"] * r["pairs"] for r in rows) / pairs
    if by_situation < 0.5 or by_situation <= by_count:
        problems.append(
            f"situated draws shared {by_situation:.0%} of the pairs' luck "
            f"(a running count {by_count:.0%})"
        )
    return problems


def v25_problems(rounds: list[dict[str, Any]], last: dict[str, Any]) -> list[str]:
    """main-v25's control checks: a three-way pair compared two cards, every committed
    side finished, no card-pick or shop-buy pair had a cancel or close side, and the
    rounds reported HP at each fight's start."""
    problems: list[str] = []
    cards = sum(
        v.get("compared", 0)
        for entry in rounds
        for k, v in ((entry.get("branches") or {}).get("by_menu") or {}).items()
        if k.endswith(":card")
    )
    if not cards:
        problems.append("no three-way pair compared two cards")
    unfinished = sum(
        tally.get("unfinished", 0)
        for entry in rounds
        for tally in ((entry.get("branches") or {}).get("follow_through") or {}).values()
    )
    finished = sum(
        tally.get("finished", 0)
        for entry in rounds
        for tally in ((entry.get("branches") or {}).get("follow_through") or {}).values()
    )
    if not finished:
        problems.append("no pair side recorded finishing its removal or upgrade")
    if unfinished:
        problems.append(f"{unfinished} committed pair sides did not finish")
    backed_out = [
        p
        for entry in rounds
        for p in (entry.get("branches") or {}).get("compared_pairs") or []
        if str(p.get("menu")) in ("pick_remove", "pick_upgrade", "card_selection", "shop_buy")
        and any(
            str(label or "").split(" ")[0] in ("Cancel", "Close")
            for label in [p.get("better"), p.get("worse"), *(p.get("answers") or [])]
        )
    ]
    if backed_out:
        problems.append(f"{len(backed_out)} card or shop pairs had a cancel or close side")
    if not ((last.get("runs") or {}).get("deck") or {}).get("fight_entry_hp"):
        problems.append("no HP at fight starts reported")
    return problems


def control_verdict(plan: dict[str, Any], progress: dict[str, Any]) -> dict[str, Any]:
    """Whether a main-v14 control run passed (``control-check``): every round finished,
    the last round compared a held drink pair and a card-pick pair, a side kept a
    potion, boss practice was played, and at most 2 games failed, none in the new code.
    main-v15 (``pick_distinct``): not every card-pick pair compared one card's copies."""
    rounds = progress.get("rounds") or []
    problems: list[str] = []
    if len(rounds) != plan["rounds"]:
        problems.append(f"{len(rounds)} of {plan['rounds']} rounds finished")
    failed = [f for r in rounds for f in r.get("failed") or []]
    code = [
        f
        for f in failed
        if str(f.get("error") or "").startswith(CODE_ERRORS)
        or any(m in str(f.get("error") or "") for m in CODE_MESSAGES)
    ]
    if code:
        problems.append(f"{len(code)} games failed in the code: {code[0].get('error')}")
    if len(failed) > 2:
        problems.append(f"{len(failed)} games failed")
    last = rounds[-1] if rounds else {}
    branches = last.get("branches") or {}
    by_menu = branches.get("by_menu") or {}
    hold = (branches.get("games") or {}).get("hold") or {}
    picks = {k: v["compared"] for k, v in by_menu.items() if k.startswith("pick_")}
    boss = ((last.get("own_fights") or {}).get("boss")) or {}
    if not (by_menu.get("potion_drink") or {}).get("compared"):
        problems.append("no drink pair compared")
    if not hold.get("kept"):
        problems.append("no side kept a potion")
    if not any(picks.values()):
        problems.append("no card-pick pair compared")
    # main-v15: card-pick pairs compare two different cards. Two cards can share a label
    # (an enchanted copy), so only a round whose every pick pair shows one label fails.
    pick_rows = [
        p for p in branches.get("compared_pairs") or [] if str(p.get("menu")).startswith("pick_")
    ]
    same_label = sum(p.get("better") == p.get("worse") for p in pick_rows)
    if plan.get("pick_distinct") and pick_rows and same_label == len(pick_rows):
        problems.append("every card-pick pair compared two copies of one card")
    # main-v16: every round applied the live settings cleanly, with both rates, and
    # reported the critic's accuracy.
    if plan.get("live_tuning"):
        for entry in rounds:
            tuned = entry.get("tuning") or {}
            if not tuned or tuned.get("problems"):
                problems.append(f"round {entry.get('round')}: live settings not applied cleanly")
            if not isinstance(entry.get("critic_learning_rate"), float):
                problems.append(f"round {entry.get('round')}: no critic learning rate")
    if plan.get("critic_report") and not ((last.get("critic_accuracy") or {}).get("unseen")):
        problems.append("no critic accuracy report")
    # main-v17: every round ran the critic's own phase on held-back games, decided the
    # fallback per act and saved its pair-start credits; the last round learned from
    # the first round's kept choices and read its credits.
    if (plan.get("ppo") or {}).get("critic_epochs"):
        for entry in rounds:
            phase = entry.get("critic_phase") or {}
            if not phase.get("updates") or not phase.get("holdout_steps"):
                problems.append(f"round {entry.get('round')}: no critic phase on held-back games")
            if (entry.get("fit") or {}).get("critic") != "own_phase":
                problems.append(f"round {entry.get('round')}: the critic learned with the policy")
            if not (entry.get("credit") or {}).get("acts"):
                problems.append(f"round {entry.get('round')}: no fallback decision per act")
            if not entry.get("floor_targets"):
                problems.append(f"round {entry.get('round')}: no floor averages recorded")
            values = (entry.get("tuning") or {}).get("values") or {}
            if not all(name in values for name in entity_tuning.V17_FIELDS):
                problems.append(f"round {entry.get('round')}: the new settings are not live")
        if len(rounds) >= 2 and not (last.get("critic_phase") or {}).get("history_rounds"):
            problems.append("the last round's critic did not learn from an earlier round")
        if len(rounds) >= 2 and "credit_check" not in last:
            problems.append("no credit check")
    # main-v18: the last round compared a pair at an Ancient's offer and a shop pair at a
    # menu that sells something, and the new pair counts were live.
    if plan.get("ancient_pairs") and not (by_menu.get("ancient_event") or {}).get("compared"):
        problems.append("no Ancient pair compared")
    if plan.get("shop_pairs") and not any(
        (by_menu.get(k) or {}).get("compared") for k in ("shop_buy", "shop_buy_or_not")
    ):
        problems.append("no shop purchase pair compared")
    if plan.get("shop_pairs") or plan.get("ancient_pairs"):
        for entry in rounds:
            values = (entry.get("tuning") or {}).get("values") or {}
            if not all(name in values for name in entity_tuning.V18_FIELDS):
                problems.append(f"round {entry.get('round')}: the new pair counts are not live")
    # main-v19: repeated boss tries were grouped, keep-for-the-boss and rest pairs were
    # compared, a deck pair was scored at the next elite or boss, and the new settings
    # were live in every round.
    if plan.get("boss_attempts"):
        groups = (last.get("credit") or {}).get("practice_groups") or {}
        if not groups.get("starts"):
            problems.append("no practice start had two tries to compare")
        if (plan.get("potion_pairs") or {}).get("save") and not (
            by_menu.get("potion_save") or {}
        ).get("compared"):
            problems.append("no keep-for-the-boss pair compared")
        if plan.get("rest_pairs") and not (by_menu.get("rest_or_smith") or {}).get("compared"):
            problems.append("no rest-or-Smith pair compared")
        horizons = ((branches.get("games") or {}).get("horizons")) or {}
        if plan.get("scored_pairs") and not horizons.get("elite_boss"):
            problems.append("no deck pair stopped at its next elite or boss fight")
        for entry in rounds:
            values = (entry.get("tuning") or {}).get("values") or {}
            if not all(name in values for name in entity_tuning.V19_FIELDS):
                problems.append(f"round {entry.get('round')}: the v19 settings are not live")
    # main-v20: lost practice tries were credited by closeness, repeated boss tries drew
    # at their temperature, a skip-or-take pair was compared, every fight's potions were
    # reported, human examples (when present) taught side predictions only, and the new
    # settings were live in every round.
    death_weight = (plan.get("ppo") or {}).get("death_credit")
    if plan.get("boss_temperature"):
        groups = (last.get("credit") or {}).get("practice_groups") or {}
        if "close" not in groups and not death_weight:
            # main-v21: death credit (below) replaces the practice-only closeness credit.
            problems.append("practice groups were not credited by closeness")
        if not sum(a.get("tempered", 0) for a in boss.values()):
            problems.append("no boss practice try drew at its temperature")
        if plan.get("skip_pairs") and not (by_menu.get("skip_or_take") or {}).get("compared"):
            problems.append("no skip-or-take pair compared")
        if not ((last.get("runs") or {}).get("deck") or {}).get("fight_potions"):
            problems.append("no potions per fight reported")
        human = (last.get("critic_phase") or {}).get("human") or {}
        if human.get("used") and human.get("teaches") != "side_only":
            problems.append("human examples taught the critic's main value")
        for entry in rounds:
            values = (entry.get("tuning") or {}).get("values") or {}
            if not all(name in values for name in entity_tuning.V20_FIELDS):
                problems.append(f"round {entry.get('round')}: the v20 settings are not live")
    # main-v21: deaths were credited by closeness in ordinary games and pairs, the critic
    # predicted the enemy HP left, a two-point deck pair played to the game's end was
    # compared, ties and signed gaps were reported, the rounds reported each boss, and
    # the new settings were live in every round.
    if death_weight:
        credited = ((last.get("credit") or {}).get("death_credit") or {}).get("credited") or {}
        if not any(k.startswith("run:") for k in credited):
            problems.append("no death in a game was credited by closeness")
        if "death_credit" not in branches:
            problems.append("no death credit report for pairs")
        if "fight_enemy_left" not in (last.get("critic_side_outputs") or []):
            problems.append("the critic does not predict the enemy HP left")
        two = ((branches.get("games") or {}).get("two_point")) or {}
        if plan.get("two_point_pairs") and not two.get("games"):
            problems.append("no two-point deck pair played")
        if plan.get("two_point_pairs") and not any(
            (by_menu.get(k) or {}).get("compared") for k in plan["two_point_pairs"]
        ):
            problems.append("no two-point deck pair compared")
        if "ties" not in branches:
            problems.append("no tie report")
        if (plan.get("skip_pairs") or plan.get("rest_pairs")) and not any(
            "group_answer" in v for v in by_menu.values()
        ):
            problems.append("no signed gaps for grouped pairs")
        if plan.get("boss_report") and "bosses" not in (last.get("runs") or {}):
            problems.append("no boss report")
        for entry in rounds:
            values = (entry.get("tuning") or {}).get("values") or {}
            if not all(name in values for name in entity_tuning.V21_FIELDS):
                problems.append(f"round {entry.get('round')}: the v21 settings are not live")
    if plan.get("smith_commit"):
        # main-v23: campfire pairs' Smith sides finished their upgrades (never cancelled).
        smiths: Counter[str] = Counter()
        for entry in rounds:
            menus = (entry.get("branches") or {}).get("by_menu") or {}
            for name in ("rest_or_smith", "rest_site"):
                for card, tally in ((menus.get(name) or {}).get("smith_cards") or {}).items():
                    smiths[card] += sum(tally.values())
        if not smiths:
            problems.append("no campfire pair's Smith side recorded its upgrade")
        if smiths.get("cancel"):
            problems.append(f"{smiths['cancel']} campfire Smith sides cancelled their upgrade")
    if plan.get("save_starts"):
        # Save starts: the last round's side games started from saves, and every
        # prefix job replayed its source game.
        starts = last.get("save_starts") or {}
        if not starts.get("from_saves"):
            problems.append("no side game started from a save")
        if starts.get("prefix_failed"):
            problems.append(f"{starts['prefix_failed']} prefix jobs failed")
        # A few loads may fall back (the crystal grid, The Trial); most must not.
        # main-v27: fallbacks at an event known to fail after any save load
        # (entity_save_start.unsafe_fallbacks; EVENT.CRYSTAL_SPHERE) are counted apart:
        # they replay in full, the same games, and a tiny control's few worlds can meet it
        # often (control-v27: 22 of 74, all Crystal Sphere; main-v26 ~5% of starts).
        from spireshift.entity_save_start import unsafe_fallbacks

        fell_back = starts.get("failed_from_save_then_in_full") or 0
        if fell_back and plan.get("area") and last.get("round") is not None:
            fell_back -= min(
                fell_back, unsafe_fallbacks(Path(plan["area"]), f"r{int(last['round']):04d}")
            )
        if fell_back * 4 > (starts.get("from_saves") or 0):
            problems.append(f"{fell_back} of {starts.get('from_saves')} save starts fell back")
    if plan.get("live_branch_share"):
        # main-v24: the pair share is live, and pairs took a matching share of the last
        # round's loss outside fights (at least half the declared share; replays and the
        # caps keep it a little under).
        for entry in rounds:
            values = (entry.get("tuning") or {}).get("values") or {}
            if not all(name in values for name in entity_tuning.V24_FIELDS):
                problems.append(f"round {entry.get('round')}: the v24 settings are not live")
        share = float((plan.get("ppo") or {}).get("branch_share") or 0.0)
        fitted = (last.get("fit") or {}).get("branch") or {}
        taken = fitted.get("share_of_big_picture_loss")
        if (plan.get("ppo") or {}).get("type_weights"):
            # main-v25: each pair type has its own share, capped per step; a tiny round's
            # few steps per type hit the caps, so only the per-type report is checked.
            types = fitted.get("types") or {}
            if not types or not all(row.get("weight", 0) > 0 for row in types.values()):
                problems.append("no per-type pair weights")
        elif taken is None or taken < 0.5 * share:
            problems.append(f"pairs took {taken} of the loss outside fights (declared {share})")
    if plan.get("three_way"):
        problems.extend(v25_problems(rounds, last))
    if plan.get("situated_draws"):
        problems.extend(v26_problems(rounds))
    if plan.get("shadow_critic"):
        problems.extend(v27_problems(plan, rounds, last))
    if plan.get("cancel_pairs") or plan.get("behaviour_alarms"):
        problems.extend(v28_problems(plan, progress, rounds))
    if plan.get("fight_rule"):
        problems.extend(v29_problems(plan, rounds))
    if (plan.get("ppo") or {}).get("direct_pairs"):
        problems.extend(v30_problems(plan, rounds))
    if plan.get("live_near_credit"):
        problems.extend(v31_problems(plan, rounds))
    if plan.get("live_faster_learning"):
        problems.extend(v32_problems(plan, rounds))
    if "explore_menus" in plan:
        problems.extend(v33_problems(plan, rounds))
    if plan.get("live_odds_floor"):
        problems.extend(v34_problems(plan, rounds))
    if plan.get("themes"):
        problems.extend(v35_problems(plan, rounds))
    if plan.get("card_scores") and plan["ppo"]["score_weight"]:
        problems.extend(v36_problems(plan, rounds))
    if plan.get("deck_lessons"):
        problems.extend(v37_problems(plan, rounds))
    if plan.get("deck_steady"):
        problems.extend(v38_problems(plan, rounds))
    if "lent_starts" in plan:
        problems.extend(v39_problems(plan, rounds))
    if "pairs_every" in plan:
        problems.extend(v40_problems(plan, rounds))
    if not sum(a["fights"] for a in boss.values()):
        problems.append("no boss practice played")
    return {
        "passed": not problems,
        "problems": problems,
        "rounds": len(rounds),
        "failed": [f.get("error") for f in failed],
        "compared": {k: v["compared"] for k, v in sorted(by_menu.items())},
        "hold": hold,
        "pick_pairs_with_one_label": same_label,
        **(
            {"luck": (last.get("branches") or {}).get("luck")} if plan.get("situated_draws") else {}
        ),
        "boss_practice": boss,
        "shortfall": (last.get("sources_taken") or {}).get("shortfall"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "train",
            "baseline",
            "final",
            "trace",
            "screens",
            "handoff",
            "speed-check",
            "control-check",
            "retire",
        ),
    )
    parser.add_argument("plan", choices=sorted(PLANS))
    parser.add_argument("--reason", help="retire: why this run will not be resumed")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--processes", type=int, help="game processes (speed only; results do not depend on it)"
    )
    parser.add_argument(
        "--games", type=int, default=16, help="trace/screens/handoff: diagnostic games to play"
    )
    parser.add_argument(
        "--fights", type=int, default=0, help="screens: practice fights to play as well"
    )
    parser.add_argument(
        "--runs", type=int, default=12, help="speed-check: sampled runs (sources for the rest)"
    )
    parser.add_argument(
        "--cycle-guard",
        choices=("v2", "v3"),
        help="trace: play with this cycle guard instead of the plan's (reports only)",
    )
    parser.add_argument(
        "--dev-capped",
        action="store_true",
        help="trace: replay the development worlds this checkpoint's panel left capped",
    )
    args = parser.parse_args()
    trainer = Trainer(Path.cwd(), args.plan)
    if args.processes is not None:
        if not 1 <= args.processes <= 16:
            raise SystemExit("Use between 1 and 16 game processes")
        trainer.plan = {**trainer.plan, "processes": args.processes}
    if args.command == "train":
        result = trainer.train()
        print(json.dumps({"rounds": len(result["rounds"]), "area": trainer.plan["area"]}))
    elif args.command == "retire":
        # The run's bulky files go when the next run starts; nothing is deleted here.
        if not args.reason:
            raise SystemExit("Say why the run will not be resumed (--reason)")
        fresh = retire(trainer.out, "retire command", args.reason)
        print(f"{args.plan} {'retired' if fresh else 'was already retired'}")
    elif args.command == "control-check":
        progress = json.loads((trainer.out / "progress.json").read_text())
        verdict = control_verdict(trainer.plan, progress)
        print(json.dumps(verdict, indent=1))
        if not verdict["passed"]:
            raise SystemExit("The control did not pass: " + "; ".join(verdict["problems"]))
    elif args.command == "baseline":
        print(json.dumps({k: v for k, v in trainer.baseline().items() if k != "games_detail"}))
    elif args.command == "trace":
        if args.checkpoint is None or not 1 <= args.games <= 64:
            raise SystemExit("Name the weights to trace and between 1 and 64 games")
        report = trainer.trace(args.checkpoint, args.games, args.dev_capped, args.cycle_guard)
        print(json.dumps({"deck": report["deck"], "trace": report["trace"]}, indent=1))
    elif args.command == "screens":
        if args.checkpoint is None or not 1 <= args.games <= 16 or not 0 <= args.fights <= 16:
            raise SystemExit("Name the weights, 1 to 16 games and 0 to 16 practice fights")
        report = trainer.screens(args.checkpoint, args.games, args.fights)
        keys = (
            "projection",
            "host",
            "game_build",
            "adapter",
            "games",
            "practice_fights",
            "card_numbers",
            "new_facts",
        )
        print(json.dumps({k: report[k] for k in keys}, indent=1))
    elif args.command == "speed-check":
        from spireshift.entity_speed_check import speed_check

        if args.checkpoint is None or not 4 <= args.runs <= 32:
            raise SystemExit("Name the weights and between 4 and 32 runs")
        report = speed_check(trainer, args.checkpoint, args.runs)
        shown = ("pairs", "identical", "by_family", "statuses", "decisions", "sources", "seconds")
        print(json.dumps({k: report[k] for k in shown}, indent=1))
        if report["identical"] != report["pairs"]:
            raise SystemExit(f"{report['pairs'] - report['identical']} games differ")
    elif args.command == "handoff":
        if args.checkpoint is None or not 1 <= args.games <= 16:
            raise SystemExit("Name the weights and between 1 and 16 games")
        report = trainer.handoff(args.checkpoint, args.games)
        print(json.dumps({k: report[k] for k in ("host", "verdict")}, indent=1))
    else:
        if args.checkpoint is None:
            raise SystemExit("Name the checkpoint for the sealed final-test panel")
        result = trainer.final(args.checkpoint)
        print(json.dumps({k: v for k, v in result.items() if k != "games_detail"}))


if __name__ == "__main__":
    main()
