"""Judge and train predictors against the predictor test (docs/entity-predictor-test-v1.md).

A predictor gives a menu's worth: the declared rewards still to come. For a choice of the
test it is asked at the first map screen after each of the two answers (or right after the
answer), the rewards paid up to there are added, and the difference between the two sides is
compared with the average difference over the sixteen replays. ``ceiling`` says how high
that comparison can go at all.

Reports and separate files only: no run's critic is changed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import random
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from spireshift.entity_predictor_test import AREA, PLAN, SOURCE, SOURCE_ROUND

OUTCOMES = ("result", "two_point", "next_hp", "final_floor")
PLACES = ("map", "after")
Predictor = Callable[[list[bytes]], np.ndarray]


# --- the choices ------------------------------------------------------------------------------


def load_choices(root: Path) -> list[list[dict[str, Any]]]:
    """Every choice's finished games (a replay counts when both of its sides finished)."""
    out = []
    for path in sorted((root / AREA / "rows").glob("c*.pkl")):
        rows = [r for r in pickle.loads(path.read_bytes()) if "error" not in r]
        both = Counter(r["replay"] for r in rows)
        rows = [r for r in rows if both[r["replay"]] == 2]
        if len(rows) >= 16 and len({r["answer"] for r in rows}) == 2:
            out.append(sorted(rows, key=lambda r: (r["replay"], r["side"])))
    return out


def outcome(row: dict[str, Any], name: str, mark_value: dict[bytes, float] | None = None) -> float:
    """A game's measured outcome: the whole declared result, the result scored half after
    the next boss or elite (with the critic there) and half at the end, the share of HP
    left after the next elite or boss (0 when it was lost or never reached), the floor."""
    if name == "result":
        return float(row["result"])
    if name == "final_floor":
        return float(row["final_floor"])
    if name == "next_hp":
        fight = row["next_fight"]
        return 0.0 if fight is None or not fight["won"] else float(fight["hp"]) / 80.0
    if "mark" not in row or mark_value is None:
        return float(row["result"])
    at_mark = float(row["rewards_to_mark"]) + mark_value[row["mark"]]
    return 0.5 * float(row["result"]) + 0.5 * at_mark


def gaps(choice: Sequence[dict[str, Any]], name: str, marks: Any = None) -> np.ndarray:
    """Side 0's outcome minus side 1's, one number per replay."""
    sides = [[outcome(r, name, marks) for r in choice if r["side"] == s] for s in (0, 1)]
    difference: np.ndarray = np.array(sides[0]) - np.array(sides[1])
    return difference


def ceiling(found: Sequence[np.ndarray]) -> dict[str, float]:
    """The spread of the true differences, the luck in one replay, and the highest
    correlation a perfect predictor could reach against one replay and against the average."""
    noise = float(np.mean([g.var(ddof=1) for g in found]))
    raw = float(np.mean([g.mean() ** 2 for g in found]))
    luck = float(np.mean([g.var(ddof=1) / len(g) for g in found]))
    true = max(0.0, raw - luck)
    # The 95% upper end over resampled choices: with few choices "0" only means "small".
    each = np.array([g.mean() ** 2 - g.var(ddof=1) / len(g) for g in found])
    again = np.random.default_rng(1).integers(0, len(each), (2000, len(each)))
    high = max(0.0, float(np.quantile(each[again].mean(axis=1), 0.95)))
    return {
        "true_gap_sd": math.sqrt(true),
        "true_gap_sd_at_most": math.sqrt(high),
        "at_most_against_one_replay": math.sqrt(high / (high + noise)) if noise else 1.0,
        "one_replay_luck_sd": math.sqrt(noise),
        "best_against_one_replay": math.sqrt(true / (true + noise)) if noise else 1.0,
        "best_against_the_average": math.sqrt(true / raw) if raw else 0.0,
        "choices_with_a_clear_winner": float(
            np.mean([abs(g.mean()) > 2 * g.std(ddof=1) / math.sqrt(len(g)) for g in found])
        ),
    }


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Through zero: which side is called 0 is arbitrary for most choices."""
    scale = math.sqrt(float((x**2).sum() * (y**2).sum()))
    return float((x * y).sum() / scale) if scale else 0.0


def judged(predicted: np.ndarray, found: Sequence[np.ndarray], seed: str = "x") -> dict[str, float]:
    """A predictor's differences against the average ones: the correlation with its spread
    over resampled choices, and the share of the winnable difference its picks would win
    (1: always the better side, 0: a coin, -1: always the worse)."""
    actual = np.array([g.mean() for g in found])
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16))
    n = len(actual)
    again = [correlation(predicted[i], actual[i]) for i in rng.integers(0, n, (1000, n))]
    return {
        "correlation": round(correlation(predicted, actual), 4),
        "low": round(float(np.quantile(again, 0.05)), 4),
        "high": round(float(np.quantile(again, 0.95)), 4),
        "picks_right": round(float(np.mean(np.sign(predicted) == np.sign(actual))), 4),
        "share_won": round(float((np.sign(predicted) * actual).sum() / np.abs(actual).sum()), 4),
    }


def states(choices: Sequence[Sequence[dict[str, Any]]], predictor: Predictor) -> dict[str, Any]:
    """The worth of one state (a side's screen right after its answer): the average result of
    its replays against the prediction, overall and per act. ``best`` is the share of the
    results' spread a perfect predictor would explain, ``explains`` this one's (its mean and
    scale taken as they are), ``correlation`` is with the averages."""
    rows = []
    for c in choices:
        for side in (0, 1):
            mine = [r for r in c if r["side"] == side and r.get("after")]
            if len(mine) >= 8:
                rest = np.array([r["result"] - r["rewards_to_after"] for r in mine])
                rows.append((mine[0]["after"], mine[0]["act"], rest))
    guess = predictor([r[0] for r in rows])

    def part(keep: list[int]) -> dict[str, float]:
        averages = np.array([rows[i][2].mean() for i in keep])
        luck = float(np.mean([rows[i][2].var(ddof=1) for i in keep]))
        between = float(averages.var(ddof=1)) - float(
            np.mean([rows[i][2].var(ddof=1) / len(rows[i][2]) for i in keep])
        )
        total = luck + max(0.0, between)
        error = float(np.mean([((rows[i][2] - guess[i]) ** 2).mean() for i in keep]))
        return {
            "states": len(keep),
            "best": round(max(0.0, between) / total, 4),
            "explains": round(1 - error / total, 4),
            "correlation": round(float(np.corrcoef(guess[keep], averages)[0, 1]), 4),
        }

    acts = [r[1] for r in rows]
    return {
        "all": part(list(range(len(rows)))),
        **{f"act{a}": part([i for i, b in enumerate(acts) if b == a]) for a in (1, 2, 3)},
    }


# --- predictors -------------------------------------------------------------------------------


def predicted_gaps(
    choices: Sequence[Sequence[dict[str, Any]]], predictor: Predictor, place: str
) -> np.ndarray:
    """Side 0's predicted result minus side 1's, averaged over the replays' screens."""
    blobs = sorted({r[place] for c in choices for r in c if r.get(place)})
    value = dict(zip(blobs, predictor(blobs).tolist(), strict=True))
    out = []
    for choice in choices:
        sides: list[list[float]] = [[], []]
        for r in choice:
            blob = r.get(place)
            known = r["result"] if not blob else r[f"rewards_to_{place}"] + value[blob]
            sides[r["side"]].append(float(known))
        out.append(float(np.mean(sides[0]) - np.mean(sides[1])))
    return np.array(out)


def features(public: dict[str, Any]) -> list[float]:
    """The simple formula's facts: HP, max HP, floor, gold and deck basics."""
    from spireshift.entity_game import deck_facts

    held, run = public["context"]["persistent"]["player"], public["context"]["persistent"]["run"]
    deck = deck_facts(public)
    hp = held["hp"] / max(1, held["max_hp"])
    size = float(deck.get("deck_size", 0))
    act = int(run["act"])
    base = [
        hp,
        hp * hp,
        held["max_hp"] / 80.0,
        run["floor"] / 48.0,
        min(held["gold"], 500) / 500.0,
        size / 30.0,
        deck.get("upgraded", 0) / 10.0,
        deck.get("basic", 0) / 10.0,
        deck.get("curses", 0) / 5.0,
        deck["relics"] / 15.0,
        deck["potions"] / 3.0,
    ]
    return [1.0, *(x if a == act else 0.0 for a in (1, 2, 3) for x in (1.0, *base))]


def returns(game: dict[str, Any], settings: Any) -> list[float]:
    """At each step outside fights the rewards still to come, discounted once per such
    step, as the critic's own chain is (None would be a fight step; it gets nan)."""
    from spireshift.entity_ppo import episode_rewards

    rewards = episode_rewards(
        game, None, settings.hp_reward, settings.death_credit, settings.max_hp_reward
    )
    out, total = [math.nan] * len(rewards), 0.0
    for t in reversed(range(len(rewards))):
        outside = not game["steps"][t]["facts"].get("in_fight")
        total = settings.value_scale * rewards[t] + (settings.gamma if outside else 1.0) * total
        if outside:
            out[t] = total
    return out


def own_games(root: Path) -> list[dict[str, Any]]:
    """The source round's finished full runs: their menus outside fights and what followed.
    No predictor here was trained on them; the test's choices come from some of them."""
    from spireshift.entity_ppo import Settings
    from spireshift.entity_round_games import unpack
    from spireshift.entity_training import PLANS

    settings = Settings(**PLANS[PLAN]["ppo"])
    out = []
    folder = root / PLANS[SOURCE]["area"] / "round-games" / f"r{SOURCE_ROUND:04d}"
    for path in sorted(folder.glob("game-*.bin")):
        game = unpack(path.read_bytes())
        if game.get("kind") != "run" or game["status"] not in ("died", "victory"):
            continue
        after = returns(game, settings)
        rows = [
            (s["factors"][0][0], s["facts"]["act"], s["facts"]["floor"], after[t])
            for t, s in enumerate(game["steps"])
            if not math.isnan(after[t]) and s["facts"].get("kind") == "map_navigation"
        ]
        out.append({"seed": game["seed"], "rows": rows})
    return out


def formula(games: Sequence[dict[str, Any]], without: set[str]) -> Predictor:
    """A ridge regression on ``features``, from the games whose seeds are not ``without``."""
    from spireshift.entity_policy import unpack

    x, y = [], []
    for g in games:
        if g["seed"] not in without:
            x += [features(unpack(blob)) for blob, *_ in g["rows"]]
            y += [r[3] for r in g["rows"]]
    a, b = np.array(x), np.array(y)
    weights = np.linalg.solve(a.T @ a + 1.0 * np.eye(a.shape[1]), a.T @ b)
    return lambda blobs: np.array([features(unpack(v)) for v in blobs]) @ weights


def network(state: dict[str, Any], config: dict[str, Any], device: Any) -> Predictor:
    """A critic's value output."""
    from dataclasses import replace

    from spireshift.entity_encoder import encoder_for
    from spireshift.entity_model import EntityPolicy, ModelConfig
    from spireshift.entity_policy import unpack
    from spireshift.entity_ppo import value_function

    # A run's critic may have more side predictions than its player, whose layout is saved.
    layout = ModelConfig(**config)
    have = next(reversed([v for k, v in state.items() if k.startswith("values.")])).shape[0]
    extra = layout.extra_heads + have - layout.outputs
    model = EntityPolicy(replace(layout, extra_heads=extra))
    model.load_state_dict(state)
    model.to(device).eval()
    encode, value_of = encoder_for(model.config.encoder), value_function(model, device)
    return lambda blobs: np.array(value_of([encode(unpack(b)) for b in blobs]), dtype=float)


def explained(
    games: Sequence[dict[str, Any]], predictor: Predictor, seeds: set[str]
) -> dict[str, float]:
    """The share of the results' spread a predictor explains on those games' map screens."""
    rows = [r for g in games if g["seed"] in seeds for r in g["rows"]]
    guess, actual = predictor([r[0] for r in rows]), np.array([r[3] for r in rows])
    acts = np.array([r[1] for r in rows])

    def share(mask: np.ndarray) -> float:
        error = float(((actual[mask] - guess[mask]) ** 2).mean())
        return round(1 - error / float(actual[mask].var()), 4)

    everything = np.ones(len(rows), dtype=bool)
    return {
        "screens": len(rows),
        "all": share(everything),
        **{f"act{a}": share(acts == a) for a in (1, 2, 3)},
        "correlation": round(float(np.corrcoef(guess, actual)[0, 1]), 4),
    }


# --- training candidates ------------------------------------------------------------------------


def train(
    root: Path,
    name: str,
    human: int,
    own_rounds: int,
    seed: str,
    near: bool = False,
    today: bool = False,
) -> dict[str, Any]:
    """A critic from main-v28's playing network with a fresh value output, taught first by
    ``human`` human examples (0: none) and then by the kept choices of ``own_rounds`` rounds
    per run. ``today``: from main-v28's critic instead, its value output kept. ``near``: it
    also learns to predict the next elite or boss fight (won, HP left), a nearer and less
    noisy result. Checked on map screens of the source round's games outside the test."""
    from dataclasses import replace

    import torch

    from spireshift.entity_encoder import encoder_for, pack_encoded
    from spireshift.entity_model import EntityPolicy, ModelConfig
    from spireshift.entity_policy import unpack
    from spireshift.entity_ppo import Prepared, Settings, fit_critic
    from spireshift.entity_sources import load_sources
    from spireshift.entity_training import HISTORY_DIR, PLANS

    began = time.monotonic()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    saved = torch.load(
        root / PLANS[SOURCE]["area"] / "trainer-state.pt", map_location="cpu", weights_only=False
    )
    layout = ModelConfig(**saved["config"])
    heads = 3 if near else 0
    model = EntityPolicy(replace(layout, extra_heads=heads))
    start = dict(saved["critic" if today else "model"])
    torch.manual_seed(int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16))
    fresh = model.state_dict()
    for key in [k for k in start if k.startswith("values.")]:
        if not today:
            start[key] = fresh[key]
        elif start[key].shape != fresh[key].shape:
            # The side outputs both have keep their weights; new ones start fresh.
            rows = min(len(start[key]), len(fresh[key]))
            start[key] = torch.cat([start[key][:rows], fresh[key][rows:]])
    model.load_state_dict(start)
    model.to(device)
    settings = Settings(**PLANS[PLAN]["ppo"])
    settings = Settings(
        **{
            **settings.__dict__,
            "human_value": True,
            "human_share": 0.0,
            "critic_epochs": 3,
            "critic_patience": 6,
            "minibatch_steps": 1024,
        }
    )
    encode = encoder_for(model.config.encoder)
    sources = load_sources(root / AREA / "sources", 2)
    assert sources is not None
    tested = {s["seed"] for s in sources["branches"]}
    games = [g for g in own_games(root) if g["seed"] not in tested]
    held = [
        Prepared([(pack_encoded(encode(unpack(blob))), 0)], 0.0, 0.0, target=y, big_picture=True)
        for g in games
        for blob, _, _, y in g["rows"][::2]
    ]
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=settings.weight_decay)
    report: dict[str, Any] = {"name": name, "human": human, "near": near, "today": today}
    report["held_back"] = len(held)
    rng = random.Random(seed)
    if human:
        with (root / "artifacts/human-runs/critic-examples-v2.pkl").open("rb") as handle:
            steps = pickle.load(handle)["steps"]
        steps = rng.sample(steps, min(human, len(steps)))
        for s in steps:
            if not near:
                s.auxiliary, s.auxiliary_mask = s.auxiliary[:5], s.auxiliary_mask[:5]
        report["human_phase"] = fit_critic(
            model, optimizer, steps, held, settings, device, seed=rng.randrange(1 << 30)
        )
        del steps
    own: list[Any] = []
    for run in ("main-v27", "main-v28"):
        for path in sorted((root / PLANS[run]["area"] / HISTORY_DIR).glob("r*.pkl"))[-own_rounds:]:
            with path.open("rb") as handle:
                own.extend(pickle.load(handle))
    report["own_choices"] = len(own)
    report["own_phase"] = fit_critic(
        model, optimizer, own, held, settings, device, seed=rng.randrange(1 << 30)
    )
    out = root / AREA / "candidates"
    out.mkdir(parents=True, exist_ok=True)
    report["minutes"] = round((time.monotonic() - began) / 60, 1)
    torch.save(
        {
            "config": saved["config"],
            "critic": {k: v.cpu() for k, v in model.state_dict().items()},
            "report": report,
        },
        out / f"{name}.pt",
    )
    (out / f"{name}.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


# --- the assessment ----------------------------------------------------------------------------


def assess(root: Path) -> dict[str, Any]:
    import torch

    from spireshift.entity_training import PLANS

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    choices = load_choices(root)
    games = own_games(root)
    tested = {c[0]["seed"] for c in choices}
    saved = torch.load(
        root / PLANS[SOURCE]["area"] / "trainer-state.pt", map_location="cpu", weights_only=False
    )
    predictors: dict[str, Predictor] = {
        "formula": formula(games, tested),
        "critic of main-v28": network(saved["critic"], saved["config"], device),
    }
    for path in sorted((root / AREA / "candidates").glob("*.pt")):
        found = torch.load(path, map_location="cpu", weights_only=False)
        predictors[path.stem] = network(found["critic"], found["config"], device)
    critic = predictors["critic of main-v28"]
    screens = sorted({r["mark"] for c in choices for r in c if "mark" in r})
    marks = dict(zip(screens, critic(screens).tolist(), strict=True))
    actual = {name: [gaps(c, name, marks) for c in choices] for name in OUTCOMES}
    report: dict[str, Any] = {
        "choices": len(choices),
        "games": sum(len(c) for c in choices),
        "menus": dict(Counter(c[0]["menu"] for c in choices)),
        "ceiling": {
            name: {k: round(v, 4) for k, v in ceiling(found).items()}
            for name, found in actual.items()
        },
        "ceiling_by_menu": {
            menu: {
                name: {
                    k: round(v, 4)
                    for k, v in ceiling(
                        [g for g, c in zip(found, choices, strict=True) if c[0]["menu"] == menu]
                    ).items()
                }
                for name, found in actual.items()
            }
            for menu in sorted({c[0]["menu"] for c in choices})
        },
        # Does a nearer outcome's average difference say who wins the whole game's?
        "nearer_against_result": {
            name: judged(np.array([g.mean() for g in actual[name]]), actual["result"])
            for name in OUTCOMES[1:]
        },
        "predictors": {},
    }
    # Half of the untested games judge every predictor's worth of a state; the formula
    # learned from the other half for this.
    rest = sorted({g["seed"] for g in games} - tested)
    half = set(rest[::2])
    for name, predictor in predictors.items():
        fair = formula(games, tested | half) if name == "formula" else predictor
        report["predictors"][name] = {
            "states": explained(games, fair, half),
            "replayed_states": states(choices, predictor),
            **{
                place: judged(predicted_gaps(choices, predictor, place), actual["result"])
                for place in PLACES
            },
        }
    (root / AREA / "assessment.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def clean(root: Path) -> list[str]:
    """Delete the candidates' weights once they are compared; their reports, the games' rows
    and the assessment stay."""
    area = root / AREA
    judged_names = set(json.loads((area / "assessment.json").read_text())["predictors"])
    gone = []
    for path in sorted((area / "candidates").glob("*.pt")):
        if path.stem in judged_names:
            path.unlink()
            gone.append(path.name)
    return gone


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("assess")
    commands.add_parser("clean")
    t = commands.add_parser("train")
    t.add_argument("name")
    t.add_argument("--human", type=int, default=0)
    t.add_argument("--own-rounds", type=int, default=6)
    t.add_argument("--near", action="store_true")
    t.add_argument("--today", action="store_true")
    args = parser.parse_args(argv)
    root = Path.cwd()
    if args.command == "assess":
        print(json.dumps(assess(root), indent=1))
    elif args.command == "clean":
        print(json.dumps(clean(root)))
    else:
        seed = f"entity-{args.name}"
        found = train(root, args.name, args.human, args.own_rounds, seed, args.near, args.today)
        print(json.dumps(found, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
