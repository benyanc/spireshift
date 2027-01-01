"""Live check of game builds v66 and v67: shops entered with Lord's Parasol, on two builds.

    uv run --no-sync python -B scripts/check-lords-parasol-v66.py [worlds]
        [--builds v65,v66] [--prefix PARASOLCHECK] [--processes 8]
For each fixed check world the player walks to its first map, the game's own save is taken
there, and the same save (with Lord's Parasol added and the visited path moved to a shop of
that map) is loaded on both builds. This is a prepared diagnostic, never training or strength
evidence. The player then plays on for some decisions. Each shop is checked: when the
merchant's own screen first shows, the relic must have bought everything and its card removal
must be done, and no later answer may be refused. No recorded game is replayed; nothing is
trained. Writes artifacts/entity-learning/check-<newer build>/report.json and drops each
game's log. While a run trains, use few processes. Seeds of an earlier check are never
played again: give each check its own ``--prefix``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path.cwd()
AREA = "artifacts/entity-learning/check-{}"
WEIGHTS = ROOT / "artifacts/entity-learning/main-v28/weights/ema-r0010.pt"
RELIC = "RELIC.LORDS_PARASOL"
REWARDING = ("RELIC.ORRERY", "RELIC.CAULDRON")
DECISIONS = 60


def play(
    build: str, seed: str, save: str | None, folder: Path, decisions: int
) -> tuple[list[dict[str, Any]], str | None, str | None]:
    """(what each screen showed, the save at the first map, the error that stopped it)."""
    from spireshift.entity_choice_fast import (
        EntityConverterBridge,
        ScreenIds,
        fast_core,
        new_fast_guard,
    )
    from spireshift.entity_game import WORKER, init_worker, load_player
    from spireshift.entity_map import MapMemory
    from spireshift.entity_policy import EntityAnswer
    from spireshift.entity_save_start import MAP_KIND, saving_worker
    from spireshift.entity_training import (
        ADAPTER_V4,
        ADAPTER_V5,
        ADAPTER_V6,
        GAME_BUILD_V65,
        GAME_BUILD_V66,
        GAME_BUILD_V67,
        PLANS,
    )
    from spireshift.native_lookahead_diagnostic_v1 import fight_step

    plan = PLANS["main-v28"]
    pins = {
        "v65": (GAME_BUILD_V65, ADAPTER_V4),
        "v66": (GAME_BUILD_V66, ADAPTER_V5),
        "v67": (GAME_BUILD_V67, ADAPTER_V6),
    }[build]
    WORKER.clear()
    init_worker(str(ROOT), plan["projection"], plan["host"], None, *pins)
    ctx, ids = WORKER["ctx"], ScreenIds(False)
    player = load_player(str(WEIGHTS), False)
    memory = MapMemory()
    answer = EntityAnswer(fast_core(player, f"{seed}|parasol", new_fast_guard("v3", ids), ids))
    folder.mkdir(parents=True)
    native = saving_worker(ctx, folder / "worker")
    converter = EntityConverterBridge(ROOT, ctx["node"], folder / "converter.log")
    boundary = time.monotonic() + 300
    seen: list[dict[str, Any]] = []
    error, map_save = None, None
    try:
        current = (
            native.request("mount", seed=seed, timeout=25)
            if save is None
            else native.request("load", seed=seed, save_json=save, timeout=30)
        )
        inside, here = False, None
        for _ in range(decisions):
            frame = converter.project(current["snapshot"], current["reads"], None, boundary)
            if frame["terminal"]:
                break
            inside, here = fight_step(frame["public_input"], inside, here)
            frame = memory.frame(frame, inside)
            public = frame["public_input"]
            interaction = public["context"]["interaction"]
            if save is None and interaction["kind"] == MAP_KIND:
                map_save = native.request("save", timeout=20)["save_json"]
                break
            choice = answer.choose(frame)
            memory.chosen(public, choice["action_index"])
            picked = public["candidates"][choice["action_index"]]
            held = public["context"]["persistent"]["player"]
            seen.append(
                {
                    "kind": interaction["kind"],
                    "floor": public["context"]["persistent"]["run"]["floor"],
                    "deck": len(held.get("deck") or ()),
                    "relics": len(held.get("relics") or ()),
                    "answer": f"{picked['verb']} {picked.get('label')}",
                    "stock": [
                        c.get("label")
                        for c in public["candidates"]
                        if (c.get("subject") or {}).get("role") == "shop_offer"
                        or "removal" in str(c.get("label")).lower()
                    ],
                }
            )
            binding = frame["actions"][choice["action_index"]]
            after = native.request(
                "step",
                snapshot_id=current["snapshot"]["snapshot_id"],
                action_index=binding["raw_index"],
                timeout=20,
            )
            receipt = {
                "binding_id": frame["binding_id"],
                "delivery": "delivered",
                "delivery_domain": after["delivery_domain"],
                "bound_action_id": binding["bound_action_id"],
                "runtime_instance_id": frame["observation"]["runtime_instance_id"],
                "before_snapshot_id": frame["observation"]["snapshot_id"],
                "successor_snapshot_id": after["snapshot"]["snapshot_id"],
            }
            answer.acknowledge(receipt)
            converter.commit(choice, receipt, boundary)
            current = after
        native.close()
        converter.close()
    except Exception as problem:
        error = f"{type(problem).__name__}: {problem}"[:300]
    finally:
        converter.stop()
        native.stop()
    return seen, map_save, error


def shop_save(saved: str, seed: str) -> str | None:
    """The saved run standing on the nearest shop of its map, holding Lord's Parasol."""
    doc = json.loads(saved)
    chart = doc["acts"][0]["saved_map"]

    def spot(coord: dict[str, Any]) -> tuple[int, int]:
        return int(coord.get("col", 0)), int(coord.get("row", 0))

    points = {spot(p["coord"]): p for p in [chart["start"], *chart["points"]]}
    ways: list[list[tuple[int, int]]] = [[spot(chart["start"]["coord"])]]
    met = set()
    while ways:
        way = ways.pop(0)
        point = points.get(way[-1])
        if point is None or way[-1] in met:
            continue
        met.add(way[-1])
        if point.get("type") == "shop":
            doc["visited_map_coords"] = [{"col": c, "row": r} for c, r in way]
            doc["pre_finished_room"] = None
            # The floor shown is the number of rooms in the run's history.
            history = doc["map_point_history"]
            history[0] = [json.loads(json.dumps(history[0][0])) for _ in way[:-1]]
            held = doc["players"][0]["relics"]
            held.append({"floor_added_to_deck": 1, "id": RELIC})
            # The shop's third relic is one that offers rewards of its own when bought:
            # answering those is where the purchases went on behind the player's back.
            for bag in (doc["players"][0]["relic_grab_bag"], doc["shared_relic_grab_bag"]):
                bag["relic_id_lists"]["shop"] = list(REWARDING)
            return json.dumps(doc)
        ways.extend([*way, spot(c)] for c in point.get("children") or ())
    return None


def raw_screens(folder: Path) -> list[dict[str, Any]]:
    """Every screen the host showed: its kind, deck size, and what the shop still sold."""
    found = []
    with gzip.open(folder / "worker/private-transcript.jsonl.gz", "rt") as lines:
        for line in lines:
            shown = json.loads(line).get("response") or {}
            if shown.get("type") == "error":
                found.append({"error": shown.get("message")})
            if shown.get("type") != "decision":
                continue
            catalog = shown.get("shop_catalog") or {}
            offers = [x for kind in ("cards", "relics") for x in catalog.get(kind) or ()]
            found.append(
                {
                    "decision": shown.get("decision"),
                    "room": (shown.get("context") or {}).get("room_type"),
                    "deck": (shown.get("player") or {}).get("deck_size"),
                    # A potion that finds the belt full stays in the shop, as in the game.
                    "stocked": sum(bool(x.get("stocked", x.get("is_stocked"))) for x in offers),
                    "removal": (catalog.get("card_removal") or {}).get("stocked"),
                }
            )
    return found


def first_map(case: tuple[str, str, str]) -> str | None:
    """The save at the seed's shop, made from the first map (None: no shop to reach)."""
    games, build, seed = case
    _, saved, _ = play(build, seed, None, Path(games) / f"map-{seed}", 40)
    return shop_save(saved, seed) if saved else None


def check(case: tuple[str, str, str, str | None]) -> dict[str, Any]:
    games, build, seed, shop = case
    folder = Path(games) / f"{build}-{seed}"
    if shop is None:
        return {"case": seed, "build": build, "skipped": "no shop on the map"}
    seen, _, error = play(build, seed, shop, folder / "shop", DECISIONS)
    screens = raw_screens(folder / "shop")
    first = next((s for s in screens if s.get("decision") == "merchant_approach"), None)
    row = {
        "case": seed,
        "build": build,
        "error": error,
        "answers": len(seen),
        "refused": [s["error"] for s in screens if "error" in s],
        "before_the_merchant": [
            s.get("decision") for s in screens[: screens.index(first)] if first and "decision" in s
        ]
        if first
        else [s.get("decision") for s in screens][:12],
        "merchant_first_shown": first,
        "left_the_shop": any(s.get("room") not in (None, "Shop") for s in screens),
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("worlds", nargs="?", type=int, default=10)
    parser.add_argument("--builds", default="v65,v66")
    parser.add_argument("--prefix", default="PARASOLCHECK")
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    builds = args.builds.split(",")
    out = ROOT / AREA.format(builds[-1])
    games = str(out / "games")
    shutil.rmtree(games, ignore_errors=True)
    seeds = [f"{args.prefix}{n:02d}" for n in range(1, args.worlds + 1)]
    with ProcessPoolExecutor(args.processes) as pool:
        starts = [(games, builds[-1], seed) for seed in seeds]
        shops = dict(zip(seeds, pool.map(first_map, starts), strict=True))
        cases = [(games, b, seed, shops[seed]) for seed in seeds for b in builds]
        rows = list(pool.map(check, cases))
    report: dict[str, Any] = {"weights": str(WEIGHTS.relative_to(ROOT)), "games": rows}
    for build in builds:
        mine = [r for r in rows if r["build"] == build and "skipped" not in r]
        firsts = [r["merchant_first_shown"] for r in mine if r["merchant_first_shown"]]
        report[build] = {
            "shops": len(mine),
            "merchant_shown": len(firsts),
            "shown_before_everything_was_bought": sum(
                f["stocked"] > 0 or f["removal"] is not False for f in firsts
            ),
            "stopped": sum(bool(r["error"] or r["refused"]) for r in mine),
        }
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    for r in rows:
        print(json.dumps(r))
    print(json.dumps({b: report[b] for b in builds}, indent=1))
    shutil.rmtree(games, ignore_errors=True)


if __name__ == "__main__":
    main()
