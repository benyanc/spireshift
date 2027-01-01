"""The act map, remembered from the map screen (main-v12, encoder v3).

The game shows the act's map only on the map screen. A player using encoder v3 also
sees it on every other screen of that act, from its own memory of what the map screen
last showed and where its own travel choices took it:

* Outside fights: the rooms it can still reach (``map_memory``): its position and
  every later node it can reach, each with its row, column, room type and the reachable
  rooms it leads to.
* In fights: one short summary (``map_summary``): floors to the boss, and for elites,
  rest sites, shops, treasure and unknown rooms whether one can still be reached and
  how many floors away the nearest is.

A node is reachable by the map's paths, or, while Winged Boots has charges left (its
public counter, which the game removes at 0), anywhere later in the act: a charge lets
the player travel to any room of the next row, and every later room descends from one.
Only public facts are used: the map screen's nodes, the player's own delivered map
choices and the relic counter. The map screen itself is shown as the game sends it.
"""

from __future__ import annotations

import copy
from typing import Any

from spireshift.entity_damage import damage_view

MAP_READ = "map_memory"
SUMMARY_READ = "map_summary"
ROOM_TYPES = ("elite", "restsite", "shop", "treasure", "unknown")
BOOTS = "WINGED_BOOTS"
Position = tuple[int, int]  # (col, row)


def boots_charges(public: dict[str, Any]) -> int:
    """Winged Boots charges left: its public counter (absent once it reaches 0)."""
    player = public["context"]["persistent"].get("player") or {}
    total = 0
    for relic in player.get("relics") or []:
        if relic.get("definition_id") == BOOTS:
            counter = relic.get("counter")
            total += counter if type(counter) is int and counter > 0 else 0
    return total


def reachable(
    nodes: list[dict[str, Any]], position: Position | None, charges: int
) -> list[dict[str, Any]]:
    """Nodes after ``position`` the player can still reach, in map order."""
    by = {(n["col"], n["row"]): n for n in nodes}
    here = -1 if position is None else position[1]
    if charges > 0:
        return [n for n in nodes if n["row"] > here]
    if position is None or position not in by:
        lowest = min(n["row"] for n in nodes)
        todo = [(n["col"], n["row"]) for n in nodes if n["row"] == lowest]
        seen = set(todo)
    else:
        todo, seen = [position], set()
    while todo:
        at = todo.pop()
        for child in by.get(at, {}).get("children") or []:
            key = (child["col"], child["row"])
            if key not in seen:
                seen.add(key)
                todo.append(key)
    return [n for n in nodes if (n["col"], n["row"]) in seen and n["row"] > here]


class MapMemory:
    """The current act's map and position, from public screens and delivered choices."""

    # main-v31: also show what attacks do and what the enemies intend (entity_damage).
    damage = False

    def __init__(self, damage: bool = False) -> None:
        self.damage = damage
        self.act: Any = None
        self.nodes: list[dict[str, Any]] | None = None
        self.position: Position | None = None

    def observe(self, public: dict[str, Any]) -> None:
        run = public["context"]["persistent"].get("run") or {}
        if run.get("act") != self.act:
            self.act, self.nodes, self.position = run.get("act"), None, None
        interaction = public["context"]["interaction"]
        if interaction.get("kind") != "map_navigation":
            return
        context = interaction["content"]["context"]
        # Room facts only: the node handles (public slots) belong to that screen alone.
        self.nodes = [
            {
                "col": n["col"],
                "row": n["row"],
                "point_type": n["point_type"],
                "children": [
                    {"col": c["col"], "row": c["row"], "point_type": c["point_type"]}
                    for c in n.get("children") or []
                ],
            }
            for n in context["nodes"]
        ]
        current = context.get("current_position")
        self.position = None if not current else (current["col"], current["row"])

    def chosen(self, public: dict[str, Any], index: int) -> None:
        """A delivered map choice moves the player to the chosen room."""
        if public["context"]["interaction"].get("kind") != "map_navigation":
            return
        properties = (public["candidates"][index].get("subject") or {}).get("properties") or {}
        col, row = properties.get("col"), properties.get("row")
        if type(col) is int and type(row) is int:
            self.position = (col, row)

    def read(self, public: dict[str, Any], in_fight: bool) -> dict[str, Any] | None:
        """The read this screen gets (None on the map screen or before any map)."""
        if self.nodes is None or public["context"]["interaction"].get("kind") == "map_navigation":
            return None
        ahead = reachable(self.nodes, self.position, boots_charges(public))
        here = -1 if self.position is None else self.position[1]
        boss = [n["row"] for n in self.nodes if n["point_type"] == "boss"]
        last = max(boss) if boss else max(n["row"] for n in self.nodes) + 1
        if in_fight:
            summary: dict[str, Any] = {"kind": SUMMARY_READ, "floors_to_boss": last - here}
            for kind in ROOM_TYPES:
                rows = [n["row"] - here for n in ahead if n["point_type"] == kind]
                summary[f"{kind}_reachable"] = bool(rows)
                summary[f"{kind}_nearest"] = min(rows) if rows else None
            return {"kind": SUMMARY_READ, "content": summary}
        keep = {(n["col"], n["row"]) for n in ahead}
        current = None
        if self.position is not None:
            node = next((n for n in self.nodes if (n["col"], n["row"]) == self.position), None)
            current = {
                "col": self.position[0],
                "row": self.position[1],
                "point_type": None if node is None else node["point_type"],
            }
        return {
            "kind": MAP_READ,
            "content": {
                "kind": MAP_READ,
                "current_position": current,
                "floors_to_boss": last - here,
                # entity_id None: each room is its own item, with no current public slot.
                "nodes": [
                    {
                        "entity_id": None,
                        "col": n["col"],
                        "row": n["row"],
                        "point_type": n["point_type"],
                        "children": [c for c in n["children"] if (c["col"], c["row"]) in keep],
                    }
                    for n in ahead
                ],
            },
        }

    def frame(self, frame: dict[str, Any], in_fight: bool) -> dict[str, Any]:
        """The frame with this screen's map read added (the frame itself is unchanged)."""
        if self.damage:
            frame = damage_view(frame)
        public = frame["public_input"]
        self.observe(public)
        extra = self.read(public, in_fight)
        if extra is None:
            return frame
        shown = copy.copy(public)
        shown["context"] = {**public["context"], "reads": [*public["context"]["reads"], extra]}
        return {**frame, "public_input": shown}


def without_memory(frame: dict[str, Any]) -> dict[str, Any]:
    """A frame as the game sent it (for older players that never saw map memory)."""
    public = frame["public_input"]
    reads = public["context"]["reads"]
    kept = [r for r in reads if r.get("kind") not in (MAP_READ, SUMMARY_READ)]
    if len(kept) == len(reads):
        return frame
    return {
        **frame,
        "public_input": {**public, "context": {**public["context"], "reads": kept}},
    }
