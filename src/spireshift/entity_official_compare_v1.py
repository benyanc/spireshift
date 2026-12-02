"""Pure parts of the entity real-game check: case choice, stop rule, live comparison, summary.

Kept free of PyTorch and game processes so they are unit tested on their own. See
docs/entity-official-check-v1.md. Everything here is diagnostic: nothing becomes
training data, and nothing chooses a game action (the frozen entity player does).
"""

from __future__ import annotations

from typing import Any, Protocol

from spireshift.native_compatibility_contract import difference_paths

MAX_RECORDED_DIFFERENCES = 64


def select_cases(rows: list[dict[str, Any]], rule: dict[str, Any]) -> list[dict[str, Any]]:
    """Declared, outcome-blind-to-details choice of paired cases from the headless scan.

    ``rows`` are scan results in world order, each with ``seed``, ``status``, ``fights``
    (entity_game fight records) and ``reproduced`` (the scan matched the sealed panel
    record). For each distinct Act 1 boss: the first ``boss_wins_per_boss`` worlds where
    the player beat it, then the first ``boss_losses_per_boss`` where it died to it. Then
    the ``elite_encounters`` elite fights that ended the most runs (ties by name), the
    first such world each. The total is capped at ``maximum_cases``; boss wins come first.
    """
    usable = [r for r in rows if r.get("reproduced") is True and r.get("status") != "failed"]
    wins: dict[str, list[dict[str, Any]]] = {}
    losses: dict[str, list[dict[str, Any]]] = {}
    for row in usable:
        bosses = [f for f in row["fights"] if f.get("type") == "boss"]
        if not bosses:
            continue
        first = bosses[0]
        name = "+".join(first["enemies"])
        if first.get("won") is True:
            wins.setdefault(name, []).append(row)
        elif first.get("won") is False and row["status"] == "died" and first is row["fights"][-1]:
            losses.setdefault(name, []).append(row)
    chosen: list[dict[str, Any]] = []
    for name in sorted(wins):
        for row in wins[name][: rule["boss_wins_per_boss"]]:
            chosen.append(case(row, "boss_win", name))
    for name in sorted(losses):
        for row in losses[name][: rule["boss_losses_per_boss"]]:
            chosen.append(case(row, "boss_loss", name))
    taken = {c["seed"] for c in chosen}
    ended: dict[str, list[dict[str, Any]]] = {}
    for row in usable:
        last = row["fights"][-1] if row["fights"] else None
        if row["status"] == "died" and last is not None and last.get("type") == "elite":
            ended.setdefault("+".join(last["enemies"]), []).append(row)
    deadliest = sorted(ended, key=lambda name: (-len(ended[name]), name))
    for name in deadliest[: rule["elite_encounters"]]:
        free = [r for r in ended[name] if r["seed"] not in taken]
        if free:
            chosen.append(case(free[0], "elite_loss", name))
            taken.add(free[0]["seed"])
    return chosen[: rule["maximum_cases"]]


def case(row: dict[str, Any], kind: str, encounter: str) -> dict[str, Any]:
    return {
        "key": f"{kind}-{row['seed'][-4:]}",
        "seed": row["seed"],
        "kind": kind,
        "encounter": encounter,
    }


def public_facts(public: dict[str, Any]) -> dict[str, Any]:
    """Small public summary of one decision state, for the readable timeline."""
    context = public["context"]
    persistent = context["persistent"]
    interaction = context["interaction"]
    inner = interaction.get("content", {}).get("context", {}) or {}
    player = persistent["player"]
    facts: dict[str, Any] = {
        "kind": interaction["kind"],
        "act": persistent["run"]["act"],
        "floor": persistent["run"]["floor"],
        "hp": player["hp"],
        "max_hp": player["max_hp"],
    }
    if inner.get("encounter_type") is not None:
        facts["encounter"] = inner["encounter_type"]
    if inner.get("round") is not None:
        facts["round"] = inner["round"]
    fighter = inner.get("player") or {}
    for key in ("block", "energy"):
        if key in fighter:
            facts[key] = fighter[key]
    if inner.get("enemies"):
        facts["enemies"] = [
            {"id": e.get("definition_id"), "hp": e.get("hp"), "block": e.get("block")}
            for e in inner["enemies"]
        ]
    return facts


class StopRule:
    """Where a paired headless record ends: after the Act 1 boss handoff, or at the ending.

    A win case stops at the first decision of Act 2, after the boss's death, the reward
    screen and the act transition have all been played. The stopping state itself is
    recorded and compared, but no choice is made in it.
    """

    def __init__(self) -> None:
        self.boss_won = False

    def note_fight_end(self, fight: dict[str, Any]) -> None:
        if fight.get("type") == "boss" and fight.get("won") is True:
            self.boss_won = True

    def stop(self, public: dict[str, Any]) -> bool:
        return self.boss_won and public["context"]["persistent"]["run"]["act"] >= 2


def compare_state(native: dict[str, Any], official: dict[str, Any]) -> dict[str, Any] | None:
    """Differences between two paired frames, or None when input and menu agree exactly."""
    paths = difference_paths(native["public_input"], official["public_input"])
    menus = [a["key"] for a in native["actions"]] == [a["key"] for a in official["actions"]]
    terminal = bool(native.get("terminal")) == bool(official.get("terminal"))
    if not paths and menus and terminal:
        return None
    return {"paths": paths, "menu_keys_equal": menus, "terminal_equal": terminal}


class Answer(Protocol):
    @property
    def pending(self) -> Any: ...

    def choose(self, frame: dict[str, Any]) -> dict[str, Any]: ...
    def acknowledge(self, receipt: dict[str, Any]) -> None: ...


class CheckedPolicy:
    """The frozen entity player in the official game, checked against its headless record.

    Every official input is compared with the headless input at the same position and the
    differences are recorded (the run is not stopped for a difference in what is shown).
    The entity player then chooses as usual. If its choice differs from the headless choice,
    the two games no longer play the same line, so the check stops there: comparing later
    states would only measure the different choice. Nothing is replayed by rule.
    """

    def __init__(
        self,
        answer: Answer,
        expected_frames: list[dict[str, Any]],
        expected_choices: list[int],
    ) -> None:
        if len(expected_frames) != len(expected_choices) + 1:
            raise ValueError("The headless record needs its final stopping state")
        self.answer = answer
        self.expected = expected_frames
        self.choices = expected_choices
        self.frames: list[dict[str, Any]] = []
        self.decisions = 0
        self.differences: list[dict[str, Any]] = []
        self.different_states = 0
        self.diverged: dict[str, Any] | None = None
        self.ended_early = False

    @property
    def pending(self) -> Any:
        return self.answer.pending

    def compare(self, frame: dict[str, Any]) -> None:
        index = len(self.frames)
        self.frames.append(frame)
        found = compare_state(self.expected[index], frame)
        if found is not None:
            self.different_states += 1
            if len(self.differences) < MAX_RECORDED_DIFFERENCES:
                self.differences.append(
                    {
                        "index": index,
                        "native": public_facts(self.expected[index]["public_input"]),
                        **found,
                    }
                )

    def choose(self, frame: dict[str, Any]) -> dict[str, Any]:
        if self.decisions >= len(self.choices):
            raise ValueError("More official choices than the headless record")
        self.compare(frame)
        choice = self.answer.choose(frame)
        expected = self.choices[self.decisions]
        index = choice["action_index"]
        native_key = self.expected[self.decisions]["actions"][expected]["key"]
        if index != expected or frame["actions"][index]["key"] != native_key:
            self.diverged = {
                "index": self.decisions,
                "native_action_index": expected,
                "official_action_index": index,
                "native": public_facts(self.expected[self.decisions]["public_input"]),
            }
            raise ValueError(f"The player chose differently at decision {self.decisions}")
        return choice

    def acknowledge(self, receipt: dict[str, Any]) -> None:
        self.answer.acknowledge(receipt)
        self.decisions += 1

    def observe_successor(self, frame: dict[str, Any]) -> None:
        # The official game's last state: its ending, or the state after the declared number
        # of choices. Compared like any other; an early ending shows as a difference there.
        self.ended_early = self.decisions != len(self.choices)
        self.compare(frame)


def fight_windows(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Elite and boss fights in a headless record: first and last frame index of each."""
    windows: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for index, frame in enumerate(frames):
        public = frame["public_input"]
        facts = public_facts(public)
        inside = facts["kind"] == "combat_turn"
        if inside and facts.get("encounter") in {"elite", "boss"}:
            enemies = sorted({e["id"] for e in facts.get("enemies", []) if e["id"]})
            if current is None or current["floor"] != facts["floor"]:
                current = {
                    "type": facts["encounter"],
                    "floor": facts["floor"],
                    "act": facts["act"],
                    "enemies": enemies,
                    "first": index,
                    "last": index,
                }
                windows.append(current)
            else:
                current["last"] = index
                current["enemies"] = sorted({*current["enemies"], *enemies})
        elif current is not None and facts["floor"] != current["floor"]:
            current = None
    return windows


def summarize(
    native_frames: list[dict[str, Any]],
    official_frames: list[dict[str, Any]],
    policy_differences: list[dict[str, Any]],
    diverged: dict[str, Any] | None,
) -> dict[str, Any]:
    """Readable per-case result: overall agreement, then each elite and boss fight."""
    compared = min(len(native_frames), len(official_frames))
    different = {
        i
        for i in range(compared)
        if compare_state(native_frames[i], official_frames[i]) is not None
    }
    fights = []
    for window in fight_windows(native_frames):
        span = range(window["first"], window["last"] + 1)
        reached = window["last"] < compared
        first_bad = next((i for i in span if i in different), None)
        fights.append(
            {
                **window,
                "official_reached_end": reached,
                "states": len(span),
                "different_states": sum(1 for i in span if i in different),
                "first_difference": first_bad,
                "turns": [
                    {
                        "index": i,
                        "native": public_facts(native_frames[i]["public_input"]),
                        "official": public_facts(official_frames[i]["public_input"])
                        if i < compared
                        else None,
                    }
                    for i in span
                    if native_frames[i]["public_input"]["context"]["interaction"]["kind"]
                    == "combat_turn"
                ],
            }
        )
    after = None
    boss = next((w for w in fights if w["type"] == "boss"), None)
    if boss is not None:
        tail = range(boss["last"] + 1, len(native_frames))
        after = {
            "states": len(tail),
            "official_states": max(0, compared - (boss["last"] + 1)),
            "different_states": sum(1 for i in tail if i in different),
            "kinds": [
                native_frames[i]["public_input"]["context"]["interaction"]["kind"] for i in tail
            ],
        }
    big = sorted(
        {
            i
            for i, frame in enumerate(native_frames)
            for e in public_facts(frame["public_input"]).get("enemies", [])
            if isinstance(e.get("hp"), int) and e["hp"] >= 100_000
        }
    )
    return {
        "native_states": len(native_frames),
        "official_states": len(official_frames),
        "compared_states": compared,
        "matching_states": compared - len(different),
        "first_difference": min(different) if different else None,
        "choice_diverged": diverged,
        "complete_and_equal": not different
        and diverged is None
        and len(native_frames) == len(official_frames),
        "fights": fights,
        "after_boss_death": after,
        "huge_enemy_hp_states": big,
        "recorded_differences": policy_differences,
    }
