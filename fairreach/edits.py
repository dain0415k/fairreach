"""Hold edits a setter can make on a fixed board: switch a hold on for hands, on for feet, or off."""
from __future__ import annotations

from dataclasses import dataclass

from .board import Board, Problem

OPS = ("add_hand", "add_foot", "remove", "raise_start")


@dataclass(frozen=True)
class Edit:
    op: str
    hold: str

    def to_dict(self) -> dict:
        return {"op": self.op, "hold": self.hold}

    @classmethod
    def from_dict(cls, d: dict) -> "Edit":
        return cls(str(d["op"]), str(d["hold"]))

    def label(self) -> str:
        return {"add_hand": "add hold", "add_foot": "add foothold", "remove": "remove hold",
                "raise_start": "start higher on"}[self.op] + f" {self.hold}"


def check(board: Board, problem: Problem, edits: list[Edit]) -> str | None:
    """Return a reason the edits are not allowed, or None."""
    used = set(problem.hands) | set(problem.feet)
    for e in edits:
        if e.op not in OPS:
            return f"unknown edit {e.op!r}"
        if e.hold not in board.holds:
            return f"{e.hold} is not on the board"
        h = board.holds[e.hold]
        if e.op == "add_hand" and (not h.hand_ok or e.hold in problem.hands):
            return f"{e.hold} cannot be added as a hand hold"
        if e.op == "add_foot" and e.hold in used:
            return f"{e.hold} is already in the problem"
        if e.op == "raise_start":
            low = min(problem.start, key=lambda x: board.holds[x].y)
            dy = h.y - board.holds[low].y
            if not h.hand_ok or e.hold in problem.start or not 10 <= dy <= 45:
                return f"cannot start on {e.hold}"
        if e.op == "remove" and (e.hold in problem.start or e.hold == problem.finish or e.hold not in used):
            return f"{e.hold} cannot be removed"
    if len({e.hold for e in edits}) != len(edits):
        return "the same hold is edited twice"
    return None


def apply(problem: Problem, edits: list[Edit], board: Board | None = None) -> Problem:
    p = problem.copy()
    for e in edits:
        if e.op == "raise_start":
            ys = {h: (board.holds[h].y if board else 0) for h in p.start}
            low = min(p.start, key=lambda h: ys[h])
            p.start = [e.hold if h == low else h for h in p.start]
            if e.hold not in p.hands:
                p.hands.append(e.hold)
            if low not in p.feet:
                p.feet.append(low)          # the old start hold stays on as a foothold
            p.hands = [h for h in p.hands if h != low]
            continue
        if e.op == "add_hand":
            p.hands.append(e.hold)
        elif e.op == "add_foot":
            p.feet.append(e.hold)
        else:
            p.hands = [h for h in p.hands if h != e.hold]
            p.feet = [h for h in p.feet if h != e.hold]
    p.meta = dict(p.meta, edits=[e.to_dict() for e in problem_edits(problem) + edits])
    return p


def problem_edits(problem: Problem) -> list[Edit]:
    return [Edit.from_dict(d) for d in problem.meta.get("edits", [])]
