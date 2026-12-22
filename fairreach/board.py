"""Walls, holds and problems.

A board is a fixed set of holds on a wall (like a spray wall or a training board).
A problem is a subset of those holds: start holds, a finish hold, hand holds and feet.
Because every hold already exists on the wall, a fix is just "switch this hold on or off",
which a setter can apply in seconds without a drill.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field

# Grip cost of holding each type (higher = harder). A simplified model, not measured data.
HOLD_TYPES = {
    "jug": 1.0,
    "edge": 2.0,
    "pinch": 2.8,
    "crimp": 3.4,
    "sloper": 3.8,
    "chip": 9.0,     # foot chip: too small to hold with a hand
}
FOOT_QUALITY = {"jug": 1.0, "edge": 1.0, "pinch": 0.8, "crimp": 0.9, "sloper": 0.6, "chip": 0.7}


@dataclass(frozen=True)
class Hold:
    id: str
    x: float          # cm from the left edge
    y: float          # cm above the floor
    kind: str
    grip: float | None = None   # optional measured grip cost; overrides the cost of `kind`

    @property
    def hand_ok(self) -> bool:
        return self.kind != "chip"

    @property
    def cost(self) -> float:
        return HOLD_TYPES[self.kind] if self.grip is None else self.grip


@dataclass
class Board:
    name: str
    angle: float                 # degrees past vertical (0 = vertical, 40 = steep board)
    width: float
    height: float
    holds: dict[str, Hold]
    # optional fit from path score to a real grade scale, learned by `fairreach calibrate`
    grade_fit: dict | None = None
    # optional learned grade model (fairreach.grademodel), also from `fairreach calibrate`
    grade_model: dict | None = None

    def to_dict(self) -> dict:
        holds = []
        for h in self.holds.values():
            d = asdict(h)
            if d["grip"] is None:
                del d["grip"]
            holds.append(d)
        d = {"name": self.name, "angle": self.angle, "width": self.width, "height": self.height,
             "holds": holds}
        if self.grade_fit:
            d["grade_fit"] = self.grade_fit
        if self.grade_model:
            d["grade_model"] = self.grade_model
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Board":
        holds = {h["id"]: Hold(h["id"], float(h["x"]), float(h["y"]), h["kind"],
                               None if h.get("grip") is None else float(h["grip"])) for h in d["holds"]}
        for h in holds.values():
            if h.kind not in HOLD_TYPES:
                raise ValueError(f"hold {h.id}: unknown kind {h.kind!r}")
        return cls(d["name"], float(d["angle"]), float(d["width"]), float(d["height"]), holds,
                   d.get("grade_fit"), d.get("grade_model"))


@dataclass
class Problem:
    name: str
    start: list[str]             # one or two hand holds
    finish: str
    hands: list[str]             # every hold the hands may use (includes start and finish)
    feet: list[str]              # foot-only holds; any hand hold below the hands also works as a foot
    note: str = ""
    meta: dict = field(default_factory=dict)

    def copy(self) -> "Problem":
        return Problem(self.name, list(self.start), self.finish, list(self.hands), list(self.feet),
                       self.note, dict(self.meta))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Problem":
        return cls(d["name"], list(d["start"]), d["finish"], list(d["hands"]), list(d["feet"]),
                   d.get("note", ""), dict(d.get("meta", {})))

    def validate(self, board: Board) -> None:
        for hid in set(self.hands) | set(self.feet) | set(self.start) | {self.finish}:
            if hid not in board.holds:
                raise ValueError(f"{self.name}: hold {hid} is not on board {board.name}")
        if not 1 <= len(self.start) <= 2:
            raise ValueError(f"{self.name}: needs one or two start holds")
        if self.finish not in self.hands or any(s not in self.hands for s in self.start):
            raise ValueError(f"{self.name}: start and finish must be hand holds")


def generate_board(seed: int = 7, cols: int = 11, rows: int = 18, spacing: float = 20.0,
                   angle: float = 30.0) -> Board:
    """A reproducible test wall: a grid of hand holds plus a strip of foot chips near the floor."""
    rng = random.Random(seed)
    holds: dict[str, Hold] = {}
    kinds = ["jug", "edge", "edge", "pinch", "crimp", "crimp", "sloper"]
    for r in range(rows):
        for c in range(cols):
            x = 10 + c * spacing + rng.uniform(-4, 4)
            y = 30 + r * spacing + rng.uniform(-4, 4)
            k = rng.choice(kinds)
            if r == rows - 1 and rng.random() < 0.6:
                k = "jug"
            hid = f"{chr(65 + c)}{r + 1}"
            holds[hid] = Hold(hid, round(x, 1), round(y, 1), k)
    for i in range(cols * 2):
        x = 5 + i * (spacing * cols / (cols * 2)) + rng.uniform(-3, 3)
        y = 8 + (i % 2) * 9 + rng.uniform(-2, 2)
        hid = f"f{i + 1}"
        holds[hid] = Hold(hid, round(x, 1), round(y, 1), "chip")
    return Board(f"fairreach-test-wall-{seed}", angle, 10 + (cols - 1) * spacing + 10,
                 30 + (rows - 1) * spacing + 20, holds)


def _dist(a: Hold, b: Hold) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def generate_problems(board: Board, n: int, seed: int = 1) -> list[Problem]:
    """Procedurally set n problems. Each one climbs upward by moves of varied length,
    some with sit starts and long moves, so the set covers both reachy and cramped styles.
    These are generated test problems, not problems from a real gym."""
    rng = random.Random(seed)
    hand = [h for h in board.holds.values() if h.hand_ok]
    chips = [h for h in board.holds.values() if not h.hand_ok]
    top = max(h.y for h in hand)
    out: list[Problem] = []
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        style = rng.choice(["reachy", "reachy", "cramped", "mixed"])
        lo = 25 if style == "cramped" else rng.uniform(70, 130)
        starts = [h for h in hand if lo <= h.y <= lo + 30]
        if not starts:
            continue
        s1 = rng.choice(starts)
        pair = [h for h in starts if h is not s1 and 15 <= _dist(h, s1) <= 45]
        start = [s1] + ([rng.choice(pair)] if pair and rng.random() < 0.6 else [])
        cur = max(start, key=lambda h: h.y)
        chosen = list(start)
        while cur.y < top - 25:
            if style == "reachy":
                step = rng.uniform(45, 95)
            elif style == "cramped":
                step = rng.uniform(25, 55)
            else:
                step = rng.uniform(30, 80)
            cands = [h for h in hand if h not in chosen and cur.y + 10 < h.y
                     and abs(_dist(h, cur) - step) < 14 and abs(h.x - cur.x) < 70]
            if not cands:
                break
            cur = rng.choice(cands)
            chosen.append(cur)
        if cur.y < top - 25 or len(chosen) < 4:
            continue
        finish = cur
        feet = []
        if style == "cramped":
            feet = [h.id for h in rng.sample(chips, 3)]
        else:
            feet = [h.id for h in rng.sample(chips, rng.randint(2, 4))]
        name = f"P{len(out) + 1:03d}"
        out.append(Problem(name, [h.id for h in start], finish.id, [h.id for h in chosen], feet,
                           note=f"generated, style={style}", meta={"style": style}))
    return out


def save_json(path, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def load_board(path) -> Board:
    with open(path, encoding="utf-8") as f:
        return Board.from_dict(json.load(f))


def load_problems(path) -> list[Problem]:
    with open(path, encoding="utf-8") as f:
        return [Problem.from_dict(d) for d in json.load(f)]
