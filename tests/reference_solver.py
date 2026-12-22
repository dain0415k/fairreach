"""Reference solver for tests: the plain, unoptimised version of fairreach.solver (the 2026-12-16
build). tests/test_fairreach.py checks the fast solver gives the same betas.

Finds the easiest way up a problem for one body (its "beta").

State = the two holds in the hands. A move swaps one hand to a new hold. For every move the
solver picks the best foothold, then prices the move: how bad the holds are, how far the
reach is for this body (with a jump above 100% reach), whether the feet are so high the body
is folded, and whether there is no foot at all. The path that minimises the sum of squared
move costs wins, so one brutal move counts for more than several easy ones.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

from fairreach.board import FOOT_QUALITY, HOLD_TYPES, Board, Hold, Problem
from fairreach.body import Body

from fairreach.solver import DYNO_LIMIT, REACH_KNEE  # same tunables as the fast solver
MATCHABLE = {"jug", "edge", "pinch"}
SOLVES = [0]


@dataclass
class Move:
    hand: str             # the hold the other hand stays on
    frm: str
    to: str
    foot: str | None
    cost: float
    kind: str             # start | static | dyno | campus | match
    reach: float          # fraction of this body's reach used

    def to_dict(self) -> dict:
        return {"from": self.frm, "to": self.to, "foot": self.foot, "cost": round(self.cost, 2),
                "kind": self.kind, "reach": round(self.reach, 3), "stay": self.hand}


@dataclass
class Beta:
    body: Body
    ok: bool
    moves: list[Move] = field(default_factory=list)
    score: float = math.inf       # sqrt(sum of squared move costs)
    reason: str = ""
    fit: dict | None = None       # the board's calibration, if it has one

    @property
    def grade(self) -> float:
        return grade(self.score, self.fit)

    @property
    def crux(self) -> Move | None:
        return max(self.moves, key=lambda m: m.cost) if self.moves else None

    def to_dict(self) -> dict:
        return {"body": self.body.to_dict(), "ok": self.ok, "score": round(self.score, 3) if self.ok else None,
                "grade": round(self.grade, 2) if self.ok else None, "reason": self.reason,
                "moves": [m.to_dict() for m in self.moves]}


def _d(a: Hold, b: Hold) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


class Solver:
    def __init__(self, board: Board, problem: Problem):
        problem.validate(board)
        self.board = board
        self.problem = problem
        self.hands = [board.holds[h] for h in dict.fromkeys(problem.hands)]
        feet = dict.fromkeys(problem.feet + problem.hands)
        self.feet = [board.holds[h] for h in feet]
        self.af = 1 + board.angle / 40.0
        # mean grip cost of the hand holds: the body-independent part of a calibrated grade
        self.mean_grip = sum(h.cost for h in self.hands) / len(self.hands)
        f = board.grade_fit
        self.fit = None if not f else {"a": f["a"] + f.get("c", 0.0) * self.mean_grip, "b": f["b"]}

    def _fold(self, body: Body, gap: float) -> float:
        # feet too close to the hands: long limbs fold up, and it gets worse fast
        if gap >= body.cramp:
            return 0.0
        return 3 * self.af * ((body.cramp - gap) / 20.0) ** 2

    # cost of hanging on `stay` and reaching to `to` with foot f, or None if impossible
    def _move_cost(self, body: Body, stay: Hold, to: Hold, f: Hold | None):
        if f is None:
            d = _d(stay, to)
            if d > 0.55 * body.span:
                return None
            q = d / (0.55 * body.span)
            c = (to.cost + 0.5 * stay.cost) * self.af + 6 * self.af + 4 * q * q
            return c, "campus", q
        low = min(stay.y, to.y)
        if f.y > low - 10 or _d(f, stay) > body.reach:
            return None
        q = _d(f, to) / body.reach
        if q > DYNO_LIMIT:
            return None
        c = (to.cost + 0.5 * stay.cost) * self.af
        c += 8 * max(0.0, q - REACH_KNEE) ** 2 / 0.09
        kind = "static"
        if q > 1:
            c += 6 + 60 * (q - 1)
            kind = "dyno"
        c += 2 * (1 - FOOT_QUALITY[f.kind]) * self.af
        c += self._fold(body, low - f.y)
        if abs(to.x - f.x) > 0.45 * body.height:
            c += 2
        return c, kind, q

    def _options(self, body: Body, stay: Hold, to: Hold):
        """The three cheapest ways to make this move, each with a different foothold (or none)."""
        if to is not stay and _d(stay, to) > body.hand_span:
            return []
        if to is stay and to.kind not in MATCHABLE:
            return []
        opts = []
        for f in self.feet + [None]:
            if f is to or f is stay:
                continue
            r = self._move_cost(body, stay, to, f)
            if r:
                opts.append((r[0], r[1], r[2], f.id if f else None))
        opts.sort(key=lambda o: o[0])
        return opts[:3]

    def _start_cost(self, body: Body, a: Hold, b: Hold):
        if _d(a, b) > body.hand_span:
            return None
        best = None
        for f in self.feet:
            if f is a or f is b:
                continue
            low = min(a.y, b.y)
            if f.y > low - 10 or max(_d(f, a), _d(f, b)) > body.reach:
                continue
            c = (a.cost + b.cost) * 0.5 * self.af
            c += self._fold(body, low - f.y)
            c += 2 * (1 - FOOT_QUALITY[f.kind]) * self.af
            if best is None or c < best[0]:
                best = (c, f.id, max(_d(f, a), _d(f, b)) / body.reach)
        return best

    def solve(self, body: Body) -> Beta:
        SOLVES[0] += 1
        H = self.hands
        idx = {h.id: i for i, h in enumerate(H)}
        s = [idx[x] for x in self.problem.start]
        a, b = (s[0], s[-1])
        st = self._start_cost(body, H[a], H[b])
        if st is None:
            return Beta(body, False, reason="cannot get into the start position", fit=self.fit)
        start = (min(a, b), max(a, b))
        fin = idx[self.problem.finish]
        first = Move("-", "floor", "+".join(self.problem.start), st[1], st[0], "start", st[2])
        dist = {start: st[0] ** 2}
        prev: dict = {start: None}
        heap = [(st[0] ** 2, start)]
        cache: dict = {}
        goal = None
        while heap:
            cost, (i, j) = heapq.heappop(heap)
            if cost > dist.get((i, j), math.inf):
                continue
            if i == fin or j == fin:
                goal = (i, j)
                break
            for stay, moving in ((i, j), (j, i)):
                for k in range(len(H)):
                    if k == moving:
                        continue
                    key = (stay, k)
                    if key not in cache:
                        cache[key] = self._options(body, H[stay], H[k])
                    # the hand that is moving cannot also be the foothold
                    m = next((o for o in cache[key] if o[3] != H[moving].id), None)
                    if m is None:
                        continue
                    nxt = (min(stay, k), max(stay, k))
                    nc = cost + m[0] ** 2
                    if nc < dist.get(nxt, math.inf):
                        dist[nxt] = nc
                        kind = "match" if k == stay else m[1]
                        prev[nxt] = ((i, j), Move(H[stay].id, H[moving].id, H[k].id, m[3], m[0], kind, m[2]))
                        heapq.heappush(heap, (nc, nxt))
        if goal is None:
            return Beta(body, False, [first], reason="no sequence reaches the finish", fit=self.fit)
        moves = []
        cur = goal
        while prev[cur] is not None:
            cur, mv = prev[cur]
            moves.append(mv)
        moves.reverse()
        return Beta(body, True, [first] + moves, math.sqrt(dist[goal]), fit=self.fit)


def solve(board: Board, problem: Problem, body: Body) -> Beta:
    return Solver(board, problem).solve(body)
