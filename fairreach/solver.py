"""Finds the easiest way up a problem for one body (its "beta").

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

from .board import FOOT_QUALITY, HOLD_TYPES, Board, Hold, Problem
from .body import Body

DYNO_LIMIT = 1.12     # a jump can reach 12% past static reach
REACH_KNEE = 0.5     # moves get harder past this share of reach; fitted by `fairreach calibrate`
MATCHABLE = {"jug", "edge", "pinch"}
SOLVES = [0]          # how many times any body has been solved in this process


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
    value: float | None = None    # grade from the board's learned grade model, if it has one

    @property
    def grade(self) -> float:
        if self.value is not None:
            return self.value
        return grade(self.score, self.fit)

    @property
    def crux(self) -> Move | None:
        return max(self.moves, key=lambda m: m.cost) if self.moves else None

    def to_dict(self) -> dict:
        return {"body": self.body.to_dict(), "ok": self.ok, "score": round(self.score, 3) if self.ok else None,
                "grade": round(self.grade, 2) if self.ok else None, "reason": self.reason,
                "moves": [m.to_dict() for m in self.moves]}


def grade(score: float, fit: dict | None = None) -> float:
    """Map a path score onto a grade. Without a fit this is a 0-12 'model grade', spread so the
    reference body covers the range on the generated test walls; it is not a real V-grade.
    With a board's fit (learned from graded problems by `fairreach calibrate`) it is an estimated
    V-grade: a + b * score."""
    if not math.isfinite(score):
        return math.inf
    if fit:
        return fit["a"] + fit["b"] * score
    return max(0.0, (score - 12.0) / 2.5)


def _d(a: Hold, b: Hold) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


class Solver:
    """Solves one problem for many bodies. Everything that does not depend on the body (hold
    distances, which footholds are low enough for each move, grip costs) is computed once per
    problem and shared, so the Beta Breaker's 60+ bodies cost little more than one."""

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
        self.model = None
        if board.grade_model:
            from .grademodel import GradeModel
            self.model = GradeModel(board.grade_model)
            self._problem_term = self.model.problem_term(self)
        hidx = {h.id: i for i, h in enumerate(self.hands)}
        self._hand_of_foot = [hidx.get(fh.id, -1) for fh in self.feet]
        self._dhh = [[_d(a, b) for b in self.hands] for a in self.hands]
        self._moves: dict = {}       # (stay, to) -> body-independent facts about that move

    def _move_facts(self, s: int, t: int):
        """For hanging on hand hold s and moving to t: the grip term, and every foothold that is
        low enough, with the distances the body-dependent cost needs. Same order as self.feet."""
        key = (s, t)
        got = self._moves.get(key)
        if got is not None:
            return got
        H, af = self.hands, self.af
        stay, to = H[s], H[t]
        grip = (to.cost + 0.5 * stay.cost) * af
        low = min(stay.y, to.y)
        feet = []
        for fi, f in enumerate(self.feet):
            hf = self._hand_of_foot[fi]
            if hf == s or hf == t or f.y > low - 10:
                continue
            feet.append((f.id, _d(f, stay), _d(f, to), low - f.y, abs(to.x - f.x),
                         2 * (1 - FOOT_QUALITY[f.kind]) * af))
        got = (grip, self._dhh[s][t], feet, to.kind in MATCHABLE)
        self._moves[key] = got
        return got

    def _options(self, s: int, t: int, reach: float, span: float, cramp: float, height: float,
                 hand_span: float):
        """The three cheapest ways to make this move for one body, each with a different foothold
        (or none). Each option is (cost, kind, share of reach used, foothold id)."""
        grip, dst, feet, matchable = self._move_facts(s, t)
        if s != t and dst > hand_span:
            return ()
        if s == t and not matchable:
            return ()
        af = self.af
        opts = []
        knee = REACH_KNEE
        for fid, d_fs, d_ft, gap, dx, fq in feet:
            if d_fs > reach:
                continue
            q = d_ft / reach
            if q > DYNO_LIMIT:
                continue
            c = grip
            if q > knee:
                c += 8 * (q - knee) ** 2 / 0.09
            kind = "static"
            if q > 1:
                c += 6 + 60 * (q - 1)
                kind = "dyno"
            c += fq
            if gap < cramp:
                c += 3 * af * ((cramp - gap) / 20.0) ** 2
            if dx > 0.45 * height:
                c += 2
            opts.append((c, kind, q, fid))
        lim = 0.55 * span                       # no foot at all: campus
        if dst <= lim:
            q = dst / lim
            opts.append((grip + 6 * af + 4 * q * q, "campus", q, None))
        opts.sort(key=lambda o: o[0])
        return opts[:3]

    def _start_cost(self, body: Body, a: Hold, b: Hold):
        if _d(a, b) > body.hand_span:
            return None
        best = None
        reach, cramp = body.reach, body.cramp
        for f in self.feet:
            if f is a or f is b:
                continue
            low = min(a.y, b.y)
            if f.y > low - 10 or max(_d(f, a), _d(f, b)) > reach:
                continue
            c = (a.cost + b.cost) * 0.5 * self.af
            gap = low - f.y
            if gap < cramp:
                c += 3 * self.af * ((cramp - gap) / 20.0) ** 2
            c += 2 * (1 - FOOT_QUALITY[f.kind]) * self.af
            if best is None or c < best[0]:
                best = (c, f.id, max(_d(f, a), _d(f, b)) / reach)
        return best

    def solve(self, body: Body) -> Beta:
        SOLVES[0] += 1
        H = self.hands
        n = len(H)
        idx = {h.id: i for i, h in enumerate(H)}
        s = [idx[x] for x in self.problem.start]
        a, b = (s[0], s[-1])
        st = self._start_cost(body, H[a], H[b])
        if st is None:
            return Beta(body, False, reason="cannot get into the start position", fit=self.fit)
        args = (body.reach, body.span, body.cramp, body.height, body.hand_span)
        start = (min(a, b), max(a, b))
        fin = idx[self.problem.finish]
        first = Move("-", "floor", "+".join(self.problem.start), st[1], st[0], "start", st[2])
        dist = {start: st[0] ** 2}
        prev: dict = {start: None}
        heap = [(st[0] ** 2, start)]
        cache: dict = {}
        opts = self._options
        ids = [h.id for h in H]
        goal = None
        while heap:
            cost, (i, j) = heapq.heappop(heap)
            if cost > dist.get((i, j), math.inf):
                continue
            if i == fin or j == fin:
                goal = (i, j)
                break
            for stay, moving in ((i, j), (j, i)):
                mid = ids[moving]
                for k in range(n):
                    if k == moving:
                        continue
                    key = (stay, k)
                    o = cache.get(key)
                    if o is None:
                        o = cache[key] = opts(stay, k, *args)
                    # the hand that is moving cannot also be the foothold
                    m = None
                    for x in o:
                        if x[3] != mid:
                            m = x
                            break
                    if m is None:
                        continue
                    nxt = (stay, k) if stay < k else (k, stay)
                    nc = cost + m[0] * m[0]
                    if nc < dist.get(nxt, math.inf):
                        dist[nxt] = nc
                        kind = "match" if k == stay else m[1]
                        prev[nxt] = ((i, j), Move(ids[stay], mid, ids[k], m[3], m[0], kind, m[2]))
                        heapq.heappush(heap, (nc, nxt))
        if goal is None:
            return Beta(body, False, [first], reason="no sequence reaches the finish", fit=self.fit)
        moves = []
        cur = goal
        while prev[cur] is not None:
            cur, mv = prev[cur]
            moves.append(mv)
        moves.reverse()
        bt = Beta(body, True, [first] + moves, math.sqrt(dist[goal]), fit=self.fit)
        if self.model is not None:
            bt.value = self._problem_term + self.model.body_term(bt)
        return bt


def solve(board: Board, problem: Problem, body: Body) -> Beta:
    return Solver(board, problem).solve(body)
