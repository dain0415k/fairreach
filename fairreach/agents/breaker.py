"""Beta Breaker: an adversary that searches the whole range of bodies (145-200 cm, ape index -6 to +10)
for the one the problem treats worst. A fix that only helps the bodies the setter tuned on gets caught."""
from __future__ import annotations

from ..board import Board, Problem
from ..body import Body, body
from ..solver import Solver, grade
from .auditor import IMPOSSIBLE

HEIGHTS = [145 + 5 * i for i in range(12)]
APES = [-6, -2, 2, 6, 10]


def _dev(s: Solver, b: Body, ref_grade: float) -> float:
    bt = s.solve(b)
    return bt.grade - ref_grade if bt.ok else IMPOSSIBLE


def worst_body(board: Board, problem: Problem, reference: Body) -> dict:
    s = Solver(board, problem)
    ref = s.solve(reference)
    if not ref.ok:
        return {"body": None, "dev": IMPOSSIBLE, "ref_ok": False}
    rg = ref.grade
    best = None
    for h in HEIGHTS:
        for a in APES:
            d = _dev(s, body(h, a), rg)
            if best is None or abs(d) > abs(best[0]):
                best = (d, h, a)
    d, h, a = best
    for dh in (-2.5, 0, 2.5):          # refine around the worst grid point
        for da in (-2, 0, 2):
            if dh == 0 and da == 0:
                continue
            d2 = _dev(s, body(h + dh, a + da), rg)
            if abs(d2) > abs(best[0]):
                best = (d2, h + dh, a + da)
    d, h, a = best
    return {"body": body(h, a).name, "height": h, "ape": a, "dev": round(d, 2), "ref_ok": True}
