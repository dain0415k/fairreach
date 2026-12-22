"""Independent check: do the problems FairReach calls reach-dependent look that way to people?

Nobody records how tall the climbers who repeat a MoonBoard problem are, but setters name their
problems, and some names are about reach ("reachy", "tall", "span", "dyno", ...) or about being
short ("short", "tiny", ...). The word lists were fixed in tools/import_moonboard.py before any
result was looked at, and FairReach never sees the names.

For every problem the 170 cm reference can climb, this computes the 150 cm and 190 cm climbers'
grade gaps and compares problems with a reach word in the name against the rest at the same
V-grade, with a stratified permutation test (labels shuffled within each grade).
"""
from __future__ import annotations

import json
import random
import statistics

from .board import Board
from .body import body
from .moonboard import FONT_TO_V, problem_from_record
from .solver import Solver

IMPOSSIBLE = 6.0


def _gaps(board: Board, recs: list[dict]) -> list[dict]:
    short, ref, tall = body(150, 0), body(170, 0), body(190, 0)
    out = []
    for r in recs:
        p = problem_from_record(r, board)
        if p is None:
            continue
        s = Solver(board, p)
        b0 = s.solve(ref)
        if not b0.ok:
            continue
        g = lambda bt: (bt.grade - b0.grade) if bt.ok else IMPOSSIBLE
        out.append({"v": FONT_TO_V[r["grade"]], "short": g(s.solve(short)), "tall": g(s.solve(tall)),
                    "reach": r.get("name_reach", False), "shortname": r.get("name_short", False)})
    return out


def _test(rows, key, stat, perms, seed):
    a = [stat(r) for r in rows if r[key]]
    b = [stat(r) for r in rows if not r[key]]
    obs = statistics.mean(a) - statistics.mean(b)
    strata: dict = {}
    for r in rows:
        strata.setdefault(r["v"], []).append(r)
    rng = random.Random(seed)
    hi = lo = 0
    for _ in range(perms):
        sa = sb = 0.0
        na = nb = 0
        for rs in strata.values():
            labels = [r[key] for r in rs]
            rng.shuffle(labels)
            for r, lab in zip(rs, labels):
                if lab:
                    sa += stat(r)
                    na += 1
                else:
                    sb += stat(r)
                    nb += 1
        d = sa / na - sb / nb
        hi += d >= obs
        lo += d <= obs
    return {"problems_with_word": len(a), "other_problems": len(b), "mean_with_word": round(statistics.mean(a), 3),
            "mean_others": round(statistics.mean(b), 3), "difference": round(obs, 3),
            "p_greater": round((hi + 1) / (perms + 1), 4), "p_less": round((lo + 1) / (perms + 1), 4)}


def validate(board_path: str, problems_path: str, perms: int = 2000, seed: int = 0) -> dict:
    board = Board.from_dict(json.load(open(board_path)))
    recs = [r for r in json.load(open(problems_path)) if len(r["end"]) == 1]
    rows = _gaps(board, recs)
    gap = lambda r: r["short"] - r["tall"]          # how much harder for 150 cm than for 190 cm
    harder = lambda r: 1.0 if r["short"] >= 1.0 else 0.0
    return {
        "question": "Are problems whose names mention reach harder for short climbers (relative to tall ones) "
                    "than other problems of the same grade?",
        "problems": len(rows),
        "reach_named": {"short_minus_tall_gap_V": _test(rows, "reach", gap, perms, seed),
                        "share_1V_harder_for_150cm": _test(rows, "reach", harder, perms, seed + 1)},
        "short_named": {"short_minus_tall_gap_V": _test(rows, "shortname", gap, perms, seed + 2),
                        "share_1V_harder_for_150cm": _test(rows, "shortname", harder, perms, seed + 3)},
        "method": "stratified permutation test within V-grade, %d shuffles" % perms,
    }
