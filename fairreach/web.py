"""Bridge for the in-browser demo (docs/live). Runs inside Pyodide in one process."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import orchestrator, report
from .agents.auditor import audit
from .board import Board, Problem, generate_board, generate_problems
from .body import HOLDOUT, REFERENCE, TRAIN, body
from .solver import Solver

_BOARD: Board | None = None
_PROBLEMS: list[Problem] = []
SHOW = [150, 160, 170, 180, 190]


def init_json(n: int = 40, wall: str = "moonboard") -> str:
    """wall: "moonboard" = the MoonBoard 2016 board with real benchmark problems (packed into the
    demo by tools/build_web.py, most unfair first); "test" = the generated test wall."""
    global _BOARD, _PROBLEMS
    if wall == "moonboard":
        here = Path("real")                       # inside the demo's zip
        if not here.exists():                     # running from the repository
            here = Path(__file__).resolve().parent.parent / "docs" / "real-board"
        with open(here / "board.json", encoding="utf-8") as f:
            _BOARD = Board.from_dict(json.load(f))
        with open(here / "benchmarks.json", encoding="utf-8") as f:
            _PROBLEMS = [Problem.from_dict(d) for d in json.load(f)]
    else:
        _BOARD = generate_board(7)
        _PROBLEMS = generate_problems(_BOARD, 120, 1)
    return json.dumps({"wall": wall, "board": _BOARD.to_dict(), "problems": [p.to_dict() for p in _PROBLEMS[:n]],
                       "train": [b.to_dict() for b in TRAIN], "holdout": [b.to_dict() for b in HOLDOUT],
                       "reference": REFERENCE.to_dict(), "show": SHOW,
                       "unit": "estimated V" if (_BOARD.grade_fit or _BOARD.grade_model) else "model grade"})


def _you(height, ape):
    if height is None:
        return None
    h = max(120.0, min(215.0, float(height)))
    a = max(-20.0, min(25.0, float(ape or 0)))
    return body(h, a)


def betas_json(problem_json: str, height=None, ape=None) -> str:
    """Betas for the five shown bodies, plus the visitor's own body when height is given."""
    p = Problem.from_dict(json.loads(problem_json))
    bodies = [body(h, 0) for h in SHOW]
    you = _you(height, ape)
    try:
        a = audit(_BOARD, p, bodies, REFERENCE)
        you_bt = Solver(_BOARD, p).solve(you) if you else None
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    out = []
    for b in bodies + ([you] if you else []):
        bt = you_bt if (you and b is you) else a.betas[b.name]
        out.append({"body": b.name, "height": b.height, "you": bool(you and b is you), "ok": bt.ok,
                    "grade": round(bt.grade, 2) if bt.ok else None,
                    "moves": [[m.frm, m.to, m.kind, m.foot, round(m.reach, 2)] for m in bt.moves]})
    return json.dumps({"bodies": out, "loss": None if not a.ref_ok else round(a.loss, 2), "bias": a.bias,
                       "findings": a.findings})


def personal_json(height, ape) -> str:
    """Every loaded problem for the visitor's body versus the 170 cm reference, most unfair first."""
    you = _you(height, ape)
    rows = []
    for p in _PROBLEMS:
        s = Solver(_BOARD, p)
        ref = s.solve(REFERENCE)
        if not ref.ok:
            continue
        bt = s.solve(you)
        gap = round(bt.grade - ref.grade, 2) if bt.ok else None
        rows.append({"problem": p.name, "label": p.meta.get("grade") or p.meta.get("style", ""),
                     "ref": round(ref.grade, 2), "you": round(bt.grade, 2) if bt.ok else None, "gap": gap})
    rows.sort(key=lambda r: -(99 if r["gap"] is None else r["gap"]))
    ok = [r["gap"] for r in rows if r["gap"] is not None]
    return json.dumps({"body": you.name, "problems": len(rows),
                       "cannot_finish": sum(r["gap"] is None for r in rows),
                       "harder_by_1": sum(g >= 1 for g in ok), "easier_by_1": sum(g <= -1 for g in ok),
                       "mean_gap": round(sum(ok) / len(ok), 2) if ok else None, "rows": rows})


def _single(rec: dict, seconds: float) -> dict:
    return {"board": _BOARD.to_dict(), "summary": orchestrator.summarize([rec], seconds), "results": [rec],
            "settings": {"rounds": 3, "max_edits": 3, "train": [b.to_dict() for b in TRAIN],
                         "holdout": [b.to_dict() for b in HOLDOUT]}}


def fix_json(problem_json: str, emit) -> str:
    p = Problem.from_dict(json.loads(problem_json))
    t0 = time.time()
    rec = orchestrator.fix_problem(_BOARD, p, on_event=lambda ev: emit(json.dumps(ev, default=str)))
    res = _single(rec, time.time() - t0)
    return json.dumps({"record": rec, "report": report.render(res, examples=1)}, default=str)


def catalogue_json(n: int, emit) -> str:
    res = orchestrator.run_catalogue(_BOARD, _PROBLEMS[: int(n)], workers=1,
                                     on_event=lambda ev: emit(json.dumps(ev, default=str)))
    return json.dumps({"summary": res["summary"], "report": report.render(res)}, default=str)
