"""Command line: generate a test wall, calibrate on real graded problems, audit a catalogue of
problems, or solve one problem for one body."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import orchestrator, report
from .board import generate_board, generate_problems, load_board, load_problems, save_json
from .body import body
from .solver import grade, solve


def _write_outputs(res: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.html").write_text(report.render(res), encoding="utf-8")
    (out / "work_order.md").write_text(report.work_order(res), encoding="utf-8")
    fixed = [r["fixed"] for r in res["results"] if r.get("edits")]
    save_json(out / "fixed_problems.json", fixed)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fairreach", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write a reproducible test wall and generated problems")
    g.add_argument("--out", default="out/wall")
    g.add_argument("--problems", type=int, default=120)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--board-seed", type=int, default=7)
    g.add_argument("--angle", type=float, default=30.0)

    c = sub.add_parser("calibrate", help="fit the model to MoonBoard 2016 grades and write a real board")
    c.add_argument("--data", default="data/moonboard2016", help="folder from tools/import_moonboard.py")
    c.add_argument("--out", default="docs/real-board")
    c.add_argument("--seed", type=int, default=1)

    v = sub.add_parser("validate", help="check reach-dependence against setters' problem names")
    v.add_argument("--data", default="data/moonboard2016")
    v.add_argument("--board", default="docs/real-board/board.json")
    v.add_argument("--out", default="docs/real-board/validation.json")

    a = sub.add_parser("audit", help="audit and fix a catalogue of problems")
    a.add_argument("--board")
    a.add_argument("--problems")
    a.add_argument("--demo", action="store_true", help="use the generated test wall and 120 problems")
    a.add_argument("--out", default="out/audit")
    a.add_argument("--rounds", type=int, default=3)
    a.add_argument("--workers", type=int, default=0)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--llm", action="store_true", help="add the LLM setter (FR_LLM_BASE_URL, FR_LLM_MODEL)")

    s = sub.add_parser("solve", help="print one body's beta for one problem")
    s.add_argument("--board")
    s.add_argument("--problems")
    s.add_argument("--name", required=True)
    s.add_argument("--height", type=float, default=170)
    s.add_argument("--ape", type=float, default=0)
    args = ap.parse_args(argv)

    if args.cmd == "generate":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        b = generate_board(args.board_seed, angle=args.angle)
        save_json(out / "board.json", b.to_dict())
        save_json(out / "problems.json", [p.to_dict() for p in generate_problems(b, args.problems, args.seed)])
        print(f"wrote {out}/board.json and {out}/problems.json")
        return 0

    if args.cmd == "calibrate":
        from .calibrate import calibrate
        from .moonboard import build_board, problem_from_record
        data = Path(args.data)
        res = calibrate(str(data / "holds.json"), str(data / "problems.json"), seed=args.seed)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        save_json(out / "calibration.json", {k: v for k, v in res.items() if k != "board"})
        save_json(out / "board.json", res["board"])
        from .board import Board
        board = Board.from_dict(res["board"])
        bench = [problem_from_record(r, board) for r in json.load(open(data / "problems.json")) if r["benchmark"]]
        save_json(out / "benchmarks.json", [p.to_dict() for p in bench if p])
        print(f"wrote {out}/calibration.json, board.json and benchmarks.json ({sum(1 for p in bench if p)} problems)")
        return 0

    if args.cmd == "validate":
        from .validate import validate
        res = validate(args.board, str(Path(args.data) / "problems.json"))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        save_json(args.out, res)
        print(json.dumps(res, indent=1))
        return 0

    if args.board:
        b = load_board(args.board)
        probs = load_problems(args.problems)
    else:
        b = generate_board(7)
        probs = generate_problems(b, 120, 1)

    if args.cmd == "solve":
        p = next((p for p in probs if p.name == args.name), None)
        if p is None:
            print(f"no problem named {args.name}", file=sys.stderr)
            return 2
        bt = solve(b, p, body(args.height, args.ape))
        if not bt.ok:
            print(f"{bt.body.name}: cannot finish ({bt.reason})")
            return 1
        unit = "estimated V" if (b.grade_fit or b.grade_model) else "model grade"
        print(f"{bt.body.name}: {unit} {bt.grade:.2f}")
        for m in bt.moves:
            print(f"  {m.frm:>8} -> {m.to:<6} {m.kind:<7} foot {m.foot or '-':<4} reach {m.reach:5.0%}  cost {m.cost:5.1f}")
        return 0

    if args.limit:
        probs = probs[: args.limit]
    if args.llm:
        from .llm import LLMClient
        if LLMClient.from_env() is None:
            print("--llm needs FR_LLM_BASE_URL and FR_LLM_MODEL", file=sys.stderr)
            return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def show(ev):
        if ev["type"] == "problem":
            print(f"[{ev['n']:>3}/{ev['total']}] {ev['problem']} {ev['status']:<11} "
                  f"held-out gap {ev['before']} -> {ev['after']}  {', '.join(e['op'] + ' ' + e['hold'] for e in ev['edits'])}")
        elif ev["type"] == "resume":
            print(f"resuming: {ev['done']} problems already done")

    res = orchestrator.run_catalogue(b, probs, rounds=args.rounds, workers=args.workers, out_dir=str(out),
                                     use_llm=args.llm, on_event=show)
    _write_outputs(res, out)
    print(json.dumps(res["summary"], indent=1))
    print(f"report: {out / 'report.html'}")
    return 0
