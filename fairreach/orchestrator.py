"""The council loop.

For each problem:  Climber Squad + Auditor -> Setter proposals -> Verifier (held-out bodies,
reference grade, Beta Breaker) -> accept or reject with reasons -> next round.
For a catalogue: the same loop for every problem, in parallel worker processes, with a trace,
a checkpoint you can resume from, and a summary.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

from .agents.auditor import audit
from .agents.auditor import FAIR_LOSS
from .agents.setter import Context, default_setter, tradeoff
from .agents.verifier import MAX_REF_DRIFT
from .agents.verifier import MAX_EDITS, Verifier
from .board import Board, Problem
from .body import HOLDOUT, REFERENCE, TRAIN, Body
from .edits import apply, problem_edits
from .solver import SOLVES


def _beta_view(a, names) -> dict:
    out = {}
    for n in names:
        bt = a.betas.get(n)
        if bt is None:
            continue
        out[n] = {"ok": bt.ok, "moves": [[m.frm, m.to, m.kind, m.foot, round(m.reach, 2)] for m in bt.moves]}
    return out


def _snapshot(a_train, a_hold, breaker) -> dict:
    return {"ref_grade": round(a_train.ref_grade, 2), "train_loss": round(a_train.loss, 3),
            "holdout_loss": round(a_hold.loss, 3), "spread": round(a_train.spread, 2), "bias": a_train.bias,
            "impossible": sorted(set(a_train.impossible + a_hold.impossible)), "fair": a_train.fair and a_hold.fair,
            "breaker": breaker, "rows": a_train.rows + a_hold.rows, "findings": a_train.findings}


def fix_problem(board: Board, problem: Problem, setter=None, rounds: int = 3,
                train: list[Body] = TRAIN, holdout: list[Body] = HOLDOUT, reference: Body = REFERENCE,
                on_event=None) -> dict:
    emit = on_event or (lambda rec: None)
    t0 = time.time()
    s0 = SOLVES[0]
    setter = setter or default_setter()
    ver = Verifier(holdout, train, reference)
    show = [train[0].name, reference.name, train[-1].name] if train else [reference.name]
    base = ver.baseline(board, problem)
    a_tr = base["train"]
    rec = {"problem": problem.name, "style": problem.meta.get("style") or problem.meta.get("grade", ""), "original": problem.to_dict()}
    if not a_tr.ref_ok:
        rec.update(status="skipped", reason=a_tr.findings[0] if a_tr.findings else "reference cannot climb",
                   rounds=[], solves=SOLVES[0] - s0, seconds=round(time.time() - t0, 3))
        emit({"type": "skip", "problem": problem.name, "reason": rec["reason"]})
        return rec
    rg0 = a_tr.ref_grade
    rec["before"] = _snapshot(a_tr, base["holdout"], base["breaker"])
    rec["betas_before"] = _beta_view(a_tr, show)
    emit({"type": "audit", "problem": problem.name, "round": 0, **{k: rec["before"][k] for k in
          ("ref_grade", "train_loss", "holdout_loss", "bias", "impossible")}, "findings": a_tr.findings})
    cur = problem
    tried: set = set()
    log = []
    for r in range(1, rounds + 1):
        if a_tr.fair:
            break
        budget = MAX_EDITS - len(problem_edits(cur))
        if budget <= 0:
            break
        ctx = Context(board, cur, a_tr, train, reference, rg0, budget, tried,
                      [f"{p['edits']}: {'; '.join(p['reasons'])}" for p in log if not p["accepted"]])
        props = setter.propose(ctx)
        entry = {"round": r, "proposals": [p.to_dict() for p in props], "accepted": False, "reasons": []}
        emit({"type": "proposals", "problem": problem.name, "round": r, "proposals": entry["proposals"]})
        if not props:
            entry["reasons"] = ["no setter had a proposal"]
            log.append(entry)
            break
        for p in props:
            v = ver.verify(board, problem, cur, p.edits, base, rg0)
            emit({"type": "verdict", "problem": problem.name, "round": r, "proposal": p.to_dict(), **v.to_dict()})
            tried.add(p.key())
            for e in p.edits:
                tried.add((e.op, e.hold))
            setter.feedback(v.accepted, p, v.reasons)
            if v.accepted:
                cur = apply(cur, p.edits, board)
                entry.update(accepted=True, edits=[e.to_dict() for e in p.edits], reason=p.reason,
                             source=p.source, metrics=v.metrics, reasons=[])
                base = ver.baseline(board, cur)
                a_tr = base["train"]
                break
            entry["reasons"].append({"edits": [e.to_dict() for e in p.edits], "why": v.reasons})
        log.append(entry)
        if not entry["accepted"]:
            break
    fin = ver.baseline(board, cur) if cur is not problem else base
    rec["after"] = _snapshot(fin["train"], fin["holdout"], fin["breaker"])
    rec["betas_after"] = _beta_view(fin["train"], show)
    rec["edits"] = [e.to_dict() for e in problem_edits(cur)]
    rec["fixed"] = cur.to_dict()
    rec["rounds"] = log
    if rec["before"]["fair"]:
        rec["status"] = "fair"
    elif rec["edits"]:
        rec["status"] = "fixed" if rec["after"]["fair"] else "improved"
    else:
        rec["status"] = "unfixed"
    if rec["status"] in ("unfixed", "improved"):
        budget = MAX_EDITS - len(problem_edits(cur))
        if budget > 0:
            t = tradeoff(Context(board, cur, fin["train"], train, reference, rg0, budget))
            if t and t.train_loss < FAIR_LOSS and abs(t.ref_delta) > MAX_REF_DRIFT:
                rec["tradeoff"] = t.to_dict()
                rec["status"] = "setter-call"
    rec["solves"] = SOLVES[0] - s0
    rec["seconds"] = round(time.time() - t0, 3)
    emit({"type": "done", "problem": problem.name, "status": rec["status"], "edits": rec["edits"],
          "before": rec["before"]["holdout_loss"], "after": rec["after"]["holdout_loss"]})
    return rec


def _worker(args) -> dict:
    board_d, prob_d, rounds, use_llm = args
    client = None
    if use_llm:
        from .llm import LLMClient
        client = LLMClient.from_env()
    return fix_problem(Board.from_dict(board_d), Problem.from_dict(prob_d), default_setter(client), rounds)


def summarize(results: list[dict], seconds: float) -> dict:
    done = [r for r in results if r["status"] != "skipped"]
    flagged = [r for r in done if not r["before"]["fair"]]
    changed = [r for r in done if r.get("edits")]
    def med(xs):
        return round(statistics.median(xs), 3) if xs else None
    by_status = {}
    for r in results:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    bias = {}
    for r in flagged:
        bias[r["before"]["bias"]] = bias.get(r["before"]["bias"], 0) + 1
    # how the whole catalogue treats each body, before any fix
    per: dict[str, list] = {}
    for r in done:
        for row in r["before"]["rows"]:
            per.setdefault(row["body"], [row["height"] + row["ape"], []])[1].append(row)
    by_body = []
    for name, (span, rows) in sorted(per.items(), key=lambda kv: kv[1][0]):
        ok = [x["dev"] for x in rows if x["ok"]]
        by_body.append({"body": name, "problems": len(rows),
                        "mean_gap": round(sum(ok) / len(ok), 2) if ok else None,
                        "harder_by_1_or_more": round(sum(d >= 1 for d in ok) / len(rows), 3),
                        "cannot_finish": sum(not x["ok"] for x in rows)})
    return {
        "problems": len(results), "audited": len(done), "flagged": len(flagged), "by_status": by_status,
        "bias_of_flagged": bias, "by_body": by_body,
        "holdout_loss_flagged_before": med([r["before"]["holdout_loss"] for r in flagged]),
        "holdout_loss_flagged_after": med([r["after"]["holdout_loss"] for r in flagged]),
        "impossible_bodies_before": sum(len(r["before"]["impossible"]) for r in done),
        "impossible_bodies_after": sum(len(r["after"]["impossible"]) for r in done),
        "edits_total": sum(len(r.get("edits", [])) for r in done),
        "ref_drift_max": max([abs(r["after"]["ref_grade"] - r["before"]["ref_grade"]) for r in changed] or [0]),
        "proposals_rejected": sum(len(x["reasons"]) for r in done for x in r.get("rounds", [])
                                  if isinstance(x.get("reasons"), list)),
        "solves": sum(r.get("solves", 0) for r in results),
        "seconds": round(seconds, 1),
    }


def run_catalogue(board: Board, problems: list[Problem], rounds: int = 3, workers: int = 0,
                  out_dir: str | None = None, use_llm: bool = False, on_event=None) -> dict:
    emit = on_event or (lambda rec: None)
    t0 = time.time()
    out = Path(out_dir) if out_dir else None
    done: dict[str, dict] = {}
    ckpt = out / "checkpoint.json" if out else None
    if ckpt and ckpt.exists():
        done = {r["problem"]: r for r in json.loads(ckpt.read_text())}
        emit({"type": "resume", "done": len(done)})
    todo = [p for p in problems if p.name not in done]
    trace = (out / "trace.jsonl").open("a", encoding="utf-8") if out else None

    def finished(rec):
        done[rec["problem"]] = rec
        ev = {"type": "problem", "problem": rec["problem"], "status": rec["status"],
              "before": rec.get("before", {}).get("holdout_loss"), "after": rec.get("after", {}).get("holdout_loss"),
              "edits": rec.get("edits", []), "n": len(done), "total": len(problems)}
        emit(ev)
        if trace:
            trace.write(json.dumps(ev) + "\n")
            for x in rec.get("rounds", []):
                trace.write(json.dumps({"type": "round", "problem": rec["problem"], **x}, default=str) + "\n")
            trace.flush()
            ckpt.write_text(json.dumps(list(done.values())))

    workers = workers if workers > 0 else min(4, os.cpu_count() or 1)
    jobs = [(board.to_dict(), p.to_dict(), rounds, use_llm) for p in todo]
    if workers == 1 or len(jobs) < 2:
        for j in jobs:
            finished(_worker(j))
    else:
        from concurrent.futures import ProcessPoolExecutor   # imported lazily: not available in the browser
        with ProcessPoolExecutor(workers) as ex:
            for rec in ex.map(_worker, jobs):
                finished(rec)
    if trace:
        trace.close()
    results = [done[p.name] for p in problems if p.name in done]
    res = {"board": board.to_dict(), "summary": summarize(results, time.time() - t0), "results": results,
           "settings": {"rounds": rounds, "workers": workers, "max_edits": MAX_EDITS, "llm": use_llm,
                        "train": [b.to_dict() for b in TRAIN], "holdout": [b.to_dict() for b in HOLDOUT],
                        "reference": REFERENCE.to_dict()}}
    if out:
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    return res
