"""Verifier: accepts an edit only if it holds up on bodies the setter never saw, keeps the problem's
grade for the reference body, strands nobody, and survives the Beta Breaker."""
from __future__ import annotations

from dataclasses import dataclass

from ..board import Board, Problem
from ..body import Body
from ..edits import Edit, apply, check, problem_edits
from .auditor import audit
from .breaker import worst_body

MAX_EDITS = 3            # holds a setter may switch per problem
MIN_GAIN = 0.25          # held-out loss must drop by at least this many model grades...
MIN_REL_GAIN = 0.15      # ...and by at least 15%
MAX_REF_DRIFT = 0.6      # the reference body's grade may move this much at most


@dataclass
class Verdict:
    accepted: bool
    reasons: list[str]
    metrics: dict

    def to_dict(self) -> dict:
        return {"accepted": self.accepted, "reasons": self.reasons, "metrics": self.metrics}


class Verifier:
    def __init__(self, holdout: list[Body], train: list[Body], reference: Body):
        self.holdout = holdout
        self.train = train
        self.reference = reference

    def baseline(self, board: Board, problem: Problem) -> dict:
        h = audit(board, problem, self.holdout, self.reference)
        t = audit(board, problem, self.train, self.reference)
        return {"holdout": h, "train": t, "breaker": worst_body(board, problem, self.reference)}

    def verify(self, board: Board, original: Problem, current: Problem, edits: list[Edit],
               base: dict, ref_grade0: float) -> Verdict:
        reasons = []
        bad = check(board, current, edits)
        if bad:
            return Verdict(False, [bad], {})
        if len(problem_edits(current)) + len(edits) > MAX_EDITS:
            return Verdict(False, [f"more than {MAX_EDITS} edits on one problem"], {})
        new = apply(current, edits, board)
        h = audit(board, new, self.holdout, self.reference)
        if not h.ref_ok:
            return Verdict(False, ["the reference body can no longer climb it"], {})
        t = audit(board, new, self.train, self.reference)
        brk = worst_body(board, new, self.reference)
        h0 = base["holdout"].loss
        gain = h0 - h.loss
        drift = h.ref_grade - ref_grade0
        m = {"holdout_before": round(h0, 3), "holdout_after": round(h.loss, 3), "gain": round(gain, 3),
             "ref_grade_after": round(h.ref_grade, 2), "ref_drift": round(drift, 2),
             "breaker_before": base["breaker"], "breaker_after": brk}
        if gain < MIN_GAIN or gain < MIN_REL_GAIN * h0:
            reasons.append(f"held-out bodies improve by only {gain:.2f} grades (needs {MIN_GAIN} and "
                           f"{MIN_REL_GAIN:.0%})")
        if abs(drift) > MAX_REF_DRIFT:
            reasons.append(f"changes the reference grade by {drift:+.2f} (limit ±{MAX_REF_DRIFT})")
        before_ok = {r["body"] for r in base["holdout"].rows + base["train"].rows if r["ok"]}
        stranded = [r["body"] for r in h.rows + t.rows if not r["ok"] and r["body"] in before_ok]
        if stranded:
            reasons.append("leaves " + ", ".join(sorted(set(stranded))) + " unable to finish")
        if abs(brk["dev"]) > abs(base["breaker"]["dev"]) + 0.1:
            reasons.append(f"the Beta Breaker found a worse body: {brk['body']} at {brk['dev']:+.2f} "
                           f"(was {base['breaker']['dev']:+.2f})")
        return Verdict(not reasons, reasons, m)
