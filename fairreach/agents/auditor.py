"""Auditor: compares every body's beta with the reference body's and names the move that makes
the problem unfair, and for whom."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..board import Board, Problem
from ..body import Body
from ..solver import Beta, grade
from .climbers import climb

IMPOSSIBLE = 6.0       # a body that cannot finish counts as 6 grades off
FAIR_LOSS = 1.0        # average gap (in model grades) we call fair
BIAS_MIN = 0.75


@dataclass
class Audit:
    problem: str
    ref_ok: bool
    ref_grade: float
    rows: list[dict]
    loss: float
    spread: float
    bias: str
    worst: dict | None
    findings: list[str] = field(default_factory=list)
    betas: dict[str, Beta] = field(default_factory=dict)

    @property
    def impossible(self) -> list[str]:
        return [r["body"] for r in self.rows if not r["ok"]]

    @property
    def fair(self) -> bool:
        return self.ref_ok and self.loss < FAIR_LOSS and not self.impossible

    def to_dict(self) -> dict:
        return {"problem": self.problem, "ref_ok": self.ref_ok, "ref_grade": round(self.ref_grade, 2),
                "loss": round(self.loss, 3), "spread": round(self.spread, 2), "bias": self.bias,
                "impossible": self.impossible, "fair": self.fair, "rows": self.rows, "worst": self.worst,
                "findings": self.findings}


def deviation(beta: Beta, ref_grade: float) -> float:
    return beta.grade - ref_grade if beta.ok else IMPOSSIBLE


def audit(board: Board, problem: Problem, bodies: list[Body], reference: Body) -> Audit:
    all_bodies = bodies if any(b.name == reference.name for b in bodies) else [reference] + bodies
    betas = climb(board, problem, all_bodies)
    ref = betas[reference.name]
    if not ref.ok:
        return Audit(problem.name, False, float("inf"), [], float("inf"), float("inf"), "reference-cannot-climb",
                     None, [f"The reference body ({reference.name}) cannot climb it: {ref.reason}."], betas)
    rg = ref.grade
    rows = []
    for b in bodies:
        if b.name == reference.name:
            continue
        bt = betas[b.name]
        crux = bt.crux
        rows.append({"body": b.name, "height": b.height, "ape": b.ape, "ok": bt.ok,
                     "grade": round(bt.grade, 2) if bt.ok else None,
                     "dev": round(deviation(bt, rg), 2),
                     "crux": crux.to_dict() if crux and bt.ok else None, "reason": bt.reason})
    devs = [abs(r["dev"]) for r in rows]
    loss = sum(devs) / len(devs) if devs else 0.0
    grades = [r["grade"] for r in rows if r["ok"]] + [rg]
    spread = (max(grades) - min(grades)) if grades else 0.0
    short = [r["dev"] for r in rows if r["height"] + r["ape"] < reference.span]
    tall = [r["dev"] for r in rows if r["height"] + r["ape"] > reference.span]
    s_dev = sum(short) / len(short) if short else 0.0
    t_dev = sum(tall) / len(tall) if tall else 0.0
    if s_dev >= BIAS_MIN and t_dev >= BIAS_MIN:
        bias = "both"
    elif s_dev >= BIAS_MIN and s_dev >= t_dev:
        bias = "reach"           # shorter reach makes it harder
    elif t_dev >= BIAS_MIN:
        bias = "cramp"           # taller bodies get folded up
    elif loss >= FAIR_LOSS:
        bias = "uneven"          # some bodies are off, but not one side consistently
    else:
        bias = "fair"
    worst = max(rows, key=lambda r: r["dev"]) if rows else None
    findings = []
    rc = ref.crux
    if worst and worst["dev"] >= BIAS_MIN:
        if not worst["ok"]:
            findings.append(f"{worst['body']} cannot finish ({worst['reason']}); the reference body grades it "
                            f"{rg:.1f}.")
        else:
            c = worst["crux"]
            findings.append(f"{worst['body']} grades it {worst['grade']:.1f} vs {rg:.1f} for the reference. "
                            f"Hardest move {c['from']}→{c['to']} is a {c['kind']} at {c['reach']:.0%} of reach.")
        if rc:
            findings.append(f"The reference body's hardest move is {rc.frm}→{rc.to} ({rc.kind}, "
                            f"{rc.reach:.0%} of reach).")
    return Audit(problem.name, True, rg, rows, loss, spread, bias, worst, findings, betas)
