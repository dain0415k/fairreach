"""Setter agents: propose hold edits that make the problem fairer without changing its grade for
the reference body. Three strategies, combined by the EnsembleSetter:

* TargetedSetter - reads the auditor's crux and only tries holds around that one move.
* SearchSetter   - tries every single edit near the problem, then extends the best ones to pairs.
* LLMSetter      - asks any OpenAI-compatible model for edits, given the audit and nearby holds.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

from ..board import Board, Problem
from ..body import Body
from ..edits import Edit, apply, check
from .auditor import Audit, audit

GRADE_KEEP = 0.3          # free drift of the reference grade before the objective starts to punish it


@dataclass
class Proposal:
    edits: list[Edit]
    reason: str
    source: str
    train_loss: float = math.inf
    ref_delta: float = 0.0
    objective: float = math.inf

    def key(self) -> tuple:
        return tuple(sorted((e.op, e.hold) for e in self.edits))

    def to_dict(self) -> dict:
        return {"edits": [e.to_dict() for e in self.edits], "reason": self.reason, "source": self.source,
                "train_loss": round(self.train_loss, 3), "ref_delta": round(self.ref_delta, 2),
                "objective": round(self.objective, 3)}


@dataclass
class Context:
    board: Board
    problem: Problem
    audit: Audit
    bodies: list[Body]
    reference: Body
    ref_grade0: float          # grade of the original problem for the reference body
    budget: int                # edits still allowed on this problem
    tried: set = field(default_factory=set)
    feedback: list[str] = field(default_factory=list)


def score(ctx: Context, prop: Proposal) -> Proposal:
    a = audit(ctx.board, apply(ctx.problem, prop.edits, ctx.board), ctx.bodies, ctx.reference)
    if not a.ref_ok:
        prop.train_loss, prop.ref_delta, prop.objective = math.inf, math.inf, math.inf
        return prop
    prop.train_loss = a.loss
    prop.ref_delta = a.ref_grade - ctx.ref_grade0
    prop.objective = a.loss + 3 * max(0.0, abs(prop.ref_delta) - GRADE_KEEP)
    return prop


def _near(board: Board, problem: Problem, radius: float) -> list[str]:
    used = [board.holds[h] for h in set(problem.hands) | set(problem.feet)]
    out = []
    for h in board.holds.values():
        if any(math.hypot(h.x - u.x, h.y - u.y) <= radius for u in used):
            out.append(h.id)
    return out


def _single_edits(board: Board, problem: Problem, ids: list[str]) -> list[Edit]:
    used = set(problem.hands) | set(problem.feet)
    edits = []
    for hid in ids:
        h = board.holds[hid]
        if hid not in used:
            if h.hand_ok:
                edits.append(Edit("add_hand", hid))
            edits.append(Edit("add_foot", hid))
        elif hid not in problem.start and hid != problem.finish:
            edits.append(Edit("remove", hid))
        if h.hand_ok and hid not in problem.start:
            e = Edit("raise_start", hid)
            if check(board, problem, [e]) is None:
                edits.append(e)
    return edits


class TargetedSetter:
    name = "targeted"

    def propose(self, ctx: Context, k: int = 3) -> list[Proposal]:
        a = ctx.audit
        w = a.worst
        if not w:
            return []
        b = ctx.board
        if w["ok"] and w["crux"]:
            c = w["crux"]
            pts = [b.holds[x] for x in (c["from"], c["to"], c["stay"]) if x in b.holds]
            if c["foot"]:
                pts.append(b.holds[c["foot"]])
        else:      # the body cannot finish: look around the reference body's hardest move
            rc = a.betas[ctx.reference.name].crux
            pts = [b.holds[x] for x in (rc.frm, rc.to, rc.hand) if x in b.holds] if rc else []
            if rc and rc.foot:
                pts.append(b.holds[rc.foot])
        if not pts:
            return []
        x0, x1 = min(p.x for p in pts) - 30, max(p.x for p in pts) + 30
        y0, y1 = min(p.y for p in pts) - 40, max(p.y for p in pts) + 10
        ids = [h.id for h in b.holds.values() if x0 <= h.x <= x1 and y0 <= h.y <= y1]
        cands = []
        for e in _single_edits(b, ctx.problem, ids):
            if a.bias == "cramp" and e.op == "add_hand":
                continue          # folding is fixed with lower feet, fewer high feet or a higher start
            if (e.op, e.hold) in ctx.tried or check(b, ctx.problem, [e]):
                continue
            why = (f"targets {w['body']}'s hardest move" + (f" {w['crux']['from']}→{w['crux']['to']}"
                   if w["ok"] and w["crux"] else ""))
            cands.append(score(ctx, Proposal([e], why, self.name)))
        cands.sort(key=lambda p: p.objective)
        return cands[:k]

    def feedback(self, accepted: bool, prop: Proposal, reasons: list[str]) -> None:
        pass


class SearchSetter:
    name = "search"

    def __init__(self, radius: float = 45.0, pair_width: int = 3):
        self.radius = radius
        self.pair_width = pair_width

    def propose(self, ctx: Context, k: int = 3) -> list[Proposal]:
        b = ctx.board
        singles = []
        for e in _single_edits(b, ctx.problem, _near(b, ctx.problem, self.radius)):
            if (e.op, e.hold) in ctx.tried or check(b, ctx.problem, [e]):
                continue
            singles.append(score(ctx, Proposal([e], "best single edit by exhaustive search", self.name)))
        singles.sort(key=lambda p: p.objective)
        out = list(singles[:k])
        if ctx.budget >= 2:
            for first in singles[: self.pair_width]:
                p1 = apply(ctx.problem, first.edits, b)
                h0 = b.holds[first.edits[0].hold]
                ids = [h for h in _near(b, p1, self.radius)
                       if math.hypot(b.holds[h].x - h0.x, b.holds[h].y - h0.y) <= 60]
                for e in _single_edits(b, p1, ids):
                    pair = first.edits + [e]
                    if check(b, ctx.problem, pair):
                        continue
                    out.append(score(ctx, Proposal(pair, "best pair of edits by search", self.name)))
        out.sort(key=lambda p: p.objective)
        seen, uniq = set(), []
        for p in out:
            if p.key() not in seen and p.key() not in ctx.tried:
                seen.add(p.key())
                uniq.append(p)
        return uniq[:k]

    def feedback(self, accepted: bool, prop: Proposal, reasons: list[str]) -> None:
        pass


class LLMSetter:
    """Asks a language model for edits. Its suggestions are only suggestions: they are scored by the
    climbers and checked by the verifier like everyone else's."""
    name = "llm"

    def __init__(self, client):
        self.client = client
        self.errors = 0

    def propose(self, ctx: Context, k: int = 2) -> list[Proposal]:
        b = ctx.board
        near = _near(b, ctx.problem, 45)
        holds = [{"id": h, "x": b.holds[h].x, "y": b.holds[h].y, "kind": b.holds[h].kind,
                  "in_problem": h in ctx.problem.hands or h in ctx.problem.feet} for h in near]
        brief = {
            "wall_angle_deg": b.angle, "problem": ctx.problem.to_dict(), "audit": ctx.audit.to_dict(),
            "nearby_holds": holds, "edits_left": ctx.budget, "rejected_before": ctx.feedback[-4:],
            "allowed_ops": ["add_hand", "add_foot", "remove", "raise_start"],
        }
        msgs = [
            {"role": "system", "content": "You are a climbing route setter. Make the problem fair for short and "
             "tall climbers while keeping its grade for the reference climber. Answer only with JSON: "
             '{"proposals":[{"edits":[{"op":"add_hand","hold":"C7"}],"reason":"..."}]}'},
            {"role": "user", "content": json.dumps(brief)},
        ]
        try:
            text = self.client.chat(msgs)
            m = re.search(r"\{.*\}", text, re.S)
            data = json.loads(m.group(0)) if m else {}
        except Exception:
            self.errors += 1
            return []
        out = []
        for item in data.get("proposals", [])[:k]:
            try:
                edits = [Edit.from_dict(e) for e in item.get("edits", [])][: ctx.budget]
            except (KeyError, TypeError):
                continue
            if not edits or check(b, ctx.problem, edits):
                continue
            reason = str(item.get("reason", ""))[:200]
            out.append(score(ctx, Proposal(edits, reason or "language model suggestion", self.name)))
        return out

    def feedback(self, accepted: bool, prop: Proposal, reasons: list[str]) -> None:
        pass


class EnsembleSetter:
    name = "ensemble"

    def __init__(self, setters):
        self.setters = setters

    def propose(self, ctx: Context, k: int = 3) -> list[Proposal]:
        pool = []
        for s in self.setters:
            pool += s.propose(ctx)
        pool.sort(key=lambda p: (p.objective, len(p.edits)))
        seen, out = set(), []
        for p in pool:
            if p.key() in seen or p.key() in ctx.tried or len(p.edits) > ctx.budget:
                continue
            seen.add(p.key())
            out.append(p)
        return out[:k]

    def feedback(self, accepted: bool, prop: Proposal, reasons: list[str]) -> None:
        for s in self.setters:
            s.feedback(accepted, prop, reasons)


def default_setter(llm_client=None) -> EnsembleSetter:
    setters = [TargetedSetter(), SearchSetter()]
    if llm_client is not None:
        setters.append(LLMSetter(llm_client))
    return EnsembleSetter(setters)


def tradeoff(ctx: Context) -> Proposal | None:
    """The single edit that would make the problem fairest if the grade were allowed to change.
    Shown to the human setter when the grade itself comes from a body-dependent move."""
    best = None
    for e in _single_edits(ctx.board, ctx.problem, _near(ctx.board, ctx.problem, 45)):
        if check(ctx.board, ctx.problem, [e]):
            continue
        p = score(ctx, Proposal([e], "fairest single edit if the grade may change", "tradeoff"))
        if math.isfinite(p.train_loss) and (best is None or p.train_loss < best.train_loss):
            best = p
    return best
