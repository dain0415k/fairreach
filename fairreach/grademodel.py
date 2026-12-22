"""Grade model: turns one body's beta into an estimated grade.

A grade has two parts here:
  * what the problem is like, whoever climbs it: which holds it uses (each hold gets a learned
    weight), its start and finish, how good its holds are and how many there are;
  * what this body has to do: its path score, its hardest move, its average move, how many moves
    it needs, the largest share of its reach it uses, and how many jumps and foot-free moves.

Only the second part changes from body to body, so the gap between two bodies on the same
problem comes entirely from the climbing simulation; the first part sets the level.

The weights are fitted by ridge regression (least squares with a small penalty) on graded
problems, with each grade weighted by 1/sqrt(its count) so the many easy problems do not drown
out the hard ones. Pure Python: the hold indicators are sparse, so the normal equations stay small.
"""
from __future__ import annotations

import math

BODY_FEATURES = ["path_score", "hardest_move", "mean_move", "moves", "max_reach_share", "jumps", "foot_free_moves"]
PROBLEM_FEATURES = ["mean_hold_grip", "hand_holds"]


def body_features(beta) -> list[float]:
    ms = beta.moves[1:]
    costs = [m.cost for m in ms] or [0.0]
    reach = [m.reach for m in ms] or [0.0]
    return [beta.score, max(costs), sum(costs) / len(costs), float(len(ms)), max(reach),
            float(sum(m.kind == "dyno" for m in ms)), float(sum(m.kind == "campus" for m in ms))]


def problem_features(solver) -> list[float]:
    return [solver.mean_grip, float(len(solver.hands))]


def problem_holds(problem) -> list[str]:
    """Sparse indicators: every hand hold, each start hold and the finish."""
    return ([f"hand:{h}" for h in dict.fromkeys(problem.hands)] + [f"start:{h}" for h in problem.start]
            + [f"finish:{problem.finish}"])


class GradeModel:
    def __init__(self, d: dict):
        self.d = d
        self.mu, self.sd = d["mu"], d["sd"]
        self.w = d["w_dense"]
        self.b0 = d["b0"]
        self.holds = d["w_holds"]

    def problem_term(self, solver) -> float:
        n = len(BODY_FEATURES)
        x = problem_features(solver)
        y = self.b0 + sum(self.w[n + i] * (x[i] - self.mu[n + i]) / self.sd[n + i] for i in range(len(x)))
        return y + sum(self.holds.get(k, 0.0) for k in problem_holds(solver.problem))

    def body_term(self, beta) -> float:
        x = body_features(beta)
        return sum(self.w[i] * (x[i] - self.mu[i]) / self.sd[i] for i in range(len(x)))


def fit(rows: list[tuple[list[float], list[str], float]], lam: float = 5.0, balance: float = 0.5) -> dict:
    """rows: (dense features = body + problem, sparse hold keys, grade). Returns a model dict."""
    nd = len(rows[0][0])
    n = len(rows)
    mu = [sum(r[0][i] for r in rows) / n for i in range(nd)]
    sd = [math.sqrt(sum((r[0][i] - mu[i]) ** 2 for r in rows) / n) or 1.0 for i in range(nd)]
    keys = sorted({k for r in rows for k in r[1]})
    kid = {k: 1 + nd + i for i, k in enumerate(keys)}
    size = 1 + nd + len(keys)
    counts: dict = {}
    for r in rows:
        counts[r[2]] = counts.get(r[2], 0) + 1
    a = [[0.0] * size for _ in range(size)]
    b = [0.0] * size
    wsum = 0.0
    for dense, sparse, y in rows:
        w = 1.0 / counts[y] ** balance
        wsum += w
        idx = [0] + list(range(1, nd + 1)) + [kid[k] for k in sparse]
        val = [1.0] + [(dense[i] - mu[i]) / sd[i] for i in range(nd)] + [1.0] * len(sparse)
        for i, xi in zip(idx, val):
            b[i] += w * xi * y
            row = a[i]
            for j, xj in zip(idx, val):
                row[j] += w * xi * xj
    for i in range(1, size):
        a[i][i] += lam * wsum / n
    for c in range(size):                          # Gaussian elimination, partial pivoting
        p = max(range(c, size), key=lambda i: abs(a[i][c]))
        a[c], a[p], b[c], b[p] = a[p], a[c], b[p], b[c]
        rc, piv = a[c], a[c][c]
        for i in range(c + 1, size):
            f = a[i][c] / piv
            if f:
                ai = a[i]
                for j in range(c, size):
                    ai[j] -= f * rc[j]
                b[i] -= f * b[c]
    x = [0.0] * size
    for i in reversed(range(size)):
        x[i] = (b[i] - sum(a[i][j] * x[j] for j in range(i + 1, size))) / a[i][i]
    return {"kind": "ridge", "unit": "V", "lam": lam, "balance": balance,
            "features": BODY_FEATURES + PROBLEM_FEATURES,
            "mu": [round(v, 6) for v in mu], "sd": [round(v, 6) for v in sd],
            "b0": round(x[0], 6), "w_dense": [round(v, 6) for v in x[1:nd + 1]],
            "w_holds": {k: round(x[kid[k]], 6) for k in keys}}


def predict_row(model: dict, dense: list[float], sparse: list[str]) -> float:
    nd = len(dense)
    y = model["b0"] + sum(model["w_dense"][i] * (dense[i] - model["mu"][i]) / model["sd"][i] for i in range(nd))
    return y + sum(model["w_holds"].get(k, 0.0) for k in sparse)
