"""Calibrator agent: grounds the body and grade model on real graded problems.

It splits the MoonBoard 2016 data the way a careful experiment would:
  * train: problems that at least 20 climbers repeated (not benchmarks), a seeded sample;
  * test:  the official benchmarks, which nothing below looks at until the very end.

On the train set it searches a small grid of model settings (how far a body reaches, when a
move starts to feel long, how much hold quality matters), keeps the setting whose reference-body
path score ranks problems most like their grades, and fits a straight line from score to
V-grade. Then it scores the test set once, next to two simple baselines, and writes everything
it did to a JSON file. Every number in FairReach's real-board results comes from that file.
"""
from __future__ import annotations

import json
import math
import random
import time

from . import body as body_mod
from . import solver as solver_mod
from .moonboard import FONT_TO_V, build_board, hold_id, problem_from_record

GRID = {"reach_k": [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3], "grip_scale": [0.8, 1.0, 1.3, 1.6, 2.0],
        "reach_knee": [0.5, 0.6, 0.7]}


def ranks(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    return cov / math.sqrt(va * vb) if va and vb else 0.0


def ols(xs: list[list[float]], ys: list[float]) -> list[float]:
    """Least squares with an intercept, by the normal equations (few features, no numpy)."""
    rows = [[1.0] + x for x in xs]
    k = len(rows[0])
    a = [[sum(r[i] * r[j] for r in rows) for j in range(k)] for i in range(k)]
    b = [sum(r[i] * y for r, y in zip(rows, ys)) for i in range(k)]
    for c in range(k):                      # Gaussian elimination with partial pivoting
        p = max(range(c, k), key=lambda i: abs(a[i][c]))
        a[c], a[p], b[c], b[p] = a[p], a[c], b[p], b[c]
        for i in range(c + 1, k):
            f = a[i][c] / a[c][c]
            a[i] = [x - f * y for x, y in zip(a[i], a[c])]
            b[i] -= f * b[c]
    w = [0.0] * k
    for i in reversed(range(k)):
        w[i] = (b[i] - sum(a[i][j] * w[j] for j in range(i + 1, k))) / a[i][i]
    return w


def predict(w: list[float], x: list[float]) -> float:
    return w[0] + sum(a * b for a, b in zip(w[1:], x))


def metrics(pred: list[float], truth: list[float]) -> dict:
    err = [abs(p - t) for p, t in zip(pred, truth)]
    return {"n": len(truth), "spearman": round(spearman(pred, truth), 3),
            "mae_v": round(sum(err) / len(err), 3),
            "within_1v": round(sum(e <= 1.0 for e in err) / len(err), 3)}


def baseline_features(rec: dict, ratings: dict[str, float]) -> list[float]:
    holds = rec["start"] + rec["mid"] + rec["end"]
    mean_rating = sum(ratings.get(hold_id(*h), 5.0) for h in holds) / len(holds)
    pts = sorted(holds, key=lambda h: (h[1], h[0]))
    gap = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(pts, pts[1:])) if len(pts) > 1 else 0.0
    return [mean_rating, gap]


def _scores(recs, ratings, setting, with_grip=False):
    body_mod.REACH_K = setting["reach_k"]
    solver_mod.REACH_KNEE = setting["reach_knee"]
    board = build_board(ratings, setting["grip_scale"])
    ref = body_mod.body(170, 0)
    out = []
    for r in recs:
        p = problem_from_record(r, board)
        if p is None:
            out.append(None)
            continue
        sv = solver_mod.Solver(board, p)
        bt = sv.solve(ref)
        if not bt.ok:
            out.append(None)
        else:
            out.append((bt.score, sv.mean_grip) if with_grip else bt.score)
    return out, board


def calibrate(holds_path: str, problems_path: str, search_n: int = 800, train_n: int = 2000, seed: int = 1,
              min_repeats: int = 20, log=print) -> dict:
    t0 = time.time()
    ratings = json.load(open(holds_path))["ratings"]
    data = json.load(open(problems_path))
    pool = [r for r in data if not r["benchmark"] and r["repeats"] >= min_repeats and len(r["end"]) == 1]
    random.Random(seed).shuffle(pool)
    train = pool[:train_n]
    search = train[:search_n]
    test = [r for r in data if r["benchmark"] and len(r["end"]) == 1]
    v = lambda r: FONT_TO_V[r["grade"]]
    old = (body_mod.REACH_K, solver_mod.REACH_KNEE)
    tried = []
    try:
        for k in GRID["reach_k"]:
            for g in GRID["grip_scale"]:
                for kn in GRID["reach_knee"]:
                    s = {"reach_k": k, "grip_scale": g, "reach_knee": kn}
                    sc, _ = _scores(search, ratings, s)
                    pairs = [(x, v(r)) for x, r in zip(sc, search) if x is not None]
                    rho = spearman([a for a, _ in pairs], [b for _, b in pairs])
                    tried.append(dict(s, train_spearman=round(rho, 3), train_unclimbable=sc.count(None)))
        # rank by rank-correlation; a setting the reference cannot climb with is penalised
        best = max(tried, key=lambda t: t["train_spearman"] - 0.002 * t["train_unclimbable"])
        setting = {k: best[k] for k in GRID}
        log(f"calibrate: {len(tried)} settings tried on {len(search)} train problems; best {setting} "
            f"(train Spearman {best['train_spearman']})")
        sc_tr, _ = _scores(train, ratings, setting, with_grip=True)
        tr = [(x, v(r)) for x, r in zip(sc_tr, train) if x is not None]
        w = ols([list(x) for x, _ in tr], [y for _, y in tr])
        fit = {"a": round(w[0], 4), "b": round(w[1], 4), "c": round(w[2], 4), "unit": "V",
               "note": "estimated V-grade = a + b * path score + c * mean hand-hold grip cost; "
                       "fitted on MoonBoard 2016 problems"}
        sc_te, board = _scores(test, ratings, setting, with_grip=True)
    finally:
        body_mod.REACH_K, solver_mod.REACH_KNEE = old
    te = [(x, v(r), r) for x, r in zip(sc_te, test) if x is not None]
    truth = [y for _, y, _ in te]
    model = metrics([predict(w, list(x)) for x, _, _ in te], truth)
    score_only = ols([[x[0]] for x, _ in tr], [y for _, y in tr])
    # baselines, fitted on the same train problems
    mean_v = sum(y for _, y in tr) / len(tr)
    b1 = ols([[baseline_features(r, ratings)[0]] for r in train], [v(r) for r in train])
    b2 = ols([baseline_features(r, ratings) for r in train], [v(r) for r in train])
    base = {
        "always_the_train_mean": metrics([mean_v] * len(te), truth),
        "mean_hold_rating": metrics([predict(b1, baseline_features(r, ratings)[:1]) for _, _, r in te], truth),
        "hold_rating_plus_longest_gap": metrics([predict(b2, baseline_features(r, ratings)) for _, _, r in te], truth),
    }
    ablation = {"path_score_only": metrics([predict(score_only, [x[0]]) for x, _, _ in te], truth)}
    board.grade_fit = fit
    out = {
        "data": {"source": "MoonBoardRNN (Apache-2.0): MoonBoard 2016 hold ratings and problems",
                 "train": f"{len(train)} non-benchmark problems with >= {min_repeats} repeats (seed {seed})",
                 "test": f"{len(test)} official benchmarks, scored once after the search"},
        "grid": GRID, "tried": tried, "setting": setting, "grade_fit": fit,
        "test": dict(model, reference_cannot_climb=sc_te.count(None)),
        "baselines": base, "ablation": ablation, "seconds": round(time.time() - t0, 1),
        "board": board.to_dict(),
    }
    log(f"calibrate: line fitted on {len(tr)} train problems")
    log(f"calibrate: test on {model['n']} benchmarks: Spearman {model['spearman']}, "
        f"MAE {model['mae_v']} V, within 1 V {model['within_1v']:.0%}; "
        f"best baseline Spearman {max(b['spearman'] for b in base.values())}")
    return out
