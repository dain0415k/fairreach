"""Calibrator agent: grounds the body and grade model on real graded problems.

It splits the MoonBoard 2016 data the way a careful experiment would:
  * train: every problem that at least 5 climbers repeated, except the benchmarks;
  * test:  the official benchmarks, which nothing below looks at until the very end.

1. Body settings. On 800 popular train problems (20+ repeats) it searches a grid of settings
   (how far a body reaches, when a move starts to feel long, how much hold quality matters) and
   keeps the one whose reference-body path score ranks problems most like their grades.
2. Grade model. On all train problems it fits fairreach.grademodel: a problem part (which holds,
   start and finish; hold quality) plus a body part (what the simulated climber had to do).
3. Test. It scores the benchmarks once, next to simple baselines and ablations fitted the same
   way on the same train problems, and writes everything to a JSON file. Every number in
   FairReach's real-board results comes from that file.

The ridge penalty and grade balancing are picked on a validation split inside train. The list of
features was settled during development, with benchmark results in view; the README says so.
"""
from __future__ import annotations

import json
import math
import random
import time

from . import body as body_mod
from . import solver as solver_mod
from .moonboard import FONT_TO_V, build_board, hold_id, problem_from_record

HYPER = {"balance": [0.0, 0.25, 0.5], "lam": [1.0, 5.0, 20.0]}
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


def _setting_apply(setting):
    body_mod.REACH_K = setting["reach_k"]
    solver_mod.REACH_KNEE = setting["reach_knee"]


def _scores(recs, ratings, setting):
    _setting_apply(setting)
    board = build_board(ratings, setting["grip_scale"])
    ref = body_mod.body(170, 0)
    out = []
    for r in recs:
        p = problem_from_record(r, board)
        if p is None:
            out.append(None)
            continue
        bt = solver_mod.Solver(board, p).solve(ref)
        out.append(bt.score if bt.ok else None)
    return out


def _rows(recs, board):
    """(body + problem features, hold keys, record) for every record the reference can climb."""
    from .grademodel import body_features, problem_features, problem_holds
    ref = body_mod.body(170, 0)
    out, missed = [], 0
    for r in recs:
        p = problem_from_record(r, board)
        if p is None:
            continue
        sv = solver_mod.Solver(board, p)
        bt = sv.solve(ref)
        if not bt.ok:
            missed += 1
            continue
        out.append((body_features(bt) + problem_features(sv), problem_holds(p), r))
    return out, missed


def calibrate(holds_path: str, problems_path: str, search_n: int = 800, seed: int = 1,
              search_repeats: int = 20, train_repeats: int = 5, val_repeats: int = 50, log=print) -> dict:
    from . import grademodel as gm
    t0 = time.time()
    ratings = json.load(open(holds_path))["ratings"]
    data = json.load(open(problems_path))
    train = [r for r in data if not r["benchmark"] and r["repeats"] >= train_repeats and len(r["end"]) == 1]
    pool = [r for r in train if r["repeats"] >= search_repeats]
    random.Random(seed).shuffle(pool)
    search = pool[:search_n]
    test = [r for r in data if r["benchmark"] and len(r["end"]) == 1]
    v = lambda r: FONT_TO_V[r["grade"]]
    old = (body_mod.REACH_K, solver_mod.REACH_KNEE)
    tried = []
    try:
        for k in GRID["reach_k"]:
            for g in GRID["grip_scale"]:
                for kn in GRID["reach_knee"]:
                    s = {"reach_k": k, "grip_scale": g, "reach_knee": kn}
                    sc = _scores(search, ratings, s)
                    pairs = [(x, v(r)) for x, r in zip(sc, search) if x is not None]
                    rho = spearman([a for a, _ in pairs], [b for _, b in pairs])
                    tried.append(dict(s, train_spearman=round(rho, 3), train_unclimbable=sc.count(None)))
        best = max(tried, key=lambda t: t["train_spearman"] - 0.002 * t["train_unclimbable"])
        setting = {k: best[k] for k in GRID}
        log(f"calibrate: {len(tried)} body settings tried on {len(search)} train problems; best {setting} "
            f"(train Spearman {best['train_spearman']})")
        _setting_apply(setting)
        board = build_board(ratings, setting["grip_scale"])
        tr, tr_missed = _rows(train, board)
        te, te_missed = _rows(test, board)
    finally:
        body_mod.REACH_K, solver_mod.REACH_KNEE = old
    y_tr = [v(r) for _, _, r in tr]
    truth = [v(r) for _, _, r in te]
    nb = len(gm.BODY_FEATURES)

    def variant(dense_idx, use_holds):
        rows = [([d[i] for i in dense_idx], h if use_holds else [], y) for (d, h, _), y in zip(tr, y_tr)]
        m = gm.fit(rows, lam, balance)
        pred = [gm.predict_row(m, [d[i] for i in dense_idx], h if use_holds else []) for d, h, _ in te]
        return m, metrics(pred, truth)

    all_idx = list(range(nb + len(gm.PROBLEM_FEATURES)))
    # ridge penalty and grade balancing: chosen on a validation split inside train (the most-repeated
    # problems held out), never on the benchmarks
    fit_part = [(d, h, y) for (d, h, r), y in zip(tr, y_tr) if r["repeats"] < val_repeats]
    val_part = [(d, h, y) for (d, h, r), y in zip(tr, y_tr) if r["repeats"] >= val_repeats]
    hyper = []
    for bal in HYPER["balance"]:
        for lm in HYPER["lam"]:
            m = gm.fit(fit_part, lm, bal)
            err = sum(abs(gm.predict_row(m, d, h) - y) for d, h, y in val_part) / len(val_part)
            hyper.append({"balance": bal, "lam": lm, "val_mae_v": round(err, 4)})
    pick = min(hyper, key=lambda x: x["val_mae_v"])
    lam, balance = pick["lam"], pick["balance"]
    log(f"calibrate: picked ridge penalty {lam}, balance {balance} on {len(val_part)} validation problems")
    model, result = variant(all_idx, True)
    log(f"calibrate: grade model fitted on {len(tr)} train problems")
    ablation = {
        "holds_only_no_simulation": variant(list(range(nb, nb + len(gm.PROBLEM_FEATURES))), True)[1],
        "simulation_only_no_hold_identity": variant(all_idx, False)[1],
        "path_score_only": variant([0], False)[1],
    }
    bf = [baseline_features(r, ratings) for _, _, r in tr]
    bt_ = [baseline_features(r, ratings) for _, _, r in te]

    def base(idx):
        m = gm.fit([([f[i] for i in idx], [], y) for f, y in zip(bf, y_tr)], lam, balance)
        return metrics([gm.predict_row(m, [f[i] for i in idx], []) for f in bt_], truth)

    mean_v = sum(y_tr) / len(y_tr)
    baselines = {
        "always_the_train_mean": metrics([mean_v] * len(te), truth),
        "mean_hold_rating": base([0]),
        "hold_rating_plus_longest_gap": base([0, 1]),
    }
    # the same model on the finer Fontainebleau scale (one step = one Font grade, 6B = 0), the scale
    # used by the Board-to-Board study (same split: non-benchmarks with 5+ ascents vs benchmarks)
    font = {g: i for i, g in enumerate(FONT_TO_V)}
    f_rows = [(d, h, font[r["grade"]]) for d, h, r in tr]
    f_model = gm.fit(f_rows, lam, balance)
    f_pred = [gm.predict_row(f_model, d, h) for d, h, _ in te]
    f_truth = [font[r["grade"]] for _, _, r in te]
    f_err = [abs(a - b) for a, b in zip(f_pred, f_truth)]
    font_scale = {"n": len(te), "spearman": round(spearman(f_pred, f_truth), 3),
                  "mae_font_grades": round(sum(f_err) / len(f_err), 3),
                  "rmse_font_grades": round(math.sqrt(sum(e * e for e in f_err) / len(f_err)), 3),
                  "exact": round(sum(round(a) == b for a, b in zip(f_pred, f_truth)) / len(f_err), 3),
                  "within_1_font_grade": round(sum(abs(round(a) - b) <= 1 for a, b in zip(f_pred, f_truth)) / len(f_err), 3)}
    board.grade_model = model
    out = {
        "data": {"source": "MoonBoardRNN (Apache-2.0): MoonBoard 2016 hold ratings and problems",
                 "body_search": f"{len(search)} non-benchmark problems with >= {search_repeats} repeats (seed {seed})",
                 "train": f"{len(tr)} non-benchmark problems with >= {train_repeats} repeats "
                          f"({tr_missed} the reference cannot climb left out)",
                 "test": f"{len(test)} official benchmarks, scored once at the end"},
        "grid": GRID, "tried": tried, "setting": setting,
        "hyperparameters": {"validation": f"{len(val_part)} train problems with >= {val_repeats} repeats",
                            "tried": hyper, "picked": pick},
        "grade_model": {"kind": "ridge", "lam": lam, "balance": balance, "features": model["features"],
                        "body_weights": dict(zip(gm.BODY_FEATURES, model["w_dense"][:nb])),
                        "hold_weights": len(model["w_holds"])},
        "test": dict(result, reference_cannot_climb=te_missed),
        "test_font_scale": font_scale,
        "ablation": ablation, "baselines": baselines, "seconds": round(time.time() - t0, 1),
        "board": board.to_dict(),
    }
    log(f"calibrate: test on {result['n']} benchmarks: Spearman {result['spearman']}, "
        f"MAE {result['mae_v']} V, within 1 V {result['within_1v']:.0%}; "
        f"best baseline Spearman {max(b['spearman'] for b in baselines.values())}")
    return out
