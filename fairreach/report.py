"""Self-contained HTML report and a plain-text work order for setters (no external assets)."""
from __future__ import annotations

import html
import statistics

CSS = """
.fr{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666;
--border:#e2e2de;--s1:#257de0;--s2:#f47230;--good:#0a7d22;--warn:#b25d00;--hold:#c9c9c4;
font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--surface-1);color:var(--text-primary);margin:0}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .fr{color-scheme:dark;
--surface-1:#191919;--surface-2:#222;--text-primary:#efefef;--text-secondary:#9c9c9c;--border:#333;
--s1:#338ced;--s2:#e76624;--good:#3cc25a;--warn:#e0a040;--hold:#4a4a46}}
.fr main{max-width:1000px;margin:0 auto;padding:28px 20px 60px}
.fr h1{font-size:26px;margin:0 0 4px}.fr h2{font-size:19px;margin:36px 0 8px;padding-top:12px;border-top:1px solid var(--border)}
.fr h3{font-size:16px;margin:22px 0 6px}
.fr .sub{color:var(--text-secondary);margin:0 0 18px}
.fr .tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.fr .tile{background:var(--surface-2);border-radius:10px;padding:12px 14px}
.fr .tile b{display:block;font-size:24px}.fr .tile span{color:var(--text-secondary);font-size:13px}
.fr table{border-collapse:collapse;width:100%;font-size:13.5px;margin:8px 0}
.fr th,.fr td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--border);vertical-align:top}
.fr th{color:var(--text-secondary);font-weight:600}.fr td.n{text-align:right;font-variant-numeric:tabular-nums}
.fr .ok{color:var(--good);font-weight:600}.fr .warn{color:var(--warn);font-weight:600}.fr .no{color:var(--text-secondary)}
.fr svg text{fill:var(--text-secondary);font-size:11px}.fr svg .lab{fill:var(--text-primary);font-size:12px}
.fr .grid line{stroke:var(--border)}.fr .legend{display:flex;flex-wrap:wrap;gap:16px;font-size:13px;color:var(--text-secondary)}
.fr .sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.fr details{margin:4px 0}.fr summary{cursor:pointer;color:var(--text-secondary)}.fr code{font-size:12.5px}
.fr .note{color:var(--text-secondary);font-size:13px}
.fr .pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}.fr .card{background:var(--surface-2);border-radius:10px;padding:10px 12px}
.fr .hold{fill:var(--hold)}.fr .ph{fill:none;stroke:var(--text-primary);stroke-width:1.6}
.fr .ft{fill:none;stroke:var(--text-secondary);stroke-width:1.2;stroke-dasharray:2 2}
.fr .add{fill:var(--s1)}.fr .rm{stroke:var(--s2);stroke-width:2}
"""

STATUS_TEXT = {
    "fair": "already fair", "fixed": "fixed and verified", "improved": "fairer, not fully fair",
    "setter-call": "needs a setter's call", "unfixed": "no verified fix", "skipped": "reference cannot climb",
}


def _e(x) -> str:
    return html.escape(str(x))


def _f(x, nd=2) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _edits_text(edits) -> str:
    names = {"add_hand": "add hold", "add_foot": "add foothold", "remove": "remove", "raise_start": "start on"}
    return ", ".join(f"{names.get(e['op'], e['op'])} {e['hold']}" for e in edits) or "none"


def _dev_chart(results, width=900, height=260):
    """Median grade gap per body (vs the 170 cm reference) across flagged problems, before and after."""
    flagged = [r for r in results if r["status"] not in ("skipped", "fair")]
    if not flagged:
        return "<p class='note'>No problem was flagged.</p>"
    keys = {}
    for r in flagged:
        for row in r["before"]["rows"]:
            keys[row["body"]] = (row["height"] + row["ape"], row["body"])
    order = sorted(keys.values())
    def med(side, name):
        xs = [row["dev"] for r in flagged for row in r[side]["rows"] if row["body"] == name]
        return statistics.median(xs) if xs else 0.0
    before = [med("before", n) for _, n in order]
    after = [med("after", n) for _, n in order]
    lo = min(min(before), min(after), -1.0)
    hi = max(max(before), max(after), 1.0)
    lo, hi = float(int(lo) - 1), float(int(hi) + 1)
    l, r, t, b = 44, 20, 12, 64
    pw, ph = width - l - r, height - t - b
    x = lambda i: l + pw * (i + 0.5) / len(order)
    y = lambda v: t + ph * (hi - v) / (hi - lo)
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="grade gap by body">', '<g class="grid">']
    v = lo
    while v <= hi + 1e-9:
        out.append(f'<line x1="{l}" x2="{l + pw}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text x="{l - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:+.0f}</text>')
        v += 1
    out.append("</g>")
    out.append(f'<line x1="{l}" x2="{l + pw}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="var(--text-secondary)" stroke-width="1"/>')
    for i, (_, name) in enumerate(order):
        out.append(f'<text x="{x(i):.1f}" y="{height - 44}" text-anchor="end" transform="rotate(-35 {x(i):.1f} {height - 44})">{_e(name)}</text>')
    for vals, var, tag in ((before, "--s2", "before"), (after, "--s1", "after")):
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="var({var})" stroke-width="2"/>')
        for i, v in enumerate(vals):
            out.append(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4" fill="var({var})" stroke="var(--surface-1)" '
                       f'stroke-width="2"><title>{_e(order[i][1])} {tag}: {v:+.2f} grades</title></circle>')
    out.append("</svg>")
    return "".join(out)


def board_svg(board: dict, problem: dict, betas: dict | None = None, added=(), removed=(), width=230) -> str:
    holds = {h["id"]: h for h in board["holds"]}
    W, H = board["width"], board["height"]
    s = width / W
    hh = H * s
    X = lambda v: v * s
    Y = lambda v: hh - v * s
    out = [f'<svg viewBox="0 0 {width:.0f} {hh:.0f}" width="100%" role="img" aria-label="board">',
           f'<rect x="0" y="0" width="{width:.0f}" height="{hh:.0f}" fill="var(--surface-1)" rx="6"/>']
    for h in holds.values():
        out.append(f'<circle class="hold" cx="{X(h["x"]):.1f}" cy="{Y(h["y"]):.1f}" r="{1.6 if h["kind"] == "chip" else 2.4}"/>')
    colors = ["--s2", "--s1"]
    for i, (name, bt) in enumerate((betas or {}).items()):
        if not bt["ok"]:
            continue
        pts = []
        for frm, to, kind, foot, reach in bt["moves"]:
            for hid in to.split("+"):
                if hid in holds:
                    pts.append(f"{X(holds[hid]['x']):.1f},{Y(holds[hid]['y']):.1f}")
        out.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="var({colors[i % 2]})" stroke-width="2" '
                   f'stroke-opacity=".85"><title>{_e(name)}</title></polyline>')
    for hid in problem["feet"]:
        h = holds[hid]
        out.append(f'<circle class="ft" cx="{X(h["x"]):.1f}" cy="{Y(h["y"]):.1f}" r="5"/>')
    for hid in problem["hands"]:
        h = holds[hid]
        r = 7.5 if hid == problem["finish"] else 6
        out.append(f'<circle class="ph" cx="{X(h["x"]):.1f}" cy="{Y(h["y"]):.1f}" r="{r}"><title>{_e(hid)} {_e(h["kind"])}</title></circle>')
        if hid in problem["start"] or hid == problem["finish"]:
            out.append(f'<text class="lab" x="{X(h["x"]) + 9:.1f}" y="{Y(h["y"]) + 4:.1f}">{"S" if hid in problem["start"] else "F"}</text>')
    for hid in added:
        h = holds[hid]
        out.append(f'<circle class="add" cx="{X(h["x"]):.1f}" cy="{Y(h["y"]):.1f}" r="4.5"><title>added {_e(hid)}</title></circle>')
    for hid in removed:
        h = holds[hid]
        cx, cy = X(h["x"]), Y(h["y"])
        out.append(f'<path class="rm" d="M{cx - 5:.1f},{cy - 5:.1f}L{cx + 5:.1f},{cy + 5:.1f}M{cx - 5:.1f},{cy + 5:.1f}L{cx + 5:.1f},{cy - 5:.1f}"/>')
    out.append("</svg>")
    return "".join(out)


def _rows_table(r) -> str:
    after = {x["body"]: x for x in r["after"]["rows"]}
    out = ["<table><tr><th>body</th><th class='n'>grade before</th><th class='n'>after</th><th class='n'>gap before</th><th class='n'>after</th></tr>"]
    out.append(f"<tr><td>170cm +0 (reference)</td><td class='n'>{_f(r['before']['ref_grade'])}</td>"
               f"<td class='n'>{_f(r['after']['ref_grade'])}</td><td class='n'>0</td><td class='n'>0</td></tr>")
    for row in sorted(r["before"]["rows"], key=lambda x: (x["height"] + x["ape"])):
        a = after.get(row["body"], {})
        g0 = _f(row["grade"]) if row["ok"] else "<span class='warn'>can't finish</span>"
        g1 = _f(a.get("grade")) if a.get("ok") else "<span class='warn'>can't finish</span>"
        out.append(f"<tr><td>{_e(row['body'])}</td><td class='n'>{g0}</td><td class='n'>{g1}</td>"
                   f"<td class='n'>{row['dev']:+.2f}</td><td class='n'>{a.get('dev', 0):+.2f}</td></tr>")
    out.append("</table>")
    return "".join(out)


def _example(board, r) -> str:
    edits = r.get("edits", [])
    added = [e["hold"] for e in edits if e["op"] in ("add_hand", "add_foot", "raise_start")]
    removed = [e["hold"] for e in edits if e["op"] == "remove"]
    title = f"{r['problem']} · {r['style']} · {STATUS_TEXT[r['status']]}"
    lines = [f"<h3>{_e(title)}</h3>"]
    for f in r["before"]["findings"]:
        lines.append(f"<p class='note'>{_e(f)}</p>")
    lines.append("<div class='pair'>")
    lines.append(f"<div class='card'><b>Before</b> · held-out gap {_f(r['before']['holdout_loss'])}"
                 f"{board_svg(board, r['original'], r.get('betas_before'))}</div>")
    lines.append(f"<div class='card'><b>After</b> · held-out gap {_f(r['after']['holdout_loss'])}"
                 f"{board_svg(board, r['fixed'], r.get('betas_after'), added, removed)}</div>")
    lines.append("</div>")
    lines.append(f"<p><b>Edits:</b> {_e(_edits_text(edits))}</p>")
    b0, b1 = r["before"].get("breaker") or {}, r["after"].get("breaker") or {}
    if b0.get("body"):
        lines.append(f"<p class='note'>Beta Breaker, worst body out of 60+ shapes: {_e(b0['body'])} at "
                     f"{b0['dev']:+.2f} grades before, {_e(b1.get('body', 'n/a'))} at {b1.get('dev', 0):+.2f} after "
                     f"(+6 means that body cannot finish).</p>")
    if r.get("tradeoff"):
        t = r["tradeoff"]
        lines.append(f"<p class='warn'>Setter's call: {_e(_edits_text(t['edits']))} would make it fair "
                     f"(gap {_f(t['train_loss'])}) but changes the reference grade by {t['ref_delta']:+.2f}. "
                     f"The grade itself comes from a move that depends on body size.</p>")
    lines.append(_rows_table(r))
    return "".join(lines)


def _by_body(s) -> str:
    rows = s.get("by_body") or []
    if not rows:
        return ""
    out = ["<table><tr><th>body</th><th class='n'>average gap vs reference</th>"
           "<th class='n'>problems at least 1 grade harder</th><th class='n'>cannot finish</th></tr>"]
    for r in rows:
        g = r["mean_gap"]
        cls = "warn" if g is not None and g >= 0.5 else ""
        out.append(f"<tr><td>{_e(r['body'])}</td><td class='n {cls}'>{'' if g is None else f'{g:+.2f}'}</td>"
                   f"<td class='n'>{r['harder_by_1_or_more']:.0%}</td><td class='n'>{r['cannot_finish']}</td></tr>")
    out.append("</table>")
    return "".join(out)


def render(res: dict, examples: int = 6) -> str:
    s = res["summary"]
    results = res["results"]
    board = res["board"]
    real = bool(board.get("grade_fit") or board.get("grade_model"))
    unit = "estimated V-grades" if real else "model grades"
    st = s["by_status"]
    flagged = s["flagged"] or 1
    tiles = [
        (f"{s['audited']}", "problems audited"),
        (f"{s['flagged']}", f"flagged as unfair ({s['flagged'] / max(1, s['audited']):.0%})"),
        (f"{st.get('fixed', 0)}", "fixed and verified on unseen bodies"),
        (f"{st.get('setter-call', 0)}", "need a setter's call (grade comes from the unfair move)"),
        (f"{_f(s['holdout_loss_flagged_before'])} → {_f(s['holdout_loss_flagged_after'])}",
         f"median gap on unseen bodies, flagged problems ({unit})"),
        (f"{s['impossible_bodies_before']} → {s['impossible_bodies_after']}", "body/problem pairs that could not finish"),
        (f"{s['edits_total']}", "hold switches proposed"),
        (f"{s['solves']:,}", f"climber solves in {s['seconds']} s"),
    ]
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>FairReach report</title><style>{CSS}</style></head><body class='fr'><main>",
             "<h1>FairReach audit</h1>",
             f"<p class='sub'>Board <code>{_e(board['name'])}</code>, {board['angle']:g}° wall, "
             f"{len(results)} problems. Every number below comes from this run.</p>",
             "<div class='tiles'>" + "".join(f"<div class='tile'><b>{_e(a)}</b><span>{_e(b)}</span></div>" for a, b in tiles) + "</div>",
             "<h2>Who the whole catalogue favours</h2>",
             f"<p class='note'>Before any fix: each body's average grade gap from the 170 cm reference ({unit}) "
             "over every audited problem. Above zero means harder for that body.</p>",
             _by_body(s),
             "<h2>Who the flagged problems are unfair to</h2>",
             "<p class='note'>Median grade gap for each body versus the 170 cm reference climber, across flagged problems. "
             "Above zero means harder for that body.</p>",
             "<div class='legend'><span><i class='sw' style='background:var(--s2)'></i>before</span>"
             "<span><i class='sw' style='background:var(--s1)'></i>after verified fixes</span></div>",
             _dev_chart(results)]
    picks = [r for r in results if r["status"] == "fixed"]
    picks.sort(key=lambda r: r["before"]["holdout_loss"] - r["after"]["holdout_loss"], reverse=True)
    calls = [r for r in results if r["status"] == "setter-call"]
    shown = picks[: max(1, examples - 2)] + calls[:2]
    parts.append("<h2>Examples</h2><div class='legend'><span><i class='sw' style='background:var(--s2)'></i>150 cm beta</span>"
                 "<span><i class='sw' style='background:var(--s1)'></i>190 cm beta</span>"
                 "<span>○ problem hold · dashed ○ foothold · ● added · ✕ removed</span></div>")
    for r in shown:
        parts.append(_example(board, r))
    parts.append("<h2>All problems</h2><table><tr><th>problem</th><th>style / grade</th><th>bias</th><th>result</th>"
                 "<th class='n'>gap before</th><th class='n'>after</th><th class='n'>ref grade</th><th>edits</th></tr>")
    for r in results:
        if r["status"] == "skipped":
            parts.append(f"<tr><td>{_e(r['problem'])}</td><td>{_e(r['style'])}</td><td></td><td class='no'>{_e(STATUS_TEXT['skipped'])}</td>"
                         "<td></td><td></td><td></td><td></td></tr>")
            continue
        cls = {"fixed": "ok", "setter-call": "warn"}.get(r["status"], "")
        parts.append(f"<tr><td>{_e(r['problem'])}</td><td>{_e(r['style'])}</td><td>{_e(r['before']['bias'])}</td>"
                     f"<td class='{cls}'>{_e(STATUS_TEXT[r['status']])}</td><td class='n'>{_f(r['before']['holdout_loss'])}</td>"
                     f"<td class='n'>{_f(r['after']['holdout_loss'])}</td>"
                     f"<td class='n'>{_f(r['before']['ref_grade'])} → {_f(r['after']['ref_grade'])}</td>"
                     f"<td>{_e(_edits_text(r.get('edits', [])))}</td></tr>")
    parts.append("</table>")
    rej = [(r["problem"], x) for r in results for rd in r.get("rounds", []) for x in rd.get("reasons", []) if isinstance(x, dict)]
    parts.append(f"<h2>Rejected proposals ({len(rej)})</h2><details><summary>Show what the verifier turned down and why</summary><table>"
                 "<tr><th>problem</th><th>proposal</th><th>why</th></tr>")
    for name, x in rej:
        parts.append(f"<tr><td>{_e(name)}</td><td>{_e(_edits_text(x['edits']))}</td><td>{_e('; '.join(x['why']))}</td></tr>")
    parts.append("</table></details>")
    cfg = res.get("settings", {})
    origin = "Problems are real benchmarks from the MoonBoard 2016 data; hold positions are an approximate 20 cm grid."
    if real and board.get("grade_model"):
        grade_note = ("<li>Grades are estimated V-grades from a model fitted on graded problems on this board. It has a "
                      "problem part (which holds, start and finish) and a body part (what that body's simulated climb "
                      "needed: path score, hardest move, reach used, jumps). Only the body part differs between bodies, so "
                      "every gap below comes from the climbing simulation.</li>")
    elif real:
        fit = board["grade_fit"]
        grade_note = (f"<li>Grades are estimated V-grades: a line fitted from FairReach's path score to the grades climbers "
                      f"gave real problems on this board ({_e(fit.get('note', ''))}). Gaps between bodies use the same line, "
                      "which assumes a body's harder path costs grades the way a harder problem does.</li>")
    else:
        grade_note = ("<li>Grades are FairReach model grades from a simplified body model, not V-grades. "
                      "They compare bodies on the same wall.</li>")
        origin = "Problems on the demo wall are procedurally generated test problems."
    parts.append("<h2>How to read this</h2><ul class='note'>" + grade_note +
                 "<li>Gap = average absolute grade difference from the reference body; a body that cannot finish counts as 6.</li>"
                 f"<li>The setter tunes on {len(cfg.get('train', []))} bodies; the verifier checks on {len(cfg.get('holdout', []))} others it never saw, "
                 "requires the reference grade to stay within ±0.6, strands nobody, and runs the Beta Breaker over 60+ body shapes.</li>"
                 f"<li>At most {cfg.get('max_edits', 3)} hold switches per problem. {origin}</li></ul>")
    parts.append("</main></body></html>")
    return "".join(parts)


def work_order(res: dict) -> str:
    lines = [f"# FairReach work order: {res['board']['name']}", ""]
    for r in res["results"]:
        if r.get("edits"):
            lines.append(f"- **{r['problem']}** ({STATUS_TEXT[r['status']]}): {_edits_text(r['edits'])}. "
                         f"Gap on unseen bodies {_f(r['before']['holdout_loss'])} → {_f(r['after']['holdout_loss'])}, "
                         f"reference grade {_f(r['before']['ref_grade'])} → {_f(r['after']['ref_grade'])}.")
        if r.get("tradeoff"):
            t = r["tradeoff"]
            lines.append(f"- **{r['problem']}** needs a setter's call: {_edits_text(t['edits'])} makes it fair but moves "
                         f"the grade by {t['ref_delta']:+.2f}.")
    return "\n".join(lines) + "\n"
