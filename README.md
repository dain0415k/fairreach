# FairReach

**A multi-agent council that audits climbing-wall problems for body-size fairness and fixes them.**

On a climbing wall, the same problem can be a warm-up for a 190 cm climber and impossible for a 150 cm
climber, because one move needs a reach the shorter body does not have. It also works the other way:
a low sit start can fold a tall body in half. Route setters know this and try to set problems that are
"equitable to all sizes of climbers", but they can only test with the bodies they have in the room.

FairReach gives every problem a crowd of virtual climbers of different sizes, finds the move that makes
it unfair, proposes hold changes, and keeps a change only when it holds up on bodies the setter never saw,
without changing how hard the problem is for the reference climber.

* Live demo (runs in your browser): `docs/live/` → https://dain0415k.github.io/fairreach/live/
* Sample reports from real runs: [MoonBoard 2016 benchmarks](docs/sample-run/moonboard2016/report.html),
  [30° test wall](docs/sample-run/wall30/report.html), [45° test wall](docs/sample-run/wall45/report.html)
* Python 3.10+ standard library only. No install step.

## Results on a real board

FairReach was calibrated and tested on the **MoonBoard 2016** hold set, a standard 40° training board, using
graded problems that climbers set and repeated on it (data: [MoonBoardRNN](https://github.com/jrchang612/MoonBoardRNN),
Apache-2.0; see [Data](#data)). Train: 12,598 non-benchmark problems with at least 5 repeats. Test: the official
benchmarks, scored once at the end (360 of 363; the 170 cm reference cannot finish the other 3).

**1. Do the virtual climbers know what is hard?** The Calibrator agent chose the body settings, then fitted a
grade model with two parts: a *problem part* (which holds, start and finish) and a *body part* (what that
body's simulated climb needed). Its two tuning knobs were picked on a validation split inside train.

| Predicting a benchmark's V-grade (360 benchmarks never used in fitting) | Spearman | Mean abs. error | Within 1 V |
|---|---|---|---|
| **FairReach grade model (problem part + body part)** | **0.799** | **0.89 V** | **64%** |
| Without the simulation (problem part only) | 0.782 | 0.94 V | 61% |
| Simulation only, no hold identities | 0.680 | 1.10 V | 54% |
| FairReach's first version (path score + hold quality, 22 Dec) | 0.668 | 1.15 V | 53% |
| Baseline: hold quality + longest gap between holds | 0.683 | 1.19 V | 51% |
| Baseline: mean hold quality only | 0.615 | 1.29 V | 47% |
| Baseline: always the average grade | — | 1.74 V | 41% |

On the finer Font scale the same model has a mean error of 1.15 grades and is within one Font grade on 71% of
benchmarks. Dedicated grade predictors do better at grading alone: the *Board-to-Board* study (2023), which uses the same
kind of split on a later copy of the data, reports 0.86 for a CNN. FairReach's grade model is a means, not the
goal: its job is to put each body's simulated climb on a real scale. (`docs/real-board/calibration.json` has every
setting tried; the feature list was settled during development with benchmark results in view.)

**2. Is the body part real? An independent check.** Nobody records climbers' heights on MoonBoard ascents, but
setters name their problems. Before looking at any result, we fixed two word lists: names about reach ("reachy",
"tall", "span", "dyno", ...) and names about being short ("short", "tiny", ...). FairReach never sees the names.
Across 12,958 problems (`fairreach validate`, `docs/real-board/validation.json`):

* the 153 problems with a reach word are more often at least 1 V harder for a 150 cm climber than other problems
  of the same grade (**32% vs 23%, p = 0.009**), and the gap between a 150 cm and a 190 cm climber is 0.18 V
  larger (p = 0.006), by a permutation test within each grade;
* the 70 problems with a "short" word lean the other way (gap 0.16 V smaller, p = 0.09, not significant).

**3. Who does the board favour?** Audit of all 360 benchmarks, before any fix (`docs/sample-run/moonboard2016`):

| Body | Average gap vs the 170 cm reference | Benchmarks at least 1 V harder | Cannot finish |
|---|---|---|---|
| 148 cm (+2 ape) | +0.94 V | 38% | 10 |
| 150 cm | +0.89 V | 36% | 10 |
| 155 cm (−3) | +0.64 V | 16% | 8 |
| 160 cm | +0.40 V | 6% | 4 |
| 180 cm | −0.32 V | 0% | 0 |
| 190 cm | −0.57 V | 0% | 0 |
| 195 cm | −0.70 V | 0% | 0 |

**4. Fixes.** 20 benchmarks were flagged (19 reach-biased). 18 got a verified fix of two hold switches, 1 needs
a setter's call and 1 has no verified fix. The median gap on held-out bodies went from 1.48 to 0.38 V, the 32
body/problem pairs that could not finish went to 0, and no reference grade moved by more than 0.31 V. The whole
audit took 12 s.

Example, **MB281994 (7C+, which is V10)**: FairReach grades it V9.9 for the reference climber, who needs a jump
from F5 to H12 at 106% of reach. The 148, 150, 155 and 160 cm test bodies cannot finish; 190 cm grades it V7.5.
FairReach proposes a variant that starts on G7 and adds E7 as a foothold. Afterwards all 12 test bodies grade it
between V8.9 and V9.9, and the Beta Breaker's worst body is a 202.5 cm climber at −1.1 V instead of a 145 cm
climber who cannot finish.

These are suggestions for a *variant* of a benchmark, not changes to the benchmark itself.

**5. Your own body.** In the live demo, type your height and ape index: every problem is re-solved for your
body, and one button lists the benchmarks that treat you worst.

## Results on generated walls

Generated test walls stress the agents with harder cases, including cramped sit starts that fold tall bodies.
Same settings as above; grades here are uncalibrated *model grades* on a 0–12 scale.

| | 30° test wall, 120 problems | 45° test wall, 80 problems |
|---|---|---|
| Problems audited (reference climber can finish) | 120 | 79 |
| Flagged as unfair | 85 (54 reach-biased, 29 cramp-biased) | 61 (35 reach, 24 cramp) |
| Fixed and verified fair | 39 | 19 |
| Fairer but not fully fair | 4 | 1 |
| Need a setter's call (see below) | 36 | 27 |
| Median gap on held-out bodies, flagged problems | 1.65 → 1.03 | 1.99 → 1.14 |
| Body/problem pairs that could not finish | 9 → 0 | 8 → 2 |
| Largest change of the reference grade | 0.39 (limit 0.6) | 0.39 |
| Hold switches proposed / proposals rejected | 115 / 93 | 57 / 90 |
| Climber solves / wall time (4 workers) | 347,711 / 34.1 s | 251,593 / 28.8 s |

**"Needs a setter's call"** is a real answer, not a failure. On many problems the unfair move is also the move
that makes the problem hard, for example a cramped sit start. FairReach then shows the change that would make
it fair (often "start one hold higher") and how much the grade would drop, and leaves the decision to a person
instead of quietly turning the problem into a different one.

## How it works

```
Calibrator (real graded problems → body reach, grade line; run once per board)
                                   │
             ┌──────────── Orchestrator (per problem, up to 3 rounds; catalogue in parallel) ───────────┐
problem ──►  Climber Squad ──► Auditor ──► Setters ──────────────► Verifier ──► accept / reject + reasons
            (7 train bodies,   (gap, bias,  targeted · search ·   (6 held-out bodies, reference grade,
             each solves its    culprit      LLM (optional),        nobody stranded, Beta Breaker over
             own beta)          move)        ensemble ranks)        60+ body shapes, edit limits)
                                                   ▲                         │
                                                   └──── rejected edits ─────┘
```

* **Calibrator.** Splits the real data into train (repeated problems) and test (official benchmarks), searches
  105 settings for how far a body reaches, when a move starts to feel long and how much hold quality matters,
  fits the two-part grade model (ridge regression in pure Python), picks its knobs on a validation split, and
  scores the test set once next to baselines and ablations. `fairreach validate` then runs the name check.
* **Climber Squad.** Each body (height and ape index) finds its easiest way up with a Dijkstra search over
  hand positions. For every move it picks the best foothold and prices the move: grip on the holds, wall
  angle, how much of *this* body's reach the move needs (with a jump allowed up to 112%), whether the feet are
  so high that long limbs fold, and moves with no foot at all. The path with the lowest sum of squared move
  costs wins, so one brutal move counts for more than several easy ones.
* **Auditor.** Compares every body's grade with the reference climber's, labels the problem
  reach-biased, cramp-biased or uneven, and names the move responsible, e.g. "150 cm grades it 12.5 vs 6.0 for
  the reference. Hardest move D6→C11 is a dyno at 104% of reach."
* **Setters.** On a fixed board every hold already exists, so a fix is a switch: turn a hold on for hands, on
  for feet, off, or start one hold higher. The *targeted* setter only tries holds around the culprit move;
  the *search* setter tries every single switch near the problem and extends the best to pairs; an optional
  *LLM* setter asks any OpenAI-compatible model. Every proposal is scored by the Climber Squad, and the
  *ensemble* ranks them by fairness with a penalty for changing the reference grade.
* **Beta Breaker.** An adversary that searches 60+ body shapes (145–200 cm, ape index −6 to +10, then a
  local refinement) for the one the problem treats worst.
* **Verifier.** Accepts a proposal only if the gap on the 6 held-out bodies drops by at least 0.25 grades and
  15%, the reference grade moves by at most 0.6, no body that could finish is stranded, the Beta Breaker's
  worst case does not get worse, and the problem has at most 3 switches in total. Rejections go back to the
  setters with the reasons.

### Production pieces

* `python -m fairreach audit` runs a whole catalogue in parallel worker processes, writes a JSONL trace of
  every proposal and verdict, and checkpoints after each problem; run the same command again to resume.
* Outputs: `report.html` (self-contained, light and dark), `work_order.md` (the hold switches for setters to
  make, with expected effect), `fixed_problems.json`, `result.json`, `trace.jsonl`.
* Deterministic: the same board and problems give the same answer on every run.
* Fast: the solver shares everything that does not depend on the body (distances, usable footholds, grip)
  across all bodies on a problem. `tools/bench_solver.py` (60 problems × 60 body shapes, one process) runs
  about 2.2× faster than the plain version from the first build (median of 5 runs: 3,728 vs 1,663 solves/s),
  and a test checks it returns exactly the same betas as that plain version, kept in `tests/reference_solver.py`.
* The browser demo runs the same Python package unchanged in Pyodide.
* CI workflow and a devcontainer are included.

## Run it

```bash
python -m unittest discover -s tests -t .           # 20 tests, about 8 seconds
python -m fairreach audit --board docs/real-board/board.json --problems docs/real-board/benchmarks.json \
       --out out/moonboard                           # all 363 MoonBoard benchmarks, about 10 seconds
python -m fairreach solve --board docs/real-board/board.json --problems docs/real-board/benchmarks.json \
       --name MB281994 --height 150                  # one body's beta for one problem
python -m fairreach audit --demo --out out/demo      # the 30° test wall, 120 generated problems
python -m fairreach generate --out out/wall --angle 45 --board-seed 11 --seed 5 --problems 80
python -m fairreach audit --board out/wall/board.json --problems out/wall/problems.json --out out/wall
```

Optional LLM setter: set `FR_LLM_BASE_URL` (for example `http://localhost:11434/v1`), `FR_LLM_MODEL` and, if
needed, `FR_LLM_API_KEY`, then add `--llm`. Its proposals go through the same verifier. The sample runs above
did not use it.

Rebuild the real board from the source data (downloads about 18 MB, checks SHA-256, drops personal fields):

```bash
python tools/import_moonboard.py                     # writes data/moonboard2016/
python -m fairreach calibrate                        # about 2 minutes; writes docs/real-board/
python -m fairreach validate                         # about a minute; the problem-name check
```

Live demo locally: `python tools/build_web.py`, then `python -m http.server -d docs` and open
http://localhost:8000/live/.

## Use your own wall

A board is JSON: `name`, `angle` (degrees past vertical), `width`, `height` (cm) and `holds`, each with `id`,
`x`, `y` (cm from the bottom left) and `kind` (`jug`, `edge`, `pinch`, `crimp`, `sloper`, or `chip` for a
foot-only hold), optionally `grip` (a measured grip cost that overrides the kind) and a `grade_fit` from
`fairreach calibrate`. A problem lists `start` (one or two holds), `finish`, `hands` and `feet`. See
`configs/test-wall/` for a full example.

## Limits

* The body model is simplified: proportions come from rough textbook ratios, and three settings were fitted to
  real grades. It compares bodies on the same wall; it is not a biomechanical simulation.
* The grade model was fitted across *problems* (harder problems, higher grades). Reading a gap between two
  *bodies* through its body part assumes a body's harder climb costs grades the way a harder problem does. The
  problem-name check supports this, but the direct test is still to come: real climbers of different heights.
* MoonBoard hold positions are an approximate 20 cm grid worked out from the official build guide's panel
  size, not a survey of a real board. Hold quality comes from the dataset's expert ratings.
* Grade prediction is good, not best in class (Spearman 0.80, within 1 V on 64% of held-out benchmarks);
  grades in the data are themselves community opinions.
* Body shapes are a fixed grid (train) and a separate fixed grid (held-out), not a measured population.

## Data

`data/moonboard2016/` and `docs/real-board/` are derived from MoonBoardRNN by Yi-Shiou Duh and Ray Chang
(github.com/jrchang612/MoonBoardRNN, Apache-2.0): expert hold ratings for the MoonBoard 2016 set and problems
scraped from moonboard.com. FairReach keeps only hold positions, ratings, each problem's holds, grade,
benchmark flag and repeat count, plus two flags saying whether the problem's name uses a reach word or a
"short" word; problem names, setter names and all other personal fields were dropped by
`tools/import_moonboard.py`. MoonBoard is a trademark of Moon Climbing; FairReach is not affiliated with it.
See `NOTICE`.

## Related work

* Igarashi lab (JST ERATO), *Interactive Climbing Route Design Using a Simulated Virtual Climber*: a route
  designer with one simulated climber; its study participants asked for adjustable climber size.
  FairReach uses many bodies and audits fairness between them.
* Route grade prediction (for example *A fair grade*, University of Twente; and the 2025 review
  *Addressing grading bias in rock climbing* in Frontiers in Sports and Active Living) predicts one grade per
  route rather than per body.
* Move simulators such as routesmith (one 173 cm model) and climb-move-sim (MuJoCo feasibility), and
  beta apps such as flashbeta (a move sequence for *your* height from a photo). They help one climber climb a
  problem; FairReach audits a whole board for every body and changes the problem.
* MoonBoard grade predictors and generators (MoonBoardRNN's GradeNet and DeepRouteSet; *Board-to-Board:
  Evaluating Moonboard Grade Prediction Generalization*, 2023; and others) predict one grade per problem.
  FairReach uses the same kind of data to ground its climbers, then asks a different question: who is the
  grade true for?

## AI assistance

This project was built with help from an AI coding assistant (Claude by Anthropic), used for code, tests and
documentation. Every number in this README and on the Devpost page comes from the files saved in
`docs/sample-run/` and `docs/real-board/` and can be reproduced with the commands above.

## License

MIT
