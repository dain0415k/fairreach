import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from fairreach import orchestrator, report, web
from fairreach.agents.auditor import audit
from fairreach.agents.breaker import worst_body
from fairreach.agents.setter import Context, LLMSetter, SearchSetter, TargetedSetter, default_setter
from fairreach.agents.verifier import Verifier
from fairreach.board import Board, Hold, Problem, generate_board, generate_problems
from fairreach.body import HOLDOUT, REFERENCE, TRAIN, body
from fairreach.edits import Edit, apply, check
from fairreach.llm import LLMClient
from fairreach.solver import grade, solve

BOARD = generate_board(7)
PROBS = generate_problems(BOARD, 40, 1)


def ladder(gap: float) -> tuple[Board, Problem]:
    """A zig-zag ladder of edges `gap` cm apart with foot chips under it, on a 35 degree wall."""
    holds = {f"h{i}": Hold(f"h{i}", 100 + (12 if i % 2 else -12), 60 + i * gap, "edge") for i in range(6)}
    for i in range(3):
        holds[f"f{i}"] = Hold(f"f{i}", 90 + 10 * i, 10, "chip")
    # spare holds a setter could switch on, half way between the rungs
    for i in range(5):
        holds[f"m{i}"] = Hold(f"m{i}", 100, 60 + (i + 0.5) * gap, "edge")
    b = Board("ladder", 35, 200, 60 + 6 * gap, holds)
    return b, Problem("L", ["h0"], "h5", [f"h{i}" for i in range(6)], ["f0", "f1", "f2"])


class RealBoardTests(unittest.TestCase):
    def test_moonboard_board_and_problem(self):
        from fairreach.moonboard import build_board, problem_from_record
        b = build_board({"A1": 9.0, "B5": 5.0, "C9": 3.0, "E12": 7.0, "D16": 8.0, "F18": 9.5})
        self.assertEqual(b.angle, 40)
        self.assertLess(b.holds["A1"].cost, b.holds["C9"].cost)     # higher rating = better hold
        rec = {"id": 1, "grade": "6C+", "benchmark": True, "repeats": 3,
               "start": [[0, 0], [1, 4]], "mid": [[2, 8], [4, 11], [3, 15]], "end": [[5, 17]]}
        p = problem_from_record(rec, b)
        self.assertEqual(p.start, ["A1", "B5"])
        self.assertEqual(p.finish, "F18")
        self.assertEqual(p.meta["v"], 5)
        p.validate(b)
        self.assertIsNone(problem_from_record(dict(rec, end=[[5, 17], [4, 17]]), b))

    def test_calibrated_fit_gives_v_grades(self):
        b, p = ladder(60)
        b.grade_fit = {"a": 1.0, "b": 0.1, "c": 0.5}
        bt = solve(b, p, REFERENCE)
        self.assertAlmostEqual(bt.grade, 1.0 + 0.5 * 2.0 + 0.1 * bt.score)   # every hold is an edge: grip 2.0

    def test_grade_model_fit_and_body_part(self):
        from fairreach import grademodel as gm
        rows = []
        for i in range(60):
            score = 10 + i
            rows.append(([score, 2, 2, 4, 0.5, 0, 0, 3.0, 6], ["hand:A1", "start:A1", "finish:B2"], 0.1 * score))
        m = gm.fit(rows, lam=0.01, balance=0.0)
        self.assertAlmostEqual(gm.predict_row(m, rows[10][0], rows[10][1]), 2.0, places=2)
        b, p = ladder(60)
        from fairreach.solver import Solver
        tr = [(gm.body_features(Solver(b, p).solve(body(h))) + gm.problem_features(Solver(b, p)),
               gm.problem_holds(p), float(h) / 10) for h in range(150, 200, 5)]
        b.grade_model = gm.fit(tr, lam=1.0, balance=0.0)
        bt = Solver(b, p).solve(REFERENCE)
        self.assertIsNotNone(bt.value)
        self.assertEqual(bt.grade, bt.value)

    def test_personal_check(self):
        json.loads(web.init_json(5, "moonboard"))
        d = json.loads(web.personal_json(155, -2))
        self.assertEqual(d["problems"], len(d["rows"]))
        first = json.loads(web.init_json(5, "moonboard"))["problems"][0]
        b = json.loads(web.betas_json(json.dumps(first), 155, -2))
        self.assertTrue(b["bodies"][-1]["you"])
        out = json.loads(web.fix_json(json.dumps(first), lambda e: None))     # real-board report renders
        self.assertIn("estimated V-grades", out["report"])

    def test_ols_and_spearman(self):
        from fairreach.calibrate import ols, spearman
        w = ols([[1.0], [2.0], [3.0], [4.0]], [3.0, 5.0, 7.0, 9.0])
        self.assertAlmostEqual(w[0], 1.0)
        self.assertAlmostEqual(w[1], 2.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)


class SolverTests(unittest.TestCase):
    def test_fast_solver_matches_reference(self):
        from fairreach.solver import Solver
        from tests.reference_solver import Solver as Plain
        bodies = [body(h, a) for h in (145, 160, 175, 190, 200) for a in (-6, 4)]
        for p in PROBS[:15]:
            fast, plain = Solver(BOARD, p), Plain(BOARD, p)
            for b in bodies:
                x, y = fast.solve(b), plain.solve(b)
                self.assertEqual(x.ok, y.ok, (p.name, b.name))
                if x.ok:
                    self.assertAlmostEqual(x.score, y.score, places=9)
                    self.assertEqual([(m.to, m.foot, m.kind) for m in x.moves], [(m.to, m.foot, m.kind) for m in y.moves])

    def test_deterministic(self):
        a = solve(BOARD, PROBS[0], REFERENCE)
        b = solve(BOARD, PROBS[0], REFERENCE)
        self.assertEqual(a.score, b.score)
        self.assertEqual([m.to for m in a.moves], [m.to for m in b.moves])

    def test_wide_ladder_is_harder_for_short_bodies(self):
        b, p = ladder(90)
        short, tall = solve(b, p, body(150)), solve(b, p, body(190))
        self.assertTrue(tall.ok)
        self.assertTrue(not short.ok or grade(short.score) > grade(tall.score))

    def test_low_start_folds_tall_bodies(self):
        holds = {"s": Hold("s", 100, 40, "jug"), "f": Hold("f", 100, 12, "chip"), "t": Hold("t", 100, 90, "jug"),
                 "u": Hold("u", 100, 140, "jug")}
        b = Board("low", 30, 200, 200, holds)
        p = Problem("low", ["s"], "u", ["s", "t", "u"], ["f"])
        self.assertGreater(grade(solve(b, p, body(190)).score), grade(solve(b, p, body(160)).score))

    def test_foot_never_on_the_hold_the_hand_just_left(self):
        for p in PROBS[:10]:
            bt = solve(BOARD, p, REFERENCE)
            for m in bt.moves[1:]:
                self.assertNotEqual(m.foot, m.frm)
                self.assertNotEqual(m.foot, m.to)

    def test_impossible_when_out_of_reach(self):
        b, p = ladder(150)
        self.assertFalse(solve(b, p, body(150)).ok)


class AgentTests(unittest.TestCase):
    def test_auditor_flags_reach_bias(self):
        b, p = ladder(90)
        a = audit(b, p, TRAIN, REFERENCE)
        self.assertIn(a.bias, ("reach", "both"))
        self.assertFalse(a.fair)
        self.assertTrue(a.findings)

    def test_edit_rules(self):
        p = PROBS[0]
        self.assertIsNotNone(check(BOARD, p, [Edit("remove", p.finish)]))
        self.assertIsNotNone(check(BOARD, p, [Edit("add_hand", "nope")]))
        free = next(h for h in BOARD.holds.values() if h.hand_ok and h.id not in p.hands)
        self.assertIsNone(check(BOARD, p, [Edit("add_hand", free.id)]))
        q = apply(p, [Edit("add_hand", free.id)], BOARD)
        self.assertIn(free.id, q.hands)
        self.assertEqual(q.meta["edits"], [{"op": "add_hand", "hold": free.id}])

    def test_setters_propose_scored_edits(self):
        p = next(p for p in PROBS if not audit(BOARD, p, TRAIN, REFERENCE).fair)
        a = audit(BOARD, p, TRAIN, REFERENCE)
        ctx = Context(BOARD, p, a, TRAIN, REFERENCE, a.ref_grade, 3)
        for s in (TargetedSetter(), SearchSetter(pair_width=1)):
            props = s.propose(ctx)
            self.assertTrue(props)
            self.assertLessEqual(props[0].objective, props[-1].objective)
            self.assertLess(props[0].train_loss, a.loss)

    def test_breaker_finds_a_worse_body_than_the_train_set(self):
        b, p = ladder(90)
        w = worst_body(b, p, REFERENCE)
        a = audit(b, p, TRAIN, REFERENCE)
        self.assertGreaterEqual(abs(w["dev"]), max(abs(r["dev"]) for r in a.rows) - 1e-9)

    def test_verifier_rejects_grade_change_and_accepts_real_fix(self):
        b, p = ladder(90)
        v = Verifier(HOLDOUT, TRAIN, REFERENCE)
        base = v.baseline(b, p)
        self.assertFalse(v.verify(b, p, p, [Edit("remove", "h5")], base, base["train"].ref_grade).accepted)
        self.assertFalse(v.verify(b, p, p, [Edit("add_hand", "f0")], base, base["train"].ref_grade).accepted)
        rec = orchestrator.fix_problem(b, p)
        self.assertIn(rec["status"], ("fixed", "improved", "setter-call", "unfixed"))
        for rd in rec["rounds"]:
            if rd["accepted"]:
                self.assertGreaterEqual(rd["metrics"]["gain"], 0.25)
                self.assertLessEqual(abs(rd["metrics"]["ref_drift"]), 0.6)


class FakeLLM:
    calls = 0

    def chat(self, messages):
        self.calls += 1
        brief = json.loads(messages[-1]["content"])
        free = next(h["id"] for h in brief["nearby_holds"] if not h["in_problem"] and h["kind"] != "chip")
        return 'Sure: {"proposals":[{"edits":[{"op":"add_hand","hold":"%s"}],"reason":"bridge the gap"}]}' % free


class LLMTests(unittest.TestCase):
    def test_llm_setter_parses_and_scores(self):
        p = next(p for p in PROBS if not audit(BOARD, p, TRAIN, REFERENCE).fair)
        a = audit(BOARD, p, TRAIN, REFERENCE)
        fake = FakeLLM()
        props = LLMSetter(fake).propose(Context(BOARD, p, a, TRAIN, REFERENCE, a.ref_grade, 3))
        self.assertEqual(fake.calls, 1)
        self.assertEqual(props[0].source, "llm")
        self.assertTrue(props[0].train_loss < float("inf"))

    def test_client_retries_then_succeeds(self):
        state = {"n": 0}

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                state["n"] += 1
                self.rfile.read(int(self.headers["Content-Length"]))
                if state["n"] == 1:
                    self.send_response(503)
                    self.end_headers()
                    return
                body_ = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body_)

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            c = LLMClient(f"http://127.0.0.1:{srv.server_port}/v1", "m", retries=2)
            import fairreach.llm as llm
            orig = llm.time.sleep
            llm.time.sleep = lambda s: None
            try:
                self.assertEqual(c.chat([{"role": "user", "content": "hi"}]), "ok")
            finally:
                llm.time.sleep = orig
            self.assertEqual(state["n"], 2)
        finally:
            srv.shutdown()
            srv.server_close()


class PipelineTests(unittest.TestCase):
    def test_catalogue_report_and_checkpoint(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            res = orchestrator.run_catalogue(BOARD, PROBS[:4], workers=1, out_dir=d)
            self.assertEqual(res["summary"]["problems"], 4)
            again = orchestrator.run_catalogue(BOARD, PROBS[:4], workers=1, out_dir=d)
            self.assertEqual([r["status"] for r in again["results"]], [r["status"] for r in res["results"]])
            html = report.render(res)
            self.assertIn("FairReach audit", html)
            self.assertIn("<svg", html)
            self.assertTrue(report.work_order(res).startswith("# FairReach work order"))

    def test_browser_bridge(self):
        real = json.loads(web.init_json(3, "moonboard"))
        self.assertEqual(real["unit"], "estimated V")
        self.assertEqual(len(json.loads(web.betas_json(json.dumps(real["problems"][0])))["bodies"]), 5)
        d = json.loads(web.init_json(3, "test"))
        self.assertEqual(len(d["problems"]), 3)
        b = json.loads(web.betas_json(json.dumps(d["problems"][0])))
        self.assertEqual(len(b["bodies"]), 5)
        events = []
        out = json.loads(web.fix_json(json.dumps(d["problems"][0]), events.append))
        self.assertIn("record", out)
        self.assertTrue(events)


if __name__ == "__main__":
    unittest.main()
