"""Solver speed check: 60 generated problems x 60 body shapes (the Beta Breaker's grid), one process.

    python tools/bench_solver.py            # prints solves per second and a checksum of all scores
    python -m unittest tests.test_fairreach.SolverTests.test_fast_solver_matches_reference
"""
import sys, time
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(__import__('pathlib').Path(__file__).resolve().parent.parent))
from fairreach.board import generate_board, generate_problems
from fairreach.solver import Solver, SOLVES
from fairreach.body import TRAIN, HOLDOUT, REFERENCE, body
B=generate_board(7); P=generate_problems(B,120,1)
bodies=[body(h,a) for h in range(145,201,5) for a in (-6,-2,2,6,10)]
t=time.time(); n=0; tot=0.0
for p in P[:60]:
    s=Solver(B,p)
    for b in bodies:
        bt=s.solve(b); n+=1; tot+= bt.score if bt.ok else 0
dt=time.time()-t
print(f"{n} solves in {dt:.2f}s = {n/dt:.0f}/s checksum {tot:.4f}")
