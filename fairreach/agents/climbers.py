"""Climber Squad: one climber agent per body. Each finds its own easiest beta on the problem."""
from __future__ import annotations

from ..board import Board, Problem
from ..body import Body
from ..solver import Beta, Solver


def climb(board: Board, problem: Problem, bodies: list[Body]) -> dict[str, Beta]:
    s = Solver(board, problem)
    return {b.name: s.solve(b) for b in bodies}
