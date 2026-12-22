"""A real training board: the MoonBoard 2016 hold set, with graded problems that climbers set
and repeated on it.

Data source: the MoonBoardRNN project by Yi-Shiou Duh and Ray Chang (Apache-2.0,
github.com/jrchang612/MoonBoardRNN): expert ratings for every 2016 hold (left and right hand, 0 to 10;
see build_board for which way round they go) and problems scraped from moonboard.com.
`tools/import_moonboard.py` downloads those files, checks their SHA-256, and keeps only what
FairReach needs: hold positions, the hold ratings, each problem's holds, grade, benchmark flag
and repeat count. Setter names and every other personal field are dropped.

Geometry. The official build guide gives a 40 degree wall, 2.44 m wide, with a 370 mm kickboard
and three 1.22 m sheets above it (3.66 m along the slope). The 11 x 18 hold grid on that panel
is therefore close to 20 cm apart both ways. Positions below are that grid, measured along the
wall; they are an approximation, not a survey of a real board.

Feet. MoonBoard rules allow the marked holds and, unless a problem says otherwise, every
kickboard foothold. The kickboard here is a row of foot chips, as on the test walls.
"""
from __future__ import annotations

from .board import Board, Hold, Problem

COLS, ROWS, SPACING, KICKER = 11, 18, 20.0, 37.0
ANGLE = 40.0

# Fontainebleau grades used on the MoonBoard, and the usual V-grade for each.
FONT_TO_V = {"6B": 4, "6B+": 4, "6C": 5, "6C+": 5, "7A": 6, "7A+": 7, "7B": 8, "7B+": 8,
             "7C": 9, "7C+": 10, "8A": 11, "8A+": 12, "8B": 13, "8B+": 14}
FONT_ORDER = list(FONT_TO_V)


def hold_id(col: int, row: int) -> str:
    return f"{chr(65 + col)}{row + 1}"


def kind_for(rating: float) -> str:
    """A hold type for matching and foot quality. The grip cost itself comes from the rating."""
    if rating >= 8:
        return "jug"
    if rating >= 6:
        return "edge"
    if rating >= 4:
        return "pinch"
    if rating >= 2:
        return "crimp"
    return "sloper"


def build_board(ratings: dict[str, float], grip_scale: float = 1.6) -> Board:
    """ratings: hold id -> expert rating (0-10, mean of both hands). The source calls the column
    "Difficulties", but on the graded problems a higher rating goes with an easier problem
    (Spearman -0.62 between a problem's mean rating and its grade on the 367 benchmarks), so
    FairReach reads it as hold quality: grip cost = 1 + grip_scale * (10 - rating)."""
    holds: dict[str, Hold] = {}
    for hid, d in sorted(ratings.items()):
        c, r = ord(hid[0]) - 65, int(hid[1:]) - 1
        holds[hid] = Hold(hid, SPACING * (c + 1), KICKER + SPACING * (r + 1), kind_for(d),
                          round(1.0 + grip_scale * (10 - d), 3))
    width = SPACING * (COLS + 1)
    for i in range(COLS * 2):          # kickboard footholds
        hid = f"k{i + 1}"
        holds[hid] = Hold(hid, round(10 + i * width / (COLS * 2), 1), 12.0 + (i % 2) * 14, "chip")
    return Board("moonboard-2016", ANGLE, width, KICKER + SPACING * (ROWS + 1), holds)


def problem_from_record(rec: dict, board: Board) -> Problem | None:
    """rec: one cleaned problem from data/moonboard2016/problems.json. Returns None for problems
    FairReach cannot model (two finish holds, or a hold the 2016 ratings do not cover)."""
    start = [hold_id(*h) for h in rec["start"]]
    mid = [hold_id(*h) for h in rec["mid"]]
    end = [hold_id(*h) for h in rec["end"]]
    if len(end) != 1 or not 1 <= len(start) <= 2:
        return None
    hands = list(dict.fromkeys(start + mid + end))
    if any(h not in board.holds for h in hands):
        return None
    kicks = [h for h in board.holds if h.startswith("k")]
    return Problem(f"MB{rec['id']}", start, end[0], hands, kicks,
                   note=f"MoonBoard 2016, {rec['grade']}" + (", benchmark" if rec["benchmark"] else ""),
                   meta={"grade": rec["grade"], "v": FONT_TO_V[rec["grade"]], "benchmark": rec["benchmark"],
                         "repeats": rec["repeats"]})
