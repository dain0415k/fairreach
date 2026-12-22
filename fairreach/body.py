"""Climber bodies. Proportions are rough textbook ratios, good enough to compare bodies with
each other on the same wall; they are not a biomechanical model of any real person."""
from __future__ import annotations

from dataclasses import dataclass

REACH_K = 1.2            # fitted by `fairreach calibrate` on real MoonBoard grades (docs/real-board/calibration.json)


@dataclass(frozen=True)
class Body:
    name: str
    height: float            # cm
    ape: float = 0.0         # ape index: arm span minus height, cm

    @property
    def span(self) -> float:
        return self.height + self.ape

    @property
    def arm(self) -> float:          # shoulder to fingertip
        return (self.span - 0.23 * self.height) / 2

    @property
    def reach(self) -> float:        # longest comfortable foot-to-hand distance while on the wall
        return REACH_K * (0.78 * self.height + self.arm)

    @property
    def hand_span(self) -> float:    # widest two-hand position
        return 0.95 * self.span

    @property
    def cramp(self) -> float:        # below this foot-to-hand gap the body is folded up
        return 0.40 * self.height

    def to_dict(self) -> dict:
        return {"name": self.name, "height": self.height, "ape": self.ape}


def body(height: float, ape: float = 0.0) -> Body:
    sign = "+" if ape >= 0 else "-"
    return Body(f"{height:g}cm {sign}{abs(ape):g}", float(height), float(ape))


REFERENCE = body(170, 0)
# The bodies the setter tunes against.
TRAIN = [body(150, 0), body(160, 0), body(170, 0), body(180, 0), body(190, 0), body(160, 5), body(180, -5)]
# Bodies the setter never sees; the verifier checks fixes on these.
HOLDOUT = [body(155, -3), body(165, 3), body(175, -3), body(185, 3), body(195, 0), body(148, 2)]
