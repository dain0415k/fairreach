"""Download the MoonBoard 2016 data used by FairReach's real-board mode and keep only what it needs.

    python tools/import_moonboard.py            # writes data/moonboard2016/{holds,problems}.json

Source: github.com/jrchang612/MoonBoardRNN (Apache-2.0), files pinned by SHA-256. The scrape is a
Python pickle; it is read with an unpickler that refuses to build any object other than plain
lists, dicts, strings and numbers, so nothing in the file can run code. Personal fields (setter
names, cities, profile links) are dropped and never written. Problem names are not kept either; only
two flags say whether a name uses a reach word or a "short" word (lists below).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import pickle
import re
import sys
import urllib.request

BASE = "https://raw.githubusercontent.com/jrchang612/MoonBoardRNN/master/raw_data/"
FILES = {
    "HoldFeature2016LeftHand.csv": "5d7e17bf990e7a76a72f90115cf1a21107fd834afb52e1dcd59b6207eccfd4fc",
    "HoldFeature2016RightHand.csv": "5ee57e432cc27b329ed05eaf5b1df53a9005040cdd92f1d149b02f73a9abbc05",
    "moonGen_scrape_2016_final": "19c5322b6d0d446ac63d1291268ff4eb800687dec0df4c3bc63404e3080318ec",
}
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "moonboard2016")


# Words in a problem's name (from its moonboard.com address) that say it is about reach, or about
# being short. Fixed before any result was looked at; used only by `fairreach validate`.
REACH_WORDS = {"reach", "reachy", "reachey", "tall", "span", "wingspan", "stretch", "stretchy", "lanky", "ape",
               "giraffe", "long", "dyno", "jump", "huck", "leap", "lunge", "rangy", "limbs", "arms"}
SHORT_WORDS = {"short", "shorty", "shortie", "small", "tiny", "midget", "hobbit", "compact"}


def name_words(url: str) -> set[str]:
    m = re.search(r"/Problems/View/\d+/([^/?#]+)", url or "")
    return set(m.group(1).lower().split("-")) if m else set()


class PlainUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def fetch(name: str, cache: str | None) -> bytes:
    if cache and os.path.exists(os.path.join(cache, name)):
        data = open(os.path.join(cache, name), "rb").read()
    else:
        with urllib.request.urlopen(BASE + name, timeout=120) as r:
            data = r.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != FILES[name]:
        raise SystemExit(f"{name}: unexpected SHA-256 {digest}; the source changed, not importing")
    return data


def ratings(left: bytes, right: bytes) -> dict[str, float]:
    out: dict[tuple[int, int], list[float]] = {}
    for blob in (left, right):
        for row in csv.DictReader(io.StringIO(blob.decode("utf-8-sig"))):
            if not row.get("X_coord"):
                continue
            out.setdefault((int(row["X_coord"]), int(row["Y_coord"])), []).append(float(row["Difficulties"]))
    return {f"{chr(65 + x)}{y + 1}": round(sum(v) / len(v), 2) for (x, y), v in sorted(out.items())}


def main(argv=None) -> None:
    cache = (argv or sys.argv[1:] or [None])[0]   # optional folder that already holds the files
    left, right, scrape = (fetch(n, cache) for n in FILES)
    holds = ratings(left, right)
    raw = PlainUnpickler(io.BytesIO(scrape)).load()
    problems = []
    for pid, p in sorted(raw.items(), key=lambda kv: int(kv[0])):
        if p.get("grade") not in {"6B", "6B+", "6C", "6C+", "7A", "7A+", "7B", "7B+", "7C", "7C+",
                                  "8A", "8A+", "8B", "8B+"}:
            continue
        if not p["is_benchmark"] and (p["repeats"] or 0) < 5:
            continue          # keep problems other climbers have repeated, so the grade means something
        words = name_words(p.get("url", ""))
        problems.append({"id": int(pid), "grade": p["grade"], "benchmark": bool(p["is_benchmark"]),
                         "repeats": int(p["repeats"] or 0),
                         "name_reach": bool(words & REACH_WORDS), "name_short": bool(words & SHORT_WORDS),
                         "start": p["start"], "mid": p["mid"], "end": p["end"]})
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "holds.json"), "w") as f:
        json.dump({"source": "MoonBoardRNN (Apache-2.0), expert ratings 0-10, mean of both hands",
                   "ratings": holds}, f, indent=1)
    with open(os.path.join(OUT, "problems.json"), "w") as f:
        json.dump(problems, f, separators=(",", ":"))
    print(f"{len(holds)} rated holds, {len(problems)} problems "
          f"({sum(p['benchmark'] for p in problems)} benchmarks) -> {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
