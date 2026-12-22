"""Package fairreach/ into docs/live/fairreach.zip for the in-browser demo, with the MoonBoard 2016
board and its benchmarks (most unfair first, by the saved sample run) under real/."""
import json
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
out = root / "docs" / "live" / "fairreach.zip"
board = json.loads((root / "docs" / "real-board" / "board.json").read_text())
bench = json.loads((root / "docs" / "real-board" / "benchmarks.json").read_text())
run = json.loads((root / "docs" / "sample-run" / "moonboard2016" / "result.json").read_text())
gap = {r["problem"]: r["before"]["holdout_loss"] for r in run["results"] if r.get("before")}
bench.sort(key=lambda p: -gap.get(p["name"], -1))
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((root / "fairreach").rglob("*.py")):
        z.write(f, f.relative_to(root).as_posix())
    z.writestr("real/board.json", json.dumps(board))
    z.writestr("real/benchmarks.json", json.dumps(bench[:60]))
print(f"wrote {out} ({out.stat().st_size:,} bytes)")
