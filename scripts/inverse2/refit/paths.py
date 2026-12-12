from __future__ import annotations

from pathlib import Path

BENCH_COMMIT = "092700a"
ROOT = Path(__file__).resolve().parents[3]
REPO = ROOT.parents[1]
DATA = REPO / "data"
BENCH_WORK = DATA / "tmp/bench_20261120/refit/whole-source-v2"
BENCH_PREPARED = BENCH_WORK / "inverse-prepared"
RECIPE = REPO / "runs/inverse/v3_frag/config.json"
SCRATCH = DATA / "tmp/inverse2_20261121/refit"
TOOL_SRC = SCRATCH / "tool-src/src"
