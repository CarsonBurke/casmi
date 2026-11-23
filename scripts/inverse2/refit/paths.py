"""Fixed locations for inverse2's preparations built with bench's guard-clean inverse refit code (f844f216's inputs).

refit_inverse.py and refit_rank_data.py are bench's scripts/bench files at bench commit 092700a, verbatim apart from
import paths and the worktree root; key_fill.py is trimmed to the helpers refit_inverse uses. Bench's worktree and its
data/tmp/bench_20261120 are read here and never written.
"""

from __future__ import annotations

from pathlib import Path

BENCH_COMMIT = "092700a"
ROOT = Path(__file__).resolve().parents[3]  # this worktree
REPO = ROOT.parents[1]
DATA = REPO / "data"
BENCH_WORK = DATA / "tmp/bench_20261120/refit/whole-source-v2"
# Bench's guarded preparation; its runtime/src is bench's src at 143efe1, sealed when the masks were built.
BENCH_PREPARED = BENCH_WORK / "inverse-prepared"
RECIPE = REPO / "runs/inverse/v3_frag/config.json"
SCRATCH = DATA / "tmp/inverse2_20261121/refit"
# The library the CPU tools here import: a copy of the exact source bench's preparation ran with
# (BENCH_PREPARED/runtime/src, every file checked against bench's manifest by tool_src.py), so that nothing here
# writes bytecode or anything else under bench's directories.
TOOL_SRC = SCRATCH / "tool-src/src"
