"""Peak memory of each loading stage of `casmi.rank --rerank` (what s2.sh runs), on the eval_v2g pool.

Each stage's peak is the process's VmHWM after resetting it (/proc/self/clear_refs 5) at the stage's start; the
resident size after it is what the stage leaves held. Reads only; fits nothing.

    python scripts/e180fix/rank_mem_profile.py
"""
from pathlib import Path

import numpy as np

from casmi import rank

M = Path(__file__).resolve().parents[2]
E = M / "data/eval_v2g"
SCORES = [E / "scores/inv_v3_frag.parquet", M / "data/eval_v2/scores/library_k.parquet", E / "scores/analogs_k.parquet",
          E / "scores/fwd_v2_pk.parquet", E / "scores/fwd_v2_readout.parquet"]


def mb(field: str) -> float:
    return int(Path("/proc/self/status").read_text().split(f"{field}:")[1].split()[0]) / 1024


def stage(name: str, fn, *args):
    Path("/proc/self/clear_refs").write_text("5")
    before = mb("VmRSS")
    out = fn(*args)
    print(f"{name:55s} peak {mb('VmHWM'):7.0f} MB | held before {before:7.0f} -> after {mb('VmRSS'):7.0f} MB", flush=True)
    return out


full = stage("full pool: keys, is_true, prior roots (41M rows)", lambda: rank.read_pool(
    E / "pool.parquet", columns=[*rank.KEYS, "is_true", *rank.prior_score().meta.root_names()]))
print(f"  full: {full.height} rows, {full.estimated_size('mb'):.0f} MB; keys alone "
      f"{full.select(rank.KEYS).estimated_size('mb'):.0f} MB", flush=True)
s1 = stage("stage-1 table: keys + 2 scores", lambda: rank.read_rows(
    E / "ranked_v3_frag_hn_nosid.parquet", [*rank.KEYS, "rank_score", "rank_score_non_np"]))
full = stage("aligned(full, stage-1) (key equality + hstack)", rank.aligned, full, s1)
s1 = None
short = stage("shortlist mask", lambda f: f.select(rank.shortlist(500))["rank_score"].to_numpy(), full)
stage("truth_popularity(full)", rank.truth_popularity, full)
rows = np.flatnonzero(short)
cands = stage("read_pool(rows) (1.37M rows, all read columns)", lambda: rank.read_pool(E / "pool.parquet", rows=rows))
keys = stage("full.select(KEYS)", full.select, rank.KEYS)
for path in SCORES:
    sc = stage(f"load_scores {path.name} (key check + rows)", rank.load_scores, str(path), keys, rows)
    cands = stage(f"aligned {path.name}", rank.aligned, cands, sc)
    sc = None
print(f"cands: {cands.height} x {cands.width}, {cands.estimated_size('mb'):.0f} MB", flush=True)
