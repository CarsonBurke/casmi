"""Feature-list parity: main's casmi.rank features on W1's stage-2 inputs vs W1's production boosters (empty frames only)."""
import sys
from pathlib import Path

import lightgbm as lgb
import polars as pl

from casmi.rank import aligned, features

ROOT = Path(__file__).resolve().parents[2]
E, U = ROOT / "data/eval_v2g", ROOT / "data/eval_v2"
S1 = [E / "scores/inv_v3_frag.parquet", U / "scores/library_k.parquet", E / "scores/analogs_k.parquet"]
S2 = S1 + [E / "scores/fwd_v2_pk.parquet", E / "scores/fwd_v2_readout.parquet"]
ENV = [E / "scores/envprior.parquet"]


def names(paths):
    c = pl.read_parquet(E / "pool.parquet", n_rows=0)
    for p in paths:
        c = aligned(c, pl.read_parquet(p, n_rows=0))
    return features(c)[1]


def booster_names(d):
    return lgb.Booster(model_file=str(sorted(Path(d).glob("*fold*0*"))[0])).feature_name()


for label, paths, model in (("stage1", S1, ROOT / "data/models/ranker_v3_frag_hn_nosid_g"),
                            ("stage2", S2, ROOT / "data/models/ranker_v3frag_g_s2"),
                            ("stage2+env", S2 + ENV, None)):
    n = names(paths)
    if model is None:
        print(label, len(n)); continue
    b = booster_names(model)
    print(label, len(n), len(b), "equal" if n == b else f"DIFF only-main {sorted(set(n) - set(b))} only-W1 {sorted(set(b) - set(n))} order {n == b}")
sys.exit(0)
