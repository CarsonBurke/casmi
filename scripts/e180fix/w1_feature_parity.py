"""Do main's casmi.rank features reproduce W1's production Stage-2 OOF? W1's boosters (data/models/ranker_v3frag_g_s2)
scored with main's features on W1's inputs and shortlist, compared with W1's stored OOF table. Equality means boosters
trained on main's features serve identically in W1's kernel tree (same feature code path)."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi.rank import KEYS, above_stage1, aligned, load_scores, ranked_folds, read_pool, score_oof, stage2_shortlist

M = Path(__file__).resolve().parents[2]
E = M / "data/eval_v2g"
S = E / "scores"
scores = [S / "inv_v3_frag.parquet", M / "data/eval_v2/scores/library_k.parquet", S / "analogs_k.parquet",
          S / "fwd_v2_pk.parquet", S / "fwd_v2_readout.parquet"]
full, short = stage2_shortlist(E / "pool.parquet", E / "ranked_v3_frag_hn_nosid.parquet", 500)
rows = np.flatnonzero(short)
cands = read_pool(E / "pool.parquet", rows=rows)
for p in scores:
    cands = aligned(cands, load_scores(str(p), full.select(KEYS), rows))
boosters = [lgb.Booster(model_file=str(M / f"data/models/ranker_v3frag_g_s2/fold{f}.txt")) for f in range(5)]
oof, oof_non_np = score_oof(cands, boosters, fold_map=ranked_folds(E / "ranked_v3_frag_hn_nosid.parquet", 5))
mine = above_stage1(full, short, oof, oof_non_np)
w1 = pl.read_parquet(E / "ranked_v3frag_g_s2.parquet", columns=[*KEYS, "rank_score", "rank_score_non_np"])
j = mine.select(*KEYS, "rank_score", "rank_score_non_np").join(w1, on=KEYS, suffix="_w1")
for c in ("rank_score", "rank_score_non_np"):
    d = (j[c] - j[f"{c}_w1"]).abs()
    print(c, "rows", j.height, "max|diff|", float(d.max()), "n>1e-9", int((d > 1e-9).sum()), flush=True)
