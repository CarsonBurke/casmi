"""Do boosters fit on `main` read the same features in W1's served code? `casmi.rank.features` of `main` and of the W1
overlay's shipped source (data/kaggle/casmi-overlay-v10-guided/src) on W1's whole Stage-2 shortlist, every column.

    python scripts/e180fix/overlay_feature_parity.py dump                       # main: candidates + main's features
    PYTHONPATH=<overlay>/src python scripts/e180fix/overlay_feature_parity.py compare   # overlay's code, compared
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

import casmi.rank as rank

M = Path(__file__).resolve().parents[2]
E = M / "data/eval_v2g"
S = E / "scores"
O = M / "data/tmp/e180fix_20261109/parity"
print("casmi.rank from", rank.__file__, flush=True)
if sys.argv[1] == "dump":
    O.mkdir(parents=True, exist_ok=True)
    scores = [S / "inv_v3_frag.parquet", M / "data/eval_v2/scores/library_k.parquet", S / "analogs_k.parquet",
              S / "fwd_v2_pk.parquet", S / "fwd_v2_readout.parquet"]
    full, short = rank.stage2_shortlist(E / "pool.parquet", E / "ranked_v3_frag_hn_nosid.parquet", 500)
    rows = np.flatnonzero(short)
    cands = rank.read_pool(E / "pool.parquet", rows=rows)
    for p in scores:
        cands = rank.aligned(cands, rank.load_scores(str(p), full.select(rank.KEYS), rows))
    cands.write_parquet(O / "cands.parquet")
    feats, names = rank.features(cands)
    feats.select(names).write_parquet(O / "features_main.parquet")
    print("dumped", cands.height, "rows,", len(names), "features", flush=True)
else:
    assert "casmi-overlay-v10-guided" in rank.__file__, rank.__file__
    cands = pl.read_parquet(O / "cands.parquet")
    feats, names = rank.features(cands)
    main = pl.read_parquet(O / "features_main.parquet")
    assert names == main.columns, (sorted(set(names) ^ set(main.columns)), "order differs")
    bad = 0
    for c in names:
        a, b = feats[c].cast(pl.Float64).to_numpy(), main[c].cast(pl.Float64).to_numpy()
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        if not same.all():
            bad += 1
            print(f"{c}: {int((~same).sum())} rows differ, max|diff| {np.nanmax(np.abs(a - b)):.3g}", flush=True)
    print(f"{len(names)} features over {cands.height} rows; {bad} differ", flush=True)
