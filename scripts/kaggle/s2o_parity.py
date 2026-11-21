"""Can the overlay serve S2o through today's `casmi.rank`, and does today's rank.py read the served stage 2 as the
overlay's does? (CPU only.)

S2o's boosters were fit on features from omni-full's `casmi.rank` (63bda93-era, ~600 lines past the overlay's
casmi-overlay-v10-guided copy). The kernel can ship only one rank.py, so the release takes today's, and two things
must hold on the very frame stage 2 scores (W1's stage-1 top 500, omni's channels joined):

  served   the overlay's own booster (data/models/ranker_s2, ranker_v3frag_g_s2) scores the frame identically under
           the overlay's rank.py and today's: every one of its feature columns equal, and its predictions equal.
  s2o      today's rank.predict with S2o's managed artefact reproduces omni-full's `score_served` on the dev parity
           table (data/tmp/omnifull_20261120/ship/parity_dev.parquet).

Features are query-relative (over qid and (qid, formula)), so a sample of whole queries reads them exactly.

    python scripts/kaggle/s2o_parity.py read --src TREE --tag NAME [--queries 400]   # under PYTHONPATH=TREE
    python scripts/kaggle/s2o_parity.py compare
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
CANDS = DATA / "tmp/omnifull_20261120/readout/cands_omni-kin2.parquet"
PARITY = DATA / "tmp/omnifull_20261120/ship/parity_dev.parquet"
SERVED = DATA / "kaggle/casmi-overlay-v10-guided/data/models/ranker_s2"
S2O = DATA / "models/ranker_s2o_omnikin2"
OUT = DATA / "tmp/kaggle_20261121/s2o_parity"
SEED = 20261121


def sample(n: int) -> pl.DataFrame:
    qids = pl.scan_parquet(CANDS).select("qid").unique().sort("qid").collect()
    keep = qids.sample(n, seed=SEED)
    return pl.scan_parquet(CANDS).join(keep.lazy(), on="qid", how="semi").collect()


def read(src: Path, tag: str, n: int) -> None:
    import casmi.rank as rank

    if not Path(rank.__file__).resolve().is_relative_to(src.resolve()):
        raise SystemExit(f"casmi.rank imported from {rank.__file__}, not {src}")
    cands = sample(n)
    start = time.monotonic()
    x, names = rank.features(cands)
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    x.with_columns(cands["ik14"]).write_parquet(out / "features.parquet")
    preds = {"served": rank.predict(SERVED, cands)}
    if hasattr(rank, "load_boosters"):  # today's: the managed artefact path S2o needs
        preds["s2o"] = rank.predict(S2O, cands)
    cands.select("qid", "ik14", **{k: pl.Series(v) for k, v in preds.items()}).write_parquet(out / "predict.parquet")
    print(json.dumps({"tag": tag, "rank": rank.__file__, "rows": cands.height, "features": len(names),
                      "predicted": list(preds), "seconds": time.monotonic() - start}))


def boosters_features(model_dir: Path) -> list[str]:
    import lightgbm as lgb

    return lgb.Booster(model_file=str(sorted(model_dir.glob("fold*.txt"))[0])).feature_name()


def compare() -> None:
    keys = ["qid", "ik14"]
    old = pl.read_parquet(OUT / "overlay/features.parquet")
    new = pl.read_parquet(OUT / "today/features.parquet")
    served = boosters_features(SERVED)
    missing = {"overlay": [f for f in served if f not in old.columns], "today": [f for f in served if f not in new.columns]}
    shared = [f for f in served if f in old.columns and f in new.columns]
    j = old.select(*keys, *shared).join(new.select(*keys, *shared), on=keys, how="inner", suffix="_t", validate="1:1")
    diffs = {}
    for f in shared:
        a, b = j[f].to_numpy().astype(np.float64), j[f"{f}_t"].to_numpy().astype(np.float64)
        na = np.isnan(a) != np.isnan(b)
        d = np.abs(np.nan_to_num(a) - np.nan_to_num(b))
        if na.any() or d.max(initial=0) > 1e-6:
            diffs[f] = {"null_mismatch": int(na.sum()), "max_abs": float(d.max()), "rows_differ": int((d > 1e-6).sum())}
    po = pl.read_parquet(OUT / "overlay/predict.parquet")
    pt = pl.read_parquet(OUT / "today/predict.parquet")
    pp = po.join(pt, on=keys, suffix="_t", validate="1:1")
    par = pl.read_parquet(PARITY, columns=[*keys, "score_served"])
    ps = pt.join(par, on=keys, how="left", validate="1:1")
    report = {
        "rows": j.height, "served_features": len(served), "missing_features": missing, "differing_features": diffs,
        "served_predict_max_abs": float((pp["served"] - pp["served_t"]).abs().max()),
        "s2o_vs_score_served": {"matched": int(ps["score_served"].is_not_null().sum()),
                                "max_abs": float((ps["s2o"] - ps["score_served"]).abs().max())},
    }
    (OUT / "compare.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("read", "compare"))
    ap.add_argument("--src", type=Path)
    ap.add_argument("--tag")
    ap.add_argument("--queries", type=int, default=400)
    a = ap.parse_args()
    if a.stage == "read":
        read(a.src, a.tag, a.queries)
    else:
        compare()


if __name__ == "__main__":
    main()
