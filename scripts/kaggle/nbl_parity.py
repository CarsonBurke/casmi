"""Does the S2o-nbL overlay serve what S2o-nbL was fit on? (CPU only.)

  analogs   the overlay's analogs.py (`kaggle/overlay_s2o`), in one withholding pass over omni-full's readout rows
            and analog search, reproduces both the served ana_* (the frozen stage 1's) and omni-full's anb_*
            (`data/tmp/omnifull_20261120/anb.parquet`, `analog_features(withhold_own=True)` at 05eb05e).

  ranker    the staged overlay's casmi.rank (the frozen tree with the patches) and S2o-nbL's managed boosters
            (`data/models/ranker_s2o_nbl_omnikin2`) reproduce omni-full's served score on whole sampled queries of
            its dev parity table (`parity_nbl_dev.parquet`: omni channels and anb_* beside omni-kin2's readout rows).
            Features are query-relative, so a sample of whole queries reads them exactly.

    python scripts/kaggle/nbl_parity.py analogs   # under PYTHONPATH=src:data/tmp/kaggle_20261121/nbl_parity/mod
    python scripts/kaggle/nbl_parity.py ranker    # under PYTHONPATH=data/kaggle/casmi-overlay-s2o-nbl/src

The patch is imported as `overlay_analogs` (a link to it under OUT/mod, on the path) so its pool's workers can import
it by name beside today's `casmi`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

M = Path("/home/marvin/Documents/repositories/casmi")
PATCH = Path(__file__).resolve().parents[2] / "kaggle/overlay_s2o/src/casmi/analogs.py"
S2 = M / "data/tmp/anatomy_20261120/s2/cands.parquet"  # served ana_* on the readout rows
ANB = M / "data/tmp/omnifull_20261120/anb.parquet"
ANALOGS = M / "data/eval_v2/analogs_k.parquet"
OUT = M / "data/tmp/kaggle_20261121/nbl_parity"
CANDS = M / "data/tmp/omnifull_20261120/readout/cands_omni-kin2.parquet"
PARITY = M / "data/tmp/omnifull_20261120/ship/parity_nbl_dev.parquet"
NBL = M / "data/models/ranker_s2o_nbl_omnikin2"
OVERLAY = M / "data/kaggle/casmi-overlay-s2o-nbl/src"
SEED = 20261121


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = a.astype(np.float64), b.astype(np.float64)
    both = ~np.isnan(a) & ~np.isnan(b)
    return {"null_disagree": int((np.isnan(a) != np.isnan(b)).sum()),
            "max_abs_diff": float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0,
            "unequal": int((a[both] != b[both]).sum())}


def analogs() -> None:
    from casmi.data.library import reference_structures
    from casmi.e2s.evaluate import W1_SHORT

    import overlay_analogs as patched

    assert Path(patched.__file__).resolve() == PATCH, patched.__file__
    served = pl.read_parquet(S2, columns=["qid", "ik14", *patched.FEATURES])
    cands = pl.read_parquet(W1_SHORT, columns=["qid", "ik14", "smiles"])
    anb = pl.read_parquet(ANB, columns=["qid", "ik14", *patched.WITHHELD])
    for t in (served, anb):
        assert t.height == cands.height and (t["qid"] == cands["qid"]).all() and (t["ik14"] == cands["ik14"]).all()
    mols = reference_structures(["mol_id", "smiles", "key"]).cast({"mol_id": pl.Int64})
    got = patched.analog_features(cands, pl.read_parquet(ANALOGS), mols, workers=5, withhold_own=True)
    assert (got["qid"] == cands["qid"]).all() and (got["ik14"] == cands["ik14"]).all()
    report = {"rows": got.height,
              **{f: compare(got[f].to_numpy(), served[f].to_numpy()) for f in patched.FEATURES},
              **{f: compare(got[f].to_numpy(), anb[f].to_numpy()) for f in patched.WITHHELD}}
    # omni-full's count: 1,031 rows whose ana_max the withholding changes
    report["rows_ana_max_changed"] = int(((got["ana_max"] != got["anb_max"]).fill_null(True)
                                          & got["ana_max"].is_not_null()).sum())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analogs.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def ranker(n: int = 400) -> None:
    import casmi.rank as rank

    if not Path(rank.__file__).resolve().is_relative_to(OVERLAY):
        raise SystemExit(f"casmi.rank imported from {rank.__file__}, not the staged overlay {OVERLAY}")
    keys = ["qid", "ik14"]
    keep = pl.scan_parquet(PARITY).select("qid").unique().sort("qid").collect().sample(n, seed=SEED)
    parity = pl.scan_parquet(PARITY).join(keep.lazy(), on="qid", how="semi").collect()
    withheld = [c for c in parity.columns if c.startswith("anb_")]
    cands = (pl.scan_parquet(CANDS).join(keep.lazy(), on="qid", how="semi").collect()
             .join(parity.select(*keys, *withheld), on=keys, how="left", validate="1:1", maintain_order="left"))
    assert cands.height == parity.height, (cands.height, parity.height)
    # the managed boosters, and the stage-2 directory the overlay serves them from (submit.py's --ranker-s2 default)
    models = {"managed": NBL, "staged": OVERLAY.parent / "data/models/ranker_s2"}
    got = cands.select(*keys, **{k: pl.Series(rank.predict(d, cands)) for k, d in models.items()})
    j = got.join(parity.select(*keys, "score_served"), on=keys, validate="1:1")
    report = {"rank": rank.__file__, "models": {k: str(d) for k, d in models.items()}, "queries": n, "rows": j.height,
              "withheld_columns": withheld, "matched": int(j["score_served"].is_not_null().sum()),
              **{k: compare(j[k].to_numpy(), j["score_served"].to_numpy()) for k in models}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ranker.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["analogs", "ranker"])
    {"analogs": analogs, "ranker": ranker}[ap.parse_args().check]()


if __name__ == "__main__":
    main()
