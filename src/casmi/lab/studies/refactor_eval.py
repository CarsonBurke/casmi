"""Paired, fixed-shortlist readouts for the November 6 architectural program.

This consumer deliberately leaves the historical PoE fitting and baseline intact.
Every feature table must cover the complete frozen shortlist with finite values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.studies.poe import FOLDS, QUERIES, SHORT, readout

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "data/tmp/poe_20261105"
ROUTE_DROP = ["generated", "guided", "edit_kind", "guided_kind", "seed_", "n_routes"]


def query_table() -> pl.DataFrame:
    """Exactly the query order used when saving historical PoE reciprocal ranks."""
    return (pl.read_parquet(QUERIES).with_columns(pl.col("wh").fill_null(0.0))
            .join(pl.read_parquet(FOLDS), on="qid", how="inner", validate="1:1").sort("qid"))


def validate_extra(path: Path, keys: pl.DataFrame | None = None) -> dict:
    """Reject partial coverage, duplicate keys, collisions, missing and nonfinite evidence."""
    if keys is None:
        keys = pl.read_parquet(SHORT, columns=["qid", "ik14"])
    x = pl.read_parquet(path)
    cols = [c for c in x.columns if c not in ("qid", "ik14")]
    if not cols:
        raise ValueError(f"{path}: no evidence columns")
    existing = set(pl.read_parquet_schema(SHORT))
    if set(cols) & existing:
        raise ValueError(f"{path}: collides with shortlist columns {set(cols) & existing}")
    if x.height != keys.height or x.unique(["qid", "ik14"]).height != keys.height:
        raise ValueError(f"{path}: incomplete or duplicate keys")
    if keys.join(x.select("qid", "ik14"), on=["qid", "ik14"], how="anti").height:
        raise ValueError(f"{path}: key set differs from shortlist")
    if any(not x[c].dtype.is_numeric() or x[c].null_count() or not x[c].is_finite().all() for c in cols):
        raise ValueError(f"{path}: evidence must be numeric, finite and non-null")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "rows": x.height, "columns": cols, "sha256": digest}


def paired(q: pl.DataFrame, rr: np.ndarray, ref: np.ndarray) -> dict:
    """Exactly 2,000 query-stratified paired draws, including cell-level intervals."""
    if rr.shape != (q.height,) or ref.shape != rr.shape or not np.isfinite(rr).all() or not np.isfinite(ref).all():
        raise ValueError("OOF reciprocal ranks do not match the frozen query order")
    if ((rr < 0) | (rr > 1)).any() or ((ref < 0) | (ref > 1)).any():
        raise ValueError("invalid reciprocal rank")
    result = readout(q, rr, ref, nboot=2000)
    for cell, info in result["cells"].items():
        mask = ((q["pool"] + "/" + q["cls"]) == cell).to_numpy()
        qc = q.filter(mask)
        mass = qc["wh"].sum()
        qc = qc.with_columns(wh=pl.col("wh") / mass)
        cr = readout(qc, rr[mask], ref[mask], nboot=2000, lb=False)
        info["delta_ci90"] = cr["delta_ci90"]
        info["n"] = int(mask.sum())
    result["nboot"] = 2000
    result["scope"] = "fixed A3 shortlist; 5-fold OOF; expected-tie RR@25; 78/22 NP clearing"
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oof", type=Path, required=True)
    ap.add_argument("--protocol", choices=["full", "route_free"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", type=Path, nargs="*", default=[])
    args = ap.parse_args()
    q = query_table()
    ref = BASE / ("poe_v2_oof_0.03.npy" if args.protocol == "full" else "abl_gen_oof_0.03.npy")
    result = paired(q, np.load(args.oof), np.load(ref))
    result.update(protocol=args.protocol, oof=str(args.oof), reference=str(ref),
                  extra=[validate_extra(p) for p in args.extra],
                  qid_sha256=hashlib.sha256(q["qid"].to_numpy().tobytes()).hexdigest())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("headline", "delta", "delta_ci90", "lb_mix")}))


if __name__ == "__main__":
    main()
