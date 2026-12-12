"""Bind independent physical readouts and cached structures to the signed offer union."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from casmi.chem import morgan_cache
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.discovery import arbitrate as base
from scripts.posterior.prepare import CANON, INPUTS, SCORE, SPLIT, TEST

WRITER_FP = "0c07d92e275630ecaf56c5e4f0ea6e81de676d77221f64b58e387e60ebad6dd3"
SPEC = ("s_ret", "log_p_ppm", "log_p_iso", "log_L_E", "delta_ll_E")


def inputs():
    root = base.DATA / "tmp"

    def read(path, cols):
        return pl.read_parquet(checked(root / path, INPUTS[path]), columns=cols)

    receipt = json.loads(checked(base.WRITER / "receipt.json", base.RELEASE).read_bytes())

    def offered(name, cols):
        return pl.read_parquet(checked(base.WRITER / name, receipt["outputs"][name]["sha256"]), columns=cols)

    counts = offered("counts.parquet", ["molecule_id", "count"])
    entries = offered("offers.parquet", ["molecule_id", "metric_key", "rank", "formula"])
    path = checked(base.ROOT / "raw-v5-features.npy", WRITER_FP)
    cached = np.load(path, allow_pickle=False)
    for name, col in [("key", "metric_key"), ("molecule_id", "molecule_id"), ("rank", "rank")]:
        require(
            np.array_equal(cached[name], entries[col].to_numpy().astype(cached[name].dtype)),
            "changed fingerprint key",
        )
    first = read(CANON, ["uid", "metric_key", "mk", "score", "is_alt_precursor_hyp"]).filter(
        is_alt_precursor_hyp=0
    )
    admitted = set(counts["molecule_id"])
    ids = pl.Series("uid", sorted(u for u in first["uid"].unique() if base.opaque(u) in admitted))
    require(len(ids) == 845, "wrong population")
    writer = base.bind_writer(ids, counts, entries)
    primary = first.filter(pl.col("uid").is_in(ids.implode()))
    keys, d = base.design(ids, primary.select("uid", "mk", "score"), writer)
    union = pl.DataFrame({"uid": ids.gather(d.owner[d.retain]), "mk": keys[d.retain]}).with_row_index("slot")
    require(len(union) == 34615 and len(keys) == 429665, "changed union")
    reps = (
        primary.join(union, on=["uid", "mk"], how="semi")
        .sort(["uid", "mk", "score", "metric_key"], descending=[False, False, True, False])
        .unique(["uid", "mk"], keep="first")
        .rename({"uid": "query_id"})
    )
    key = ["query_id", "metric_key"]
    raw = read(f"{SPLIT}/{TEST}/assembled_candidates.parquet", key + ["formula", "smiles", *SPEC[:3]])
    engine = read(f"{SCORE}/oof_{TEST}.parquet", key + list(SPEC[3:]))
    bound = (
        reps.join(raw, on=key, how="left", validate="1:1")
        .join(engine, on=key, how="left", validate="1:1")
        .rename({"query_id": "uid"})
    )
    proposed = writer.with_columns(writer_formula=entries["formula"]).with_row_index("wrow")
    frame = (
        union.join(bound, on=["uid", "mk"], how="left", validate="1:1")
        .join(proposed, on=["uid", "mk"], how="left", validate="1:1")
        .sort("slot")
    )
    require(
        np.array_equal(frame["score"].to_numpy(), d.base[d.retain], equal_nan=True),
        "changed search representative",
    )
    require(
        np.array_equal(1 / frame["writer_rank"].to_numpy().astype(float), d.writer[d.retain], equal_nan=True),
        "changed writer order",
    )
    require(np.isfinite(bound.select(SPEC).to_numpy()).all(), "missing physical scores")
    return ids, d, keys, frame, cached


if __name__ == "__main__":
    _, d, _, tab, _ = inputs()
    search = tab.filter(pl.col("score").is_not_null())
    exclusive = tab.filter(pl.col("writer_rank").is_null())
    cache = morgan_cache()
    for name, sub in (("exclusive", exclusive), ("search", search)):
        names = sub["smiles"].unique()
        known = cache.found(names)
        print(
            name,
            len(sub),
            len(names),
            len(known),
            "missing formula",
            sub["formula"].fill_null("").eq("").sum(),
        )
    print("shared formula mismatch", tab.filter(pl.col("formula") != pl.col("writer_formula")).height)
    for k in SPEC:
        values = search[k].to_numpy()
        print(k, np.quantile(values, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]))
    print(process())
