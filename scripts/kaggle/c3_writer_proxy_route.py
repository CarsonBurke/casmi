"""Build fresh blind formula menus for the measured FP16 ABSENT route."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.c3_issuance import acquire
from casmi.isoformer.c3_router_formula import predict
from scripts.editsearch.c3_w1_writer_issue import read, signed


def run(data: Path, route: Path, out: Path) -> None:
    score_proof = route.with_name("score.json")
    bound = signed(route, read(score_proof)["outputs"][route.name])
    q = pl.read_parquet(bound)
    physical = data / "tmp/iso_unified_20261124/w1-pair/shared/queries.parquet"
    store = data / "corpus/spectra_store"
    assets = data / "tmp/c3_formula_fit_20261125"
    index = data / "e2s/isomers"
    archived = data / "tmp/c3_open_20261126/w1/formula/ranks.parquet"
    archive_proof = archived.with_name("prediction.json")
    with usage.Scope() as scope:
        roster = pl.read_parquet(physical)
        domains = pl.read_parquet(store / "meta.parquet", columns=["domain"]).to_series().to_numpy()
        ce = np.load(store / "ce.npy", mmap_mode="r", allow_pickle=False)
        if not 0 < len(q) <= len(roster) // 5 or not acquire(q, roster, domains, ce)["admit"].all():
            raise ValueError("fresh writer requests exceed the signed safe top-fifth route")
        ranks = predict(q, store, assets / "fit", assets / "features", index)
        old = pl.read_parquet(signed(archived, read(archive_proof)["outputs"][archived.name]))
        menu_key = ["qid", "formula", "rank"]
        overlap = old.join(q.with_columns(pl.col("qid").cast(old.schema["qid"])).select("qid"), on="qid", how="semi")
        paired = ranks.join(overlap.select("qid").unique(), on="qid", how="semi")
        if not overlap.sort(menu_key).equals(paired.sort(menu_key)):
            raise ValueError("recomputed formula view changes on unchanged acquisitions")
        out.mkdir(parents=True)
        ranks.write_parquet(out / "ranks.parquet")
    info = receipt.receipt({"route": route, "router": score_proof, "physical": physical,
                             "formula_fit": assets / "fit/manifest.json", "features": assets / "features/manifest.json",
                             "index": index / "meta.json", "archived_formula": archive_proof}, {
                                 "queries": len(q), "formulas": len(ranks), "overlap_exact": len(overlap),
                                 "top5_prompts": ranks.filter(pl.col("rank") <= 5).height,
                                 "scope": scope.report(),
                             })
    info["outputs"] = {"ranks.parquet": receipt.file_digest(out / "ranks.parquet")}
    receipt.write(out / "ranks.json", info)
    print(info["config"], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "route", "out"):
        ap.add_argument(f"--{field}", type=Path, required=True)
    run(**vars(ap.parse_args()))


if __name__ == "__main__":
    main()
