"""S1-B's gate 1 (registered in the s1-b-bag-model pre-registration): db spectrum information on omnirow's np500
pools, read with casmi.eval.spectrum_info as omnirow read f844f216's 1.30. That read keeps the rows with pool "db"
plus the truths, left-joins each read's joint_mean, and takes spectrum_information(right, permuted).
Arms come from data/tmp/inverse2_20261121/s1b/np500/<arm>/inverse{,_perm}.parquet (np500.sh); f844 is omnirow's own.
Paired reads use compare() (median with a 95% bootstrap, mean +- se, share positive, n) for each bag arm against
ctrl, f844 and dens, and for S1-P against f844. A single-scan placebo (np500 queries with one spectrum) is read beside it.
Gate: a bag arm passes if its paired mean over ctrl has its 95% interval above 0 (stricter than the registered 90%).
usage: gate1.py OUT_JSON [ARM ...]   (run with the main checkout's src on PYTHONPATH)"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.spectrum_info import compare, spectrum_information, summarise

R = Path("/home/marvin/Documents/repositories/casmi/data/tmp")
NP500 = R / "verifier_20261122/np500"
ARMS = R / "inverse2_20261121/s1b/np500"


def info(d: Path, rows: pl.DataFrame) -> pl.DataFrame:
    reads = []
    for v in ("", "_perm"):
        s = pl.read_parquet(d / f"inverse{v}.parquet", columns=["qid", "ik14", "joint_mean"]).with_columns(
            pl.col("qid").cast(pl.UInt32)).rename({"joint_mean": "score"})
        reads.append(rows.join(s, on=["qid", "ik14"], how="left", maintain_order="left"))
    return spectrum_information(*reads, "score")


if __name__ == "__main__":
    out, arms = Path(sys.argv[1]), sys.argv[2:] or ["s1-p", "ctrl", "dens", "cond", "peaks"]
    rows = (pl.read_parquet(NP500 / "rows.parquet", columns=["qid", "ik14", "pool", "is_true"])
            .with_columns(pl.col("qid").cast(pl.UInt32)).filter((pl.col("pool") == "db") | pl.col("is_true")))
    n_spec = pl.read_parquet(NP500 / "queries.parquet").select(
        pl.col("qid").cast(pl.UInt32), n_spectra=pl.col("spectra").list.len())
    got = {"f844": info(NP500, rows)}
    for a in arms:
        if (ARMS / a / "inverse_perm.parquet").exists():
            got[a] = info(ARMS / a, rows)
    report = {"arms": {a: summarise(i["spectrum"].to_numpy()) | {"right": summarise(i["right"].to_numpy()),
                                                                 "permuted": summarise(i["permuted"].to_numpy())}
                       for a, i in got.items()}}
    pairs = [("s1-p", "f844"), ("ctrl", "f844"), ("dens", "ctrl")] + [
        (b, r) for b in ("cond", "peaks") for r in ("ctrl", "dens", "f844")]
    report["paired"] = {f"{a}-{b}": compare(got[a], got[b]) for a, b in pairs if a in got and b in got}
    single = n_spec.filter(pl.col("n_spectra") == 1)["qid"].implode()
    report["single_scan_placebo"] = {
        f"{a}-dens": compare(got[a].filter(pl.col("qid").is_in(single)), got["dens"].filter(pl.col("qid").is_in(single)))
        for a in ("cond", "peaks") if a in got and "dens" in got}
    # by the query's scan count: a bag effect belongs to multi-scan queries (1; 2-4, within training's bags; >4, split)
    band = {"1": pl.col("n_spectra") == 1, "2-4": pl.col("n_spectra").is_between(2, 4), ">4": pl.col("n_spectra") > 4}
    report["by_scans"] = {f"{a}-{b}@{k}": compare(*(got[x].filter(pl.col("qid").is_in(n_spec.filter(e)["qid"].implode()))
                                                     for x in (a, b)))
                          for a, b in pairs if a in got and b in got for k, e in band.items()}
    report["n_spectra"] = {k: n_spec.filter(e).height for k, e in band.items()}
    out.write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report, indent=1, default=float))
