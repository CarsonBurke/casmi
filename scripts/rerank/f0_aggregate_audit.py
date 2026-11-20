"""Price exact f0 condition reuse and test cached single-view background proxies."""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from scripts.rerank.f0_centre import KEY, MANIFEST, fit_centres, verified_background

OUT = Path("data/tmp/f0_centre_20261119")
FRONTIER = OUT / "frontier"
SHAPES = ((24, 128, 512), (40, 96, 384), (64, 48, 192), (96, 24, 96))
CONTROLS = (
    (MANIFEST / "f0_step4737/view_ll.parquet", "f0_ll"),
    (Path("data/tmp/rerank_20261119/listed_placebo/scoring/f_results.parquet"), "new_f"),
    (Path("data/tmp/toys_20261119/astra/challenge_f0_placement/displacement/placebo/scoring/f_results.parquet"), "new_f"),
    (FRONTIER / "scoring/f_results.parquet", "new_f"),
)


def conditions(out: Path) -> pl.DataFrame:
    f = out / "frontier/scoring/f"
    rows = np.load(f / "corpus_scan_ids.npy")
    packed = f / "spectra"

    def read(name):
        return np.load(packed / f"{name}.npy", mmap_mode="r")

    fixed = np.column_stack([read(x) for x in ("lib_id", "domain_id", "adduct_id", "charge", "carrier_mass", "carrier_h")])
    ce = read("ce")
    exact = np.column_stack([fixed, read("precursor_mz"), ce])
    coarse = np.column_stack([fixed, np.floor((ce + 5) / 10)])
    ids = {}
    for name, a in (("exact", exact), ("coarse", coarse)):
        a[np.isnan(a)] = -np.inf
        ids[name] = np.unique(a, axis=0, return_inverse=True)[1]
    # A bank scan absent from the frontier pack gets a distinct conservative signature.
    bank = pl.read_parquet(out / "bank.parquet").select("spectrum_row").unique()
    t = pl.DataFrame({"spectrum_row": rows, **ids}).cast({"spectrum_row": bank.schema["spectrum_row"]})
    return bank.join(t, on="spectrum_row", how="left", validate="1:1").with_columns(
        pl.col("exact", "coarse").fill_null(-1 - pl.col("spectrum_row").cast(pl.Int64)))


def missing_requests(out: Path) -> tuple[pl.DataFrame, list[dict]]:
    req = pl.scan_parquet(out / "f_requests.parquet").select(
        *KEY, pl.col("f0_ll").is_finite().fill_null(False).alias("preexisting"))
    remaining = req.filter(~pl.col("preexisting")).select(KEY).collect()
    reuse = [{"ledger": "initial cache joins", "reused": req.select(pl.col("preexisting").sum()).collect().item()}]
    for path, field in CONTROLS:
        cached = (pl.scan_parquet(path).filter(pl.col(field).is_finite())
                  .select(pl.col(x).cast(pl.Int64) for x in KEY))
        next_remaining = remaining.lazy().join(cached, on=KEY, how="anti").collect()
        reuse.append({"ledger": str(path), "reused": len(remaining) - len(next_remaining)})
        remaining = next_remaining
    return remaining, reuse


def floors(requests: pl.DataFrame, condition: pl.DataFrame, out: Path) -> list[dict]:
    cols = pl.scan_parquet(MANIFEST / "structures.parquet").select(pl.col("sid").cast(pl.Int64), "n_atoms").unique("sid")
    formula = pl.scan_parquet(out / "bank.parquet").select("spectrum_row", "adduct_id")
    by_graph = (requests.lazy().join(condition.lazy().cast({"spectrum_row": pl.Int64}), on="spectrum_row", validate="m:1")
                .join(formula.cast({"spectrum_row": pl.Int64}), on="spectrum_row", validate="m:1")
                .group_by("sid").agg(views=pl.len(), exact=pl.col("exact").n_unique(),
                                     coarse=pl.col("coarse").n_unique(), adducts=pl.col("adduct_id").n_unique())
                .join(cols, on="sid", how="left", validate="1:1")
                .with_columns(bucket=pl.when(pl.col("n_atoms") <= 24).then(24)
                              .when(pl.col("n_atoms") <= 40).then(40).when(pl.col("n_atoms") <= 64).then(64)
                              .when(pl.col("n_atoms") <= 96).then(96).otherwise(0))
                .group_by("bucket").agg(pl.len().alias("graphs"), pl.col("views", "exact", "coarse", "adducts").sum())
                .sort("bucket").collect())
    reference = json.loads((out / "frontier/scoring/gpu.json").read_text())["result"]["buckets"]
    result = []
    for row, (bucket, gcap, vcap), saved in zip(by_graph.to_dicts(), SHAPES, reference, strict=True):
        if row["bucket"] != bucket:
            raise ValueError("unexpected f0 graph bucket")
        floor = {k: ceil(max(row["graphs"] / gcap, row[k] / vcap)) * saved["gpu_ms_median"] / 1000
                 for k in ("views", "exact", "coarse", "adducts")}
        result.append(row | {"ideal_gpu_s": floor})
    return result


def proxy(conditions: pl.DataFrame, out: Path) -> dict:
    groups, scores = verified_background(out / "frontier")
    exact = fit_centres(groups, scores)
    found = (groups.join(scores, on=KEY, how="left", validate="m:1")
             .join(conditions.cast({"spectrum_row": pl.Int64}), on="spectrum_row", how="left", validate="m:1")
             .with_columns(pl.col("exact", "coarse").fill_null(-1 - pl.col("spectrum_row")),
                           whole=pl.lit(0)))
    cell = ["sid", "formula", "adduct_id"]
    report = {}
    for name in ("exact", "coarse", "whole"):
        readable = found.filter(pl.col("f0_ll").is_finite())
        # Acquisition choice is fixed by bank row ID, independent of predicted values.
        approximate = readable.with_columns(
            f0_ll=pl.col("f0_ll").sort_by("spectrum_row").first().over(*cell, name)
        )
        projected = approximate.select(*KEY, "f0_ll").unique()
        if projected.select(pl.struct(KEY).is_duplicated().any()).item():
            raise ValueError("incompatible grouping for a physical pair")
        approx_centres = fit_centres(groups, projected)
        both = exact.join(approx_centres.select(*cell, centre_proxy="centre"), on=cell, validate="1:1").drop_nulls(
            ["centre", "centre_proxy"])
        err = (both["centre"] - both["centre_proxy"]).abs()
        report[name] = dict(
            supported_cells=len(both), physical_reads=len(readable),
            representative_reads=readable.select(*cell, name).n_unique(),
            max=float(err.max()), p99=float(err.quantile(.99)), median=float(err.median()),
            failures=int((err > .006).sum()))
    return report


def peak_compression(out: Path) -> dict:
    import torch

    f = out / "frontier/scoring/f"
    s = f / "spectra"
    receipt = json.loads((f / "prepare.json").read_text())
    cache = torch.load(f / "acquisition.pt", map_location="cpu", weights_only=True)
    if cache["checkpoint"] != receipt["checkpoint"]:
        raise ValueError("the cached peak noise belongs to another f0 checkpoint")
    ids = cache["ids"].numpy()
    raw = np.load(f / "corpus_scan_ids.npy")
    if not np.array_equal(ids, np.arange(len(raw))):
        raise ValueError("unexpected acquisition-cache row order")
    bank = conditions(out).join(
        pl.read_parquet(out / "bank.parquet", columns=["spectrum_row", "formula"]),
        on="spectrum_row", validate="1:1")
    off = np.load(s / "off.npy")
    mz = np.load(s / "mz.npy", mmap_mode="r")
    w = np.load(s / "w.npy", mmap_mode="r")
    selected = np.flatnonzero(np.isin(raw, bank["spectrum_row"].to_numpy()))
    n = np.diff(off)[selected]
    peak = np.arange(n.sum()) + np.repeat(off[selected] + n - np.cumsum(n), n)
    scan = np.repeat(selected, n)
    t = cache["noise"].detach().float().numpy()[scan, peak - off[scan]]
    compact = pl.DataFrame({"spectrum_row": raw[selected], "compact": selected}).cast(
        {"spectrum_row": bank.schema["spectrum_row"]}).join(bank, on="spectrum_row", validate="1:1").sort("compact")
    keys = pl.DataFrame({"formula": np.repeat(compact["formula"].to_numpy(), n),
                         "condition": np.repeat(compact["exact"].to_numpy(), n), "mz": mz[peak],
                         "t": t, "w": w[peak]})
    base = keys.select(pl.struct("formula", "condition", "mz", "t").n_unique()).item()
    width = .003
    bounded = (keys.with_columns(bin=pl.col("t").cast(pl.Float64).floordiv(width).cast(pl.Int64))
               .group_by("formula", "condition", "mz", "bin").agg(spread=pl.col("t").max() - pl.col("t").min()))
    norm = keys.with_columns(scan=pl.Series(scan)).group_by("scan").agg(pl.col("w").sum())["w"].max()
    return {"scans": len(selected), "peak_observations": len(keys), "exact_groups": base,
            "bounded_groups": len(bounded), "max_logit_spread": bounded["spread"].max(),
            "mean_error_bound": float(norm * bounded["spread"].max()),
            "max_original_weight_total": norm}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peak-compression", action="store_true")
    args = parser.parse_args()
    if args.peak_compression:
        with usage.Scope() as scope:
            result = peak_compression(OUT)
        result["scope"] = scope.report()
        (OUT / "aggregate_peak_bound.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return
    with usage.Scope() as scope:
        c = conditions(OUT)
        remaining, reuse = missing_requests(OUT)
        result = {"reuse": reuse, "remaining": len(remaining), "buckets": floors(remaining, c, OUT),
                  "frontier_proxy": proxy(c, OUT)}
    result["scope"] = scope.report()
    (OUT / "aggregate_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
