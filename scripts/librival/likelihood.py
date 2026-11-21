"""Fit conditional same-identity versus same-formula isomer evidence on matched spectral pairs."""

from __future__ import annotations

import argparse
import json
import mmap
from pathlib import Path
from zlib import crc32

import lightgbm as lgb
import numpy as np
import polars as pl
from numba import njit, prange
from scipy.optimize import minimize_scalar
from scipy.special import expit

from casmi import usage
from casmi.receipt import file_digest
from casmi.spectral import entropy_similarity

SPECTRAL = ("entropy", "fragment_entropy", "query_coverage", "reference_coverage", "shared_cosine", "shared_count")
ACQUISITION = ("q_domain", "r_domain", "ce_match", "q_accurate", "r_accurate", "q_peak_bin", "r_peak_bin")
CONDITION = ("q_domain", "r_domain", "ce_match", "q_accurate", "r_accurate")
MIN_FORMULAS = 12


@njit(cache=True)
def gather_peaks(rows, off, mz, intensity):
    """Copy selected scan rows once, in physical order, out of the shared mmap."""
    compact_off = np.empty(len(rows) + 1, np.int64)
    compact_off[0] = 0
    for j, row in enumerate(rows):
        compact_off[j + 1] = compact_off[j] + off[row + 1] - off[row]
    compact_mz = np.empty(compact_off[-1], mz.dtype)
    compact_it = np.empty(compact_off[-1], intensity.dtype)
    for j, row in enumerate(rows):
        start, stop = compact_off[j], compact_off[j + 1]
        compact_mz[start:stop] = mz[off[row]:off[row + 1]]
        compact_it[start:stop] = intensity[off[row]:off[row + 1]]
    return compact_off, compact_mz, compact_it


@njit(cache=True)
def fragment_overlap(ma, ia, mb, ib, tol_da, tol_ppm):
    """Mass overlap and relative intensities on shared aligned fragments."""
    i, j, n = 0, 0, 0
    qa, rb, xy, xx, yy = 0.0, 0.0, 0.0, 0.0, 0.0
    while i < len(ma) and j < len(mb):
        tol = max(tol_da, tol_ppm * ma[i] * 1e-6)
        d = ma[i] - mb[j]
        if d < -tol:
            i += 1
        elif d > tol:
            j += 1
        else:
            x, y = float(ia[i]), float(ib[j])
            qa += x
            rb += y
            xy += np.sqrt(x * y)
            xx += x
            yy += y
            n += 1
            i += 1
            j += 1
    qtotal, rtotal = ia.sum(), ib.sum()
    return (qa / qtotal if qtotal > 0 else 0.0, rb / rtotal if rtotal > 0 else 0.0,
            xy / np.sqrt(xx * yy) if xx > 0 and yy > 0 else 0.0, n)


@njit(cache=True, parallel=True)
def similarities(qa, rb, fine, off, mz, intensity, precursor):
    out = np.empty((len(qa), 6), np.float32)
    for j in prange(len(qa)):
        a, b = qa[j], rb[j]
        ma, ia = mz[off[a]:off[a + 1]], intensity[off[a]:off[a + 1]]
        mb, ib = mz[off[b]:off[b + 1]], intensity[off[b]:off[b + 1]]
        an = np.searchsorted(ma, precursor[a] - 1.6)
        bn = np.searchsorted(mb, precursor[b] - 1.6)
        tol_da, tol_ppm = (0.01, 10.0) if fine[j] else (0.3, 0.0)
        out[j, 0] = entropy_similarity(ma, ia, mb, ib, tol_da, tol_ppm)
        ma, ia, mb, ib = ma[:an], ia[:an], mb[:bn], ib[:bn]
        out[j, 1] = entropy_similarity(ma, ia, mb, ib, tol_da, tol_ppm)
        out[j, 2], out[j, 3], out[j, 4], out[j, 5] = fragment_overlap(ma, ia, mb, ib, tol_da, tol_ppm)
    return out


def pair_features(frame: pl.DataFrame, store: Path) -> tuple[pl.DataFrame, dict]:
    """Compute each physical scan pair once, even when reused in different matched contrasts."""
    pair = frame.select("qrow", "rrow", "q_accurate", "r_accurate").unique().sort("qrow", "rrow")
    qa, rb = pair["qrow"].to_numpy(), pair["rrow"].to_numpy()
    rows = np.union1d(qa, rb)
    off = np.load(store / "peak_off.npy", mmap_mode="r")
    mz = np.load(store / "mz.npy", mmap_mode="r")
    intensity = np.load(store / "intensity.npy", mmap_mode="r")
    # Coarse estimates below account for touched scan bytes. Read the store in ascending address order.
    for mapping in (mz, intensity):
        mapping._mmap.madvise(mmap.MADV_RANDOM)
    compact_off, compact_mz, compact_it = gather_peaks(rows, off, mz, intensity)
    prec = pl.read_parquet(store / "meta.parquet", columns=["precursor_mz"])["precursor_mz"].gather(rows).to_numpy()
    fine = pair.select(pl.col("q_accurate") & pl.col("r_accurate")).to_series().to_numpy()
    x = similarities(np.searchsorted(rows, qa), np.searchsorted(rows, rb), fine, compact_off, compact_mz, compact_it, prec)
    features = pair.hstack(pl.DataFrame(x, schema=SPECTRAL, orient="row"))
    return frame.join(features, on=["qrow", "rrow", "q_accurate", "r_accurate"], validate="m:1", maintain_order="left"), {
        "physical_pairs": len(pair), "physical_scans": len(rows), "peak_bytes_floor": compact_mz.nbytes + compact_it.nbytes,
    }


def design(frame: pl.DataFrame) -> np.ndarray:
    return frame.select(SPECTRAL + ACQUISITION).to_numpy().astype(np.float32)


def match_balance(frame: pl.DataFrame) -> None:
    # Metadatum balance follows from within-contrast matching. Confirm artifact semantics
    # before interpreting balanced-prior logits as conditional density ratios.
    columns = (*ACQUISITION, "adduct", "qrow", "qlib", "rlib", "formula")
    mass = frame.group_by("contrast").agg(
        *[pl.col(c).n_unique().alias(c) for c in columns],
        yes=pl.col("weight").filter("truth").sum(), no=pl.col("weight").filter(~pl.col("truth")).sum(),
        positives=pl.col("truth").sum(),
    )
    if not len(mass) or not np.allclose(mass["yes"].to_numpy(), mass["no"].to_numpy(), rtol=1e-6, atol=0):
        raise ValueError("each acquisition-matched contrast needs equal positive and negative weight")
    if (mass["positives"] != 1).any() or mass.select(pl.any_horizontal(pl.col(c) != 1 for c in columns)).to_series().any():
        raise ValueError("contrast mismatches query scan or acquisition, or lacks one same-identity example")


def fit(frame: pl.DataFrame, threads: int) -> tuple[lgb.Booster, float, pl.DataFrame, dict]:
    match_balance(frame)
    folds = frame["formula"].unique().to_frame().with_columns(
        fold=pl.col("formula").map_elements(lambda f: crc32(f.encode()) % 10, return_dtype=pl.Int64)
    )
    frame = frame.join(folds, on="formula", validate="m:1", maintain_order="left")
    train = frame.filter(pl.col("fold") >= 2)
    calibration = frame.filter(pl.col("fold") == 1)
    test = frame.filter(pl.col("fold") == 0)
    support = train.group_by(CONDITION).agg(pl.col("formula").n_unique().alias("n_formula")).filter(
        pl.col("n_formula") >= MIN_FORMULAS
    )
    if min(len(train), len(calibration), len(test), len(support)) == 0:
        raise ValueError("formula partitions or pooled acquisition support are empty")
    data = lgb.Dataset(
        design(train), label=train["truth"].to_numpy(), weight=train["weight"].to_numpy() / train["weight"].mean(),
        feature_name=list(SPECTRAL + ACQUISITION), categorical_feature=["q_domain", "r_domain", "ce_match"],
    )
    booster = lgb.train(
        {"objective": "binary", "learning_rate": 0.04, "num_leaves": 15, "min_data_in_leaf": 80,
         "num_threads": threads, "seed": 0, "verbosity": -1, "force_col_wise": True},
        data, num_boost_round=300,
    )

    def logits(t):
        z = booster.predict(design(t), raw_score=True, num_threads=threads)
        return np.where(t.join(support, on=list(CONDITION), how="left", maintain_order="left")["n_formula"].is_not_null(), z, 0.0)

    z = logits(calibration)
    y, w = calibration["truth"].to_numpy(), calibration["weight"].to_numpy()

    def loss(scale):
        return float(np.average(np.logaddexp(0.0, (1 - 2 * y.astype(np.int8)) * scale * z), weights=w))

    scale = float(minimize_scalar(loss, bounds=(0.05, 4.0), method="bounded").x)
    z = logits(test) * scale
    w, y = test["weight"].to_numpy(), test["truth"].to_numpy()
    p = expit(z)
    t = test.with_columns(log_lr=pl.Series(z))
    # Within exact contrast, inspect discrimination while holding acquisition and the query fixed.
    comparison = t.with_columns(
        pos=pl.col("log_lr").filter("truth").first().over("contrast"),
        entropy_pos=pl.col("fragment_entropy").filter("truth").first().over("contrast"),
    ).filter(~pl.col("truth"))
    pair_w = comparison["weight"].to_numpy()
    error = {}
    for name, positive in (("log_lr", "pos"), ("fragment_entropy", "entropy_pos")):
        delta = comparison[positive].to_numpy() - comparison[name].to_numpy()
        error[name] = float(np.average((delta < 0) + 0.5 * (delta == 0), weights=pair_w))
    return booster, scale, support, {
        "train_rows": len(train), "calibration_rows": len(calibration), "test_rows": len(test),
        "train_formulas": train["formula"].n_unique(), "test_formulas": test["formula"].n_unique(),
        "supported_conditions": len(support), "scale": scale,
        "weighted_test_cross_entropy": float(np.average(np.logaddexp(0.0, (1 - 2 * y.astype(np.int8)) * z), weights=w)),
        "weighted_brier": float(np.average((p - y) ** 2, weights=w)),
        "weighted_pair_error": error,
        "truth_lr_gt_10": float(np.average(z[y] > np.log(10.0), weights=w[y])),
        "rival_lr_gt_10": float(np.average(z[~y] > np.log(10.0), weights=w[~y])),
    }


def score(frame: pl.DataFrame, model: lgb.Booster, scale: float, support: pl.DataFrame, threads: int) -> pl.DataFrame:
    # Average LR across reference collections within a query scan with opportunities, then over those scans.
    # The mixture is order-independent and does not multiply evidence from correlated replicates.
    joined = frame.join(support, on=list(CONDITION), how="left", validate="m:1", maintain_order="left")
    raw = model.predict(design(joined), raw_score=True, num_threads=threads) * scale
    return (joined.with_columns(log_lr=pl.when(pl.col("n_formula").is_not_null()).then(pl.Series(raw)).otherwise(0.0))
            .group_by("li", "key_id", "qrow").agg(lr=pl.col("log_lr").exp().mean(),
                                                  n_supported=pl.col("n_formula").is_not_null().sum())
            .group_by("li", "key_id").agg(lib_lr=pl.col("lr").mean().log().cast(pl.Float32),
                                          n_supported=pl.col("n_supported").sum())
            .filter(pl.col("n_supported") > 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--opportunities", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.threads <= 8:
        parser.error("--threads must be within [1, 8]")
    args.out.mkdir(parents=True, exist_ok=True)
    training = args.opportunities / "train_opportunities.parquet"
    bench = args.opportunities / "bench_opportunities.parquet"
    library = args.data / "library"
    lst = args.data / "libmatch/lists/bench_rivals_v2/meta.parquet"
    with usage.Scope(whole=True) as scope:
        train_features, train_read = pair_features(pl.read_parquet(training), library / "spectra_store")
        model, scale, support, test_report = fit(train_features, args.threads)
        del train_features
        model.save_model(str(args.out / "likelihood.txt"))
        support.write_parquet(args.out / "support.parquet")
        eval_features, eval_read = pair_features(pl.read_parquet(bench), library / "spectra_store")
        scores = score(eval_features, model, scale, support, args.threads)
        keys = pl.read_parquet(library / "structures.parquet", columns=["key"])["key"].unique().sort()
        meta = pl.read_parquet(lst, columns=["list_id", "qid"]).rename({"list_id": "li"})
        scores = (scores.with_columns(key=keys.gather(scores["key_id"]))
                  .join(meta.cast({"li": scores.schema["li"]}), on="li", validate="m:1")
                  .select(pl.col("qid").cast(pl.UInt32), "key", "lib_lr", "n_supported").sort("qid", "key"))
        scores.select("qid", "key", "lib_lr").write_parquet(args.out / "bench_lr.parquet")
        report = {"validation": test_report, "train_read": train_read, "eval_read": eval_read,
                  "eval_candidates": len(scores), "eval_queries": scores["qid"].n_unique(),
                  "eval_supported_opportunities": int(scores["n_supported"].sum()),
                  "inputs": {str(p): file_digest(p) for p in (training, bench, lst, library / "library.json", Path(__file__))}}
    report["usage"] = scope.report()
    report["process"] = usage.process()
    if scope.path is not None:
        report["io_stat"] = (scope.path / "io.stat").read_text()
    (args.out / "lr.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
