"""Prospective, truth-blind W1/current-v2 producer agreement check.

``prepare`` appends 96 old, physically supported C3 candidates to the new density
dump input. ``compare`` gates heads on the predeclared LL envelope and reports
F16 density support, absolute/ULP tails, explained share and pair ordering.
No neural model runs here; the unchanged dump producer performs the GPU work.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.studies.chimera_readout import (
    BASE_PEAKS,
    OUT,
    ROOT,
    atomic_json,
    atomic_parquet,
    bind,
    unique,
    verify,
)
from casmi.studies.poe import SHORT

KEYS = ["qid", "ik14"]
SOURCES = (ROOT / "data/eval_v2g/shortlist_v3_frag_nosid_f.parquet",
           ROOT / "data/tmp/w2_p1_20261022/fwd_missing_candidates.parquet")
LIMITS = {"ll_pearson_min": .99999, "normalized_median_max": .001,
          "normalized_p95_max": .01, "normalized_max_max": .05,
          "density_abs_floor": .0001, "density_ulp_allowance": 1}


def stable(value):
    return hashlib.sha256(value.encode()).hexdigest()


def tails(values):
    a = np.asarray(values, np.float64)
    if not len(a):
        return None
    return {name: float(np.quantile(a, q)) for name, q in
            (("median", .5), ("p90", .9), ("p95", .95), ("p99", .99), ("max", 1.))}


def correlation(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) < 2 or not np.isfinite(a).all() or not np.isfinite(b).all() or not a.std() or not b.std():
        return None
    return float(np.corrcoef(a, b)[0, 1])


def select_reference(short, queries, layout, per_pool=8, per_query=4):
    """No labels, truth formulas, rank scores or preferred LL values enter selection."""
    q = queries.filter(pl.col("cls") == "C3").select("qid", "pool")
    finite = short.filter(pl.col("fwd_ll").is_finite())
    sd = finite.group_by("qid").agg(pl.col("fwd_ll").std(ddof=1).alias("sd_q"))
    scope = q.join(sd, on="qid", how="left")
    zero = scope.filter(pl.col("sd_q").is_null() | ~pl.col("sd_q").is_finite() | (pl.col("sd_q") <= 0))
    t = (finite.join(scope, on="qid", how="inner").filter(pl.col("sd_q").is_finite() & (pl.col("sd_q") > 0))
         .join(layout, on=KEYS, how="inner").filter(pl.col("peak_off").is_not_null()
                                                     & pl.col("n_peaks").is_not_null() & (pl.col("n_peaks") > 0)))
    dominant = (t.group_by("qid", "formula").len().filter(pl.col("len") >= per_query)
                .sort(["qid", "len", "formula"], descending=[False, True, False])
                .group_by("qid", maintain_order=True).head(1).select("qid", "formula"))
    t = t.join(dominant, on=["qid", "formula"], how="inner")
    chosen = []
    for pool in ("np", "pub", "e180"):
        ids = sorted(t.filter(pl.col("pool") == pool)["qid"].unique().to_list(),
                     key=lambda qid: (stable(f"{pool}:{qid}"), qid))[:per_pool]
        if len(ids) != per_pool:
            raise ValueError(f"insufficient eligible calibration queries for {pool}")
        for qid in ids:
            candidates = t.filter(pl.col("qid") == qid).to_dicts()
            chosen.extend(sorted(candidates, key=lambda r: (stable(f"{qid}:{r['ik14']}"), r["ik14"]))[:per_query])
    sample = pl.DataFrame(chosen, schema=t.schema).sort(KEYS)
    if sample.height != per_pool * per_query * 3:
        raise ValueError("calibration query/candidate counts changed")
    return sample, {"excluded_zero_SD_queries": zero.height,
                    "excluded_zero_SD_by_pool": zero.group_by("pool").len().sort("pool").to_dicts()}


def prepare(args):
    started = time.monotonic()
    inputs = [SHORT, args.candidates, args.queries, args.peaks / "cands.parquet", args.peaks / "dens.npy", *SOURCES, Path(__file__),
              Path(__file__).with_name("chimera_readout.py")]
    bindings = bind(inputs)
    columns = ["qid", "pool", "cls"] if "qid" in pl.read_parquet_schema(args.queries) else ["pool", "cls"]
    queries = pl.read_parquet(args.queries, columns=columns)
    if "qid" not in queries.columns:
        queries = queries.with_row_index("qid")
    short = pl.read_parquet(SHORT, columns=[*KEYS, "formula", "fwd_ll", "fwd_explained"])
    sample, stats = select_reference(short, queries, pl.read_parquet(args.peaks / "cands.parquet"))
    sources = pl.concat([pl.scan_parquet(p).join(sample.select(KEYS).lazy(), on=KEYS, how="inner")
                         .select(*KEYS, "smiles").collect() for p in SOURCES]).unique(KEYS, keep="first", maintain_order=True)
    sample = sample.join(sources, on=KEYS, how="left", validate="1:1").sort(KEYS)
    if sample["smiles"].null_count():
        raise ValueError("historical forward input spelling unavailable for sampled candidate")
    new = pl.read_parquet(args.candidates, columns=[*KEYS, "smiles"])
    augmented = pl.concat([new, sample.select(*KEYS, "smiles")]).sort(KEYS)
    unique(augmented, "augmented density candidates")
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_parquet(args.out / "reference.parquet", sample)
    atomic_parquet(args.out / "augmented_candidates.parquet", augmented)
    verify(bindings)
    report = {"complete": True, "limits": LIMITS, "bindings": bindings,
              "outputs": bind(args.out / n for n in ("reference.parquet", "augmented_candidates.parquet")),
              "old_rows": sample.height, "old_queries": sample["qid"].n_unique(), "new_rows": new.height,
              "sampling": "8 stable-hash queries/pool; 4 hash candidates of dominant candidate formula/query",
              "normalization": "full original finite shortlist fwd_ll SD, ddof=1; raw offsets retained",
              "seconds": time.monotonic() - started, **stats}
    atomic_json(args.out / "prepare.json", report)
    print(json.dumps(report, indent=2), flush=True)


def half_step(a):
    a = np.asarray(a, np.float16)
    with np.errstate(over="ignore", invalid="ignore"):
        up = np.nextafter(a, np.float16(np.inf)).astype(np.float64) - a
        down = a.astype(np.float64) - np.nextafter(a, np.float16(-np.inf)).astype(np.float64)
    return np.maximum(np.where(np.isfinite(up), up, 0.), np.where(np.isfinite(down), down, 0.))


def ulp_distance(a, b):
    def ordered(x):
        bits = np.asarray(x, np.float16).view(np.uint16).astype(np.int64)
        return np.where(bits & 0x8000, 0x8000 - (bits & 0x7fff), 0x8000 + bits)
    return np.abs(ordered(a) - ordered(b))


def ll_metrics(t):
    old, new = t["fwd_ll"].to_numpy(), t["current_ll"].to_numpy()
    normalized = np.abs(new - old) / t["sd_q"].to_numpy()
    finite = np.isfinite(normalized)
    explained_error = np.abs(t["current_explained"].to_numpy() - t["fwd_explained"].to_numpy())
    return {"rows": len(t), "finite_current": int(np.isfinite(new).sum()),
            "pearson": correlation(old, new), "absolute_error": tails(np.abs(new[finite] - old[finite])),
            "normalized_error": tails(normalized[finite]),
            "explained_pearson": correlation(t["fwd_explained"], t["current_explained"]),
            "explained_finite_current": int(t["current_explained"].is_finite().sum()),
            "explained_absolute_error": tails(explained_error[np.isfinite(explained_error)])}


def decision(metrics, support_ok, density_warnings):
    n = metrics["normalized_error"]
    ll_pass = (metrics["finite_current"] == metrics["rows"] and metrics["pearson"] is not None
               and metrics["pearson"] >= LIMITS["ll_pearson_min"] and n is not None
               and n["median"] <= LIMITS["normalized_median_max"]
               and n["p95"] <= LIMITS["normalized_p95_max"] and n["max"] <= LIMITS["normalized_max_max"])
    if not support_ok:
        return "fail-physical-support"
    if not ll_pass:
        return "fail-LL-envelope"
    return "density-warning-needs-review" if density_warnings else "pass"


def compare(args):
    prepared = json.loads((args.out / "prepare.json").read_text())
    if not prepared.get("complete") or prepared["limits"] != LIMITS:
        raise ValueError("complete preparation with the frozen envelope required")
    verify(prepared["bindings"])
    verify(prepared["outputs"])
    for name in ("cands.parquet", "dens.npy"):
        if str((args.peaks / name).resolve()) not in prepared["bindings"]:
            raise ValueError("comparison old-peak source differs from calibration preparation")
    dumped = json.loads((args.dump / "dump.json").read_text())
    if not dumped.get("complete"):
        raise ValueError("complete density dump required")
    verify(dumped["bindings"])
    verify(dumped["outputs"])
    augmented = str((args.out / "augmented_candidates.parquet").resolve())
    if dumped["bindings"].get(augmented) != prepared["outputs"][augmented]:
        raise ValueError("dump did not consume the bound augmented candidate table")
    reference = pl.read_parquet(args.out / "reference.parquet")
    scores = pl.read_parquet(args.dump / "peaks/scores.parquet").rename(
        {"fwd_ll": "current_ll", "fwd_explained": "current_explained"})
    layout = pl.read_parquet(args.dump / "peaks/cands.parquet").rename(
        {"peak_off": "current_off", "n_peaks": "current_n"})
    t = reference.join(scores, on=KEYS, how="left", validate="1:1").join(layout, on=KEYS, how="left", validate="1:1")
    old = np.load(args.peaks / "dens.npy", mmap_mode="r")
    current = np.load(args.dump / "peaks/dens.npy", mmap_mode="r")
    support_mismatch = bad_layout = nonfinite_mismatch = nan_count = total = bit_equal = warnings = 0
    absolute, ulps = [], []
    for row in t.to_dicts():
        n, off = row["n_peaks"], row["peak_off"]
        if row["current_off"] is None or row["current_n"] != n:
            bad_layout += 1
            continue
        a, b = old[off:off+n], current[row["current_off"]:row["current_off"]+n]
        if len(a) != n or len(b) != n:
            bad_layout += 1
            continue
        total += n
        fa, fb = np.isfinite(a), np.isfinite(b)
        support_mismatch += int(np.count_nonzero(fa != fb))
        nonfinite_mismatch += int(np.count_nonzero(~fa & ~fb & (a != b)))
        nan_count += int(np.isnan(a).sum() + np.isnan(b).sum())
        bit_equal += int(np.count_nonzero(a.view(np.uint16) == b.view(np.uint16)))
        a, b = a[fa & fb], b[fa & fb]
        error = np.abs(a.astype(np.float64) - b.astype(np.float64))
        absolute.append(error)
        ulps.append(ulp_distance(a, b))
        tolerance = np.maximum(LIMITS["density_ulp_allowance"] * np.maximum(half_step(a), half_step(b)),
                               LIMITS["density_abs_floor"])
        warnings += int(np.count_nonzero(error > tolerance))
    metrics = ll_metrics(t)
    pairs = flips = reversals = 0
    for group in t.partition_by("qid", "formula"):
        for a, b in itertools.combinations(group.to_dicts(), 2):
            if a["current_ll"] is None or b["current_ll"] is None:
                continue
            left, right = np.sign(a["fwd_ll"] - b["fwd_ll"]), np.sign(a["current_ll"] - b["current_ll"])
            pairs += 1
            flips += int(left != right)
            reversals += int(left * right < 0)
    support_ok = not (bad_layout or support_mismatch or nonfinite_mismatch or nan_count) \
        and metrics["explained_finite_current"] == metrics["rows"]
    status = decision(metrics, support_ok, warnings)
    report = {"complete": True, "status": status, "passed": status == "pass", "limits": LIMITS,
              "pooled": metrics, "by_query": {str(key[0]): ll_metrics(g) for key, g in t.partition_by("qid", as_dict=True).items()},
              "by_pool": {key[0]: ll_metrics(g) for key, g in t.partition_by("pool", as_dict=True).items()},
              "by_formula": {key[0]: ll_metrics(g) for key, g in t.partition_by("formula", as_dict=True).items()},
              "density": {"peaks": total, "bad_layout_rows": bad_layout, "finite_support_mismatches": support_mismatch,
                  "nonfinite_mismatches": nonfinite_mismatch, "nan_count": nan_count,
                  "bit_equal_fraction": bit_equal / total if total else None,
                  "absolute_error": tails(np.concatenate(absolute)) if absolute else None,
                  "ULP_distance": tails(np.concatenate(ulps)) if ulps else None, "warning_values": warnings},
              "pair_order": {"pairs": pairs, "changes_including_ties": flips, "strict_reversals": reversals},
              "bindings": bind([args.out / "prepare.json", args.out / "reference.parquet", args.dump / "dump.json",
                                 args.peaks / "dens.npy", Path(__file__), Path(__file__).with_name("chimera_readout.py"),
                                 *(Path(p) for p in dumped["outputs"])])}
    atomic_parquet(args.out / "compared_rows.parquet", t)
    report["outputs"] = bind([args.out / "compared_rows.parquet"])
    atomic_json(args.out / "comparison.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("by_query", "by_formula", "bindings")}, indent=2), flush=True)
    if status != "pass":
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["prepare", "compare"])
    ap.add_argument("--out", type=Path, default=OUT / "calibration")
    ap.add_argument("--dump", type=Path, default=OUT)
    ap.add_argument("--peaks", type=Path, default=BASE_PEAKS)
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--candidates", type=Path, default=ROOT / "data/tmp/refactor_20261106/chimera_stage2/prepared_rows.parquet")
    args = ap.parse_args()
    {"prepare": prepare, "compare": compare}[args.stage](args)


if __name__ == "__main__":
    main()
