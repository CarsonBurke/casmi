"""Fixed-gate forward likelihood profiles on every row of the frozen A3 shortlist.

The cached densities are relative to uniform mass density. Their query-constant
log-range offset cancels in PoE's relative transforms, including the gate residual.
The residual is a disagreement diagnostic, not an identified causal gate effect:
it also includes the difference between eps=.25 and the fitted per-spectrum gate.

An unsupported row must not become a candidate-dependent missingness indicator.
Supported features are query-centred and unsupported rows get the neutral value
zero. This preserves supported-row ordering and relative transforms. Raw scores
and a stricter whole-query neutralisation control are saved separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.metric import expected_rr
from casmi.studies.p5 import PEAKS
from casmi.studies.poe import QUERIES, ROOT, SHORT

EPS = np.array([0.02, 0.08, 0.25, 0.50, 0.80])
COLUMNS = ("gf_ll_02", "gf_ll_08", "gf_ll_25", "gf_ll_50", "gf_ll_80",
           "gf_slope", "gf_exp_25", "gf_ll_hiw", "fwd_gate_resid", "neg_fwd_gate_resid")


@njit(parallel=True, cache=True)
def profile(dens, w, poff, qoff, npk):
    """Stable five-gate likelihoods, slope, posterior share, and eps=.25 hiw LL.

    Weights are normalised independently in each spectrum in the cache; their sum
    is the query's spectrum count. Squared weights retain that total weight.
    Missing candidates (npk=0) return NaN in the raw diagnostic only.
    """
    out = np.full((len(poff), 8), np.nan)
    for i in prange(len(poff)):
        if npk[i] == 0:
            continue
        total, total2, posterior, hiw = 0.0, 0.0, 0.0, 0.0
        ll = np.zeros(5)
        for p in range(npk[i]):
            d, wp = dens[poff[i] + p], w[qoff[i] + p]
            total += wp
            total2 += wp * wp
            for e in range(5):
                eps = EPS[e]
                lp = np.logaddexp(np.log(eps), np.log1p(-eps) + d)
                ll[e] += wp * lp
                if e == 2:
                    posterior += wp * np.exp(np.log1p(-eps) + d - lp)
                    hiw += wp * wp * lp
        if total <= 0 or total2 <= 0:
            continue
        for e in range(5):
            out[i, e] = ll[e]
        out[i, 5] = ll[0] - ll[4]
        out[i, 6] = posterior / total
        out[i, 7] = hiw * total / total2
    return out


def prepare(short: pl.DataFrame, cands: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    """Validate peak joins and bounds before calling a bounds-unchecked kernel."""
    keys = ["qid", "ik14"]
    for name, frame, key in (("shortlist", short, keys), ("candidate peaks", cands, keys),
                             ("query peaks", queries, ["qid"])):
        if frame.select(pl.struct(key).is_duplicated().any()).item():
            raise ValueError(f"{name} repeats a key")
    q = queries.select(pl.col("qid").cast(pl.UInt32), pl.col("peak_off").alias("qoff"),
                       pl.col("n_peaks").alias("qn"))
    t = short.join(cands, on=keys, how="left", maintain_order="left").join(
        q, on="qid", how="left", maintain_order="left")
    if t["qoff"].null_count() or t["qn"].null_count():
        raise ValueError("a shortlist query has no query-peaks entry")
    bad = t.filter(pl.col("n_peaks").is_not_null() & (pl.col("n_peaks") != pl.col("qn")))
    if bad.height:
        raise ValueError("candidate and query peak counts differ")
    return t


def neutralize(raw: pl.DataFrame, supported: pl.Series, *, strict: bool = False) -> tuple[pl.DataFrame, list[int]]:
    """Query-centre supported scores and fill unsupported rows with the neutral mean.

    The strict control zeros whole queries with any unsupported row. Neither export
    retains nulls or a row-level missingness column. Query centring preserves all
    comparisons between supported rows, including across formula groups.
    """
    t = raw.with_columns(supported.alias("_supported"))
    bad = t.filter(~pl.col("_supported"))["qid"].unique().sort().to_list()
    features = []
    for c in COLUMNS:
        x = pl.when(pl.col("_supported")).then(pl.col(c))
        value = x - x.mean().over("qid")
        if strict:
            value = pl.when(pl.col("_supported").all().over("qid")).then(pl.col(c))
        features.append(value.fill_null(0.0).alias(c))
    out = t.select("qid", "ik14", *features)
    if out.select(pl.any_horizontal(pl.col(c).is_null() | ~pl.col(c).is_finite() for c in COLUMNS).any()).item():
        raise ValueError("nonfinite feature after query-wide neutralization")
    return out, bad


def standalone(t: pl.DataFrame, scores: list[str], meta: pl.DataFrame) -> dict:
    """Unweighted same-formula RR@25, expected over ties, conditional on truth present.

    Frozen is_true labels and ik14 rows match PoE's evaluation substrate. If truths
    span formula groups, use the best-scored truth's group with the largest RR.
    Singleton groups are included. Top-1 is also expected over ties.
    """
    g = ["qid", "formula"]
    present = t.filter(pl.col("is_true").any().over(g))
    result = {}
    for c in scores:
        x = pl.col(c).cast(pl.Float64).fill_nan(None).fill_null(-np.inf)
        best = x.filter(pl.col("is_true")).max()
        r = present.group_by(g).agg(
            better=((x > best) & ~pl.col("is_true")).sum(),
            tied=((x == best) & ~pl.col("is_true")).sum())
        better, tied = r["better"].to_numpy(), r["tied"].to_numpy()
        r = r.with_columns(pl.Series("rr", expected_rr(better, tied)),
                           pl.Series("top1", np.where(better == 0, 1 / (tied + 1), 0.0)))
        r = r.group_by("qid").agg(pl.col("rr").max(), pl.col("top1").max()).join(meta, on="qid")
        cells = {"all": r}
        cells.update({f"{pool}/{cls}": r.filter((pl.col("pool") == pool) & (pl.col("cls") == cls))
                      for pool, cls in [("np", "C1"), ("pub", "C2"), ("pub", "C3"), ("np", "C3")]})
        result[c] = {name: {"n": cell.height, "rr25": cell["rr"].mean(), "top1": cell["top1"].mean()}
                     for name, cell in cells.items()}
    return result


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def revise_export(path: Path, shortlist: Path) -> None:
    """Cheap re-export from saved raw scores without recomputing cached densities."""
    started = time.monotonic()
    raw = pl.read_parquet(path.with_stem(path.stem + "_raw"))
    report_path = path.with_suffix(".json")
    report = json.loads(report_path.read_text())
    if sha256(shortlist) != report["shortlist_sha256"]:
        raise ValueError("raw profile belongs to a different shortlist")
    short = pl.read_parquet(shortlist, columns=["qid", "ik14", "formula", "is_true", "fwd_ll"])
    if not short.select("qid", "ik14").equals(raw.select("qid", "ik14")):
        raise ValueError("raw profile rows differ from shortlist keys/order")
    supported = raw.select(pl.all_horizontal(pl.col(c).is_finite().fill_null(False) for c in COLUMNS)).to_series()
    strict, _ = neutralize(raw, supported, strict=True)
    strict.write_parquet(path.with_stem(path.stem + "_strict"))
    out, bad = neutralize(raw, supported)
    out.write_parquet(path)
    out.drop("fwd_gate_resid", "neg_fwd_gate_resid").write_parquet(path.with_name("fwd_gate_free.parquet"))
    meta = pl.read_parquet(QUERIES).select("qid", "pool", "cls")
    report["strict_standalone"] = standalone(pl.concat([short, strict.drop("qid", "ik14")], how="horizontal"),
                                              ["fwd_ll", *COLUMNS], meta)
    report["exported_standalone"] = standalone(pl.concat([short, out.drop("qid", "ik14")], how="horizontal"),
                                                ["fwd_ll", *COLUMNS], meta)
    report["coverage_policy"] = "per-query mean-centred supported scores; unsupported rows filled zero; no missing values"
    report["queries_with_unsupported_rows"] = bad
    report["neutral_queries"] = []
    report["neutral_query_rows"] = 0
    report["neutral_queries_with_truth"] = 0
    report["strict_neutral_queries"] = bad
    report["reexport_seconds"] = time.monotonic() - started
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"re-exported {out.height} rows, {int((~supported).sum())} neutral rows in {len(bad)} queries; "
          f"{time.monotonic() - started:.2f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shortlist", type=Path, default=SHORT)
    ap.add_argument("--peaks", type=Path, default=PEAKS)
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/refactor_20261106/fwd_gate_profile.parquet")
    ap.add_argument("--export-only", action="store_true", help="revise exports from existing _raw.parquet")
    args = ap.parse_args()
    if args.export_only:
        revise_export(args.out, args.shortlist)
        return
    t0 = time.monotonic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    short = pl.read_parquet(args.shortlist, columns=["qid", "ik14", "formula", "is_true", "fwd_ll"])
    t = prepare(short, pl.read_parquet(args.peaks / "cands.parquet"),
                pl.read_parquet(args.peaks / "queries.parquet"))
    dens = np.load(args.peaks / "dens.npy", mmap_mode="r").astype(np.float32)
    w = np.load(args.peaks / "w.npy").astype(np.float64)
    if np.isnan(dens).any() or np.isposinf(dens).any():
        raise ValueError("cached density contains NaN/+inf; only -inf represents unsupported peaks")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("invalid peak weights")
    poff, qoff = t["peak_off"].fill_null(0).to_numpy(), t["qoff"].to_numpy()
    npk = t["n_peaks"].fill_null(0).to_numpy()
    if (poff < 0).any() or (qoff < 0).any() or (npk < 0).any():
        raise ValueError("negative peak offsets/counts")
    if (poff + npk > len(dens)).any() or (qoff + npk > len(w)).any():
        raise ValueError("peak offset/count exceeds cached buffers")
    p = profile(dens, w, poff, qoff, npk)
    residual = t["fwd_ll"].to_numpy() - p[:, 2]
    values = np.column_stack([p, residual, -residual])
    raw = t.select("qid", "ik14").with_columns(pl.Series(c, values[:, j]).fill_nan(None)
                                                 for j, c in enumerate(COLUMNS))
    supported = pl.Series(np.isfinite(values).all(1))
    out, neutral_queries = neutralize(raw, supported)
    out.write_parquet(args.out)
    strict, _ = neutralize(raw, supported, strict=True)
    strict.write_parquet(args.out.with_stem(args.out.stem + "_strict"))
    # A swap retaining the residual can reconstruct fwd_ll = gf_ll_25 + residual.
    # Keep a separate gate-free arm to measure a genuine removal of fitted gates.
    out.drop("fwd_gate_resid", "neg_fwd_gate_resid").write_parquet(
        args.out.with_name("fwd_gate_free.parquet"))
    raw.write_parquet(args.out.with_stem(args.out.stem + "_raw"))
    meta = pl.read_parquet(QUERIES).select("qid", "pool", "cls")
    diag = pl.concat([short, out.drop("qid", "ik14")], how="horizontal")
    raw_diag = pl.concat([short, raw.drop("qid", "ik14")], how="horizontal").filter(supported)
    scores = ["fwd_ll", *COLUMNS]
    report = {"shortlist": str(args.shortlist), "shortlist_sha256": sha256(args.shortlist),
              "peak_cache_sha256": {name: sha256(args.peaks / name)
                                    for name in ("cands.parquet", "queries.parquet", "dens.npy", "w.npy")},
              "rows": short.height, "queries": short["qid"].n_unique(),
              "unsupported_rows": int((~supported).sum()), "neutral_queries": [],
              "neutral_query_rows": 0, "neutral_queries_with_truth": 0,
              "queries_with_unsupported_rows": neutral_queries,
              "strict_neutral_queries": neutral_queries,
              "coverage_policy": "per-query mean-centred supported scores; unsupported rows filled zero; no missing values",
              "metric": "within-formula expected-tie RR@25; unweighted; truth-present queries; frozen is_true/ik14 substrate",
              "exported_standalone": standalone(diag, scores, meta),
              "strict_standalone": standalone(pl.concat([short, strict.drop("qid", "ik14")], how="horizontal"), scores, meta),
              "raw_supported_standalone": standalone(raw_diag, scores, meta),
              "seconds": time.monotonic() - t0}
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
