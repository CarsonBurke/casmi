"""Omni on a bench series panel's issued shortlist, read as bench reads its incumbents, standalone and fused.

    python -m casmi.omni.panelread --out data/e2s/omni/enveda-s1 --panel data/bench/enveda-series/input-v1 \
        --work data/tmp/bench_20261120/incumbent/enveda-series/00000-00128 --name omni-kin2 --name kin2

Rows. The shortlist bench issued (`casmi.omni.evaluate.build_panel` scores every row of it), beside the incumbents'
scores on the same rows from bench's work directory: stage 1 and stage 2 (`shortlist/stage1.parquet`,
`rank-stage2/stage2.parquet`), fwd-v2's readout F (`readout/forward-readout.parquet`) and c2's q (the writer's
`writer/rows.parquet`, once bench has it).

Reads. Each per query, RR@25 with expected ties over the list as issued (`casmi.metric.grouped_rr`, one slot per
metric key), and paired per query against `--reference` (mean difference, 90% query-bootstrap interval):
  formula   the truth's formula's rows, as bench reads F and q (`incumbent_compare`'s conditional read): a
            likelihood orders these without a cross-formula calibration;
  shortlist every row, all formulas, as stage 1 and stage 2 are read.
Queries whose truth is not on the read's rows are left out of both (NaN): the shortlist's recall is stage 1's, the
same for every scorer here.

Leaky references. Every incumbent here trained on the panel's own spectra (stage 2 reads .967 on Enveda's truth
formulas), so their reads, and fusions with them, are a leaky ceiling, labelled as such (`leaky`), never a bar.
Omni is paired against a guard-clean reference: `--reference`, by default the first `--name` (kin2, the warm start
omni trained from under the same guard).

Fusions. One weight over per-query z-scores (`fuse`: a z(first) + w z(second) conditional logit), cross-fitted over
five folds of the queries by the truth's formula (crc32), each fold read at the weight the other four fit, so no
query's own label sets its weight. Pairs: omni with q (the late fusion an inverse channel trained inside omni must
beat), with F and with stage 2; the incumbents' own F with q for context.
"""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.metric import MAX_RANK, grouped_rr, place
from casmi.omni.evaluate import panel_answers

KEYS = ["qid", "ik14"]
FOLDS = 5
INCUMBENTS = {  # name: (file in bench's work directory, its score column)
    "stage1": ("shortlist/stage1.parquet", "score"),
    "stage2": ("rank-stage2/stage2.parquet", "score"),
    "F": ("readout/forward-readout.parquet", "fwd_readout"),
    "q": ("writer/rows.parquet", "writer"),
}
LEAKY = frozenset(INCUMBENTS)  # trained on the panels' spectra: no incumbent is guard-clean yet


def leaky(name: str) -> bool:
    """Whether a read (a score, or a fusion `a+wb`) uses an incumbent."""
    a, _, b = name.partition("+w")
    return a in LEAKY or b in LEAKY


def rows(out: Path, panel: Path, work: Path | None, names: list[str]) -> tuple[pl.DataFrame, list[str]]:
    """The shortlist's rows with a metric key (qid, ik14, key, formula, is_true, in_formula: the truth's formula), sorted by query, with a
    column per score: each of `names` (`out`/scores/<name>.parquet) and each incumbent bench's work directory holds
    (none without one). A served-roster build keeps its sample's weights (`n_formula`, `hard`: `roster_weights`).
    Returns the frame and the incumbents found."""
    roster = [c for c in ("n_formula", "hard") if c in pl.read_parquet_schema(out / "table.parquet")]
    t = pl.read_parquet(out / "table.parquet", columns=[*KEYS, "key", "formula", "is_true", *roster])
    truth = panel_answers(panel).select("qid", truth_formula="formula")
    t = t.join(truth, on="qid", how="left", validate="m:1", maintain_order="left")
    t = t.with_columns(in_formula=pl.col("formula") == pl.col("truth_formula"))
    for name in names:
        s = pl.read_parquet(out / "scores" / f"{name}.parquet", columns=[*KEYS, "score"]).rename({"score": name})
        t = t.join(s, on=KEYS, how="left", validate="1:1", maintain_order="left")
    found = []
    for name, (file, column) in INCUMBENTS.items():
        if work is not None and (work / file).exists():
            s = pl.read_parquet(work / file, columns=[*KEYS, column]).rename({column: name})
            t = t.join(s, on=KEYS, how="left", validate="1:1", maintain_order="left")
            found.append(name)
    # Rows without a metric key are no slot of the list as issued (bench's conditional read drops them alike).
    t = t.filter(pl.col("key").is_not_null()).with_columns(pl.col(*names, *found).cast(pl.Float64))
    return t.sort("qid", maintain_order=True), found


def per_query(t: pl.DataFrame, score: np.ndarray) -> np.ndarray:
    """RR per query of `t` (contiguous by qid) under `score` (NaN: unscored), the list as issued (one slot per key);
    NaN for a query without a true row. A served-roster build's sample (`n_formula`) is read as the formula's
    whole roster (`roster_rr`)."""
    if "n_formula" in t.columns:
        return roster_rr(t, score)
    q = t["qid"].to_numpy()
    starts = np.r_[0, np.flatnonzero(q[1:] != q[:-1]) + 1]
    return grouped_rr(starts, t["is_true"].to_numpy(), score, keys=t["key"].to_list())


def roster_weights(t: pl.DataFrame) -> np.ndarray:
    """Per row of a served-roster build (`casmi.omni.evaluate.roster_rows`: per query its truth, a uniform sample
    of its formula's other identities, and optionally `hard` rows, the top of a clean scorer), how many of the
    formula's identities it stands for: a hard row 1; a uniform row outside the hard set N_rest / m', N_rest the
    identities neither truth nor hard (n_formula - 1 - K) and m' the uniform draws outside the hard set (a simple
    random sample of those N_rest, given m'); the truth 0."""
    hard = t["hard"] if "hard" in t.columns else pl.Series([False] * t.height)
    d = t.select("qid", "is_true", "n_formula").with_columns(hard=hard, uni=~pl.col("is_true") & ~hard)
    d = d.with_columns(k=pl.col("hard").sum().over("qid"), m=pl.col("uni").sum().over("qid"))
    return d.select(pl.when("hard").then(1.0)
                    .when("uni").then((pl.col("n_formula") - 1 - pl.col("k")) / pl.col("m"))
                    .otherwise(0.0).alias("w"))["w"].to_numpy()


def roster_rr(t: pl.DataFrame, score: np.ndarray) -> np.ndarray:
    """Per query the expected RR@25 of its truth in its formula's whole served roster, estimated from the build's
    rows (`roster_weights`): the identities better and tied are the weighted counts of rows scored above and tied with
    the truth (`casmi.metric.place`; an unscored row ranks below; an unscored truth is a miss), and `expected_rr` reads real-valued counts
    through the harmonic number's continuation (digamma)."""
    from scipy.special import digamma

    q = t["qid"].to_numpy()
    _, g = np.unique(q, return_inverse=True)
    n = g.max() + 1
    y = t["is_true"].to_numpy()
    s = np.where(np.isnan(score), -np.inf, score)
    st = np.full(n, np.nan)
    np.fmax.at(st, g[y], np.where(np.isnan(score[y]), np.nan, s[y]))
    w = roster_weights(t)
    over, level = place(s, st[g])
    above = np.bincount(g, weights=w * over, minlength=n)
    tied = np.bincount(g, weights=w * level, minlength=n)
    h = lambda x: digamma(np.asarray(x, np.float64) + 1) + np.euler_gamma  # noqa: E731  (H(x), H(0) = 0)
    lo, hi = np.minimum(above, MAX_RANK), np.minimum(above + tied + 1, MAX_RANK)
    rr = np.where(np.isfinite(st), (h(hi) - h(lo)) / (tied + 1), 0.0)
    has = np.bincount(g, weights=y.astype(np.float64), minlength=n) > 0
    return np.where(has, rr, np.nan)


def zscore(t: pl.DataFrame, x: np.ndarray) -> np.ndarray:
    """Per-query z-score of `x` over its finite rows (0 where a query's rows do not vary; NaN stays NaN)."""
    d = pl.DataFrame({"g": t["qid"], "x": x}).with_columns(pl.col("x").fill_nan(None))
    d = d.with_columns(m=pl.col("x").mean().over("g"), s=pl.col("x").std().over("g"))
    z = ((d["x"] - d["m"]) / d["s"]).to_numpy()
    return np.where(np.isfinite(x), np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), np.nan)


def fit_weight(za: np.ndarray, zb: np.ndarray, g: np.ndarray, y: np.ndarray) -> float:
    """The weight w of the conditional logit softmax over each query's rows of za + w zb, by its truth's likelihood
    (queries without a scored truth left out)."""
    finite = np.isfinite(za) & np.isfinite(zb)
    if not finite.any():
        return 0.0
    has = np.bincount(g[finite], weights=y[finite], minlength=g.max() + 1) > 0  # a scored truth
    keep = has[g] & finite
    if not keep.any():
        return 0.0
    za, zb, y = za[keep], zb[keep], y[keep]
    _, gi = np.unique(g[keep], return_inverse=True)
    n = gi.max() + 1
    ny = np.maximum(np.bincount(gi, weights=y, minlength=n), 1)

    def nll(w):
        s = za + w[0] * zb
        mx = np.full(n, -np.inf)
        np.maximum.at(mx, gi, s)
        e = np.exp(s - mx[gi])
        tot = np.bincount(gi, weights=e, minlength=n)
        loss = (np.log(tot) + mx - np.bincount(gi, weights=s * y, minlength=n) / ny).sum() / n
        grad = ((e / tot[gi] - y / ny[gi]) @ zb) / n
        return loss, np.array([grad])

    return float(minimize(nll, np.zeros(1), jac=True, method="L-BFGS-B").x[0])


def fuse(t: pl.DataFrame, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """z(a) + w z(b) over `t`'s rows, w cross-fitted over the queries' truth-formula folds; the fold weights. A row
    one score leaves unscored takes that score's query mean (z 0), so the fusion reads every row either scores, as
    each standalone score reads its own; rows neither scores stay NaN."""
    za, zb = zscore(t, a), zscore(t, b)
    either = np.isfinite(za) | np.isfinite(zb)
    za, zb = np.where(either, np.nan_to_num(za), np.nan), np.where(either, np.nan_to_num(zb), np.nan)
    q = t["qid"].to_numpy()
    _, g = np.unique(q, return_inverse=True)
    fold = np.array([zlib.crc32(f.encode()) % FOLDS for f in t["truth_formula"].to_list()])
    y = t["is_true"].to_numpy().astype(np.float64)
    out, ws = np.full(len(q), np.nan), []
    for f in range(FOLDS):
        train, test = fold != f, fold == f
        w = fit_weight(za[train], zb[train], g[train], y[train])
        out[test] = za[test] + w * zb[test]
        ws.append(w)
    return out, ws


def paired(rr: np.ndarray, ref: np.ndarray, rng: np.random.Generator, draws: int = 2000) -> dict:
    """Mean of rr - ref over queries both read, with its 90% query-bootstrap interval."""
    d = (rr - ref)[np.isfinite(rr) & np.isfinite(ref)]
    boot = d[rng.integers(0, len(d), (draws, len(d)))].mean(1)
    return {"n": len(d), "diff": float(d.mean()), "ci90": np.quantile(boot, [0.05, 0.95]).tolist()}


def read(t: pl.DataFrame, names: list[str], found: list[str], reference: str | None, seed: int = 0) -> dict:
    """Every read (module docstring) on the formula rows and on the whole shortlist."""
    out = {}
    for scope, where in (("formula", t["in_formula"]), ("shortlist", pl.Series([True] * t.height))):
        s = t.filter(where)
        scores = {n: s[n].to_numpy() for n in [*names, *found]}
        weights = {}
        for a in names:
            for b in [x for x in ("q", "F", "stage2") if x in found]:
                scores[f"{a}+w{b}"], weights[f"{a}+w{b}"] = fuse(s, scores[a], scores[b])
        if {"F", "q"} <= set(found):
            scores["F+wq"], weights["F+wq"] = fuse(s, scores["F"], scores["q"])
        rr = {n: per_query(s, x) for n, x in scores.items()}
        res = {"queries": int(np.isfinite(next(iter(rr.values()))).sum()), "rr": {n: float(np.nanmean(v)) for n, v in rr.items()},
               "scored_rows": {n: int(np.isfinite(x).sum()) for n, x in scores.items()}, "weights": weights,
               "leaky": [n for n in rr if leaky(n)]}
        if reference is not None:
            rng = np.random.default_rng(seed)
            res["vs_" + reference] = {n: paired(v, rr[reference], rng) for n, v in rr.items() if n != reference}
        out[scope] = res
    return out


def show(result: dict) -> None:
    for scope, res in result.items():
        if not isinstance(res, dict) or "rr" not in res:
            continue
        ref = next((k for k in res if k.startswith("vs_")), None)
        print(f"{scope}: {res['queries']} queries with the truth on the rows")
        for n, v in res["rr"].items():
            p = res[ref].get(n) if ref else None
            tail = f"  {p['diff']:+.4f} [{p['ci90'][0]:+.4f}, {p['ci90'][1]:+.4f}]" if p else ""
            w = res["weights"].get(n)
            print(f"  {n:24s} {v:.4f}{tail}" + (f"  w {np.round(w, 2).tolist()}" if w else "")
                  + ("  (leaky ceiling)" if n in res.get("leaky", ()) else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="the panel build (`casmi.omni.evaluate build --panel`)")
    ap.add_argument("--panel", type=Path, required=True, help="the panel's input directory (its answers)")
    ap.add_argument("--work", type=Path, help="bench's work directory for the shortlist's queries (its incumbents; "
                    "none for a served-roster build)")
    ap.add_argument("--name", action="append", default=[], help="an omni score (`evaluate score --out`)")
    ap.add_argument("--reference", help="the guard-clean score every other is paired against (default: the first "
                    "--name; an incumbent only with no --name, and then as a leaky reference)")
    args = ap.parse_args()
    t, found = rows(args.out, args.panel, args.work, args.name)
    reference = args.reference or (args.name[0] if args.name else "F" if "F" in found else None)
    result = read(t, args.name, found, reference) | {"names": args.name, "incumbents": found, "reference": reference}
    show(result)
    tag = "_".join(args.name) or "incumbents"
    (args.out / f"panelread_{tag}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
