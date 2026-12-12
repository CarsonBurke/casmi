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
INCUMBENTS = {
    "stage1": ("shortlist/stage1.parquet", "score"),
    "stage2": ("rank-stage2/stage2.parquet", "score"),
    "F": ("readout/forward-readout.parquet", "fwd_readout"),
    "q": ("writer/rows.parquet", "writer"),
}
LEAKY = frozenset(INCUMBENTS)


def leaky(name: str) -> bool:
    a, _, b = name.partition("+w")
    return a in LEAKY or b in LEAKY


def rows(out: Path, panel: Path, work: Path | None, names: list[str]) -> tuple[pl.DataFrame, list[str]]:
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
    t = t.filter(pl.col("key").is_not_null()).with_columns(pl.col(*names, *found).cast(pl.Float64))
    return t.sort("qid", maintain_order=True), found


def per_query(t: pl.DataFrame, score: np.ndarray) -> np.ndarray:
    if "n_formula" in t.columns:
        return roster_rr(t, score)
    q = t["qid"].to_numpy()
    starts = np.r_[0, np.flatnonzero(q[1:] != q[:-1]) + 1]
    return grouped_rr(starts, t["is_true"].to_numpy(), score, keys=t["key"].to_list())


def roster_weights(t: pl.DataFrame) -> np.ndarray:
    hard = t["hard"] if "hard" in t.columns else pl.Series([False] * t.height)
    d = t.select("qid", "is_true", "n_formula").with_columns(hard=hard, uni=~pl.col("is_true") & ~hard)
    d = d.with_columns(k=pl.col("hard").sum().over("qid"), m=pl.col("uni").sum().over("qid"))
    return d.select(pl.when("hard").then(1.0)
                    .when("uni").then((pl.col("n_formula") - 1 - pl.col("k")) / pl.col("m"))
                    .otherwise(0.0).alias("w"))["w"].to_numpy()


def roster_rr(t: pl.DataFrame, score: np.ndarray) -> np.ndarray:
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
    d = pl.DataFrame({"g": t["qid"], "x": x}).with_columns(pl.col("x").fill_nan(None))
    d = d.with_columns(m=pl.col("x").mean().over("g"), s=pl.col("x").std().over("g"))
    z = ((d["x"] - d["m"]) / d["s"]).to_numpy()
    return np.where(np.isfinite(x), np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), np.nan)


def fit_weight(za: np.ndarray, zb: np.ndarray, g: np.ndarray, y: np.ndarray) -> float:
    finite = np.isfinite(za) & np.isfinite(zb)
    if not finite.any():
        return 0.0
    has = np.bincount(g[finite], weights=y[finite], minlength=g.max() + 1) > 0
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
    d = (rr - ref)[np.isfinite(rr) & np.isfinite(ref)]
    boot = d[rng.integers(0, len(d), (draws, len(d)))].mean(1)
    return {"n": len(d), "diff": float(d.mean()), "ci90": np.quantile(boot, [0.05, 0.95]).tolist()}


def read(t: pl.DataFrame, names: list[str], found: list[str], reference: str | None, seed: int = 0) -> dict:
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
    ap = argparse.ArgumentParser()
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
