"""Calibrated reference evidence: a log-likelihood ratio per candidate key, added to stage 2 as a log-odds term.

A learned score s (the reader's logit, or the pair-feature GBM's, minus the list's null score) means different
things under different reference conditions: a poor match to a reference measured in another collection, with
another adduct or instrument, is weak evidence against a key, while a poor match to a same-collection reference
with matched acquisition is strong evidence. The evidence a key's references give is therefore read as

    LLR(s, c) = log p(s | key is the truth, c) - log p(s | key is not the truth, c)

for the conditions c of the key's references relative to the query (`conditions`): any reference from one of the
query's collections, the best acquisition match over query x reference pairs (polarity, adduct, instrument
domain), a collision energy within 5 (same unit) under the same adduct, and the reference count.

Fit (`fit_llr`): logit P(truth | s, c, source) = a_c + b_source + f(s, c), with f a hinge basis of s interacted
with the condition factors, L2-regularised logistic regression on out-of-fold scored lists (the reader and the
GBM never trained on bench v3 dev truths or the series guard keys). Bayes' rule gives LLR = f + a_c - logit P(T|c);
normalising the ratio over the non-truth scores of each condition cell (E_F[exp LLR] = 1) removes the cell's base
rate without needing truths in the cell: LLR(s, c) = f(s, c) - log mean_{s' ~ not truth, c} exp f(s', c).

Read (`main`): bench v3 dev rows (roster all), stage 2 + T x LLR on referenced keys (0 for unreferenced ones), T
the temperature that makes stage 2 a calibrated listwise log-likelihood, both the LLR and T fitted on the other
half of the queries. Paired bootstrap intervals against stage 2 per stratum and on the class mix.

    python -m casmi.libmatch.calib --out data/libmatch/calib/v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.libmatch.lists import OUT as LISTS, Lists
from casmi.libmatch.pairs import PROTON
from casmi.spectral import entropy_similarity
from casmi.spectra import ROOT

CONTROL = ROOT / "data/libmatch/control/v1"
READER = ROOT / "data/libmatch/reader/v1"
COND = ("n_ref", "n_same", "tier", "ce5", "sim_all", "sim_matched", "sim_cross")
UNKNOWN_DOMAIN = 6
MIX = {"C1": 0.16, "C2": 0.45, "C3": 0.39}
# calibration sources: out-of-fold for both scorers; bench lists enter only from the other half of the queries
# score columns per scorer: the learned scorers' list-relative scores, and the per-key spectral similarities (all
# pairs; pairs with the query's adduct), which do not depend on the other candidates of the list
SCORERS = {"reader": ("reader",), "gbm": ("gbm",), "sim": ("sim_all", "sim_matched")}
SERIES = ("np-series_drop_v2", "np-series_rivals_v2", "np-series_keep_v2")
BENCH = ("bench_rivals_v2", "bench_drop_v2", "bench_keep_v2")


@njit(parallel=True, cache=True)
def _conditions(q_off, q_rows, c_off, r_off, r_rows, mz, it, off, mode, adduct, domain, lib, ce_unit, ce_mid, accurate):
    """[n_candidates, len(COND)] over every query scan x every kept reference of the candidate."""
    n_lists = len(q_off) - 1
    n_c = c_off[-1]
    out = np.zeros((n_c, 7), np.float32)
    list_of = np.empty(n_c, np.int64)
    for li in range(n_lists):
        for c in range(c_off[li], c_off[li + 1]):
            list_of[c] = li
    for c in prange(n_c):
        li = list_of[c]
        q0, q1 = q_off[li], q_off[li + 1]
        out[c, 0] = r_off[c + 1] - r_off[c]
        tier = 0
        ce5 = 0
        s_all = 0.0
        s_mat = 0.0
        s_cross = 0.0
        n_same = 0
        for t in range(r_off[c], r_off[c + 1]):
            b = r_rows[t]
            same = False
            for qi in range(q0, q1):
                if lib[q_rows[qi]] == lib[b]:
                    same = True
            n_same += same
            for qi in range(q0, q1):
                a = q_rows[qi]
                sm = mode[a] == mode[b]
                tr = 0
                if sm:
                    tr = 1
                    if adduct[a] >= 0 and adduct[a] == adduct[b]:
                        tr = 2
                        if domain[a] != 6 and domain[a] == domain[b]:
                            tr = 3
                        if (ce_unit[a] == ce_unit[b] and ce_unit[a] != 0 and not np.isnan(ce_mid[a])
                                and not np.isnan(ce_mid[b]) and abs(ce_mid[a] - ce_mid[b]) <= 5):
                            ce5 = 1
                tier = max(tier, tr)
                ma = mz[off[a]:off[a + 1]]
                ia = it[off[a]:off[a + 1]]
                mb = mz[off[b]:off[b + 1]].copy()
                ib = it[off[b]:off[b + 1]]
                if not sm:
                    mb += 2 * PROTON if mode[a] == 0 else -2 * PROTON
                if accurate[b] and accurate[a]:
                    s = entropy_similarity(ma, ia, mb, ib, 0.01, 10.0, 1e9)
                else:
                    s = entropy_similarity(ma, ia, mb, ib, 0.3, 0.0, 1e9)
                s_all = max(s_all, s)
                if tr >= 2:
                    s_mat = max(s_mat, s)
                if not same:
                    s_cross = max(s_cross, s)
        out[c, 1] = n_same
        out[c, 2] = tier
        out[c, 3] = ce5
        out[c, 4] = s_all
        out[c, 5] = s_mat
        out[c, 6] = s_cross
    return out


def conditions(lists: Lists) -> pl.DataFrame:
    """(li, ci, truth, *COND) per candidate."""
    from casmi.data.library import reference_store
    from casmi.libmatch import store

    st = reference_store()
    a = store.arrays()
    ce = np.where(np.isnan(a["ce_lo"]), np.nan, (a["ce_lo"] + a["ce_hi"]) / 2).astype(np.float32)
    f = _conditions(lists.q_off, lists.q_rows, lists.c_off, lists.r_off, lists.r_rows, st.mz, st.intensity, st.peak_off,
                    a["mode"], a["adduct"], a["domain"], a["lib"], a["ce_unit"], ce, a["accurate"])
    nc = np.diff(lists.c_off)
    li = np.repeat(np.arange(len(lists)), nc)
    ci = np.arange(len(li)) - lists.c_off[li]
    return pl.DataFrame({"li": li.astype(np.int64), "ci": ci.astype(np.int64), "truth": ci == lists.label[li],
                         **{n: f[:, j] for j, n in enumerate(COND)}})


def evidence(name: str, cache: Path) -> pl.DataFrame:
    """Per candidate: conditions, and each scorer's score minus its list's null score (OOF for both scorers)."""
    path = cache / f"{name}_cond.parquet"
    if path.exists():
        cond = pl.read_parquet(path)
    else:
        cond = conditions(Lists.load(LISTS / name))
        cond.write_parquet(path)
    out = cond
    for scorer, src, col in (("reader", READER, "logit"), ("gbm", CONTROL, "gbm")):
        s = pl.read_parquet(src / f"{name}.parquet").select(pl.col("li").cast(pl.Int64), pl.col("ci").cast(pl.Int64), pl.col(col).cast(pl.Float64))
        null = s.filter(pl.col("ci") == -1).select("li", null=pl.col(col))
        out = out.join(s.filter(pl.col("ci") >= 0).join(null, on="li").select("li", "ci", (pl.col(col) - pl.col("null")).alias(scorer)),
                       on=["li", "ci"], how="left")
    return out.with_columns(source=pl.lit(name))


def cells(f: pl.DataFrame) -> pl.DataFrame:
    """Condition factors and the cell id: same collection x acquisition (<= polarity, + adduct, + domain) x CE x count."""
    acq = pl.when(pl.col("tier") <= 1).then(0).when(pl.col("tier") == 2).then(1).otherwise(2)
    cnt = pl.when(pl.col("n_ref") <= 2).then(0).when(pl.col("n_ref") <= 8).then(1).otherwise(2)
    return f.with_columns(same=(pl.col("n_same") > 0).cast(pl.Int8), acq=acq.cast(pl.Int8), ce=pl.col("ce5").cast(pl.Int8),
                          cnt=cnt.cast(pl.Int8)).with_columns(
        cell=pl.col("same") * 18 + pl.col("acq") * 6 + pl.col("ce") * 3 + pl.col("cnt"))


class LLR:
    """f(s, c) on a hinge basis of s interacted with the condition factors; LLR normalised per cell on non-truths."""

    def __init__(self, scorer: str, C: float = 1.0):
        self.scorer, self.C = scorer, C
        self.cols = SCORERS[scorer]

    def _z(self, f: pl.DataFrame) -> np.ndarray:
        return np.stack([np.ones(f.height), f["same"].to_numpy(), f["acq"].to_numpy() == 0, f["acq"].to_numpy() == 2,
                         f["ce"].to_numpy(), f["cnt"].to_numpy() == 0, f["cnt"].to_numpy() == 2], 1).astype(np.float64)

    def _phi(self, f: pl.DataFrame) -> np.ndarray:
        parts = []
        for col, knots, scale in zip(self.cols, self.knots, self.scale):
            s = f[col].to_numpy().astype(np.float64)
            parts.append(np.concatenate([s[:, None], np.maximum(s[:, None] - knots[None, :], 0)], 1) / scale)
        return np.concatenate(parts, 1)

    def _shape(self, f: pl.DataFrame) -> np.ndarray:
        """Design of f(s, c): basis x factors."""
        phi, z = self._phi(f), self._z(f)
        return (phi[:, :, None] * z[:, None, :]).reshape(f.height, -1)

    def fit(self, f: pl.DataFrame) -> LLR:
        from sklearn.linear_model import LogisticRegression

        f = f.filter(pl.all_horizontal(pl.col(c).is_not_null() for c in self.cols))
        self.knots = [np.unique(np.quantile(f[c].to_numpy(), [0.1, 0.3, 0.5, 0.7, 0.9])) for c in self.cols]
        self.scale = [float(f[c].std()) for c in self.cols]
        self.sources = sorted(f["source"].unique().to_list())
        shape = self._shape(f)
        nuis = np.concatenate([np.eye(36)[f["cell"].to_numpy()],
                               (f["source"].to_numpy()[:, None] == np.array(self.sources)[None, :]).astype(float)], 1)
        y = f["truth"].to_numpy()
        m = LogisticRegression(C=self.C, max_iter=5000).fit(np.concatenate([shape, nuis], 1), y)
        self.w = m.coef_[0][: shape.shape[1]]
        # per-cell normaliser over non-truth scores (pooled over count bins where a cell is thin)
        g = shape @ self.w
        neg = f.with_columns(g=pl.Series(g)).filter(~pl.col("truth"))
        by_cell = neg.group_by("cell").agg(pl.len(), lse=pl.col("g").exp().mean().log())
        by_coarse = neg.with_columns(k=pl.col("cell") // 3).group_by("k").agg(lse_k=pl.col("g").exp().mean().log())
        self.norm = by_cell, by_coarse
        self.n_pos, self.n = int(y.sum()), len(y)
        return self

    def __call__(self, f: pl.DataFrame) -> np.ndarray:
        """LLR per row (NaN where the scorer has no score)."""
        ok = f.select(pl.all_horizontal(pl.col(c).is_not_null() for c in self.cols)).to_series().to_numpy()
        g = np.full(f.height, np.nan)
        g[ok] = self._shape(f.filter(pl.Series(ok))) @ self.w
        by_cell, by_coarse = self.norm
        t = f.select("cell").with_columns(k=pl.col("cell") // 3).join(by_cell, on="cell", how="left", maintain_order="left").join(
            by_coarse, on="k", how="left", maintain_order="left")
        lse = np.where(t["len"].fill_null(0).to_numpy() >= 30, t["lse"].to_numpy(), t["lse_k"].to_numpy())
        return g - np.nan_to_num(lse.astype(float), nan=0.0)


def temperature(b, listed: np.ndarray, truth_row: np.ndarray, qmask: np.ndarray) -> float:
    """T maximising the listwise log-likelihood of the truth's rows under softmax(stage 2 / T), over queries `qmask`
    whose truth is listed."""
    from scipy.optimize import minimize_scalar

    s2 = np.where(listed, b.rows["stage2"], -np.inf)
    off = b.query_off
    qs = [i for i in np.flatnonzero(qmask) if truth_row[off[i]:off[i + 1]].any()]

    def nll(logt):
        t = np.exp(logt)
        tot = 0.0
        for i in qs:
            x = s2[off[i]:off[i + 1]] / t
            m = x.max()
            lse = np.log(np.exp(x - m).sum()) + m
            xt = x[truth_row[off[i]:off[i + 1]]]
            tot -= np.log(np.exp(xt - m).sum()) + m - lse
        return tot

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def stack_fit(x: np.ndarray, off: np.ndarray, truth_row: np.ndarray, qw: np.ndarray, qmask: np.ndarray) -> np.ndarray:
    """Weights w of a listwise softmax over rows of x @ w (x: [rows, F], -inf rows excluded via x[:, 0]) maximising
    the query-weighted log-likelihood of the truth's rows over queries `qmask` whose truth is listed."""
    from scipy.optimize import minimize

    has_t = np.add.reduceat(truth_row.astype(np.int64), off[:-1]) > 0
    qs = np.flatnonzero(qmask & has_t & (np.diff(off) > 0))
    sel = np.concatenate([np.arange(off[i], off[i + 1]) for i in qs])
    seg = np.concatenate([[0], np.cumsum(np.diff(off)[qs])])
    xs, ts, w_q = x[sel], truth_row[sel], qw[qs] / qw[qs].sum()
    ok = np.isfinite(xs[:, 0])
    xs = np.where(ok[:, None], np.nan_to_num(xs, neginf=0.0), 0.0)

    def nll(w):
        z = np.where(ok, xs @ w, -np.inf)
        m = np.maximum.reduceat(z, seg[:-1])
        e = np.exp(z - np.repeat(m, np.diff(seg)))
        lse = np.log(np.add.reduceat(e, seg[:-1]))
        lt = np.log(np.add.reduceat(np.where(ts, e, 0.0), seg[:-1]))
        p = e / np.repeat(np.exp(lse), np.diff(seg))
        pt = np.where(ts, e, 0.0) / np.repeat(np.exp(lt), np.diff(seg))
        g = ((p - pt)[:, None] * xs * np.repeat(w_q, np.diff(seg))[:, None]).sum(0)
        return float(-(w_q * (lt - lse)).sum()), g

    w0 = np.zeros(x.shape[1])
    w0[0] = 1.0
    return minimize(nll, w0, jac=True, method="L-BFGS-B").x


def halves(b, seed: int = 0) -> np.ndarray:
    """The read's query halves (stratified by stratum; same draw as `casmi.libmatch.read`)."""
    rng = np.random.default_rng(seed)
    strata = b.queries["stratum"].to_numpy()
    half = np.zeros(len(b.queries), int)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        half[rng.permutation(idx)[: len(idx) // 2]] = 1
    return half


def boot(diff: np.ndarray, strata: np.ndarray, weight: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Weighted mean of per-query differences and its 95% interval, resampling queries within strata."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    est = float((diff * weight).sum())
    bs = np.empty(n)
    for k in range(n):
        bs[k] = sum((diff[g][rng.integers(0, len(g), len(g))] * weight[g]).sum() for g in groups)
    return est, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def bench_read(name: str, ev: dict[str, pl.DataFrame], out: Path, report: dict) -> None:
    from casmi.bench import Bench
    from casmi.bench.__main__ import query_rr
    from casmi.libmatch.lists import structures

    b = Bench(ROOT / "data/bench/v3/dev", ROOT / "data")
    half = halves(b)
    lists = Lists.load(LISTS / name)
    nc = np.diff(lists.c_off)
    kid = structures().select("key", "key_id").unique("key")
    cand = pl.DataFrame({"li": np.repeat(np.arange(len(lists)), nc).astype(np.int64),
                         "ci": (np.arange(nc.sum()) - np.repeat(lists.c_off[:-1], nc)).astype(np.int64),
                         "key_id": lists.c_key}).join(kid, on="key_id")
    qi = np.repeat(np.arange(len(b.queries)), np.diff(b.query_off))
    listed = (b.rows["pool_row"] >= 0) & (b.rows["key"] != b"")
    rows = pl.DataFrame({"i": np.arange(len(qi)), "li": qi.astype(np.int64), "key": b.rows["key"].astype(str)})
    truth_row = (b.rows["key"].astype(str) == b.queries["truth_key"].to_numpy().astype(str)[qi]) & listed
    s2 = b.rows["stage2"]
    temps = {h: temperature(b, listed, truth_row, half != h) for h in (0, 1)}
    qcls = b.queries["cls"].to_numpy()
    qmix = np.array([MIX[c] for c in qcls]) / np.array([(qcls == c).sum() for c in qcls])
    report[f"{name}_temperature"] = temps
    cols = {"stage2": np.where(listed, s2, np.nan)}
    target = cells(ev[name]).join(cand.select("li", "ci", "key"), on=["li", "ci"])
    llr_rows = {}
    for scorer in SCORERS:
        per_half = []
        for h in (0, 1):
            # fit on the series lists and the other half's bench lists (all provenance conditions), apply to half h
            train = pl.concat([cells(ev[n]) for n in SERIES] + [cells(ev[n]).filter(pl.Series(half[ev[n]["li"].to_numpy()] != h))
                                                                for n in BENCH])
            model = LLR(scorer).fit(train)
            report[f"{name}_{scorer}_half{h}"] = {"rows": model.n, "truths": model.n_pos}
            tgt = target.filter(pl.Series(half[target["li"].to_numpy()] == h))
            per_half.append(tgt.select("li", "key", "truth").with_columns(llr=pl.Series(model(tgt)), T=pl.lit(temps[h])))
        # rivals' evidence in C1 vs C2 lists: equal for a per-key score; a list-relative score shifts it
        riv = pl.concat(per_half).filter(~pl.col("truth")).with_columns(
            c1=pl.col("li").is_in(pl.Series(np.flatnonzero(lists.label >= 0)).implode()))
        report[f"{name}_{scorer}_rival_llr"] = riv.group_by("c1").agg(pl.len(), pl.col("llr").mean().round(3),
                                                                      (pl.col("llr") > 0).mean().round(3).alias("share_pos")).sort("c1").to_dicts()
        llr = pl.concat(per_half).group_by("li", "key").agg(pl.col("llr").max(), pl.col("T").first())
        joined = rows.join(llr, on=["li", "key"], how="left").sort("i")
        e = joined["llr"].fill_null(0.0).fill_nan(0.0).to_numpy()
        t = joined["T"].fill_null(1.0).to_numpy()
        llr_rows[scorer] = e
        cols[f"llr_{scorer}"] = np.where(listed, s2 + t * e, np.nan)
        cols[f"llr_{scorer}_pos"] = np.where(listed, s2 + t * np.maximum(e, 0), np.nan)
        # decision layer: listwise softmax of stage 2, the evidence split by sign, and reference presence (a prior
        # term: whether the key has references at all), weights fit on the other half on the class mix
        has = joined["llr"].is_not_null().to_numpy().astype(float)
        x = np.stack([np.where(listed, s2, -np.inf), np.maximum(e, 0), np.minimum(e, 0), has], 1)
        stacked = np.full(len(qi), np.nan)
        for h in (0, 1):
            w = stack_fit(x, b.query_off, truth_row, qmix, half != h)
            report[f"{name}_{scorer}_stack_half{h}"] = [round(float(v), 4) for v in w]
            rows_h = (half[qi] == h) & listed
            stacked[rows_h] = np.nan_to_num(x[rows_h], neginf=0.0) @ w
        cols[f"stack_{scorer}"] = stacked
    rr = query_rr(b, cols, "all").with_columns(stratum=pl.Series(b.queries["stratum"].to_numpy()),
                                               cls=pl.Series(b.queries["cls"].to_numpy()))
    rr.write_parquet(out / f"{name}_rr.parquet")
    strata = rr["stratum"].to_numpy()
    cls = rr["cls"].to_numpy()
    mix_w = np.array([MIX[c] for c in cls]) / np.array([(cls == c).sum() for c in cls])
    res = {}
    for c in [k for k in cols if k != "stage2"]:
        d = (rr[c] - rr["stage2"]).to_numpy()
        res[c] = {"mix": boot(d, strata, mix_w)}
        for s in np.unique(strata):
            m = strata == s
            res[c][s] = (float(rr[c].to_numpy()[m].mean()),) + boot(d[m], strata[m], np.full(m.sum(), 1 / m.sum()))
    res["stage2"] = {s: float(rr["stage2"].to_numpy()[strata == s].mean()) for s in np.unique(strata)}
    report[name] = res
    print(name, json.dumps(res, indent=1), flush=True)


def llr_table(ev: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """The fitted LLR (all calibration sources) on a grid of s per condition cell, for the record."""
    train = pl.concat([cells(ev[n]) for n in SERIES + BENCH])
    rows = []
    for scorer in SCORERS:
        m = LLR(scorer).fit(train)
        col = SCORERS[scorer][0]
        q = np.quantile(train[col].drop_nulls().to_numpy(), [0.05, 0.25, 0.5, 0.75, 0.95])
        for same in (0, 1):
            for acq in (0, 1, 2):
                for cnt in (0, 2):
                    g = pl.DataFrame({col: q, **{c: q if acq > 0 else np.zeros(5) for c in SCORERS[scorer][1:]}, "same": [same] * 5, "acq": [acq] * 5, "ce": [0] * 5, "cnt": [cnt] * 5}).with_columns(
                        cell=pl.col("same") * 18 + pl.col("acq") * 6 + pl.col("ce") * 3 + pl.col("cnt"))
                    rows.append({"scorer": scorer, "same": same, "acq": acq, "cnt": cnt,
                                 **{f"q{p}": float(v) for p, v in zip((5, 25, 50, 75, 95), m(g))}})
    return pl.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ev = {n: evidence(n, a.out) for n in SERIES + BENCH}
    report = {}
    t = llr_table(ev)
    t.write_parquet(a.out / "llr_table.parquet")
    pl.Config.set_tbl_rows(40), pl.Config.set_tbl_cols(20), pl.Config.set_tbl_width_chars(200)
    print(t.with_columns(pl.selectors.float().round(2)))
    for name in ("bench_rivals_v2", "bench_drop_v2"):
        bench_read(name, ev, a.out, report)
    (a.out / "read.json").write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
