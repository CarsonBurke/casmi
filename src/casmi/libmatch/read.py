"""Read reference-reader scores on identical rows against the incumbents and the controls.

Scorers per evaluation list (candidate rows plus the null row, ci = -1): presence (1 / 0), count (references),
rule (the three hand rules), pair max (fine entropy max over the drawn pairs), gbm (`casmi.libmatch.control`) and
reader (`casmi.libmatch.train`). A key without references takes the list's null score.

Bench v3 dev (roster all, `casmi.bench.__main__.query_rr`): listed rows get the score of their key or the null
score; standalone scores have no tie-break. Fused: stage 2 + w x (score - null score) on referenced rows, w chosen
on one half of the queries (stratified by stratum) and applied to the other, both ways. Incumbent RR per query comes
from `diag_c1.py` (`rr_all.parquet`: lib_sim_max, stage 1/2, release on the same rows).

Series panels: the catalogue's same-formula keys (`metric_identities`) are the roster; unreferenced keys tie at the
null score; RR is `casmi.metric.expected_rr`. C1 is read on lists with >= 2 referenced keys and on all; C2 by the
share of queries whose null is above every referenced rival.

    python -m casmi.libmatch.read --reader data/libmatch/reader/v1 --out data/libmatch/reader/v1/read
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.libmatch.lists import OUT as LISTS, Lists, structures
from casmi.metric import expected_rr
from casmi.spectra import ROOT

CONTROL = ROOT / "data/libmatch/control/v1"
BASE = ("presence", "count", "rule", "ef_max", "gbm")
RR_ALL = ROOT / "data/tmp/libmatch_20261120/rr_all.parquet"
MIX = {"C1": 0.16, "C2": 0.45, "C3": 0.39}  # the headline's class mix (ABLATIONS.md, validation protocol)


def scores(name: str, reader: Path | None) -> pl.DataFrame:
    """(li, ci, truth, <scorer>...) with the null row at ci = -1."""
    c = pl.read_parquet(CONTROL / f"{name}.parquet").with_columns(
        presence=(1 - pl.col("is_null")).cast(pl.Float64), count=pl.col("count").fill_null(0.0),
        rule=pl.col("rule").fill_null(0.0), ef_max=pl.col("ef_max").fill_null(0.0))
    c = c.with_columns(pl.when(pl.col("is_null") == 1).then(0.0).otherwise(pl.col(k)).alias(k) for k in ("rule", "ef_max"))
    c = c.with_columns(pl.col("li").cast(pl.Int64), pl.col("ci").cast(pl.Int64))
    if reader is not None and (reader / f"{name}.parquet").exists():
        r = pl.read_parquet(reader / f"{name}.parquet").rename({"logit": "reader"})
        c = c.join(r.with_columns(pl.col("li").cast(pl.Int64), pl.col("ci").cast(pl.Int64)), on=["li", "ci"], how="left")
    return with_ref_only(c)


def scorer_names(frame: pl.DataFrame) -> list[str]:
    return [s for s in (*BASE, "reader", "gbm_ref", "reader_ref") if s in frame.columns]


def with_ref_only(frame: pl.DataFrame) -> pl.DataFrame:
    """`<scorer>_ref`: the learned scorers with the null placed below every referenced candidate of the list (the
    C1 ranking read, free of the null bias)."""
    out = frame
    for n in ("gbm", "reader"):
        if n in frame.columns:
            low = pl.col(n).filter(pl.col("ci") >= 0).min().over("li") - 1.0
            out = out.with_columns(pl.when(pl.col("ci") == -1).then(low.fill_null(0.0)).otherwise(pl.col(n)).alias(f"{n}_ref"))
    return out


def bench_read(name: str, reader: Path | None, seed: int = 0) -> tuple[pl.DataFrame, dict]:
    from casmi.bench import Bench
    from casmi.bench.__main__ import query_rr

    b = Bench(ROOT / "data/bench/v3/dev", ROOT / "data")
    lists = Lists.load(LISTS / name)
    sc = scores(name, reader)
    names = scorer_names(sc)
    nc = np.diff(lists.c_off)
    cand = pl.DataFrame({"li": np.repeat(np.arange(len(lists)), nc).astype(np.int64),
                         "ci": (np.arange(nc.sum()) - np.repeat(lists.c_off[:-1], nc)).astype(np.int64),
                         "key_id": lists.c_key})
    kid = structures().select("key", "key_id").unique("key")
    cand = cand.join(kid, on="key_id").join(sc, on=["li", "ci"])
    null = sc.filter(pl.col("ci") == -1).select("li", *[pl.col(n).alias(f"{n}_null") for n in names])
    qi = np.repeat(np.arange(len(b.queries)), np.diff(b.query_off))
    # bench list i is bench query i (both follow queries.parquet order)
    assert (lists.meta["qid"].to_numpy() == b.queries["qid"].to_numpy()).all()
    rows = pl.DataFrame({"i": np.arange(len(qi)), "li": qi.astype(np.int64), "key": b.rows["key"].astype(str)})
    cand = cand.with_columns(*[(pl.col(n) - pl.col(n).max().over("li")).alias(f"{n}_gap") for n in ("gbm", "reader") if n in names])
    gaps = [c for c in cand.columns if c.endswith("_gap")]
    rows = rows.join(cand.select(*dict.fromkeys(["li", "key", *names, "count", *gaps])), on=["li", "key"], how="left").join(
        null, on="li", how="left").sort("i")
    listed = (b.rows["pool_row"] >= 0) & (b.rows["key"] != b"")
    out = {}
    for n in names:
        # lists without a referenced key have no rows in the score files: every key ties (any constant)
        v = rows[n].fill_null(rows[f"{n}_null"]).fill_null(0.0).to_numpy().astype(np.float64)
        out[n] = np.where(listed, v, np.nan)
    s2 = b.rows["stage2"]
    # fused: stage 2 + w * (score - null) on referenced rows (0 elsewhere), w cross-fitted over halves
    rng = np.random.default_rng(seed)
    strata = b.queries["stratum"].to_numpy()
    half = np.zeros(len(b.queries), int)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        half[rng.permutation(idx)[: len(idx) // 2]] = 1
    # weights for the positive and negative parts of the evidence (a truth below the null is pushed down only
    # as far as the data ask), chosen on one half and applied to the other
    grid = np.concatenate([[0.0], np.geomspace(0.02, 5, 12)])
    cls = b.queries["cls"].to_numpy()
    mix_w = np.array([MIX[c] for c in cls]) / np.array([(cls == c).sum() for c in cls])
    s2_scale = float(np.nanstd(s2[listed]))
    chosen = {}
    for n in ("gbm", "reader"):
        if n not in names:
            continue
        delta = (rows[n] - rows[f"{n}_null"]).fill_null(0.0).to_numpy()
        nz = delta[(delta != 0) & np.isfinite(delta)]
        delta = np.nan_to_num(delta / (nz.std() if len(nz) > 1 else 1.0)) * s2_scale
        pos, neg = np.maximum(delta, 0), np.minimum(delta, 0)
        combos = [(a, c) for a in grid for c in grid]
        rr_grid = np.stack([query_rr(b, {"f": np.where(listed, s2 + a * pos + c * neg, np.nan)}, "all")["f"].to_numpy()
                            for a, c in combos])
        fused_rr = np.zeros(len(b.queries))
        for h in (0, 1):
            fit = half == h
            best = int(np.argmax(rr_grid[:, fit] @ mix_w[fit]))
            chosen[f"{n}_half{h}"] = [float(x) for x in combos[best]]
            fused_rr[~fit] = rr_grid[best, ~fit]
        out[f"fused_{n}"] = None
        chosen[f"fused_{n}_rr"] = fused_rr
        # gated: the evidence's weight depends on its sign, the candidate's reference count, and its gap to the
        # list's best referenced candidate (coordinate ascent over the grid on one half, applied to the other)
        cnt = rows["count"].fill_null(0.0).to_numpy()
        gap = rows[f"{n}_gap"].fill_null(0.0).to_numpy()
        gap = gap / (np.abs(gap[gap != 0]).std() if (gap != 0).sum() > 1 else 1.0) * s2_scale
        few = cnt <= 2
        feats = np.stack([pos * few, pos * ~few, neg * few, neg * ~few, gap])

        def rr_of(w):
            return query_rr(b, {"f": np.where(listed, s2 + w @ feats, np.nan)}, "all")["f"].to_numpy()

        gated_rr = np.zeros(len(b.queries))
        signed = np.concatenate([-grid[:0:-1], grid])
        for h in (0, 1):
            fit = half == h
            w = np.zeros(len(feats))
            best = rr_of(w)[fit] @ mix_w[fit]
            for _ in range(2):
                for j in range(len(feats)):
                    for v in (signed if j == 4 else grid):
                        trial = w.copy()
                        trial[j] = v
                        val = rr_of(trial)[fit] @ mix_w[fit]
                        if val > best + 1e-9:
                            best, w = val, trial
            chosen[f"{n}_gated_half{h}"] = w.round(4).tolist()
            gated_rr[~fit] = rr_of(w)[~fit]
        out[f"gated_{n}"] = None
        chosen[f"gated_{n}_rr"] = gated_rr
    std = {k: v for k, v in out.items() if v is not None}
    rr = query_rr(b, std, "all").with_row_index("qi")
    for n in ("gbm", "reader"):
        for kind in ("fused", "gated"):
            if f"{kind}_{n}_rr" in chosen:
                rr = rr.with_columns(pl.Series(f"{kind}_{n}", chosen.pop(f"{kind}_{n}_rr")))
    inc = pl.read_parquet(RR_ALL).select("qi", pl.col("lib").alias("lib_sim_max"), "stage2", "release")
    rr = rr.with_columns(pl.col("qi").cast(pl.Int64)).join(inc.with_columns(pl.col("qi").cast(pl.Int64)), on="qi")
    return rr, chosen


def series_read(name: str, reader: Path | None) -> pl.DataFrame:
    """Per query: per scorer the truth's expected RR within the catalogue roster, and whether the null tops a C2 list."""
    panel = name.split("_")[0]
    lists = Lists.load(LISTS / name)
    sc = scores(name, reader)
    names = scorer_names(sc)
    ros = pl.read_parquet(ROOT / f"data/bench/{panel}/catalogue-v1/rosters.parquet").select("qid", "metric_identities")
    meta = lists.meta.with_row_index("li").with_columns(pl.col("li").cast(pl.Int64)).join(ros, on="qid", how="left")
    n_ref = np.diff(lists.c_off)
    meta = meta.with_columns(n_ref=pl.Series(n_ref), c1=pl.Series(lists.label >= 0))
    out = meta.select("li", "qid", "n_ref", "c1", "metric_identities")
    for n in names:
        per = sc.group_by("li").agg(
            pl.col(n).filter(pl.col("ci") == -1).first().alias("null"),
            pl.col(n).filter(pl.col("truth") & (pl.col("ci") >= 0)).first().alias("t"),
            pl.col(n).filter(~pl.col("truth") & (pl.col("ci") >= 0)).alias("riv"))
        per = per.join(meta.select("li", "n_ref", "metric_identities"), on="li").sort("li")
        t = per["t"].to_numpy().astype(float)
        nul = per["null"].to_numpy().astype(float)
        riv = per["riv"].to_list()
        n_unref = np.maximum(per["metric_identities"].fill_null(0).to_numpy() - per["n_ref"].to_numpy(), 0)
        better = np.zeros(len(per), np.int64)
        tied = np.zeros(len(per), np.int64)
        null_top = np.zeros(len(per), bool)
        for j in range(len(per)):
            r = np.asarray(riv[j] or [], float)
            if np.isfinite(t[j]):          # referenced truth
                better[j] = (r > t[j]).sum() + (n_unref[j] if nul[j] > t[j] else 0)
                tied[j] = (r == t[j]).sum() + (n_unref[j] if nul[j] == t[j] else 0)
            else:                          # unreferenced truth: tied with the other unreferenced keys at null
                better[j] = (r > nul[j]).sum()
                tied[j] = (r == nul[j]).sum() + max(n_unref[j] - 1, 0)
                null_top[j] = (r < nul[j]).all()
        out = out.join(pl.DataFrame({"li": per["li"], n: expected_rr(better, tied), f"{n}_null_top": null_top}), on="li")
    return out


def summarise(frame: pl.DataFrame, by: str, cols: list[str]) -> pl.DataFrame:
    return frame.group_by(by).agg(pl.len(), *[pl.col(c).mean().round(4) for c in cols]).sort(by)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    report = {}
    pl.Config.set_tbl_rows(40), pl.Config.set_tbl_cols(30), pl.Config.set_tbl_width_chars(250)
    for name in ("bench_rivals_v2", "bench_drop_v2"):
        rr, chosen = bench_read(name, a.reader)
        rr.write_parquet(a.out / f"{name}_rr.parquet")
        cols = [c for c in rr.columns if c not in ("qi", "query_id", "panel", "stratum", "truth_retrieved") and not c.endswith("_truth_scored")]
        t = summarise(rr, "stratum", cols)
        print(name, chosen), print(t)
        report[name] = {"w": chosen, "by_stratum": t.to_dicts()}
    # own-key holdout C1 population: series queries with the truth's own library references kept (guard keys never
    # train); not the served condition, where panel C1 is 0
    for name in ("np-series_drop_v2", "np-series_rivals_v2"):
        s = series_read(name, a.reader)
        s.write_parquet(a.out / f"{name}_rr.parquet")
        names = [c for c in s.columns if c not in ("li", "qid", "n_ref", "c1", "metric_identities") and not c.endswith("_null_top")]
        c1 = s.filter(pl.col("c1")).with_columns(multi=pl.col("n_ref") >= 2)
        t1 = summarise(c1, "multi", names)
        c2 = s.filter(~pl.col("c1") & (pl.col("n_ref") > 0))
        t2 = c2.select(pl.len(), *[pl.col(f"{n}_null_top").mean().round(4) for n in names])
        print(name, "C1 by >= 2 referenced keys"), print(t1), print(name, "C2 (with a referenced rival): null on top"), print(t2)
        report[name] = {"c1": t1.to_dicts(), "c2_null_top": t2.to_dicts()}
    # served condition (guard spectra and keys withheld): every list is C2; the reader can only demote referenced
    # rivals below the null. Share of lists with a referenced rival whose null tops them, and rivals above the null.
    for name in ("np-series_rivals_served_v2", "enveda-series_rivals_served_v2"):
        if not (CONTROL / f"{name}.parquet").exists():
            continue
        sc = scores(name, a.reader)
        names = scorer_names(sc)
        per = sc.group_by("li").agg(*[(pl.col(n).filter(pl.col("ci") >= 0) > pl.col(n).filter(pl.col("ci") == -1).first()).sum().alias(n)
                                      for n in names], (pl.col("ci") >= 0).sum().alias("n_ref")).filter(pl.col("n_ref") > 0)
        t = per.select(pl.len(), pl.col("n_ref").mean().alias("rivals"),
                       *[(pl.col(n) == 0).mean().round(4).alias(f"{n}_null_top") for n in names],
                       *[pl.col(n).mean().round(3).alias(f"{n}_above_null") for n in names])
        print(name, "served (C2 only)"), print(t)
        report[name] = t.to_dicts()
    (a.out / "read.json").write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
