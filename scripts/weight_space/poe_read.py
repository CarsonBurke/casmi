"""Read the Stage-2 spline PoE artifacts as programs: per-feature functions, their data-weighted pushes, and
the training incentives that shaped them.

The PoE score is additive: s(row) = sum_j f_j(x_j) + sum_b w_b b(row). Each f_j is a 17-knot piecewise-linear
function on standardized x (training-row mean/SD, clipped at +-5 SD). Because it is additive, the exact
contribution of every feature to every row's score can be read off the weights; no refit or model run is needed.

Population: the frozen A3 shortlist the artifacts were fitted on (2,749 queries, 1.37M rows), each query scored by
its own held-out fold (OOF), as-is features (no NP clearing). Outputs data/tmp/weight_space_20261108/poe/.

    POLARS_MAX_THREADS=4 NUMBA_NUM_THREADS=4 uv run python scripts/weight_space/poe_read.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

import importlib.util

ROOT = Path(__file__).resolve().parents[2]
# The artifacts bind their runtime by hash; the live src/casmi/poe.py may have moved on. Load the bound copy.
_RUNTIME = ROOT / "data/tmp/poe_release_20261107/runtime_tree/src/casmi/poe.py"
_spec = importlib.util.spec_from_file_location("casmi_poe_bound", _RUNTIME)
poe_rt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(poe_rt)
CLIP, KNOTS, PoERanker, encode_design, feature_frame = (poe_rt.CLIP, poe_rt.KNOTS, poe_rt.PoERanker,
                                                         poe_rt.encode_design, poe_rt.feature_frame)

OUT = ROOT / "data/tmp/weight_space_20261108/poe"
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"
FOLDS = ROOT / "data/tmp/repair_top_20261025/gate/fold_map.parquet"
QUERIES = ROOT / "data/tmp/novelty_inverse_20261025/truth_novelty.parquet"
OOF = ROOT / "data/tmp/lb_diag_20261108/oof_scores.parquet"
ARTIFACTS = {"full": ROOT / "data/tmp/poe_release_20261107/full/poe_artifact.json",
             "route_free": ROOT / "data/tmp/poe_release_20261107/route_free/poe_artifact.json"}
LB_MIX = {"C1": 0.20, "C2": 0.61, "C3": 0.19}


def family(name: str) -> str:
    base = name.split(".")[0].split("=")[0]
    if base.startswith(("inv_",)):
        return "inv_embed"
    if base.startswith(("xe_", "joint_")):
        return "inv_cross"
    if base.startswith("fwd_"):
        return "forward"
    if base.startswith(("lib_", "in_library")):
        return "library"
    if base.startswith("ana_"):
        return "analog"
    if base.startswith("env_"):
        return "env"
    if base in ("generated", "guided", "edit_kind", "guided_kind", "n_routes", "guided_routes", "guided_sim",
                "guided_seed_literature") or base.startswith("seed_"):
        return "route"
    if base in ("ppm", "abs_ppm", "formula_share", "formula_literature"):
        return "mass_formula"
    return "db_prior"  # in_*, pc_*, coconut_*, lotus_*, np_likeness


def knot_table(r: PoERanker) -> dict:
    """Per feature and fold: knot values (centred so the data-weighted mean is irrelevant; we centre at the
    knot nearest the training mean, z=0) and raw-unit knot positions."""
    z = np.linspace(-CLIP, CLIP, KNOTS)
    F = len(r.continuous)
    out = {}
    for j, name in enumerate(r.continuous):
        folds = []
        for stats, theta in r.models:
            m, s = stats[name]
            v = theta[j * KNOTS:(j + 1) * KNOTS]
            folds.append({"x_raw": (m + s * z).tolist(), "f": (v - v[KNOTS // 2]).tolist(), "mean": m, "sd": s})
        out[name] = folds
    flags = {}
    for b, name in enumerate(r.flags):
        flags[name] = [float(theta[F * KNOTS + b]) for _, theta in r.models]
    return {"continuous": out, "flags": flags}


def contributions(r: PoERanker, t: pl.DataFrame, fold_of_row: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(rows x terms) exact OOF contribution of each continuous feature and flag, and the OOF score."""
    feats = feature_frame(t, r.continuous, r.flags, r.evidence, r.kinds)
    F, B = len(r.continuous), len(r.flags)
    C = np.zeros((t.height, F + B), np.float32)
    for k, (stats, theta) in enumerate(r.models):
        rows = np.flatnonzero(fold_of_row == k)
        idx, frac, flags = encode_design(feats[rows], r.continuous, r.flags, stats)
        lo, hi = theta[idx], theta[idx + 1]
        C[rows, :F] = lo * (1 - frac) + hi * frac
        C[rows, F:] = flags * theta[F * KNOTS:][None, :]
    return C, C.sum(1, dtype=np.float64), r.continuous + r.flags


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    t = pl.read_parquet(SHORT).sort("qid", "ik14")
    q = (pl.read_parquet(QUERIES).select("qid", "pool", "cls", "wh").with_columns(pl.col("wh").fill_null(0.0))
         .join(pl.read_parquet(FOLDS), on="qid", how="inner"))
    meta = t.select("qid", "ik14", "is_true").join(q, on="qid", how="left")
    fold_of_row = meta["fold"].to_numpy()
    qid = meta["qid"].to_numpy()
    true = meta["is_true"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    ends = np.r_[starts[1:], len(qid)]
    qtab = meta.unique("qid", keep="first", maintain_order=True)
    report = {"population": {"queries": int(len(starts)), "rows": int(t.height)}}
    oof = pl.read_parquet(OOF).sort("qid", "ik14")
    for tag, path in ARTIFACTS.items():
        r = PoERanker.load(path)
        report[tag] = {"knots": knot_table(r)}
        C, s, names = contributions(r, t, fold_of_row)
        ref = oof["s_full" if tag == "full" else "s_rf"].to_numpy()
        report[tag]["oof_parity_max_abs"] = float(np.abs(s - ref).max())
        fam = np.array([family(n) for n in names])
        fams = sorted(set(fam))
        G = np.stack([C[:, fam == f].sum(1) for f in fams], 1)
        # Per query: score-SD, top1-top2 gap, truth rank, per-term within-query SD and truth-minus-top-rival.
        nq = len(starts)
        term_sd = np.zeros((nq, len(names)), np.float32)
        fam_sd = np.zeros((nq, len(fams)), np.float32)
        d_term = np.full((nq, len(names)), np.nan, np.float32)
        d_fam = np.full((nq, len(fams)), np.nan, np.float32)
        top_gap = np.zeros(nq)
        found = np.zeros(nq, bool)
        rank = np.full(nq, np.nan)
        flip = np.zeros((nq, len(fams)), bool)   # removing this family changes the top-1 identity
        truth_top_drop = np.zeros((nq, len(fams)), bool)  # truth top-1 with it, not without it
        truth_top_gain = np.zeros((nq, len(fams)), bool)  # truth top-1 only without it
        for i, (a, b) in enumerate(zip(starts, ends, strict=True)):
            si, Ci, Gi, ti = s[a:b], C[a:b], G[a:b], true[a:b]
            term_sd[i] = Ci.std(0)
            fam_sd[i] = Gi.std(0)
            o = np.sort(si)[::-1]
            top_gap[i] = o[0] - o[1] if len(o) > 1 else np.nan
            top = int(np.argmax(si))
            if ti.any():
                found[i] = True
                bt = int(np.flatnonzero(ti)[np.argmax(si[ti])])
                neg = np.flatnonzero(~ti)
                rv = int(neg[np.argmax(si[neg])])
                rank[i] = 1 + int((si[neg] > si[bt]).sum())
                d_term[i] = Ci[bt] - Ci[rv]
                d_fam[i] = Gi[bt] - Gi[rv]
            for f in range(len(fams)):
                s2 = si - Gi[:, f]
                top2 = int(np.argmax(s2))
                flip[i, f] = top2 != top
                if ti.any():
                    truth_top_drop[i, f] = ti[top] and not ti[top2]
                    truth_top_gain[i, f] = (not ti[top]) and ti[top2]
        wh = qtab["wh"].to_numpy()
        cls, pool = qtab["cls"].to_numpy(), qtab["pool"].to_numpy()
        lb = np.zeros(nq)
        for c, m in LB_MIX.items():
            sel = cls == c
            lb[sel] = wh[sel] / wh[sel].sum() * m
        cells = sorted({f"{p}/{c}" for p, c in zip(pool, cls, strict=True)})
        cell = np.array([f"{p}/{c}" for p, c in zip(pool, cls, strict=True)])

        def wmean(x, w):
            ok = np.isfinite(x) & (w > 0)
            return float((x[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else None

        famrep = {}
        for f, name in enumerate(fams):
            famrep[name] = {
                "within_query_sd_headline": wmean(fam_sd[:, f], wh), "within_query_sd_lb": wmean(fam_sd[:, f], lb),
                "truth_minus_rival_headline": wmean(d_fam[:, f], wh), "truth_minus_rival_lb": wmean(d_fam[:, f], lb),
                "top1_flip_rate_lb": wmean(flip[:, f].astype(float), lb),
                "truth_top1_lost_without_lb": wmean(truth_top_drop[:, f].astype(float), lb),
                "truth_top1_gained_without_lb": wmean(truth_top_gain[:, f].astype(float), lb),
                "cells": {c: {"n": int((cell == c).sum()), "sd": wmean(fam_sd[cell == c, f], np.ones((cell == c).sum())),
                              "truth_minus_rival": wmean(d_fam[cell == c, f], np.ones((cell == c).sum())),
                              "flip": wmean(flip[cell == c, f].astype(float), np.ones((cell == c).sum())),
                              "lost_without": wmean(truth_top_drop[cell == c, f].astype(float), np.ones((cell == c).sum())),
                              "gained_without": wmean(truth_top_gain[cell == c, f].astype(float), np.ones((cell == c).sum()))}
                          for c in cells}}
        terms = {}
        for j, name in enumerate(names):
            terms[name] = {"family": fam[j], "within_query_sd_lb": wmean(term_sd[:, j], lb),
                           "truth_minus_rival_lb": wmean(d_term[:, j], lb),
                           "truth_minus_rival_C3": wmean(d_term[cls == "C3", j], lb[cls == "C3"]),
                           "truth_minus_rival_C2": wmean(d_term[cls == "C2", j], lb[cls == "C2"]),
                           "truth_minus_rival_C1": wmean(d_term[cls == "C1", j], lb[cls == "C1"])}
        report[tag].update(families=famrep, terms=terms,
                           score_scale={"median_top1_top2_gap": float(np.nanmedian(top_gap)),
                                        "median_within_query_score_sd": float(np.median(
                                            [s[a:b].std() for a, b in zip(starts, ends, strict=True)])),
                                        "median_truth_rank_found": float(np.nanmedian(rank))})
        # Row-level route push: distribution of the route family's contribution for truths and rivals by class,
        # relative to the query's median row (the function's softmax-relevant offset).
        if "route" in fams:
            f = fams.index("route")
            rel = G[:, f] - np.repeat([np.median(G[a:b, f]) for a, b in zip(starts, ends, strict=True)], ends - starts)
            cr = np.repeat(cls, ends - starts)
            dist = {}
            for c in ("C1", "C2", "C3"):
                for lab, m in (("truth", true), ("rival", ~true)):
                    x = rel[(cr == c) & m]
                    dist[f"{c}/{lab}"] = {p: float(np.percentile(x, p)) for p in (5, 25, 50, 75, 95, 99)}
            report[tag]["route_push_vs_query_median"] = dist
        np.save(OUT / f"contrib_{tag}.npy", C)
        print(tag, f"parity {report[tag]['oof_parity_max_abs']:.2e}", f"{time.time()-t0:.0f}s", flush=True)
    # Incentives: how truth and rivals differ on route variables in the training lists (what any combiner fitted
    # on these lists is paid to learn). Log-odds per bin relative to the class's base rate.
    tt = t.select("qid", "is_true", "generated", "guided", "n_routes", "guided_routes", "guided_sim",
                  "in_pubchem", "in_coconut", "in_lotus").join(q.select("qid", "cls", "pool"), on="qid")
    tt = tt.with_columns(indb=pl.any_horizontal(pl.col(c).fill_null(False) for c in ("in_pubchem", "in_coconut", "in_lotus")),
                         routes=(pl.col("n_routes").fill_null(0) + pl.col("guided_routes").fill_null(0)))
    tt = tt.with_columns(rbin=pl.col("routes").cut([0, 1, 2, 4, 8, 16], left_closed=False).cast(pl.String))
    inc = (tt.group_by("cls", "indb", "rbin").agg(n=pl.len(), truths=pl.col("is_true").sum())
           .sort("cls", "indb", "rbin"))
    report["incentive_route_bins"] = inc.to_dicts()
    # Truth-vs-rival route counts per query: share of queries where the truth has more routes than the median rival.
    per_q = (tt.group_by("qid", "cls").agg(
        truth_routes=pl.col("routes").filter(pl.col("is_true")).max(),
        rival_med=pl.col("routes").filter(~pl.col("is_true")).median(),
        rival_p90=pl.col("routes").filter(~pl.col("is_true")).quantile(0.9),
        nondb_rivals=(~pl.col("indb") & ~pl.col("is_true")).sum()).drop_nulls("truth_routes"))
    report["incentive_truth_vs_rivals"] = (per_q.group_by("cls").agg(
        n=pl.len(), truth_routes_med=pl.col("truth_routes").median(), rival_med=pl.col("rival_med").median(),
        truth_gt_rival_p90=(pl.col("truth_routes") > pl.col("rival_p90")).mean(),
        nondb_rivals_med=pl.col("nondb_rivals").median()).sort("cls").to_dicts())
    (OUT / "poe_read.json").write_text(json.dumps(report, indent=1, default=float))
    print("done", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
