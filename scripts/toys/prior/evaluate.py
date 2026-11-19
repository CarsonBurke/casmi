"""T-P read: every design's prior-only ranking and its combination with toy-observe's confusion model, per panel.

A design is a score per truth (q) and per rival (q, row): higher = more likely the answer. Designs missing from disk
are skipped. Metrics (per panel and cell):
- rr_conf     prior-only expected RR of the truth among its confusable rivals (Tanimoto > .3)
- rr_win      prior-only expected RR over the whole same-formula window (designs scored on every rival)
- won_np/won_non  share of the expected confusion mass (sum pm) the prior resolves among catalogued / other rivals
- auc_np/auc_non  unweighted P(truth above rival) on confusable catalogued / other rivals (ties 1/2)
- auc_np0     auc_np over catalogued rivals without literature hits (popularity-matched in the lit-0 cells)
- auc_npm     auc_np over catalogued rivals selected like the truth: same measured status (corpus spectra) and same
              literature bin (0, 1-10, >10); the symmetry null for job 1 (.5 for any prior if truths were drawn like
              these rivals)
- ceil        RR@25 with rival i above the truth w.p. min(1, 2 pm_i a_i), a_i = P(prior places i above), times
              (1 - pi_e180): pm_i is half of a confusion zone of width 2 pm_i inside which the prior decides, so a
              coin-flip prior (a = 1/2) reproduces spectrum-only exactly
- ceil_t      the same with the catalogue flag first and the design breaking ties (the rule for a listed truth)
Spectrum-only (`spectrum`) and the flag alone (`t`) are rows of the same table.

    PYTHONPATH=src python scripts/toys/prior/evaluate.py [--p pm|p1]
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi.e2s.isomers import IsomerStore
from casmi.studies import prior as pr

OUT = "data/tmp/toys_20261119/prior/"
pl.Config.set_tbl_rows(200)
pl.Config.set_tbl_width_chars(250)
pl.Config.set_fmt_str_lengths(40)


def cells(Q):
    """(name, mask over Q) of the read's cells."""
    p = Q["panel"].to_numpy()
    lit = Q["lit"].to_numpy()
    pool = Q["pool"].fill_null("").to_numpy()
    out = [(f"{x}", p == x) for x in ("X", "L", "M", "N")]
    out += [
        ("M lit 0", (p == "M") & (lit == 0)),
        ("M lit 1-10", (p == "M") & (lit > 0) & (lit <= 10)),
        ("M lit >10", (p == "M") & (lit > 10)),
        ("N z_np", (p == "N") & (pool == "z_np")),
        ("N z_other", (p == "N") & (pool == "z_other")),
    ]
    return out


def load_designs(Q, R):
    """{name: (t_score per q, r_score per rival row of R, scored-on-every-rival)}."""
    nq = len(Q)
    d = {"uniform": (np.zeros(nq), np.zeros(R.height), True)}
    t_np = Q["t_np"].to_numpy().astype(float)
    t_np = np.where(Q["panel"].to_numpy() == "N", 0.0, t_np)
    d["t"] = (t_np, R["np"].to_numpy().astype(float), True)
    if os.path.exists(OUT + "score_npl.parquet"):
        s = pl.read_parquet(OUT + "score_npl.parquet")
        ts = s.filter(kind="t").sort("id")["score"].to_numpy()
        rs = (
            R.select("row")
            .join(
                s.filter(kind="r").select(pl.col("id").alias("row"), "score"),
                on="row",
                how="left",
                maintain_order="left",
            )["score"]
            .fill_null(np.nan)
            .to_numpy()
        )
        d["np_likeness"] = (ts, rs, False)
    for f in sorted(os.listdir(OUT)):
        if f.startswith("score_") and f.endswith(".parquet") and f != "score_npl.parquet":
            name = f[6:-8]
            s = pl.read_parquet(OUT + f)  # q, row (-1 = the truth), score
            t = s.filter(pl.col("row") < 0).sort("q")
            ts = np.full(nq, np.nan)
            ts[t["q"].to_numpy()] = t["score"].to_numpy()
            rs = (
                R.select("q", "row")
                .join(s.filter(pl.col("row") >= 0), on=["q", "row"], how="left", maintain_order="left")[
                    "score"
                ]
                .fill_null(np.nan)
                .to_numpy()
            )
            # scored on every rival of the queries it scores (a few unscorable rivals are ties)
            mine = np.isfinite(ts)[R["q"].to_numpy()]
            full = bool(np.isfinite(rs[mine]).mean() > 0.999)
            d[name] = (ts, rs, full)
    return d


def lit_bin(lit):
    return np.where(lit == 0, 0, np.where(lit <= 10, 1, 2))


def matched_rivals(Q, R):
    """Per rival: catalogued, and selected like its truth (measured status and literature bin). Truth selection: X and
    M are measured catalogue NPs, L unmeasured ones; N truths are not catalogued (never matched)."""
    s = IsomerStore(unmasked=True)
    own = np.asarray(s.anchors.own)
    measured_rows = np.unique(own[own >= 0])
    rows = R["row"].to_numpy()
    r_meas = measured_rows[np.minimum(np.searchsorted(measured_rows, rows), len(measured_rows) - 1)] == rows
    panel = Q["panel"].to_numpy()
    t_meas = np.isin(panel, ["X", "M"])
    t_ok = panel != "N"
    q = R["q"].to_numpy()
    t_bin = lit_bin(Q["lit"].fill_null(0).to_numpy())
    r_bin = lit_bin(R["lit"].fill_null(-1).to_numpy())
    return (
        R["np"].to_numpy()
        & t_ok[q]
        & (r_meas == t_meas[q])
        & (r_bin == t_bin[q])
        & (R["lit"].is_not_null().to_numpy())
    )


def read(Q, R, designs, pcol, pi):
    q = R["q"].to_numpy()
    conf = R["tan"].to_numpy() > 0.3
    p = R[pcol].to_numpy()
    is_np = R["np"].to_numpy()
    lit0 = R["lit"].to_numpy() == 0
    matched = R["matched"].to_numpy()
    nq = len(Q)
    flag_t = designs["t"][0]
    flag_r = designs["t"][1]
    rows = []
    for name, (ts, rs, full) in designs.items():
        a = pr.above(ts[q], rs)
        a_t = pr.above(flag_t[q], flag_r)
        a_lex = np.where(a_t == 0.5, a, a_t)  # flag first, the design within flag ties
        rr_conf = pr.prior_rr(np.concatenate([[0], np.cumsum(np.bincount(q, minlength=nq))]), ts, rs, conf)
        rr_win = (
            pr.prior_rr(np.concatenate([[0], np.cumsum(np.bincount(q, minlength=nq))]), ts, rs)
            if full
            else None
        )
        c = np.flatnonzero(conf)
        off_c = np.concatenate([[0], np.cumsum(np.bincount(q[c], minlength=nq))])
        ceil = pr.pb_rr(off_c, np.minimum(1.0, 2 * p[c] * a[c]))[0] * (1 - pi)
        ceil_t = pr.pb_rr(off_c, np.minimum(1.0, 2 * p[c] * a_lex[c]))[0] * (1 - pi)
        for cell, m in cells(Q):
            m = m & np.isfinite(ts) if name not in ("uniform", "t") else m
            if not m.any():
                continue  # the design does not score this cell's truths
            mr = m[q]
            k_np, k_non = conf & mr & is_np, conf & mr & ~is_np
            rows.append(
                {
                    "design": name,
                    "cell": cell,
                    "n": int(m.sum()),
                    "rr_conf": float(rr_conf[m].mean()),
                    "rr_win": float(rr_win[m].mean()) if full else None,
                    "won_np": pr.won_mass(p, a, k_np),
                    "won_non": pr.won_mass(p, a, k_non),
                    "auc_np": float(1 - a[k_np].mean()) if k_np.any() else None,
                    "auc_non": float(1 - a[k_non].mean()) if k_non.any() else None,
                    "auc_np0": float(1 - a[k_np & lit0].mean()) if (k_np & lit0).any() else None,
                    "auc_npm": float(1 - a[k_np & matched].mean()) if (k_np & matched).any() else None,
                    "n_npm": int((k_np & matched).sum()),
                    "ceil": float(ceil[m].mean()),
                    "ceil_t": float(ceil_t[m].mean()),
                    "e_np": float(p[k_np].sum() / m.sum()),
                    "e_non": float(p[k_non].sum() / m.sum()),
                }
            )
    return pl.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", default="pm")
    args = ap.parse_args()
    pi = json.loads(Path(OUT + "ptable.json").read_text())["pi_e180"]
    Q = pl.read_parquet(OUT + "queries.parquet")
    R = pl.read_parquet(OUT + "rivals.parquet", columns=["q", "row", "tan", "p1", "pm", "np", "lit"])
    assert (Q["q"].to_numpy() == np.arange(len(Q))).all()
    R = R.with_columns(matched=matched_rivals(Q, R))
    designs = load_designs(Q, R)
    T = read(Q, R, designs, args.p, pi)
    print(f"== confusion model: {args.p}; pi {pi:.4f}")
    # spectrum only: every confusable rival above with its p (the prior never helps): ceil of a design that always loses
    q = R["q"].to_numpy()
    conf = np.flatnonzero(R["tan"].to_numpy() > 0.3)
    off_c = np.concatenate([[0], np.cumsum(np.bincount(q[conf], minlength=len(Q)))])
    spec = pr.pb_rr(off_c, R[args.p].to_numpy()[conf])[0] * (1 - pi)
    print(pl.DataFrame([{"cell": c, "spectrum_only": float(spec[m].mean())} for c, m in cells(Q)]))
    print(T.group_by("cell").agg(pl.col("n", "e_np", "e_non").first()).sort("cell"))
    with pl.Config(float_precision=3, tbl_cols=20):
        print(
            T.select(
                "cell",
                "design",
                "rr_conf",
                "rr_win",
                "auc_np",
                "auc_np0",
                "auc_npm",
                "auc_non",
                "won_np",
                "won_non",
                "ceil",
                "ceil_t",
            )
        )
    T.write_parquet(OUT + f"read_{args.p}.parquet")
