"""Probe consistency: target mixes of eval instances that reproduce the four pure LB probes, and what W1, A3 and
P6 (raw and adapted by `casmi.prior_shift`) would score under them (CPU; rows from `extract.py`).

Probes and their public LB: PubChem popularity .121, NP-DB members first .173, members last .010, guided no-DB
products first (W0) .074. Probe RRs are over the full eval pools (`data/tmp/lb_forensics_20261109/rr.parquet`).
A mix is the base (LB-mix eval plus e180 at 10 % of the C2/C3 mass) tilted by exp(τ·ψ) over query-level truth
attributes ψ (class, NP clearing, truth popularity bin, truth routes >= 2, e180 pool), with an unreachable share
z on which every system and probe scores 0. Mixes are sampled by drawing τ0 from N(0, 1), then minimising
χ²(probes) + |τ - τ0|² / 2; mixes with χ² <= 4 are kept. This uses the LB probes only, never system LB scores;
the systems' LB values are compared afterwards.

The tilts are not identified by four numbers; the kept set is a spread of consistent mixes, not a posterior.
The ridge grid is evaluated on every mix (one EM on n served draws per ridge, scored on the whole mix): a
family of probe-informed simulated shifts that is reported beside `select.py`'s, not used to select the ridge.
Writes <dir>/probe_mixes.parquet and prints the summary.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate import DIR, RIDGES, System, instance_meta  # noqa: E402

from casmi.prior_shift import DEFAULT_FACTORS, Patterns, falls_back, fit_shift  # noqa: E402

PROBES = {"prior": .121, "np_prior": .173, "np_last": .010, "pnov": .074}
SYSTEMS = {"W1": .484, "A3": .455, "P6": .408}
N_PUBLIC = 133


def design(meta: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    pop = meta["truth_pop"].fill_null(0).to_numpy()
    popbin = (pop >= 1.5).astype(int) + (pop >= 4.5) + (pop >= 8.0)
    cls, pool = meta["cls"].to_numpy(), meta["pool"].to_numpy()
    cols = {"C1": cls == "C1", "C3": cls == "C3", "cleared": meta["cleared"].to_numpy(),
            "pop1": popbin == 1, "pop2": popbin == 2, "pop3": popbin == 3,
            "routes2": meta["truth_routes"].fill_null(0).to_numpy() >= 2, "e180": pool == "e180"}
    return np.column_stack(list(cols.values())).astype(float), list(cols)


def base_weights(meta: pl.DataFrame) -> np.ndarray:
    w = meta["w_src"].to_numpy().copy()
    cls, e180 = meta["cls"].to_numpy(), meta["pool"].to_numpy() == "e180"
    for c in ("C2", "C3"):
        m = cls == c
        w[m & e180] = 0.1 * w[m].sum() / (m & e180).sum()
    return w / w.sum()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--ridge", type=float, required=True,
                    help="the adaptation's ridge, selected in simulate.py (one of simulate.RIDGES)")
    ap.add_argument("--n", type=int, default=400, help="served queries per EM fit")
    args = ap.parse_args()
    patterns = Patterns(DEFAULT_FACTORS)
    q = pl.read_parquet(DIR / "queries.parquet")
    systems = {name: System(name, patterns, q) for name in SYSTEMS}
    # A common instance universe: (qid, cleared) present in every system.
    common = set.intersection(*(set(s.ids.tolist()) for s in systems.values()))
    ref = systems["A3"]
    keep = np.array([i in common for i in ref.ids])
    meta = instance_meta(q, ref).filter(pl.Series(keep))
    ids = meta["inst"].to_numpy()
    pos = {n: np.searchsorted(s.ids, ids) for n, s in systems.items()}
    for n, s in systems.items():
        assert (s.ids[pos[n]] == ids).all()
    clr = meta["cleared"].to_numpy()
    probe = np.column_stack([np.where(clr, meta[f"{p}_clr"].fill_null(0).to_numpy(), meta[p].fill_null(0).to_numpy())
                             for p in PROBES])
    lb = np.array(list(PROBES.values()))
    se = np.maximum(np.sqrt(lb * (1 - lb) / N_PUBLIC), 0.01)
    X, names = design(meta)
    w0 = base_weights(meta)
    raw = {n: systems[n].raw_rr[pos[n]] for n in SYSTEMS}
    print("base mix: probes " + " ".join(f"{p} {v:.3f}" for p, v in zip(PROBES, w0 @ probe, strict=True))
          + " | systems " + " ".join(f"{n} {w0 @ raw[n]:.3f}" for n in SYSTEMS), flush=True)

    def weights(x: np.ndarray) -> tuple[np.ndarray, float]:
        logit = np.log(w0) + X @ x[:-1]
        w = np.exp(logit - logit.max())
        return w / w.sum(), 1 / (1 + np.exp(-x[-1]))

    def chi2(x: np.ndarray) -> float:
        w, z = weights(x)
        return float((((1 - z) * (w @ probe) - lb) / se) @ (((1 - z) * (w @ probe) - lb) / se))

    rng = np.random.default_rng(0)
    pooled = {n: s.cal_x for n, s in systems.items()}
    out = []
    for d in range(args.draws):
        x0 = np.r_[rng.normal(0, 1, X.shape[1]), rng.normal(0, 1.5)]
        res = minimize(lambda x, x0=x0: chi2(x) + 0.5 * np.sum((x - x0) ** 2), x0, method="L-BFGS-B")
        c = chi2(res.x)
        if c > 4:
            continue
        w, z = weights(res.x)
        row = {"draw": d, "chi2": c, "z": z, **{f"tau_{k}": v for k, v in zip(names, res.x[:-1], strict=True)},
               **{f"probe_{p}": (1 - z) * v for p, v in zip(PROBES, w @ probe, strict=True)},
               "share_C1": w[X[:, 0] == 1].sum(), "share_C3": w[X[:, 1] == 1].sum(),
               "share_cleared": w[clr].sum(), "share_e180": w[X[:, 7] == 1].sum()}
        for n in SYSTEMS:
            s, p = systems[n], pos[n]
            row[f"{n}_raw"] = (1 - z) * float(w @ raw[n])
            # Population EM (no estimation noise) and one EM on n served draws. Unreachable queries are served
            # like the others (only their truths are missing), so EM sees lists drawn from w either way.
            sh = fit_shift(s.mass[p], s.null[p], pooled[n], ridge=1e-6, weights=w * len(w))
            row[f"{n}_popem"] = (1 - z) * float(w @ (raw[n] if falls_back(sh) else s.rr(p, sh.theta)))
            row[f"{n}_cal"] = (1 - z) * float(w @ s.cal_rr[p])
            # One EM per ridge on the same n served draws; its tilt is scored on the whole mix.
            idx = rng.choice(len(w), size=args.n, p=w)
            for ridge in RIDGES:
                sh_n = fit_shift(s.mass[p[idx]], s.null[p[idx]], pooled[n], ridge=ridge)
                served = raw[n] if falls_back(sh_n) else s.rr(p, sh_n.theta)  # serving's fallback rule
                row[f"{n}_em_r{ridge:g}"] = (1 - z) * float(w @ served)
            row[f"{n}_em"] = row[f"{n}_em_r{args.ridge:g}"]
        out.append(row)
    df = pl.DataFrame(out)
    df.write_parquet(DIR / "probe_mixes.parquet")
    print(f"kept {df.height}/{args.draws} probe-consistent mixes", flush=True)
    order = ((df["W1_raw"] > df["A3_raw"]) & (df["A3_raw"] > df["P6_raw"])).mean()
    print(f"raw W1 > A3 > P6 in {order:.2%} of mixes; W1 > A3 in {(df['W1_raw'] > df['A3_raw']).mean():.2%}; "
          f"A3 > P6 in {(df['A3_raw'] > df['P6_raw']).mean():.2%}", flush=True)
    for n in SYSTEMS:
        gains = {f"r{r:g}": (df[f"{n}_em_r{r:g}"] - df[f"{n}_raw"]).mean() for r in RIDGES}
        print(f"{n}: mean adapted - raw over mixes by ridge {gains}; cal - raw {(df[f'{n}_cal'] - df[f'{n}_raw']).mean():+.4f}; "
              f"population EM - raw {(df[f'{n}_popem'] - df[f'{n}_raw']).mean():+.4f}", flush=True)
    for kind in ("raw", "em", "popem"):
        o = ((df[f"W1_{kind}"] > df[f"A3_{kind}"]) & (df[f"A3_{kind}"] > df[f"P6_{kind}"])).mean()
        print(f"{kind}: W1 > A3 > P6 in {o:.2%} of mixes", flush=True)
    cols = [c for c in df.columns if c.startswith(("W1_", "A3_", "P6_", "share_", "z", "probe_", "tau_"))
            and "_em_r" not in c]
    print(df.select(cols).describe(percentiles=(0.05, 0.5, 0.95)).transpose(include_header=True), flush=True)


if __name__ == "__main__":
    main()
