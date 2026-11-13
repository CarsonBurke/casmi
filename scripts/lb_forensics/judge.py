"""LB-calibrated stratum judge with leave-one-submission-out validation.

Model: the public LB score of system s is a mixture of its mean expected RR over pre-specified eval strata,
    LB_s ~ sum_k w_k mu_sk,   w >= 0, sum w = 1,
with an all-zero stratum Z (truths no system reaches). Each LB score has sampling variance (mixture variance of
per-query RR over `n_public` molecules) plus a per-system model error tau (tau_probe for the four probes, which
are near-exact functions of truth DB status and popularity). Weights are the weighted-least-squares optimum on
the simplex.

Bases are fixed before fitting (see BASES). The primary basis is `K8`; `K0` reproduces the old posterior judge's
components without its obscurity knob; `Kr` splits members by truth regeneration (route count) instead of
popularity.

Validation: leave one LB system out (probes always kept), refit, predict it. Also leave W1, A3 and P6 out together
and predict their order. The LB_MIX judge (headline weights at class mix C1 .20 / C2 .61 / C3 .19, np/pub only,
NON_NP_SHARE .22 clearing) is the comparator, mapped to LB by an offset or affine map fitted on the same training
systems.

    uv run python scripts/lb_forensics/judge.py [--tau 0.02] [--boot 200] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
RR = ROOT / "data/tmp/lb_forensics_20261109/rr.parquet"
LB = {"prior": .121, "np_prior": .173, "np_last": .010, "pnov": .074, "e7": .322, "v2base": .320, "k_np22": .351,
      "e7fix_k": .355, "joint_x2_hn": .381, "v3_frag_s2": .465, "v3_jepa_s2": .451, "s2_readout": .458,
      "npv_s2": .454, "W1": .484, "P6": .408, "A3": .455}
PROBES = ("prior", "np_prior", "np_last", "pnov")
NON_NP_SHARE = 0.22
LB_MIX = {"C1": .20, "C2": .61, "C3": .19}

hp = pl.col("pool").is_in(["np", "pub"])
cls = pl.col("cls")
mem = pl.col("truth_member").cast(pl.Float64).fill_null(1.0) == 1
popular = pl.col("truth_pop").fill_null(0.0) > 5
routes2 = pl.col("truth_routes").fill_null(0) >= 2
lowcov = pl.col("nn_lib") <= 0.6  # library-series coverage of the truth (Oct 2 audit, bias 1)
# name -> (row filter, use cleared columns)
BASES: dict[str, dict[str, tuple[pl.Expr, bool]]] = {
    "K8": {
        "C1": (hp & (cls == "C1"), False),
        "C2pop": (hp & (cls == "C2") & mem & popular, False),
        "C2obs": (hp & (cls == "C2") & mem & ~popular, False),
        "Npop": (hp & cls.is_in(["C1", "C2"]), True),
        "U": ((pl.col("pool") == "e180") & (cls == "C2"), False),
        "C3": (hp & (cls == "C3"), False),
        "C3u": ((pl.col("pool") == "e180") & (cls == "C3"), False),
    },
    "K0": {
        "C1": (hp & (cls == "C1"), False),
        "C1n": (hp & (cls == "C1"), True),
        "C2": (hp & (cls == "C2"), False),
        "C2n": (hp & (cls == "C2"), True),
        "U": ((pl.col("pool") == "e180") & (cls == "C2"), False),
        "C3": (hp & (cls == "C3"), False),
    },
    # Added after K8/K0/Kr failed LOO on the v2-era systems (post hoc): split members and C3 by coverage.
    "Kc": {
        "C1": (hp & (cls == "C1"), False),
        "C2lc": (hp & (cls == "C2") & mem & lowcov, False),
        "C2hc": (hp & (cls == "C2") & mem & ~lowcov, False),
        "Npop": (hp & cls.is_in(["C1", "C2"]), True),
        "U": ((pl.col("pool") == "e180") & (cls == "C2"), False),
        "C3lc": (hp & (cls == "C3") & lowcov, False),
        "C3hc": (hp & (cls == "C3") & ~lowcov, False),
        "C3u": ((pl.col("pool") == "e180") & (cls == "C3"), False),
    },
    "Kr": {
        "C1": (hp & (cls == "C1"), False),
        "C2hi": (hp & (cls == "C2") & mem & routes2, False),
        "C2lo": (hp & (cls == "C2") & mem & ~routes2, False),
        "Npop": (hp & cls.is_in(["C1", "C2"]), True),
        "U": ((pl.col("pool") == "e180") & (cls == "C2"), False),
        "C3": (hp & (cls == "C3"), False),
        "C3u": ((pl.col("pool") == "e180") & (cls == "C3"), False),
    },
}


def strata(df: pl.DataFrame, basis: str, systems: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per stratum: row indices into df and the (Q, S) RR matrix; Z is appended by the caller."""
    d = df.with_row_index("row")
    out = []
    for cond, clr in BASES[basis].values():
        sub = d.filter(cond)
        cols = [f"{s}_clr" if clr else s for s in systems]
        out.append((sub["row"].to_numpy(), sub.select(cols).to_numpy()))
    return out


def moments(st: list, counts: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """mu (S, K+1) and E[x^2] (S, K+1), Z last (zeros). `counts` (rows,) are bootstrap multiplicities."""
    mus, m2s = [], []
    for rows, x in st:
        c = np.ones(len(rows)) if counts is None else counts[rows]
        c = c / c.sum()
        mus.append(c @ x)
        m2s.append(c @ x ** 2)
    s = st[0][1].shape[1]
    return np.c_[np.array(mus).T, np.zeros(s)], np.c_[np.array(m2s).T, np.zeros(s)]


def fit(mu: np.ndarray, m2: np.ndarray, y: np.ndarray, is_probe: np.ndarray, tau: float, tau_probe: float,
        n_public: int, iters: int = 3) -> np.ndarray:
    k = mu.shape[1]
    w = np.full(k, 1 / k)
    for _ in range(iters):  # sampling variance depends on w: fixed-point on the weights
        pred = mu @ w
        var = np.maximum(m2 @ w - pred ** 2, 1e-6) / n_public + np.where(is_probe, tau_probe, tau) ** 2
        def obj(v: np.ndarray) -> float:
            return float((((y - mu @ v) ** 2) / var).sum())
        def grad(v: np.ndarray) -> np.ndarray:
            return -2 * mu.T @ ((y - mu @ v) / var)
        r = minimize(obj, w, jac=grad, method="SLSQP", bounds=[(0, 1)] * k,
                     constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1, "jac": lambda v: np.ones_like(v)}],
                     options={"ftol": 1e-12, "maxiter": 500})
        w = np.clip(r.x, 0, None)
        w /= w.sum()
    return w


def lbmix_values(df: pl.DataFrame, systems: list[str]) -> np.ndarray:
    """The LB_MIX offline readout per system (np/pub, headline weights `wh` rescaled to LB_MIX, cleared share .22)."""
    q = df.filter(hp & (pl.col("wh").fill_null(0) > 0))
    share = q.group_by("cls").agg(pl.col("wh").sum().alias("m"))
    tot = share["m"].sum()
    sh = dict(zip(share["cls"], share["m"] / tot, strict=True))
    wq = q["wh"].to_numpy() * np.array([LB_MIX[c] / sh[c] for c in q["cls"]])
    return np.array([float(wq @ ((1 - NON_NP_SHARE) * q[s].to_numpy() + NON_NP_SHARE * q[f"{s}_clr"].to_numpy()))
                     for s in systems])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--basis", nargs="+", default=["K8", "K0", "Kr", "Kc"])
    ap.add_argument("--col", nargs="*", default=["A3=A3bag"], help="LB system = rr.parquet column (default A3's bag)")
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--tau-probe", type=float, default=0.005)
    ap.add_argument("--n-public", type=int, default=133)
    ap.add_argument("--boot", type=int, default=0, help="eval-query bootstrap draws for weight stability")
    ap.add_argument("--predict", nargs="*", default=[], help="extra columns in rr.parquet to predict (not fitted)")
    ap.add_argument("--rr", type=Path, default=RR)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    df = pl.read_parquet(args.rr)
    for spec in args.col:
        name, col = spec.split("=")
        df = df.with_columns(pl.col(col).alias(name), pl.col(f"{col}_clr").alias(f"{name}_clr"))
    systems = list(LB) + [p for p in args.predict if p not in LB]
    fitted = list(LB)
    y = np.array([LB[s] for s in fitted])
    is_probe = np.array([s in PROBES for s in fitted])
    nf = len(fitted)
    res: dict = {"lb": LB, "tau": args.tau, "tau_probe": args.tau_probe, "bases": {}}

    # LB_MIX comparator: offset-only and affine maps fitted LOO over non-probe systems.
    v = lbmix_values(df, systems)
    sysix = [i for i, s in enumerate(fitted) if s not in PROBES]
    lbm = {"value": dict(zip(systems, v.round(4).tolist(), strict=True)), "loo_offset": {}, "loo_affine": {}}
    for i in sysix:
        tr = [j for j in sysix if j != i]
        lbm["loo_offset"][fitted[i]] = float(v[i] + np.mean(y[tr] - v[tr]))
        b, a = np.polyfit(v[tr], y[tr], 1)
        lbm["loo_affine"][fitted[i]] = float(a + b * v[i])
    res["lb_mix"] = lbm

    for basis in args.basis:
        st = strata(df, basis, systems)
        names = [*BASES[basis], "Z"]
        mu_all, m2_all = moments(st)
        mu, m2 = mu_all[:nf], m2_all[:nf]
        w = fit(mu, m2, y, is_probe, args.tau, args.tau_probe, args.n_public)
        pred_all = mu_all @ w
        loo = {}
        for i in sysix:
            keep = np.arange(nf) != i
            wi = fit(mu[keep], m2[keep], y[keep], is_probe[keep], args.tau, args.tau_probe, args.n_public)
            loo[fitted[i]] = {"pred": float(mu[i] @ wi), "w": wi.round(3).tolist()}
        # W1, A3 and P6 held out together.
        three = [fitted.index(s) for s in ("W1", "A3", "P6")]
        keep = np.array([j not in three for j in range(nf)])
        w3 = fit(mu[keep], m2[keep], y[keep], is_probe[keep], args.tau, args.tau_probe, args.n_public)
        out = {"strata": names, "w": w.round(4).tolist(),
               "mu": {s: mu_all[j].round(4).tolist() for j, s in enumerate(systems)},
               "fit": {s: float(pred_all[j]) for j, s in enumerate(systems)},
               "loo": loo, "leave3": {s: float(mu[fitted.index(s)] @ w3) for s in ("W1", "A3", "P6")},
               "w_leave3": w3.round(4).tolist()}
        if args.boot:
            rng = np.random.default_rng(0)
            cell = df.select(pl.concat_str("pool", "cls")).to_series().to_numpy()
            ws, d3 = [], []
            for _ in range(args.boot):
                counts = np.zeros(df.height)
                for c in np.unique(cell):
                    ix = np.flatnonzero(cell == c)
                    counts[ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)))
                mb, m2b = moments(st, counts)
                yb = y  # LB noise is handled by tau / sampling variance in the fit; here only eval-query noise
                wb = fit(mb[:nf], m2b[:nf], yb, is_probe, args.tau, args.tau_probe, args.n_public)
                ws.append(wb)
                p = mb @ wb
                d3.append([p[systems.index("A3")] - p[systems.index("W1")], p[systems.index("P6")] - p[systems.index("W1")]])
            ws, d3 = np.array(ws), np.array(d3)
            out["boot"] = {"w_mean": ws.mean(0).round(3).tolist(), "w_sd": ws.std(0).round(3).tolist(),
                           "w_q05": np.quantile(ws, .05, 0).round(3).tolist(), "w_q95": np.quantile(ws, .95, 0).round(3).tolist(),
                           "A3-W1": np.quantile(d3[:, 0], [.05, .5, .95]).round(4).tolist(),
                           "P6-W1": np.quantile(d3[:, 1], [.05, .5, .95]).round(4).tolist()}
        res["bases"][basis] = out

    # Report.
    print(f"tau {args.tau}, tau_probe {args.tau_probe}, n_public {args.n_public}")
    hdr = f"{'system':>12} {'LB':>6} | {'LBmix':>6} {'off':>6} {'aff':>6} | " + " | ".join(
        f"{b + ' fit':>8} {b + ' LOO':>8}" for b in args.basis)
    print(hdr)
    for i, s in enumerate(fitted):
        row = f"{s:>12} {LB[s]:6.3f} | {v[i]:6.3f} "
        row += (f"{lbm['loo_offset'][s]:6.3f} {lbm['loo_affine'][s]:6.3f} | " if s in lbm["loo_offset"] else f"{'':6} {'':6} | ")
        row += " | ".join(f"{res['bases'][b]['fit'][s]:8.3f} " + (f"{res['bases'][b]['loo'][s]['pred']:8.3f}" if s in res['bases'][b]['loo'] else f"{'':8}")
                          for b in args.basis)
        print(row)
    for s in systems[nf:]:
        print(f"{s:>12} {'':6} | {v[systems.index(s)]:6.3f} {'':13} | " + " | ".join(
            f"{res['bases'][b]['fit'][s]:8.3f} {'':8}" for b in args.basis))

    def rmse(pred: dict) -> float:
        return float(np.sqrt(np.mean([(pred[s] - LB[s]) ** 2 for s in pred])))
    print("\nLOO RMSE over the 12 non-probe systems:")
    print(f"  LB_MIX offset {rmse(lbm['loo_offset']):.4f}, affine {rmse(lbm['loo_affine']):.4f}")
    for b in args.basis:
        L = {s: r["pred"] for s, r in res["bases"][b]["loo"].items()}
        e = {s: L[s] - LB[s] for s in L}
        res["bases"][b]["loo_rmse"] = rmse(L)
        print(f"  {b}: {rmse(L):.4f}   W1 {e['W1']:+.3f} A3 {e['A3']:+.3f} P6 {e['P6']:+.3f}   leave3 W1/A3/P6 "
              + " / ".join(f"{res['bases'][b]['leave3'][s]:.3f}" for s in ("W1", "A3", "P6")))
        print(f"      weights {dict(zip(res['bases'][b]['strata'], res['bases'][b]['w'], strict=True))}")
        if "boot" in res["bases"][b]:
            bb = res["bases"][b]["boot"]
            print(f"      boot w sd {dict(zip(res['bases'][b]['strata'], bb['w_sd'], strict=True))}")
            print(f"      boot A3-W1 {bb['A3-W1']}  P6-W1 {bb['P6-W1']}")
    for name, pred in (("LB_MIX offset", lbm["loo_offset"]),):
        print(f"  {name}: W1 {pred['W1']:.3f} A3 {pred['A3']:.3f} P6 {pred['P6']:.3f}")
    if args.json:
        args.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
