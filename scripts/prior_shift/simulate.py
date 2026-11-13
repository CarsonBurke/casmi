"""Simulated label shift for `casmi.prior_shift` on held-out Stage-2 scores (CPU; rows from `extract.py`).

Instances are eval queries as is, and member-truth C1/C2 queries with the truth's NP annotations cleared
(`casmi.prior_shift.instances`). The source is the LB-mix eval (np/pub, `casmi.studies.poe.lb_mix`, cleared
share .22). Calibration is cross-fitted by the frozen query folds: an instance of fold k is calibrated by a fit
on the other folds only, so no instance's own label enters its posterior. The tilt's normaliser is the source
mass of these held-out posteriors (exactly stationary at no shift).

Each scenario is a target weighting of instances from truth attributes. Tilts of the truth's own bin levels
are pure label shift (Saerens' assumption holds by construction: they measure estimator variance and calibration
error only); class mix, the non-member share and the e180 pool move things the bins do not describe. Each
replicate first bootstraps the eval queries (Poisson weights per query, so the ~250 effective source queries'
own uncertainty enters), then draws N served instances from the weighted target with replacement, and fits the
tilt on those draws only, without labels, for every ridge in the grid.

Reported per system, calibration variant (pattern biases or temperature only), scenario, replicate and ridge:
MRR@25 of the raw Stage-2 score (served today), calibrated (θ = 0), adapted; on the replicate's population, the
same estimator without sampling noise (`pop_em`) and the label-fitted tilt (`oracle`: maximum truth likelihood on
the target population, the best tilt in hindsight for log loss, not an MRR bound); and the error of the
estimated level shares against the draws' true truth-level shares.

Writes <dir>/sim_<system>_<variant>.parquet and <dir>/calib_<system>_<variant>.json.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.metric import expected_rr
from casmi.prior_shift import (
    DEFAULT_FACTORS,
    Patterns,
    cross_fit,
    falls_back,
    fit_shift,
    instances,
    list_arrays,
    marginals,
    one_truth,
)
from casmi.studies.poe import lb_mix

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data/tmp/prior_shift_20261109"
RIDGES = (0.0, 1.0, 3.0, 10.0, 30.0, 100.0)
CLEARED_SHARE = 0.22
POP_REPS = 10  # replicates that also get the population-level references (slow)
ORACLE_RIDGE = 1e-4  # keeps the hindsight tilt finite when a level has no truths
PRUNE = 40.0  # rivals this far below the truth's logit are dropped; `rr` checks no tilt can bring them back


def source_queries(q: pl.DataFrame) -> pl.DataFrame:
    """qid, weight, member: the LB-mix eval over np/pub (e180 carries no weight); member C1/C2 truths (PubChem and
    COCONUT/LOTUS) also enter cleared, whether or not a system shortlisted them."""
    member = (pl.col("truth_member").cast(pl.Boolean).fill_null(False) & pl.col("cls").is_in(["C1", "C2"]))
    return lb_mix(q.with_columns(pl.col("wh").fill_null(0.0))).select("qid", pl.col("wh").alias("weight"),
                                                                       member.alias("member"))


def count(segment: np.ndarray, flag: np.ndarray, n: int) -> np.ndarray:
    """Per segment, how many rows are flagged."""
    return np.bincount(segment[flag], minlength=n)


class System:
    """Cross-fitted calibrated lists of one system's instances, laid out for fast reranking under a tilt."""

    def __init__(self, name: str, patterns: Patterns, q: pl.DataFrame, bias: bool = True,
                 source_boot: np.random.Generator | None = None):
        """`source_boot`: refit the calibrations and source mass with Poisson(1) weights per eval query (the
        source fit's own sampling uncertainty); evaluation weights stay the source's."""
        rows = pl.read_parquet(DIR / f"rows_{name}.parquet").sort("qid")
        inst = (instances(rows, source_queries(q), CLEARED_SHARE).join(q.select("qid", "fold"), on="qid", how="inner")
                .sort("inst", "s", descending=[False, True]))
        s, codes, starts, truth, w = list_arrays(inst, patterns)
        kept = one_truth(inst)
        assert kept.height == len(s)
        ids, fold = kept["inst"].to_numpy()[starts[:-1]], kept["fold"].to_numpy()[starts[:-1]]
        n_inst = len(ids)
        self.name, self.patterns, self.ids, self.fold, self.source_weight = name, patterns, ids, fold, w
        fit_w = w
        if source_boot is not None:
            qid = ids // 2
            fit_w = w * source_boot.poisson(1.0, int(qid.max()) + 1)[qid]
        self.calibrations, logits, self.mass, self.null = cross_fit(s, codes, starts, truth, fit_w, fold, patterns,
                                                                    bias=bias)
        # The tilt's normaliser: the source mass of the held-out posteriors.
        wn = fit_w / fit_w.sum()
        self.cal_x = replace(self.calibrations[0], source_mass=wn @ self.mass, source_null=float(wn @ self.null))
        present = truth >= 0
        self.present = present
        self.truth_code = np.where(present, codes[np.maximum(truth, 0)], -1)
        seg = np.repeat(np.arange(n_inst), np.diff(starts))
        is_truth = np.zeros(len(s), bool)
        is_truth[truth[present]] = True
        t_logit = np.where(present, logits[np.maximum(truth, 0)], np.nan)[seg]
        t_raw = np.where(present, s[np.maximum(truth, 0)], np.nan)[seg]
        rival = ~is_truth & present[seg]
        self.raw_rr = np.where(present, expected_rr(count(seg, rival & (s > t_raw), n_inst),
                                                    count(seg, rival & (s == t_raw), n_inst)), 0.0)
        d = logits - t_logit
        order = np.flatnonzero(rival & (d > -PRUNE))
        self.r_seg, self.r_d, self.r_code = seg[order], d[order], codes[order]
        self.r_starts = np.r_[0, np.cumsum(np.bincount(self.r_seg, minlength=n_inst))]
        self.cal_rr = self.rr(np.arange(n_inst), np.zeros(patterns.dims))

    def rr(self, idx: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Expected-tie MRR@25 terms of instances `idx` ranked by calibrated logit + θ·φ."""
        u = self.patterns.design() @ theta
        if u.max() - u.min() >= PRUNE:
            raise ValueError("tilt spans more than the pruning margin")
        a, b = self.r_starts[idx], self.r_starts[idx + 1]
        lens = b - a
        rows = np.repeat(a - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(lens.sum())
        local = np.repeat(np.arange(len(idx)), lens)
        tc = self.truth_code[idx]
        thr = np.where(tc >= 0, u[np.maximum(tc, 0)], 0.0)[local] - u[self.r_code[rows]]
        d = self.r_d[rows]
        better, tied = count(local, d > thr, len(idx)), count(local, d == thr, len(idx))
        return np.where(self.present[idx], expected_rr(better, tied), 0.0)

    def oracle(self, weights: np.ndarray) -> np.ndarray:
        """The tilt maximising the weighted truth log-likelihood (labels used: a hindsight reference)."""
        phi = self.patterns.design()
        D = phi.shape[1]
        w = weights / weights.sum()
        tc = self.truth_code
        lab = np.where(tc >= 0, np.maximum(tc, 0), 0)

        def objective(x):
            u, t0 = phi @ x[:D], x[D]
            den = self.mass @ np.exp(u) + self.null * np.exp(t0)
            own = np.where(tc >= 0, u[lab], t0)
            r = self.mass * np.exp(u) / den[:, None]
            r0 = self.null * np.exp(t0) / den
            obs = np.r_[w @ np.where((tc >= 0)[:, None], phi[lab], 0.0), w @ (tc < 0)]
            g = np.r_[(w @ r) @ phi, w @ r0] - obs + ORACLE_RIDGE * x
            return float(w @ (np.log(den) - own)) + 0.5 * ORACLE_RIDGE * float(x @ x), g

        return minimize(objective, np.zeros(D + 1), jac=True, method="L-BFGS-B").x[:D]


def truth_levels(sys: System) -> np.ndarray:
    """(instances, factors) truth level indices; -1 rows for instances whose truth is not shortlisted."""
    lv = sys.patterns.levels(np.maximum(sys.truth_code, 0))
    lv[sys.truth_code < 0] = -1
    return lv


def true_marginals(sys: System, idx: np.ndarray, weights: np.ndarray | None = None) -> dict:
    w = np.ones(len(idx)) if weights is None else weights[idx]
    w = w / w.sum()
    code = sys.truth_code[idx]
    mass = np.bincount(np.maximum(code, 0), w * (code >= 0), sys.patterns.count)
    return marginals(sys.patterns, mass, float(w @ (code < 0)))


def tv(a: dict, b: dict) -> float:
    """Mean over factors (and absent) of the total-variation distance between level-share vectors."""
    out = []
    for f in a:
        x, y = np.array(a[f]), np.array(b[f])
        out.append(0.5 * np.abs(x - y).sum() if f != "absent" else abs(x[0] - y[0]))
    return float(np.mean(out))


def scenarios(meta: pl.DataFrame, lv: np.ndarray, factors: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Target weights over instances (aligned with `meta`) per scenario. `lv`: the truth's level of each of
    `factors` (-1 when it is not shortlisted)."""
    w0 = meta["w_src"].to_numpy()
    cls, pool = meta["cls"].to_numpy(), meta["pool"].to_numpy()
    clr, member = meta["cleared"].to_numpy(), meta["member"].to_numpy()
    shown = lv[:, 0] >= 0
    origin, pop, routes, env = (lv[:, factors.index(f)] for f in ("origin", "popularity", "routes", "environment"))

    def clear_share(f: float, w: np.ndarray = w0) -> np.ndarray:
        return w * np.where(member, np.where(clr, f / CLEARED_SHARE, (1 - f) / (1 - CLEARED_SHARE)), 1.0)

    def class_mix(mix: dict[str, float], w: np.ndarray) -> np.ndarray:
        out = w.copy()
        for c, v in mix.items():
            m = cls == c
            out[m] *= v / w[m].sum()
        return out

    def tilt(x: np.ndarray) -> np.ndarray:
        return w0 * np.where(shown, x, 1.0)

    # e180 queries (the test instrument; synthetic-typical PubChem-only truths, realistic generation coverage)
    # given a share of the whole population, each weighted equally (they have no member copies). LB forensics
    # (docs/history/lb-forensics-2026-11-09.md) put e180-like truths at about .3 to .6 of the hidden test.
    e180 = pool == "e180"

    def e180_share(f: float, w: np.ndarray = w0) -> np.ndarray:
        return np.where(e180, f / e180.sum(), (1 - f) * w / w[~e180].sum())

    out = {
        "none": w0,
        # Pure label shift on the bins.
        "popular": tilt(np.exp(0.7 * pop)),
        "obscure": tilt(np.exp(-0.7 * pop)),
        "low_routes": tilt(np.where(routes >= 2, 0.25, 1.0)),
        "pubchem_only_x3": tilt(np.where(origin == 1, 3.0, 1.0)),
        "nodb_x0.3": tilt(np.where(origin >= 2, 0.3, 1.0)),
        "synthetic_env_x3": tilt(np.where(env == 0, 3.0, 1.0)),
        # Shifts the bins describe only in part.
        "nonmember_0.5": clear_share(0.5),
        "nonmember_0": clear_share(0.0),
        "c3_heavy": class_mix({"C1": 0.1, "C2": 0.4, "C3": 0.5}, w0),
        "c3_light": class_mix({"C1": 0.25, "C2": 0.7, "C3": 0.05}, w0),
        "e180_0.3": e180_share(0.3),
        "e180_0.5": e180_share(0.5),
        "e180_0.5_nonmember": e180_share(0.5, clear_share(0.5)),
    }
    return {k: v / v.sum() for k, v in out.items()}


def instance_meta(q: pl.DataFrame, sys: System) -> pl.DataFrame:
    """Per instance of `sys` (its order): query attributes, cleared flag, source weight."""
    m = pl.DataFrame({"inst": sys.ids, "w_src": sys.source_weight}).with_columns(
        qid=(pl.col("inst") // 2).cast(pl.UInt32), cleared=(pl.col("inst") % 2) == 1)
    m = m.join(q, on="qid", how="left", maintain_order="left")
    return m.with_columns(member=pl.col("qid").is_in(m.filter("cleared")["qid"].implode()))


def run(name: str, variant: str, reps: int, n: int, seed: int) -> None:
    patterns = Patterns(DEFAULT_FACTORS)
    q = pl.read_parquet(DIR / "queries.parquet")
    out = []
    sys = System(name, patterns, q, bias={"bias": True, "temp": False}[variant])
    meta = instance_meta(q, sys)
    qidx = np.unique(meta["qid"].to_numpy(), return_inverse=True)[1]
    calib = {k: {"scale": c.scale, "null": c.null, **c.info,
                 "bias": dict(zip(patterns.names(), c.bias.tolist(), strict=True))}
             for k, c in sys.calibrations.items()}
    calib["source_heldout"] = marginals(patterns, sys.cal_x.source_mass, sys.cal_x.source_null)
    src_w = meta["w_src"].to_numpy()
    print(f"{name}/{variant}: {len(sys.ids)} instances, truth shortlisted {sys.present.mean():.3f}; fold-0 scale "
          f"{sys.calibrations[0].scale:.3f}; source MRR raw {src_w @ sys.raw_rr / src_w.sum():.4f} "
          f"calibrated {src_w @ sys.cal_rr / src_w.sum():.4f}", flush=True)
    rng = np.random.default_rng(seed)
    src_m = marginals(patterns, sys.cal_x.source_mass, sys.cal_x.source_null)
    for scen, wt in scenarios(meta, truth_levels(sys), patterns.factors).items():
        for r in range(reps):
            # Outer bootstrap of eval queries (both copies of a query share its draw).
            wb = wt * rng.poisson(1.0, qidx.max() + 1)[qidx]
            wb = wb / wb.sum()
            pop_raw, pop_cal = float(wb @ sys.raw_rr), float(wb @ sys.cal_rr)
            pop_em = pop_orc = np.nan
            if r < POP_REPS:
                every = np.arange(len(wb))
                pop = fit_shift(sys.mass, sys.null, sys.cal_x, 1e-6, weights=wb * len(wb))
                pop_em = float(wb @ (sys.raw_rr if falls_back(pop) else sys.rr(every, pop.theta)))
                orc = sys.oracle(wb)
                span = np.ptp(patterns.design() @ orc)
                pop_orc = float(wb @ sys.rr(every, orc)) if span < PRUNE else np.nan
            idx = rng.choice(len(wb), size=n, replace=True, p=wb)
            true_m = true_marginals(sys, idx)
            raw, cal = float(sys.raw_rr[idx].mean()), float(sys.cal_rr[idx].mean())
            for ridge in RIDGES:
                sh = fit_shift(sys.mass[idx], sys.null[idx], sys.cal_x, ridge)
                fallback = falls_back(sh)  # serving then keeps the raw Stage-2 scores
                est = marginals(patterns, sh.target_mass, sh.target_null)
                out.append({"system": name, "variant": variant, "scenario": scen, "rep": r, "ridge": ridge,
                            "raw": raw, "cal": cal, "fallback": fallback,
                            "adapted": raw if fallback else float(sys.rr(idx, sh.theta).mean()),
                            "pop_raw": pop_raw, "pop_cal": pop_cal, "pop_em": pop_em, "pop_oracle": pop_orc,
                            "tv_est": tv(est, true_m), "tv_src": tv(src_m, true_m),
                            "theta_max": float(np.abs(sh.theta).max()), "converged": sh.info["converged"],
                            **{f"est_{f}_{i}": v for f, vals in est.items() for i, v in enumerate(vals)},
                            **{f"true_{f}_{i}": v for f, vals in true_m.items() for i, v in enumerate(vals)}})
        df = pl.DataFrame([o for o in out if o["scenario"] == scen])
        d = pl.col("adapted") - pl.col("raw")
        summ = (df.group_by("ridge").agg(d_raw=d.mean(), d_sd=d.std(), neg=(d < 0).mean(),
                                          d_cal=(pl.col("adapted") - pl.col("cal")).mean(),
                                          cal_raw=(pl.col("cal") - pl.col("raw")).mean(),
                                          pop_em=(pl.col("pop_em") - pl.col("pop_raw")).drop_nans().mean(),
                                          oracle=(pl.col("pop_oracle") - pl.col("pop_raw")).drop_nans().mean(),
                                          tv=pl.col("tv_est").mean(), tv_src=pl.col("tv_src").mean())
                .sort("ridge"))
        print(f"== {name}/{variant} {scen}\n{summ}", flush=True)
    (DIR / f"calib_{name}_{variant}.json").write_text(json.dumps(calib, indent=1))
    pl.DataFrame(out).write_parquet(DIR / f"sim_{name}_{variant}.parquet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--variant", choices=["bias", "temp"], required=True,
                    help="calibration: pattern biases and temperature, or temperature only")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.system, args.variant, args.reps, args.n, args.seed)


if __name__ == "__main__":
    pl.Config.set_tbl_rows(20)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(200)
    main()
