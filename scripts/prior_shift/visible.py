"""Prior adaptation on the served visible-test rows (CPU): the estimated target prior and visible MRR, raw versus
adapted, for the A3 LightGBM Stage 2 (and P6 when its artifact loads under the current runtime).

Rows are the served-row panels of `scripts/lb_diag/stage2_panel.py` (`panel`: as served; `panel_masked`: each
visible truth's own library spectra withheld). The prior-shift artifact is fitted on all eval out-of-fold rows of
the same combiner (`casmi.prior_shift fit` semantics: full-data calibration, cross-fitted source mass) with the
ridge chosen on simulated shifts. Visible truths are training molecules with exact library spectra (an extreme-C1
regime, not an LB estimate); the estimated prior is reported as a description of that population, and the MRR
change as a served sanity check.

Scale check: calibration is fitted on single held-out fold scores, while serving averages the five fold models,
which can shrink within-query score spread. On the same served rows (no labels) this reports the median ratio of
each fold model's within-query score SD to the served mean's, and also adapts the served score multiplied by that
ratio (`rescaled`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lb_diag"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate import CLEARED_SHARE, DIR, source_queries  # noqa: E402
from stage2_panel import TOP, visible_rr  # noqa: E402

from casmi.prior_shift import (  # noqa: E402
    DEFAULT_FACTORS,
    Patterns,
    PriorShift,
    cross_fit,
    fit_calibration,
    instances,
    list_arrays,
    manifest,
    one_truth,
    query_starts,
)
from casmi.queries import read_queries  # noqa: E402
from casmi.rank import above_shortlist, features, load_boosters, shortlist  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LB = ROOT / "data/tmp/lb_diag_20261108"
COMBINERS = {"A3": ("lightgbm", ROOT / "data/tmp/a3_artifact_20261025/models/ranker_mined8x_g_s2_env"),
             "P6": ("poe", ROOT / "data/tmp/poe_release_20261107/full/poe_artifact.json")}


def artifact(system: str, ridge: float) -> PriorShift:
    """The release fit (`casmi.prior_shift.main`) from this study's rows and source queries."""
    patterns = Patterns(DEFAULT_FACTORS)
    q = pl.read_parquet(DIR / "queries.parquet")
    rows = pl.read_parquet(DIR / f"rows_{system}.parquet").sort("qid")
    inst = one_truth(instances(rows, source_queries(q), CLEARED_SHARE))
    arrays = list_arrays(inst, patterns)
    cal = fit_calibration(*arrays, patterns)
    qid = (inst["inst"].to_numpy()[arrays[2][:-1]] // 2).astype(np.uint32)
    folds = pl.DataFrame({"qid": qid}).join(q.select("qid", "fold"), on="qid", how="left", maintain_order="left")
    _, _, mass, null = cross_fit(*arrays, folds["fold"].to_numpy(), patterns)
    w = arrays[4] / arrays[4].sum()
    cal.source_mass, cal.source_null = w @ mass, float(w @ null)
    made = manifest(cal, ridge, {"rows": str(DIR / f"rows_{system}.parquet"), "cleared_share": CLEARED_SHARE,
                                 "source": "lb_mix np/pub eval, out-of-fold Stage-2 scores"}, TOP)
    out = DIR / "artifacts" / f"prior_shift_{system}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(made, indent=1, allow_nan=False) + "\n")
    return PriorShift(made)


def fold_scorer(system: str):
    """rows -> (5, rows) per-fold scores; the served score is their mean."""
    backend, path = COMBINERS[system]
    if backend == "lightgbm":
        boosters = load_boosters(path)

        def lightgbm(rows: pl.DataFrame) -> np.ndarray:
            x, _ = features(rows)
            m = x.select(boosters[0].feature_name()).to_numpy()
            return np.stack([b.predict(m) for b in boosters])

        return lightgbm
    from casmi.poe import load_ranker

    model = load_ranker(path)

    def poe(rows: pl.DataFrame) -> np.ndarray:
        keyed = rows.select("qid", "ik14")
        return np.stack([keyed.join(model.score_candidates(rows, fold=k).select("qid", "ik14", "poe_score"),
                                    on=["qid", "ik14"], how="left", validate="1:1", maintain_order="left")
                         ["poe_score"].to_numpy() for k in range(5)])

    return poe


def spread_ratio(rows: pl.DataFrame, folds: np.ndarray) -> dict:
    """Median over queries of sd(fold k scores) / sd(mean score), per fold, on the same rows."""
    order = np.argsort(rows["qid"].to_numpy(), kind="stable")
    starts = query_starts(rows["qid"].to_numpy()[order])
    n = np.diff(starts)

    def sd(x: np.ndarray) -> np.ndarray:
        x = x[order]
        mean = np.add.reduceat(x, starts[:-1]) / n
        return np.sqrt(np.add.reduceat((x - np.repeat(mean, n)) ** 2, starts[:-1]) / n)

    served = sd(folds.mean(0))
    ratios = [float(np.median(sd(f) / served)) for f in folds]
    return {"per_fold": ratios, "median": float(np.median(ratios)), "served_sd_median": float(np.median(served))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ridge", type=float, required=True)
    ap.add_argument("--systems", nargs="+", default=list(COMBINERS))
    args = ap.parse_args()
    queries = read_queries(LB / "phases/prepare/queries.parquet")
    truth = pl.read_parquet(LB / "visible_truth.parquet").filter(pl.col("n_ik") == 1)
    report = {}
    for system in args.systems:
        try:
            score = fold_scorer(system)
        except ValueError as error:
            print(f"{system}: not scored ({error})", flush=True)
            continue
        model = artifact(system, args.ridge)
        print(f"{system}: calibration score sd median {model.manifest['fit']['score_sd_median']:.4f}", flush=True)
        for panel in ("panel", "panel_masked"):
            sub = pl.read_parquet(LB / panel / "stage2_rows.parquet")
            pool = pl.read_parquet(LB / panel / "pool.parquet")
            short = pool.select(shortlist(TOP, "score"))["score"].to_numpy()
            assert int(short.sum()) == sub.height
            pool = pool.with_columns(pl.col(c).fill_null(False) for c in ("guided", "in_pubchem", "in_coconut", "in_lotus"))
            folds = score(sub)
            raw = folds.mean(0)
            ratio = spread_ratio(sub, folds)
            adapted, shift = model.adapt(sub, raw)
            rescaled, shift_r = model.adapt(sub, raw * ratio["median"])
            res = {"spread_ratio": ratio, "estimate": model.describe(shift), "estimate_rescaled": model.describe(shift_r)}
            per = {}
            for name, values in (("raw", raw), ("adapted", adapted), ("rescaled", rescaled)):
                ranked = pool.with_columns(pl.Series("score", above_shortlist(pool["score"].to_numpy(), short, values)))
                rr = visible_rr(ranked, queries, truth)
                res[name] = {"mrr": float(rr["rr"].mean()), "top1": float((rr["rr"] == 1).mean()), "n": rr.height,
                             "top1_new": float(rr["top1_new"].mean())}
                per[name] = rr.select("molecule_id", "rr")
            for name in ("adapted", "rescaled"):
                d = per[name].join(per["raw"], on="molecule_id", suffix="_raw")
                diff = (d["rr"] - d["rr_raw"]).to_numpy()
                res[f"delta_{name}"] = {"mean": float(diff.mean()), "se": float(diff.std(ddof=1) / np.sqrt(len(diff)))}
            report[f"{system}/{panel}"] = res
            print(f"{system}/{panel}: spread ratio {ratio['median']:.3f} {ratio['per_fold']}\n"
                  f"  raw {res['raw']}\n  adapted {res['adapted']} {res['delta_adapted']}\n"
                  f"  rescaled {res['rescaled']} {res['delta_rescaled']}\n"
                  f"  estimate {json.dumps({k: res['estimate'][k] for k in ('theta', 'theta_absent', 'target', 'fallback')})}\n"
                  f"  rescaled {json.dumps({k: res['estimate_rescaled'][k] for k in ('theta', 'theta_absent', 'target', 'fallback')})}",
                  flush=True)
    (DIR / "visible.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
