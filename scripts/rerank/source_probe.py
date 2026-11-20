"""Test cached measurements as predictors of the origin containing the truth."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi import usage
from casmi.chem import parse_formula
from scripts.rerank.hierarchical import groups, log_conditional, source_features, split_origins
from scripts.rerank.reader import MANIFEST, RIDGE, Lists, features, held_out, read_rows, summarize
from scripts.rerank.requirement_curve import panel_weights
from scripts.rerank.source_bar import SETUP, public_moments, response_bounds

DREAMS = Path("data/tmp/dreams_20261108/emb")
CORPUS = Path("data/corpus")
BASE_ARMS = ("formula_conditional", "source_formula_calibrated_origin")


def bag_features(queries):
    arrays = queries["spectra"].to_list()
    widths = np.array([len(a) for a in arrays], dtype=np.int64)
    if not np.all(widths > 0):
        raise ValueError("Expected a nonempty acquisition bag for each query")
    scans = np.concatenate(arrays).astype(np.int64)
    starts = np.cumsum(widths) - widths
    flat = np.repeat(np.arange(len(widths)), widths)

    def bagmean(x):
        return np.add.reduceat(x, starts, axis=0) / widths.reshape((-1,) + (1,) * (x.ndim - 1))

    meta = pl.read_parquet(CORPUS / "spectra_store/meta.parquet", columns=["spec_id", "adduct", "mode", "precursor_mz", "n_peaks"])
    detail = pl.read_parquet(CORPUS / "spectra.parquet", columns=["spec_id", "instrument", "ce_units"])
    if not meta["spec_id"].gather(scans).equals(detail["spec_id"].gather(scans)):
        raise ValueError("Acquisition metadata rows do not match the registered store")
    met = meta[scans].hstack(detail[scans].drop("spec_id"))
    ce = np.load(CORPUS / "spectra_store/ce.npy", mmap_mode="r")[scans].astype(float)
    ce_known = np.isfinite(ce)
    mean_ce = np.where(ce_known, ce, 0).sum(axis=1) / np.maximum(ce_known.sum(axis=1), 1)
    vals = [np.log1p(widths), bagmean(np.log1p(met["n_peaks"].to_numpy())),
            bagmean(np.log1p(met["precursor_mz"].to_numpy())),
            bagmean(np.arcsinh(mean_ce / 20)), bagmean(ce_known.any(axis=1).astype(float))]
    for field in ("mode", "adduct", "instrument", "ce_units"):
        col = met[field].fill_null("").to_numpy()
        # Vocabulary is data-independent up to zero columns in each training fold. No source/pool labels.
        vals.extend(bagmean((col == label).astype(np.float64)) for label in sorted(set(col)))
    metadata = np.column_stack(vals)

    all_rows = np.load(DREAMS / "rows.npy", mmap_mode="r")
    pos = np.searchsorted(all_rows, scans)
    if np.any(pos >= len(all_rows)) or not np.array_equal(all_rows[pos], scans):
        raise ValueError("DreaMS archive does not cover the frozen queries")
    shards = sorted(DREAMS.glob("emb_*.npy"))
    emb = None
    offset = 0
    for path in shards:
        store = np.load(path, mmap_mode="r")
        if emb is None:
            emb = np.zeros((len(queries), store.shape[1]), dtype=np.float64)
        take = (pos >= offset) & (pos < offset + len(store))
        np.add.at(emb, flat[take], store[pos[take] - offset].astype(np.float64))
        offset += len(store)
    if len(all_rows) != offset:
        raise ValueError("DreaMS shards and row index differ")
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    return metadata, emb * 8


def predict(base, z, qid, codes, coef, shape):
    k, n_origins = shape
    extra = coef[k:].reshape(z.shape[1], n_origins)
    return base @ coef[:k] + (z @ extra)[qid, codes]


def fit_origin(base, z, lists, include, classes):
    truth_count = np.add.reduceat(lists.truth.astype(np.int32), lists.start)
    use_group = include[lists.qid[lists.start]] & (truth_count == 1) & (lists.size > 1)
    rows = use_group[lists.group]
    b, y = base[rows], lists.truth[rows]
    qid, codes = lists.qid[rows], lists.slot[rows]
    target_q, qi = np.unique(qid, return_inverse=True)
    ez = z[target_q]
    group_n = int(use_group.sum())
    lengths = lists.size[use_group]
    starts = np.cumsum(lengths) - lengths
    recovery = np.repeat(np.arange(group_n), lengths)
    pair = qi * classes + codes
    shape = b.shape[1], classes

    def objective(coef):
        logits = predict(b, ez, qi, codes, coef, shape)
        shifted = logits - np.maximum.reduceat(logits, starts)[recovery]
        probs = np.exp(shifted)
        denom = np.add.reduceat(probs, starts)
        loss = np.mean(np.log(denom) - shifted[y]) + .5 * RIDGE * (coef @ coef)
        probs /= denom[recovery]
        probs[y] -= 1.
        db = b.T @ probs
        dz = ez.T @ np.bincount(pair, weights=probs, minlength=len(ez) * classes).reshape(len(ez), classes)
        return loss, np.r_[db, dz.ravel()] / group_n + RIDGE * coef

    result = minimize(objective, np.zeros(b.shape[1] + z.shape[1] * classes), jac=True, method="L-BFGS-B",
                      options={"maxiter": 160, "gtol": 4e-6, "ftol": 1e-9})
    if not result.success:
        raise ValueError(f"Head fit did not converge: {result.message}")
    return result.x, {"loss": float(result.fun), "iterations": int(result.nit), "groups": group_n}


def compute(candidate, origin, v, logits, count):
    per_auc, top, nll, confidence, brier = np.full((5, count), np.nan, dtype=np.float64)
    for start, size in zip(origin.start, origin.size, strict=True):
        sl = slice(start, start + size)
        true = origin.truth[sl]
        if size < 2 or not true.any():
            continue
        scores = logits[sl]
        positive = scores[true].item()
        qid = origin.qid[start]
        other = scores[~true]
        per_auc[qid] = np.mean((positive > other) + .5 * (positive == other))
        top[qid] = 1 / np.count_nonzero(scores == positive) if positive == scores.max() else 0.
        logz = np.logaddexp.reduce(scores)
        p = np.exp(scores - logz)
        nll[qid] = logz - positive
        confidence[qid] = p.max()
        brier[qid] = np.dot(p, p) + 1 - 2 * p[true].item()

    formula = origin.group[candidate.group]
    order = np.lexsort((candidate.slot, formula))
    starts = np.flatnonzero(np.r_[True, formula[order[1:]] != formula[order[:-1]]])
    lists = groups(candidate.qid[order], candidate.truth[order], candidate.slot[order], starts)
    rr = lists.rr((v + logits[candidate.group])[order], count)
    return rr, per_auc, top, nll, confidence, brier


def homolog_holdouts(queries):
    """Remove exact formulas and single CH2 homologs of each held-out source formula."""
    profiles = []
    for formula in queries["formula"]:
        comp = parse_formula(formula)
        c, h = comp.pop("C", 0), comp.pop("H", 0)
        profiles.append((tuple(sorted(comp.items())), c, h))
    source = queries["pool"].to_numpy()
    for pool in sorted(set(source)):
        test = source == pool
        excluded = {(other, c + dc, h + 2 * dc)
                    for (other, c, h), selected in zip(profiles, test, strict=True) if selected
                    for dc in (-1, 0, 1)}
        train = ~test & np.array([p not in excluded for p in profiles])
        yield pool, train, test


def calibration_summary(frame, all_stats):
    panels, residual = panel_weights(frame)
    source = frame["pool"].to_numpy()
    cells = {"all": np.ones(len(frame), bool), **{p: source == p for p in sorted(set(source))}}
    result, bins = [], []
    for arm, (auc, top, nll, confidence, brier) in all_stats.items():
        ok = np.isfinite(confidence)
        for panel, weights in panels.items():
            for cell, mask in cells.items():
                keep = ok & mask & (weights > 0)
                if not keep.any():
                    continue
                w = weights[keep]
                z = w / w.sum()
                idx = np.minimum((confidence[keep] * 10).astype(int), 9)
                mass = np.bincount(idx, weights=z, minlength=10)
                predicted = np.bincount(idx, weights=z * confidence[keep], minlength=10)
                observed = np.bincount(idx, weights=z * top[keep], minlength=10)
                result.append((arm, panel, cell, int(keep.sum()), w.sum(), 1 / (z @ z), z @ auc[keep],
                               z @ top[keep], z @ confidence[keep], z @ nll[keep], z @ brier[keep],
                               np.abs(predicted - observed).sum()))
                for k in np.flatnonzero(mass):
                    bins.append((arm, panel, cell, int(k), mass[k], predicted[k] / mass[k], observed[k] / mass[k]))
    return (
        pl.DataFrame(result, schema=["arm", "panel", "cell", "queries", "mass", "n_eff", "auc", "accuracy",
                                     "confidence", "nll", "brier", "ece10"], orient="row"),
        pl.DataFrame(bins, schema=["arm", "panel", "cell", "bin", "within_cell_mass", "confidence", "accuracy"],
                     orient="row"),
        residual,
    )


def run(out, *, calibration_only=False):
    q = pl.read_parquet(MANIFEST / "queries.parquet").sort("qid")
    rows = read_rows(q).join(q.select("qid", "formula"), on=["qid", "formula"], how="semi", maintain_order="left")
    lists = Lists.from_rows(rows)
    order, candidates, origins, codes = split_origins(rows, lists)
    x, names, _ = features(rows, lists.start, lists.group, lists.size, full=False)
    del rows
    ordered = np.asfortranarray(x[order])
    del x
    sx, source_names, _ = source_features(ordered, names, candidates, codes)
    sx = sx.astype(np.float64)
    prior_cols = [i for i, feature in enumerate(source_names)
                  if feature == "source_log_size" or feature in ("reference", "natural_product_db",
                                                                 "pubchem", "generated", "other")]
    metadata, embedding = bag_features(q)
    no_query = np.empty((len(q), 0))
    arms = {
        "prior": (sx[:, prior_cols], no_query),
        "metadata": (sx[:, prior_cols], metadata),
        "embedding": (sx[:, prior_cols], embedding),
        "evidence": (sx, no_query),
        "combined": (sx, np.column_stack([metadata, embedding])),
    }

    old = pl.read_parquet(out / "hierarchical_queries.parquet").sort("qid")
    models = json.loads((out / "hierarchical_usage.json").read_text())
    if names != models["within_features"]:
        raise ValueError("Archived within-origin features changed")
    _, assignments = held_out(q)
    if calibration_only:
        assignments["source_homolog"] = list(homolog_holdouts(q))
    fits, outputs, quality = {}, {}, {}
    classes = 5
    for setup, partitions in assignments.items():
        within = np.empty(len(ordered), dtype=np.float64)
        logits = {arm: np.empty(len(origins.qid), dtype=np.float64) for arm in arms}
        for label, train, test in partitions:
            base_setup = SETUP if setup == "source_homolog" else setup
            coef = np.array(models["models"][f"{base_setup}/within/{label}"]["coefficients"])
            active = test[candidates.qid]
            within[active] = ordered[active] @ coef
            take = test[origins.qid]
            for arm, (base, z) in arms.items():
                c, info = fit_origin(base, z, origins, train, classes)
                logits[arm][take] = predict(base[take], z, origins.qid[take], codes[take], c,
                                            (base.shape[1], classes))
                fits[f"{setup}/{arm}/{label}"] = info
        v = log_conditional(within, candidates)
        for arm, score in logits.items():
            name = f"{setup}_{arm}"
            rr, *stats = compute(candidates, origins, v, score, len(q))
            if setup != "source_homolog":
                outputs[name] = rr
            quality[name] = stats
        if setup != "source_homolog" and not np.allclose(outputs[f"{setup}_evidence"],
                           old[f"{setup}_calibrated_origin"].to_numpy(), atol=1e-5, rtol=0):
            raise ValueError("Independent source fitting did not reproduce calibrated-origin comparator")
    if calibration_only:
        saved_probe = pl.read_parquet(out / "source_probe_queries.parquet").sort("qid")
        for name, scores in outputs.items():
            if not np.allclose(scores, saved_probe[name].to_numpy(), rtol=0, atol=1e-12):
                raise ValueError(f"Archived source scores did not replay for {name}")
        quality_table, bins, residual = calibration_summary(saved_probe, quality)
        quality_table.write_csv(out / "source_calibration.csv")
        bins.write_csv(out / "source_calibration_bins.csv")
        return {"models": fits, "moment_residual": float(residual),
                "homolog_purge": "exact elemental formula and one CH2 increment/decrement"}
    quality = {name: values[:3] for name, values in quality.items()}
    first = pl.read_parquet(out / "reader_queries.parquet", columns=["qid", "formula_conditional"])
    saved = old.join(first, on="qid", validate="1:1").with_columns(*[pl.Series(c, a) for c, a in outputs.items()])
    saved = saved.with_columns(*[
        pl.Series(f"{arm}_{stat}", values, nan_to_null=True)
        for arm, use in quality.items() for stat, values in zip(("auc", "top", "nll"), use, strict=True)
    ])
    ledger = saved.select("qid", "formula", "pool", "cls", "judge_weight", "central", "w1", *outputs,
                          *[f"{arm}_{stat}" for arm in quality for stat in ("auc", "top", "nll")])
    ledger.write_parquet(out / "source_probe_queries.parquet")
    w1 = saved["w1"].to_numpy()
    ids, matrix, rhs = public_moments(w1)
    bounds = [
        (arm, cap, *response_bounds((rr - w1)[ids], matrix, rhs, cap))
        for arm, rr in outputs.items() for cap in (4, 8)
    ]
    pl.DataFrame(bounds, schema=["arm", "cap", "lower", "upper"], orient="row").write_csv(
        out / "source_probe_public_bounds.csv"
    )
    summarize(saved, [*outputs, *BASE_ARMS], contrasts=False).write_csv(out / "source_probe_rr.csv")
    masks = {"all": np.ones(len(q), bool)}
    for pool, cls in q.select("pool", "cls").unique().iter_rows():
        masks[f"{pool}/{cls}"] = ((q["pool"] == pool) & (q["cls"] == cls)).to_numpy()
    weights = {"unweighted": np.ones(len(q)), "judge": old["judge_weight"].fill_null(0).to_numpy(),
               "public_central": old["central"].fill_null(0).to_numpy()}
    stats = []
    for arm, (a, t, loss) in quality.items():
        valid = np.isfinite(a)
        for cell, mask in masks.items():
            for panel, w in weights.items():
                w = w * mask * valid
                if w.any():
                    stats.append((arm, cell, panel, np.count_nonzero(w), *(float(w[valid] @ x[valid] / w.sum())
                                                                        for x in (a, t, loss))))
    pl.DataFrame(stats, schema=["arm", "cell", "panel", "n", "auc", "top1", "nll"], orient="row").write_csv(
        out / "source_probe_quality.csv"
    )
    return {"models": fits, "embedding_dims": embedding.shape[1], "metadata_dims": metadata.shape[1],
            "candidate_rows": len(ordered), "origin_groups": len(origins.qid), "primary": SETUP}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope:
        receipt = run(args.out, calibration_only=args.calibration_only)
    receipt.update(scope=scope.report(), process=usage.process())
    name = "source_calibration_usage.json" if args.calibration_only else "source_probe_usage.json"
    (args.out / name).write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
