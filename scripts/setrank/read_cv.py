"""Fit fold-local posterior calibration and read SetRank against matched controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from casmi.metric import MAX_RANK, expected_rr, place
from casmi.receipt import file_digest, receipt, write
from casmi.setrank_decision import CLASSES, Posterior, calibration, portfolio
from scripts.setrank.audit import summaries

RIDGE = .005
TREE_ROUNDS = 96
W1_EVAL = ("splits/queries.parquet", "tmp/ranker_20261121/queries.parquet", "tmp/anatomy_20261120/s2/popularity.parquet")


def standardize(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = np.isfinite(x) & mask[..., None]
    count = valid.sum(1, keepdims=True).clip(1)
    mean = np.where(valid, x, 0).sum(1, keepdims=True) / count
    centered = np.where(valid, x - mean, 0)
    scale = np.sqrt(np.square(centered).sum(1, keepdims=True) / count)
    return np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 0)


def linear_features(readers: np.ndarray, visible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = standardize(readers, visible)
    n, k, d = x.shape
    features = np.zeros((n, k + 1, d + 1), dtype=np.float64)
    features[:, :-1, :-1] = x
    features[:, -1, -1] = 1
    return features, np.column_stack((visible, np.ones(n, dtype=bool)))


def linear_logits(x: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.where(mask, x @ weights, -np.inf)


def optimize(objective, initial: np.ndarray, bounds=None) -> np.ndarray:
    result = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 80, "ftol": 1e-9})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"calibration did not converge: {result.message}")
    return result.x


def nll_terms(logits: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray]:
    n = len(target)
    log_norm = logsumexp(logits, axis=1)
    residual = np.exp(logits - log_norm[:, None])
    residual[np.arange(n), target] -= 1
    return float(np.mean(log_norm - logits[np.arange(n), target])), residual / n


def fit_linear(x: np.ndarray, mask: np.ndarray, target: np.ndarray) -> np.ndarray:
    def objective(w):
        loss, residual = nll_terms(linear_logits(x, mask, w), target)
        return loss + RIDGE * (w @ w), np.einsum("nk,nkd->d", residual, x) + 2 * RIDGE * w

    return optimize(objective, np.zeros(x.shape[-1]))


def tree_features(readers: np.ndarray, visible: np.ndarray, regime: np.ndarray):
    n, k, d = readers.shape
    fields = np.full((n, k + 1, 2 * d + regime.shape[-1] + 1), np.nan, dtype=np.float32)
    fields[:, :-1, :d] = readers
    fields[:, :-1, d:2 * d] = np.where(np.isfinite(readers), standardize(readers, visible), np.nan)
    fields[:, :, 2 * d:-1] = regime[:, None, :]
    fields[:, :-1, -1], fields[:, -1, -1] = 0, 1
    return fields, np.column_stack((visible, np.ones(n, dtype=bool)))


def fit_tree(x: np.ndarray, mask: np.ndarray, target: np.ndarray):
    import lightgbm as lgb

    from casmi.compile_cache import grant
    from casmi.rank import PARAMS

    q, s = np.where(mask)
    data = lgb.Dataset(x[q, s], label=(target[q] == s).astype(np.int8), group=mask.sum(1))
    return lgb.train(PARAMS | {"num_leaves": 15, "num_threads": grant()}, data, num_boost_round=TREE_ROUNDS)


def tree_logits(tree, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(mask.shape, -np.inf)
    out[mask] = tree.predict(x[mask])
    return out


def offset_design(groups: np.ndarray, class_aware: bool) -> np.ndarray:
    mask = [groups == 3]
    if class_aware:
        mask.extend((groups == 0, groups == 2))
    return np.stack(mask, axis=-1).astype(np.float64)


def calibrate(logits: np.ndarray, target: np.ndarray, groups: np.ndarray, *, class_aware: bool) -> np.ndarray:
    """One positive temperature and omission offset, with optional C1/C3 offsets."""
    design = offset_design(groups, class_aware)
    finite = np.isfinite(logits)
    values = np.where(finite, logits - logits[:, -1:], 0)

    def objective(theta):
        scaled = values * np.exp(theta[0])
        z = np.where(finite, scaled + design @ theta[1:], -np.inf)
        nll, residual = nll_terms(z, target)
        grad = np.r_[np.sum(residual * scaled), np.einsum("nk,nkd->d", residual, design)]
        return nll + RIDGE * (theta @ theta), grad + 2 * RIDGE * theta

    return optimize(objective, np.zeros(1 + design.shape[-1]), bounds=[(-4, 4), *((None, None),) * design.shape[-1]])


def probabilities(logits: np.ndarray, groups: np.ndarray, theta: np.ndarray) -> np.ndarray:
    design = offset_design(groups, len(theta) > 2)
    return softmax((logits - logits[:, -1:]) * np.exp(theta[0]) + design @ theta[1:], axis=1)


def target_slots(q: pl.DataFrame, rows: pl.DataFrame, width: int):
    target = np.full(q.height, width, dtype=np.int64)
    classes = np.ones((q.height, width + 1), dtype=np.int8)
    classes[:, -1] = 3
    key = np.full((q.height, width), "", dtype="U14")
    bags, slots = rows["bag"].to_numpy(), rows["slot"].to_numpy()
    key[bags, slots] = rows["mkey"].to_numpy()
    labelled = rows.filter("correct")
    target[labelled["bag"].to_numpy()] = labelled["slot"].to_numpy()
    if "candidate_class" in rows.columns:
        classes[bags, slots] = rows["candidate_class"].to_numpy()
    return target, classes, key


def grouped_bootstrap(delta: np.ndarray, family: np.ndarray) -> list[float]:
    _, group = np.unique(family, return_inverse=True)
    counts = np.bincount(group)
    sums = np.bincount(group, weights=delta)
    rng = np.random.default_rng(0)
    out = []
    for _ in range(32):
        draw = rng.integers(len(counts), size=(125, len(counts)))
        out.extend(sums[draw].sum(1) / counts[draw].sum(1))
    return np.quantile(out, [.025, .975]).tolist()


def preserve_c3(distribution: Posterior, spectral_probabilities: np.ndarray) -> np.ndarray:
    c3 = np.asarray(distribution.classes) == "C3"
    spectral = np.argsort(-spectral_probabilities[distribution.rows], kind="stable")[:MAX_RANK]
    bounds = [(int(count), i) for i, count in enumerate(np.cumsum(c3[spectral]), 1)]
    return portfolio(distribution, c3_prefix=bounds)


def calibration_rows(folds: np.ndarray, keys: np.ndarray, truths: np.ndarray,
                     external_truths: np.ndarray, outer: int) -> np.ndarray:
    calibration = np.flatnonzero(folds == (outer + 1) % 5)
    held = np.union1d(truths[folds == outer], external_truths)
    clean = calibration[~np.isin(keys[calibration], held).any(1)]
    if not len(clean):
        raise ValueError(f"fold {outer} has no calibration queries after the rival embargo")
    return clean


def measure(q: pl.DataFrame, target: np.ndarray, groups: np.ndarray, keys: np.ndarray,
            p: np.ndarray, *, order_scores: np.ndarray | None = None, spectral_reference: np.ndarray | None = None):
    width = keys.shape[1]
    if order_scores is None:
        with np.errstate(divide="ignore"):
            order_scores = np.log(p)
    scores = order_scores[:, :width]
    have_truth = target < width
    truth_score = scores[np.arange(len(q)), target.clip(max=width - 1)]
    above, tied = place(scores, truth_score[:, None])
    valid = (keys != "") & (np.arange(width) != target[:, None])
    rr = np.where(have_truth, expected_rr((above & valid).sum(1), (tied & valid).sum(1)), 0)
    distributions, issued_rr, expected = [], np.zeros(len(q)), np.zeros(len(q))
    for i in range(len(q)):
        live = np.flatnonzero(keys[i] != "")
        live = live[np.argsort(keys[i, live], kind="stable")]
        d = Posterior(tuple(keys[i, live]), tuple(CLASSES[c] for c in groups[i, live]), live,
                      p[i, live], float(p[i, -1]))
        distributions.append(d)
        issued = portfolio(d) if spectral_reference is None else preserve_c3(d, spectral_reference[i])
        match = np.flatnonzero(issued == target[i])
        if len(match):
            issued_rr[i] = 1. / (1 + match[0])
        expected[i] = np.sum(p[i, issued] / np.arange(1, len(issued) + 1))
    if spectral_reference is not None:
        rr = issued_rr
    targets = q["metric_key"].to_list()
    proper = calibration(distributions, targets)
    result = {"mrr": float(rr.mean()), "issued_mrr": float(issued_rr.mean()),
              "predicted_issued_mrr": float(expected.mean()), "recall": float(have_truth.mean()), **proper}
    if "cls" in q:
        cells = {}
        for name, pool in (
            *((f"{p}/{c}", (q["pool"] == p) & (q["cls"] == c)) for p, c in q.select("pool", "cls").unique().iter_rows()),
            ("C3", q["cls"] == "C3"),
        ):
            mask = pool.to_numpy()
            if mask.any():
                cells[name] = {"n": int(mask.sum()), "mrr": float(rr[mask].mean()),
                               "issued_mrr": float(issued_rr[mask].mean())}
        result["cells"] = cells
    if "member" in q:
        scores = summaries(q, {"mrr": rr, "issued_mrr": issued_rr})
        result["w1_slices"] = {key: scores[key] for key in ("boardw", "np_non", "pub_non")}
    return result, rr, issued_rr


def fixed_scores(readers: np.ndarray, visible: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    z = standardize(readers, visible)
    if "score" in names:
        weights = {"score": 1., "s1p_xe" if "s1p_xe" in names else "analog_ctx": .5}
    else:
        weights = {name: 1. for name in names}
    joined = z @ np.array([weights.get(name, 0.) for name in names])
    return np.column_stack((np.where(visible, joined, -np.inf), np.zeros(len(readers))))


def read_panel(stem: Path):
    q = pl.read_parquet(stem.with_suffix(".queries.parquet")).sort("bag")
    rows = pl.read_parquet(stem.with_suffix(".slots.parquet"))
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
        readers, visible, names = z["readers"], z["formula"] >= 0, tuple(z["reader_names"])
        spectrum = z["spectrum"]
        masks = z.get("fit_valid")
        signed_target = z.get("target")
        signed_folds = z.get("folds")
    target, groups, keys = target_slots(q, rows, visible.shape[1])
    if (not np.array_equal(visible, keys != "")
        or (signed_target is not None and not np.array_equal(
            target, np.where(signed_target < 0, visible.shape[1], signed_target),
        ))
        or (signed_folds is not None and not np.array_equal(signed_folds, q["fold"].to_numpy()))
        or q.select("bag", "qid", "metric_key").join(
            rows.select("bag", "qid", "metric_key").unique(), on="bag", suffix="_slate",
        ).filter((pl.col("qid") != pl.col("qid_slate")) | (pl.col("metric_key") != pl.col("metric_key_slate"))).height
    ):
        raise ValueError("query or slot sidecar disagrees with the fitted pack")
    return q, readers, visible, names, masks, target, groups, keys, spectrum


def read(stem: Path, logits: Path, external: Path | None, w1_eval: tuple[Path, ...]) -> dict:
    q, x, valid, names, masks, target, groups, keys, spectrum = read_panel(stem)
    if w1_eval:
        from casmi.eval.report import query_weights
        from casmi.queries import read_queries

        queries, evaluation, popularity = w1_eval
        weights = query_weights(read_queries(queries), pl.read_parquet(popularity), pools={"np": 1., "pub": 1.})
        membership = pl.read_parquet(evaluation, columns=["qid", "truth_key", "member"]).rename({"truth_key": "metric_key"})
        q = (q.join(membership, on=["qid", "metric_key"], how="left", validate="1:1", maintain_order="left")
             .join(weights, on="qid", how="left", validate="1:1", maintain_order="left")
             .with_columns(pl.col("w").fill_null(1.)))
        if q["member"].null_count():
            raise ValueError("W1 membership witness does not match the query roster")
    input_digest = file_digest(stem.with_suffix(".npz"))
    fit_receipt = json.loads(logits.with_suffix(".json").read_text())
    if fit_receipt["binding"]["inputs"]["fit"] != input_digest:
        raise ValueError("fit readout uses a different input pack")
    if external is not None:
        hq, hx, hvalid, hnames, _, ht, hg, hk, hspec = read_panel(external)
        if names != hnames or fit_receipt["binding"]["inputs"]["external"] != file_digest(external.with_suffix(".npz")):
            raise ValueError("fit readout uses a different external pack")
        hf = linear_features(hx, hvalid)
        htree = tree_features(hx, hvalid, hspec)
    folds = q["fold"].to_numpy()
    truths = q["metric_key"].to_numpy()
    outside_truths = hq["metric_key"].to_numpy() if external is not None else np.empty(0, dtype=truths.dtype)
    calibrations = [calibration_rows(folds, keys, truths, outside_truths, outer) for outer in range(5)]
    baseline = fixed_scores(x, valid, names)
    outputs, raw_scores, transfer, params = {}, {}, {}, {}
    with np.load(logits, allow_pickle=False) as pred:
        for arm in ("fixed", "linear", "gbdt", "row", "set"):
            raw = np.empty_like(baseline)
            original = np.empty_like(baseline)
            calibrated = np.empty_like(baseline)
            class_p = np.empty_like(baseline) if "cls" in q else None
            outside = []
            params[arm] = []
            for outer in range(5):
                test = folds == outer
                cal = calibrations[outer]
                if arm == "linear":
                    fit = ~test & (folds != (outer + 1) % 5)
                    w = fit_linear(*linear_features(x[fit], masks[outer, fit]), target[fit])
                    c = linear_logits(*linear_features(x[cal], valid[cal]), w)
                    s = linear_logits(*linear_features(x[test], valid[test]), w)
                elif arm == "gbdt":
                    fit = ~test & (folds != (outer + 1) % 5)
                    tree = fit_tree(*tree_features(x[fit], masks[outer, fit], spectrum[fit]), target[fit])
                    c = tree_logits(tree, *tree_features(x[cal], valid[cal], spectrum[cal]))
                    s = tree_logits(tree, *tree_features(x[test], valid[test], spectrum[test]))
                elif arm == "fixed":
                    c, s = baseline[cal], baseline[test]
                else:
                    c, s = pred[f"{arm}_calibration"][cal], pred[f"{arm}_test"][test]
                theta = calibrate(c, target[cal], groups[cal], class_aware=False)
                params[arm].append(theta.tolist())
                raw[test] = softmax(s, axis=1)
                original[test] = s
                calibrated[test] = probabilities(s, groups[test], theta)
                if class_p is not None:
                    th_class = calibrate(c, target[cal], groups[cal], class_aware=True)
                    class_p[test] = probabilities(s, groups[test], th_class)
                if external is not None:
                    if arm == "linear":
                        z = linear_logits(*hf, w)
                    elif arm == "gbdt":
                        z = tree_logits(tree, *htree)
                    elif arm == "fixed":
                        z = fixed_scores(hx, hvalid, names)
                    else:
                        z = pred[f"{arm}_external"][outer]
                    outside.append(probabilities(z, hg, theta))
            outputs[f"{arm}_raw"] = raw
            outputs[arm] = calibrated
            raw_scores[arm] = original
            if class_p is not None:
                outputs[f"{arm}_class"] = class_p
            if outside:
                transfer[arm] = np.mean(outside, axis=0)

    results, rrs, issued = {}, {}, {}
    for name, p in outputs.items():
        # Temperature/omission offsets preserve candidate order and its
        # original logit-scale ties.
        order = raw_scores.get(name.removesuffix("_raw"))
        results[name], rrs[name], issued[name] = measure(q, target, groups, keys, p, order_scores=order)
    contrast = {}
    family = q["family"].to_numpy()
    for control in ("row", "linear", "gbdt", "fixed"):
        delta = rrs["set"] - rrs[control]
        contrast[control] = {"delta": float(delta.mean()), "ci95": grouped_bootstrap(delta, family)}
    report = {"results": results, "set_minus": contrast, "calibration_parameters": params,
              "calibration_rows": [len(rows) for rows in calibrations],
              "calibration_rival_embargo": [int(np.sum(folds == (outer + 1) % 5) - len(rows))
                                            for outer, rows in enumerate(calibrations)]}
    if "cls" in q:
        codes = q["cls"].replace_strict(dict(zip(CLASSES, range(3), strict=True))).to_numpy()
        found = target < keys.shape[1]
        report["found_truth_class_proxy_mismatches"] = int((groups[np.arange(len(q)), target][found] != codes[found]).sum())
        guarded, _, guarded_issued = measure(q, target, groups, keys, outputs["set_class"], spectral_reference=outputs["set"])
        results["set_c3_guarded"] = guarded
        delta = guarded_issued - issued["set"]
        regressions = int(np.sum((codes == 2) & (delta < 0)))
        if regressions:
            raise ValueError(f"class policy lowered {regressions} exact C3 truth ranks")
        report["c3_guarded_minus_spectral"] = {"delta": float(delta.mean()), "ci95": grouped_bootstrap(delta, family),
                                                "c3_regressions": regressions}
    if transfer:
        h_m = {name: measure(hq, ht, hg, hk, p) for name, p in transfer.items()}
        report["external"] = {name: pairs[0] for name, pairs in h_m.items()}
        report["external_set_minus"] = {}
        for control in ("row", "linear", "gbdt", "fixed"):
            delta = h_m["set"][1] - h_m[control][1]
            report["external_set_minus"][control] = {
                "delta": float(delta.mean()), "ci95": grouped_bootstrap(delta, hq["family"].to_numpy()),
            }
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack", type=Path, required=True, help="prep stem without extension")
    cli.add_argument("--logits", type=Path, required=True)
    cli.add_argument("--external", type=Path, help="external prep stem without extension")
    cli.add_argument("--w1-data", type=Path, help="score W1 on its frozen board weights and non-member slices")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    w1_eval = tuple(args.w1_data / p for p in W1_EVAL) if args.w1_data else ()
    result = read(args.pack, args.logits, args.external, w1_eval)
    inputs = {"raw_logits": args.logits, "fit_receipt": args.logits.with_suffix(".json")}
    for stem in (args.pack, args.external):
        if stem is not None:
            for ext in (".npz", ".queries.parquet", ".slots.parquet"):
                inputs[f"{stem.name}{ext}"] = stem.with_suffix(ext)
    if w1_eval:
        inputs["w1_evaluation_metadata"] = w1_eval
    result["binding"] = receipt(inputs, {"calibration_ridge": RIDGE, "tree_rounds": TREE_ROUNDS})
    write(args.out, result)
    print(json.dumps({"results": {k: {m: v[m] for m in ("mrr", "nll", "ece")} for k, v in result["results"].items()},
                      "set_minus": result["set_minus"], "external": result.get("external")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
