"""Matched W1 reader ablation and export of aggregate-only widened placement."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.c3_placement import (
    ACTIONS,
    CAP,
    SLOTS,
    WIDTHS,
    decide,
    positions,
    standardize,
    top_candidates,
)
from casmi.aligned.c3_wide_placement import FORMAT, WIDTH, WidePlacement, feature_arrays, feature_names
from scripts.c3_rerank.widen_report import scope_table
from scripts.editsearch.c3_w1_oof_placement import expected_cost
from scripts.iso_unified.evaluate import paired
from scripts.kaggle.c3_live_placement import L2_KEY, L2_RISK, fit

ARMS = {"writer": (), "omni_only": ("omni",), "e2e_only": ("e2e",), "verifier": ("omni", "e2e")}
ESTIMATORS = ("ridge", "neighbors")
RISKS = (1., 2.)
PREFIX = "e2e_rrf_at16_guarded"


def model_config(fitted: dict, readers: tuple[str, ...], risk: float = 1.) -> dict:
    c, q = feature_names(readers)
    return {
        **{k: fitted[k] for k in ("candidate_mean", "candidate_scale", "candidate_w",
                                 "query_mean", "query_scale", "query_w")},
        "format": FORMAT, "width": WIDTH, "readers": readers, "risk": risk,
        "candidate_features": c, "query_features": q,
    }


def plan(top: np.ndarray, actions: np.ndarray, requests: pl.DataFrame) -> pl.DataFrame:
    return pl.DataFrame({
        "qid": requests["qid"],
        "keys": pl.Series([top[i, :WIDTHS[a]].tolist() for i, a in enumerate(actions)], dtype=pl.List(pl.String)),
        "slots": pl.Series([list(ACTIONS[a]) for a in actions], dtype=pl.List(pl.Int32)),
    })


def calibration(model: WidePlacement, cx: np.ndarray, owner: np.ndarray, truth: np.ndarray,
                p: np.ndarray, log_z: np.ndarray) -> np.ndarray:
    """Exact categorical proper scores, including the stable zero-logit null."""
    base = standardize(cx, model.candidate_mean, model.candidate_scale)
    logits = np.column_stack((np.ones(len(base)), base)) @ model.candidate_w
    n = len(log_z)
    p_none = np.exp(-log_z)
    present = np.bincount(owner[truth], minlength=n).astype(bool)
    log_y = np.bincount(owner[truth], weights=logits[truth], minlength=n) - log_z
    if not np.allclose(np.bincount(owner, weights=p, minlength=n) + p_none, 1., rtol=0, atol=1e-12):
        raise ValueError("suffix probabilities and null state do not normalize")
    brier = np.bincount(owner, weights=p ** 2, minlength=n) + p_none ** 2 + 1 - 2 * np.exp(log_y)
    return np.column_stack((p_none, -log_y, brier, (p_none - ~present) ** 2, ~present))


def held_predictions(rows: pl.DataFrame, requests: pl.DataFrame, damage: np.ndarray,
                     reader_names: tuple[str, ...], out: Path, arm: str):
    model_dir = out / "models" / arm
    model_dir.mkdir(parents=True)
    folds = requests["fold_family"].to_numpy()
    owner = np.searchsorted(requests["qid"].to_numpy(), rows["qid"].to_numpy())
    truth = rows["key"].to_numpy() == requests["truth_key"].to_numpy()[owner]
    cx, qx = feature_arrays(rows, requests, reader_names)
    probs = np.full(len(rows), np.nan)
    ridge = np.full(damage.shape, np.nan)
    local = np.full_like(ridge, np.nan)
    metrics = np.full((len(requests), 5), np.nan)
    checked_actions = {risk: [] for risk in RISKS}
    model_rows = {}
    for fold in np.unique(folds):
        train = folds != fold
        held = ~train[owner]
        suffix = int(fold)
        cfg = model_config(fit(cx, qx, owner, truth, damage, train), reader_names)
        artifact = model_dir / f"fold-{suffix}.json"
        receipt.write(artifact, cfg)
        model = WidePlacement.load(artifact)
        held_requests = requests.filter(pl.Series(~train))
        held_owner = np.searchsorted(held_requests["qid"].to_numpy(), rows["qid"].to_numpy()[held])
        p, cost, z = model.predict(cx[held], held_owner, qx[~train])
        probs[held], ridge[~train] = p, cost
        local[~train] = expected_cost(qx, damage, train)
        metrics[~train] = calibration(model, cx[held], held_owner, truth[held], p, z)
        held_rows = rows.filter(pl.Series(held))
        active_rows = held_rows.join(held_requests.filter("admit").select("qid"), on="qid", how="semi")
        checked_actions[1.].append(model.plan(active_rows, held_requests))
        high_risk = model_dir / f"fold-{suffix}-risk2.json"
        receipt.write(high_risk, cfg | {"risk": 2.})
        checked_actions[2.].append(WidePlacement.load(high_risk).plan(active_rows, held_requests))
        model_rows[str(suffix)] = {
            "trained_queries": int(train.sum()), "held_queries": int((~train).sum()),
            "trained_exact_hits": int(truth[~held].sum()), "held_exact_hits": int(truth[held].sum()),
        }
    if not all(np.isfinite(v).all() for v in (probs, ridge, local, metrics)):
        raise ValueError("nonfinite active-v6 held predictions")
    final = fit(cx, qx, owner, truth, damage, np.ones(len(requests), dtype=bool))
    for risk in RISKS:
        filename = "final.json" if risk == 1. else "final-risk2.json"
        receipt.write(model_dir / filename, model_config(final, reader_names, risk))
        WidePlacement.load(model_dir / filename)
    values = requests.select("qid", "fold_family", "admit").with_columns(
        *(pl.Series(k, metrics[:, j]) for j, k in enumerate(("p_none", "nll", "brier", "none_brier", "target_none"))),
    )
    rows.select("qid", "key", "smiles").with_columns(pl.Series("p_hit", probs)).write_parquet(out / f"{arm}-oof.parquet")
    values.write_parquet(out / f"{arm}-calibration.parquet")
    measures = {
        name: table.select(pl.len().alias("queries"), pl.col("nll", "brier", "none_brier", "p_none", "target_none").mean())
        .row(0, named=True)
        for name, table in (("suffix", values), ("guarded_suffix", values.filter("admit")))
    }
    plans = {risk: pl.concat(arms).sort("qid") for risk, arms in checked_actions.items()}
    return probs, {"ridge": ridge, "neighbors": local}, owner, plans, model_rows, measures


def qualify(rows, req, bags, prefix, geometry, ranks, damage, admit, keep_bags, out: Path,
            h1: dict, usage_scope, inputs: dict[str, Path]) -> None:
    if (len(req) != 807 or len(bags) != 2736 or int(keep_bags.sum()) != 2721
            or req["fold_family"].n_unique() != 5 or 0 in req["route_rank"]):
        raise ValueError("active-v6 calibration requires the exact selection-qualified W1 suffix")
    query = (req.select("qid", "route_rank", "truth_key", "fold_family", "p_absent")
             .hstack(geometry.select(*(f"gap_{s}" for s in SLOTS)))
             .with_columns(pl.Series("admit", admit)))
    live_ranks = positions(query.select(*(f"gap_{s}" for s in SLOTS)).to_numpy())
    if not np.array_equal(ranks, live_ranks):
        raise ValueError("widened W1 slots differ from live tie-boundary geometry")
    idx = np.searchsorted(bags["qid"].to_numpy(), query["qid"].to_numpy())
    if not (prefix["qid"].equals(bags["qid"]) and keep_bags[idx].all()):
        raise ValueError("active-v6 scope changes frozen prefix or selection-exposed rows")
    parent = bags["legacy_2q"].to_numpy()
    reference = prefix[PREFIX].to_numpy()
    if not np.array_equal(reference[idx], parent[idx]):
        raise ValueError("the frozen 20% policy affects a widened suffix query")
    target = query["truth_key"].to_numpy()
    ordinal = np.arange(len(query))
    qualified_bags = bags.filter(pl.Series(keep_bags))
    result, seen = {}, {}
    by_query = bags.select("qid", "family", "cls", "pool", "legacy_2q", "any_candidate_identity_donor").with_columns(
        prefix=pl.Series(reference), selection_qualified=pl.Series(keep_bags),
    )
    for arm, readers in ARMS.items():
        p, costs, owner, served, fold_models, calib = held_predictions(rows, query, damage, readers, out, arm)
        top, probs, counts = top_candidates(rows["key"].to_numpy(), owner, p, len(query))
        result[arm] = {"readers": readers, "models": fold_models, "calibration": calib, "policies": {}}
        for estimator in ESTIMATORS:
            for risk in RISKS:
                actions = decide(probs, ranks, risk * costs[estimator], counts, admit)
                name = f"{arm}_{estimator}_risk{int(risk)}"
                deploy = plan(top, actions, query)
                if estimator == "ridge" and not deploy.equals(served[risk]):
                    raise ValueError(f"{arm} aggregate runtime does not reproduce held W1 actions")
                deploy.write_parquet(out / f"{name}-actions.parquet")
                rank = ranks[ordinal, actions]
                hit = (top == target[:, None]) & (np.arange(CAP)[None, :] < WIDTHS[actions, None])
                reward = np.divide(hit, rank, out=np.zeros(rank.shape), where=rank > 0).sum(1)
                keys = np.zeros(len(bags), dtype=bool)
                keys[idx] = hit.any(1)
                after = reference.copy()
                after[idx] = parent[idx] + reward - damage[ordinal, actions]
                full = scope_table(bags, after, reference, keys)
                admitted = scope_table(qualified_bags, after[keep_bags], reference[keep_bags], keys[keep_bags])
                eligible = (full["strict"]["vs_prefix"]["delta"] > 0 and full["disjoint"]["vs_prefix"]["delta"] > 0
                            and all(full[k]["total_evictions"] == 0 for k in ("C1", "C2")))
                result[arm]["policies"][f"{estimator}_risk{int(risk)}"] = {
                    "full_fallback": full, "qualified": admitted, "eligible": eligible,
                    "issued_keys": int(WIDTHS[actions].sum()), "queries_acted": int((actions > 0).sum()),
                    "runtime_action_parity": True if estimator == "ridge" else None,
                }
                by_query = by_query.with_columns(pl.Series(name, after))
                seen[(arm, estimator, int(risk))] = after
    scopes = {"strict": np.ones(len(bags), dtype=bool), "disjoint": ~bags["any_candidate_identity_donor"].to_numpy()}
    for arm, detail in result.items():
        for estimator in ESTIMATORS:
            for risk in RISKS:
                value = detail["policies"][f"{estimator}_risk{int(risk)}"]
                delta = seen[(arm, estimator, int(risk))] - seen[("verifier", estimator, int(risk))]
                value["vs_both_full_fallback"] = {
                    name: paired(delta[mask], bags["family"].to_numpy()[mask]) for name, mask in scopes.items()
                }
    by_query.write_parquet(out / "query.parquet")
    meta = receipt.receipt(inputs | {
        "active_v6_fit_code": Path(__file__),
        "ridge_fit_code": Path(fit.__code__.co_filename),
        "neighbor_cost_code": Path(expected_cost.__code__.co_filename),
    }, {
        "format": "casmi-c3-active-v6-calibration-v1", "routes": 50,
        "width": WIDTH, "n_full": len(bags), "n_qualified": int(keep_bags.sum()), "suffix_training_queries": len(query),
        "risk": RISKS, "actions": ACTIONS, "candidate_penalty": L2_KEY, "ridge_penalty": L2_RISK,
        "fallback_prefix": PREFIX, "n_acquisition_qualified_suffix_requests": int(admit.sum()),
        "neighbor_model": "diagnostic only; no query bank serialized",
        "role": "final aggregate fits unseen queries only; held W1 requires family-fold artifact",
        "h1_no_action": h1, "usage": usage_scope.report(),
    })
    meta["results"] = result
    meta["outputs"] = {str(p.relative_to(out)): receipt.file_digest(p) for p in out.rglob("*") if p.is_file()}
    receipt.write(out / "report.json", meta)
    print(json.dumps({
        arm: {name: {"mrr": x["full_fallback"]["strict"]["mrr"],
                     "disjoint": x["full_fallback"]["disjoint"]["mrr"],
                     "evictions": sum(x["full_fallback"][c]["total_evictions"] for c in ("C1", "C2")),
                     "eligible": x["eligible"]}
              for name, x in vals["policies"].items()} for arm, vals in result.items()
    }, indent=2), flush=True)
