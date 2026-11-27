"""Cross-fit novel-key probability and incumbent displacement on the fixed W1 C3 tape."""

from __future__ import annotations

import argparse
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from casmi import receipt, usage
from casmi.metric import MAX_RANK, expected_rr
from scripts.editsearch.c3_w1_writer_issue import baseline, read, signed, sources
from scripts.iso_unified.evaluate import expected_rr as slate_rr
from scripts.iso_unified.evaluate import paired

SLOTS = (1, 2, 3, 5)
CAP = 3
ACTIONS = [()] + [a for k in range(1, CAP + 1) for a in combinations_with_replacement(SLOTS, k)]
WIDTHS = np.array([len(a) for a in ACTIONS])
PENALTY = .01
NEIGHBORS = 84
ID = ["qid", "key"]
PRIMARY = ("p_absent", "formula_posterior", "draw_count", "draw_share", "formula_draw_share",
           "draw_entropy", "formula_draw_entropy")
EXTRA = ("writer_pmi", "writer_canon_gap")


def one_file(root: Path, name: str, config: str) -> Path:
    path = root / config
    return signed(root / name, read(path)["outputs"][name])


def exact_geometry(rows: pl.DataFrame, bags: pl.DataFrame) -> pl.DataFrame:
    incumbent = (rows.filter(pl.col("legacy_2q").is_finite())
                 .sort("legacy_2q", descending=True, maintain_order=True)
                 .with_columns(keyless=pl.when(pl.col("key").is_null()).then(pl.col("ik14")))
                 .unique(["qid", "key", "keyless"], keep="first")
                 .with_columns(level=pl.col("legacy_2q").rank("min", descending=True).over("qid").cast(pl.Int32)))
    level = incumbent.group_by("qid", "level").agg(pl.len().alias("width"), pl.col("is_true").any())
    details = (level.group_by("qid").agg(
        pl.col("width").sum().cast(pl.Int32).alias("n"),
        pl.col("level").filter("is_true").min().alias("truth_level"),
        pl.col("width").filter("is_true").sum().cast(pl.Int32).alias("truth_width"),
        *(pl.col("level").filter(pl.col("level") >= s).min().alias(f"gap_{s}") for s in SLOTS),
    ))
    return bags.select("qid").join(details, on="qid", how="left", validate="1:1").with_columns(
        pl.col("n", "truth_width").fill_null(0),
    ).with_columns(*(pl.col(f"gap_{s}").fill_null(pl.col("n") + 1) for s in SLOTS))


def placements(gaps: np.ndarray, truth_level: np.ndarray, truth_width: np.ndarray,
               base_rr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ranks = np.zeros((len(gaps), len(ACTIONS), CAP), dtype=np.int32)
    cost = np.zeros((len(gaps), len(ACTIONS)))
    for i, a in enumerate(ACTIONS[1:], 1):
        boundary = gaps[:, [SLOTS.index(s) for s in a]]
        ranks[:, i, :len(a)] = boundary + np.arange(len(a))
        width = np.maximum(truth_width, 1)
        rank = np.maximum(truth_level - 1, 0) + (boundary <= truth_level[:, None]).sum(1)
        rr = expected_rr(rank, width - 1) * (truth_width > 0)
        cost[:, i] = base_rr - rr
    return ranks, cost


def standardize(x: np.ndarray, selected: np.ndarray) -> np.ndarray:
    ref = x[selected]
    observed = np.isfinite(x)
    count = np.isfinite(ref).sum(0)
    center = np.divide(np.nansum(ref, axis=0), count, where=count != 0, out=np.zeros(ref.shape[1]))
    filled = np.where(observed, x, center)
    scale = filled[selected].std(axis=0)
    scale[scale < 1e-8] = 1
    return np.concatenate(((filled - center) / scale, (~observed).astype(float)), axis=-1)


def posterior(x: np.ndarray, owners: np.ndarray, y: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, dict]:
    """One conditional softmax per query, including a zero-logit unissued truth."""
    n = len(train)
    z = np.column_stack((np.ones(len(x)), standardize(x, train[owners])))
    use = train[owners]
    fit, owner, truth = z[use], owners[use], y[use]
    n_fit = int(train.sum())
    penalty = np.r_[0., np.full(z.shape[1] - 1, PENALTY)]
    truth_sum = fit[truth].sum(0)

    def probabilities(v, memberships):
        max_per = np.zeros(n)
        np.maximum.at(max_per, memberships, v)
        exp = np.exp(v - max_per[memberships])
        log_z = max_per + np.log(np.exp(-max_per) + np.bincount(memberships, weights=exp, minlength=n))
        return np.exp(v - log_z[memberships]), log_z

    def objective(w):
        p, log_z = probabilities(fit @ w, owner)
        loss = (log_z[train].sum() - truth_sum @ w) / n_fit + .5 * np.dot(penalty, w ** 2)
        grad = (fit.T @ p - truth_sum) / n_fit + penalty * w
        return loss, grad

    fit_result = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    if not fit_result.success:
        raise ValueError(f"candidate posterior failed to converge: {fit_result.message}")
    pr, _ = probabilities(z @ fit_result.x, owners)
    return pr, {"train_positive_queries": int(truth.sum()), "iterations": fit_result.nit,
                "objective": float(fit_result.fun), "weights": fit_result.x.tolist()}


def expected_cost(query_x: np.ndarray, y: np.ndarray, train: np.ndarray) -> np.ndarray:
    features = standardize(query_x, train)
    distance = cdist(features[~train], features[train], metric="sqeuclidean")
    neighbors = min(NEIGHBORS, int(train.sum()) - 1)
    bandwidth = np.maximum(np.partition(distance, neighbors, axis=1)[:, neighbors], 1e-9)
    weights = np.exp(-3 * distance / bandwidth[:, None])
    return weights @ y[train] / weights.sum(1, keepdims=True)


def value(p: np.ndarray, ranks: np.ndarray) -> np.ndarray:
    return (np.divide(1, ranks, where=(ranks > 0) & (ranks <= MAX_RANK),
                      out=np.zeros(ranks.shape)) * p[:, None]).sum(-1)


def choose(probs: np.ndarray, ranks: np.ndarray, cost: np.ndarray, num: np.ndarray, cap: int, risk: float):
    utility = value(probs, ranks) - risk * cost
    available = WIDTHS[None] <= np.minimum(num, cap)[:, None]
    return np.where(available, utility, -np.inf).argmax(1)


def feature_arrays(data: pl.DataFrame, requests: pl.DataFrame, extra: bool) -> tuple[np.ndarray, np.ndarray]:
    posterior = np.maximum(data["formula_posterior"].to_numpy(), np.finfo(float).tiny)
    p_absent = data["p_absent"].to_numpy()
    candidate = [p_absent, np.log(posterior), np.log1p(data["draw_count"].to_numpy()),
                 data["draw_share"].to_numpy(), data["formula_draw_share"].to_numpy(),
                 data["draw_entropy"].to_numpy(), data["formula_draw_entropy"].to_numpy()]
    # Query inputs use the same runtime feature families and stay defined for empty proposals.
    aggregates = data.group_by("qid").agg(
        pl.col("formula_posterior", "draw_share").max(),
        pl.col("draw_entropy", "formula_draw_entropy").first(),
    )
    if extra:
        candidate += [data[col].to_numpy() for col in EXTRA]
        aggregates = aggregates.join(data.group_by("qid").agg(pl.col(*EXTRA).max()),
                                     on="qid", validate="1:1")
    query = requests.select("qid", pl.col("p_absent").alias("routing")).join(
        aggregates, on="qid", how="left", validate="1:1", maintain_order="left",
    ).drop("qid").to_numpy()
    return np.column_stack(candidate), query


def summarize(bags: pl.DataFrame, after: np.ndarray, fixed: np.ndarray,
              keys: list[list[str]], chosen: np.ndarray) -> dict:
    base = bags["legacy_2q"].to_numpy()
    target = bags["truth_key"].to_list()
    hit = np.array([t in k for t, k in zip(target, keys, strict=True)])
    result = {}
    scopes = {"strict": np.ones(len(bags), bool),
              "disjoint": ~bags["any_candidate_identity_donor"].to_numpy(),
              "np_nonmember": ((bags["pool"] == "np") & ~bags["member"]).to_numpy(),
              "routed_parent_missing": (bags["requested"] & ~bags["parent_hit"]).to_numpy()}
    for name in ("C1", "C2", "C3"):
        scopes[name] = (bags["cls"] == name).to_numpy()
    for scope, use in scopes.items():
        delta = after[use] - base[use]
        fam = bags["family"].to_numpy()[use]
        result[scope] = {
            "n": int(use.sum()), "mrr": float(after[use].mean()),
            "vs_base": paired(delta, fam), "vs_fixed5": paired(after[use] - fixed[use], fam),
            "issued_keys": int(chosen[use].sum()), "true_issued": int(hit[use].sum()),
            "gains": int((delta > 1e-12).sum()), "losses": int((delta < -1e-12).sum()),
            "gross_rr_gain": float(delta.clip(min=0).sum()), "gross_rr_loss": float(-delta.clip(max=0).sum()),
            "top25_evictions": int(((base[use] > 0) & (after[use] == 0)).sum()),
        }
    return result


def run(data: Path, features: Path, out: Path, guard: Path | None, writer_score: Path | None,
        *, verifier=None) -> None:
    out.mkdir(parents=True)
    paths, old = sources(data)
    archive = data / "tmp/c3_open_20261126/issuance/full-read"
    label_path = data / "tmp/lead_ideas_20261126/frontier_w1_bags.parquet"
    feature_path = one_file(features, "candidates.parquet", "features.json")
    requests_path = one_file(features, "requests.parquet", "features.json")
    guard_path = guard
    guard_meta = None if guard_path is None else guard_path.with_name("guard.json")
    if guard_meta is not None:
        signed(guard_path, read(guard_meta)["outputs"][guard_path.name])
    prior_read = archive / "blind-per-query.parquet"
    rows = pl.read_parquet(prior_read).select("qid", "parent_hit", "requested", "issued_key", "legacy_2q", "slot_5")
    bags = (pl.read_parquet(label_path).filter("guarded").join(rows, on="qid", validate="1:1").sort("qid"))
    req = pl.read_parquet(requests_path).join(bags.select("qid", "fold_family", "family"), on="qid", validate="1:1").sort("qid")
    scopes = [("basic", pl.read_parquet(feature_path), False, False)]
    if writer_score is not None:
        writer_meta = writer_score.with_name("scores.json")
        signed(writer_score, read(writer_meta)["outputs"][writer_score.name])
        score = pl.read_parquet(writer_score, columns=["qid", "smiles", *EXTRA])
        base_features = scopes[0][1]
        joined = base_features.join(score, on=["qid", "smiles"], how="left", validate="1:1")
        if len(score) != len(base_features) or len(joined) != len(score):
            raise ValueError("teacher-forced scores do not match candidate representatives")
        scopes.append(("writer", joined, False, False))
    if verifier is not None:
        if writer_score is None or guard is None:
            raise ValueError("verifier calibration requires the matched guarded writer control")
        matched = joined.join(verifier.candidates, on=ID, how="left", validate="1:1")
        scopes = [
            scopes[-1],
            ("verifier_candidate", matched, True, False),
            ("verifier_action", matched, False, True),
            ("verifier_joint", matched, True, True),
        ]
    results = {}
    receipts = {"features": features / "features.json", "prior_read": prior_read,
                "labels": label_path, "code": Path(__file__)}
    if writer_score is not None:
        receipts["writer_scores"] = writer_score
        receipts["writer_receipt"] = writer_meta
    if guard_path is not None:
        receipts["guard"] = guard_path
        receipts["guard_receipt"] = guard_meta
    if verifier is not None:
        receipts.update(verifier.inputs)
    with usage.Scope() as usage_scope:
        full = baseline(paths, bags)
        exact = slate_rr(bags.drop("legacy_2q"), full, ("legacy_2q",))
        if (len(bags) != 2736 or req.height != 549
                or not np.array_equal(exact["legacy_2q"].to_numpy(), bags["legacy_2q"].to_numpy())
                or abs(bags["legacy_2q"].mean() - old["scopes"]["strict"]["mrr"]["legacy_2q"]) > 1e-14):
            raise ValueError("strict incumbent full-slate comparator changed")
        em = exact_geometry(full.join(req.select("qid"), on="qid", how="semi"), req)
        del full
        cube, damage = placements(
            em.select(*(f"gap_{s}" for s in SLOTS)).to_numpy(), em["truth_level"].fill_null(0).to_numpy(),
            em["truth_width"].to_numpy(), req.join(bags.select("qid", "legacy_2q"), on="qid",
                                                  validate="1:1", maintain_order="left")["legacy_2q"].to_numpy(),
        )
        indices = np.searchsorted(bags["qid"].to_numpy(), req["qid"].to_numpy())
        base = bags["legacy_2q"].to_numpy()
        fixed = bags["slot_5"].to_numpy()
        targets = bags["truth_key"].to_numpy()[indices]
        fixed_key = bags["issued_key"].to_numpy()[indices]
        fixed_action = ACTIONS.index((5,))
        rr5 = base[indices] - damage[:, fixed_action] + value((fixed_key == targets)[:, None],
                                                              cube[:, fixed_action:fixed_action+1, :])[:, 0]
        fixed_has = np.array([key is not None for key in fixed_key])
        if not np.allclose(np.where(fixed_has, rr5, base[indices]), fixed[indices], atol=1e-14, rtol=0):
            raise ValueError("fast tie geometry fails the archived slot-5 exact parity")
        folds = req["fold_family"].to_numpy()
        if len(np.unique(folds)) != 5 or req.group_by("family").agg(pl.col("fold_family").n_unique()).filter(
            pl.col("fold_family") != 1
        ).height:
            raise ValueError("family is split across outer folds")
        admit = np.ones(len(req), bool)
        if guard_path is not None:
            flags = pl.read_parquet(guard_path)
            admit_join = req.select("qid").join(flags.select("qid", "admit"), on="qid", how="left", validate="1:1",
                                                 maintain_order="left")
            if admit_join["admit"].null_count():
                raise ValueError("missing query guard decisions")
            admit = admit_join["admit"].to_numpy()
        writer_reference = {}
        for scope, cand, candidate_verifier, action_verifier in scopes:
            cand = cand.join(req.select("qid"), on="qid", how="semi").sort(ID)
            if cand.select(ID).is_duplicated().any():
                raise ValueError("generated exact keys must be unique per query")
            owner = np.searchsorted(req["qid"].to_numpy(), cand["qid"].to_numpy())
            labels = cand["key"].to_numpy() == targets[owner]
            if int(labels.sum()) != 149:
                raise ValueError("the exact candidate coverage does not match the prior read")
            cx, qx = feature_arrays(cand, req, extra=scope != "basic")
            if candidate_verifier:
                cx = np.column_stack((cx, cand.select(pl.exclude(joined.columns)).to_numpy()))
            if action_verifier:
                query = req.select("qid").join(
                    verifier.queries, on="qid", how="left", validate="1:1", maintain_order="left",
                )
                qx = np.column_stack((qx, query.drop("qid").to_numpy()))
            probabilities = np.full(len(cand), np.nan)
            costs = np.full_like(damage, np.nan)
            audit = []
            for fold in np.unique(folds):
                fit = folds != fold
                p, stat = posterior(cx, owner, labels, fit)
                probabilities[~fit[owner]] = p[~fit[owner]]
                costs[~fit] = expected_cost(qx, damage, fit)
                audit.append(stat | {"fold": int(fold), "train": int(fit.sum()), "held": int((~fit).sum())})
            if not np.isfinite(probabilities).all() or not np.isfinite(costs).all():
                raise ValueError("nonfinite calibrated results")
            cand = cand.with_columns(p_hit=pl.Series(probabilities))
            cand.select(*ID, "p_hit").write_parquet(out / f"{scope}-scores.parquet")
            count = np.bincount(owner, minlength=len(req))
            starts = np.r_[0, np.cumsum(count)]
            top = np.full((len(req), CAP), None, object)
            top_p = np.zeros((len(req), CAP))
            keys = cand["key"].to_numpy()
            for i, (lo, hi) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
                best = lo + np.argsort(-probabilities[lo:hi], kind="stable")[:CAP]
                top[i, :len(best)] = keys[best]
                top_p[i, :len(best)] = probabilities[best]
            policy = {
                "fixed5_learned_key": np.where(count > 0, fixed_action, 0),
                "one": choose(top_p, cube, costs, count, 1, 1.),
                "multi": choose(top_p, cube, costs, count, CAP, 1.),
                "multi_risk1p5": choose(top_p, cube, costs, count, CAP, 1.5),
            }
            report = {}
            nominal = np.arange(len(req))
            for name, tuned in policy.items():
                for cover, allowed in (("all", np.ones_like(admit)), ("guarded", admit)):
                    actions = np.where(allowed, tuned, 0)
                    slot_lists = [list(ACTIONS[k]) for k in actions]
                    issued = [top[i, :WIDTHS[k]].tolist() for i, k in enumerate(actions)]
                    deploy = pl.DataFrame({"qid": req["qid"], "fold": req["fold_family"], "keys": issued, "slots": slot_lists})
                    plan_path = out / f"{scope}-{name}-{cover}.parquet"
                    deploy.write_parquet(plan_path)
                    # Write decisions without any exact-outcome or held-loss fields, before the replay.
                    mask = np.arange(CAP) < WIDTHS[actions, None]
                    rewards = value(((targets[:, None] == top) & mask).astype(float), cube[nominal, actions][:, None])[:, 0]
                    observed = base.copy()
                    observed[indices] += rewards - damage[nominal, actions]
                    deployed = [[] for _ in bags["qid"]]
                    for i, k in zip(indices, issued, strict=True):
                        deployed[i] = k
                    nkeys = np.zeros(len(base), int)
                    nkeys[indices] = WIDTHS[actions]
                    ref = fixed.copy()
                    ref[indices[~allowed]] = base[indices[~allowed]]
                    if verifier is not None and name == "multi":
                        if scope == "writer":
                            writer_reference[cover] = observed.copy(), actions.copy()
                            archived = verifier.writer_plans[cover]
                            if not deploy.cast(archived.schema).equals(archived):
                                raise ValueError(f"writer-only replay changed the archived {cover} actions")
                        old_rr, old_actions = writer_reference[cover]
                        differences = bags.select("qid", "family", "cls", "pool", "any_candidate_identity_donor").with_columns(
                            pl.Series("rr", observed), pl.Series("writer_rr", old_rr),
                        )
                        differences.write_parquet(out / f"{scope}-multi-{cover}-rr.parquet")
                        matched_delta = {}
                        for part, keep in {
                            "strict": np.ones(len(bags), bool),
                            "disjoint": ~bags["any_candidate_identity_donor"].to_numpy(),
                            **{c: (bags["cls"] == c).to_numpy() for c in ("C1", "C2", "C3")},
                        }.items():
                            matched_delta[part] = paired((observed - old_rr)[keep], bags["family"].to_numpy()[keep])
                    else:
                        old_actions, matched_delta = actions, {}
                    report[f"{name}_{cover}"] = {
                        "vs_writer": matched_delta,
                        "changed_actions": int((actions != old_actions).sum()),
                        "action_counts": {str(ACTIONS[i]): int(n) for i, n in enumerate(
                            np.bincount(actions, minlength=len(ACTIONS))) if n},
                        "scopes": summarize(bags, observed, ref, deployed, nkeys),
                        "fixed5_reference_mrr": float(ref.mean()),
                    }
            results[scope] = {"folds": audit, "policies": report}
    meta = receipt.receipt(receipts | {name: paths[name] for name in ("rows", "fit", "oof", "legacy")},
                           {"actions": ACTIONS, "regularization": PENALTY, "neighbors": NEIGHBORS,
                            "scope": usage_scope.report(),
                            **({"verifier": verifier.scope} if verifier is not None else {})})
    meta["measurements"] = results
    meta["outputs"] = {p.name: receipt.file_digest(p) for p in out.iterdir()}
    receipt.write(out / "report.json", meta)
    print({k: {p: v["scopes"]["strict"]["mrr"] for p, v in d["policies"].items()} for k, d in results.items()},
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "features", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--guard", type=Path)
    parser.add_argument("--writer-score", type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.out, args.guard, args.writer_score)


if __name__ == "__main__":
    main()
