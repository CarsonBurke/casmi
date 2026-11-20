"""Run the registered local-question experiment. Invoke from the repository root with PYTHONPATH=src."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from question_data import bags_and_labels, digest, mapped, panel
from question_model import bits, fit, tree_scores

from casmi import usage
from casmi.metric import expected_rr


def rank_metrics(s, t):
    better = np.count_nonzero(s > s[t])
    tied = np.count_nonzero(s == s[t]) - 1
    return {"top1": float(better == 0) / (1 + tied), "rr": float(expected_rr(better, tied))}


def tanimoto(one, others):
    both = np.bitwise_count(one & others).sum(1)
    either = np.bitwise_count(one | others).sum(1)
    return both / np.maximum(1, either)


def run(data, runs, out):
    q, table = panel(data, runs)
    print(f"panel {len(q)} × {len(table)} total rows", flush=True)
    x, fp, train, sources, donors, donor_spec = bags_and_labels(data, q)
    train.write_parquet(out / "question_train.parquet")
    q = q.with_columns(source=pl.Series(sources), donor=pl.Series(donors), donor_spec=pl.Series(donor_spec))
    q.write_parquet(out / "question_queries.parquet")
    y = bits(fp)
    ntrain = len(y)
    selected, models, residuals = None, [], []
    fractions = [1, 2, 4, 8]
    for f in fractions:
        m, selected, qual, residual = fit(x[:ntrain], y, x[ntrain:], ntrain * f // 8, selected)
        if f == 1:
            split_quality = qual.copy()
        models.append(m)
        residuals.append(residual)
        print(f"fit {f}/8, {len(selected)} questions, relative solve residual {residual:.2g}", flush=True)
    del x, y
    store = data / "e2s/isomers"
    candidate_fp = mapped(store, "fp")
    truth_fp = mapped(store / "anchors", "fp")
    facts = data / "one/catalogue"
    assert (
        json.loads((facts / "meta.json").read_text())["store_build"]
        == json.loads((store / "meta.json").read_text())["build"]
    )
    pop = mapped(facts, "facts")
    # Split questions, density covariances and bitwise calibration are shared across queries.
    all_models = [*models, models[-1], models[-1], models[-1], models[-1]]
    arm_names = ["tree1", "tree2", "tree4", "tree8", "swapped", "marginal_tree", "mean_bag", "bernoulli_tree"]
    history = np.array([True, True, True, True, True, False, True, False])
    priors = np.stack([m.prior for m in all_models])
    errors = np.stack([m.error_cov for m in all_models])
    covs = np.stack([m.prior_cov for m in all_models])
    scales = np.array([m.temperature for m in all_models])
    results, branches = [], []
    counts = table.group_by("qid").len().sort("qid")
    assert counts["qid"].equals(q["qid"])
    assert table["qid"].is_sorted()
    starts = np.r_[0, np.cumsum(counts["len"].to_numpy(), dtype=np.int64)]
    for j, (qid, cell, donor, source) in enumerate(q.select("qid", "pool", "donor", "source").iter_rows()):
        rows = table.slice(int(starts[j]), int(starts[j + 1] - starts[j]))
        assert rows["is_true"].sum() == 1 and rows["ik14"].n_unique() == len(rows)
        true = int(np.flatnonzero(rows["is_true"])[0])
        dbrow = rows["row"].to_numpy()
        rivals = np.flatnonzero(~rows["is_true"].to_numpy())
        assert dbrow[true] == -1 and np.all(dbrow[rivals] >= 0)
        fps = candidate_fp[dbrow.clip(min=0)]
        fps[true] = truth_fp[qid]
        byte = fps.view(np.uint8)
        z = np.ascontiguousarray((byte[:, selected // 8] >> (selected % 8).astype(np.uint8)) & 1)
        ref = rows["s_max"].to_numpy()
        measured = rivals[np.isfinite(ref[rivals])]
        pools = {"bucket": rivals}
        obscure = rivals[pop[dbrow[rivals], 5] == 0]
        if len(obscure):
            pools["zero_pop"] = obscure
        if np.isfinite(ref[true]) and len(measured):
            similarity = tanimoto(fps[true], fps[measured])
            # Tie-break with the stable bucket order, independent of spectra and model scores.
            pools.update(
                far=measured[[similarity.argmin()]], near=measured[[similarity.argmax()]], measured=measured
            )
        predictions = np.stack(
            [
                *[m.predicted[j] for m in models],
                models[-1].predicted[j + len(q)],
                models[-1].predicted[j],
                models[-1].prior,
                models[-1].predicted[j],
            ]
        )
        independent = scales[3] * (
            (predictions[3] - 0.5) / errors[3].diagonal() - (priors[3] - 0.5) / covs[3].diagonal()
        )
        pooled_scores = {}
        for f, model in zip(fractions, models, strict=True):
            zz = (z - model.joint.graph_mean) @ model.joint.graph_projection
            pooled_scores[f"joint{f}"] = model.joint.scores(zz, j)
            if f == 8 and donor >= 0:
                pooled_scores["joint_swap"] = model.joint.scores(zz, j + len(q))
        odds = models[-1].bernoulli
        pooled_scores["bernoulli_flat"] = z @ odds[j]
        if donor >= 0:
            pooled_scores["bernoulli_swap"] = z @ odds[j + len(q)]
        for pool, r in pools.items():
            take = np.r_[true, r]
            vals = np.ascontiguousarray(z[take])
            scores, gains, n = tree_scores(
                vals, 0, split_quality, predictions, priors, errors, covs, scales, history, odds[j]
            )
            arms = dict(zip(arm_names, scores, strict=True))
            if donor < 0:
                del arms["swapped"]
            arms.update({s: values[take] for s, values in pooled_scores.items()})
            arms.update({s: rows[s].to_numpy()[take] for s in ("F", "PMI", "writer")})
            if pool in ("far", "near", "measured"):
                arms["reference"] = ref[take]
            arms["flat"] = vals @ independent
            arms["oracle"] = np.all(vals == vals[0], axis=1)
            arms["oracle2048"] = np.all(fps[take] == fps[true], axis=1)
            arms["uniform"] = np.zeros(len(take))
            info = dict(qid=qid, cell=cell, source=source, pool=pool, keys=len(take), swapped=donor >= 0)
            for name, score in arms.items():
                results.append(dict(**info, arm=name, **rank_metrics(score, 0)))
            if pool == "bucket":
                for a in (3, 4, 5, 6):
                    if a == 4 and donor < 0:
                        continue
                    for band, count, gain in zip((">8", "5–8", "2–4"), n, gains[a], strict=True):
                        branches.append(
                            dict(qid=qid, band=band, arm=arm_names[a], n=int(count), gain=float(gain))
                        )
    pl.DataFrame(results).write_parquet(out / "question_ranks.parquet")
    pl.DataFrame(branches).write_parquet(out / "question_branches.parquet")
    np.savez(
        out / "question_splits.npz", storage_bits=selected, morgan_bits=selected ^ 7, quality=split_quality
    )
    return {
        "fit_sizes": [ntrain * f // 8 for f in fractions],
        "relative_solve_residuals": residuals,
        "temperatures": scales[:4].tolist(),
        "logistic_max_gradients": [m.gradient for m in models],
        "questions": len(selected),
        "panel": len(q),
        "keys": len(table),
        "holdout_sha256": digest(data / "aligned/holdouts/novel_z.parquet"),
        "candidate_table_sha256": digest(data / "aligned/cands_holdout/table.parquet"),
        "training_receipt_sha256": digest(out / "question_train.parquet"),
        "query_receipt_sha256": digest(out / "question_queries.parquet"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    start = time.monotonic()
    with usage.Scope(interval=0.1, whole=True) as scope:
        report = run(args.data, args.runs, args.out)
    report.update(wall_s=time.monotonic() - start, main=usage.process(), scope=scope.report())
    (args.out / "question_run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
