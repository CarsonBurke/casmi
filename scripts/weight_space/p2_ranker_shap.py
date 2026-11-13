"""Read A3's stage-2 (fit 0) and stage-1 LightGBM boosters: gain/split importance, tree-path interactions, and
TreeSHAP (LightGBM pred_contrib) on a per-query sample of shortlist rows, each query by its held-out fold's booster.

Stage-2 features are rebuilt from the frozen A3 shortlist (`a3_short.parquet`, every input column) with the frozen
W1 tree's `casmi.rank.features` (the code that fitted the boosters); parity against fit 0's OOF scores is checked.

Sample per query: its true row(s), the 10 best stage-2 non-true rows and 10 random others. For queries whose truth is a
COCONUT/LOTUS member the truth row is also scored NP-cleared (`clear_np`), the 0.22 headline share.
Outputs (OUT/shap/): importance.parquet, interactions.parquet, sample.parquet (meta + per-feature phi), parity.json.

    PYTHONPATH=data/tmp/fcp_transfer_v3/w1_source/src:. uv run python -m scripts.weight_space.p2_ranker_shap
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi.rank import clear_np, feature_blocks, features, member_truth_queries, np_features, query_folds
from scripts.weight_space.p2_ranker_common import (FOLDS, OUT, SHORT, STAGE1_MODEL, STAGE2, STAGE2_MODEL, family)

META = ["qid", "ik14", "smiles", "formula", "is_true", "in_pubchem", "in_coconut", "in_lotus", "in_library",
        "generated", "guided", "guided_kind", "edit_kind", "guided_routes", "n_routes", "mono", "query_mass"]


def boosters(d) -> list[lgb.Booster]:
    return [lgb.Booster(model_file=str(f)) for f in sorted(d.glob("fold*.txt"))]


def importance(bs: list[lgb.Booster], stage: str) -> pl.DataFrame:
    names = bs[0].feature_name()
    gain = np.mean([b.feature_importance("gain") for b in bs], 0)
    split = np.mean([b.feature_importance("split") for b in bs], 0)
    return pl.DataFrame({"stage": stage, "feature": names, "family": [family(n) for n in names],
                         "gain": gain / gain.sum(), "split": split / split.sum()})


def interactions(bs: list[lgb.Booster], stage: str) -> pl.DataFrame:
    """Gain-weighted parent -> child split pairs over all trees (an xgbfi-style interaction reading)."""
    acc = defaultdict(float)
    cnt = defaultdict(int)
    for b in bs:
        names = b.feature_name()
        for tree in b.dump_model()["tree_info"]:
            def walk(node, parent):
                if "split_index" not in node:
                    return
                f = names[node["split_feature"]]
                if parent is not None and parent != f:
                    key = tuple(sorted((parent, f)))
                    acc[key] += node["split_gain"]
                    cnt[key] += 1
                walk(node["left_child"], f)
                walk(node["right_child"], f)
            walk(tree["tree_structure"], None)
    tot = sum(acc.values())
    rows = [{"stage": stage, "a": a, "b": b, "fa": family(a), "fb": family(b), "gain": g / tot, "count": cnt[(a, b)]}
            for (a, b), g in acc.items()]
    return pl.DataFrame(rows).sort("gain", descending=True)


def main() -> None:
    out = OUT / "shap"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    b2, b1 = boosters(STAGE2_MODEL), boosters(STAGE1_MODEL)
    pl.concat([importance(b2, "s2"), importance(b1, "s1")]).write_parquet(out / "importance.parquet")
    pl.concat([interactions(b2, "s2").head(400), interactions(b1, "s1").head(400)]).write_parquet(out / "interactions.parquet")
    print(f"importance/interactions {time.time() - t0:.0f}s", flush=True)

    t = pl.read_parquet(SHORT).sort("qid", "ik14")
    if os.environ.get("P2_LIMIT"):  # smoke test on the first queries (folds then differ from the fit's)
        t = t.filter(pl.col("qid").is_in(t["qid"].unique().sort().head(int(os.environ["P2_LIMIT"])).implode()))
    names = b2[0].feature_name()
    uq, qi = np.unique(t["qid"].to_numpy(), return_inverse=True)
    fm = pl.read_parquet(FOLDS).sort("qid")
    fmq = fm.filter(pl.col("qid").is_in(pl.Series(uq).implode()))
    assert (fmq["qid"].to_numpy() == uq).all()
    fold = fmq["fold"].to_numpy()
    # The gate's fold map is fit_oof's own split of the full shortlist's queries.
    parity = {"fold_map_equals_query_folds": bool(len(fm) == len(uq) and (query_folds(len(uq), 5, 0) == fold).all())}
    fold_r = fold[qi]

    # Fit 0's OOF stage-2 scores on the shortlist rows (lifted by a constant above the rest of the pool).
    fit = (pl.scan_parquet(STAGE2).select("qid", "ik14", "rank_score", "rank_score_non_np")
           .join(t.lazy().select("qid", "ik14"), on=["qid", "ik14"], how="semi").collect())
    t = t.join(fit.rename({"rank_score": "fit_score", "rank_score_non_np": "fit_score_non_np"}), on=["qid", "ik14"],
               how="left", maintain_order="left")
    assert t["fit_score"].null_count() == 0

    member = np.isin(uq, member_truth_queries(t))
    cleared = [n for n in np_features(t) if n in names]
    rng = np.random.default_rng(0)
    pred = np.empty(t.height)
    sample_rows, sample_x, sample_kind = [], [], []
    # Rank of each row by fit 0's stage-2 OOF within its query (non-true rows only matter for the sample).
    rk = t.select(r=pl.col("fit_score").rank("ordinal", descending=True).over("qid"))["r"].to_numpy()
    is_true = t["is_true"].to_numpy()
    for rows, block, m in feature_blocks(t, names):
        f = fold_r[rows]
        for k in range(5):
            s = f == k
            if s.any():
                pred[rows[s]] = b2[k].predict(m[s], num_threads=8)
        # Sample: truths, top-10 non-true by stage 2, 10 random other rows, per query.
        bq = qi[rows]
        top = (~is_true[rows]) & (rk[rows] <= 11)
        rnd = np.zeros(len(rows), bool)
        for qq in np.unique(bq):
            cand = np.flatnonzero((bq == qq) & ~top & ~is_true[rows])
            rnd[rng.choice(cand, min(10, len(cand)), replace=False)] = True
        sel = is_true[rows] | top | rnd
        sample_rows.append(rows[sel])
        sample_x.append(m[sel].copy())
        sample_kind.append(np.where(is_true[rows][sel], "truth", np.where(top[sel], "top", "random")))
        # NP-cleared truth rows (member queries only).
        mq = member[bq]
        if mq.any():
            changed = clear_np(block, m, mq, names, cleared)
            tsel = changed[is_true[rows][changed]]
            sample_rows.append(rows[tsel])
            sample_x.append(m[tsel].copy())
            sample_kind.append(np.full(len(tsel), "truth_cleared"))
    print(f"features + predict {time.time() - t0:.0f}s", flush=True)
    lift = t["fit_score"].to_numpy() - pred
    parity |= {"lift_mean": float(lift.mean()), "lift_spread": float(lift.max() - lift.min()),
               "rows": t.height, "member_queries": int(member.sum())}
    print(parity, flush=True)

    rows = np.concatenate(sample_rows)
    x = np.concatenate(sample_x)
    kind = np.concatenate(sample_kind)
    phi = np.empty((len(rows), len(names) + 1))
    for k in range(5):
        s = fold_r[rows] == k
        phi[s] = b2[k].predict(x[s], pred_contrib=True, num_threads=16)
    print(f"shap {len(rows)} rows {time.time() - t0:.0f}s", flush=True)
    # Additivity: phi sums to the raw prediction.
    pr = np.empty(len(rows))
    for k in range(5):
        s = fold_r[rows] == k
        pr[s] = b2[k].predict(x[s], num_threads=8)
    parity["shap_additivity_maxerr"] = float(np.abs(phi.sum(1) - pr).max())
    ref = np.where(kind == "truth_cleared", t["fit_score_non_np"].to_numpy()[rows], t["fit_score"].to_numpy()[rows])
    err = np.abs(ref - parity["lift_mean"] - pr)
    parity["fit_vs_pred_sample_maxerr"] = float(err[kind != "truth_cleared"].max())
    parity["fit_vs_pred_cleared_maxerr"] = float(err[kind == "truth_cleared"].max()) if (kind == "truth_cleared").any() else None
    (out / "parity.json").write_text(json.dumps(parity, indent=1))
    meta = t[rows].select(META).with_columns(kind=pl.Series(kind), fold=pl.Series(fold_r[rows]), score=pl.Series(pr),
                                             s2_rank_fit=pl.Series(rk[rows]))
    phis = pl.DataFrame(phi.astype(np.float32), schema=[f"phi.{n}" for n in names] + ["phi.bias"])
    xs = pl.DataFrame(x, schema=[f"x.{n}" for n in names])
    pl.concat([meta, phis, xs], how="horizontal").write_parquet(out / "sample.parquet")
    print(json.dumps(parity, indent=1))


if __name__ == "__main__":
    main()
