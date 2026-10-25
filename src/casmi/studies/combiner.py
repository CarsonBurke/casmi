"""Does stage 2 need LightGBM? The same rerank with a linear conditional logit in its place.

Stage 2 (`casmi.rank --rerank`) reranks each query's stage-1 shortlist with LightGBM lambdarank over
about 100 hand-built features. If a linear model over the same evidence does as well, the trees add
nothing and the ranking reduces to a few calibrated weights over the models' scores and the priors;
if it does much worse, which features it cannot use says what the score models are missing.

Everything but the learner is the stage-2 run's: the shortlist (top `--top` of the stage-1 table), the
features (`casmi.rank.features`, with the same `--drop`), the folds (`fit_oof`'s), the query weights over
the training pools, and the cleared-truth (`as_non_np`) training copies at `NON_NP_SHARE`. The learner is
a conditional logit: per query, a softmax over its shortlist of a linear score, trained to put the mass
on the true rows (weighted log-likelihood, L2 on standardised coefficients, L-BFGS). Two feature sets:

  min   the score models' raw scores and the database priors (about 20 columns, each with a missing flag)
  all   every stage-2 feature (each with a missing flag where it has nulls; `edit_kind` and `guided_kind` one-hot)

Both sets are also fit with the stage-2 LightGBM itself (on the same design matrix), so
the four systems split LightGBM's lead into what the learner adds (trees: interactions, nonlinear
transforms, rank-based reads) and what the feature set adds. The full-feature LightGBM is the baseline.
A linear model scoring below it is expected (the baseline is a tuned local optimum); the point is where
the gap sits, i.e. which information an end-to-end ranker would have to absorb.

The LightGBM fits use the parameters the recorded runs did (`RECORDED_PARAMS`: stage 2's before it fixed
its threads and made training deterministic); `--gbm-params rank` uses stage 2's current `casmi.rank.PARAMS`.

A linear softmax is invariant to per-query constants, so a raw score and its gap to the query's best are
the same feature here; the rank-based (`_pct`) and formula-group features are what it cannot rebuild.
Reported: headline and paired bootstrap against the LightGBM stage-2 table (`--baseline`), under midrank tie RR
(`casmi.eval.report`'s default, the recorded definition).

    CUDA_VISIBLE_DEVICES= uv run python -m casmi.studies.combiner
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import torch

from casmi.eval.report import NON_NP_SHARE, bootstrap, headlines, query_weights, truth_popularity
from casmi.queries import read_queries
from casmi.rank import (
    CATEGORICAL,
    EDIT_KINDS,
    NON_NP_QID,
    PARAMS,
    above_stage1,
    as_non_np,
    features,
    folds_of,
    load_scores,
    member_truth_queries,
    query_folds,
    ranked_folds,
    shortlist,
)

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / "data/eval_v2"
FOLDS = 5
SCORES = [EVAL / f"scores/{s}.parquet" for s in ("inv_v3_frag", "library_k", "analogs_k", "fwd_v2")]
SID = ["log_pc_sids", "prior_sid_gap", "prior_sid_pct", "prior_sid_fgap", "prior_sid_fmax_gap", "prior_sid_fmean"]
MIN = ["joint_max", "joint_mean", "xe_max", "xe_mean", "inv_max", "inv_mean", "fwd_ll", "fwd_ll_mean", "fwd_explained",
       "lib_sim_max", "lib_sim_mean", "lib_frag_max", "ana_max", "ana_wmean", "ana_t1", "ana_tmax5",
       "log_pc_literature", "log_pc_patents", "log_pc_synonyms", "log_pc_n_cids", "in_coconut", "in_lotus",
       "in_library", "generated", "np_likeness", "abs_ppm"]
DROP_RAW = {"smiles", "coconut_id", "np_superclass", "np_class", "edit_name", "lib_mol_id"}
# Stage 2's LightGBM parameters as the recorded combiner runs used them: 16 threads, LightGBM's own choice of
# histogram layout, no determinism guarantee (`casmi.rank.PARAMS` has since pinned all three).
RECORDED_PARAMS = {**PARAMS, "num_threads": 16, "deterministic": False, "force_col_wise": False}
GBM_PARAMS = {"recorded": RECORDED_PARAMS, "rank": PARAMS}


def load(stage1_path: Path, pool: Path, scores: list[Path], top: int) -> tuple[pl.DataFrame, np.ndarray, pl.DataFrame]:
    """(stage-1 table sorted by qid, ik14; its shortlist mask; the shortlist's candidates with scores, same order)."""
    stage1 = pl.read_parquet(stage1_path, columns=["qid", "ik14", "is_true", "rank_score", "rank_score_non_np"]).sort("qid", "ik14")
    short = stage1.select(shortlist(top))["rank_score"].to_numpy()
    keys = stage1.filter(pl.Series(short)).select("qid", "ik14").lazy()
    cols = [c for c in pl.read_parquet_schema(pool) if c not in DROP_RAW]
    cands = pl.scan_parquet(pool).select(cols).join(keys, on=["qid", "ik14"], how="semi")
    for s in scores:
        cands = cands.join(load_scores(str(s)).lazy().join(keys, on=["qid", "ik14"], how="semi"), on=["qid", "ik14"], how="left")
    cands = cands.collect(engine="streaming").sort("qid", "ik14")
    assert (cands["ik14"] == stage1.filter(pl.Series(short))["ik14"]).all(), "shortlist rows differ from the stage-1 table"
    return stage1, short, cands


class Design:
    """Feature matrix of a feature set: nulls to 0 with a missing flag, `edit_kind` and `guided_kind`
    one-hot (the fit standardises it on its training rows)."""

    def __init__(self, names: list[str], x: pl.DataFrame):
        self.names = [n for n in names if n not in CATEGORICAL]
        self.flags = [n for n in self.names if x[n].null_count() > 0]
        self.onehot = [c for c in CATEGORICAL if c in names]

    def matrix(self, x: pl.DataFrame) -> np.ndarray:
        cols = [x[n].fill_null(0).fill_nan(0).to_numpy() for n in self.names]
        cols += [x[n].is_null().cast(pl.Float32).to_numpy() for n in self.flags]
        for c in self.onehot:
            codes = x[c].to_numpy()
            cols += [(codes == k).astype(np.float32) for k in range(len(EDIT_KINDS))]
        return np.stack(cols, 1).astype(np.float32)


def padded(qids: np.ndarray, m: np.ndarray, label: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """Rows grouped by query (`qids` sorted) into (queries, longest list, features), with the row mask, the
    true-row mask and the unique qids."""
    uq, start, size = np.unique(qids, return_index=True, return_counts=True)
    pos = np.arange(len(qids)) - np.repeat(start, size)
    grp = np.repeat(np.arange(len(uq)), size)
    x = torch.zeros(len(uq), size.max(), m.shape[1])
    x[grp, pos] = torch.from_numpy(m)
    valid = torch.zeros(len(uq), size.max(), dtype=torch.bool)
    valid[grp, pos] = True
    true = torch.zeros_like(valid)
    true[grp, pos] = torch.from_numpy(label.astype(bool))
    return x, valid, true, uq


def fit_logit(x: torch.Tensor, valid: torch.Tensor, true: torch.Tensor, w: torch.Tensor, l2: float) -> torch.Tensor:
    """Coefficients maximising sum_q w_q log(softmax mass on q's true rows) - l2 |beta|^2 (w normalised)."""
    beta = torch.zeros(x.shape[-1], requires_grad=True)
    w = w / w.sum()
    opt = torch.optim.LBFGS([beta], lr=1, max_iter=500, history_size=20, tolerance_grad=1e-7,
                            tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        s = x @ beta
        ll = (torch.logsumexp(s.masked_fill(~true, -torch.inf), 1) - torch.logsumexp(s.masked_fill(~valid, -torch.inf), 1))
        loss = -(w * ll).sum() + l2 * beta.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return beta.detach()


def fit_oof(cands: pl.DataFrame, queries: pl.DataFrame, popularity: pl.DataFrame, names: list[str], l2: float,
            learner: str = "logit", folds: int = FOLDS, seed: int = 0, pools: dict[str, float] | None = None,
            non_np_share: float = NON_NP_SHARE, gbm_params: dict = RECORDED_PARAMS,
            fold_map: pl.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray, pl.DataFrame]:
    """Out-of-fold scores (as is, and with truths cleared) of `learner` ("logit", or "gbm": LightGBM with
    `gbm_params` on the same rows), and the logit's coefficients of the full-data fit (None for "gbm"), folds
    (`fold_map` included) and weights as `casmi.rank.fit_oof`."""
    pools = pools or {"np": 1.0, "pub": 1.0}
    qids = cands["qid"].to_numpy()
    label = cands["is_true"].to_numpy()
    w = dict(query_weights(queries, popularity, pools=pools).iter_rows())
    uq = np.unique(qids)
    fold_of = dict(zip(uq, query_folds(len(uq), folds, seed) if fold_map is None else folds_of(uq, fold_map, folds),
                       strict=True))
    members = member_truth_queries(cands)
    # Features are query-relative and `as_non_np` row-wise, so whole-table features equal stage 2's blocks.
    np_rows = np.flatnonzero(np.isin(qids, members))
    x_all = features(cands)[0]
    x_np = features(as_non_np(cands[np_rows]))[0]
    design = Design(names, x_all)
    m_all, m_np = design.matrix(x_all), design.matrix(x_np)

    trained = np.array([q for q in uq if q in w and label[qids == q].any()])
    tw = {int(q): w[q] for q in trained}
    aug = trained[np.isin(trained, members)]
    for q in aug:
        tw[int(q) + NON_NP_QID] = non_np_share * w[q]
        tw[int(q)] *= 1 - non_np_share

    def train(fold: int | None):
        """(coefficients, intercept) on the raw features, or (booster, 0), fit on the training queries outside `fold`."""
        sel_q = trained if fold is None else trained[np.vectorize(fold_of.get)(trained) != fold]
        rows = np.isin(qids, sel_q)
        rows_np = np.isin(qids[np_rows], aug[np.isin(aug, sel_q)])
        m = np.concatenate([m_all[rows], m_np[rows_np]])
        q = np.concatenate([qids[rows].astype(np.int64), qids[np_rows][rows_np].astype(np.int64) + NON_NP_QID])
        lab = np.concatenate([label[rows], label[np_rows][rows_np]])
        if learner == "gbm":
            ds = lgb.Dataset(m, label=lab, group=np.unique(q, return_counts=True)[1],
                             weight=np.array([tw[int(g)] for g in q]), free_raw_data=False)
            booster = lgb.train({**gbm_params, "seed": seed}, ds, num_boost_round=600)
            return booster, 0.0
        mu, sd = m.mean(0), m.std(0) + 1e-6
        x, valid, true, gq = padded(q, (m - mu) / sd, lab)
        beta = fit_logit(x, valid, true, torch.tensor([tw[int(g)] for g in gq], dtype=torch.float32), l2)
        return beta / torch.from_numpy(sd), float(-(mu / sd) @ beta.numpy())

    oof = np.empty(len(cands))
    fold = np.vectorize(fold_of.get)(qids)
    fits = [train(f) for f in range(folds)]

    def predict(fit, m: np.ndarray) -> np.ndarray:
        model, b0 = fit
        return model.predict(m) if learner == "gbm" else m @ model.numpy() + b0

    for f, fit in enumerate(fits):
        sel = fold == f
        oof[sel] = predict(fit, m_all[sel])
    oof_np = oof.copy()
    np_fold = fold[np_rows]
    for f, fit in enumerate(fits):
        sel = np_fold == f
        oof_np[np_rows[sel]] = predict(fit, m_np[sel])
    if learner == "gbm":
        return oof, oof_np, None
    beta, _ = train(None)
    cols = design.names + [f"{n}_missing" for n in design.flags] + [f"{c}_{k}" for c in design.onehot for k in EDIT_KINDS]
    coef = pl.DataFrame({"feature": cols, "coef_per_sd": (beta.numpy() * m_all.std(0)).tolist()}).sort(
        pl.col("coef_per_sd").abs(), descending=True)
    return oof, oof_np, coef


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", type=Path, default=EVAL / "ranked_v3_frag_hn_nosid.parquet")
    ap.add_argument("--baseline", type=Path, default=EVAL / "ranked_v3_frag_s2.parquet")
    ap.add_argument("--pool", type=Path, default=EVAL / "pool.parquet")
    ap.add_argument("--scores", nargs="*", type=Path, default=SCORES)
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--top", type=int, default=500)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--gbm-params", choices=sorted(GBM_PARAMS), default="recorded",
                    help="LightGBM parameters: as the recorded runs (default) or stage 2's current ones")
    args = ap.parse_args()
    torch.set_num_threads(8)
    queries = read_queries(args.queries)
    stage1, short, cands = load(args.stage1, args.pool, args.scores, args.top)
    popularity = truth_popularity(pl.scan_parquet(args.pool).filter(pl.col("is_true"))
                                  .select("qid", "is_true", "pc_literature", "pc_patents", "pc_synonyms").collect(engine="streaming"))
    folds = ranked_folds(args.stage1, FOLDS)  # stage 2's split: the stage-1 table's (`casmi.rank`)
    names = [n for n in features(cands.head(0))[1] if n not in SID]
    sets = {"min": [n for n in MIN if n in names], "all": names}
    print(f"shortlist {len(cands)} rows over {cands['qid'].n_unique()} queries; features: min {len(sets['min'])}, all {len(names)}")

    table = pl.read_parquet(args.baseline, columns=["qid", "ik14", "is_true", "rank_score", "rank_score_non_np"]).sort("qid", "ik14")
    assert (table["ik14"] == stage1["ik14"]).all()
    systems = []
    for learner in ("gbm", "logit"):
        for fs, cols in sets.items():
            if learner == "gbm" and fs == "all":
                continue  # the baseline itself
            name = f"{learner}_{fs}"
            oof, oof_np, coef = fit_oof(cands, queries, popularity, cols, args.l2, learner,
                                        gbm_params=GBM_PARAMS[args.gbm_params], fold_map=folds)
            lifted = above_stage1(stage1, short, oof, oof_np)
            table = table.with_columns(lifted["rank_score"].alias(name), lifted["rank_score_non_np"].alias(f"{name}_non_np"))
            systems.append(name)
            if coef is not None:
                with pl.Config(tbl_rows=40, float_precision=3):
                    print(f"{name}: coefficients per standard deviation (full-data fit)")
                    print(coef.head(30))
    pop = pl.scan_parquet(args.pool).filter(pl.col("is_true")).select("qid", "ik14", "pc_literature", "pc_patents", "pc_synonyms").collect(engine="streaming")
    table = table.join(pop, on=["qid", "ik14"], how="left")
    for s in ("rank_score", *systems):
        print(f"{s}: headline (midrank tie RR) by obscurity " + " ".join(f"{a:g}: {h:.4f}" for a, h in headlines(table, queries, s).items()))
    with pl.Config(tbl_cols=-1, tbl_width_chars=200):
        print("headline (midrank tie RR) paired against the LightGBM stage 2 (rank_score):")
        print(bootstrap(table, queries, ["rank_score", *systems]))


if __name__ == "__main__":
    main()
