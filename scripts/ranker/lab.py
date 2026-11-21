"""Ranker lab: how the stage-2 ranker is trained and selected (ranker line, docs/briefs/2026-11-21/new-lines.md).

The incumbent is omni-full's guarded S2o-nbL (`scripts/omni/readout.py` on branch omni-full: stage 2's inputs with
omni's channels and the own-structure-withheld analogue read, LightGBM LambdaRank, 600 rounds, formula folds, strict
HELD_EXCLUDE). This lab refits it under other training procedures, all else fixed:

  weights    the per-query training weights (`casmi.eval.report.query_weights`, OBSCURITY 1), tempered w^alpha or capped
             at a multiple of the class mean, each class's total kept;
  rounds     every arm stores its out-of-fold score at a ladder of boosting rounds, so one fit reads them all;
  params     leaves, minimum leaf size, learning rate;
  objective  LightGBM's lambdarank (every drawing of the truth labelled positive), or a custom objective over metric
             keys (`objectives.py`): the key's score is its best drawing's, as the issued list and the scorer read it;
  copies     the NP-cleared training copies (`casmi.rank.as_non_np`): kept at share f, or dropped;
  folds      the truth formula's crc32 (the incumbent's), or chemical families: connected components of truths joined
             by formula or by Morgan Tanimoto >= .7 (series guard v2's threshold), so congener series stay on one side.

Stages (CPU; agents.slice, at most 8 threads):
    python scripts/ranker/lab.py prep              # feature matrices, query table, families; once
    python scripts/ranker/lab.py fit ARM [ARM...]  # boosters and OOF scores per round on the ladder
    python scripts/ranker/lab.py read ARM [ARM...] [--ref ARM@ROUNDS]   # per cell, paired, family bootstrap

Rows: W1's stage-2 shortlist on bench v3 dev (1,371,319 rows, 2,749 queries; e180 scored, never trained on).
Out of fold everywhere: each query is scored by the booster of the fold that held it out.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "6")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CASMI = Path("/home/marvin/Documents/repositories/casmi")
OMNI_FULL = CASMI / ".worktrees/omni-full"
sys.path.insert(0, str(OMNI_FULL / "scripts/omni"))
import readout as R  # noqa: E402  (inserts omni-full's src: casmi.rank with the anb_* names)

from casmi import rank, usage  # noqa: E402
from casmi.bench.__main__ import query_rr  # noqa: E402
from casmi.data.splits import CLASS_MIX  # noqa: E402
from casmi.eval.report import query_weights  # noqa: E402
from casmi.queries import read_queries  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import objectives  # noqa: E402

DATA = CASMI / "data"
LAB = DATA / "tmp/ranker_20261121"
NET = "omni-kin2"
INCUMBENT = R.OUT / NET / "S2o-nbL"  # guarded S2o-nbL (held_rows dropped), its boosters and OOF scores
FOLDS = 5
LADDER = (50, 100, 150, 200, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000)
THREADS = 8  # the line's cap; folds train concurrently on a share each
# The board budget's class shares (C1 .22, C2 .55, absent .19 read as C3), renormalised; np and pub equal within class.
BOARD_MIX = {c: v / 0.96 for c, v in {"C1": 0.22, "C2": 0.55, "C3": 0.19}.items()}


def sha(path: Path) -> str:
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------------------------------------------- prep


def families(queries: pl.DataFrame, threshold: float = 0.7) -> np.ndarray:
    """Per query (in order): its family, a connected component of truths joined by the same truth formula or Morgan
    (r2, 2048) Tanimoto >= `threshold`; a query without a parseable truth is its own family."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    smiles = queries["smiles"].to_list()
    fps = [None if s is None or (m := Chem.MolFromSmiles(s)) is None else gen.GetFingerprint(m) for s in smiles]
    ok = [i for i, f in enumerate(fps) if f is not None]
    rows, cols = [], []
    for a, i in enumerate(ok):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], [fps[j] for j in ok[a + 1:]]))
        for b in np.flatnonzero(sims >= threshold):
            rows.append(i)
            cols.append(ok[a + 1 + b])
    formula = queries["formula"].fill_null("").to_numpy()
    for f in np.unique(formula[formula != ""]):
        idx = np.flatnonzero(formula == f)
        rows += [idx[0]] * (len(idx) - 1)
        cols += idx[1:].tolist()
    n = queries.height
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def family_folds(fam: np.ndarray, trained: np.ndarray) -> np.ndarray:
    """Families to folds, largest first, each to the fold with the fewest trained queries so far (ties: fewest
    queries); deterministic."""
    ids, inv = np.unique(fam, return_inverse=True)
    size_t = np.bincount(inv, trained.astype(float))
    size = np.bincount(inv)
    order = np.lexsort((ids, -size, -size_t))
    load_t, load = np.zeros(FOLDS), np.zeros(FOLDS)
    fold_of = np.zeros(len(ids), int)
    for c in order:
        f = int(np.lexsort((load, load_t))[0])
        fold_of[c] = f
        load_t[f] += size_t[c]
        load[f] += size[c]
    return fold_of[inv]


def prep() -> None:
    """Feature matrices (scoring rows: every shortlist row; training rows: the held-row-filtered list, whose
    query-relative features `fit_boosters` computes without the held rows; cleared copies of the member-truth training
    queries), the query table and the families."""
    LAB.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    import lightgbm as lgb

    names = lgb.Booster(model_file=str(INCUMBENT) + "_fold0.txt").feature_name()
    cands = R.candidates(NET)
    b = R.bench()
    held = R.held_rows(b, cands)
    queries = read_queries(DATA / "splits/queries.parquet")
    # (bench queries are in qid order, as the shortlist is)
    assert (b.queries["qid"].to_numpy() == np.arange(b.queries.height)).all()

    def write(path: Path, table: pl.DataFrame, select: np.ndarray | None = None) -> int:
        n = int(len(table) if select is None else select.sum())
        x = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n, len(names)))
        k = 0
        for _, _, m in rank.feature_blocks(table, names, select):
            x[k:k + len(m)] = m
            k += len(m)
        assert k == n
        x.flush()
        return n

    write(LAB / "X_full.npy", cands)
    train = cands.filter(~pl.Series(held))
    write(LAB / "X_train.npy", train)
    # Cleared copies: the training table's member-truth queries with their truths' NP annotations cleared.
    member = np.isin(train["qid"].to_numpy(), rank.member_truth_queries(train))
    cleared = [n for n in rank.np_features(train) if n in names]
    xa = np.lib.format.open_memmap(LAB / "X_aug.npy", mode="w+", dtype=np.float32, shape=(int(member.sum()), len(names)))
    k = 0
    for rows, block, m in rank.feature_blocks(train, names, member):
        rank.clear_np(block, m, np.ones(len(rows), bool), names, cleared)
        xa[k:k + len(m)] = m
        k += len(m)
    assert k == member.sum()
    xa.flush()

    full_rows = np.flatnonzero(~held)
    mkey = np.empty(cands.height, dtype="S14")
    listed, idx = R.shortlist_index(b)
    mkey[idx] = b.rows["key"][listed]
    rows = pl.DataFrame({"qid": cands["qid"], "is_true": cands["is_true"], "ik14": cands["ik14"],
                         "mkey": mkey, "formula": cands["formula"], "held": held})
    rows.write_parquet(LAB / "rows_full.parquet")
    pl.DataFrame({"full_row": full_rows, "aug": member}).write_parquet(LAB / "rows_train.parquet")

    q = b.queries.select("qid", "pool", "cls", "stratum", "truth_formula", "truth_key").join(
        queries.select("qid", "smiles", "nn_lib"), on="qid", how="left")
    q = q.with_columns(trainable=pl.Series(R.trainable(b)),
                       has_pos=pl.Series(np.bincount(cands["qid"].to_numpy(), cands["is_true"].to_numpy(),
                                                     q.height) > 0),
                       member=pl.col("qid").is_in(rank.member_truth_queries(cands).tolist()),
                       fold_formula=R.fold_map(b)["fold"])
    fam = families(q.with_columns(formula=pl.col("truth_formula")))
    trained = (q["trainable"] & q["has_pos"] & q["pool"].is_in(["np", "pub"])).to_numpy()
    q = q.with_columns(family=pl.Series(fam), fold_family=pl.Series(family_folds(fam, trained)))
    q.write_parquet(LAB / "queries.parquet")
    sizes = np.bincount(fam)
    rec = {"names": names, "rows_full": cands.height, "rows_train": int(len(full_rows)), "rows_aug": int(member.sum()),
           "held_rows": int(held.sum()), "families": int(len(sizes)), "largest_family": int(sizes.max()),
           "family_sizes_top10": np.sort(sizes)[::-1][:10].tolist(),
           "trained_per_family_fold": np.bincount(q["fold_family"].to_numpy()[trained], minlength=FOLDS).tolist(),
           "trained_per_formula_fold": np.bincount(q["fold_formula"].to_numpy()[trained], minlength=FOLDS).tolist(),
           "omni_full_sha": sha(OMNI_FULL), "wall_s": time.time() - t0}
    (LAB / "prep.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "names"}), flush=True)


# ---------------------------------------------------------------------------------------------------- arms


@dataclass(frozen=True)
class Arm:
    """A training procedure; the defaults are the incumbent's (guarded S2o-nbL)."""
    folds: str = "formula"  # "formula" | "family"
    alpha: float = 1.0  # query weights w^alpha (renormalised within class)
    cap: float | None = None  # cap a query's weight at `cap` x its class's mean, after alpha
    rounds: int = 600
    params: dict = field(default_factory=dict)  # beyond casmi.rank.PARAMS
    objective: str = "lambdarank"  # "lambdarank" (LightGBM's) | a key-level objective in objectives.OBJECTIVES
    non_np_share: float = 0.22
    # The weights' overall scale: "sum1" (the incumbent's: they sum to 1, so a leaf's Hessian sum is far below
    # lambda_l2 = 1 and every leaf value is shrunk toward a plain gradient step) or "mean1" (mean 1 per trained query).
    wscale: str = "sum1"
    per_row: bool = False  # custom objectives: every row its own key (key_ndcg is then LightGBM's lambdarank)
    pools: dict = field(default_factory=lambda: {"np": 1.0, "pub": 1.0})
    class_mix: dict = field(default_factory=lambda: dict(CLASS_MIX))


ARMS: dict[str, Arm] = {
    "inc": Arm(),  # parity: must reproduce the guarded S2o-nbL OOF scores at 600 rounds
    "inc-long": Arm(rounds=2000),  # the round ladder on the incumbent's recipe (formula folds)
    "fam": Arm(folds="family", rounds=2000),  # the same, family folds
    "fam-m1": Arm(folds="family", rounds=2000, wscale="mean1"),  # weights at mean 1: leaves near Newton steps
}
# Scaling every weight by c is exactly lambda_l2 / c (leaf = -G / (H + lambda)), so the incumbent's sum-1 weights are
# mean-1 weights at lambda_l2 ~ 1,500 (and min_sum_hessian ~ 1.5). The second tier runs at the scale that won fam vs
# fam-m1 on the registered read (mean1), 1,500 rounds (fam-m1 peaks by 1,000-1,500); the lambda arms fill in between.
SCALE = "mean1"
ARMS |= {
    "m1-l2_10": Arm(folds="family", rounds=1500, wscale="mean1", params={"lambda_l2": 10.0}),
    "m1-l2_100": Arm(folds="family", rounds=2000, wscale="mean1", params={"lambda_l2": 100.0}),
    "m1-e180": Arm(folds="family", rounds=1500, wscale="mean1", pools={"np": 1.0, "pub": 1.0, "e180": 1.0}),
}
TIER2 = {
    "a0": dict(alpha=0.0), "a.5": dict(alpha=0.5), "cap4": dict(cap=4.0),
    "l15": dict(params={"num_leaves": 15}), "l63": dict(params={"num_leaves": 63}),
    "m200": dict(params={"min_data_in_leaf": 200}),
    "kndcg-rows": dict(objective="key_ndcg", per_row=True), "kndcg": dict(objective="key_ndcg"),
    "kmrr": dict(objective="key_mrr"), "soft": dict(objective="key_softmax"),
    "nocopy": dict(non_np_share=0.0),
}
ARMS |= {f"m1-{k}": Arm(folds="family", rounds=1500, wscale=SCALE, **v) for k, v in TIER2.items()}


def arm_weights(q: pl.DataFrame, arm: Arm) -> dict[int, float]:
    """(qid -> training weight) for the arm's training queries with a truth: query_weights with its importance factor
    (the (coverage, popularity) cell ratio, w / w at obscurity 0) tempered to the power alpha and capped at `cap` times
    its class mean; the pool balance (w at obscurity 0) is left alone, and each class keeps its class_mix total."""
    queries = read_queries(DATA / "splits/queries.parquet").filter(
        pl.col("qid").is_in(q.filter("trainable")["qid"].implode()))
    pop = pl.read_parquet(R.S2 / "popularity.parquet")
    w = query_weights(queries, pop, pools=arm.pools, class_mix=arm.class_mix)
    w = w.join(q.select("qid", "cls", "has_pos"), on="qid").filter("has_pos")
    if arm.alpha != 1.0 or arm.cap is not None:
        base = query_weights(queries, pop, obscurity=0.0, pools=arm.pools, class_mix=arm.class_mix)
        w = w.join(base.rename({"w": "b"}), on="qid").with_columns(total=pl.col("w").sum().over("cls"),
                                                                   iw=(pl.col("w") / pl.col("b")) ** arm.alpha)
        if arm.cap is not None:
            w = w.with_columns(iw=pl.min_horizontal("iw", arm.cap * pl.col("iw").mean().over("cls")))
        w = w.with_columns(t=pl.col("b") * pl.col("iw"))
        w = w.with_columns(w=pl.col("t") / pl.col("t").sum().over("cls") * pl.col("total"))
    return dict(w.select("qid", "w").iter_rows())


def fit(name: str) -> None:
    import lightgbm as lgb

    arm = ARMS[name]
    out = LAB / "arms" / name
    if (out / "oof.npy").exists():
        print(f"{name}: done", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with usage.Scope(whole=True) as scope:
        q = pl.read_parquet(LAB / "queries.parquet")
        rows_full = pl.read_parquet(LAB / "rows_full.parquet")
        rt = pl.read_parquet(LAB / "rows_train.parquet")
        names = json.loads((LAB / "prep.json").read_text())["names"]
        fold_q = q[f"fold_{arm.folds}"].to_numpy()
        w = arm_weights(q, arm)
        weight_q = np.zeros(q.height)
        weight_q[list(w)] = list(w.values())
        trained_q = weight_q > 0
        if arm.wscale == "mean1":
            weight_q *= trained_q.sum() / weight_q.sum()
        copied_q = q["member"].to_numpy() & trained_q & (arm.non_np_share > 0)
        weight_copy_q = arm.non_np_share * weight_q
        weight_orig_q = np.where(copied_q, (1 - arm.non_np_share) * weight_q, weight_q)

        full_row = rt["full_row"].to_numpy()
        qid_t = rows_full["qid"].to_numpy()[full_row].astype(np.int64)
        label_t = rows_full["is_true"].to_numpy()[full_row].astype(np.int32)
        key_t = rows_full["mkey"].to_numpy()[full_row]
        aug_t = rt["aug"].to_numpy()
        keep_t = trained_q[qid_t]
        aug_keep = keep_t[aug_t] & copied_q[qid_t[aug_t]]
        X_train = np.load(LAB / "X_train.npy", mmap_mode="r")
        X_aug = np.load(LAB / "X_aug.npy", mmap_mode="r")
        aug_index = np.flatnonzero(aug_t)  # training-table rows of the copies, in order

        params = {**rank.PARAMS, **arm.params, "seed": 0, "num_threads": max(1, THREADS // FOLDS)}
        custom = arm.objective != "lambdarank"
        if custom:
            params = {k: v for k, v in params.items() if k not in ("metric", "eval_at", "lambdarank_truncation_level")}
            params |= {"objective": "none", "metric": "None"}
            # A fold computing its gradients holds the GIL (numba nopython code without nogil), so at most one
            # objective runs at a time, while the other folds grow trees on one thread each: THREADS in all.
            import numba
            numba.set_num_threads(THREADS - FOLDS + 1)

        def dataset(f: int):
            tr = np.flatnonzero(keep_t & (fold_q[qid_t] != f))
            ag = np.flatnonzero(aug_keep & (fold_q[qid_t[aug_index]] != f))
            x = np.concatenate([X_train[tr], X_aug[ag]])
            qids = np.concatenate([qid_t[tr], qid_t[aug_index[ag]] + rank.NON_NP_QID])
            label = np.concatenate([label_t[tr], label_t[aug_index[ag]]])
            weight = np.concatenate([weight_orig_q[qid_t[tr]], weight_copy_q[qid_t[aug_index[ag]]]])
            keys = np.concatenate([key_t[tr], key_t[aug_index[ag]]])
            assert (np.diff(qids) >= 0).all()
            ds = rank._dataset(x, names, label, qids, weight, params)
            meta = objectives.ListMeta.build(qids, label, keys, weight, arm.per_row) if custom else None
            return ds, meta

        built = [dataset(f) for f in range(FOLDS)]  # sequential: one fold's raw rows at a time
        print(f"{name}: datasets built in {time.time() - t0:.0f}s", flush=True)

        # Boosters are created one at a time: concurrent LGBM_BoosterCreate corrupts the heap (an m1-l2_10 abort in
        # Dataset::GetMultiBinFromSparseFeatures under SerialTreeLearner::Init). Only the boosting rounds run in
        # parallel, one thread each; update() is a ctypes call, which releases the GIL.
        boosters, fobjs = [], []
        for ds, meta in built:
            boosters.append(lgb.Booster(params=params, train_set=ds))
            fobjs.append(objectives.OBJECTIVES[arm.objective](meta) if custom else None)

        def train(f: int):
            for _ in range(arm.rounds):
                boosters[f].update(fobj=fobjs[f])
            boosters[f].save_model(str(out / f"fold{f}.txt"))
            print(f"{name}: fold {f} trained ({time.time() - t0:.0f}s)", flush=True)

        with ThreadPoolExecutor(FOLDS) as pool:
            list(pool.map(train, range(FOLDS)))
        built.clear()

        # OOF scores at every round of the ladder up to arm.rounds, by increments (one full prediction in total).
        ladder = [k for k in LADDER if k <= arm.rounds]
        if arm.rounds not in ladder:
            ladder.append(arm.rounds)
        X_full = np.load(LAB / "X_full.npy", mmap_mode="r")
        qid_f = rows_full["qid"].to_numpy()
        fold_f = fold_q[qid_f]
        oof = np.zeros((len(ladder), len(qid_f)), np.float32)
        acc = np.zeros(len(qid_f))
        for start in range(0, len(qid_f), 1 << 18):
            sl = slice(start, min(start + (1 << 18), len(qid_f)))
            x = np.asarray(X_full[sl])
            for f in range(FOLDS):
                sel = np.flatnonzero(fold_f[sl] == f)
                if not len(sel):
                    continue
                prev, s = 0, np.zeros(len(sel))
                for j, k in enumerate(ladder):
                    s += boosters[f].predict(x[sel], start_iteration=prev, num_iteration=k - prev,
                                             raw_score=True, num_threads=THREADS)
                    oof[j, start + sel] = s
                    prev = k
        del acc
    np.save(out / "oof.npy", oof)
    rec = {"arm": name, "spec": asdict(arm), "ladder": ladder, "trained_queries": int(trained_q.sum()),
           "copies": int(copied_q.sum()), "kish_ess": float(weight_q.sum() ** 2 / (weight_q ** 2).sum()),
           "omni_full_sha": sha(OMNI_FULL), "ranker_sha": sha(REPO), "wall_s": time.time() - t0,
           "usage": scope.report()}
    (out / "fit.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps(rec, default=str), flush=True)


# ---------------------------------------------------------------------------------------------------- reads


def scores_of(spec: str) -> np.ndarray:
    """An OOF score over the shortlist rows: `ARM@ROUNDS` (a lab arm at a ladder round), or `S2o-nbL` (omni-full's)."""
    if spec == "S2o-nbL":
        return np.load(str(INCUMBENT) + ".npy")
    if spec == "prior":  # the PubChem popularity prior alone (the board's prior-only probe read .119)
        from casmi.eval.report import prior_score
        return pl.read_parquet(R.assemble(NET), columns=["pc_literature", "pc_patents", "pc_synonyms", "pc_n_cids"]
                               ).select(prior_score().cast(pl.Float64).fill_null(-1.0)).to_series().to_numpy()
    name, _, k = spec.partition("@")
    ladder = json.loads((LAB / "arms" / name / "fit.json").read_text())["ladder"]
    oof = np.load(LAB / "arms" / name / "oof.npy", mmap_mode="r")
    return np.asarray(oof[ladder.index(int(k)) if k else -1], dtype=np.float64)


def row_flags() -> pl.DataFrame:
    """Per shortlist row: known (in PubChem, COCONUT, LOTUS or the library: `casmi.rank.KNOWN`) and NP member."""
    c = pl.read_parquet(R.assemble(NET), columns=["qid", "is_true", *rank.KNOWN])
    return c.select("qid", "is_true", known=pl.any_horizontal(pl.col(k).fill_null(False) for k in rank.KNOWN),
                    member=(pl.col("in_coconut") | pl.col("in_lotus")).fill_null(False))


def per_query(specs: list[str], fuse: bool = True, scope: str = "all") -> pl.DataFrame:
    """Per query RR (as issued: one slot per metric key, the best drawing) for each score, raw and + 2q. `scope`
    "known" ranks among known rows only (others unscored; a truth that is not known is a miss)."""
    b = R.bench()
    listed, idx = R.shortlist_index(b)
    flags = row_flags()
    keep = np.ones(flags.height, bool) if scope == "all" else flags["known"].to_numpy()
    scores = {}
    for s in specs:
        x = R.to_bench(b, np.where(keep, scores_of(s), np.nan), listed, idx)
        scores[s] = x
        if fuse:
            scores[f"{s}+2q"] = R.fuse_q(b, x)
    per = query_rr(b, scores, "all")
    q = pl.read_parquet(LAB / "queries.parquet").select("qid", "pool", "cls", "family", "trainable")
    member = flags.filter("is_true").group_by("qid").agg(truth_member=pl.col("member").any())
    # Obscurity weights (query_weights at OBSCURITY 1, the training weights' importance part), mean 1 within each
    # pool x class; e180 1. At these weights the popularity prior alone predicts the board's prior-only probe (.1195,
    # kaggle ABLATIONS "C2 obscurity calibration"), so they are the read calibrated to the board's prior strength.
    allq = read_queries(DATA / "splits/queries.parquet")
    w = query_weights(allq, pl.read_parquet(R.S2 / "popularity.parquet"), pools={"np": 1.0, "pub": 1.0})
    q = q.join(w, on="qid", how="left", maintain_order="left").with_columns(
        w_obs=(pl.col("w") / pl.col("w").mean().over("pool", "cls")).fill_null(1.0)).drop("w")
    q = q.join(member, on="qid", how="left", maintain_order="left").with_columns(pl.col("truth_member").fill_null(False))
    return pl.concat([per, q.drop("qid")], how="horizontal")


def cluster_boot(delta: np.ndarray, cell: np.ndarray, fam: np.ndarray, weights: dict[str, float], draws: int = 2000,
                 seed: int = 0, qw: np.ndarray | None = None) -> np.ndarray:
    """(draws, k) bootstrap of the cell-weighted mean of `delta` (queries x k): families resampled once per draw
    across all cells (queries of a family are not independent, and a family can span cells), each cell's mean the
    ratio of its resampled sums."""
    rng = np.random.default_rng(seed)
    uf, inv = np.unique(fam, return_inverse=True)
    wq = np.ones(len(delta)) if qw is None else qw
    cells = list(weights)
    sums = np.zeros((len(cells), len(uf), delta.shape[1]))
    cnt = np.zeros((len(cells), len(uf)))
    for i, c in enumerate(cells):
        m = cell == c
        np.add.at(sums[i], inv[m], delta[m] * wq[m, None])
        cnt[i] = np.bincount(inv[m], wq[m], len(uf))
    out = np.zeros((draws, delta.shape[1]))
    for start in range(0, draws, 256):
        n = min(256, draws - start)
        k = np.zeros((n, len(uf)))
        np.add.at(k, (np.repeat(np.arange(n), len(uf)), rng.integers(len(uf), size=n * len(uf))), 1.0)
        for i, c in enumerate(cells):
            out[start:start + n] += weights[c] * (k @ sums[i]) / (k @ cnt[i])[:, None]
    return out


def cell_mean(x: np.ndarray, cell: np.ndarray, weights: dict[str, float], qw: np.ndarray | None) -> float:
    """The cell-weighted mean of per-query `x`, each cell's mean weighted by `qw` (None: plain)."""
    w = np.ones(len(x)) if qw is None else qw
    return float(sum(wc * np.average(x[cell == c], weights=w[cell == c]) for c, wc in weights.items()))


def mixes() -> dict[str, dict[str, float]]:
    """Cell weights per read; a name ending in "w" reads each cell under the obscurity weights (`per_query`)."""
    board = {f"{p}/{c}": w / 2 for c, w in BOARD_MIX.items() for p in ("np", "pub")}
    cells = {f"{p}/{c}": 1.0 for p in ("np", "pub", "e180") for c in ("C1", "C2", "C3")}
    # The board posterior's e180-like share (.14 [.08, .23], kaggle 8bfad7a) on e180's classes (no C1 there)
    e180 = {"e180/C2": 0.55 / 0.74, "e180/C3": 0.19 / 0.74}
    board14 = {k: 0.86 * v for k, v in board.items()} | {k: 0.14 * v for k, v in e180.items()}
    out = {"board": board, "board14": board14, "boardw": board, "board14w": board14}
    out |= {c: {c: 1.0} for c in cells}
    return out


def read(specs: list[str], ref: str, draws: int = 2000, scope: str = "all") -> dict:
    allspecs = list(dict.fromkeys([ref, *specs]))
    per = per_query(allspecs, scope=scope)
    # (Non-member truths on dev are e180's: np/pub C1/C2 truths are COCONUT/LOTUS members but 13 of 1,068.)
    cell = per["stratum"].to_numpy()
    fam = per["family"].to_numpy()
    res: dict = {"ref": ref, "scope": scope, "mixes": {}}
    cols = [c for c in per.columns if c.split("+")[0] in allspecs and not c.endswith("_truth_scored")]
    for mix, weights in mixes().items():
        weights = {c: w for c, w in weights.items() if (cell == c).any()}
        if not weights:
            continue
        qw = per["w_obs"].to_numpy() if mix.endswith("w") else None
        val = {c: cell_mean(per[c].to_numpy(), cell, weights, qw) for c in cols}
        row = {"rr": val}
        for suffix in ("", "+2q"):
            r = ref + suffix
            others = [c for c in cols if c.endswith("+2q") == bool(suffix) and c != r]
            if not others:
                continue
            delta = per.select(others).to_numpy() - per[r].to_numpy()[:, None]
            boot = cluster_boot(delta, cell, fam, weights, draws, qw=qw)
            row[f"vs {r}"] = {o: [val[o] - val[r], *np.quantile(boot[:, j], (0.025, 0.975)).tolist()]
                              for j, o in enumerate(others)}
        res["mixes"][mix] = row
    return res


def show(res: dict) -> None:
    for mix, row in res["mixes"].items():
        print(f"== {mix}")
        for k, v in row["rr"].items():
            d = row.get(f"vs {res['ref']}" + ("+2q" if k.endswith("+2q") else ""), {}).get(k)
            ds = "" if d is None else f"  {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]"
            print(f"   {k:28s} {v:.4f}{ds}")


CURVE_CELLS = ("board", "board14", "boardw", "board14w", "np/C1", "np/C2", "np/C3", "pub/C1", "pub/C2", "pub/C3", "e180/C2", "e180/C3")


def curve(arms: list[str], scope: str = "all") -> pl.DataFrame:
    """RR + 2q (and raw on the board mix) at every ladder round of each arm, per cell."""
    specs = []
    for a in arms:
        ladder = json.loads((LAB / "arms" / a / "fit.json").read_text())["ladder"]
        specs += [f"{a}@{k}" for k in ladder]
    per = per_query(specs, scope=scope)
    cell = per["stratum"].to_numpy()
    mx = mixes()
    out = []
    for sp in specs:
        a, _, k = sp.partition("@")
        row = {"arm": a, "rounds": int(k)}
        for c in CURVE_CELLS:
            row[c] = cell_mean(per[sp + "+2q"].to_numpy(), cell, mx[c], per["w_obs"].to_numpy() if c.endswith("w") else None)
        row["board_raw"] = cell_mean(per[sp].to_numpy(), cell, mx["board"], None)
        out.append(row)
    return pl.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("prep", "fit", "read", "curve"))
    ap.add_argument("arms", nargs="*")
    ap.add_argument("--ref", default="S2o-nbL")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--scope", default="all", choices=("all", "known"))
    args = ap.parse_args()
    if args.stage == "prep":
        prep()
    elif args.stage == "fit":
        for a in args.arms:
            fit(a)
    elif args.stage == "curve":
        c = curve(args.arms, args.scope)
        with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=250, float_precision=4):
            print(c)
        if args.out:
            c.write_parquet(args.out)
    else:
        res = read(args.arms, args.ref, scope=args.scope)
        show(res)
        if args.out:
            args.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
