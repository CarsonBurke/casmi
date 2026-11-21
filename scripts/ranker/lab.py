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
    python scripts/ranker/lab.py read ARM [ARM...] [--ref ARM@ROUNDS]   # per stratum, paired, family bootstrap
    python scripts/ranker/lab.py curve ARM [ARM...]  # per stratum at every ladder round

Reads (common.md, "No board proxy"): never a mixed number. Each population is read on its own: np, pub and e180, each
split by the truth's NP-database membership (COCONUT/LOTUS), and per class within them. Best-of-spellings (a key at its
best drawing, the scorer's read) is primary. The one-representative read (the truth at one canonical drawing: in
PubChem, then most CIDs, then listed order, as bench's np_gap `canonical_rr`) is the bound beside it.

Rows: W1's stage-2 shortlist on bench v3 dev (1,371,319 rows, 2,749 queries; e180 scored, never trained on).
Out of fold everywhere: each query is scored by the booster of the fold that held it out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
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
    features: str = "all"  # "all", "anagate", or a key of DROPS (`feature_view`)
    components: tuple = ()  # registered component scores added as features (`component`; arm name "BASE:NAME:...")


ANALOG_PREFIX = "anb_"  # the 25 spectral-analog features (anb_s1 and anb_{max,wmean,t1,tmax5} with their contexts)
# Guided generation's traces: dev's guided candidates are seeded by ranked_v3_frag_hn_nosid, whose folds are by query
# (congeners across folds), so the route counts and seed similarity partly encode dev's stage-1 accuracy (lead).
GUIDED_CORE = ("guided_routes", "n_routes", "guided_sim")
GUIDED_ALL = (*GUIDED_CORE, "guided", "guided_kind", "log_guided_seed_literature")
DROPS = {"noana": lambda n: n.startswith(ANALOG_PREFIX), "noguide": lambda n: n in GUIDED_CORE,
         "noguide6": lambda n: n in GUIDED_ALL}


def feature_view(x: np.ndarray, names: list[str], view: str) -> tuple[np.ndarray, list[str]]:
    """The arm's feature matrix from S2o-nbL's: "all" as is; a DROPS key without those features; "anagate" with each
    analog feature split by the candidate's own NP-database membership (in_coconut or in_lotus, as the row holds it:
    cleared copies read non-member) into `<f>@np` and `<f>@non`, the other side missing (NaN), so a split on either
    reads the analog evidence of one membership only (kaggle's stratified ablation: analogs help non-member truths and
    hurt member truths, an interaction the trees don't find from the flags)."""
    if view == "all":
        return x, names
    if view in DROPS:
        keep = [i for i, n in enumerate(names) if not DROPS[view](n)]
        return x[:, keep], [names[i] for i in keep]
    assert view == "anagate", view
    ana = [i for i, n in enumerate(names) if n.startswith(ANALOG_PREFIX)]
    rest = [i for i in range(len(names)) if i not in set(ana)]
    base, base_names = x[:, rest], [names[i] for i in rest]
    member = (x[:, names.index("in_coconut")] > 0) | (x[:, names.index("in_lotus")] > 0)
    a = x[:, ana]
    gated = np.concatenate([np.where(member[:, None], a, np.nan), np.where(member[:, None], np.nan, a)], axis=1)
    return (np.concatenate([base, gated.astype(x.dtype)], axis=1),
            base_names + [names[i] + "@np" for i in ana] + [names[i] + "@non" for i in ana])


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
# The lead's arm (kaggle's stratified ablation of .510's stage 2): analog features gated by the candidate's
# membership, with dropping them as the control.
ARMS |= {f"m1-{k}": Arm(folds="family", rounds=1500, wscale=SCALE, features=k) for k in ("noana", "anagate")}
# The lead's priority arm: guided-generation features dropped, at the incumbent's scale, on its folds and on family
# folds (against `inc`@600 and `fam`@600); and all six guided traces on family folds.
ARMS |= {"inc-noguide": Arm(features="noguide"), "fam-noguide": Arm(folds="family", features="noguide"),
         "fam-noguide6": Arm(folds="family", features="noguide6"),
         "m1-noguide": Arm(folds="family", rounds=1500, wscale="mean1", features="noguide")}
# Fit-to-fit noise (lead): the same recipe at another seed (LightGBM's seed drives bagging and feature_fraction
# draws; deterministic=True and fixed folds make everything else identical, `inc` reproducing S2o-nbL to 2.4e-7).
ARMS |= {f"inc-s{s}": Arm(params={"seed": s}) for s in (1, 2)}
ARMS |= {f"fam-m1-s{s}": Arm(folds="family", rounds=2000, wscale="mean1", params={"seed": s}) for s in (1, 2)}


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


COMPONENTS = LAB / "components"
CONTEXT = ("", "_gap", "_pct", "_fgap", "_fmax_gap", "_fmean")  # casmi.rank's relativisation of every model score


def component(name: str, path: Path) -> dict:
    """Register a component's per-candidate scores for the release train's integration read (new-lines.md, "Release
    train"). `path` is a parquet keyed like S2o-nbL's rows: qid (u32) and ik14 (the shortlist row's InChIKey-14;
    (qid, ik14) is unique over the shortlist), plus one or more numeric score columns; a row it lacks is missing.
    Scores on bench v3 dev must be strict: out of fold for the query, under the same guards as stage 2 (HELD_EXCLUDE,
    no training on the query's truth or its family). Each score column becomes the six features stage 2 derives for
    its own model scores (`CONTEXT`: raw, gap to the query's best, within-query percentile, gap to the formula's best,
    the formula's best against the query's, the formula's mean), stored over the shortlist rows in row order."""
    rows = pl.read_parquet(LAB / "rows_full.parquet", columns=["qid", "ik14", "formula", "is_true"])
    src = pl.read_parquet(path)
    cols = [c for c, d in src.schema.items() if c not in ("qid", "ik14") and d.is_numeric()]
    if not cols or not {"qid", "ik14"} <= set(src.columns):
        raise ValueError(f"{path}: needs qid, ik14 and at least one numeric score column")
    src = src.select(pl.col("qid").cast(pl.UInt32), pl.col("ik14").cast(pl.String), *cols)
    if src.select(pl.struct("qid", "ik14").is_duplicated().any()).item():
        raise ValueError(f"{path}: (qid, ik14) must be unique")
    t = rows.join(src, on=["qid", "ik14"], how="left", maintain_order="left")
    t = t.with_columns(pl.col(c).cast(pl.Float64).fill_nan(None) for c in cols)
    exprs, names = [], []
    for c in cols:
        x = pl.col(c)
        context = (x, x - x.max().over("qid"), x.rank("average").over("qid") / pl.len().over("qid"),
                   x - x.max().over("qid", "formula"), x.max().over("qid", "formula") - x.max().over("qid"),
                   x.mean().over("qid", "formula"))
        for suffix, e in zip(CONTEXT, context, strict=True):
            exprs.append(e.cast(pl.Float32).alias(f"{name}.{c}{suffix}"))
            names.append(f"{name}.{c}{suffix}")
    X = t.select(exprs).to_numpy().astype(np.float32)  # nulls -> NaN
    COMPONENTS.mkdir(parents=True, exist_ok=True)
    np.save(COMPONENTS / f"{name}.npy", X)
    q = pl.read_parquet(LAB / "queries.parquet", columns=["qid", "pool"])
    cov = (t.join(q, on="qid").group_by("pool")
           .agg(rows=pl.col(cols[0]).is_not_null().mean(), truths=pl.col(cols[0]).filter("is_true").is_not_null().mean())
           .sort("pool"))
    rec = {"name": name, "path": str(Path(path).resolve()), "columns": cols, "names": names,
           "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
           "coverage": {r["pool"]: {"rows": r["rows"], "truths": r["truths"]} for r in cov.iter_rows(named=True)}}
    (COMPONENTS / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def arm_of(name: str) -> Arm:
    """A defined arm, or "BASE:COMP[:COMP...]": the arm BASE with the registered components added as features."""
    base, *comps = name.split(":")
    arm = ARMS[base]
    for c in comps:
        if not (COMPONENTS / f"{c}.npy").exists():
            raise FileNotFoundError(f"component {c} is not registered (lab.py component {c} PATH)")
    return replace(arm, components=arm.components + tuple(comps)) if comps else arm


def with_components(x: np.ndarray, rows: np.ndarray, comps: list[np.ndarray]) -> np.ndarray:
    """`x` with the component features of shortlist rows `rows` appended."""
    return np.concatenate([x, *(c[rows] for c in comps)], axis=1) if comps else x


def fit(name: str) -> None:
    import lightgbm as lgb

    arm = arm_of(name)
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
        # component features per shortlist row; a cleared copy carries its source row's (spectral, not NP) scores
        comps = [np.load(COMPONENTS / f"{c}.npy", mmap_mode="r") for c in arm.components]
        comp_names = [n for c in arm.components for n in json.loads((COMPONENTS / f"{c}.json").read_text())["names"]]

        params = {**rank.PARAMS, "seed": 0, **arm.params, "num_threads": max(1, THREADS // FOLDS)}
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
            x, view_names = feature_view(x, names, arm.features)
            x = with_components(x, np.concatenate([full_row[tr], full_row[aug_index[ag]]]), comps)
            ds = rank._dataset(x, view_names + comp_names, label, qids, weight, params)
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
            x = with_components(feature_view(np.asarray(X_full[sl]), names, arm.features)[0],
                                np.arange(sl.start, sl.stop), comps)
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
           "components": {c: json.loads((COMPONENTS / f"{c}.json").read_text())["sha256"] for c in arm.components},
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


def canonical_truth() -> np.ndarray:
    """Per shortlist row: whether it is its query's canonical true drawing (in PubChem, then most PubChem CIDs, then
    listed order: bench's np_gap `canonical_rr` convention). Other true drawings drop out of the one-representative
    read."""
    rows = pl.read_parquet(LAB / "rows_full.parquet", columns=["qid", "is_true"])
    names = json.loads((LAB / "prep.json").read_text())["names"]
    X = np.load(LAB / "X_full.npy", mmap_mode="r")
    t = rows.with_row_index("row").with_columns(
        pub=pl.Series(np.asarray(X[:, names.index("in_pubchem")])),
        cids=pl.Series(np.asarray(X[:, names.index("log_pc_n_cids")])).fill_nan(None)).filter("is_true")
    first = (t.sort(["qid", "pub", "cids", "row"], descending=[False, True, True, False], nulls_last=True)
             .group_by("qid", maintain_order=True).first()["row"].to_numpy())
    out = np.zeros(rows.height, bool)
    out[first] = True
    return out


def per_query(specs: list[str], fuse: bool = True, scope: str = "all") -> pl.DataFrame:
    """Per query RR for each score: best-of-spellings raw (`s`) and + 2q (`s+2q`), and one-representative + 2q
    (`s+2q~1`); with the query's pool, class, family, truth NP membership and stratum label (`unit`: pool and
    membership). `scope` "known" ranks among known rows only (others unscored; a truth that is not known is a
    miss)."""
    b = R.bench()
    listed, idx = R.shortlist_index(b)
    flags = row_flags()
    keep = np.ones(flags.height, bool) if scope == "all" else flags["known"].to_numpy()
    other_true = flags["is_true"].to_numpy() & ~canonical_truth()
    scores = {}
    for s in specs:
        v = np.where(keep, scores_of(s), np.nan)
        x = R.to_bench(b, v, listed, idx)
        scores[s] = x
        if fuse:
            scores[f"{s}+2q"] = R.fuse_q(b, x)
            # fused with every drawing present (the fusion is within (query, formula)), then read at one drawing
            scores[f"{s}+2q~1"] = np.where(R.to_bench(b, other_true.astype(float), listed, idx) == 1, np.nan,
                                           scores[f"{s}+2q"])
    per = query_rr(b, scores, "all")
    q = pl.read_parquet(LAB / "queries.parquet").select("qid", "pool", "cls", "family", "trainable")
    member = flags.filter("is_true").group_by("qid").agg(truth_member=pl.col("member").any())
    q = q.join(member, on="qid", how="left", maintain_order="left").with_columns(
        pl.col("truth_member").fill_null(False))
    q = q.with_columns(unit=pl.col("pool") + pl.when("truth_member").then(pl.lit("·member")).otherwise(pl.lit("·non")))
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


def units(per: pl.DataFrame) -> dict[str, np.ndarray]:
    """The read's populations (query masks): each pool x truth NP membership, then each pool x class within it.
    Never pooled across them (common.md, "No board proxy")."""
    out = {}
    for u in ("np·member", "np·non", "pub·member", "pub·non", "e180·non"):
        out[u] = (per["unit"] == u).to_numpy()
    for p in ("np", "pub", "e180"):
        for c in ("C1", "C2", "C3"):
            out[f"{p}/{c}"] = ((per["pool"] == p) & (per["cls"] == c)).to_numpy()
    return {k: m for k, m in out.items() if m.any()}


def read(specs: list[str], ref: str, draws: int = 2000, scope: str = "all") -> dict:
    """Each spec against `ref`, per population: mean RR and the paired delta with its 95% family-bootstrap interval,
    for raw, + 2q and the one-representative + 2q read."""
    allspecs = list(dict.fromkeys([ref, *specs]))
    per = per_query(allspecs, scope=scope)
    fam = per["family"].to_numpy()
    res: dict = {"ref": ref, "scope": scope, "units": {}}
    for u, m in units(per).items():
        row: dict = {"n": int(m.sum()), "rr": {}}
        for suffix in ("", "+2q", "+2q~1"):
            r = ref + suffix
            cols = [s + suffix for s in allspecs]
            row["rr"] |= {c: float(per[c].to_numpy()[m].mean()) for c in cols}
            others = [c for c in cols if c != r]
            if not others:
                continue
            delta = per.select(others).to_numpy()[m] - per[r].to_numpy()[m][:, None]
            boot = cluster_boot(delta, np.zeros(m.sum(), np.int8), fam[m], {0: 1.0}, draws)
            row[f"vs {r}"] = {o: [float(delta[:, j].mean()), *np.quantile(boot[:, j], (0.025, 0.975)).tolist()]
                              for j, o in enumerate(others)}
        res["units"][u] = row
    return res


def show(res: dict) -> None:
    for u, row in res["units"].items():
        print(f"== {u} (n={row['n']})")
        for k, v in row["rr"].items():
            suffix = "+2q~1" if k.endswith("~1") else "+2q" if k.endswith("+2q") else ""
            d = row.get(f"vs {res['ref']}{suffix}", {}).get(k)
            ds = "" if d is None else f"  {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]"
            print(f"   {k:30s} {v:.4f}{ds}")


def curve(arms: list[str], scope: str = "all", read_as: str = "+2q") -> pl.DataFrame:
    """RR (`read_as`: "+2q" best-of, "+2q~1" one-representative, "" raw) at every ladder round of each arm, per
    population."""
    specs = []
    for a in arms:
        ladder = json.loads((LAB / "arms" / a / "fit.json").read_text())["ladder"]
        specs += [f"{a}@{k}" for k in ladder]
    per = per_query(specs, scope=scope)
    us = units(per)
    out = []
    for sp in specs:
        a, _, k = sp.partition("@")
        v = per[sp + read_as].to_numpy()
        out.append({"arm": a, "rounds": int(k)} | {u: float(v[m].mean()) for u, m in us.items()})
    return pl.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("prep", "fit", "read", "curve", "component"))
    ap.add_argument("arms", nargs="*")
    ap.add_argument("--ref", default="S2o-nbL")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--scope", default="all", choices=("all", "known"))
    ap.add_argument("--read-as", default="+2q", choices=("+2q", "+2q~1", ""), help="curve: which read")
    args = ap.parse_args()
    if args.stage == "prep":
        prep()
    elif args.stage == "component":  # lab.py component NAME PATH
        name, path = args.arms
        print(json.dumps({k: v for k, v in component(name, Path(path)).items() if k != "names"}, indent=1))
    elif args.stage == "fit":
        for a in args.arms:
            fit(a)
    elif args.stage == "curve":
        c = curve(args.arms, args.scope, args.read_as)
        with pl.Config(tbl_rows=200, tbl_cols=30, tbl_width_chars=300, float_precision=4):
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
