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

Stages (CPU stages through scripts/host/cpujob, at most 8 threads; GPU fits through mlq: scripts/ranker/queue.sh):
    python scripts/ranker/lab.py prep              # feature matrices, query table, families; once
    python scripts/ranker/lab.py variant NAME [--neighbour P] [--extra P [--extra-train P] [--replace]]  # a component's matrices
    python scripts/ranker/lab.py variant NAME --extra P [--parent V]  # additive: its own columns only, on the base or V
    python scripts/ranker/lab.py restack NAME... [--parent V]  # store an existing additive variant as its own columns
    python scripts/ranker/lab.py bin ARM [ARM...]  # a GPU arm's binned sets, on the CPU, outside its lease
    python scripts/ranker/lab.py fit ARM [ARM...]  # boosters and OOF scores per round on the ladder (ARM:VARIANT)
    python scripts/ranker/lab.py read ARM [ARM...] [--ref ARM@ROUNDS]   # per stratum, paired, family bootstrap
    python scripts/ranker/lab.py curve ARM [ARM...]  # per stratum at every ladder round

Reads (common.md, "No board proxy"): never a mixed number. Each population is read on its own: np, pub and e180, each
split by the truth's NP-database membership (COCONUT/LOTUS), and per class within them. Best-of-spellings (a key at its
best drawing, the scorer's read) is primary. The one-representative read (the truth at one canonical drawing: in
PubChem, then most CIDs, then listed order, as bench's np_gap `canonical_rr`) is the bound beside it.

Rows: W1's stage-2 shortlist on bench v3 dev (1,371,319 rows, 2,749 queries; e180 scored; the e- arms train on it, out of fold by family, as release fits do: 6c77cb7).
Out of fold everywhere: each query is scored by the booster of the fold that held it out.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

# Native pools follow cpujob's grant (CASMI_THREADS). The venv's casmi_threads.pth does this too, but an overlay
# environment (`uv run --with WHEEL`, how every lab job runs) does not process it, so without this polars, numba and
# OpenMP would start one thread per core.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS",
             "RAYON_NUM_THREADS"):
    os.environ.setdefault(_var, os.environ.get("CASMI_THREADS", "8"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CASMI = Path("/home/marvin/Documents/repositories/casmi")
OMNI_FULL = CASMI / ".worktrees/omni-full"
sys.path.insert(0, str(OMNI_FULL / "scripts/omni"))
import readout as R  # noqa: E402  (omni-full's readout; casmi itself is this tree's (main ba1c4ac6), recorded as ranker_sha)

from casmi import forest, rank, usage  # noqa: E402
from casmi.bench.__main__ import query_rr  # noqa: E402
from casmi.data.splits import CLASS_MIX  # noqa: E402
from casmi.eval.report import query_weights  # noqa: E402
from casmi.queries import read_queries  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import objectives  # noqa: E402

DATA = CASMI / "data"
LAB = DATA / "tmp/ranker_20261121"
# Per bench query, its richest cleaned spectrum's peak count and peak stratum ("single" <= 1 peak, else "multi"):
# `casmi.bench.Bench.cleaned_peaks` on main, written by npchem's scripts/npchem/peak_strata.py (receipt beside it).
PEAKS = DATA / "tmp/npchem_20261121/peaks/bench_v3_dev.parquet"
NET = "omni-kin2"
INCUMBENT = R.OUT / NET / "S2o-nbL"  # guarded S2o-nbL (held_rows dropped), its boosters and OOF scores
FOLDS = 5
LADDER = (50, 100, 150, 200, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000)
# The largest round count any read decides on: the release rung is 300 (e-m1's curve is flat 300-1000 on boardw and
# fails the pub/C1 guard from 800: docs/experiments/2026-11-21_ranker_the-release-rung-for-e-m1-read.md) and the
# guard's reference is e-inc@600. Boosting is sequential, so a fit's first k trees are the same whatever its total
# rounds: the live recipe stops here (2.5x less boosting than its former 1,500) and reads the same at every rung
# read. The closed curve studies (inc-long, fam, fam-m1, the m1-* tier) keep their long ladders.
READ_MAX = 600
THREADS = int(os.environ.get("CASMI_THREADS", "8"))  # cpujob's grant (casmi_threads.pth sets the native pools from it)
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


def family_folds(fam: np.ndarray, trained: np.ndarray, seed: int = 0, strata: np.ndarray | None = None) -> np.ndarray:
    """Families to folds, largest first, each to the fold with the fewest trained queries so far (ties: fewest
    trained, then fewest queries); families of equal size in the order of their ids (seed 0, the lab's folds) or of
    a random permutation (another seed: a fresh, equally balanced assignment). With `strata` (a label per query, e.g.
    its pool) the fewest is per stratum: a family goes where its strata's trained shares are lowest, each stratum's
    load relative to its total, so every stratum is spread evenly; with one stratum this is the plain assignment."""
    ids, inv = np.unique(fam, return_inverse=True)
    lab_s, s_of = np.unique(np.zeros(len(fam), int) if strata is None else strata, return_inverse=True)
    size_s = np.zeros((len(ids), len(lab_s)))
    np.add.at(size_s, (inv, s_of), trained.astype(float))
    total_s = np.maximum(size_s.sum(0), 1.0)
    size_t = size_s.sum(1)
    size = np.bincount(inv)
    tie = ids if seed == 0 else np.random.default_rng(seed).permutation(len(ids))
    order = np.lexsort((tie, -size, -size_t))
    load_s, load = np.zeros((len(lab_s), FOLDS)), np.zeros(FOLDS)
    fold_of = np.zeros(len(ids), int)
    for c in order:
        share = (size_s[c] / total_s) @ (load_s / total_s[:, None])  # the family's strata's loads, by its mass
        f = int(np.lexsort((load, load_s.sum(0), share))[0])
        fold_of[c] = f
        load_s[:, f] += size_s[c]
        load[f] += size[c]
    return fold_of[inv]


VARIANTS = LAB / "variants"
CONTEXT = ("", "_gap", "_pct", "_fgap", "_fmax_gap", "_fmean")  # casmi.rank's relativisation of every model score
MATRICES = ("X_full", "X_train", "X_aug")
# An additive variant (a component's scores beside an unchanged feature set) stores only its own columns; its layout
# file names the full-matrix tree ("" for the base, else a variant) whose columns precede them. Storage only: prep.json
# (the binned sets' cache key) is the same whichever way a variant is stored.
LAYOUT = "layout.json"


class Stacked:
    """Rows of a parent's feature matrix and a variant's own columns side by side, read as one matrix: only the
    indexed rows are materialised."""

    def __init__(self, parent: np.ndarray, own: np.ndarray):
        assert parent.shape[0] == own.shape[0] and parent.dtype == own.dtype
        self.parent, self.own = parent, own
        self.shape, self.dtype = (parent.shape[0], parent.shape[1] + own.shape[1]), parent.dtype

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, rows) -> np.ndarray:
        return np.hstack([self.parent[rows], self.own[rows]])


def tree(name: str) -> Path:
    """A layout's parent: the base ("") or a variant."""
    return LAB if not name else VARIANTS / name


def prep_sha(src: Path) -> str:
    return hashlib.sha256((src / "prep.json").read_bytes()).hexdigest()


def layout(parent: str) -> str:
    """A stacked variant's layout file: its parent, and the parent's prep record its columns were checked against
    (the binned sets are keyed by the child's prep.json alone, so a re-prepped parent must not pass silently)."""
    return json.dumps({"parent": parent, "parent_prep_sha256": prep_sha(tree(parent))}) + "\n"


def matrix(src: Path, m: str):
    """Feature matrix `m` (MATRICES) of a prepared tree, memory-mapped: whole, or stacked on its layout's parent,
    which must be the one it was built on; either way exactly the tree's named features wide."""
    x = np.load(src / f"{m}.npy", mmap_mode="r")
    if (src / LAYOUT).exists():
        lay = json.loads((src / LAYOUT).read_text())
        parent = tree(lay["parent"])
        if lay["parent_prep_sha256"] != prep_sha(parent):
            raise ValueError(f"{src.name}: its parent {lay['parent'] or 'base'} was re-prepped; re-prep {src.name}")
        x = Stacked(np.load(parent / f"{m}.npy", mmap_mode="r"), x)
    width = len(json.loads((src / "prep.json").read_text())["names"])
    assert x.shape[1] == width, f"{src.name}/{m}: {x.shape[1]} columns for {width} names"
    return x



def context(block: pl.DataFrame, cols: list[str], query_level: frozenset[str] = frozenset()) -> np.ndarray:
    """The six features stage 2 derives for each of its model scores (`casmi.rank.feature_exprs`: raw, gap to the
    query's best, within-query percentile, gap to the formula's best, the formula's best against the query's, the
    formula's mean), for score columns `cols` of `block` (whole queries); missing stays missing. A `query_level`
    column (one value per query) is read raw alone, as stage 2 reads its query scores: its relativisations are
    constant."""
    exprs = []
    for c in cols:
        x = pl.col(c).cast(pl.Float64).fill_nan(None)
        exprs += [x] if c in query_level else [
            x, x - x.max().over("qid"), x.rank("average").over("qid") / pl.len().over("qid"),
            x - x.max().over("qid", "formula"), x.max().over("qid", "formula") - x.max().over("qid"),
            x.mean().over("qid", "formula")]
    return block.select(e.cast(pl.Float32).alias(str(i)) for i, e in enumerate(exprs)).to_numpy(writable=True)


COPY = "@non_np"  # a component column `<c>@non_np`: score c on the cleared copies (`prep`), not a feature of its own


def with_extra(cands: pl.DataFrame, path: Path, name: str,
               columns: list[str] | None = None) -> tuple[pl.DataFrame, list[str]]:
    """`cands` with the score columns of parquet `path` (qid, ik14, numeric scores; (qid, ik14) unique; a row it lacks
    is missing) joined in as `<name>.<column>`: all of them, or `columns` (a component's scores read as separate
    arms). A score that reads NP annotations (as stage 1's does) carries its value with the truths' annotations
    cleared as `<column>@non_np` (`casmi.rank`'s rank_score_non_np); it is joined beside its score, as
    `<name>.<column>@non_np`, and the cleared copies read it in the score's place."""
    src = pl.read_parquet(path)
    cols = [c for c, d in src.schema.items() if c not in ("qid", "ik14") and d.is_numeric() and not c.endswith(COPY)]
    if columns is not None:
        if missing := set(columns) - set(cols):
            raise ValueError(f"{path}: no numeric columns {sorted(missing)}")
        cols = [c for c in cols if c in columns]
    if not cols or not {"qid", "ik14"} <= set(src.columns):
        raise ValueError(f"{path}: needs qid, ik14 and at least one numeric score column")
    copies = [c + COPY for c in cols if c + COPY in src.columns]
    src = src.select(pl.col("qid").cast(pl.UInt32), pl.col("ik14").cast(pl.String),
                     *(pl.col(c).alias(f"{name}.{c}") for c in cols + copies))
    if src.select(pl.struct("qid", "ik14").is_duplicated().any()).item():
        raise ValueError(f"{path}: (qid, ik14) must be unique")
    return cands.join(src, on=["qid", "ik14"], how="left", maintain_order="left"), [f"{name}.{c}" for c in cols]


def replaced_names(path: Path, columns: list[str] | None) -> list[str]:
    """The native columns a replacing component's parquet `path` overwrites (`replaced`)."""
    return [c for c, d in pl.read_parquet_schema(path).items()
            if c not in ("qid", "ik14") and d.is_numeric() and (columns is None or c in columns)]


def replaced(cands: pl.DataFrame, path: Path, columns: list[str] | None, features: list[str]) -> pl.DataFrame:
    """`cands` with its score columns overwritten by parquet `path`'s same-named ones (`with_extra`'s contract; a row
    the component lacks is missing, as a missing native score is): each must be a stage-2 model score, the raw column
    of a feature in `features`, so stage 2 derives its features from it exactly as from the native score."""
    joined, cols = with_extra(cands, path, "_r", columns)
    names = [c.removeprefix("_r.") for c in cols]
    if bad := [n for n in names if n not in features or n not in cands.columns]:
        raise ValueError(f"{path}: {bad} are not stage-2 score columns to replace")
    return joined.with_columns(pl.col(c).cast(cands.schema[n]).alias(n) for c, n in zip(cols, names, strict=True)).drop(cols)


def per_query_constant(table: pl.DataFrame, column: str) -> bool:
    """Whether `column` holds one value (missing included) per query of `table`."""
    return table.group_by("qid").agg(pl.col(column).n_unique()).get_column(column).max() == 1


def prep(variant: str | None = None, neighbour: Path | None = None, extra: Path | None = None,
         extra_train: Path | None = None, columns: list[str] | None = None, replace_native: bool = False) -> None:
    """Feature matrices (scoring rows: every shortlist row; training rows: the held-row-filtered list, whose
    query-relative features `fit_boosters` computes without the held rows; cleared copies of the member-truth training
    queries), and for the base (variant None) the row and query tables and the families.

    A variant (the release train's integration read, new-lines.md "Release train") is the same over other inputs,
    written to VARIANTS/<variant>: `neighbour` a replacement neighbour-analog table (`readout.candidates`); `extra` a
    component's per-candidate scores (`with_extra`; strict on bench v3 dev: out of fold for the query, under stage 2's
    guards), each column adding the six `context` features (a query-level column: its raw value alone), computed per
    table exactly as stage 2's own scores are (over the full list for scoring rows, the held-filtered list for
    training rows); `extra_train` the component's
    training copy, read on the training rows in place of `extra` (as readout's guarded LR: `arm_candidates`); `columns`
    the subset of the component's score columns to add (all by default). With `replace_native` the component's columns
    instead overwrite the native scores of the same names (`replaced`: a retrained or re-conditioned model in place of
    the one stage 2 reads), so the feature set and its names are the base's."""
    if variant is not None and extra is not None and not replace_native:
        if neighbour is not None:
            raise ValueError("an additive variant stacks on a prepared neighbour variant: prep that, then give it as parent")
        prep_columns(variant, extra, extra_train, columns)
        return
    out = LAB if variant is None else VARIANTS / variant
    out.mkdir(parents=True, exist_ok=True)
    (out / LAYOUT).unlink(missing_ok=True)  # full matrices: a stacked layout left by an earlier additive prep is stale
    t0 = time.time()
    import lightgbm as lgb

    names = lgb.Booster(model_file=str(INCUMBENT) + "_fold0.txt").feature_name()
    cands = R.candidates(NET) if neighbour is None else R.candidates(NET, neighbour=neighbour)
    b = R.bench()
    held = R.held_rows(b, cands)
    queries = read_queries(DATA / "splits/queries.parquet")
    # (bench queries are in qid order, as the shortlist is)
    assert (b.queries["qid"].to_numpy() == np.arange(b.queries.height)).all()
    if variant is not None:  # a variant scores the base's rows, in its order
        base = pl.read_parquet(LAB / "rows_full.parquet", columns=["qid", "ik14", "held"])
        assert (cands["qid"] == base["qid"]).all() and (cands["ik14"] == base["ik14"]).all()
        assert (held == base["held"].to_numpy()).all()
    extra_cols: list[str] = []
    train_cands = cands
    if extra is not None and replace_native:
        train_cands = replaced(cands, extra_train or extra, columns, names)
        cands = replaced(cands, extra, columns, names)
    elif extra is not None:
        cands, extra_cols = with_extra(cands, extra, variant, columns)
        train_cands = (cands if extra_train is None
                       else with_extra(cands.drop(c for c in cands.columns if c.startswith(f"{variant}.")),
                                       extra_train, variant, columns)[0])
    # (constant in each table it is read from: the full lists, and the held-filtered lists of the training rows)
    trained = train_cands.filter(~pl.Series(held))
    query_level = frozenset(c for c in extra_cols if per_query_constant(cands, c) and per_query_constant(trained, c))
    del trained
    all_names = names + [f"{c}{s}" for c in extra_cols for s in ([""] if c in query_level else CONTEXT)]

    def blocks(table: pl.DataFrame, select: np.ndarray | None = None, copy: bool = False):
        for rows, block, m in rank.feature_blocks(table, names, select):
            if copy:  # the cleared copies read a score's cleared value where the component gives one
                block = block.with_columns(pl.col(c + COPY).alias(c) for c in extra_cols if c + COPY in block.columns)
            yield rows, block, m, (context(block, extra_cols, query_level) if extra_cols else None)

    def write(path: Path, table: pl.DataFrame) -> int:
        x = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(table.height, len(all_names)))
        k = 0
        for _, _, m, e in blocks(table):
            x[k:k + len(m), :len(names)] = m
            if e is not None:
                x[k:k + len(m), len(names):] = e
            k += len(m)
        assert k == table.height
        x.flush()
        return k

    write(out / "X_full.npy", cands)
    train = train_cands.filter(~pl.Series(held))
    write(out / "X_train.npy", train)
    # Cleared copies: the training table's member-truth queries with their truths' NP annotations cleared (a
    # component's scores are spectral or structural, the same for a member and its copy, and stay as they are; so
    # does a native annotation a component replaces, as np_likeness by RDKit's NP-likeness of the structure).
    member = np.isin(train["qid"].to_numpy(), rank.member_truth_queries(train))
    replaced_cols = replaced_names(extra, columns) if replace_native else []
    cleared = [n for n in rank.np_features(train) if n in names and n not in replaced_cols]
    xa = np.lib.format.open_memmap(out / "X_aug.npy", mode="w+", dtype=np.float32,
                                   shape=(int(member.sum()), len(all_names)))
    k = 0
    for rows, block, m, e in blocks(train, member, copy=True):
        rank.clear_np(block, m, np.ones(len(rows), bool), names, cleared)
        xa[k:k + len(m), :len(names)] = m
        if e is not None:
            xa[k:k + len(m), len(names):] = e
        k += len(m)
    assert k == member.sum()
    xa.flush()

    full_rows = np.flatnonzero(~held)
    if variant is not None:
        assert (pl.read_parquet(LAB / "rows_train.parquet")["aug"].to_numpy() == member).all()
        spec = {"neighbour": neighbour, "extra": extra, "extra_train": extra_train}  # columns: in extra_columns
        cov = {}
        if extra_cols:
            q = pl.read_parquet(LAB / "queries.parquet", columns=["qid", "pool"])
            c = (cands.select("qid", "is_true", extra_cols[0]).join(q, on="qid").group_by("pool")
                 .agg(rows=pl.col(extra_cols[0]).is_not_null().mean(),
                      truths=pl.col(extra_cols[0]).filter("is_true").is_not_null().mean()))
            cov = {r["pool"]: {"rows": r["rows"], "truths": r["truths"]} for r in c.iter_rows(named=True)}
        if replace_native:
            q = pl.read_parquet(LAB / "queries.parquet", columns=["qid", "pool"])
            c = (cands.select("qid", "is_true", replaced_cols[0]).join(q, on="qid").group_by("pool")
                 .agg(rows=pl.col(replaced_cols[0]).is_not_null().mean(),
                      truths=pl.col(replaced_cols[0]).filter("is_true").is_not_null().mean()))
            cov = {r["pool"]: {"rows": r["rows"], "truths": r["truths"]} for r in c.iter_rows(named=True)}
        rec = {"variant": variant, "names": all_names, "extra_columns": extra_cols,
               "query_level_columns": sorted(query_level), "coverage": cov,
               "replaced_columns": replaced_cols,
               "inputs": {k: {"path": str(Path(v).resolve()), "sha256": hashlib.sha256(Path(v).read_bytes()).hexdigest()}
                          for k, v in spec.items() if v is not None},
               "omni_full_sha": sha(OMNI_FULL), "ranker_sha": sha(REPO), "wall_s": time.time() - t0}
        (out / "prep.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({k: v for k, v in rec.items() if k != "names"}), flush=True)
        return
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
    rec = {"names": all_names, "rows_full": cands.height, "rows_train": int(len(full_rows)), "rows_aug": int(member.sum()),
           "held_rows": int(held.sum()), "families": int(len(sizes)), "largest_family": int(sizes.max()),
           "family_sizes_top10": np.sort(sizes)[::-1][:10].tolist(),
           "trained_per_family_fold": np.bincount(q["fold_family"].to_numpy()[trained], minlength=FOLDS).tolist(),
           "trained_per_formula_fold": np.bincount(q["fold_formula"].to_numpy()[trained], minlength=FOLDS).tolist(),
           "omni_full_sha": sha(OMNI_FULL), "wall_s": time.time() - t0}
    (LAB / "prep.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "names"}), flush=True)


def prep_columns(variant: str, extra: Path, extra_train: Path | None = None, columns: list[str] | None = None,
                 parent: str = "", raw: bool = False) -> dict:
    """An additive variant (`prep`'s `extra` without `replace_native`) stored as its own columns only (LAYOUT): the six
    `context` features of each of the component's score columns (a query-level column: its raw value alone), over
    the rows of the base's row tables. These are `prep`'s values bit for bit (a context reads only a query's rows,
    their formulas and the scores), without rebuilding the parent's native features. The parent is the base or a
    full-matrix variant (a neighbour variant: the same rows, other native features). With `raw` every column enters
    as it is, as a query-level column does: for columns already relativised as the component means them (c2_q within
    its formula: the contexts' cross-formula terms compare a within-formula likelihood across formulas)."""
    src = tree(parent)
    if (src / LAYOUT).exists():
        raise ValueError(f"parent {parent} is itself stacked; give its own parent")
    out = VARIANTS / variant
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = pl.read_parquet(LAB / "rows_full.parquet", columns=["qid", "ik14", "formula", "is_true", "held"])
    held = rows["held"].to_numpy()
    member = pl.read_parquet(LAB / "rows_train.parquet", columns=["aug"])["aug"].to_numpy()
    cands, extra_cols = with_extra(rows, extra, variant, columns)
    train = (cands if extra_train is None else with_extra(rows, extra_train, variant, columns)[0]).filter(~pl.Series(held))
    query_level = frozenset(extra_cols) if raw else frozenset(
        c for c in extra_cols if per_query_constant(cands, c) and per_query_constant(train, c))
    copies = train.filter(pl.Series(member)).with_columns(
        pl.col(c + COPY).alias(c) for c in extra_cols if c + COPY in train.columns)
    for m, table in zip(MATRICES, (cands, train, copies), strict=True):
        np.save(out / f"{m}.npy", np.ascontiguousarray(context(table, extra_cols, query_level)))  # rows read whole
    (out / LAYOUT).write_text(layout(parent))
    q = pl.read_parquet(LAB / "queries.parquet", columns=["qid", "pool"])
    c = (cands.select("qid", "is_true", extra_cols[0]).join(q, on="qid").group_by("pool")
         .agg(rows=pl.col(extra_cols[0]).is_not_null().mean(),
              truths=pl.col(extra_cols[0]).filter("is_true").is_not_null().mean()))
    parent_rec = json.loads((src / "prep.json").read_text())
    spec = {"extra": extra, "extra_train": extra_train}
    rec = {"variant": variant, "parent": parent,
           "names": parent_rec["names"] + [f"{c}{x}" for c in extra_cols for x in ([""] if c in query_level else CONTEXT)],
           "extra_columns": extra_cols, "query_level_columns": sorted(query_level), "raw": raw,
           "coverage": {r["pool"]: {"rows": r["rows"], "truths": r["truths"]} for r in c.iter_rows(named=True)},
           "replaced_columns": [],
           "inputs": {k: {"path": str(Path(v).resolve()), "sha256": hashlib.sha256(Path(v).read_bytes()).hexdigest()}
                      for k, v in spec.items() if v is not None},
           "parent_inputs": parent_rec.get("inputs", {}),
           "omni_full_sha": sha(OMNI_FULL), "ranker_sha": sha(REPO), "wall_s": time.time() - t0}
    (out / "prep.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "names"}), flush=True)
    return rec


def restack(variant: str, parent: str = "", chunk: int = 1 << 17) -> None:
    """Store a full-matrix variant whose leading columns are `parent`'s as its own columns only (LAYOUT), after
    checking, bit for bit, that its leading columns are the parent's. prep.json is left as it is, so its binned sets
    stay valid."""
    out, src = VARIANTS / variant, tree(parent)
    if (out / LAYOUT).exists() or (src / LAYOUT).exists():
        raise ValueError(f"{variant} or its parent {parent} is already stacked")
    if children := [p.parent.name for p in VARIANTS.glob(f"*/{LAYOUT}") if json.loads(p.read_text())["parent"] == variant]:
        raise ValueError(f"{variant} is the parent of {children}: they read its full columns")
    names = json.loads((out / "prep.json").read_text())["names"]
    k = len(json.loads((src / "prep.json").read_text())["names"])
    assert names[:k] == json.loads((src / "prep.json").read_text())["names"], f"{variant}: not {parent or 'base'} + columns"
    try:
        for m in MATRICES:
            a, b = np.load(src / f"{m}.npy", mmap_mode="r"), np.load(out / f"{m}.npy", mmap_mode="r")
            if b.shape[1] == len(names) - k:  # converted by an earlier restack that stopped before its layout
                continue
            assert a.shape == (b.shape[0], k) and b.shape[1] == len(names), m
            own = np.lib.format.open_memmap(out / f"{m}.own.npy", mode="w+", dtype=b.dtype,
                                            shape=(b.shape[0], b.shape[1] - k))
            for s in range(0, b.shape[0], chunk):
                x = np.asarray(b[s:s + chunk])
                if not np.array_equal(x[:, :k].view(np.uint32), np.asarray(a[s:s + chunk]).view(np.uint32)):
                    raise ValueError(f"{variant}/{m}: rows {s}.. differ from {parent or 'base'}'s columns")
                own[s:s + chunk] = x[:, k:]
            own.flush()
            del own
    except BaseException:
        for m in MATRICES:
            (out / f"{m}.own.npy").unlink(missing_ok=True)
        raise
    for m in MATRICES:
        if (out / f"{m}.own.npy").exists():
            (out / f"{m}.own.npy").replace(out / f"{m}.npy")
    (out / LAYOUT).write_text(layout(parent))
    print(f"{variant}: stacked on {parent or 'base'}, {len(names) - k} own columns", flush=True)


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
    wscale: str = "sum1"  # "sum1" (query_weights as they are), "mean1" (rescaled to mean 1), "ones" (unweighted)
    per_row: bool = False  # custom objectives: every row its own key (key_ndcg is then LightGBM's lambdarank)
    pools: dict = field(default_factory=lambda: {"np": 1.0, "pub": 1.0})
    class_mix: dict = field(default_factory=lambda: dict(CLASS_MIX))
    features: str = "all"  # "all", "anagate", or a key of DROPS (`feature_view`)
    variant: str | None = None  # the feature matrices of VARIANTS/<variant> (`prep`; arm name "BASE:VARIANT")
    constrain: str | None = None  # "prior_additive" or "routes_additive" (`constraints`)
    fold_seed: int = 0  # family folds: 0 the lab's assignment, another a fresh one (`family_folds`)
    device: str = "cpu"  # "cuda": LightGBM's CUDA learner (`CUDA_WHEEL`); its arms are named g-* (`ARMS`)
    # "gbdt" (LightGBM, `rounds` boosting rounds), "xgb" (XGBoost's GPU hist as LightGBM's twin, `casmi.xgbrank`,
    # `rounds` rounds; its arms are named x-*) or "set" (`setrank`: the listwise set transformer on the GPU, `net`
    # overriding `setrank.Net`'s fields; its ladder is in epochs; its arms are named n-*)
    learner: str = "gbdt"
    net: dict = field(default_factory=dict)


ANALOG_PREFIX = "anb_"  # the 25 spectral-analog features (anb_s1 and anb_{max,wmean,t1,tmax5} with their contexts)
# Guided generation's traces: dev's guided candidates are seeded by ranked_v3_frag_hn_nosid, whose folds are by query
# (congeners across folds), so the route counts and seed similarity partly encode dev's stage-1 accuracy (lead).
GUIDED_CORE = ("guided_routes", "n_routes", "guided_sim")
GUIDED_ALL = (*GUIDED_CORE, "guided", "guided_kind", "log_guided_seed_literature")
# nocount (lead: the guided gain is the route count, +.168 at 4+ routes and -.042 at one): the route counts dropped,
# the best route's evidence (guided_sim: its seed's similarity to the query's top stage-1 candidates) kept, so one
# well-supported route is not outvoted by many weak ones.
ROUTE_COUNTS = ("guided_routes", "n_routes")
DROPS = {"noana": lambda n: n.startswith(ANALOG_PREFIX), "noguide": lambda n: n in GUIDED_CORE,
         "noguide6": lambda n: n in GUIDED_ALL, "nocount": lambda n: n in ROUTE_COUNTS}
# The shortcut audit's provenance family (data/tmp/shortcut_audit/probe_ranker.py FAMILIES: origin, catalogue and
# list shape; its "provenance only" arm reads np/C2 .909): every popularity, catalogue-membership, generation-origin
# and list-shape feature. Without them stage 2 ranks on the spectral and analog evidence alone (lead, inverse5's
# S1-P read: a spectral column's worth where catalogue and popularity cannot carry the query, as on the board).
PROVENANCE = frozenset((
    "generated", "guided", "n_routes", "guided_sim", "guided_routes", "edit_kind", "guided_kind", "log_seed_organisms",
    "log_seed_literature", "log_guided_seed_literature", "seed_np_likeness",
    "log_pc_literature", "log_pc_patents", "log_pc_synonyms", "log_pc_n_cids", "log_coconut_organisms",
    "log_lotus_organisms", "in_pubchem", "in_coconut", "in_lotus", "in_library", "np_likeness", "prior_gap", "prior_pct",
    "prior_fgap", "prior_fmax_gap", "prior_fmean", *(f"pathway_{i}" for i in range(7)),
    "spec_n", "ppm", "abs_ppm", "query_mass", "n_cands", "n_formulas", "formula_isomers", "formula_share",
    "formula_literature", "formula_np", "formula_library"))
DROPS["noprov"] = lambda n: n in PROVENANCE


# The popularity prior: PubChem's literature, patents, synonyms and CIDs, the combined prior relativised, the formula's
# literature, PubChem membership. The diagnosis fork (ABLATIONS, e180 attribution) found fam-m1's np/pub gains
# driven by these on pairs it newly fixes, and its e180 losses spread over the spectral features.
PRIOR = lambda n: n.startswith(("log_pc_", "prior_")) or n in ("formula_literature", "in_pubchem")  # noqa: E731
PRIOR_MONOTONE = ("log_pc_literature", "log_pc_synonyms", "prior_pct")


# The catalogue-density features: in pub C2 their truth-minus-rival gap grows with the truth's popularity and buys
# nothing among the least popular truths; their value is C3's (ABLATIONS, routes by popularity).
ROUTES = ("guided_routes", "n_routes")


def constraints(names: list[str], kind: str | None) -> dict:
    """LightGBM params constraining the trees: "prior_additive" keeps the popularity prior in its own interaction set
    (a tree reads the prior alone or the rest alone, so the prior adds to the evidence instead of gating it) and
    makes the score non-decreasing in literature, synonyms and the prior's percentile; "routes_additive" does the
    same and gives the route counts a third set of their own, non-decreasing."""
    if kind is None:
        return {}
    assert kind in ("prior_additive", "routes_additive"), kind
    sets = {"prior": PRIOR} | ({"routes": lambda n: n in ROUTES} if kind == "routes_additive" else {})
    monotone = PRIOR_MONOTONE + (ROUTES if kind == "routes_additive" else ())
    # Indices, not names: LightGBM 4.7 passes interaction sets to C++ as written, and atoi reads every name as feature
    # 0 (e-m1-addprior's first run split on log_pc_literature alone).
    own = [[i for i, n in enumerate(names) if f(n)] for f in sets.values()]
    rest = [i for i, n in enumerate(names) if not any(f(n) for f in sets.values())]
    return {"interaction_constraints": [*own, rest],
            "monotone_constraints": [1 if n in monotone else 0 for n in names],
            "monotone_constraints_method": "advanced"}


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
# e180 in training (lead, 2654bacc: Enveda-180 is allowed release data, and every shipped model is refit on all of it).
# Development fits train on np, pub and e180, on family folds balanced over all three; e180 is read strictly out of
# fold by family, and the e180 guard reads against `e-inc` in this setup. The held-out arms above stay as the transfer
# diagnostic (how the ranker does on an acquisition population it has not seen), not a gate.
E180 = {"np": 1.0, "pub": 1.0, "e180": 1.0}
ARMS |= {
    "e-inc": Arm(folds="family", pools=E180),  # the guard's reference: the incumbent recipe in this setup
    "e-noguide": Arm(folds="family", pools=E180, features="noguide"),
    "e-noguide6": Arm(folds="family", pools=E180, features="noguide6"),
    "e-m1": Arm(folds="family", rounds=READ_MAX, wscale="mean1", pools=E180),  # m1-e180 on balanced folds
    # e-m1 without the provenance family (DROPS "noprov"), to 600 rounds: never selected on any inverse's columns
    "e-m1-noprov": Arm(folds="family", rounds=READ_MAX, wscale="mean1", pools=E180, features="noprov"),
    "e-m1-noguide": Arm(folds="family", rounds=READ_MAX, wscale="mean1", pools=E180, features="noguide"),
}
# The setup's own seed noise (e180's OOF SD changes once e180 is trained on).
ARMS |= {f"e-inc-s{s}": Arm(folds="family", pools=E180, params={"seed": s}) for s in (1, 2, 3)}
# The candidate's seed bag (lead: a 4-seed bag for the pub/C1 delta, e-m1&s1&s2&s3 against e-inc&s1&s2&s3).
ARMS |= {f"e-m1-s{s}": Arm(folds="family", rounds=READ_MAX, wscale="mean1", pools=E180, params={"seed": s})
         for s in (1, 2, 3)}
# The release train's first component under the candidate recipe (omni-full b616ca30): ref_lr and ref_lr_nm as
# variants over omni-full's anb_mk table (`variant mk`, `mk-lr`, `mk-lrnm`), read as `e-m1:mk-lr` against `e-m1:mk`;
# beside them the membership-gated analog arm in the same recipe and table.
ARMS |= {"e-m1-anagate": Arm(folds="family", rounds=READ_MAX, wscale="mean1", pools=E180, features="anagate")}
ARMS |= {"e-m1-nocount": Arm(folds="family", rounds=READ_MAX, wscale="mean1", pools=E180, features="nocount")}
# The boost's speed levers (lead c: rows and bins, not the learner), each an arm against e-m1 by stratum; a tie at a
# fraction of the cost is a win. Histogram cost scales with bins; a doubled rate with half the rounds.
ARMS |= {"e-m1-b63": Arm(folds="family", rounds=READ_MAX, wscale="mean1", pools=E180, params={"max_bin": 63}),
         "e-m1-lr1": Arm(folds="family", rounds=750, wscale="mean1", pools=E180, params={"learning_rate": 0.1})}
# pub/C1 under m1 (ABLATIONS, pub/C1 losers: library-member truths lose to generated, analogue-similar rivals): C1's
# class mass raised 1.5x (C2 and C3 scaled down to keep the total), a pre-registered fix arm beside anagate.
ARMS |= {"e-m1-c1": Arm(folds="family", rounds=READ_MAX, wscale="mean1", pools=E180,
                        class_mix={"C1": 0.24, "C2": 0.45 * 0.76 / 0.84, "C3": 0.39 * 0.76 / 0.84})}
# Trained at the board's class mix (BOARD_MIX, C3 .20 against CLASS_MIX's .39): qfeat's diagnosis (diag/qfeat), where
# q as formula-relative features lifts C3 and costs C1/C2, all of it within-formula order.
ARMS |= {"e-m1-bm": Arm(folds="family", rounds=READ_MAX, wscale="mean1", pools=E180,
                         class_mix={c: v / 0.96 for c, v in {"C1": 0.22, "C2": 0.55, "C3": 0.19}.items()})}
# The lead's comparison table (2c5822af) in the gate's setup: fam@2000 and m1-addprior with e180 in training.
ARMS |= {"e-fam": Arm(folds="family", rounds=READ_MAX, pools=E180),
         "e-m1-addprior": Arm(folds="family", rounds=READ_MAX, wscale="mean1", pools=E180, constrain="prior_additive"),
         # lead (db919ca2): routes treated like the popularity prior, their own interaction set, monotone
         "e-m1-addroutes": Arm(folds="family", rounds=READ_MAX, wscale="mean1", pools=E180, constrain="routes_additive")}
# The binned-Dataset cache's parity check: the incumbent at 50 rounds, built (a) then loaded (b), against `inc`@50.
ARMS |= {"_parity50a": Arm(rounds=50), "_parity50b": Arm(rounds=50), "_parity50c": Arm(rounds=50)}  # c: after the
# learner split (fit_gbdt), against a
# The winner's curse (lead): the candidate and its reference refitted on a fresh family-fold draw, quoted beside the
# selection-time read.
ARMS |= {"e-inc-f7": Arm(folds="family", pools=E180, fold_seed=7),
         "e-m1-f7": Arm(folds="family", rounds=READ_MAX, wscale="mean1", pools=E180, fold_seed=7)}
TIER2 = {
    "a0": dict(alpha=0.0), "a.5": dict(alpha=0.5), "cap4": dict(cap=4.0),
    "l15": dict(params={"num_leaves": 15}), "l63": dict(params={"num_leaves": 63}),
    "m200": dict(params={"min_data_in_leaf": 200}),
    "kndcg-rows": dict(objective="key_ndcg", per_row=True), "kndcg": dict(objective="key_ndcg"),
    "kmrr": dict(objective="key_mrr"), "soft": dict(objective="key_softmax"),
    "nocopy": dict(non_np_share=0.0),
}
ARMS |= {f"m1-{k}": Arm(folds="family", rounds=1500, wscale=SCALE, **v) for k, v in TIER2.items()}
# Iterations on the release candidate's recipe (lead, after the XGBoost parity): e-m1's training weights have a Kish
# ESS of 352 of 1,927 trained queries, and dev np MRR still rises with the list count, so tempering the importance
# factor (alpha .5, 0) buys effective lists at the price of the obscurity emphasis the reads keep. The key-level
# objectives count a truth once, at its best drawing, as the scorer does (`objectives`), with RR@25 or NDCG@25 deltas;
# LightGBM only, so on the CPU. All to the release rung (300), which keeps a CPU fit (five folds on four threads) under
# the lead's 30 minutes.
ARMS |= {f"e-m1-{k}": Arm(folds="family", rounds=300, wscale="mean1", pools=E180, **TIER2[k])
         for k in ("a.5", "a0", "kmrr", "kndcg", "kndcg-rows")}
ARMS |= {"e-m1-anagate-r300": replace(ARMS["e-m1-anagate"], rounds=300)}  # x-m1-anagate's CPU confirmation, in 30 min
# The lead's arm (kaggle's stratified ablation of .510's stage 2): analog features gated by the candidate's
# membership, with dropping them as the control.
ARMS |= {f"m1-{k}": Arm(folds="family", rounds=1500, wscale=SCALE, features=k) for k in ("noana", "anagate")}
# The lead's priority arm: guided-generation features dropped, at the incumbent's scale, on its folds and on family
# folds (against `inc`@600 and `fam`@600); and all six guided traces on family folds.
ARMS |= {"inc-noguide": Arm(features="noguide"), "fam-noguide": Arm(folds="family", features="noguide"),
         "fam-noguide6": Arm(folds="family", features="noguide6"),
         "m1-noguide": Arm(folds="family", rounds=1500, wscale="mean1", features="noguide")}
# Concurrent booster creation (before 299bcf7) corrupted the heap once: the phase-A arms refit serially, which must
# reproduce their OOF exactly (deterministic=True). The prior kept additive (the diagnosis fork's proposal 2).
ARMS |= {"inc-serial": Arm(), "fam-m1-serial": Arm(folds="family", rounds=2000, wscale="mean1"),
         "m1-addprior": Arm(folds="family", rounds=1500, wscale="mean1", constrain="prior_additive")}
# Fit-to-fit noise (lead): the same recipe at another seed (LightGBM's seed drives bagging and feature_fraction
# draws; deterministic=True and fixed folds make everything else identical, `inc` reproducing S2o-nbL to 2.4e-7).
ARMS |= {f"inc-s{s}": Arm(params={"seed": s}) for s in range(1, 8)}  # 3..7: the bag-k noise curve (`A&B@R` reads)
# The noise fix by construction: no row or feature subsampling, so the fit is a function of the data alone.
ARMS |= {"inc-nosub": Arm(params={"bagging_fraction": 1.0, "bagging_freq": 0, "feature_fraction": 1.0})}
ARMS |= {f"fam-m1-s{s}": Arm(folds="family", rounds=2000, wscale="mean1", params={"seed": s}) for s in (1, 2)}

# CUDA twins (lead bda80b92: the speed pass before the e- queue): every e180-setup arm without constraints (both
# kinds are monotone, which the CUDA learner lacks), named g-* for e-*, plus the e180-setup seeds 1-7 for the CUDA seed
# SD. Each learner reads against its own incumbent (`GUARD_REFS`): CUDA is the same algorithm in another summation
# order, and is not deterministic run to run: one rerun moves boardw by about .01 and the C1 cells by up to .035,
# outside the family bootstrap (`CUDA_RERUN`; `read` prints it beside every delta of a read with a CUDA fit).
ARMS |= {"g" + k[1:]: replace(v, device="cuda") for k, v in list(ARMS.items()) if k.startswith("e-") and v.constrain is None}
ARMS |= {f"g-inc-s{s}": Arm(folds="family", pools=E180, params={"seed": s}, device="cuda") for s in range(1, 8)}
# The one-fold-at-a-time CUDA fit (3512a91a) against g-m1 (fit with all five folds resident): its OOF to 300 rounds
# must match g-m1's within CUDA's run-to-run noise, at the anon peak the change predicts (~1.2 GB against 2.8).
ARMS |= {"_g-m1-perfold": replace(ARMS["g-m1"], rounds=300)}
# Stock 4.7.0's CUDA lambdarank ignored the weights; that fit (diag/cuda_unweighted/g-inc) beat e-inc by +.22 on np·non.
# g-unw is it on the patched learner (it must reproduce it), e-unw the same on the CPU (ABLATIONS, CUDA learner).
ARMS |= {"g-unw": Arm(folds="family", pools=E180, wscale="ones", device="cuda"),
         "e-unw": Arm(folds="family", pools=E180, wscale="ones")}

# XGBoost twins (TARGETS.md, the ranker's make-fast item: boosting is ~80% of a CPU fit): every e180-setup arm without
# constraints, named x-* for e-*, on XGBoost's GPU hist with the LightGBM recipe mapped onto it (`casmi.xgbrank`: the
# same objective and leaf values; no row-count leaf bound, other bins and subsampling draws). Deterministic run to run
# (diag/makefast/gpu_price.json), so unlike g-* a single fit reads against its e-* twin; parity is read before any x-*
# arm stands in for its twin (docs/experiments/2026-11-23_ranker_x-m1-mk.md).
ARMS |= {"x" + k[1:]: replace(v, learner="xgb") for k, v in list(ARMS.items())
         if k.startswith("e-") and v.constrain is None and v.learner == "gbdt" and v.device == "cpu"
         and v.objective == "lambdarank"}

# The set ranker (`setrank`; lead: the line's main build): the e180 setup's rows, weights, copies and family folds, read
# against e-inc (the gate) and e-m1 (the best GBDT recipe). n-row is its control without attention across the list
# (layers 0: each row scored alone, by the same encoder, loss and schedule), which isolates what list context adds.
# With the guided-trace features (lead: e-m1 with them is the default, noguide its control), read against e-m1;
# n-m1-noguide against e-m1-noguide checks that attention does not pool a guided trace across a formula group into
# more than the GBDT draws from it.
ARMS |= {"n-m1": Arm(folds="family", pools=E180, wscale="mean1", learner="set"),
         "n-row": Arm(folds="family", pools=E180, wscale="mean1", learner="set", net={"layers": 0}),
         "n-m1-noguide": Arm(folds="family", pools=E180, wscale="mean1", learner="set", features="noguide")}
# n-m1 memorises its ~2,230 training lists (train RR 1.000; OOF peaks at epoch 5 on C1 and C3: ABLATIONS, the set
# ranker's first read). n-aug draws every training list anew (`setrank.augment`: a whole feature missing per list
# with probability .15, the tree's column sampling; a uniform [.5, 1] share of the rivals kept), so no list is seen
# twice the same way; n-aug-row is its no-attention control.
AUG = {"feature_drop": 0.15, "rivals_min": 0.5}
ARMS |= {"n-aug": Arm(folds="family", pools=E180, wscale="mean1", learner="set", net=AUG),
         "n-aug-row": Arm(folds="family", pools=E180, wscale="mean1", learner="set", net=AUG | {"layers": 0})}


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


def arm_of(name: str) -> Arm:
    """A defined arm, or "BASE:VARIANT": arm BASE on a prepared variant's feature matrices (`prep`)."""
    base, _, variant = name.partition(":")
    if not variant:
        return ARMS[base]
    if not (VARIANTS / variant / "prep.json").exists():
        raise FileNotFoundError(f"variant {variant} is not prepared (lab.py variant {variant} ...)")
    return replace(ARMS[base], variant=variant)


def arm_folds(q: pl.DataFrame, arm: Arm) -> np.ndarray:
    """Per query, its fold. Family folds are balanced over the queries the arm trains on (its pools); with e180 in
    training, per pool, so e180's families spread evenly (the lab's stored `fold_family` balances np and pub only and
    left 985 of e180's 1,000 queries in two folds); with np and pub and seed 0 this is the stored assignment."""
    if arm.folds == "formula":
        assert "e180" not in arm.pools, "e180 in training is read out of fold by family: family folds"
        assert not arm.fold_seed, "fresh fold assignments are drawn for family folds"
        return q["fold_formula"].to_numpy()
    trained = (q["trainable"] & q["has_pos"] & q["pool"].is_in(list(arm.pools))).to_numpy()
    if "e180" not in arm.pools:  # the lab's assignment (phase A and tier 2 compare on it)
        folds = family_folds(q["family"].to_numpy(), trained, arm.fold_seed)
    else:  # each pool spread evenly: e180 is a stratum the guard reads on its own
        folds = family_folds(q["family"].to_numpy(), trained, arm.fold_seed, strata=q["pool"].to_numpy())
    if set(arm.pools) == {"np", "pub"} and not arm.fold_seed:
        assert (folds == q["fold_family"].to_numpy()).all()
    return folds


# LightGBM 4.7.0 built with its CUDA learner (sm_120, shared system NCCL), patched so the CUDA rank objectives apply
# the dataset's weights (stock 4.7.0 ignores them; ABLATIONS, CUDA learner). Its CPU path is bit-identical to the
# PyPI wheel's (prof/wheel_parity.py), so every lab job runs under it: `uv run --with CUDA_WHEEL`.
CUDA_WHEEL = DATA / "wheels/lightgbm-4.7.0-cuda-rankw/lightgbm-4.7.0-py3-none-linux_x86_64.whl"


def lightgbm_build() -> str | None:
    """The installed LightGBM's source: the wheel's file URI when installed from one (`uv run --with`), else None."""
    import importlib.metadata
    d = importlib.metadata.distribution("lightgbm").read_text("direct_url.json")
    return json.loads(d)["url"] if d else None


BINNED = LAB / "binned"  # constructed training Datasets, shared by arms that differ only in training parameters
# Parameters that act on training only, never on a Dataset's binning (and the constraints, passed per booster); every
# other parameter (the seed included: it drives the binning's row sample, data_random_seed) keys the binned set.
TRAIN_ONLY = {"objective", "metric", "eval_at", "lambdarank_truncation_level", "label_gain", "learning_rate",
              "num_leaves", "max_depth", "lambda_l1", "lambda_l2", "min_sum_hessian_in_leaf", "bagging_fraction",
              "bagging_freq", "feature_fraction", "num_threads", "verbosity", "deterministic", "force_col_wise",
              "num_iterations", "interaction_constraints", "monotone_constraints", "monotone_constraints_method",
              "device_type", "force_row_wise"}


def binned(prep_sha: str, tr: np.ndarray, ag: np.ndarray, features: str, view_names: list[str], params: dict) -> Path:
    """Where a fold's constructed Dataset lives: keyed by its source matrices (their prep record), its rows (training
    and copy rows), its feature view and every binning parameter. Labels and query groups follow the rows; weights are
    set on the loaded set."""
    h = hashlib.sha256()
    for part in (prep_sha, tr.astype(np.int64).tobytes(), ag.astype(np.int64).tobytes(), features,
                 json.dumps(view_names), json.dumps({k: v for k, v in sorted(params.items()) if k not in TRAIN_ONLY},
                                                     default=str)):
        h.update(part if isinstance(part, bytes) else part.encode())
    return BINNED / f"{h.hexdigest()[:32]}.bin"


# Measured CUDA costs (prof/profile_cuda.json, inc fold 0, 877k rows; ABLATIONS, CUDA learner): p90 seconds per round,
# booster creation and a fold's binary load; the e180 setup's folds hold up to E180_ROWS times the rows. Prediction and
# table loading are on the host.
CUDA_ROUND_S, CUDA_FOLD_S, E180_ROWS, HOST_S = 0.027, 6.0, 1.5, 120.0


# The set learner's costs per fold (`setrank`; ABLATIONS, set ranker): seconds per epoch over the fold's lists, and the
# fold's fixed cost (encoding, compile, scoring). Predicted before the first fit; replace with the measured ones.
SET_EPOCH_S, SET_FOLD_S = 1.5, 40.0

# The XGBoost learner's costs (diag/makefast/gpu_price.json, e-m1:mk fold 0: 1.11M rows with e180 and copies, 184
# features): seconds per round on the GPU, and a fold's fixed cost (its rows gathered on the card, the quantile sketch,
# the model saved, its held-out rows scored at every rung; predicted, not yet measured).
XGB_ROUND_S, XGB_FOLD_S = 0.011, 8.0


def predicted_wall(arm: Arm) -> float:
    """A GPU fit's predicted wall seconds (its mlq --time-limit is twice this); a CPU fit's is not queued on mlq."""
    if arm.learner == "set":
        import setrank
        net = replace(setrank.Net(), **arm.net)
        return HOST_S + FOLDS * (SET_FOLD_S + net.epochs * SET_EPOCH_S)
    rows = E180_ROWS if "e180" in arm.pools else 1.0
    if arm.learner == "xgb":  # measured on the e180 setup's rows
        return HOST_S + FOLDS * (XGB_FOLD_S + arm.rounds * XGB_ROUND_S * rows / E180_ROWS)
    return HOST_S + FOLDS * (CUDA_FOLD_S + arm.rounds * CUDA_ROUND_S * rows)


@dataclass
class Training:
    """An arm's training table, shared by both learners: the source matrices, per training-table row its query,
    label and metric key, which rows train (`keep`) and which copies (`aug_keep`, over the copy rows `aug_index`),
    per query its fold and its weights (original lists, cleared copies)."""
    arm: Arm
    src: Path
    names: list[str]
    q: pl.DataFrame
    rows_full: pl.DataFrame
    full_row: np.ndarray
    fold_q: np.ndarray
    weight_q: np.ndarray
    weight_orig_q: np.ndarray
    weight_copy_q: np.ndarray
    copied_q: np.ndarray
    qid_t: np.ndarray
    label_t: np.ndarray
    key_t: np.ndarray
    keep_t: np.ndarray
    aug_keep: np.ndarray
    aug_index: np.ndarray

    @property
    def trained_q(self) -> np.ndarray:
        return self.weight_q > 0

    def fold_rows(self, f: int) -> tuple[np.ndarray, np.ndarray]:
        """Fold f's training rows (training-table rows) and copies (positions in X_aug)."""
        tr = np.flatnonzero(self.keep_t & (self.fold_q[self.qid_t] != f))
        ag = np.flatnonzero(self.aug_keep & (self.fold_q[self.qid_t[self.aug_index]] != f))
        return tr, ag

    def x_train(self):
        return matrix(self.src, "X_train")

    def x_aug(self):
        return matrix(self.src, "X_aug")

    def x_full(self):
        return matrix(self.src, "X_full")

    def ladder(self) -> list[int]:
        """The rungs at which out-of-fold scores are kept: boosting rounds, or the set learner's epochs."""
        if self.arm.learner == "set":
            import setrank
            last, grid = replace(setrank.Net(), **self.arm.net).epochs, setrank.LADDER
        else:
            last, grid = self.arm.rounds, LADDER
        return [k for k in grid if k < last] + [last]


def training(arm: Arm) -> Training:
    q = pl.read_parquet(LAB / "queries.parquet")
    rows_full = pl.read_parquet(LAB / "rows_full.parquet")
    rt = pl.read_parquet(LAB / "rows_train.parquet")
    src = LAB if arm.variant is None else VARIANTS / arm.variant
    names = json.loads((src / "prep.json").read_text())["names"]
    fold_q = arm_folds(q, arm)
    w = arm_weights(q, arm)
    weight_q = np.zeros(q.height)
    weight_q[list(w)] = list(w.values())
    trained_q = weight_q > 0
    if arm.wscale == "mean1":
        weight_q *= trained_q.sum() / weight_q.sum()
    copied_q = q["member"].to_numpy() & trained_q & (arm.non_np_share > 0)
    weight_copy_q = arm.non_np_share * weight_q
    weight_orig_q = np.where(copied_q, (1 - arm.non_np_share) * weight_q, weight_q)
    if arm.wscale == "ones":  # every training row at weight 1, copies included: what stock CUDA lambdarank trained
        weight_orig_q = weight_copy_q = trained_q.astype(np.float64)
    full_row = rt["full_row"].to_numpy()
    qid_t = rows_full["qid"].to_numpy()[full_row].astype(np.int64)
    aug_t = rt["aug"].to_numpy()
    keep_t = trained_q[qid_t]
    return Training(arm, src, names, q, rows_full, full_row, fold_q, weight_q, weight_orig_q, weight_copy_q,
                    copied_q, qid_t, rows_full["is_true"].to_numpy()[full_row].astype(np.int32),
                    rows_full["mkey"].to_numpy()[full_row], keep_t, keep_t[aug_t] & copied_q[qid_t[aug_t]],
                    np.flatnonzero(aug_t))


def fit(name: str) -> None:
    arm = arm_of(name)
    out = LAB / "arms" / name
    if (out / "oof.npy").exists():
        print(f"{name}: done", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with usage.Scope(whole=True) as scope:
        t = training(arm)
        ladder = t.ladder()
        oof, learner = {"set": fit_set, "xgb": fit_xgb}.get(arm.learner, fit_gbdt)(name, t, out, ladder, t0)
    np.save(out / "oof.npy", oof)
    q, fold_q, trained_q, weight_q = t.q, t.fold_q, t.trained_q, t.weight_q
    rec = {"arm": name, "spec": asdict(arm), "ladder": ladder, "trained_queries": int(trained_q.sum()),
           "copies": int(t.copied_q.sum()), "kish_ess": float(weight_q.sum() ** 2 / (weight_q ** 2).sum()),
           "omni_full_sha": sha(OMNI_FULL), "ranker_sha": sha(REPO), "wall_s": time.time() - t0, **learner,
           "variant_inputs": json.loads((t.src / "prep.json").read_text()).get("inputs", {}),
           "folds_sha256": hashlib.sha256(fold_q.astype(np.int8).tobytes()).hexdigest(),
           "trained_per_fold": {p: np.bincount(fold_q[trained_q & (q["pool"] == p).to_numpy()], minlength=FOLDS).tolist()
                                for p in arm.pools},
           "usage": scope.report()}
    (out / "fit.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps(rec, default=str), flush=True)


def bin_sets(name: str) -> None:
    """A LightGBM arm's binned sets, built on the CPU (under cpujob) ahead of its GPU fit."""
    arm = arm_of(name)
    assert arm.learner == "gbdt", f"{name}: only LightGBM arms read binned sets"
    with usage.Scope(whole=True) as scope:
        fit_gbdt(name, training(arm), LAB / "arms" / name, [], time.time(), bin_only=True)
    print(json.dumps({"arm": name, "binned": True, "usage": scope.report()}, default=str), flush=True)


def fit_gbdt(name: str, t: Training, out: Path, ladder: list[int], t0: float,
             bin_only: bool = False) -> tuple[np.ndarray, dict]:
    """LightGBM boosters per fold (saved as fold<f>.txt) and their out-of-fold scores at every rung of `ladder`. With
    `bin_only`, only each fold's binned set (`binned`), built on the CPU: `lab.py bin`, so a GPU fit's lease only
    loads them."""
    import lightgbm as lgb

    arm, names = t.arm, t.names
    params = {**rank.PARAMS, "seed": 0, **arm.params, "num_threads": max(1, THREADS // FOLDS)}
    if arm.device == "cuda":
        # The CUDA learner has no monotone constraints (only the CPU serial learner implements them; it would
        # drop them silently). Folds train one after another, each on THREADS host threads.
        assert not any(constraints(names, arm.constrain).get("monotone_constraints", [])), f"{name}: monotone on cuda"
        assert lightgbm_build() == CUDA_WHEEL.as_uri(), f"{name}: needs the CUDA build (`uv run --with {CUDA_WHEEL}`)"
        params |= {"device_type": "cuda", "num_threads": THREADS}
    custom = arm.objective != "lambdarank"
    if custom:
        params = {k: v for k, v in params.items() if k not in ("metric", "eval_at", "lambdarank_truncation_level")}
        params |= {"objective": "none", "metric": "None"}
        # A fold computing its gradients holds the GIL (numba nopython code without nogil), so at most one
        # objective runs at a time, while the other folds grow trees on one thread each: THREADS in all.
        import numba
        numba.set_num_threads(max(1, THREADS - FOLDS + 1))

    view_names = feature_view(np.zeros((1, len(names)), np.float32), names, arm.features)[1]
    prep_sha = hashlib.sha256((t.src / "prep.json").read_bytes()).hexdigest()
    X_train, X_aug = t.x_train(), t.x_aug()
    qid_t, aug_index = t.qid_t, t.aug_index

    def dataset(f: int):
        tr, ag = t.fold_rows(f)
        qids = np.concatenate([qid_t[tr], qid_t[aug_index[ag]] + rank.NON_NP_QID])
        label = np.concatenate([t.label_t[tr], t.label_t[aug_index[ag]]])
        weight = np.concatenate([t.weight_orig_q[qid_t[tr]], t.weight_copy_q[qid_t[aug_index[ag]]]])
        keys = np.concatenate([t.key_t[tr], t.key_t[aug_index[ag]]])
        assert (np.diff(qids) >= 0).all()
        path = binned(prep_sha, tr, ag, arm.features, view_names, params)
        if not path.exists():  # binned on the CPU whatever the learner: one set per fold for every device
            if arm.device == "cuda" and not bin_only:
                print(f"{name}: fold {f} binned inside the GPU lease (run `lab.py bin {name}` first)", flush=True)
            x = feature_view(np.concatenate([X_train[tr], X_aug[ag]]), names, arm.features)[0]
            cpu = {k: v for k, v in params.items() if k != "device_type"}
            ds = rank._dataset(x, view_names, label, qids, weight, cpu | constraints(view_names, arm.constrain))
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            ds.save_binary(str(tmp))
            tmp.rename(path)
            del ds, x
        if bin_only:
            return None, None
        # Every arm trains on the loaded binary: on the CPU it equals the in-memory set bit for bit (ABLATIONS,
        # make-fast), so one path for all. CUDA training is not deterministic run to run: float-atomic histograms
        # move leaf values by ~1e-7 relative from the first tree, near-tied splits then flip, and two fits of the same
        # binary differ by up to 1.4 at 50 rounds on one fold and 3e-5 on another (ABLATIONS, the per-fold CUDA fit).
        # So the in-memory-against-reload gap (.11 at 50 rounds, prof/profile_cuda.json) is within that noise.
        ds = lgb.Dataset(str(path), params=params).construct()
        assert ds.num_data() == len(label) and (ds.get_label() == label).all(), f"{path}: stale binned set"
        ds.set_weight(weight)  # the binning never reads the weights (bit-identical: ABLATIONS, make-fast)
        meta = objectives.ListMeta.build(qids, label, keys, weight, arm.per_row) if custom else None
        return ds, meta

    if bin_only:
        for f in range(FOLDS):
            dataset(f)
        return None, {}

    def booster(f: int):
        ds, meta = dataset(f)
        return (lgb.Booster(params=params | constraints(view_names, arm.constrain), train_set=ds),
                objectives.OBJECTIVES[arm.objective](meta) if custom else None)

    def train(f: int, b, fobj):
        """Fold f's boosting rounds; returns its saved model, reloaded: the training booster's set and learner state
        (the CUDA learner's included) go with it, and the OOF scores come from the model as shipped."""
        for _ in range(arm.rounds):
            b.update(fobj=fobj)
        b.save_model(str(out / f"fold{f}.txt"))
        print(f"{name}: fold {f} trained ({time.time() - t0:.0f}s)", flush=True)
        return lgb.Booster(model_file=str(out / f"fold{f}.txt"))

    if arm.device == "cuda":
        # Folds train one after another, so only one fold's set and learner are resident at a time.
        boosters = [train(f, *booster(f)) for f in range(FOLDS)]
    else:
        # Folds train concurrently, one thread each; update() is a ctypes call, which releases the GIL. Sets are built
        # one at a time (one fold's raw rows at a time) and boosters are created one at a time: concurrent
        # LGBM_BoosterCreate corrupts the heap (an m1-l2_10 abort in Dataset::GetMultiBinFromSparseFeatures under
        # SerialTreeLearner::Init).
        made = [booster(f) for f in range(FOLDS)]
        with ThreadPoolExecutor(min(FOLDS, THREADS)) as pool:  # one thread per fold, within the job's grant
            boosters = list(pool.map(lambda f: train(f, *made[f]), range(FOLDS)))
        del made
    print(f"{name}: folds trained in {time.time() - t0:.0f}s", flush=True)

    # OOF scores at every round of the ladder, by increments (`rank.predict_ladder`; one full prediction in total):
    # on the GPU for a CUDA arm (`casmi.forest`, bit for bit the same sums), else by LightGBM on the CPU.
    X_full = t.x_full()
    qid_f = t.rows_full["qid"].to_numpy()
    fold_f = t.fold_q[qid_f]
    oof = np.zeros((len(ladder), len(qid_f)), np.float32)
    forests = forest.device_forests([out / f"fold{f}.txt" for f in range(FOLDS)]) if arm.device == "cuda" else None
    ts = time.time()
    chunk = 1 << 20
    for start in range(0, len(qid_f), chunk):
        sl = slice(start, min(start + chunk, len(qid_f)))
        x = feature_view(np.asarray(X_full[sl]), names, arm.features)[0]
        if forests is not None:
            oof[:, sl] = forest.predict_held_out(forests, x, fold_f[sl], ladder)
            continue
        for f in range(FOLDS):
            sel = np.flatnonzero(fold_f[sl] == f)
            if len(sel):
                oof[:, start + sel] = rank.predict_ladder(boosters[f], x[sel], ladder, num_threads=THREADS)
    print(f"{name}: OOF ladder scored in {time.time() - ts:.1f}s ({'gpu' if forests else 'cpu'})", flush=True)
    return oof, {"lightgbm": {"version": lgb.__version__, "build": lightgbm_build(), "device": arm.device},
                 "oof_s": time.time() - ts}


class DeviceMemoryPeak:
    """This process's peak device memory as the driver counts it (nvidia-smi's per-process used memory: allocations,
    allocator pools and the CUDA context), sampled every `every` seconds on a thread while the block runs."""

    def __init__(self, every: float = 0.25):
        import threading

        self.every, self.peak_mib, self._stop = every, 0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> int:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        pid = str(os.getpid())
        return sum(int(m) for p_, m in (line.split(", ") for line in out.splitlines() if ", " in line) if p_ == pid)

    def _run(self):
        while not self._stop.is_set():
            self.peak_mib = max(self.peak_mib, self._sample())
            self._stop.wait(self.every)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak_mib = max(self.peak_mib, self._sample())


def fit_xgb(name: str, t: Training, out: Path, ladder: list[int], t0: float,
            device: str = "cuda") -> tuple[np.ndarray, dict]:
    """`_fit_xgb`, with this process's device memory peak (nvidia-smi's count) logged on the GPU."""
    if device != "cuda":
        return _fit_xgb(name, t, out, ladder, t0, device)
    with DeviceMemoryPeak() as peak:
        oof, learner = _fit_xgb(name, t, out, ladder, t0, device)
    learner["xgb"]["vram_peak_mib"] = peak.peak_mib
    print(f"{name}: device memory peak {peak.peak_mib} MiB", flush=True)
    return oof, learner


def _fit_xgb(name: str, t: Training, out: Path, ladder: list[int], t0: float,
            device: str = "cuda") -> tuple[np.ndarray, dict]:
    """XGBoost models per fold (`casmi.xgbrank`: the arm's LightGBM recipe mapped onto XGBoost's hist learner), saved
    as fold<f>.ubj, and their out-of-fold scores at every rung of `ladder`, in fit_gbdt's format. The same rows,
    copies, labels, per-query weights, feature view and folds as fit_gbdt; the categorical features as XGBoost
    categoricals. Folds train one after another on `device`: every trained row of the arm's view is put on the card
    once, and each fold's rows are gathered there into its quantile sketch (one per fold, as LightGBM bins each fold
    from its own rows). Each fold's held-out rows are scored by the saved model, reloaded, at every rung."""
    import xgboost as xgb

    from casmi import xgbrank

    arm, names = t.arm, t.names
    if arm.objective != "lambdarank" or arm.constrain is not None:
        raise ValueError(f"{name}: the XGBoost twin covers LightGBM's lambdarank without constraints")
    lgb_params = {**rank.PARAMS, "seed": 0, **arm.params}
    view = functools.partial(feature_view, names=names, view=arm.features)
    view_names = view(np.zeros((1, len(names)), np.float32))[1]
    types = xgbrank.feature_types(view_names, rank.CATEGORICAL)
    qid_t, aug_index = t.qid_t, t.aug_index
    if device == "cuda":
        import cupy
        import torch

        dev = torch.device("cuda")

        def put(blocks, n: int):  # `n` rows of host blocks into one preallocated device matrix
            a, s = None, 0
            for b in blocks:
                if a is None:
                    a = torch.empty((n, b.shape[1]), dtype=torch.float32, device=dev)
                a[s:s + len(b)].copy_(torch.from_numpy(b))
                s += len(b)
            assert s == n
            return a

        def take(a, pos):
            return a.index_select(0, torch.from_numpy(pos).to(dev))

        feed = cupy.asarray  # the array type XGBoost reads device data in; shares the tensor's memory

        def free():
            cupy.get_default_memory_pool().free_all_blocks()  # XGBoost's predictions are returned in CuPy's pool
            torch.cuda.empty_cache()
    else:
        def put(blocks, n: int):
            a = np.concatenate(list(blocks))
            assert len(a) == n
            return a

        def take(a, pos):
            return a[pos]

        def feed(a):
            return a

        def free():
            pass

    def rows(x, idx: np.ndarray):  # the arm's view of rows `idx` of a (memory-mapped) matrix, in chunks
        for s in range(0, len(idx), 1 << 17):
            yield np.ascontiguousarray(view(np.asarray(x[idx[s:s + (1 << 17)]]))[0])

    # Every row any fold trains on, resident once: the trained queries' rows, then their kept copies.
    used_t, used_a = np.flatnonzero(t.keep_t), np.flatnonzero(t.aug_keep)
    ts = time.time()
    resident = put(itertools.chain(rows(t.x_train(), used_t), rows(t.x_aug(), used_a)), len(used_t) + len(used_a))
    free()
    log: dict = {"xgboost": xgb.__version__, "device": device, "resident_s": time.time() - ts, "folds": []}
    X_full = t.x_full()
    qid_f = t.rows_full["qid"].to_numpy()
    fold_f = t.fold_q[qid_f]
    oof = np.full((len(ladder), len(qid_f)), np.nan, np.float32)
    for f in range(FOLDS):
        tf = time.time()
        tr, ag = t.fold_rows(f)
        qids = np.concatenate([qid_t[tr], qid_t[aug_index[ag]] + rank.NON_NP_QID])
        label = np.concatenate([t.label_t[tr], t.label_t[aug_index[ag]]])
        weight = np.concatenate([t.weight_orig_q[qid_t[tr]], t.weight_copy_q[qid_t[aug_index[ag]]]])
        group_w = xgbrank.group_weights(qids, weight)
        params, notes = xgbrank.params_from_lightgbm(lgb_params, group_w, qids=qids, label=label, device=device,
                                                     threads=THREADS)
        pos = np.concatenate([np.searchsorted(used_t, tr), len(used_t) + np.searchsorted(used_a, ag)])
        x = take(resident, pos)
        dtrain = xgb.QuantileDMatrix(feed(x), label=label, qid=qids, weight=group_w, feature_names=view_names,
                                     feature_types=types, enable_categorical=True, max_bin=params["max_bin"],
                                     missing=np.nan, nthread=THREADS)
        del x
        free()  # the gathered rows, before boosting allocates
        build_s = time.time() - tf
        booster = xgb.train(params, dtrain, num_boost_round=arm.rounds)
        booster.save_model(str(out / f"fold{f}.ubj"))
        del booster, dtrain
        free()
        train_s = time.time() - tf - build_s
        print(f"{name}: fold {f} trained ({time.time() - t0:.0f}s: sketch {build_s:.1f}s, boost {train_s:.1f}s)",
              flush=True)
        # The held-out rows scored by the model as saved
        booster = xgb.Booster(model_file=str(out / f"fold{f}.ubj"))
        booster.set_param({"device": device, "nthread": THREADS})
        held = np.flatnonzero(fold_f == f)
        for s in range(0, len(held), 1 << 18):
            part = held[s:s + (1 << 18)]
            xh = put(rows(X_full, part), len(part))
            oof[:, part] = xgbrank.predict_ladder(booster, feed(xh), ladder)
            del xh
        del booster
        free()
        log["folds"].append({"rows": len(label), "groups": len(group_w), "build_s": build_s, "train_s": train_s,
                             "wall_s": time.time() - tf, **notes} | ({} if f else {"params": params}))
    del resident
    free()
    assert not np.isnan(oof).any(), "every shortlist row is scored by its held-out fold"
    if device == "cuda":
        import torch
        log["torch_peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30  # torch's share (resident rows, gathers)
    print(f"{name}: folds trained and scored in {time.time() - t0:.0f}s", flush=True)
    return oof, {"xgb": log}


def fit_set(name: str, t: Training, out: Path, ladder: list[int], t0: float) -> tuple[np.ndarray, dict]:
    """The set ranker (`setrank`) per fold, on the GPU: trained on the fold's training lists and copies (the GBDT
    arms' rows, labels and weights), scoring the held-out fold's full lists at every epoch of `ladder`; each fold's
    model saved as fold<f>.pt."""
    import setrank
    import torch

    arm = t.arm
    net = replace(setrank.Net(), **arm.net)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    view = functools.partial(feature_view, names=t.names, view=arm.features)
    X_train, X_aug, X_full = t.x_train(), t.x_aug(), t.x_full()
    formula_full = t.rows_full["formula"].to_numpy()
    formula_t = formula_full[t.full_row]
    key_full = t.rows_full["mkey"].to_numpy()
    qid_f = t.rows_full["qid"].to_numpy().astype(np.int64)
    label_f = t.rows_full["is_true"].to_numpy()
    fold_f = t.fold_q[qid_f]
    qid_t, aug_index = t.qid_t, t.aug_index
    oof = np.full((len(ladder), len(qid_f)), np.nan, np.float32)
    rng = np.random.default_rng(net.seed)
    log: dict = {"net": asdict(net), "folds": []}

    def rows_of(x, idx: np.ndarray) -> np.ndarray:  # in chunks, so no fold's rows are ever materialised whole
        for s in range(0, len(idx), 1 << 17):
            yield view(np.asarray(x[idx[s:s + (1 << 17)]]))[0]

    for f in range(FOLDS):
        tf = time.time()
        tr, ag = t.fold_rows(f)
        sample = rng.choice(len(tr) + len(ag), size=min(1 << 18, len(tr) + len(ag)), replace=False)
        sample.sort()
        xs = np.concatenate([view(np.asarray(X_train[tr[sample[sample < len(tr)]]]))[0],
                             view(np.asarray(X_aug[ag[sample[sample >= len(tr)] - len(tr)]]))[0]])
        enc = setrank.Encoder(torch.from_numpy(xs).to(dev), net.quantiles)
        del xs
        u_train = torch.cat([setrank.encode_rows(enc, c, dev) for src_x, idx in ((X_train, tr), (X_aug, ag))
                             for c in rows_of(src_x, idx)])
        lists = setrank.build_lists(
            np.concatenate([qid_t[tr], qid_t[aug_index[ag]] + rank.NON_NP_QID]),
            np.concatenate([formula_t[tr], formula_t[aug_index[ag]]]),
            np.concatenate([t.key_t[tr], t.key_t[aug_index[ag]]]),
            np.concatenate([t.label_t[tr], t.label_t[aug_index[ag]]]),
            np.concatenate([t.weight_orig_q[qid_t[tr]], t.weight_copy_q[qid_t[aug_index[ag]]]]), dev)
        held = np.flatnonzero(fold_f == f)
        u_score = torch.cat([setrank.encode_rows(enc, c, dev) for c in rows_of(X_full, held)])
        score = setrank.build_lists(qid_f[held], formula_full[held], key_full[held], label_f[held],
                                    np.ones(len(held)), dev)
        s, model = setrank.train_fold(net, u_train, lists, u_score, score, ladder,
                                      progress=lambda m, f=f: print(f"{name}: fold {f} {m}", flush=True))
        torch.save({"state": model.state_dict(), "edges": enc.edges.cpu(), "net": asdict(net)}, out / f"fold{f}.pt")
        slots = score.index.cpu().numpy()
        on = slots >= 0
        oof[:, held[slots[on]]] = s[:, on]
        log["folds"].append({"lists": len(lists), "score_lists": len(score), "wall_s": time.time() - tf,
                             "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30})
        del u_train, u_score, lists, score, model
        torch.cuda.empty_cache()
    assert not np.isnan(oof).any(), "every shortlist row is scored by its held-out fold"
    log["torch"] = torch.__version__
    return oof, {"set": log}


# ---------------------------------------------------------------------------------------------------- reads


def scores_of(spec: str) -> np.ndarray:
    """An OOF score over the shortlist rows: `ARM@ROUNDS` (a lab arm at a ladder round), `A&B&...@ROUNDS` (the mean
    of several arms' scores: a seed bag), `S2o-nbL` (omni-full's), `prior`, or `stage1` (bench's stage-1 rank_score:
    out of fold on stage 1's own query folds, not the lab's family folds). An arm's rung is always named: a bare
    name once read a fit's last rung (e-m1's 1,500) where the decision was the release rung's (300)."""
    if spec == "S2o-nbL":
        return np.load(str(INCUMBENT) + ".npy")
    if spec == "stage1":
        b = R.bench()
        listed, idx = R.shortlist_index(b)
        out = np.full(pl.read_parquet(LAB / "rows_full.parquet", columns=["qid"]).height, np.nan)
        out[idx] = np.asarray(b.rows["stage1"], np.float64)[listed]
        return out
    if spec == "prior":  # the PubChem popularity prior alone (the board's prior-only probe read .119)
        from casmi.eval.report import prior_score
        return pl.read_parquet(R.assemble(NET), columns=["pc_literature", "pc_patents", "pc_synonyms", "pc_n_cids"]
                               ).select(prior_score().cast(pl.Float64).fill_null(-1.0)).to_series().to_numpy()
    name, _, k = spec.partition("@")
    if not k.isdigit():
        raise ValueError(f"{spec}: an arm is read at a named rung, ARM@ROUNDS (e.g. e-m1:mk@300)")
    if "&" in name:
        return np.mean([scores_of(f"{a}@{k}") for a in name.split("&")], axis=0)
    ladder = json.loads((LAB / "arms" / name / "fit.json").read_text())["ladder"]
    oof = np.load(LAB / "arms" / name / "oof.npy", mmap_mode="r")
    if int(k) not in ladder:
        raise ValueError(f"{spec}: {name}'s ladder is {ladder}")
    return np.asarray(oof[ladder.index(int(k))], dtype=np.float64)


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


@functools.cache
def read_base(scope: str = "all") -> tuple:
    """What every read shares, loaded once per process: the bench, the shortlist's bench rows, the scope mask, the
    non-canonical true drawings (as bench rows) and the query table (pool, class, family, truth membership, stratum
    `unit`, pool x class `cell`, obscurity weight `w_obs`)."""
    b = R.bench()
    listed, idx = R.shortlist_index(b)
    flags = row_flags()
    keep = np.ones(flags.height, bool) if scope == "all" else flags["known"].to_numpy()
    other_true = flags["is_true"].to_numpy() & ~canonical_truth()
    other_bench = R.to_bench(b, other_true.astype(float), listed, idx) == 1
    q = pl.read_parquet(LAB / "queries.parquet").select("qid", "pool", "cls", "family", "trainable")
    member = flags.filter("is_true").group_by("qid").agg(truth_member=pl.col("member").any())
    q = q.join(member, on="qid", how="left", maintain_order="left").with_columns(
        pl.col("truth_member").fill_null(False))
    q = q.join(pl.read_parquet(PEAKS, columns=["qid", "peaks"]), on="qid", how="left", validate="1:1",
               maintain_order="left")
    if q["peaks"].null_count():
        raise ValueError(f"{PEAKS}: {q['peaks'].null_count()} lab queries without a peak stratum")
    q = q.with_columns(unit=pl.col("pool") + pl.when("truth_member").then(pl.lit("·member")).otherwise(pl.lit("·non")),
                       cell=pl.col("pool") + "/" + pl.col("cls"))
    # Obscurity weights (query_weights at OBSCURITY 1, the training weights' importance part), mean 1 within each
    # pool x class; e180 1. At these weights the popularity prior alone predicts the board's prior-only probe (.1195,
    # kaggle ABLATIONS "C2 obscurity calibration"): the mixes below are read under them.
    w = query_weights(read_queries(DATA / "splits/queries.parquet"), pl.read_parquet(R.S2 / "popularity.parquet"),
                      pools={"np": 1.0, "pub": 1.0})
    q = q.join(w, on="qid", how="left", maintain_order="left").with_columns(
        w_obs=(pl.col("w") / pl.col("w").mean().over("pool", "cls")).fill_null(1.0)).drop("w")
    return b, listed, idx, keep, other_bench, q.drop("qid")


def per_query(specs: list[str], fuse: bool = True, scope: str = "all") -> pl.DataFrame:
    """Per query RR for each score: best-of-spellings raw (`s`) and + 2q (`s+2q`), and one-representative + 2q
    (`s+2q~1`); with the query's pool, class, family, truth NP membership and stratum label (`unit`: pool and
    membership). `scope` "known" ranks among known rows only (others unscored; a truth that is not known is a
    miss)."""
    b, listed, idx, keep, other_bench, q = read_base(scope)
    scores = {}
    for s in specs:
        x = R.to_bench(b, np.where(keep, scores_of(s), np.nan), listed, idx)
        scores[s] = x
        if fuse:
            scores[f"{s}+2q"] = R.fuse_q(b, x)
            # fused with every drawing present (the fusion is within (query, formula)), then read at one drawing
            scores[f"{s}+2q~1"] = np.where(other_bench, np.nan, scores[f"{s}+2q"])
    return pl.concat([query_rr(b, scores, "all"), q], how="horizontal")


# The board's class mix (kaggle's posterior, C1 .22 / C2 .55 / C3 .19 of .96), np and pub equally; board14w puts the
# board posterior's e180-like share (.14 [.08, .23], kaggle 8bfad7a) on e180's classes (no C1 there). Lead (10abf0c0,
# under d119b47): boardw picks among arms that pass the guards; board14w is reported and never decides.
BOARD_MIX = {c: v / 0.96 for c, v in {"C1": 0.22, "C2": 0.55, "C3": 0.19}.items()}
BOARDW = {f"{p}/{c}": w / 2 for c, w in BOARD_MIX.items() for p in ("np", "pub")}
BOARD14W = {k: 0.86 * v for k, v in BOARDW.items()} | {"e180/C2": 0.14 * 0.55 / 0.74, "e180/C3": 0.14 * 0.19 / 0.74}


def mixes(e180: bool) -> dict[str, dict[str, float]]:
    return {"boardw": BOARDW} | ({"board14w": BOARD14W} if e180 else {})


def mix_mean(x: np.ndarray, per: pl.DataFrame, mix: dict[str, float]) -> float:
    """The cell-weighted mean of per-query `x`, each pool x class cell's mean under the obscurity weights."""
    cell, w = per["cell"].to_numpy(), per["w_obs"].to_numpy()
    return float(sum(wc * np.average(x[cell == c], weights=w[cell == c]) for c, wc in mix.items()))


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


E180_LOOKS = LAB / "e180_looks.jsonl"  # every read that showed e180 (the lead's e180 budget: ABLATIONS)


PEAK_UNITS = ("·single", "·multi")  # peak strata: reported beside the populations, never in the guard or the mixes


def units(per: pl.DataFrame, e180: bool = False) -> dict[str, np.ndarray]:
    """The read's populations (query masks): each pool x truth NP membership, then each pool x class within it.
    Never pooled across them (common.md, "No board proxy"). e180 is held out of selection: shown only when asked.
    Then each pool that has single-peak queries split by peak stratum (`pool·single`, `pool·multi`): visible, not
    filtered, and not gating (a handful of queries; `guard` skips them)."""
    out = {}
    for u in ("np·member", "np·non", "pub·member", "pub·non", *(("e180·non",) if e180 else ())):
        out[u] = (per["unit"] == u).to_numpy()
    for p in ("np", "pub", *(("e180",) if e180 else ())):
        for c in ("C1", "C2", "C3"):
            out[f"{p}/{c}"] = ((per["pool"] == p) & (per["cls"] == c)).to_numpy()
        if ((per["pool"] == p) & (per["peaks"] == "single")).any():
            for k in PEAK_UNITS:
                out[p + k] = ((per["pool"] == p) & (per["peaks"] == k[1:])).to_numpy()
    return {k: m for k, m in out.items() if m.any()}


def log_e180(specs: list[str], why: str) -> None:
    with E180_LOOKS.open("a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "specs": specs, "why": why}) + "\n")


def read(specs: list[str], ref: str, draws: int = 2000, scope: str = "all", e180: str | None = None) -> dict:
    """Each spec against `ref`, per population: mean RR and the paired delta with its 95% family-bootstrap interval,
    for raw, + 2q and the one-representative + 2q read. e180 (and so the guard) only with `e180`, the reason for the
    look, which is logged (E180_LOOKS)."""
    allspecs = list(dict.fromkeys([ref, *specs]))
    per = per_query(allspecs, scope=scope)
    fam = per["family"].to_numpy()
    res: dict = {"ref": ref, "scope": scope, "units": {}}
    if e180:
        log_e180(allspecs, e180)
    for u, m in units(per, bool(e180)).items():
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
    res["mixes"] = {}
    cell, qw = per["cell"].to_numpy(), per["w_obs"].to_numpy()
    for name, mix in mixes(bool(e180)).items():
        r = ref + "+2q"
        others = [s + "+2q" for s in allspecs if s != ref]
        val = {c: mix_mean(per[c].to_numpy(), per, mix) for c in [r, *others]}
        m = np.isin(cell, list(mix))
        if others:
            delta = per.select(others).to_numpy()[m] - per[r].to_numpy()[m][:, None]
            boot = cluster_boot(delta, cell[m], fam[m], mix, draws, qw=qw[m])
            val |= {f"vs {r}": {o: [val[o] - val[r], *np.quantile(boot[:, j], (0.025, 0.975)).tolist()]
                               for j, o in enumerate(others)}}
        res["mixes"][name] = val
    res["guard"] = guard(res)
    if any(gate_of(s) == "cuda" for s in allspecs):
        res["cuda_rerun"] = cuda_rerun()
    return res


# One CUDA rerun of g-m1@300 (`_g-m1-perfold`: the same binned sets, parameters and weights) read against g-m1@300.
# CUDA training is not deterministic, and the family bootstrap resamples queries, not the learner, so every read
# involving a CUDA fit carries this term beside its interval (ABLATIONS, "the one-fold-at-a-time CUDA fit, and CUDA's
# run-to-run noise in board units"): about .01 boardw, up to .035 on the C1 cells.
CUDA_RERUN = LAB / "diag/perfold_read.json"


def cuda_rerun() -> dict[str, dict[str, float]]:
    """Per unit and mix, per read ("", "+2q", "+2q~1"), |Δ| between the two CUDA fits of one computation."""
    r = json.loads(CUDA_RERUN.read_text())
    ref, spec = r["ref"], "_g-m1-perfold@300"
    out = {u: {s: abs(row[f"vs {ref}{s}"][spec + s][0]) for s in ("", "+2q", "+2q~1")} for u, row in r["units"].items()}
    return out | {m: {"+2q": abs(v[f"vs {ref}+2q"][spec + "+2q"][0])} for m, v in r["mixes"].items()}


GUARD_REFS = {"cpu": "e-inc@600", "cuda": "g-inc@600", "xgb": "x-inc@600"}  # the incumbent recipe with e180 in training, per learner:
# the guard gates against it (lead, 2654bacc)
TRANSFER_REF = "inc@600"  # the held-out-e180 incumbent: the same bars, reported as a transfer diagnostic, not a gate
GUARD_E180_C2, GUARD_ANY = -0.010, -0.015  # lead's guard (ABLATIONS, "the concrete guard")


def gate_of(spec: str) -> str:
    """The `GUARD_REFS` key of the incumbent that gates `spec`'s arms: GBDT arms the incumbent on their own learner
    ("cpu" or "cuda" for LightGBM, "xgb" for XGBoost), set-ranker arms the CPU incumbent (e-inc: the recipe they must
    beat); a bag mixing them is refused, except XGBoost with CPU LightGBM (gated as CPU). omni-full's S2o-nbL is a CPU fit."""
    if spec == "S2o-nbL":
        return "cpu"
    kind = {"set": lambda a: "cpu", "xgb": lambda a: "xgb", "gbdt": lambda a: a.device}
    found = {kind[arm_of(a).learner](arm_of(a)) for a in spec.partition("@")[0].split("&")}
    if found == {"cpu", "xgb"}:  # the cross-learner bag (both deterministic): gated as the CPU recipe it averages
        return "cpu"
    if len(found) != 1:
        raise ValueError(f"{spec}: a bag mixes learners")
    return found.pop()


def trains_e180(spec: str) -> bool:
    """Whether the arms of `spec` (`ARM@R`, a bag `A&B@R`) train on e180; a bag mixing the two setups is refused."""
    if spec == "S2o-nbL":
        return False
    found = {"e180" in arm_of(a).pools for a in spec.partition("@")[0].split("&")}
    if len(found) != 1:
        raise ValueError(f"{spec}: a bag mixes e180-trained and held-out arms")
    return found.pop()


def guard(res: dict) -> dict:
    """Per arm, the lead's guard on the + 2q best-of deltas (point estimates): e180 C2 no worse than GUARD_E180_C2,
    and no population or pool x class worse than GUARD_ANY. Against a GUARD_REFS incumbent it is the gate, for arms
    on that incumbent's learner; against TRANSFER_REF (e180 held out of both fits) the same bars read as the transfer
    diagnostic; empty against any other ref."""
    gate_refs = set(GUARD_REFS.values())
    if res["ref"] not in gate_refs | {TRANSFER_REF} or "e180·non" not in res["units"]:
        return {}
    kind = "gate" if res["ref"] in gate_refs else "transfer"
    out = {}
    for spec in res["units"]["e180·non"][f"vs {res['ref']}+2q"]:
        arm_spec = spec.removesuffix("+2q")
        if trains_e180(arm_spec) != (kind == "gate"):
            continue  # the gate compares e180-trained arms with e-inc, the transfer read held-out arms with inc
        if gate_of(arm_spec) != gate_of(res["ref"]):
            continue  # each LightGBM learner against its own incumbent; the set ranker against e-inc
        d = {u: row[f"vs {res['ref']}+2q"][spec][0] for u, row in res["units"].items() if not u.endswith(PEAK_UNITS)}
        worst = min(d, key=d.get)
        e = d.get("e180/C2", 0.0)
        out[spec] = {"kind": kind, "pass": e >= GUARD_E180_C2 and d[worst] >= GUARD_ANY, "e180_C2": e,
                     "worst": [worst, d[worst]]}
    return out


NP_PUB = ("np·member", "np·non", "pub·member", "pub·non")


def order(res: dict, sd: dict[str, float]) -> list[dict]:
    """The lead's ordering rule for a shortlist (97482475; an ordering device, never a board estimate), over the arms
    of a gate read (`read` against a GUARD_REFS incumbent with e180):
    1. only arms that pass every per-population guard qualify;
    2. an arm at least as good as another on every np/pub population (within one seed SD, `sd` per population, of the
       mean RR, + 2q best-of) and better on at least one (by more than one SD) dominates it;
    3. only among arms that no qualifying arm dominates does boardw break the tie.
    Returns the qualifying arms in order, each with what dominates it and its boardw tie-break value."""
    ref = res["ref"] + "+2q"
    rr = {u: res["units"][u]["rr"] for u in NP_PUB}
    passing = [a for a, g in res["guard"].items() if g["kind"] == "gate" and g["pass"]]
    bw = res["mixes"]["boardw"]

    def dominates(a: str, b: str) -> bool:
        ge = all(rr[u][a] >= rr[u][b] - sd[u] for u in NP_PUB)
        gt = any(rr[u][a] > rr[u][b] + sd[u] for u in NP_PUB)
        return ge and gt

    field = passing + [ref]  # the reference qualifies by definition: an arm must beat it to ship
    out = [{"arm": a, "dominated_by": [b for b in field if b != a and dominates(b, a)], "boardw": bw[a]} for a in field]
    return sorted(out, key=lambda r: (len(r["dominated_by"]) > 0, -r["boardw"]))


def show(res: dict) -> None:
    rerun = res.get("cuda_rerun", {})
    if rerun:
        print("CUDA fit in this read. (rerun x) is |Δ| between two fits of the same CUDA computation, a noise term the "
              "interval does not contain: about .01 on boardw, up to .035 on the C1 cells. It is one draw of that "
              "noise, not a bound, so a small value in one unit is not reassurance. A single-run CUDA delta near it "
              "is not a result.")

    def band(unit: str, suffix: str) -> str:
        b = rerun.get(unit, {}).get(suffix)
        return "" if b is None else f"  (rerun {b:.3f})"

    for u, row in res["units"].items():
        print(f"== {u} (n={row['n']})")
        for k, v in row["rr"].items():
            suffix = "+2q~1" if k.endswith("~1") else "+2q" if k.endswith("+2q") else ""
            d = row.get(f"vs {res['ref']}{suffix}", {}).get(k)
            ds = "" if d is None else f"  {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]{band(u, suffix)}"
            print(f"   {k:30s} {v:.4f}{ds}")
    for name, val in res.get("mixes", {}).items():
        role = "picks among guard passers" if name == "boardw" else "reported, never decides"
        print(f"== {name} (+2q, obscurity-weighted; {role})")
        for k, v in val.items():
            if k.startswith("vs "):
                continue
            d = val.get(f"vs {res['ref']}+2q", {}).get(k)
            print(f"   {k:30s} {v:.4f}" + ("" if d is None else f"  {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]"
                                                   + band(name, "+2q")))
    for spec, g in res.get("guard", {}).items():
        label = "GUARD" if g["kind"] == "gate" else "TRANSFER (diagnostic)"
        print(f"{label} {spec:30s} {'PASS' if g['pass'] else 'FAIL'}  e180/C2 {g['e180_C2']:+.4f}  "
              f"worst {g['worst'][0]} {g['worst'][1]:+.4f}")


def curve(arms: list[str], scope: str = "all", read_as: str = "+2q", e180: str | None = None) -> pl.DataFrame:
    """RR (`read_as`: "+2q" best-of, "+2q~1" one-representative, "" raw) at every ladder round of each arm, per
    population."""
    specs = []
    for a in arms:
        ladder = json.loads((LAB / "arms" / a / "fit.json").read_text())["ladder"]
        specs += [f"{a}@{k}" for k in ladder]
    per = per_query(specs, scope=scope)
    if e180:
        log_e180(specs, e180)
    us = units(per, bool(e180))
    out = []
    for sp in specs:
        a, _, k = sp.partition("@")
        v = per[sp + read_as].to_numpy()
        out.append({"arm": a, "rounds": int(k)} | {u: float(v[m].mean()) for u, m in us.items()}
                   | {n: mix_mean(v, per, mix) for n, mix in mixes(bool(e180)).items()})
    return pl.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("prep", "variant", "restack", "bin", "fit", "plan", "read", "curve"))
    ap.add_argument("arms", nargs="*")
    ap.add_argument("--ref", default="S2o-nbL")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--scope", default="all", choices=("all", "known"))
    ap.add_argument("--e180", metavar="WHY", help="read: show e180 (and the guard), logging the reason")
    ap.add_argument("--neighbour", type=Path, help="variant: replacement neighbour-analog table")
    ap.add_argument("--extra", type=Path, help="variant: a component's scores (qid, ik14, score columns)")
    ap.add_argument("--extra-train", type=Path, help="variant: the component's training copy")
    ap.add_argument("--columns", nargs="+", help="variant: only these of the component's score columns")
    ap.add_argument("--parent", default="", help="variant, restack: the full-matrix variant an additive one stacks on "
                    "(default: the base)")
    ap.add_argument("--raw", action="store_true", help="variant, with --parent: the component's columns enter as they "
                    "are, without stage 2's six relativisations")
    ap.add_argument("--replace", action="store_true",
                    help="variant: the component's columns overwrite stage 2's same-named native scores")
    ap.add_argument("--read-as", default="+2q", choices=("+2q", "+2q~1", ""), help="curve: which read")
    args = ap.parse_args()
    if args.stage == "prep":
        prep()
    elif args.stage == "variant":  # lab.py variant NAME [--neighbour P] [--extra P [--extra-train P] [--columns C..]]
        (name,) = args.arms
        if args.replace and args.extra is None:
            ap.error("--replace takes the component's --extra")
        if args.parent:
            if args.extra is None or args.replace or args.neighbour:
                ap.error("--parent takes an additive --extra (no --replace, no --neighbour)")
            prep_columns(name, args.extra, args.extra_train, args.columns, args.parent, args.raw)
        else:
            prep(name, args.neighbour, args.extra, args.extra_train, args.columns, args.replace)
    elif args.stage == "restack":  # lab.py restack VARIANT... [--parent P]: an existing additive variant, own columns
        for name in args.arms:
            restack(name, args.parent)
    elif args.stage == "bin":  # lab.py bin ARM...: a GPU arm's binned sets, on the CPU, before its fit's lease
        for a in args.arms:
            bin_sets(a)
    elif args.stage == "fit":
        for a in args.arms:
            fit(a)
    elif args.stage == "plan":  # lab.py plan ARM: "<device> <predicted wall s>" (queue.sh)
        for name in args.arms:
            arm = arm_of(name)
            print("cuda" if arm.learner != "gbdt" else arm.device, round(predicted_wall(arm)))
    elif args.stage == "curve":
        c = curve(args.arms, args.scope, args.read_as, args.e180)
        with pl.Config(tbl_rows=200, tbl_cols=30, tbl_width_chars=300, float_precision=4):
            print(c)
        if args.out:
            c.write_parquet(args.out)
    else:
        res = read(args.arms, args.ref, scope=args.scope, e180=args.e180)
        show(res)
        if args.out:
            args.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
