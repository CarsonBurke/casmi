"""Learned candidate ranking: LightGBM lambdarank over per-candidate evidence.

Two stages share this module. Stage 1 ranks every retrieved and generated candidate with cheap
evidence (database priors, formula-level aggregates, inverse-model scores) and keeps the top K per
query; stage 2 adds the expensive scores (forward likelihood) on that shortlist. Library and spectral-analog
evidence (`casmi.eval.library`, `casmi.analogs`) is cheap enough for stage 1.

Evidence is made comparable across queries by query-relative transforms: for every score, its gap
to the query's best and its percentile within the query; for formula-level evidence, aggregates
over the candidate's same-formula group (the formula is usually far better determined than the
structure, and isomer-level evidence should be read relative to it).

Training uses the eval queries with GroupKFold by query; reported numbers are out-of-fold.
The candidate pool (retrieved plus generated, `casmi.eval.pool`) is built once. Queries are
weighted as in the headline (`casmi.eval.report.query_weights`: pool-balanced within each class,
classes at the test mix, unseen queries reweighted toward the popularity and library coverage of
structures without public spectra), over the training pools (`--train-pools`, default `TRAIN_POOLS`:
the headline pools; adding `e180`, test-instrument spectra of synthetic chemistry, costs 0.024).

Every eval C1/C2 truth is a COCONUT/LOTUS member, while a share `NON_NP_SHARE` of the hidden test's are
not (`casmi.eval.report`). Out of fold, each query is also scored with its truths' NP-database annotations
cleared (`as_non_np`; `rank_score_non_np`), which the headline mixes in. `--non-np-share f` trains on the
same mixture: each query with a member truth also enters training as a cleared copy, in its own fold,
the two sharing the query's weight as (1 - f, f).

Stage 2 (`--rerank`, a stage-1 `--out`): the stage-1 shortlist (`shortlist`) is ranked again with all the
evidence, the expensive scores included, and placed above the rest of each query in stage-1 order (which
MRR@25 never reaches). Its features are relative to the shortlist. The shortlist depends only on each
query's own out-of-fold stage-1 scores and stage 2 keeps stage 1's folds; the stage-1 scores themselves
are not features, as those of a training query came from boosters that saw the held-out fold.

Folds are a split of query identities, not of a table's positions: `query_folds` splits the queries of
the table it is given, so dropping one query reassigns about half the others. A ranked table therefore
carries each query's `fold`, and stage 2 takes the split from its stage-1 table (`ranked_folds`), which
holds every query, rather than from its shortlist. An explicit `--fold-map` (qid, fold) fixes the split
for any subset of its queries. Each `--out` has a receipt beside it (`casmi.receipt`: its inputs, fold
map, settings and code). `--model-out` saves each finished fold immediately and marks complete inference
ensembles with a validated manifest. An identical fit resumes retained folds; a different receipt refuses
reuse. `--model-only --model-out DIR` omits OOF scoring entirely; `--no-report` retains the OOF table and
omits optional metric/bootstrap reports. Weights and OOF tables are committed before optional reporting.

Threads: polars sizes its pool from `POLARS_MAX_THREADS` when it is imported (default: the CPUs this process
may run on), and LightGBM takes the same count (`PARAMS`), so that variable sets both. The folds train
concurrently on a share of the threads each: every boosting iteration runs many short parallel regions, each
waiting for its slowest thread, so on a loaded machine one team of all threads stalls on whichever is
descheduled (24 threads trained 100x slower than 5 teams of 4). Training is deterministic and col-wise, so the
boosters depend only on the threads per fold: on the full pool, a different count moves leaf values in their
last bits (prediction differences ~1e-15).

    uv run python -m casmi.rank --scores data/eval/scores/inv_base.parquet --out data/eval/ranked.parquet
    uv run python -m casmi.rank --scores ... data/eval/scores/fwd.parquet --rerank data/eval/ranked.parquet \
        --out data/eval/ranked_s2.parquet
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, process_time

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi.data.splits import CLASS_MIX
from casmi.eval.report import (
    NON_NP_SHARE,
    TRAIN_POOLS,
    bootstrap,
    headlines,
    prior_score,
    query_weights,
    report,
    truth_popularity,
)
from casmi.generate.editprior import EDIT_SCORES
from casmi.metric import MAX_RANK
from casmi.queries import read_queries
from casmi.ranker_artifact import RankerArtifact, load_boosters
from casmi.receipt import receipt, write

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["qid", "ik14"]  # a candidate; pools and their score tables are sorted by it
# Pool columns no feature reads: its SMILES and annotation strings alone are several GB.
POOL_UNREAD = {"smiles", "coconut_id", "np_superclass", "np_class", "edit_name", "lib_mol_id"}

PRIOR_COUNTS = ("pc_literature", "pc_patents", "pc_synonyms", "pc_n_cids", "coconut_organisms", "lotus_organisms",
                "seed_organisms", "seed_literature", "guided_seed_literature")
FLAGS = ("in_pubchem", "in_coconut", "in_lotus", "in_library", "generated", "guided")
# Scores where larger is better, relativised within each query (and within the formula group).
SCORES = ("prior", "inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max", "fwd_ll", "fwd_ll_mean", "fwd_explained", "fwd_matched", "fwd_entsim", "fwd_ll_b3", "fwd_score", "fwd_readout", "comb_readout", "omni_score", "omni_novel_bonus", "lib_sim_max", "lib_sim_mean",
          "lib_frag_max", "ana_max", "ana_wmean", "ana_t1", "ana_tmax5", "tana_max", "tana_wmean", "tana_t1",
          "env_ratio", "env_np", "env_np_min", "env_seen", *(c for c in EDIT_SCORES if c.endswith("_g")))  # `casmi.envprior.ENV_SCORES`
# What the query's spectra are like (the same on each of its candidates), read as they are: through
# interactions, they let stage 2 weigh the forward scores by the spectrum (kept peaks per spectrum, spectra,
# entropy and largest share of the peak weights).
SPECTRUM_CONTEXT = ("spec_peaks", "spec_n", "spec_entropy", "spec_top")
# Scores of a query rather than a candidate (`casmi.omni.score`: the probability that the truth is not
# among the known candidates), read unrelativised; under a model's name as `SCORES` are.
QUERY_SCORES = ("omni_p_novel",)
# The flags of a known structure: in a database or the library. A candidate with none is novel (generated only).
KNOWN = ("in_pubchem", "in_coconut", "in_lotus", "in_library")
# A critic's `omni_score` (`casmi.critic.score`) on the novel candidates alone (`novel_only`): the one name the
# training table (`casmi.critic.score --novel`) and the test-time path (`casmi.submit.rerank`) give it.
NOVEL_SCORE = "omni_novel_bonus"
EDIT_KINDS = ("attach", "detach", "redox", "move")
# NPClassifier pathways (COCONUT); a structure can carry several.
PATHWAYS = ("Alkaloids", "Amino acids and Peptides", "Carbohydrates", "Fatty acids", "Polyketides",
            "Shikimates and Phenylpropanoids", "Terpenoids")
CATEGORICAL = ("edit_kind", "guided_kind")
# What a candidate has because it is a COCONUT/LOTUS member, with its value for a structure in neither:
# the databases' annotations (np_likeness and np_pathway are COCONUT's), and being reached by generation,
# whose seeds are members only (`casmi.generate.pipeline`; 76 % of member truths are also generated, 4.5 %
# of non-member truths). Not undone: isomers generated from the truth itself as a seed. Features read these
# only per candidate or per (qid, formula) group, which `clear_np` relies on.
NP_DB = {"in_coconut": False, "in_lotus": False, "np_likeness": None, "coconut_organisms": None,
         "coconut_collections": None, "lotus_organisms": None, "np_pathway": None,
         "generated": False, "n_routes": 0, "edit_kind": None, "edit_name": None,
         "seed_np_likeness": None, "seed_organisms": None, "seed_literature": None,
         "edit_prec_np": None, "site_prec_np": None,
         # Curated metabolite/NP databases (`casmi.data.curated`): 0.1-0.4 % of non-member truths are in each.
         "in_hmdb": False, "in_chebi": False, "in_lipidmaps": False, "in_npatlas": False}
NON_NP_QID = 1 << 24  # added to a query's qid for its cleared training copy


def known() -> pl.Expr:
    """Whether a candidate is a known structure (`KNOWN`; a missing flag counts as unset)."""
    return pl.any_horizontal(pl.col(c).fill_null(False) for c in KNOWN)


def novel_only(score: str) -> pl.Expr:
    """`score` on the novel candidates, null on the known ones: a score that can order a query's generated
    candidates without disturbing those that priors and library evidence already decide."""
    return pl.when(~known()).then(pl.col(score))


def feature_exprs(cands: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, pl.Expr]]:
    """`cands` with the columns the feature expressions read, and those expressions by feature name (`features`)."""
    df = cands
    for c in ("edit_kind", "np_pathway"):
        if c not in df.columns:
            df = df.with_columns(pl.lit(None, pl.String).alias(c))
    if "generated" not in df.columns:
        df = df.with_columns(generated=pl.lit(False))

    exprs: dict[str, pl.Expr] = {}

    def add(name: str, expr: pl.Expr) -> None:
        exprs[name] = expr.alias(name)

    for c in PRIOR_COUNTS:
        if c in df.columns:
            add(f"log_{c}", pl.col(c).cast(pl.Float64).fill_null(0).log1p())
    for c in FLAGS:
        if c in df.columns:
            add(c, pl.col(c).cast(pl.Float64))
    for c in ("np_likeness", "seed_np_likeness", "n_routes", "ana_s1", "tana_s1", "tana_c1", "guided_sim",
              "guided_routes", *SPECTRUM_CONTEXT):
        if c in df.columns:
            add(c, pl.col(c).cast(pl.Float64))
    # NP-seeded plausibility disappears for a cleared truth. Read it per candidate: query-relative
    # transforms would change all rivals, violating clear_np's formula-local augmentation contract.
    for c in df.columns:
        base = c.rsplit(".", 1)[-1]
        if base in EDIT_SCORES and base.endswith("_np"):
            add(c, pl.when(pl.col("generated")).then(pl.col(c).cast(pl.Float64).fill_nan(None)))
    # Query-level scores (the same for every candidate of a query, so read as they are, not relativised).
    for c in df.columns:
        if c.rsplit(".", 1)[-1] in QUERY_SCORES:
            add(c, pl.col(c).cast(pl.Float64).fill_nan(None))
    ppm = (pl.col("mono") - pl.col("query_mass")) / pl.col("query_mass") * 1e6
    add("ppm", ppm)
    add("abs_ppm", ppm.abs())
    add("query_mass", pl.col("query_mass"))
    add("n_cands", pl.len().over("qid").cast(pl.Float64).log1p())
    add("n_formulas", pl.col("formula").n_unique().over("qid").cast(pl.Float64))
    add("formula_isomers", pl.len().over("qid", "formula").cast(pl.Float64).log1p())
    add("formula_share", pl.len().over("qid", "formula") / pl.len().over("qid"))
    add("formula_literature", pl.col("pc_literature").cast(pl.Float64).fill_null(0).sum().over("qid", "formula").log1p())
    add("formula_np", (pl.col("in_coconut") | pl.col("in_lotus")).cast(pl.Float64).sum().over("qid", "formula").log1p())
    add("formula_library", pl.col("in_library").cast(pl.Float64).sum().over("qid", "formula"))

    # The combined prior, relativised like the model scores.
    df = df.with_columns(prior_score().alias("prior"))
    # Scores of further models arrive as `{model}.{score}` (`load_scores`) and are relativised the same way.
    # A missing score (null, or NaN from older score tables) stays missing: polars ranks NaN above every
    # number, which would give an unscored candidate the query's best percentile.
    scored = [c for c in df.columns if c.rsplit(".", 1)[-1] in SCORES]
    df = df.with_columns(pl.col(c).cast(pl.Float64).fill_nan(None) for c in scored)
    for c in sorted(scored, key=lambda c: (SCORES.index(c.rsplit(".", 1)[-1]), c)):
        x = pl.col(c)
        if c != "prior":
            add(c, x)
        add(f"{c}_gap", x - x.max().over("qid"))
        add(f"{c}_pct", x.rank("average").over("qid") / pl.len().over("qid"))
        add(f"{c}_fgap", x - x.max().over("qid", "formula"))
        add(f"{c}_fmax_gap", x.max().over("qid", "formula") - x.max().over("qid"))
        add(f"{c}_fmean", x.mean().over("qid", "formula"))
    # Agreement of the models: each score's within-query percentile averaged over the models carrying it.
    for base in SCORES:
        members = [c for c in scored if c.rsplit(".", 1)[-1] == base]
        if len(members) > 1:
            add(f"ens_{base}_pct", pl.mean_horizontal(pl.col(c).rank("average").over("qid")
                                                      / pl.len().over("qid") for c in members))
    # Fixed encodings, so codes agree between training and test-time feature tables.
    add("edit_kind", pl.col("edit_kind").cast(pl.Enum(EDIT_KINDS)).to_physical().cast(pl.Float64))
    if "guided_kind" in df.columns:  # spectrum-guided products (`casmi.generate.guided`), seeded from any source
        add("guided_kind", pl.col("guided_kind").cast(pl.Enum(EDIT_KINDS)).to_physical().cast(pl.Float64))
    for i, pathway in enumerate(PATHWAYS):
        add(f"pathway_{i}", pl.col("np_pathway").str.contains(pathway, literal=True).cast(pl.Float64))
    return df, exprs


def features(cands: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """Feature table (aligned with `cands`) and the feature column names.

    Needs qid, formula, query_mass and whatever evidence columns exist; missing evidence is skipped.
    """
    df, exprs = feature_exprs(cands)
    return df.select("qid", *[e.cast(pl.Float32) for e in exprs.values()]), list(exprs)


def np_features(cands: pl.DataFrame) -> list[str]:
    """The features of `cands` that read an NP-database annotation (`NP_DB`), those `as_non_np` can change."""
    return [n for n, e in feature_exprs(cands.head(0))[1].items() if NP_DB.keys() & set(e.meta.root_names())]


def named_scores(scores: pl.DataFrame, name: str | None) -> pl.DataFrame:
    """Score columns of one model, renamed `{name}.{score}` when `name` is given: an ensemble's further
    models, whose features `features` builds alongside the unnamed model's."""
    if name is None:
        return scores
    return scores.rename({c: f"{name}.{c}" for c in scores.columns if c not in ("qid", "ik14")})


def read_rows(path: Path | str, columns: list[str] | None = None, rows: np.ndarray | None = None,
              span: int = 1 << 20) -> pl.DataFrame:
    """`columns` (None: all) of a parquet table at the positions `rows` (None: all; in file order, each once), read a
    run of whole row groups of about `span` rows at a time, so a large table is never held whole for a few of its
    rows. (A streaming `with_row_index().filter(is_in)` held 11 GB to gather 88k rows of a 41.5M-row pool.)"""
    lf = pl.scan_parquet(path)
    if columns is not None:
        lf = lf.select(columns)
    if rows is None:
        return lf.collect()
    import pyarrow.parquet as pq

    rows = np.unique(np.asarray(rows, np.int64))
    meta = pq.ParquetFile(path).metadata
    ends = np.cumsum([meta.row_group(g).num_rows for g in range(meta.num_row_groups)], dtype=np.int64)
    if len(rows) and (rows[0] < 0 or rows[-1] >= (ends[-1] if len(ends) else 0)):
        raise IndexError(f"{path}: rows outside 0..{int(ends[-1]) if len(ends) else 0}")
    starts = np.r_[0, ends[:-1]]
    parts = [lf.slice(0, 0).collect()]
    i = 0
    while i < len(rows):
        lo = int(starts[np.searchsorted(ends, rows[i], "right")])  # the group holding the next row
        hi = int(ends[min(np.searchsorted(ends, lo + span, "left"), len(ends) - 1)])  # whole groups, ~`span` rows
        j = int(np.searchsorted(rows, hi, "left"))
        parts.append(lf.slice(lo, hi - lo).collect()[rows[i:j] - lo])
        i = j
    return pl.concat(parts)


def read_pool(path: Path, columns: list[str] | None = None, rows: np.ndarray | None = None) -> pl.DataFrame:
    """`columns` (None: those features read) of a pool's candidates (`casmi.eval.pool`; sorted by qid, ik14)
    at the positions `rows` (None: all)."""
    pool = read_rows(path, columns or [c for c in pl.read_parquet_schema(path) if c not in POOL_UNREAD], rows)
    q, k = pl.col("qid"), pl.col("ik14")
    assert pool.select(((q > q.shift()) | ((q == q.shift()) & (k > k.shift()))).slice(1).all(ignore_nulls=False)).item(), \
        f"{path} is not sorted by unique (qid, ik14)"
    return pool


def load_scores(spec: str, keys: pl.DataFrame | None = None, rows: np.ndarray | None = None) -> pl.DataFrame:
    """A score table given as `path` or `name=path` (`named_scores`). With `rows`, only those rows when the
    table holds the candidates `keys` (qid, ik14) in their order, as the score tables of a pool do."""
    name, _, path = spec.rpartition("=")
    if rows is not None and not pl.read_parquet(path, columns=KEYS).equals(keys):
        rows = None
    return named_scores(read_rows(path, rows=rows), name or None)


def aligned(cands: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    """`cands` left-joined with `scores` on (qid, ik14), without the join when both hold the same candidates
    in the same order (the score tables of a pool) and share no other column: `scores`' columns are stacked
    alongside."""
    if not set(cands.columns) & set(scores.columns) - set(KEYS) and cands.select(KEYS).equals(scores.select(KEYS)):
        return cands.hstack(scores.drop(KEYS))
    return cands.join(scores, on=KEYS, how="left", maintain_order="left")


def shortlist(top: int, score: str = "rank_score") -> pl.Expr:
    """Stage 2's candidates: each query's `top` by the stage-1 `score`, as at test time. The cleared
    copy (`as_non_np`) is reranked over the same rows: its truth enters even where its own stage-1 score
    would have left it out, which matters only when stage 2 lifts it from beyond `top` into the top
    MAX_RANK."""
    return pl.col(score).rank("ordinal", descending=True).over("qid") <= top


def stage2_shortlist(pool: Path, rerank: Path, top: int) -> tuple[pl.DataFrame, np.ndarray]:
    """Stage 2's view of the full pool: what the truths' popularity and the report need, with the stage-1
    table's scores, and the mask of its shortlist (the top `top` per query by stage 1)."""
    full = read_pool(pool, columns=[*KEYS, "is_true", *prior_score().meta.root_names()])
    full = aligned(full, read_rows(rerank, [*KEYS, "rank_score", "rank_score_non_np"]))
    short = full.select(shortlist(top))["rank_score"].to_numpy()
    # The metric keys the report reads (`tie_counts`), for the rows that can take a slot above a truth: the shortlist
    # (stage 2 lifts it above every other row, so a truth off it ranks beyond MAX_RANK while it holds that many keys:
    # it does, as a shortlist shorter than MAX_RANK is the whole query), the truths, and the rows at or above their
    # truth by the prior, which is not lifted.
    prior = prior_score().cast(pl.Float64).fill_nan(None).fill_null(-float("inf"))
    above = full.select(pl.col("is_true") | (prior >= prior.filter(pl.col("is_true")).max().over("qid"))).to_series()
    rows = np.flatnonzero(short | above.fill_null(False).to_numpy())
    return with_pool_keys(full, pool, rows), short


def with_pool_keys(cands: pl.DataFrame, pool: Path, rows: np.ndarray, at: np.ndarray | None = None) -> pl.DataFrame:
    """`cands`, the rows of `pool` at positions `at` (None: all, in order), with their metric keys (`mkey`, which
    `casmi.eval.report.tie_counts` reads) on the positions `rows` (ascending; indices into `cands`) and null on the
    rest, which then count as rivals of their own. Keys are the pool's `mkey` if it has one, else those of its SMILES,
    resolved once here through the key cache (`casmi.eval.candidates.metric_keys`)."""
    from casmi.eval.candidates import metric_keys

    at = rows if at is None else at[rows]
    if "mkey" in pl.read_parquet_schema(pool):
        values = read_rows(pool, ["mkey"], at)["mkey"].cast(pl.String)
    else:
        smiles = read_rows(pool, ["smiles"], at)["smiles"]
        keys = metric_keys(smiles.drop_nulls().unique().to_list(), 8)
        values = smiles.to_frame().join(keys, on="smiles", how="left", maintain_order="left")["key"]
    return cands.with_columns(pl.Series("mkey", dtype=pl.String).extend_constant(None, cands.height).scatter(rows, values))


def above_shortlist(stage1: np.ndarray, short: np.ndarray, stage2: np.ndarray, bound: float | None = None) -> np.ndarray:
    """`stage1` with the `short` rows' scores replaced by `stage2`, lifted above every other row of their
    query (which keep their stage-1 order). `bound`: the largest |stage-1 score| of the whole table when
    `stage1` holds only some of its rows (`shortlist_view`), so that the lift, and with it every value
    (ties from rounding included), is the whole table's. A non-finite score would put a shortlisted row
    among (or below) the rows the view drops, so the view requires finite ones."""
    assert bound is None or np.isfinite(stage2).all() and np.isfinite(bound), "shortlist_view needs finite scores"
    lift = 2 * max(float(np.abs(stage1).max()) if bound is None else bound, float(np.abs(stage2).max())) + 1
    out = stage1 - lift
    out[short] = stage2 + lift
    return out


def above_stage1(stage1: pl.DataFrame, short: np.ndarray, oof: np.ndarray, oof_non_np: np.ndarray,
                 bounds: dict[str, float] | None = None) -> pl.DataFrame:
    """`stage1` (with its `rank_score`, `rank_score_non_np`) with stage 2's `oof` and `oof_non_np` on the
    `short` rows (`above_shortlist`; `bounds` per score, from `shortlist_view`)."""
    return stage1.with_columns(pl.Series(c, above_shortlist(stage1[c].to_numpy(), short, x, None if bounds is None else bounds[c]))
                               for c, x in (("rank_score", oof), ("rank_score_non_np", oof_non_np)))


def shortlist_view(full: pl.DataFrame, short: np.ndarray) -> tuple[pl.DataFrame, np.ndarray, dict[str, float]]:
    """The rows of `full` (`stage2_shortlist`) that stage 2's ranking metrics read, with their shortlist mask
    and the whole table's `above_stage1` bounds: the shortlist and the true rows (and every row of a query
    whose shortlist is shorter than MAX_RANK). Stage 2 lifts the shortlist above every other row, so a truth
    off it ranks below the whole shortlist, beyond MAX_RANK, whatever the other rows score:
    `above_stage1(view, view_short, oof, oof_non_np, bounds)` gives every query's RR (and rank up to MAX_RANK)
    exactly as on `full`, so every metric of `casmi.eval.report` (to the rounding of its sums), at a few percent
    of the rows. Rows keep their order, so stage 2's scores index the view's shortlist as they do `full`'s."""
    on = pl.col("short")
    keep = (full.select("qid", "is_true", short=pl.Series(short))
            .select(on | pl.col("is_true") | (on.sum().over("qid") < MAX_RANK)).to_series().to_numpy())
    bounds = {c: float(np.abs(full[c].to_numpy()).max()) for c in ("rank_score", "rank_score_non_np")}
    return full.filter(keep), short[keep], bounds


def contenders(cands: pl.DataFrame, scores: list[str]) -> pl.DataFrame:
    """The rows of `cands` that its ranking metrics (`casmi.eval.report`) read for `scores`: the true ones and
    those scored at least as high as their query's best true one by some score (`true_ranks` counts no
    other), so the metrics are those of `cands` at a fraction of the work."""
    def score(c: str) -> pl.Expr:  # as `true_ranks` reads it
        return pl.col(c).cast(pl.Float64).fill_nan(None).fill_null(-float("inf"))

    best = (score(c).filter(pl.col("is_true")).max().over("qid") for c in scores)
    return cands.filter(pl.col("is_true") | pl.any_horizontal(score(c) >= b for c, b in zip(scores, best, strict=True)))


def as_non_np(cands: pl.DataFrame) -> pl.DataFrame:
    """`cands` with the true structures' NP-database annotations cleared: the same queries had their
    truths been PubChem compounds outside COCONUT and LOTUS (popularity and spectra unchanged)."""
    truth = pl.col("is_true")
    return cands.with_columns(pl.when(truth).then(pl.lit(v, cands.schema[c])).otherwise(pl.col(c)).alias(c)
                              for c, v in NP_DB.items() if c in cands.columns)


def member_truth_queries(cands: pl.DataFrame) -> np.ndarray:
    """Queries with a true structure in PubChem and COCONUT or LOTUS: those `as_non_np` changes."""
    member = (pl.col("in_coconut") | pl.col("in_lotus")).fill_null(False) & pl.col("in_pubchem").fill_null(False)
    return np.unique(cands.select(pl.col("qid").filter(pl.col("is_true") & member)).to_series().to_numpy())


def query_bounds(qids: np.ndarray, size: int = 1 << 17) -> np.ndarray:
    """Complete-query block boundaries for candidates sorted by qid."""
    starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
    return np.r_[starts[np.unique(starts // size, return_index=True)[1]], len(qids)]


def feature_blocks(cands: pl.DataFrame, names: list[str], select: np.ndarray | None = None, size: int = 1 << 17):
    """Yields (row positions in `cands`, those rows, their features `names` as a matrix) for the rows `select`
    (a mask of whole queries; None: all), about `size` rows of `cands` (sorted by qid) at a time. Features
    are query-relative, so blocks are exact, and the full feature table of a large pool (~100 float columns
    per candidate) is never held at once; polars also computes them fastest in blocks of about this size."""
    bounds = query_bounds(cands["qid"].to_numpy(), size)
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        rows, block = np.arange(a, b), cands.slice(a, b - a)
        if select is not None:
            rows, block = rows[select[a:b]], block.filter(pl.Series(select[a:b]))
        if len(rows):
            yield rows, block, features(block)[0].select(names).to_numpy(writable=True)


def clear_np(block: pl.DataFrame, x: np.ndarray, member: np.ndarray, names: list[str], cleared: list[str]) -> np.ndarray:
    """Turns `x`, the features `names` of `block`, into those of `as_non_np(block)` on the queries `member` (a
    mask of whole queries), and returns the rows it may have changed. NP-database annotations enter features
    only per candidate or per (qid, formula) group, so only the truths' formula groups change, and only in
    the features reading them (`cleared`, `np_features`)."""
    group = member & block.select(pl.col("is_true").any().over("qid", "formula")).to_series().to_numpy()
    rows = np.flatnonzero(group) if cleared else np.zeros(0, np.int64)
    if len(rows):
        after = features(as_non_np(block.filter(pl.Series(group))))[0].select(cleared).to_numpy()
        x[np.ix_(rows, [names.index(c) for c in cleared])] = after
    return rows


PARAMS = {
    "objective": "lambdarank",
    "metric": "map",
    "eval_at": [25],
    "lambdarank_truncation_level": 25,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "num_threads": pl.thread_pool_size(),
    "deterministic": True,
    "force_col_wise": True,
}


# Feature families read from the query's spectra: candidate-vs-spectrum scores in every relativised form, the
# spectra's own context, and the measured precursor's mass error for the candidate's formula (`ppm`). `guided_sim`
# is the guided seed's similarity to the query's best Stage-1 candidates, so it is spectrum-derived too. Every other
# candidate feature is prior knowledge about the candidate (databases, popularity, NP annotations, generation
# routes, environment, how populated its formula is). `QUERY_SHAPE` features are constant within a query, so a
# ranking objective reads them only through interactions; `MEMBERSHIP` says which databases list the candidate.
SPECTRAL = ("inv_", "xe_", "joint_", "fwd_", "comb_readout", "omni_", "lib_sim_", "lib_frag_", "ana_", "tana_", "spec_")
SPECTRAL_NAMES = ("guided_sim", "ppm", "abs_ppm")
QUERY_SHAPE = ("query_mass", "n_cands", "n_formulas")
MEMBERSHIP = ("in_pubchem", "in_coconut", "in_lotus", "in_library", "generated")
SHAPE_BLOCKS = ("both", "spectral", "none")


@dataclass(frozen=True)
class Factorization:
    """How `factorized_constraints` splits the features: `shared` names enter both blocks, and the query-shape
    features enter `shape` = both blocks, the spectral block alone, or neither (LightGBM then never splits on them,
    so the booster keeps its feature contract but ignores them)."""
    shared: tuple[str, ...] = ()
    shape: str = "both"

    def __post_init__(self) -> None:
        if self.shape not in SHAPE_BLOCKS:
            raise ValueError(f"shape block must be one of {SHAPE_BLOCKS}, not {self.shape!r}")
        if set(self.shared) & set(QUERY_SHAPE):
            raise ValueError("query-shape features are placed by `shape`, not shared")


SPLIT = Factorization()


def factorized_constraints(names: list[str], how: Factorization = SPLIT) -> list[list[int]]:
    """LightGBM `interaction_constraints` splitting the features `names` into a spectral-evidence block
    (`SPECTRAL` prefixes, `SPECTRAL_NAMES`) and a prior block (the rest), with `how.shared` in both and the
    query-shape features where `how.shape` puts them. Every tree then reads one block, so the score is a spectral
    term plus a prior term: the prior can shift a candidate but cannot gate how spectral evidence is read, and a
    test-time change of prior moves only its own term."""
    unknown = set(how.shared) - set(names)
    if unknown:
        raise ValueError(f"cannot share unknown features: {sorted(unknown)}")
    shape = [i for i, n in enumerate(names) if n in QUERY_SHAPE]
    shared = [i for i, n in enumerate(names) if n in how.shared]
    spectral = [i for i, n in enumerate(names)
                if n not in QUERY_SHAPE and n not in how.shared and (n.startswith(SPECTRAL) or n in SPECTRAL_NAMES)]
    prior = [i for i in range(len(names)) if i not in shape and i not in shared and i not in spectral]
    if not spectral or not prior:
        raise ValueError("factorizing needs both spectral and prior features")
    spectral_shape = shape if how.shape in ("both", "spectral") else []
    prior_shape = shape if how.shape == "both" else []
    return [sorted(spectral + shared + spectral_shape), sorted(prior + shared + prior_shape)]


def _dataset(x: np.ndarray, names: list[str], label: np.ndarray, qids: np.ndarray, weight: np.ndarray,
             params: dict) -> lgb.Dataset:
    """The constructed training set (rows grouped by query, in qid order), its raw rows freed."""
    _, sizes = np.unique(qids, return_counts=True)
    return lgb.Dataset(x, label=label, group=sizes, weight=weight, feature_name=names,
                       categorical_feature=[c for c in CATEGORICAL if c in names], params=params).construct()


def parse_mix(specs: list[str]) -> dict[str, float]:
    """`C1=.. C2=.. C3=..` as a class mix."""
    mix = {c: float(v) for c, v in (s.split("=") for s in specs)}
    assert set(mix) == set(CLASS_MIX), f"need a share for each of {sorted(CLASS_MIX)}: {specs}"
    return mix


def query_folds(n_queries: int, folds: int, seed: int = 0) -> np.ndarray:
    """The fold of each of a table's `n_queries` queries (in qid order), as `fit_oof` splits them when
    given no fold map; a stacked model's out-of-fold scores use the same split."""
    return np.random.default_rng(seed).permutation(n_queries) % folds


def fold_table(qids: np.ndarray, folds: int, seed: int = 0) -> pl.DataFrame:
    """The (qid, fold) split `query_folds` makes of the queries `qids` (sorted, unique)."""
    assert (np.diff(qids) > 0).all(), "fold_table needs sorted unique qids"
    return pl.DataFrame({"qid": qids, "fold": query_folds(len(qids), folds, seed)}).cast({"qid": pl.UInt32, "fold": pl.Int8})


def folds_of(qids: np.ndarray, fold_map: pl.DataFrame, folds: int) -> np.ndarray:
    """The fold of each of `qids` (one per row, repeats allowed) by identity in `fold_map` (qid, fold): a subset
    of its queries keeps their split. The map must split into exactly `folds` folds."""
    if fold_map["qid"].n_unique() != fold_map.height:
        raise ValueError("a fold map needs one row per query")
    if fold_map["fold"].min() < 0 or fold_map["fold"].max() >= folds or fold_map["fold"].n_unique() != folds:
        raise ValueError(f"the fold map's folds are not 0..{folds - 1}")
    sorted_ids = len(qids) == 0 or (qids[1:] >= qids[:-1]).all()
    if sorted_ids:
        starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]]) if len(qids) else np.empty(0, np.intp)
        uq = qids[starts]
    else:
        uq, qi = np.unique(qids, return_inverse=True)
    fold = (pl.DataFrame({"qid": uq}).cast({"qid": fold_map["qid"].dtype})
            .join(fold_map.select("qid", "fold"), on="qid", how="left", maintain_order="left")["fold"])
    if fold.null_count():
        raise ValueError(f"{fold.null_count()} queries are missing from the fold map")
    values = fold.to_numpy().astype(np.int64)
    if sorted_ids:
        return np.repeat(values, np.diff(np.r_[starts, len(qids)]))
    return values[qi]


def read_fold_map(path: Path) -> pl.DataFrame:
    """A (qid, fold) parquet, typed and ordered as `fold_table` makes one (so equal splits digest equally)."""
    return pl.read_parquet(path, columns=["qid", "fold"]).cast({"qid": pl.UInt32, "fold": pl.Int8}).sort("qid")


def ranked_folds(path: Path, folds: int, seed: int = 0) -> pl.DataFrame:
    """The (qid, fold) split of a ranked table (an `--out`): its `fold` column; for a table written before
    ranked tables carried one, the split `fit_oof` made of its queries with these `folds` and `seed`."""
    lf = pl.scan_parquet(path)
    if "fold" in lf.collect_schema():
        split = (lf.group_by("qid").agg(n=pl.col("fold").n_unique(), fold=pl.col("fold").first())
                 .sort("qid").collect(engine="streaming"))
        if (split["n"] > 1).any():
            raise ValueError(f"{path}: a query has rows in more than one fold")
        return split.select("qid", "fold").cast({"qid": pl.UInt32, "fold": pl.Int8})
    return fold_table(lf.select("qid").unique().sort("qid").collect(engine="streaming")["qid"].to_numpy(), folds, seed)


def write_ranked(cands: pl.DataFrame, folds: pl.DataFrame, n_folds: int, out: Path, made: dict) -> None:
    """A ranked table (qid, ik14, is_true, rank_score, rank_score_non_np) with each query's `fold` to `out`, and
    the receipt `made` (`casmi.receipt.receipt`) beside it; the old receipt goes first, so a table never sits
    beside another table's receipt."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".receipt.json").unlink(missing_ok=True)
    cands = cands.select("qid", "ik14", "is_true", "rank_score", "rank_score_non_np")
    fold = pl.Series("fold", folds_of(cands["qid"].to_numpy(), folds, n_folds).astype(np.int8))
    tmp = out.with_suffix(".tmp.parquet")
    cands.with_columns(fold).write_parquet(tmp)
    tmp.replace(out)
    write(out.with_suffix(".receipt.json"), made)


def fit_boosters(cands: pl.DataFrame, queries: pl.DataFrame, folds: int = 5, rounds: int = 600,
            params: dict | None = None, seed: int = 0, max_neg: int | None = 2000,
            drop: tuple[str, ...] = (), pools: dict[str, float] = TRAIN_POOLS,
            non_np_share: float = 0.0, hard_neg: int = 0, hard_by: str = "inv_mean",
            popularity: pl.DataFrame | None = None,
            class_mix: dict[str, float] = CLASS_MIX,
            fold_map: pl.DataFrame | None = None,
            artifact: RankerArtifact | None = None,
            train_folds: tuple[int, ...] | None = None,
            factorize: Factorization | None = None,
            scratch: Path | None = None,
            sample_out: Path | None = None) -> list[lgb.Booster | None]:
    """Fit the per-fold boosters, saving each completed fold before any optional scoring.

    Folds split queries; training uses only queries whose true structure is among the candidates, with
    at most `max_neg` random negatives per query plus its `hard_neg` best by `hard_by` (the competitors
    that matter: a random sample of thousands is mostly ones no model ranks high). Features are computed
    on the full lists first, so query-relative features are unaffected. Every candidate is scored. `drop` leaves features out;
    `pools` weights the pools (queries of other pools are not trained on, only scored) and `class_mix` the
    classes (`query_weights`). With
    `non_np_share` f, member-truth training queries also enter as cleared copies at weight f, the
    originals keeping 1 - f. `popularity` (`truth_popularity`) defaults to that of `cands`; a shortlist
    passes its full candidate set's, so query weights do not depend on which truths it kept. `fold_map`
    (qid, fold; `ranked_folds`) gives each query its fold by identity; without one the queries of `cands`
    are split by `query_folds`. The caller supplying `artifact` must bind its receipt to the exact
    candidate/query data, fold map, fit settings, code and numeric library versions; this function
    cannot establish input provenance from a pre-existing artifact alone.

    `train_folds` trains only those of the pending folds (each saved to `artifact`, which it requires) and leaves
    the ensemble incomplete, so one fit can be spread over several bounded invocations of the same receipt; the
    boosters of untrained folds are returned as None. Each fold keeps its thread share (`num_threads // folds`),
    so the boosters are those of a single invocation. `factorize` fits spectral-evidence and prior trees apart
    as it describes (`factorized_constraints`).
    With `scratch`, store the sampled matrices on disk and construct one fold at a time.
    LightGBM receives the same contiguous rows in the same order.
    With `sample_out`, publish sampled rows for a separate training process.
    """
    wall, cpu = monotonic(), process_time()
    if folds < 2 or rounds < 1:
        raise ValueError("ranker fitting needs at least two folds and a positive round count")

    def progress(message: str) -> None:
        print(f"ranker {message}; wall={monotonic() - wall:.1f}s process_cpu={process_time() - cpu:.1f}s", flush=True)

    assert cands["qid"].is_sorted()
    params = {**PARAMS, **(params or {}), "seed": seed}
    names = features(cands.head(0))[1]
    unknown = set(drop) - set(names)
    assert not unknown, f"cannot drop unknown features: {sorted(unknown)}"
    names = [n for n in names if n not in drop]
    if factorize is not None:
        params["interaction_constraints"] = factorized_constraints(names, factorize)
    if artifact is not None and (artifact.folds != folds or artifact.features != names):
        raise ValueError("ranker artifact does not match the fit's folds/features")
    boosters = [None] * folds if artifact is None else [artifact.load_fold(f) for f in range(folds)]
    if train_folds is not None and (artifact is None or not set(train_folds) <= set(range(folds))):
        raise ValueError(f"train_folds needs an artifact and fold indices in 0..{folds - 1}")
    pending = [f for f in range(folds) if boosters[f] is None and (train_folds is None or f in train_folds)]
    progress(f"fit start: {len(pending)}/{folds} folds to train, {len(cands)} candidates, {len(names)} features")
    if not pending and train_folds is not None:
        progress("requested folds already trained")
        return boosters
    if not pending:
        artifact.complete()
        progress("inference ensemble already complete")
        return boosters
    cleared = [n for n in np_features(cands) if n in names]
    qids = cands["qid"].to_numpy()
    assert qids.max() < NON_NP_QID
    label = cands["is_true"].cast(pl.Int32).to_numpy()
    popularity = truth_popularity(cands) if popularity is None else popularity
    w = dict(query_weights(queries, popularity, pools=pools, class_mix=class_mix).iter_rows())
    # Per query (`uq`, `qi` its index per row): fold, weight, whether trained on, whether its truth is a member.
    starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
    uq = qids[starts]
    qi = np.repeat(np.arange(len(uq), dtype=np.int32), np.diff(np.r_[starts, len(qids)]))
    fold = query_folds(len(uq), folds, seed) if fold_map is None else folds_of(uq, fold_map, folds)
    weight = np.array([w.get(q, 0.0) for q in uq.tolist()])
    trained = np.isin(uq, list(w)) & (np.bincount(qi, label == 1, len(uq)) > 0)
    member = np.isin(uq, member_truth_queries(cands))
    copied = member & trained & (non_np_share > 0)
    weight_copy = non_np_share * weight
    weight[copied] *= 1 - non_np_share
    keep = trained[qi]
    if max_neg is not None:
        # Random rank of each negative within its query; keep the first max_neg.
        rng = np.random.default_rng(seed)
        bounds = query_bounds(qids)
        for a, b in zip(bounds[:-1], bounds[1:], strict=True):
            random = pl.DataFrame({"q": qids[a:b], "r": rng.random(b - a)})
            sampled = random.select(pl.col("r").rank("ordinal").over("q")).to_series().to_numpy() <= max_neg
            if hard_neg:
                hard = cands.slice(a, b - a).select(pl.col(hard_by).rank("ordinal", descending=True).over("qid"))
                sampled |= hard.to_series().to_numpy() <= hard_neg
            keep[a:b] &= (label[a:b] == 1) | sampled

    # Gather training rows and cleared copies from the features of their full queries.
    train_rows, aug_rows = np.flatnonzero(keep), np.flatnonzero(keep & copied[qi])
    temp = TemporaryDirectory(prefix=".rank-matrices-", dir=scratch) if scratch is not None or sample_out is not None else None

    def matrix(name: str, length: int) -> np.ndarray:
        shape = (length, len(names))
        if temp is None or length == 0:
            return np.empty(shape, dtype=np.float32)
        return np.lib.format.open_memmap(Path(temp.name) / name, dtype=np.float32, mode="w+", shape=shape)

    x = matrix("original.npy", len(train_rows))
    aug_x = matrix("cleared.npy", len(aug_rows))
    progress(f"sampled {len(x)} rows and {len(aug_x)} cleared copies, candidates {cands.estimated_size('gb'):.2f} GB")
    n = n_aug = 0
    for rows, block, m in feature_blocks(cands, names, trained[qi]):
        xk = m[keep[rows]]
        x[n:n + len(xk)] = xk
        n += len(xk)
        copy = copied[qi[rows]]
        if copy.any():
            clear_np(block, m, copy, names, cleared)
            xa = m[keep[rows] & copy]
            aug_x[n_aug:n_aug + len(xa)] = xa
            n_aug += len(xa)
    assert n == len(train_rows) and n_aug == len(aug_rows)

    # Concurrent folds on a share of the threads each (see the module docstring).
    fold_params = {**params, "num_threads": max(1, params["num_threads"] // folds)}
    train_folds_for_row, aug_folds_for_row = fold[qi[train_rows]], fold[qi[aug_rows]]
    del fold
    if sample_out is not None:
        if artifact is None or temp is None:
            raise ValueError("sampled matrices require the bound ranker artifact")
        stage = Path(temp.name)
        for name, feature, rows, q_offset, weights, source_folds in (
            ("original", x, train_rows, 0, weight, train_folds_for_row),
            ("cleared", aug_x, aug_rows, NON_NP_QID, weight_copy, aug_folds_for_row),
        ):
            if isinstance(feature, np.memmap):
                feature.flush()
            else:
                np.save(stage / f"{name}.npy", feature, allow_pickle=False)
            np.savez(stage / f"{name}-rows.npz", label=label[rows],
                     qid=qids[rows].astype(np.int64) + q_offset, weight=weights[qi[rows]], fold=source_folds)
        del x, aug_x, feature
        from casmi.receipt import file_digest

        write(stage / "manifest.json", {"contract": file_digest(artifact.path / "contract.json"),
                                         "rounds": rounds, "params": fold_params,
                                         "outputs": {p.name: file_digest(p) for p in stage.iterdir()}})
        if sample_out.exists():
            raise FileExistsError(sample_out)
        stage.rename(sample_out)
        temp.cleanup()
        return boosters

    def fit_dataset(f: int) -> lgb.Dataset:
        tr = np.flatnonzero(train_folds_for_row != f)
        aug = np.flatnonzero(aug_folds_for_row != f)
        if temp is None:
            values = np.concatenate([x[tr], aug_x[aug]])
        else:
            values = matrix("fold.npy", len(tr) + len(aug))
            start = 0
            for source, selected in ((x, tr), (aug_x, aug)):
                for step in range(0, len(selected), 1 << 16):
                    chunk = selected[step:step + (1 << 16)]
                    values[start:start + len(chunk)] = source[chunk]
                    start += len(chunk)
            values.flush()
        rows, added = train_rows[tr], aug_rows[aug]
        dataset = _dataset(values, names, np.concatenate([label[rows], label[added]]),
                           np.concatenate([qids[rows].astype(np.int64), qids[added].astype(np.int64) + NON_NP_QID]),
                           np.concatenate([weight[qi[rows]], weight_copy[qi[added]]]), fold_params)
        if temp is not None:
            del values
            (Path(temp.name) / "fold.npy").unlink()
        return dataset

    def train_fold(f: int, dataset: lgb.Dataset) -> lgb.Booster:
        def checkpoint(env) -> None:
            iteration = env.iteration + 1
            if iteration % max(1, min(100, rounds)) == 0 or iteration == rounds:
                progress(f"fold {f} iteration {iteration}/{rounds}")

        booster = lgb.train(fold_params, dataset, num_boost_round=rounds, callbacks=[checkpoint])
        if artifact is not None:
            artifact.save_fold(f, booster)
        progress(f"fold {f} complete" + (" and saved" if artifact is not None else ""))
        return booster

    if temp is None:
        datasets = [fit_dataset(f) for f in pending]
        del x, aug_x
        progress("training datasets constructed")
        with ThreadPoolExecutor(folds) as pool:
            for f, booster in zip(pending, pool.map(train_fold, pending, datasets), strict=True):
                boosters[f] = booster
    else:
        with temp:
            for f in pending:
                progress(f"constructing dataset for fold {f}")
                boosters[f] = train_fold(f, fit_dataset(f))
            del x, aug_x
    if artifact is not None and all(b is not None for b in boosters):
        artifact.complete()
        progress("inference ensemble complete")
    else:
        progress(f"folds {pending} trained; ensemble incomplete")
    return boosters


def fit_sampled(samples: Path, artifact: RankerArtifact) -> None:
    """Construct and train the pending LightGBM folds concurrently, each from its own on-disk matrix, without the
    candidate frame resident. Each fold keeps the sampled thread share (`fit_boosters`' `num_threads // folds`), so
    the boosters are a sequential fit's, as on the in-memory path."""
    import json

    from casmi.receipt import file_digest

    spec = json.loads((samples / "manifest.json").read_text())
    if spec["contract"] != file_digest(artifact.path / "contract.json"):
        raise ValueError("sampled ranker rows belong to another fit")
    for name, digest in spec["outputs"].items():
        if file_digest(samples / name) != digest:
            raise ValueError(f"sampled ranker input changed: {name}")
    x, cleared = (np.load(samples / f"{name}.npy", mmap_mode="r") for name in ("original", "cleared"))
    with np.load(samples / "original-rows.npz") as a, np.load(samples / "cleared-rows.npz") as b:
        originals, copies = [{name: f[name] for name in f.files} for f in (a, b)]
    pending = [fold for fold in range(artifact.folds) if artifact.load_fold(fold) is None]
    print(f"ranker saved samples: {len(x)} original and {len(cleared)} cleared, {artifact.folds} folds, "
          f"pending {pending}", flush=True)

    def fit(fold: int) -> None:
        sels = [np.flatnonzero(meta["fold"] != fold) for meta in (originals, copies)]
        with TemporaryDirectory(dir=samples.parent, prefix=".rank-fold-") as temp:
            values = np.lib.format.open_memmap(Path(temp) / "values.npy", dtype=np.float32, mode="w+",
                                               shape=(sum(map(len, sels)), len(artifact.features)))
            start = 0
            for source, selection in zip((x, cleared), sels, strict=True):
                for offset in range(0, len(selection), 1 << 16):
                    slab = selection[offset:offset + (1 << 16)]
                    values[start:start + len(slab)] = source[slab]
                    start += len(slab)
            columns = {name: np.concatenate([meta[name][sel] for meta, sel in zip((originals, copies), sels, strict=True)])
                       for name in ("label", "qid", "weight")}
            dataset = _dataset(values, artifact.features, columns["label"], columns["qid"], columns["weight"],
                               spec["params"])
            del columns, values
        print(f"ranker fold {fold} dataset constructed", flush=True)
        artifact.save_fold(fold, lgb.train(spec["params"], dataset, num_boost_round=spec["rounds"]))
        print(f"ranker fold {fold} complete and saved", flush=True)

    if pending:
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(fit, pending))  # LightGBM releases the GIL; a fold's error is raised here
    artifact.complete()


def score_oof(cands: pl.DataFrame, boosters: list[lgb.Booster], *, seed: int = 0,
              fold_map: pl.DataFrame | None = None, num_threads: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Score each query with its held-out booster, as measured and with its truths' NP features cleared."""
    wall, cpu = monotonic(), process_time()
    if not cands["qid"].is_sorted():
        raise ValueError("OOF scoring needs candidates sorted by qid")
    if not boosters:
        raise ValueError("OOF scoring needs a nonempty ranker ensemble")
    folds = len(boosters)
    names = boosters[0].feature_name()
    if any(b.feature_name() != names for b in boosters):
        raise ValueError("ranker folds have inconsistent features")
    qids = cands["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]]) if len(qids) else np.empty(0, np.intp)
    uq = qids[starts]
    counts = np.diff(np.r_[starts, len(qids)])
    qi = np.repeat(np.arange(len(uq), dtype=np.int32), counts)
    fold = query_folds(len(uq), folds, seed) if fold_map is None else folds_of(uq, fold_map, folds)
    member = np.isin(uq, member_truth_queries(cands))
    cleared = [n for n in np_features(cands) if n in names]
    num_threads = PARAMS["num_threads"] if num_threads is None else num_threads
    print(f"ranker OOF scoring start: {len(cands)} candidates", flush=True)

    def score(rows: np.ndarray, m: np.ndarray, out: np.ndarray) -> None:
        """The feature rows `m` (of `rows`) scored by the booster of their query's held-out fold."""
        for f in range(folds):
            sel = fold[qi[rows]] == f
            if sel.any():
                out[rows[sel]] = boosters[f].predict(m[sel], num_threads=num_threads)

    # Every candidate scored, and again with its query's truths cleared where that changes its features.
    oof = np.full(len(cands), -np.inf)
    oof_non_np = oof.copy()
    for rows, block, m in feature_blocks(cands, names):
        score(rows, m, oof)
        oof_non_np[rows] = oof[rows]
        changed = clear_np(block, m, member[qi[rows]], names, cleared)
        score(rows[changed], m[changed], oof_non_np)
    print(f"ranker OOF scoring complete; wall={monotonic() - wall:.1f}s "
          f"process_cpu={process_time() - cpu:.1f}s", flush=True)
    return oof, oof_non_np


def fit_oof(cands: pl.DataFrame, queries: pl.DataFrame, folds: int = 5, rounds: int = 600,
            params: dict | None = None, seed: int = 0, max_neg: int | None = 2000,
            drop: tuple[str, ...] = (), pools: dict[str, float] = TRAIN_POOLS,
            non_np_share: float = 0.0, hard_neg: int = 0, hard_by: str = "inv_mean",
            popularity: pl.DataFrame | None = None, class_mix: dict[str, float] = CLASS_MIX,
            fold_map: pl.DataFrame | None = None,
            artifact: RankerArtifact | None = None,
            factorize: Factorization | None = None) -> tuple[np.ndarray, np.ndarray, list[lgb.Booster]]:
    """Fit the ranker and compute its OOF scores; use fit_boosters for inference export alone."""
    boosters = fit_boosters(cands, queries, folds, rounds, params, seed, max_neg, drop, pools,
                            non_np_share, hard_neg, hard_by, popularity, class_mix, fold_map, artifact,
                            factorize=factorize)
    oof, non_np = score_oof(cands, boosters, seed=seed, fold_map=fold_map,
                           num_threads=(params or {}).get("num_threads"))
    return oof, non_np, boosters


def save_boosters(boosters: list[lgb.Booster], out: Path, made: dict) -> None:
    """Export already fitted boosters, with their caller-supplied training receipt."""
    if not boosters:
        raise ValueError("cannot export an empty ranker ensemble")
    artifact = RankerArtifact(out, made, len(boosters), boosters[0].feature_name())
    for i, booster in enumerate(boosters):
        artifact.save_fold(i, booster)
    artifact.complete()


def predict(model_dir: Path, cands: pl.DataFrame, held_out: np.ndarray | None = None, *,
            num_threads: int | None = None) -> np.ndarray:
    """Test-time score: the mean of the fold boosters' predictions (each was trained on 4/5 of the
    eval queries; averaging them is a bagged ensemble). `held_out` (per row: the fold that held out its
    query, or -1 for a query no fold trained on) scores an eval query by its held-out booster alone, its
    out-of-fold score (`score_oof`), and the other rows by the mean. `num_threads` gives
    LightGBM an explicit CPU budget for prediction."""
    boosters = load_boosters(model_dir)
    x, names = features(cands)
    expected = boosters[0].feature_name()
    missing = set(expected) - set(names)
    assert not missing, f"features missing at test time: {sorted(missing)}"
    m = x.select(expected).to_numpy()
    kwargs = {} if num_threads is None else {"num_threads": num_threads}
    if held_out is None:
        return np.mean([b.predict(m, **kwargs) for b in boosters], 0)
    if len(held_out) != len(m) or held_out.min(initial=-1) < -1 or held_out.max(initial=-1) >= len(boosters):
        raise ValueError(f"held-out folds must be one per row, in -1..{len(boosters) - 1}")
    out = np.empty(len(m))
    for fold in np.unique(held_out):
        rows = held_out == fold
        out[rows] = (boosters[fold].predict(m[rows], **kwargs) if fold >= 0
                     else np.mean([b.predict(m[rows], **kwargs) for b in boosters], 0))
    return out


def importance(boosters: list[lgb.Booster]) -> pl.DataFrame:
    names = boosters[0].feature_name()
    gain = np.mean([b.feature_importance("gain") for b in boosters], 0)
    return pl.DataFrame({"feature": names, "gain": gain / gain.sum()}).sort("gain", descending=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval/pool.parquet")
    ap.add_argument("--scores", nargs="*", default=[],
                    help="(qid, ik14, score columns) parquet files, as path or name=path (an ensemble's further models)")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--out", type=Path, help="OOF ranked table (required unless --model-only)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=600)
    ap.add_argument("--max-neg", type=int, default=2000)
    ap.add_argument("--model-out", type=Path, default=None, help="directory for resumable, receipt-bound inference weights")
    ap.add_argument("--model-only", action="store_true", help="export inference weights; skip OOF scoring and reports")
    ap.add_argument("--no-report", action="store_true", help="write OOF scores without optional metric/bootstrap reports")
    ap.add_argument("--hard-neg", type=int, default=0, help="also train on each query's best negatives by --hard-by")
    ap.add_argument("--hard-by", default="inv_mean")
    ap.add_argument("--drop", nargs="*", default=[], help="feature names to leave out (ablations)")
    ap.add_argument("--train-pools", nargs="*", default=[f"{p}={w:g}" for p, w in TRAIN_POOLS.items()],
                    help="training pool weights as pool=weight (pools left out are not trained on)")
    ap.add_argument("--non-np-share", type=float, default=NON_NP_SHARE,
                    help="weight of the training copies whose truths are outside the NP databases")
    ap.add_argument("--class-mix", nargs=3, default=[f"{c}={v:g}" for c, v in CLASS_MIX.items()],
                    help="training weight of each class as C1=.. C2=.. C3=..")
    ap.add_argument("--rerank", type=Path, default=None, help="stage 2 over this stage-1 table's shortlist")
    ap.add_argument("--top", type=int, default=500, help="stage-2 shortlist size per query")
    ap.add_argument("--train-folds", type=int, nargs="+", default=None,
                    help="train only these folds into --model-out and stop (the ensemble stays incomplete); "
                         "rerun without it to resume the rest and score")
    ap.add_argument("--factorize", action="store_true",
                    help="fit spectral-evidence and prior features in separate trees (factorized_constraints)")
    ap.add_argument("--factor-shared", nargs="*", default=[],
                    help="with --factorize: features in both blocks (e.g. the MEMBERSHIP features)")
    ap.add_argument("--factor-shape", choices=SHAPE_BLOCKS, default="both",
                    help="with --factorize: the blocks the query-shape features enter")
    ap.add_argument("--fold-map", type=Path, default=None,
                    help="(qid, fold) parquet fixing each query's fold (default: stage 1 splits its queries; stage 2 "
                         "takes the --rerank table's split)")
    args = ap.parse_args()
    if args.folds < 2 or args.rounds < 1:
        ap.error("--folds must be at least two and --rounds must be positive")
    if args.model_only and args.model_out is None:
        ap.error("--model-only requires --model-out")
    if args.train_folds is not None and args.model_out is None:
        ap.error("--train-folds requires --model-out")
    if not args.model_only and args.out is None:
        ap.error("--out is required unless --model-only")
    if not args.factorize and (args.factor_shared or args.factor_shape != "both"):
        ap.error("--factor-shared and --factor-shape require --factorize")
    try:
        factorize = Factorization(tuple(args.factor_shared), args.factor_shape) if args.factorize else None
    except ValueError as e:
        ap.error(str(e))

    queries = read_queries(args.queries)
    if args.rerank is None:
        cands = read_pool(args.pool)
        for spec in args.scores:
            cands = aligned(cands, load_scores(spec))
        popularity = truth_popularity(cands)
    else:
        full, short = stage2_shortlist(args.pool, args.rerank, args.top)
        popularity = truth_popularity(full)
        rows = np.flatnonzero(short)
        cands = read_pool(args.pool, rows=rows)
        for spec in args.scores:
            cands = aligned(cands, load_scores(spec, full.select(KEYS), rows))

    if args.fold_map is not None:
        folds = read_fold_map(args.fold_map)
    elif args.rerank is not None:
        folds = ranked_folds(args.rerank, args.folds)
    else:
        folds = fold_table(cands["qid"].unique().sort().to_numpy(), args.folds)
    pools = {p: float(w) for p, w in (s.split("=") for s in args.train_pools)}
    inputs = {"pool": args.pool, "queries": args.queries, "scores": [s.rpartition("=")[2] for s in args.scores],
              **({} if args.rerank is None else {"rerank": args.rerank})}
    config = {**{k: v for k, v in vars(args).items() if k not in ("pool", "queries", "scores", "rerank", "out",
                                                                  "model_out", "fold_map", "model_only", "no_report",
                                                                  "train_folds")},
              "score_names": [s.rpartition("=")[0] for s in args.scores], "num_threads": PARAMS["num_threads"]}
    made = receipt(inputs, config, {"folds": folds})
    names = features(cands.head(0))[1]
    unknown = set(args.drop) - set(names)
    if unknown:
        ap.error(f"cannot drop unknown features: {sorted(unknown)}")
    names = [n for n in names if n not in args.drop]
    artifact = None if args.model_out is None else RankerArtifact(args.model_out, made, args.folds, names)
    boosters = fit_boosters(cands, queries, args.folds, args.rounds, max_neg=args.max_neg,
                            drop=tuple(args.drop), pools=pools, non_np_share=args.non_np_share,
                            hard_neg=args.hard_neg, hard_by=args.hard_by, popularity=popularity,
                            class_mix=parse_mix(args.class_mix), fold_map=folds, artifact=artifact,
                            train_folds=None if args.train_folds is None else tuple(args.train_folds),
                            factorize=factorize)
    if args.model_only or args.train_folds is not None:
        return
    oof, oof_non_np = score_oof(cands, boosters, fold_map=folds)
    if args.rerank is None:
        cands = cands.with_columns(pl.Series("rank_score", oof), pl.Series("rank_score_non_np", oof_non_np))
    else:
        cands = above_stage1(full, short, oof, oof_non_np)
    write_ranked(cands, folds, args.folds, args.out, made)
    if args.no_report:
        return
    scores = ["prior", "rank_score", "rank_score_non_np"]
    reported = contenders(cands.with_columns(prior_score().alias("prior")).with_row_index("_row"), scores)
    if "mkey" not in reported.columns:  # stage 1 reads the whole pool: keys of the rows reported
        reported = with_pool_keys(reported, args.pool, np.arange(reported.height), reported["_row"].to_numpy())
    reported = reported.drop("_row")
    # Expected-tie RR is the canonical definition; the midrank headline is the one recorded through 2026-10-24.
    for name, score in (("prior", "prior"), ("ranker", "rank_score")):
        table, _ = report(reported, queries, score, ties="expected")
        for ties in ("expected", "midrank"):
            print(f"{name}: headline ({ties} tie RR) by obscurity "
                  + " ".join(f"{a:g}: {h:.4f}" for a, h in headlines(reported, queries, score, ties).items()))
        print(f"{name}: cells (expected tie RR; top1 is the chance a tie order puts the truth first, so neither "
              "compares with cell tables recorded through 2026-10-24)")
        print(table)
    print("headline (expected tie RR) with 90 % bootstrap intervals (paired differences to the prior):")
    print(bootstrap(reported, queries, ["prior", "rank_score"], ties="expected"))
    print(importance(boosters).head(30))



if __name__ == "__main__":
    main()
