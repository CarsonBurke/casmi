"""Whether a query's truth is novel (in no database: the eval's class 3), and the stage-2 order mixed by it.

Stage 2 orders each source well and says little about which source holds the truth ("Known or novel",
ABLATIONS.md): a query-level probability that the truth is novel, read from evidence that is comparable across
queries, decides how the novel candidates interleave with the known ones. The ranking is the mixture

    log p(m) = log P(m's nest) + log softmax(s / T) within m's nest

over each query's best `TOP` candidates by the stage-2 score s (the nests: known, `casmi.rank.KNOWN`, and novel),
with logit P(novel nest) = the classifier's logit + `shift`. The order within a nest is stage 2's.

Features per query (`query_features`), from what the kernel has after stage 2 (no label, no database popularity
or generation provenance, which the eval's truths carry more of than the test's; data/tmp/v10_novel/):
  - the stage-2 score's shape: the best novel minus the best known (raw and standardised within the top), the
    best levels, top-two margins, the novel nest's softmax mass and each nest's entropy, the first novel
    candidate's place;
  - per evidence source (`SOURCES`): the best known and best novel over the shortlist, the values at the
    stage-2 tops of each nest, and their differences;
  - per peak, from the forward model's densities (`casmi.forward.score --peaks`): how much of the spectrum the
    best known / novel candidates and the two tops explain, and what one explains that the other does not;
  - counts: known candidates in the shortlist and the top, formulas in the top 10, whether the two tops share
    a formula, their Tanimoto; the number of spectra.

The classifier is LightGBM, fitted out of fold on an explicit map of stage 2's query folds, with the queries'
cleared copies (`casmi.rank.as_non_np`; their stage-2 score `rank_score_non_np`) at `NON_NP_SHARE`; at test
time its logit is the mean of the fold boosters'.

This is an experimental component, not adopted for submission. First-level out-of-fold stage-2 inputs do not
make this stacked evaluation leakage-free: each outer fold needs inputs fitted without its labels, including
the training queries' inputs. Keep np test-only. The defaults below are historical exploratory settings,
not independently validated calibration constants. Per-peak sigmoid-density features are fit surrogates,
not ion responsibilities or calibrated explained-intensity fractions.

    python -m casmi.novelty fit --shortlist data/eval_v2g/shortlist_rows.parquet --peaks data/eval_v2g/peaks/fwd_v2 \\
        --queries data/splits/queries.parquet --fold-map data/eval_v2g/query_folds.parquet \\
        --model-out data/models/novelty --out data/eval_v2g/novelty_oof.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from numba import njit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from casmi.eval.report import NON_NP_SHARE
from casmi.rank import KEYS, known

TOP = 150  # the candidates the mixture reorders: as `casmi.critic.fuse.TOP`
TEMPERATURE = 0.5  # of the stage-2 score within a nest (data/tmp/v10_novel/: picked on every fold)
SHIFT = -0.25  # added to the classifier's logit
SOURCES = ("fwd_ll_ps", "fwd_explained", "fwd_readout", "joint_mean", "joint_max", "inv_mean", "xe_mean", "xe_max",
           "ana_max", "ana_wmean", "ana_tmax5", "env_np", "env_ratio", "env_np_min", "env_seen", "lib_sim_max")
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=7, min_data_in_leaf=30, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=8, seed=0)
ROUNDS = 400
FLOOR = -30.0  # a peak's density where no item reaches it


class Lists:
    """A shortlist (sorted by qid) as arrays: per row its query `lid` (0..n-1), per query its id `qids`."""

    def __init__(self, qid: np.ndarray):
        assert (np.diff(qid.astype(np.int64)) >= 0).all(), "rows must be sorted by qid"
        self.qids, self.lid = np.unique(qid, return_inverse=True)
        self.n = len(self.qids)

    def max(self, x: np.ndarray, m: np.ndarray, fill: float = np.nan) -> np.ndarray:
        out = np.full(self.n, -np.inf)
        ok = m & np.isfinite(x)
        np.maximum.at(out, self.lid[ok], x[ok])
        return np.where(np.isfinite(out), out, fill)

    def sum(self, x: np.ndarray, m: np.ndarray) -> np.ndarray:
        return np.bincount(self.lid[m], weights=x[m], minlength=self.n)

    def place(self, s: np.ndarray) -> np.ndarray:
        """Each row's 0-based place in its query by `s`, descending."""
        o = np.lexsort((-s, self.lid))
        place = np.empty(len(s), np.int64)
        place[o] = np.arange(len(s)) - np.searchsorted(self.lid[o], self.lid[o])
        return place

    def top(self, s: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Per query, the row of the best `s` among the rows `m` (-1 if none)."""
        if not len(s):
            return np.empty(0, np.int64)
        m = m & np.isfinite(s)
        o = np.lexsort((-np.where(m, s, -np.inf), self.lid))
        rows = o[np.r_[True, self.lid[o][1:] != self.lid[o][:-1]]]
        out = np.full(self.n, -1)
        out[self.lid[rows]] = np.where(m[rows], rows, -1)
        return out

    def log_softmax(self, x: np.ndarray, m: np.ndarray) -> np.ndarray:
        """log softmax of `x` within each query over the rows `m` (-inf elsewhere)."""
        valid = m & np.isfinite(x)
        mx = self.max(x, valid, 0.0)
        out = np.full(len(x), -np.inf)
        e = np.zeros(len(x))
        e[valid] = np.exp(x[valid] - mx[self.lid[valid]])
        total = self.sum(e, valid)
        out[valid] = x[valid] - mx[self.lid[valid]] - np.log(total[self.lid[valid]])
        return out


def _at(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return np.where(rows >= 0, x[np.maximum(rows, 0)], np.nan)


@njit(cache=True)
def _peak_max(dens, c_off, c_n, lid, q_off, mask, out):
    for i in range(len(c_off)):
        if mask[i] and c_off[i] >= 0:
            qo = q_off[lid[i]]
            for j in range(c_n[i]):
                if dens[c_off[i] + j] > out[qo + j]:
                    out[qo + j] = dens[c_off[i] + j]


@njit(cache=True)
def _peak_rows(dens, c_off, c_n, rows, q_off, out):
    for q in range(len(rows)):
        r = rows[q]
        if r >= 0 and c_off[r] >= 0:
            for j in range(c_n[r]):
                out[q_off[q] + j] = dens[c_off[r] + j]


class Peaks:
    """The forward model's per-peak densities (`casmi.forward.score.write_peaks`) laid out for the rows of a
    shortlist: per row its offset and count in `dens.npy`, per query its peaks' weights."""

    def __init__(self, peaks: Path, cands: pl.DataFrame, lists: Lists):
        pc = cands.select(KEYS).join(pl.read_parquet(peaks / "cands.parquet"), on=KEYS, how="left", maintain_order="left")
        pq = pl.DataFrame({"qid": lists.qids}).join(
            pl.read_parquet(peaks / "queries.parquet").with_columns(pl.col("qid").cast(cands.schema["qid"])),
            on="qid", how="left", maintain_order="left")
        self.c_off, self.c_n = pc["peak_off"].fill_null(-1).to_numpy(), pc["n_peaks"].fill_null(0).to_numpy()
        self.q_n = pq["n_peaks"].fill_null(0).to_numpy()
        # The queries' peaks laid out compactly in query order (a query without a dump has none); the rows' densities
        # stay where `dens.npy` has them.
        src = pq["peak_off"].fill_null(-1).to_numpy()
        self.q_off = np.r_[0, np.cumsum(self.q_n)[:-1]].astype(np.int64)
        w = np.load(peaks / "w.npy").astype(np.float64)
        self.w = np.concatenate([w[o:o + k] for o, k in zip(src, self.q_n, strict=True) if k] or [w[:0]])
        self.dens = np.load(peaks / "dens.npy").astype(np.float32)  # numba has no float16
        present = self.c_off >= 0
        if (pc.height != cands.height or pq.height != lists.n or (self.q_n < 0).any()
                or (self.c_n < 0).any() or ((src < 0) & (self.q_n > 0)).any()
                or (src + self.q_n > len(w)).any()
                or (self.c_off[present] + self.c_n[present] > len(self.dens)).any()
                or (self.c_n[present] != self.q_n[lists.lid[present]]).any()):
            raise ValueError("peak dump offsets/counts do not match the shortlist and query layout")
        self.lists = lists
        self.query = np.repeat(np.arange(lists.n), self.q_n)

    def best(self, mask: np.ndarray) -> np.ndarray:
        out = np.full(len(self.w), -np.inf, np.float32)
        _peak_max(self.dens, self.c_off, self.c_n, self.lists.lid, self.q_off, mask, out)
        return np.maximum(out.astype(np.float64), FLOOR)

    def of(self, rows: np.ndarray) -> np.ndarray:
        out = np.full(len(self.w), FLOOR, np.float32)
        _peak_rows(self.dens, self.c_off, self.c_n, rows, self.q_off, out)
        return np.maximum(np.nan_to_num(out.astype(np.float64), nan=FLOOR, neginf=FLOOR), FLOOR)

    def mean(self, x: np.ndarray, n_spec: np.ndarray) -> np.ndarray:
        """Per query, sum over its peaks of weight * x, over its spectra (weights sum to 1 per spectrum)."""
        value = np.bincount(self.query, weights=self.w * x, minlength=self.lists.n) / n_spec
        return np.where(self.q_n > 0, value, np.nan)


def _sig(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _tanimoto(smiles: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fp(i: int):
        mol = Chem.MolFromSmiles(smiles[i]) if i >= 0 and smiles[i] is not None else None
        return gen.GetFingerprint(mol) if mol is not None else None

    out = np.full(len(a), np.nan)
    for q, (i, j) in enumerate(zip(a, b, strict=True)):
        fa, fb = fp(i), fp(j)
        if fa is not None and fb is not None:
            out[q] = DataStructs.TanimotoSimilarity(fa, fb)
    return out


def query_features(cands: pl.DataFrame, n_spec: pl.DataFrame, score: str = "rank_score",
                   peaks: Path | None = None) -> pl.DataFrame:
    """(qid, features) for a stage-2 shortlist `cands` (sorted by qid, ik14: the `casmi.rank.KNOWN` flags, smiles,
    formula, the stage-2 `score` and the evidence columns, missing ones skipped); `n_spec`: (qid, n_spec), each
    query's number of spectra; `peaks`: the forward model's per-peak dump of these rows."""
    lists = Lists(cands["qid"].to_numpy())
    lid, n = lists.lid, lists.n
    ns = pl.DataFrame({"qid": lists.qids}).join(n_spec.with_columns(pl.col("qid").cast(cands.schema["qid"])), on="qid",
                                                how="left", maintain_order="left")["n_spec"].cast(pl.Float64).to_numpy()
    if ns.shape != (n,) or not (np.isfinite(ns) & (ns > 0)).all():
        raise ValueError("one finite positive spectrum count is required per shortlist query")
    col = lambda c: cands[c].cast(pl.Float64).fill_null(np.nan).to_numpy() if c in cands.columns else np.full(cands.height, np.nan)  # noqa: E731
    novel = ~cands.select(known()).to_series().to_numpy()
    s = cands[score].cast(pl.Float64).fill_null(-np.inf).to_numpy()
    s = np.where(np.isfinite(s), s, -np.inf)
    place = lists.place(s)
    head = (place < TOP) & np.isfinite(s)
    count = lists.sum(np.ones(len(s)), head)
    mean = lists.sum(np.where(head, s, 0.0), head) / np.maximum(count, 1)
    centered = np.where(head, s, 0.0) - mean[lid]
    sd = np.sqrt(lists.sum(centered ** 2, head) / np.maximum(count - 1, 1))
    z = np.where(np.isfinite(s), (s - mean[lid]) / np.maximum(sd, 1e-6)[lid], np.nan)
    tk, tn = lists.top(s, head & ~novel), lists.top(s, head & novel)
    rows = np.arange(len(s))
    tk2 = lists.top(np.where(rows == tk[lid], -np.inf, s), head & ~novel)
    tn2 = lists.top(np.where(rows == tn[lid], -np.inf, s), head & novel)

    f: dict[str, np.ndarray] = {"n_spec": ns}
    f["s2_gap_z"] = lists.max(z, head & novel, -10.0) - lists.max(z, head & ~novel, -10.0)
    f["s2_max_known"], f["s2_max_novel"] = _at(s, tk), _at(s, tn)
    f["s2_gap_raw"] = f["s2_max_novel"] - f["s2_max_known"]
    f["s2_known_12"], f["s2_novel_12"] = f["s2_max_known"] - _at(s, tk2), f["s2_max_novel"] - _at(s, tn2)
    f["z_top_known"], f["z_top_novel"] = _at(z, tk), _at(z, tn)
    p = np.exp(lists.log_softmax(np.where(head, s, 0.0), head))
    f["s2_novel_mass"] = lists.sum(p, head & novel)
    for name, m in (("known", head & ~novel), ("novel", head & novel)):
        pm = np.exp(lists.log_softmax(np.where(head, s, 0.0), m))
        f[f"s2_ent_{name}"] = -lists.sum(np.where(pm > 0, pm * np.log(np.maximum(pm, 1e-300)), 0.0), m)
    f["first_novel_pos"] = -lists.max(-place.astype(np.float64), novel & np.isfinite(s), -500.0)
    f["n_novel_top10"] = lists.sum(np.ones(len(s)), (place < 10) & novel & head)
    f["n_short_known"] = lists.sum(np.ones(len(s)), ~novel)
    f["n_head_known"] = lists.sum(np.ones(len(s)), head & ~novel)
    formula = cands["formula"].cast(pl.Categorical).to_physical().cast(pl.Int64).to_numpy()
    top10 = (place < 10) & head
    has_formula = np.isfinite(formula)
    f["n_formulas_top10"] = (pl.DataFrame({"q": lid, "f": formula}).filter(pl.Series(top10 & has_formula))
                             .group_by("q").agg(pl.col("f").n_unique()).join(pl.DataFrame({"q": np.arange(n)}), on="q", how="right")
                             .sort("q")["f"].fill_null(0).cast(pl.Float64).to_numpy())
    no_formula = (lists.sum(np.ones(len(s)), top10) > 0) & (lists.sum(np.ones(len(s)), top10 & has_formula) == 0)
    f["n_formulas_top10"] = np.where(no_formula, np.nan, f["n_formulas_top10"])
    fk, fn = _at(formula, tk), _at(formula, tn)
    f["same_formula_tops"] = np.where(np.isfinite(fk) & np.isfinite(fn), fk == fn, np.nan)
    f["tani_tk_tn"] = _tanimoto(cands["smiles"].to_numpy(), tk, tn)

    ev = {c: col(c) for c in SOURCES if c != "fwd_ll_ps"}
    ev["fwd_ll_ps"] = col("fwd_ll") / ns[lid]
    for c in SOURCES:
        x = ev[c]
        f[f"{c}_bk"], f[f"{c}_bn"] = lists.max(x, ~novel), lists.max(x, novel)
        f[f"{c}_bgap"] = f[f"{c}_bn"] - f[f"{c}_bk"]
        f[f"{c}_tk"], f[f"{c}_tn"] = _at(x, tk), _at(x, tn)
        f[f"{c}_tgap"] = f[f"{c}_tn"] - f[f"{c}_tk"]

    if peaks is not None:
        pk = Peaks(peaks, cands, lists)
        b_all, b_k, b_n = pk.best(np.ones(len(s), bool)), pk.best(~novel), pk.best(novel)
        p_tk, p_tn = pk.of(tk), pk.of(tn)
        mean_ = lambda x: pk.mean(x, ns)  # noqa: E731
        f.update(pk_expl_all=mean_(_sig(b_all)), pk_expl_bk=mean_(_sig(b_k)), pk_expl_bn=mean_(_sig(b_n)),
                 pk_novel_only=mean_(_sig(b_n) * (1 - _sig(b_k))), pk_known_only=mean_(_sig(b_k) * (1 - _sig(b_n))),
                 pk_bn_minus_bk=mean_(np.clip(b_n - b_k, -10, 10)), pk_unexpl_any=mean_(1 - _sig(b_all)),
                 pk_n=np.where(pk.q_n > 0, pk.q_n / ns, np.nan), pk_entropy=-mean_(np.log(np.maximum(pk.w, 1e-12))),
                 pk_expl_tk=mean_(_sig(p_tk)), pk_expl_tn=mean_(_sig(p_tn)), pk_tn_minus_tk=mean_(np.clip(p_tn - p_tk, -10, 10)),
                 pk_tn_only=mean_(_sig(p_tn) * (1 - _sig(p_tk))), pk_tk_only=mean_(_sig(p_tk) * (1 - _sig(p_tn))),
                 pk_tk_vs_bk=mean_(np.clip(b_k - p_tk, 0, 10)), pk_tn_vs_bn=mean_(np.clip(b_n - p_tn, 0, 10)),
                 pk_tk_unexpl_bn=mean_((1 - _sig(p_tk)) * _sig(b_n)))
    return pl.DataFrame({"qid": lists.qids, **{k: np.asarray(v, np.float64) for k, v in f.items()}})


def fit_oof(x: np.ndarray, y: np.ndarray, fold: np.ndarray, weight: np.ndarray, names: list[str],
            copies: tuple[np.ndarray, np.ndarray] | None = None, rounds: int = ROUNDS,
            params: dict | None = None) -> tuple[np.ndarray, list[lgb.Booster]]:
    """Out-of-fold logits of `x` (one row per query; `fold` its fold, -1: never held out) and the fold
    boosters. `copies`: (rows of `x` with a second version, their features), trained at `NON_NP_SHARE` of the
    query's weight beside the original at the rest."""
    params = {**PARAMS, **(params or {})}
    rows, xc = copies if copies is not None else (np.zeros(0, np.int64), np.zeros((0, x.shape[1])))
    w = weight.astype(np.float64).copy()
    w[rows] *= 1 - NON_NP_SHARE
    oof = np.full(len(x), np.nan)
    boosters = []
    for f in sorted(set(fold.tolist()) - {-1}):
        # Excluded pools must not affect histogram bins, leaf counts or bagging either.
        tr = (fold != f) & (weight > 0)
        trc = tr[rows]
        data = lgb.Dataset(np.vstack([x[tr], xc[trc]]), np.r_[y[tr], y[rows][trc]],
                           weight=np.r_[w[tr], NON_NP_SHARE * weight[rows][trc]], feature_name=names)
        b = lgb.train(params, data, rounds)
        boosters.append(b)
        oof[fold == f] = b.predict(x[fold == f], raw_score=True)
    return oof, boosters


def predict(model_dir: Path, feats: pl.DataFrame) -> np.ndarray:
    """Test time: the mean logit of the fold boosters in `model_dir` for `feats` (`query_features`)."""
    boosters = [lgb.Booster(model_file=str(p)) for p in sorted(model_dir.glob("fold*.txt"))]
    if not boosters:
        raise ValueError(f"no novelty fold boosters in {model_dir}")
    names = boosters[0].feature_name()
    x = feats.select(names).to_numpy()
    return np.mean([b.predict(x, raw_score=True) for b in boosters], 0)


def query_fold_map(qids: pl.Series, reference: pl.DataFrame) -> np.ndarray:
    """Read saved source-model fold memberships by qid; subsetting never changes the split."""
    if reference["qid"].n_unique() != reference.height:
        raise ValueError("fold map must have one row per query")
    aligned = qids.to_frame().join(reference.select("qid", "fold").with_columns(
        pl.col("qid").cast(qids.dtype)), on="qid", how="left", maintain_order="left")
    if aligned["fold"].null_count():
        raise ValueError("fold map is missing a shortlist query's source-model fold")
    fold = aligned["fold"].to_numpy()
    if not np.issubdtype(fold.dtype, np.integer) or (fold < 0).any():
        raise ValueError("source-model folds must be nonnegative integers")
    return fold


def mixture_scores(qid: np.ndarray, score: np.ndarray, novel: np.ndarray, logit_novel: np.ndarray,
                   temperature: float = TEMPERATURE, shift: float = SHIFT, top: int = TOP) -> np.ndarray:
    """A score per row (sorted by qid) whose order within each query is: its `top` rows by `score`, by
    log P(nest) + log softmax(score / temperature) within the nest (logit P(novel) = `logit_novel` of the query, in
    query order, + `shift`), then the others in `score` order."""
    lists = Lists(qid)
    s = np.asarray(score, np.float64)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if top < 0:
        raise ValueError("top must be nonnegative")
    if len(s) != len(qid) or len(novel) != len(qid):
        raise ValueError("candidate arrays must have matching lengths")
    logits = np.asarray(logit_novel, np.float64)
    if logits.shape != (lists.n,) or not np.isfinite(logits).all() or not np.isfinite(shift):
        raise ValueError("one finite novelty logit per query and a finite shift are required")
    s = np.where(np.isfinite(s), s, -np.inf)
    head = (lists.place(s) < top) & np.isfinite(s)
    novel = np.asarray(novel, bool)
    within = np.where(novel, lists.log_softmax(s / temperature, head & novel), lists.log_softmax(s / temperature, head & ~novel))
    lg = (logits + shift)[lists.lid]
    mixed = within + np.where(novel, -np.logaddexp(0.0, -lg), -np.logaddexp(0.0, lg))
    mixed = np.where(head, mixed, np.nan)
    finite_s = s[np.isfinite(s)]
    span = float(np.abs(mixed[head]).max(initial=0.0)) + (float(np.abs(finite_s).max(initial=0.0)) if len(finite_s) else 0.0)
    lift = 2 * span + 1
    return np.where(head, mixed, s - lift)  # the head's own values: their tie tolerance is theirs (`casmi.metric.place`)


def main() -> None:
    from casmi.queries import read_queries
    from casmi.rank import NP_DB

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    fit = sub.add_parser("fit", help="out-of-fold logits on the eval and the fold boosters")
    fit.add_argument("--shortlist", type=Path, required=True,
                     help="stage-2 shortlist rows (sorted by qid, ik14) with flags, smiles, formula, evidence, is_true, "
                          "rank_score and rank_score_non_np")
    fit.add_argument("--peaks", type=Path, default=None)
    fit.add_argument("--queries", type=Path, required=True)
    fit.add_argument("--fold-map", type=Path, required=True,
                     help="saved stage-2 (qid, fold) table; do not regenerate folds from a subset")
    fit.add_argument("--train-pools", nargs="*", default=["pub", "e180"],
                     help="training pools; np is test-only; e180 supplies instrument stress examples, not NP chemistry")
    fit.add_argument("--model-out", type=Path, default=None)
    fit.add_argument("--out", type=Path, required=True, help="(qid, logit_novel, logit_novel_non_np) out of fold")
    args = ap.parse_args()

    cands = pl.read_parquet(args.shortlist)
    q = read_queries(args.queries).with_columns(pl.col("qid").cast(cands.schema["qid"]), n_spec=pl.col("spectra").list.len())
    feats = query_features(cands, q.select("qid", "n_spec"), "rank_score", args.peaks)
    # The cleared copies: member truths' NP annotations unset (`casmi.rank.as_non_np`), ranked by rank_score_non_np.
    member = (pl.col("is_true") & pl.col("in_pubchem").fill_null(False)
              & (pl.col("in_coconut").fill_null(False) | pl.col("in_lotus").fill_null(False)))
    cleared = cands.with_columns(pl.when(member).then(pl.lit(v, cands.schema[c])).otherwise(pl.col(c)).alias(c)
                                 for c, v in NP_DB.items() if c in cands.columns)
    feats_clr = query_features(cleared, q.select("qid", "n_spec"), "rank_score_non_np", args.peaks)
    meta = pl.DataFrame({"qid": feats["qid"]}).join(q.select("qid", "pool", "cls"), on="qid", how="left", maintain_order="left")
    names = [c for c in feats.columns if c != "qid"]
    x, xc = feats.select(names).to_numpy(), feats_clr.select(names).to_numpy()
    fold = query_fold_map(feats["qid"], pl.read_parquet(args.fold_map))
    y = (meta["cls"] == "C3").to_numpy().astype(np.float64)
    weight = meta["pool"].is_in(args.train_pools).to_numpy().astype(np.float64)
    copy_q = set(cands.filter(member)["qid"].to_list())
    rows = np.flatnonzero(feats["qid"].is_in(list(copy_q)).to_numpy() & (y == 0) & (weight > 0))
    oof, boosters = fit_oof(x, y, fold, weight, names, (rows, xc[rows]))
    oof_clr = oof.copy()
    fold_ids = sorted(set(fold.tolist()))
    for f, b in zip(fold_ids, boosters, strict=True):
        held = fold == f
        oof_clr[held] = b.predict(xc[held], raw_score=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"qid": feats["qid"], "logit_novel": oof, "logit_novel_non_np": oof_clr}).write_parquet(args.out)
    if args.model_out is not None:
        args.model_out.mkdir(parents=True, exist_ok=True)
        for old in args.model_out.glob("fold*.txt"):
            old.unlink()
        for f, b in zip(fold_ids, boosters, strict=True):
            b.save_model(str(args.model_out / f"fold{f}.txt"))
        (args.model_out / "mixture.json").write_text(json.dumps({
            "temperature": TEMPERATURE, "shift": SHIFT, "top": TOP, "fold_ids": fold_ids,
            "train_pools": args.train_pools, "status": "experimental_not_adopted",
        }))


if __name__ == "__main__":
    main()
