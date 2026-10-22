"""Transductive analogs: the confidently ranked queries of a batch as an analog library for the others.

The released np examples help a test query mostly through close analogs (congeners), and the hidden test has
fewer of those among the np examples than among the other test molecules. So the batch is its own library:
each query's top-1 structure (its pseudo-label) and that ranking's confidence stand in for the unknown truth,
and every other query is scored against the spectrally similar ones as `casmi.analogs` scores against library
spectra. Per query A, the pseudo-analogs are the `K_ANALOGS` other queries B whose spectra are most similar to
A's (entropy similarity on fragments below the precursor, best over spectrum pairs); a candidate c of A gets

    tana_max    max over B of sim x confidence x Tanimoto(c, label_B)
    tana_wmean  sum of sim^4 x Tanimoto / sum of sim^4
    tana_t1     Tanimoto to the most similar B's label
    tana_s1     that B's spectral similarity;  tana_c1  its pseudo-label's confidence

The confidence is the softmax probability of the top-1 candidate over the query's ranked candidates at
`TEMPERATURE` (the margin to the second is kept in the diagnostics). Stage 2 (`casmi.rank`) learns how far
to trust them.

Offline the replay must not leak. A query's batch is the other queries of its own stage-2 fold (`fold_of`,
`casmi.rank.query_folds` over the stage-2 shortlist's queries, as `fit_oof` splits them), whose pseudo-labels
come from the out-of-fold scores of a stage-2 run (`--ranked`) by boosters never trained on that fold, so A's
truth reaches no feature of A. Left out of A's batch are queries whose truths share A's key (at test two
molecules are distinct) and those with A's truth among their library analogs (`--library-analogs`, the
`casmi.analogs` search W1 read): the eval analog library keeps the eval queries' own spectra, so such a B's
ranking, and with it its pseudo-label, has seen A's truth, which no test molecule's library holds. A share
`NON_NP_SHARE` of the batch, drawn per query, is labelled in the cleared world (`rank_score_non_np`), as
about that share of the test's truths are outside COCONUT/LOTUS. At test the batch is every other test
query, labelled by the production stage 2.

    python -m casmi.transductive --rerank data/eval_v2g/ranked_v3_frag_hn_nosid.parquet \\
        --ranked data/eval_v2g/ranked_v3_frag_s2_readout_bag8.parquet --out data/tmp/v12/tana/tana.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.chem import morgan_cache, morgan_fingerprints, pack_morgan, tanimoto
from casmi.eval.report import NON_NP_SHARE
from casmi.queries import read_queries
from casmi.rank import KEYS, ROOT, query_folds, read_pool, read_rows, stage2_shortlist
from casmi.spectra import SpectrumStore
from casmi.spectral import entropy_similarity

TOL_DA = 0.01  # fragment match tolerance
PRECURSOR_GAP = 1.6  # fragments only: peaks above min(precursor) - this are dropped
K_ANALOGS = 10  # pseudo-analogs kept per query
TEMPERATURE = 0.7  # softmax temperature of the confidence (near-calibrated on W1's out-of-fold scores)
FEATURES = ("tana_max", "tana_wmean", "tana_t1", "tana_s1", "tana_c1")


class Spectra:
    """The spectra of a batch of queries, flat: query q owns spectra `q_off[q]:q_off[q + 1]`, spectrum s the
    peaks `p_off[s]:p_off[s + 1]` (sorted by m/z)."""

    def __init__(self, per_query: list[list[tuple[np.ndarray, np.ndarray, float]]]):
        spectra = [s for q in per_query for s in q]
        order = [np.argsort(mz, kind="stable") for mz, _, _ in spectra]
        self.mz = np.concatenate([np.asarray(mz, np.float64)[o] for (mz, _, _), o in zip(spectra, order, strict=True)])
        self.intensity = np.concatenate([np.asarray(it, np.float64)[o] for (_, it, _), o in zip(spectra, order, strict=True)])
        self.precursor = np.array([p for _, _, p in spectra], np.float64)
        self.p_off = np.r_[0, np.cumsum([len(o) for o in order])].astype(np.int64)
        self.q_off = np.r_[0, np.cumsum([len(q) for q in per_query])].astype(np.int64)

    @classmethod
    def of_queries(cls, spectra: pl.Series, store: SpectrumStore) -> Spectra:
        """From a queries table's `spectra` (rows of `store`, the corpus)."""
        return cls([[(*store.peaks(int(i)), float(store.precursor_mz[i])) for i in row] for row in spectra.to_list()])


@njit(parallel=True, cache=True)
def _query_similarity(mz, intensity, precursor, p_off, q_off, allowed):
    """(n, n) best entropy similarity over the spectrum pairs of two queries, where `allowed`, else 0."""
    n = len(q_off) - 1
    out = np.zeros((n, n), np.float32)
    for a in prange(n):  # a thread owns row a
        for b in range(n):
            if not allowed[a, b]:
                continue
            best = 0.0
            for i in range(q_off[a], q_off[a + 1]):
                for j in range(q_off[b], q_off[b + 1]):
                    s = entropy_similarity(mz[p_off[i]:p_off[i + 1]], intensity[p_off[i]:p_off[i + 1]],
                                           mz[p_off[j]:p_off[j + 1]], intensity[p_off[j]:p_off[j + 1]], TOL_DA, 0.0,
                                           min(precursor[i], precursor[j]) - PRECURSOR_GAP)
                    best = max(best, s)
            out[a, b] = best
    return out


def batch_mask(group: np.ndarray, key: np.ndarray | None = None) -> np.ndarray:
    """Which queries may serve as each query's pseudo-analogs: those of its group (stage-2 fold; at test a single
    batch), never itself nor one whose truth shares its `key` (eval only)."""
    allowed = group[:, None] == group[None]
    if key is not None:
        allowed &= key[:, None] != key[None]
    np.fill_diagonal(allowed, False)
    return allowed


def analog_conflicts(qids: np.ndarray, mol_id: np.ndarray, analogs: pl.DataFrame) -> np.ndarray:
    """(n, n): whether query a's truth (`mol_id`) is among query b's library analogs (qid, mol_id)."""
    pos = {q: i for i, q in enumerate(qids.tolist())}
    owner = pl.DataFrame({"a": np.arange(len(qids)), "mol_id": mol_id})
    hits = (analogs.filter(pl.col("qid").is_in(pl.Series(qids).implode()))
            .select(b=pl.col("qid").replace_strict(pos, return_dtype=pl.Int64), mol_id=pl.col("mol_id").cast(pl.Int64))
            .join(owner.cast({"mol_id": pl.Int64}), on="mol_id"))
    out = np.zeros((len(qids), len(qids)), bool)
    out[hits["a"].to_numpy(), hits["b"].to_numpy()] = True
    return out


def query_similarity(spectra: Spectra, allowed: np.ndarray) -> np.ndarray:
    return _query_similarity(spectra.mz, spectra.intensity, spectra.precursor, spectra.p_off, spectra.q_off, allowed)


def pseudo_labels(ranked: pl.DataFrame, temperature: float = TEMPERATURE) -> pl.DataFrame:
    """(qid, label_ik14, label_smiles, conf, margin) from ranked candidates (qid, ik14, smiles, rank_score): the
    top-1, its softmax probability at `temperature` and its score margin over the second."""
    s = pl.col("rank_score")
    return (ranked.sort(["qid", "rank_score", "ik14"], descending=[False, True, False])
            .group_by("qid", maintain_order=True)
            .agg(label_ik14=pl.col("ik14").first(), label_smiles=pl.col("smiles").first(),
                 conf=1 / ((s - s.max()) / temperature).exp().sum(), margin=s.first() - s.slice(1, 1).first()))


def pseudo_analogs(qids: np.ndarray, sim: np.ndarray, k: int = K_ANALOGS) -> pl.DataFrame:
    """(qid, analog_qid, sim): per query (rows of `sim`), its `k` most similar queries with similarity > 0."""
    top = np.argsort(-sim, axis=1, kind="stable")[:, :k]
    s = np.take_along_axis(sim, top, 1)
    return (pl.DataFrame({"qid": np.repeat(qids, top.shape[1]), "analog_qid": qids[top.ravel()], "sim": s.ravel()})
            .filter(pl.col("sim") > 0))


def transductive_features(cands: pl.DataFrame, analogs: pl.DataFrame, labels: pl.DataFrame,
                          workers: int = 16) -> pl.DataFrame:
    """(qid, ik14, *FEATURES) for the (qid, ik14, smiles) rows of `cands` (sorted by qid), from the pseudo-analogs
    (`pseudo_analogs`) and the queries' pseudo-labels (`pseudo_labels`)."""
    assert cands["qid"].is_sorted()
    assert analogs.filter(pl.col("qid") == pl.col("analog_qid")).is_empty(), "a query's own label is no analog"
    a = (analogs.join(labels.select(pl.col("qid").alias("analog_qid"), "label_smiles", "conf"), on="analog_qid")
         .sort(["qid", "sim", "analog_qid"], descending=[False, True, False]))
    a_qid, a_sim, a_conf = a["qid"].to_numpy(), a["sim"].to_numpy().astype(np.float64), a["conf"].to_numpy()
    a_fp = morgan_fingerprints(a["label_smiles"].to_list())
    fps = morgan_cache()
    rows = fps.rows(cands["smiles"], workers)  # may extend the cache, so its arrays are read after
    idx, _, off = fps.arrays()
    qid = cands["qid"].to_numpy()
    out = np.full((len(qid), len(FEATURES)), np.nan, np.float32)
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    for lo, hi in zip(starts, np.r_[starts[1:], len(qid)], strict=True):
        a_lo, a_hi = np.searchsorted(a_qid, qid[lo], "left"), np.searchsorted(a_qid, qid[lo], "right")
        if a_lo == a_hi:
            continue
        s, c = a_sim[a_lo:a_hi], a_conf[a_lo:a_hi]
        t = tanimoto(pack_morgan(idx, off, rows[lo:hi]), a_fp[a_lo:a_hi])
        out[lo:hi, 0] = (t * s * c).max(1)
        out[lo:hi, 1] = t @ (s**4 / (s**4).sum())
        out[lo:hi, 2] = t[:, 0]
        out[lo:hi, 3] = s[0]
        out[lo:hi, 4] = c[0]
    return cands.select(KEYS).with_columns(pl.DataFrame(out, schema=list(FEATURES)).fill_nan(None))


def fold_of(qids: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    """The stage-2 fold of each of `qids` (sorted, unique: the shortlist's queries), as `casmi.rank.fit_oof`."""
    assert (np.diff(qids) > 0).all()
    return query_folds(len(qids), folds, seed)


def main() -> None:
    """Transductive features of the eval stage-2 shortlist, replayed per stage-2 fold, and per-query diagnostics:
    the fold, the best similarity to the batch (`maxsim`), the pseudo-label's confidence, margin and correctness."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval_v2g/pool.parquet")
    ap.add_argument("--rerank", type=Path, required=True, help="the stage-1 table whose shortlist stage 2 ranks")
    ap.add_argument("--ranked", type=Path, required=True, help="out-of-fold stage-2 scores giving the pseudo-labels")
    ap.add_argument("--top", type=int, default=500)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--temperature", type=float, default=TEMPERATURE)
    ap.add_argument("--k", type=int, default=K_ANALOGS)
    ap.add_argument("--library-analogs", type=Path, default=ROOT / "data/eval_v2/analogs_k.parquet",
                    help="the queries' library analogs (casmi.analogs --analogs) behind the --ranked run")
    ap.add_argument("--non-np-share", type=float, default=NON_NP_SHARE)
    ap.add_argument("--out", type=Path, required=True, help="(qid, ik14, *FEATURES) of the shortlist rows")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    full, short = stage2_shortlist(args.pool, args.rerank, args.top)
    rows = np.flatnonzero(short)
    cands = read_pool(args.pool, columns=[*KEYS, "smiles", "is_true"], rows=rows)
    ranked = read_rows(args.ranked, [*KEYS, "rank_score", "rank_score_non_np"], rows)
    assert ranked.select(KEYS).equals(cands.select(KEYS)), f"{args.ranked} is not aligned with {args.pool}"
    cands = cands.with_columns(ranked["rank_score"], ranked["rank_score_non_np"])
    del full, ranked

    qids = np.unique(cands["qid"].to_numpy())
    fold = fold_of(qids, args.folds, args.seed)
    queries = (read_queries(args.queries).filter(pl.col("qid").is_in(pl.Series(qids).implode()))
               .sort("qid").select("qid", "pool", "cls", "key", "mol_id", "spectra"))
    assert np.array_equal(queries["qid"].to_numpy(), qids), "every shortlisted query needs its spectra"

    allowed = batch_mask(fold, queries["key"].to_numpy())
    conflicts = analog_conflicts(qids, queries["mol_id"].to_numpy(), pl.read_parquet(args.library_analogs))
    print(f"{(allowed & conflicts).sum()} same-fold pairs left out: the analog's library analogs hold the query's truth")
    allowed &= ~conflicts
    sim = query_similarity(Spectra.of_queries(queries["spectra"], SpectrumStore()), allowed)
    assert not sim[~allowed].any()
    analogs = pseudo_analogs(qids, sim, args.k)
    cleared = np.random.default_rng(args.seed).random(len(qids)) < args.non_np_share
    labels = (pl.concat([pseudo_labels(cands.drop("rank_score_non_np"), args.temperature)
                         .filter(pl.Series(~cleared)),
                         pseudo_labels(cands.drop("rank_score").rename({"rank_score_non_np": "rank_score"}),
                                       args.temperature).filter(pl.Series(cleared))])
              .sort("qid").with_columns(cleared=pl.Series(cleared))
              .join(cands.filter("is_true").select("qid", label_ik14="ik14", label_true=pl.lit(True)),
                    on=["qid", "label_ik14"], how="left")
              .with_columns(pl.col("label_true").fill_null(False)))
    feats = transductive_features(cands.select(*KEYS, "smiles"), analogs, labels, args.workers)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    feats.write_parquet(args.out)
    stem = args.out.with_suffix("")
    analogs.join(labels.select(pl.col("qid").alias("analog_qid"), "conf", "label_true"), on="analog_qid") \
        .write_parquet(f"{stem}_analogs.parquet")
    diag = (queries.drop("spectra", "key", "mol_id")
            .with_columns(fold=pl.Series(fold), maxsim=pl.Series(sim.max(1)), n_batch=pl.Series(allowed.sum(1)))
            .join(labels.drop("label_smiles"), on="qid", how="left"))
    diag.write_parquet(f"{stem}_queries.parquet")
    pl.Config.set_tbl_rows(30)
    print(f"{feats.height} shortlist rows, {len(qids)} queries, folds of {np.bincount(fold).tolist()} queries; "
          f"{analogs.height} pseudo-analogs")
    print(diag.group_by("pool").agg(pl.len(), pl.col("maxsim").median().alias("maxsim_median"),
                                    (pl.col("maxsim") >= 0.5).mean().alias("maxsim_ge_0.5"),
                                    pl.col("label_true").mean().alias("top1_precision"),
                                    pl.col("conf").mean().alias("conf_mean")).sort("pool"))
    print(feats.drop(KEYS).describe())


if __name__ == "__main__":
    main()
