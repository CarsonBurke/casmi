"""Relative evidence on the .510 lists: does the measured spectrum of a candidate's nearest measured structural
relatives separate the truth from the rivals .510 ranks above it, and is that spectral or a library-nearness prior?

For every query in data/eval_lists/v1, the candidates are the listed key representatives at incumbent (weight-2) rank
<= TOP plus the truth. For each candidate, its K + 1 nearest measured library structures by Morgan r2/2048 Tanimoto
(usable eval-library spectra only: withheld query spectra and molecules removed, C1 mirrors removed, copies of the
query's own spectra removed). Two modes:

* deploy: a candidate's own key counts as a relative (rival references exist where measured; C1 truths keep theirs).
* relatives: every candidate's own key is removed, so only relatives speak (the transfer hypothesis).

Per (candidate, relative): best entropy similarity between any query spectrum and any of the relative's usable
same-mode spectra (at most MAX_REF per relative), plain and shift-augmented (relative peaks also at +delta precursor).
A placebo repeats the spectral part with the spectra of another query of nearest precursor mass and different key.

Writes the relations to OUT/relations.parquet, per-candidate scores to OUT/cands.parquet and a receipt to
OUT/build.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.chem import morgan_cache, pack_morgan
from casmi.data.library import reference_store, reference_structures
from casmi.data.mirrors import Mirrors
from casmi.eval.library import eval_library
from casmi.queries import read_queries
from casmi.spectral import entropy_similarity
from casmi.usage import Scope

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("/home/marvin/Documents/repositories/casmi/data")
OUT = DATA / "tmp/macro_20261120/relatives"
TOP = 30
K = 10
MAX_REF = 12


@njit(inline="always")
def _pop(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(parallel=True, cache=True)
def _topk(a, b, k):
    """Top-k Tanimoto neighbours in b for each row of a (packed uint64 fingerprints)."""
    na, nb, w = a.shape[0], b.shape[0], a.shape[1]
    cb = np.zeros(nb, np.int64)
    for j in range(nb):
        s = 0
        for t in range(w):
            s += _pop(b[j, t])
        cb[j] = s
    idx = np.full((na, k), -1, np.int64)
    sim = np.full((na, k), -1.0)
    for i in prange(na):
        ca = 0
        for t in range(w):
            ca += _pop(a[i, t])
        lo = sim[i, k - 1]
        for j in range(nb):
            inter = 0
            for t in range(w):
                inter += _pop(a[i, t] & b[j, t])
            u = ca + cb[j] - inter
            s = inter / u if u > 0 else 0.0
            if s > lo:
                p = k - 1
                while p > 0 and sim[i, p - 1] < s:
                    sim[i, p] = sim[i, p - 1]
                    idx[i, p] = idx[i, p - 1]
                    p -= 1
                sim[i, p] = s
                idx[i, p] = j
                lo = sim[i, k - 1]
    return idx, sim


@njit(cache=True)
def _shifted(mz, it, delta):
    n = len(mz)
    out_mz = np.empty(2 * n)
    out_it = np.empty(2 * n)
    out_mz[:n] = mz
    out_mz[n:] = mz + delta
    out_it[:n] = it
    out_it[n:] = it
    o = np.argsort(out_mz)
    return out_mz[o], out_it[o]


@njit(parallel=True, cache=True)
def _sims(qa, lb, mz, it, off, prec):
    n = len(qa)
    plain = np.zeros(n)
    shift = np.zeros(n)
    for t in prange(n):
        a, b = qa[t], lb[t]
        ma, ia = mz[off[a] : off[a + 1]], it[off[a] : off[a + 1]]
        mb, ib = mz[off[b] : off[b + 1]], it[off[b] : off[b + 1]]
        plain[t] = entropy_similarity(ma, ia, mb, ib, 0.01, 10.0, 1e9)
        d = prec[a] - prec[b]
        if abs(d) > 0.02:
            sm, si = _shifted(mb, ib, d)
            shift[t] = max(plain[t], entropy_similarity(ma, ia, sm, si, 0.01, 10.0, 1e9))
        else:
            shift[t] = plain[t]
    return plain, shift


def fingerprints(smiles: pl.Series) -> np.ndarray:
    cache = morgan_cache()
    rows = cache.rows(smiles, workers=8)
    idx, _, off = cache.arrays()
    return pack_morgan(np.asarray(idx), np.asarray(off), rows)


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    q = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet")
    rows = pl.read_parquet(
        DATA / "eval_lists/v1/rows.parquet",
        columns=["qid", "source", "is_key_rep", "incumbent_rank", "is_true", "metric_key", "issued_smiles"],
    )
    cands = (
        rows.filter(pl.col("source") == "listed", pl.col("is_key_rep"))
        .filter((pl.col("incumbent_rank") <= TOP) | pl.col("is_true"))
        .select("qid", "incumbent_rank", "is_true", "metric_key", pl.col("issued_smiles").alias("smiles"))
        .unique(["qid", "metric_key"])
    )
    print("candidates", cands.height, flush=True)

    # Usable library: the eval protocol's mask, then copies of any query spectrum.
    store = reference_store()
    usable = eval_library(
        store,
        read_queries(DATA / "splits/queries.parquet"),
        np.load(DATA / "splits/train_excluded_spectra.npy"),
        np.load(DATA / "splits/train_excluded_mols.npy"),
    )
    qspec = np.unique(np.concatenate(q["spectra"].to_list()))
    usable &= ~Mirrors.open().copies(qspec)
    usable &= store.high_res
    lib = reference_structures(["mol_id", "key", "smiles"])
    has = np.zeros(lib.height, bool)
    has[store.mol_id[usable]] = True
    lib = lib.filter(pl.Series(has[lib["mol_id"].to_numpy()]) & pl.col("smiles").is_not_null())
    print("usable spectra", int(usable.sum()), "library structures", lib.height, flush=True)

    # Spectra per library mol (capped), by mode.
    spec = (
        pl.DataFrame({"lidx": np.flatnonzero(usable), "mol_id": store.mol_id[usable]})
        .with_columns(mode=pl.Series(store.meta["mode"].to_numpy()[usable]))
        .group_by("mol_id", "mode")
        .head(MAX_REF)
    )

    fc = fingerprints(cands["smiles"])
    fl = fingerprints(lib["smiles"])
    idx, sim = _topk(fc, fl, K + 1)
    lib_mol = lib["mol_id"].to_numpy()
    lib_key = lib["key"].to_numpy()
    rel = pl.DataFrame(
        {
            "c": np.repeat(np.arange(cands.height), K + 1),
            "rank": np.tile(np.arange(K + 1), cands.height),
            "mol_id": lib_mol[idx.ravel()],
            "rel_key": lib_key[idx.ravel()],
            "tan": sim.ravel(),
        }
    ).filter(pl.col("tan") >= 0)
    cands = cands.with_row_index("c")
    rel = rel.join(cands.select("c", "qid", "metric_key"), on="c").with_columns(
        own=pl.col("rel_key") == pl.col("metric_key")
    )

    # Placebo spectra: the judged query of nearest precursor mass with another key.
    qq = q.select("qid", "key", "mass", "spectra").sort("mass")
    mass = qq["mass"].to_numpy()
    keys = qq["key"].to_numpy()
    plc = np.full(qq.height, -1, np.int64)
    for i in range(qq.height):
        lo, hi = i - 1, i + 1
        while lo >= 0 and keys[lo] == keys[i]:
            lo -= 1
        while hi < qq.height and keys[hi] == keys[i]:
            hi += 1
        near = [j for j in (lo, hi) if 0 <= j < qq.height]
        plc[i] = min(near, key=lambda j: abs(mass[j] - mass[i]))
    assert (plc >= 0).all()
    qq = qq.with_columns(placebo_qid=qq["qid"].gather(plc))
    qmode = store.meta["mode"].to_numpy()
    qs = q.select("qid", "spectra").explode("spectra").rename({"spectra": "qidx"})
    qs = qs.with_columns(mode=pl.Series(qmode[qs["qidx"].to_numpy()]))
    plq = (
        qq.select("qid", "placebo_qid")
        .join(qs.rename({"qid": "placebo_qid"}), on="placebo_qid")
        .select("qid", "qidx", "mode")
    )

    def spectral(qspectra: pl.DataFrame, tag: str) -> pl.DataFrame:
        pairs = (
            rel.select("c", "qid", "mol_id")
            .unique()
            .join(qspectra, on="qid")
            .join(spec, on=["mol_id", "mode"])
        )
        plain, shift = _sims(
            pairs["qidx"].to_numpy(),
            pairs["lidx"].to_numpy(),
            np.asarray(store.mz),
            np.asarray(store.intensity),
            store.peak_off,
            store.precursor_mz,
        )
        print(tag, "pairs", pairs.height, flush=True)
        return (
            pairs.with_columns(pl.Series("p", plain), pl.Series("s", shift))
            .group_by("c", "mol_id")
            .agg(pl.col("p").max().alias("p" + tag), pl.col("s").max().alias("s" + tag))
        )

    rel = rel.join(spectral(qs, ""), on=["c", "mol_id"], how="left").join(
        spectral(plq, "_pl"), on=["c", "mol_id"], how="left"
    )
    rel.write_parquet(OUT / "relations.parquet")

    def per_cand(r: pl.DataFrame, tag: str) -> pl.DataFrame:
        return r.group_by("c").agg(
            pl.col("tan").max().alias(f"tan_{tag}"),
            pl.col("own").any().alias(f"own_{tag}"),
            pl.col("p").max().alias(f"pmax_{tag}"),
            pl.col("s").max().alias(f"smax_{tag}"),
            (pl.col("tan") * pl.col("s")).max().alias(f"tws_{tag}"),
            (pl.col("tan") * pl.col("s_pl")).max().alias(f"tws_pl_{tag}"),
            pl.col("s_pl").max().alias(f"smax_pl_{tag}"),
            pl.col("s").sort_by("tan", descending=True).first().alias(f"s1_{tag}"),
            pl.col("s_pl").sort_by("tan", descending=True).first().alias(f"s1_pl_{tag}"),
        )

    out = cands.join(per_cand(rel, "dep"), on="c", how="left").join(
        per_cand(rel.filter(~pl.col("own")), "rel"), on="c", how="left"
    )
    out = out.join(q.select("qid", "pool", "cls", "judge_weight", "nn_lib"), on="qid")
    out.write_parquet(OUT / "cands.parquet")
    return dict(candidates=cands.height, relations=rel.height, usable_spectra=int(usable.sum()))


if __name__ == "__main__":
    with Scope(interval=0.2) as scope:
        r = run()
    (OUT / "build.json").write_text(json.dumps(r | {"scope": scope.report()}, indent=1, default=str))
    print(json.dumps(r), file=sys.stderr)
