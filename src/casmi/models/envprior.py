"""How typical a candidate's atom environments are of natural products: a structure prior that separates
same-formula isomers, which the spectra barely do (`data/tmp/v10_iso/`: on stage 2's decisive pairs, the
wrong isomer's own reference spectra match the query almost as well as the truth's, AUC 0.62, and
bond-cut fragments reach the same peaks for both).

A candidate's environments are its Morgan environments up to radius `RADIUS` (unhashed 32-bit ids, without
chirality), which encode where substituents sit on a ring. Each environment's document frequency is counted
over two corpora of allowed structures (`data/db/structures.parquet`):
  - natural products: every COCONUT or LOTUS structure;
  - background: PubChem structures in neither, in the natural products' mass range, sampled by InChIKey
    prefix (`BG_PREFIXES`; InChIKey blocks are hashes, so the sample is uniform and reproducible).

A candidate's counts leave itself out: a structure in a corpus (by InChIKey first block) is counted among
the *other* structures only. So the score is the same for a known structure and for the same structure generated as novel, and
an eval truth withheld from the candidate databases (class 3) is not helped by its own corpus entry.

Scores per candidate (`env_scores`), the stage-2 table `casmi.rank` reads (`ENV_SCORES`):
  - `env_ratio`: mean over its environments of log(NP frequency / background frequency), add-one
    smoothed (Ertl's NP-likeness, on our corpora);
  - `env_np`: mean log1p of the environments' NP counts;
  - `env_np_min`: the smallest of those (its least natural-product-like environment);
  - `env_seen`: the share of its environments some other natural product has.

    python -m casmi.envprior build --out data/models/envprior.npz
    python -m casmi.envprior score --counts data/models/envprior.npz \\
        --candidates data/eval_v2g/shortlist_v3_frag_nosid_f.parquet --out data/eval_v2g/scores/envprior.parquet
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[3]
RADIUS = 2
BG_PREFIXES = ("AA", "AB", "AC", "AD")  # about 4 / 676 of PubChem
BG_MASS = (100.0, 1500.0)
ENV_SCORES = ("env_ratio", "env_np", "env_np_min", "env_seen")  # larger: more natural-product-like, as `casmi.rank.SCORES`


def _environment_chunk(smiles: list[str | None]) -> tuple[np.ndarray, np.ndarray]:
    """(environment ids concatenated, per-molecule counts; 0 when unparsable) of a chunk of SMILES."""
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS)
    parts = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if s is not None else None
        ids = np.zeros(0, np.uint32) if mol is None else np.fromiter(gen.GetSparseCountFingerprint(mol).GetNonzeroElements(), np.uint32)
        parts.append(np.sort(ids))
    return (np.concatenate(parts) if parts else np.zeros(0, np.uint32)), np.array([len(p) for p in parts], np.int64)


def environments(smiles: list[str | None], workers: int = 1, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Each molecule's distinct environment ids, ascending, in CSR form: (ids, offsets of len(smiles) + 1).
    Workers start by forkserver, as `casmi.chem.morgan_fingerprints`'."""
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)] or [[]]
    if workers <= 1 or len(parts) == 1:
        out = [_environment_chunk(p) for p in parts]
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver")) as ex:
            out = list(ex.map(_environment_chunk, parts))
    lens = np.concatenate([n for _, n in out])
    return np.concatenate([i for i, _ in out]), np.r_[0, np.cumsum(lens)]


@dataclass
class EnvCounts:
    """Document frequencies of environments (`ids` ascending) in the natural-product and background corpora,
    the corpora's sizes, and the InChIKey first blocks counted in each (for leaving a structure out)."""

    ids: np.ndarray  # uint32
    df_np: np.ndarray  # int32
    df_bg: np.ndarray  # int32
    np_keys: np.ndarray  # sorted, bytes (S14)
    bg_keys: np.ndarray

    @property
    def n_np(self) -> int:
        return len(self.np_keys)

    @property
    def n_bg(self) -> int:
        return len(self.bg_keys)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids=self.ids, df_np=self.df_np, df_bg=self.df_bg, np_keys=self.np_keys, bg_keys=self.bg_keys)

    @classmethod
    def load(cls, path: Path) -> EnvCounts:
        with np.load(path) as z:
            return cls(*(z[k] for k in ("ids", "df_np", "df_bg", "np_keys", "bg_keys")))


def count_environments(np_smiles: list[str], np_keys: list[str], bg_smiles: list[str], bg_keys: list[str],
                       workers: int = 1) -> EnvCounts:
    """`EnvCounts` of the two corpora (one structure per key)."""
    assert len(set(np_keys)) == len(np_keys) and len(set(bg_keys)) == len(bg_keys), "a structure counted twice"
    ids_np, _ = environments(np_smiles, workers)
    ids_bg, _ = environments(bg_smiles, workers)
    u_np, c_np = np.unique(ids_np, return_counts=True)  # each molecule's ids are distinct: counts are document frequencies
    u_bg, c_bg = np.unique(ids_bg, return_counts=True)
    ids = np.union1d(u_np, u_bg)
    df_np, df_bg = np.zeros(len(ids), np.int32), np.zeros(len(ids), np.int32)
    df_np[np.searchsorted(ids, u_np)] = c_np
    df_bg[np.searchsorted(ids, u_bg)] = c_bg
    return EnvCounts(ids, df_np, df_bg, np.sort(np.array(np_keys, "S14")), np.sort(np.array(bg_keys, "S14")))


def _member(keys: np.ndarray, ik14: np.ndarray) -> np.ndarray:
    i = np.searchsorted(keys, ik14).clip(max=max(len(keys) - 1, 0))
    return (keys[i] == ik14) if len(keys) else np.zeros(len(ik14), bool)


def env_scores(cands: pl.DataFrame, counts: EnvCounts, workers: int = 1) -> pl.DataFrame:
    """(qid, ik14, `ENV_SCORES`) of `cands` (qid, ik14, smiles); null for a structure without environments.
    Each structure is featurised once however many queries share it (from its first SMILES: a key drawn
    differently in two queries gets one score)."""
    uniq = cands.select("ik14", "smiles").unique("ik14", keep="first", maintain_order=True)
    ids, off = environments(uniq["smiles"].to_list(), workers)
    lens = np.diff(off)
    assert uniq["ik14"].null_count() == 0, "candidates need an InChIKey first block"
    keys = np.array(uniq["ik14"].to_list(), "S14")
    # Leave each structure out of the corpora it is in.
    own_np = np.repeat(_member(counts.np_keys, keys), lens).astype(np.int64)
    own_bg = np.repeat(_member(counts.bg_keys, keys), lens).astype(np.int64)
    at = np.searchsorted(counts.ids, ids).clip(max=max(len(counts.ids) - 1, 0))
    known = counts.ids[at] == ids if len(counts.ids) else np.zeros(len(ids), bool)
    # A member drawn differently from its corpus entry (a tautomer: about 5 in 10^5 of members' environments)
    # can have environments its entry lacks; their removal takes another structure's count, clamped at 0.
    df_np = np.where(known, counts.df_np[at], 0)
    df_bg = np.where(known, counts.df_bg[at], 0)
    df_np, df_bg = df_np - np.minimum(own_np, df_np), df_bg - np.minimum(own_bg, df_bg)
    n_np = counts.n_np - own_np  # per environment: the size of the corpus it was counted over
    n_bg = counts.n_bg - own_bg
    ratio = np.log((df_np + 1) / (n_np + 1)) - np.log((df_bg + 1) / (n_bg + 1))
    lnp = np.log1p(df_np)
    mol = np.repeat(np.arange(len(lens)), lens)

    def mean(x: np.ndarray) -> np.ndarray:
        return np.bincount(mol, x, minlength=len(lens)) / np.maximum(lens, 1)

    lo = np.full(len(lens), np.inf)
    np.minimum.at(lo, mol, lnp)
    empty = lens == 0
    out = uniq.select("ik14").with_columns(
        *(pl.Series(name, np.where(empty, np.nan, v)).fill_nan(None) for name, v in
          (("env_ratio", mean(ratio)), ("env_np", mean(lnp)), ("env_np_min", lo), ("env_seen", mean((df_np > 0).astype(np.float64))))))
    return cands.select("qid", "ik14").join(out, on="ik14", how="left", maintain_order="left")


def corpora(structures: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(natural products, background sample), each (ik14, smiles), from the structure database."""
    member = pl.col("in_coconut").fill_null(False) | pl.col("in_lotus").fill_null(False)
    lf = pl.scan_parquet(structures).select("ik14", "smiles", "mono", "in_pubchem", "in_coconut", "in_lotus")
    nat = lf.filter(member).select("ik14", "smiles").collect()
    bg = (lf.filter(pl.col("in_pubchem").fill_null(False) & ~member & pl.col("ik14").str.slice(0, 2).is_in(list(BG_PREFIXES))
                    & pl.col("mono").is_between(*BG_MASS))
          .select("ik14", "smiles").collect())
    return nat.unique("ik14", keep="first"), bg.unique("ik14", keep="first")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="count environments over the corpora")
    b.add_argument("--structures", type=Path, default=ROOT / "data/db/structures.parquet")
    b.add_argument("--out", type=Path, default=ROOT / "data/models/envprior.npz")
    s = sub.add_parser("score", help="a stage-2 score table for candidates (qid, ik14, smiles)")
    s.add_argument("--counts", type=Path, default=ROOT / "data/models/envprior.npz")
    s.add_argument("--candidates", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    for p in (b, s):
        p.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.perf_counter()
    if args.cmd == "build":
        nat, bg = corpora(args.structures)
        counts = count_environments(nat["smiles"].to_list(), nat["ik14"].to_list(), bg["smiles"].to_list(),
                                    bg["ik14"].to_list(), args.workers)
        counts.save(args.out)
        print(f"{counts.n_np} natural products, {counts.n_bg} background structures, {len(counts.ids)} environments; "
              f"{time.perf_counter() - t0:.0f} s", flush=True)
    else:
        cands = pl.read_parquet(args.candidates, columns=["qid", "ik14", "smiles"])
        out = env_scores(cands, EnvCounts.load(args.counts), args.workers)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.write_parquet(args.out)
        print(f"{out.height} candidates scored, {out['env_ratio'].null_count()} without environments; "
              f"{time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
