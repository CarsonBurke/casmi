"""Site-aware analog transfer (P9): does the query shift the analog's peaks where the candidate differs from it?

A spectral analog A (a library structure with a measured spectrum, `data/eval_v2/analogs_rows.parquet`, the
query's own structure excluded unless C1) differs from a same-formula candidate c by a formula delta d, which is
exact because the query formula is known. If c is A modified at some site, A's fragment ions that contain the
site appear in the query shifted by d; the others appear unshifted. Same-formula candidates differ in where
they differ from A, so they predict different shift patterns from the same measured peaks. `ana_*` reads only
the global Tanimoto to A, which is nearly constant across near-isomers.

For each of A's strongest peaks p (cleaned spectrum `lib_row`; query spectra of the same adduct):
    S_p, U_p   the query has a peak at mz_p + d / at mz_p (TOL)
    pi_p       share of A's explaining fragments (connected, <= 2 cuts, +-2 H, matched by loss from A's
               precursor) that contain a site atom: an atom of A whose radius-1 environment c lacks
    agreement  sum_p w_p (S_p - U_p)(2 pi_p - 1) / sum_p w_p over explained peaks with S_p xor U_p,
               w = sqrt(intensity)
Per candidate: `ts_top` (most similar usable analog) and `ts_mean` (similarity-weighted mean over usable
analogs, similarity >= MIN_SIM). Isomeric analogs (d = 0) carry no shift and are skipped. Scored rows are
each query's top TOP_N by A3's out-of-fold `rank_score`; other rows are null.

    CUDA_VISIBLE_DEVICES= uv run python -m casmi.studies.transfer [--top 50] [--workers 16]
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger

from casmi.analogs import _clean
from casmi.chem import formula_mass, mol_formula_and_mass, parse_formula
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"
ANALOGS = ROOT / "data/eval_v2/analogs_rows.parquet"
QUERIES = ROOT / "data/splits/queries.parquet"
STRUCTURES = ROOT / "data/corpus/structures.parquet"
H = 1.00782503207
TOL = 0.01
MIN_SIM = 0.5
MAX_ANALOGS = 4
ANALOG_PEAKS = 30
MAX_BONDS = 90
COLUMNS = ("ts_top", "ts_mean")

RDLogger.DisableLog("rdApp.*")
_store: SpectrumStore | None = None


def _find(parent: list[int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def fragments(mol: Chem.Mol) -> list[tuple[frozenset[int], float]]:
    """Connected heavy-atom fragments from <= 2 bond cuts (the whole molecule included) with their masses."""
    n = mol.GetNumAtoms()
    pt = Chem.GetPeriodicTable()
    am = np.array([pt.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H
                   for a in mol.GetAtoms()])
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    out = {frozenset(range(n)): float(am.sum())}
    for r in (1, 2):
        for cut in itertools.combinations(range(len(edges)), r):
            parent = list(range(n))
            cs = set(cut)
            for k, (a, b) in enumerate(edges):
                if k not in cs:
                    ra, rb = _find(parent, a), _find(parent, b)
                    if ra != rb:
                        parent[ra] = rb
            comp: dict[int, list[int]] = {}
            for i in range(n):
                comp.setdefault(_find(parent, i), []).append(i)
            if len(comp) > 1:
                for v in comp.values():
                    out.setdefault(frozenset(v), float(am[v].sum()))
    return list(out.items())


def environments(mol: Chem.Mol) -> list[tuple]:
    """Each atom's radius-1 environment: its own invariants and its bonded neighbours'."""
    def atom(a: Chem.Atom) -> tuple:
        return a.GetAtomicNum(), a.GetTotalNumHs(), a.GetFormalCharge(), a.GetIsAromatic(), a.IsInRing()
    return [(atom(a), tuple(sorted((b.GetBondTypeAsDouble(), *atom(b.GetOtherAtom(a))) for b in a.GetBonds())))
            for a in mol.GetAtoms()]


def site(a: Chem.Mol, c: Chem.Mol) -> set[int] | None:
    """A's atoms where c differs from it: atoms whose radius-1 environment c has fewer copies of (every copy
    of such an environment, since which one changed is not identified). An MCS map is exact but takes
    seconds on large natural products; this is linear."""
    env_a, have = environments(a), Counter(environments(c))
    need = Counter(env_a)
    out = {i for i, e in enumerate(env_a) if need[e] > have[e]}
    return out or None


def _init() -> None:
    global _store
    _store = SpectrumStore()


def _query(job: tuple) -> list[tuple]:
    """(qid, ik14, ts_top, ts_mean) for one query's scored candidates."""
    qid, spectra, cands, analogs = job
    store = _store
    assert store is not None
    qspec = {}
    for s in spectra:
        p = _clean(*store.peaks(int(s)), float(store.precursor_mz[s]))
        qspec.setdefault(int(store.adduct_id[s]), []).append(p[:, 0].astype(np.float64))
    mols = {ik: Chem.MolFromSmiles(smi) for ik, smi, _ in cands}
    scores: dict[str, list[tuple[float, float]]] = {ik: [] for ik, _, _ in cands}
    for smi_a, sim, row in analogs:
        a = Chem.MolFromSmiles(smi_a)
        if a is None or a.GetNumBonds() > MAX_BONDS or int(store.adduct_id[row]) not in qspec:
            continue
        pk = _clean(*store.peaks(int(row)), float(store.precursor_mz[row]))
        if len(pk) == 0:
            continue
        pk = pk[np.argsort(-pk[:, 1])[:ANALOG_PEAKS]]
        mz, w = pk[:, 0].astype(np.float64), np.sqrt(pk[:, 1].astype(np.float64))
        qmz = np.concatenate(qspec[int(store.adduct_id[row])])
        _, mass_a = mol_formula_and_mass(a)
        loss = float(store.precursor_mz[row]) - mz  # neutral loss from A's precursor
        frs = fragments(a)
        fm = np.array([m for _, m in frs])
        hs = np.arange(-2, 3) * H
        expl = [[frs[k][0] for k in np.flatnonzero(np.abs(loss[p] - (mass_a - fm)[:, None] - hs[None]).min(1) <= TOL)]
                for p in range(len(mz))]
        unshift = (np.abs(mz[:, None] - qmz[None]) <= TOL).any(1)
        by_delta: dict[float, np.ndarray] = {}
        for ik, _, formula in cands:
            c = mols[ik]
            d = formula_mass(parse_formula(formula)) - mass_a
            if c is None or abs(d) < 0.5:
                continue
            key = round(d, 4)
            if key not in by_delta:
                by_delta[key] = (np.abs(mz[:, None] + d - qmz[None]) <= TOL).any(1)
            shift = by_delta[key]
            st = site(a, c)
            if st is None:
                continue
            num = den = 0.0
            for p in range(len(mz)):
                if not expl[p] or shift[p] == unshift[p]:
                    continue
                pi = np.mean([bool(f & st) for f in expl[p]])
                num += w[p] * (float(shift[p]) - float(unshift[p])) * (2 * pi - 1)
                den += w[p]
            if den > 0:
                scores[ik].append((num / den, sim))
    out = []
    for ik, s in scores.items():
        if s:
            v, sw = np.array([x for x, _ in s]), np.array([y for _, y in s])
            out.append((qid, ik, float(v[0]), float((v * sw).sum() / sw.sum())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--queries", type=int, default=0, help="score only the first N queries (a timing check)")
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/transfer_20261106/transfer.parquet")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    t = (pl.read_parquet(SHORT, columns=["qid", "ik14", "smiles", "formula", "rank_score"])
         .filter(pl.col("rank_score").rank("ordinal", descending=True).over("qid") <= args.top))
    q = pl.read_parquet(QUERIES).with_row_index("qid").select("qid", "spectra")
    smiles = pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles"]).cast({"mol_id": pl.Int64})
    an = (pl.read_parquet(ANALOGS).filter(pl.col("sim") >= MIN_SIM).join(smiles, on="mol_id")
          .sort(["qid", "sim"], descending=[False, True]).group_by("qid", maintain_order=True).head(MAX_ANALOGS))
    cands = t.group_by("qid").agg(pl.struct("ik14", "smiles", "formula").alias("c"))
    jobs = (q.with_columns(pl.col("qid").cast(pl.UInt32)).join(cands, on="qid")
            .join(an.group_by("qid").agg(pl.struct("smiles", "sim", "lib_row").alias("a")), on="qid"))
    work = [(r["qid"], r["spectra"], [(c["ik14"], c["smiles"], c["formula"]) for c in r["c"]],
             [(a["smiles"], a["sim"], a["lib_row"]) for a in r["a"]]) for r in jobs.iter_rows(named=True)]
    work = work[:args.queries] if args.queries else work
    print(f"{t.height} rows of {t['qid'].n_unique()} queries; {len(work)} queries with analogs >= {MIN_SIM}", flush=True)
    rows = []
    # forkserver: forking a process that has started polars threads can deadlock the children.
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("forkserver"), initializer=_init) as ex:
        for k, r in enumerate(ex.map(_query, work, chunksize=1)):
            rows += r
            if k % 250 == 0:
                print(f"  {k}/{len(work)} queries, {len(rows)} scored rows, {time.time() - t0:.0f}s", flush=True)
    out = pl.DataFrame(rows, schema={"qid": pl.UInt32, "ik14": pl.Utf8, "ts_top": pl.Float64, "ts_mean": pl.Float64},
                       orient="row")
    out.write_parquet(args.out)
    print(out.describe(), flush=True)
    print(f"wrote {args.out} ({out.height} rows) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
