"""Relations between a query's candidates and its spectral neighbours' structures (joint line).

For every bench v3 np C2 query with a clean-refit roster (truth formula, eval_v2g pool) and every other np-ex query
linked to it (netseed modified cosine >= .5), computes per candidate row: Morgan r2 Tanimoto to the neighbour's
structure and the one-edit relation of `truthrel` (formula difference one tailoring step, smaller embeds in larger
with generic bonds; isomers: same generic Murcko scaffold). The neighbour structure is the neighbour's TRUE structure
here (the oracle); `--structures` can pass any other (qid -> SMILES list) for realistic messages.

Writes rel.parquet: (qid, ordinal, neighbour, slot, tan, edit), one row per candidate x neighbour structure.
"""

from __future__ import annotations

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi.chem import formula_vector, parse_formula

RDLogger.DisableLog("rdApp.*")
DATA = Path("/home/marvin/Documents/repositories/casmi/data")
REFIT = DATA / "tmp/bench_20261120/refit/whole-source-v2/matched-inverse"
CHUNK = 2000
GENERIC = Chem.AdjustQueryParameters.NoAdjustments()
GENERIC.makeBondsGeneric = True


def _scaffold(m) -> str:
    try:
        core = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m))
        return Chem.MolToSmiles(core) if core.GetNumAtoms() else ""
    except Exception:  # noqa: BLE001
        return ""


def _tailoring_vectors() -> set[tuple]:
    from casmi.studies.netseed import TAILORING
    out = set()
    for f in TAILORING:
        v = tuple(formula_vector(parse_formula(f)).tolist())
        out |= {v, tuple(-x for x in v)}
    return out


def one_query(task: tuple[int, list[int], list[str], list[tuple[int, int, str]]]) -> pl.DataFrame:
    """task = (qid, ordinals, candidate smiles, [(neighbour qid, slot, neighbour smiles)])."""
    qid, ordinals, smiles, neighbours = task
    tailoring = _tailoring_vectors()
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    ok = np.array([m is not None for m in mols])
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m is not None else None for m in mols]
    valid = [f for f in fps if f is not None]
    heavy = np.array([m.GetNumHeavyAtoms() if m is not None else 0 for m in mols])
    formulas = np.stack([formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(m))) for m in mols if m is not None]
                        or [np.zeros(1, np.int64)])
    rows = np.flatnonzero(ok)  # formulas[i] is the formula of mols[rows[i]]
    scaffolds = None
    frames = []
    for nb, slot, nsmiles in neighbours:
        nm = Chem.MolFromSmiles(nsmiles) if nsmiles else None
        tan = np.full(len(mols), np.nan)
        edit = np.zeros(len(mols), bool)
        if nm is not None and ok.any():
            nfp = AllChem.GetMorganFingerprintAsBitVect(nm, 2, 2048)
            tan[ok] = DataStructs.BulkTanimotoSimilarity(nfp, valid)
            nf = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(nm)))
            nh = nm.GetNumHeavyAtoms()
            delta = nf[None, :] - formulas
            same = rows[~delta.any(1)]
            step = rows[[tuple(d) in tailoring for d in delta.tolist()]]
            if len(same):
                if scaffolds is None:
                    scaffolds = [(_scaffold(x) if x is not None else "") for x in mols]
                ns = _scaffold(nm)
                edit[same] = [bool(ns) and scaffolds[k] == ns for k in same]
            nq = Chem.AdjustQueryProperties(nm, GENERIC) if len(step) else None
            for k in step:
                if heavy[k] >= nh:
                    edit[k] = mols[k].HasSubstructMatch(nq)
                else:
                    edit[k] = nm.HasSubstructMatch(Chem.AdjustQueryProperties(mols[k], GENERIC))
        frames.append((np.full(len(mols), qid, np.uint32), np.asarray(ordinals, np.uint32),
                       np.full(len(mols), nb, np.int32), np.full(len(mols), slot, np.int16), tan.astype(np.float32), edit))
    return frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--structures", type=Path, help="parquet (qid, slot, smiles); default: neighbours' truths")
    ap.add_argument("--floor", type=float, default=0.5)
    ap.add_argument("--links", type=Path, help="directed (qid, neighbour, score, label) table replacing the eval links")
    ap.add_argument("--roster", type=Path, default=REFIT / "np-roster.parquet",
                    help="target rows (ordinal, qid, smiles); default: the whole np C2 roster")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    roster = pl.read_parquet(args.roster, columns=["ordinal", "qid", "smiles"])
    if args.links:
        both = pl.read_parquet(args.links).filter(pl.col("score") >= args.floor).select(q="qid", nb="neighbour")
    else:
        pairs = pl.read_parquet(DATA / "tmp/joint_20261121/relate/pairs_eval.parquet").filter(
            (pl.col("pool") == "np") & (pl.col("score") >= args.floor))
        both = pl.concat([pairs.select(q="a", nb="b"), pairs.select(q="b", nb="a")])
    both = both.with_columns(pl.col("q").cast(pl.Int64), pl.col("nb").cast(pl.Int64))
    c2 = set(roster["qid"].unique().to_list())
    both = both.filter(pl.col("q").is_in(list(c2)))
    if args.structures:
        struct = pl.read_parquet(args.structures)
    else:
        ev = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet", columns=["qid", "smiles"])
        struct = ev.select(pl.col("qid").cast(pl.Int64), slot=pl.lit(0, pl.Int16), smiles="smiles")
    nbs = both.join(struct.rename({"qid": "nb"}), on="nb")
    tasks = []
    groups = dict(roster.group_by("qid").agg("ordinal", "smiles").select("qid", pl.struct("ordinal", "smiles")).iter_rows())
    for (q,), sub in nbs.group_by("q"):
        rows = groups[q]
        neighbours = list(zip(sub["nb"].to_list(), sub["slot"].to_list(), sub["smiles"].to_list(), strict=True))
        for at in range(0, len(rows["ordinal"]), CHUNK):  # a worker holds one chunk's Mol objects at a time
            tasks.append((int(q), rows["ordinal"][at:at + CHUNK], rows["smiles"][at:at + CHUNK], neighbours))
    tasks.sort(key=lambda t: -len(t[1]) * len(t[3]))
    print(f"{len({t[0] for t in tasks})} queries in {len(tasks)} chunks, {sum(len(t[1]) * len(t[3]) for t in tasks)} candidate x neighbour pairs", flush=True)
    del roster, groups, nbs
    cols = [[] for _ in range(6)]
    # spawn: forked children of a process whose polars thread pool is running deadlock (futex), and a fork
    # would also share the parent's roster pages; spawned workers get only their own task.
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for frames in pool.map(one_query, tasks, chunksize=1):
            for f in frames:
                for c, v in zip(cols, f, strict=True):
                    c.append(v)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    names = ("qid", "ordinal", "neighbour", "slot", "tan", "edit")
    pl.DataFrame({n: np.concatenate(c) for n, c in zip(names, cols, strict=True)}).write_parquet(args.out)


if __name__ == "__main__":
    main()
