"""One structural-family closure over every corpus molecule, and a fold per family.

A family is a connected component of the corpus under four answer-independent relations between structures:
the same metric identity (any shared `train_ik14s` alias), the same heavy-atom skeleton, the same Murcko scaffold,
and Morgan Tanimoto >= `TANIMOTO`. The closure is computed once over the whole corpus (never re-closed on a
subset: a subset's components can split a family). Every learned component of a judged score is fitted on the
molecules of the other folds only, so a judged molecule's copies, tautomers, scaffold mates and near neighbours
are all outside its fit.

    uv run python -m casmi.crossfit.folds          # writes OUT/folds.parquet and OUT/folds.json
"""

from __future__ import annotations

import heapq
import json

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.crossfit import FOLDS, OUT, ROOT

CORPUS = ROOT / "data/corpus/structures.parquet"
ANCHOR_FP = ROOT / "data/e2s/isomers/anchors/fp.npy"
TANIMOTO = (13, 20)  # 0.65 as a ratio: T >= p/q  <=>  (p+q) * hamming <= (q-p) * (|a|+|b|)


@njit(cache=True, inline="always")
def _pop(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True, parallel=True)
def _neighbour_edges(bits, folded, count, stop, p, q, cap):
    """Pairs (i < j in count order) with Tanimoto >= p/q. Rows are sorted by popcount, so the partners of i lie in
    i+1:stop[i]; XOR-folded words give a lower bound on the Hamming distance that rejects most pairs in 4 words."""
    n = len(bits)
    out = np.full((n, cap), -1, np.int32)
    over = np.zeros(n, np.int64)
    for i in prange(n):
        k = 0
        for j in range(i + 1, stop[i]):
            limit = (q - p) * (count[i] + count[j])
            h = 0
            for w in range(folded.shape[1]):
                h += _pop(folded[i, w] ^ folded[j, w])
            if (p + q) * h > limit:
                continue
            h = 0
            for w in range(bits.shape[1]):
                h += _pop(bits[i, w] ^ bits[j, w])
            if (p + q) * h <= limit:
                if k < cap:
                    out[i, k] = j
                    k += 1
                else:
                    over[i] += 1
    return out, over


def neighbour_edges(bits: np.ndarray, threshold: tuple[int, int] = TANIMOTO) -> tuple[np.ndarray, np.ndarray]:
    """Edges (a, b) between rows of packed fingerprints `bits` (n, words) whose Tanimoto is at least `threshold`.
    A row with more than `cap` partners keeps `cap` of them plus a chain through the rest: the partners of one row
    are found again from each other only if they are neighbours themselves, so the cap is raised until none overflow."""
    p, q = threshold
    count = np.bitwise_count(bits).sum(axis=1, dtype=np.int64)
    order = np.argsort(count, kind="stable")
    c, b = count[order], np.ascontiguousarray(bits[order])
    folded = np.bitwise_xor.reduce(b.reshape(len(b), 8, -1), axis=1)
    stop = np.searchsorted(c, (q * c) // p, side="right")  # T >= p/q needs |b| <= |a| * q/p
    cap = 64
    while True:
        out, over = _neighbour_edges(b, folded, c, stop, p, q, cap)
        if not over.any():
            break
        cap *= 4
    i, k = np.nonzero(out >= 0)
    return order[i], order[out[i, k]]


def components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per row, the smallest row of its connected component under the edges (a, b)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n))
    _, label = connected_components(g, directed=False)
    first = np.full(label.max() + 1, n, np.int64)
    np.minimum.at(first, label, np.arange(n, dtype=np.int64))
    return first[label]


def label_edges(labels: np.ndarray, valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Edges joining every row to the first row with its label (rows where `valid` is False join nothing)."""
    rows = np.arange(len(labels)) if valid is None else np.flatnonzero(valid)
    _, start, inverse = np.unique(labels[rows], return_index=True, return_inverse=True)
    return rows, rows[start[inverse]]


def _scaffolds(smiles: list[str]) -> list[str]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out.append("")
            continue
        Chem.RemoveStereochemistry(mol)
        try:
            out.append(Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol)))
        except Exception:  # noqa: BLE001  a structure RDKit cannot scaffold joins no scaffold family
            out.append("")
    return out


def scaffolds(smiles: list[str], workers: int) -> np.ndarray:
    """Murcko scaffold SMILES (stereo-free) per structure; "" for an acyclic or unreadable one."""
    import multiprocessing as mp

    chunks = [smiles[i:i + 4096] for i in range(0, len(smiles), 4096)]
    with mp.get_context("forkserver").Pool(workers) as pool:
        return np.array([s for part in pool.imap(_scaffolds, chunks) for s in part], dtype=object)


def assign(family: np.ndarray, load: np.ndarray, folds: int = FOLDS) -> np.ndarray:
    """A fold per row, constant on a family: families go largest first to the fold with the least `load` so far
    (ties: fewest rows). `load` is the per-row weight to balance (e.g. 1 for a judged molecule)."""
    ids, inverse, size = np.unique(family, return_inverse=True, return_counts=True)
    weight = np.bincount(inverse, weights=load)
    heap = [(0.0, 0, f) for f in range(folds)]
    fold = np.empty(len(ids), np.int8)
    for i in np.lexsort((ids, -size, -weight)):
        w, rows, dest = heap[0]
        fold[i] = dest
        heapq.heapreplace(heap, (w + weight[i], rows + int(size[i]), dest))
    return fold[inverse]


def aliases(corpus: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Edges between corpus rows that share any identity alias (the metric key or a `train_ik14s` key)."""
    keys = corpus.select(pl.int_range(pl.len()).alias("row"), pl.concat_list("key", "train_ik14s").alias("k")).explode("k", empty_as_null=True)
    keys = keys.filter(pl.col("k").is_not_null() & (pl.col("k") != "")).unique()
    first = keys.group_by("k").agg(pl.col("row").min().alias("first"))
    pairs = keys.join(first, on="k")
    return pairs["row"].to_numpy(), pairs["first"].to_numpy()


def build(workers: int = 4) -> tuple[pl.DataFrame, dict]:
    from casmi.structure.digests import skeletons

    corpus = pl.read_parquet(CORPUS).sort("mol_id")
    n = corpus.height
    assert corpus["mol_id"].to_numpy().tolist() == list(range(n)), "mol_id is the corpus row"
    smiles = corpus["smiles"].to_list()
    bits = np.load(ANCHOR_FP, mmap_mode="r")
    assert bits.shape[0] == n
    bits = np.ascontiguousarray(bits)
    skel = skeletons(smiles, workers, extend=False)
    scaf = scaffolds(smiles, workers)
    edges = {
        "alias": aliases(corpus),
        "skeleton": label_edges(skel, skel != 0),
        "scaffold": label_edges(scaf, scaf != ""),
        "morgan": neighbour_edges(bits),
    }
    census = {"molecules": n, "tanimoto": TANIMOTO[0] / TANIMOTO[1], "edges": {k: int(len(a)) for k, (a, _) in edges.items()}}
    a = np.concatenate([e[0] for e in edges.values()])
    b = np.concatenate([e[1] for e in edges.values()])
    family = components(n, a, b)
    for name in edges:  # what each relation alone would close, for the record
        alone = components(n, *edges[name])
        census[f"components_{name}_alone"] = int(np.unique(alone).size)
    judged = corpus["libs"].list.eval(pl.element().str.starts_with("enveda")).list.any().fill_null(False).to_numpy().astype(bool)
    fold = assign(family, judged.astype(float))
    sizes = np.unique(family, return_counts=True)[1]
    census.update(
        families=int(len(sizes)),
        largest=sorted(sizes.tolist())[-5:],
        singletons=int((sizes == 1).sum()),
        folds=[{"molecules": int((fold == f).sum()), "families": int(np.unique(family[fold == f]).size),
                "timstof": int(judged[fold == f].sum())} for f in range(FOLDS)],
    )
    table = pl.DataFrame({"mol_id": corpus["mol_id"], "key": corpus["key"], "family": family.astype(np.uint32),
                          "fold": fold, "scaffold": pl.Series(scaf.tolist(), dtype=pl.String), "skeleton": skel})
    return table, census


if __name__ == "__main__":
    import os

    table, census = build(int(os.environ.get("CASMI_THREADS", "4")))
    OUT.mkdir(parents=True, exist_ok=True)
    table.write_parquet(OUT / "folds.parquet")
    (OUT / "folds.json").write_text(json.dumps(census, indent=2) + "\n")
    print(json.dumps(census, indent=2))
