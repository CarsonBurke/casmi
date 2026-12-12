"""One structural-family closure over every corpus molecule, and a fold per family.

Two molecules are related when they share a metric identity (any `train_ik14s` alias), a heavy-atom skeleton or a
Murcko scaffold, or have Morgan Tanimoto >= `TANIMOTO`. All four are answer-independent and computed once over the
whole corpus.

The transitive closure of all four cannot be the fold unit: single linkage at 0.65 chains 98,073 of the 274,194
molecules (68 % of the NP-like ones) into one component, and still 22,365 at 0.85. So:

  family   a component of the three label relations (identity, skeleton, scaffold). Never crosses folds.
  fold     a partition of the families that cuts few neighbour edges: components of the full closure go whole to a
           fold, except the giant one, which balanced label propagation splits along its sparse cuts.
  buffer   `buffer` bit k marks a molecule outside fold k with a Morgan neighbour inside it.

`fit_mask(held)` is the only way to choose what a component may be fitted on when the folds `held` are judged (or are
the labels of a downstream fit): molecules in no held fold and in no held fold's buffer. A judged molecule then has
no related molecule in the fit, which is the property the closure was for; what the buffer costs is ~1 % of the corpus
per fold instead of a third of it.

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


def assign(weight: np.ndarray, size: np.ndarray, start: np.ndarray, folds: int = FOLDS) -> np.ndarray:
    """A fold per unit: heaviest first to the fold with the least load so far, `start` the loads already placed."""
    heap = [(float(start[f]), 0, f) for f in range(folds)]
    heapq.heapify(heap)
    fold = np.empty(len(weight), np.int8)
    for i in np.lexsort((np.arange(len(weight)), -size, -weight)):
        w, rows, dest = heap[0]
        fold[i] = dest
        heapq.heapreplace(heap, (w + weight[i], rows + int(size[i]), dest))
    return fold


def propagate(adjacency, weight: np.ndarray, folds: int, seed: int, balance: float = 2.0, sweeps: int = 80) -> np.ndarray:
    """Balanced label propagation: each node takes the label holding most of its edge weight, less a penalty that
    grows with the label's load, so the parts stay near equal while the cut follows the graph's sparse places."""
    from scipy.sparse import csr_matrix

    n = adjacency.shape[0]
    rng = np.random.default_rng(seed)
    label = rng.integers(0, folds, n)
    target = weight.sum() / folds
    for _ in range(sweeps):
        moved = 0
        for chunk in np.array_split(rng.permutation(n), 50):
            onehot = csr_matrix((np.ones(n), (np.arange(n), label)), shape=(n, folds))
            load = np.asarray(onehot.T @ weight).ravel()
            score = (adjacency[chunk] @ onehot).toarray() - balance * (load / target)[None, :] * weight[chunk, None]
            new = score.argmax(1)
            moved += int((new != label[chunk]).sum())
            label[chunk] = new
        if moved < n * 1e-4:
            break
    return label


def buffers(fold: np.ndarray, a: np.ndarray, b: np.ndarray, folds: int = FOLDS) -> np.ndarray:
    """Per molecule, a bit per fold it is not in but has a neighbour (edge a-b) in."""
    out = np.zeros(len(fold), np.uint8)
    cut = fold[a] != fold[b]
    np.bitwise_or.at(out, a[cut], (1 << fold[b[cut]]).astype(np.uint8))
    np.bitwise_or.at(out, b[cut], (1 << fold[a[cut]]).astype(np.uint8))
    return out


def fit_mask(fold: np.ndarray, buffer: np.ndarray, held: tuple[int, ...]) -> np.ndarray:
    """The molecules a component may be fitted on when the folds `held` are judged or label a downstream fit."""
    bits = np.uint8(sum(1 << k for k in held))
    return ~np.isin(fold, held) & ((buffer & bits) == 0)


def aliases(corpus: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Edges between corpus rows that share any identity alias (the metric key or a `train_ik14s` key)."""
    keys = corpus.select(pl.int_range(pl.len()).alias("row"), pl.concat_list("key", "train_ik14s").alias("k"))
    keys = keys.explode("k", empty_as_null=True).filter(pl.col("k").is_not_null() & (pl.col("k") != "")).unique()
    first = keys.group_by("k").agg(pl.col("row").min().alias("first"))
    pairs = keys.join(first, on="k")
    return pairs["row"].to_numpy(), pairs["first"].to_numpy()


def relations(workers: int = 4) -> dict:
    """The corpus's label relations (per-molecule labels) and neighbour edges; cached under OUT."""
    from casmi.structure.digests import skeletons

    path = OUT / "relations.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return dict(z)
    corpus = pl.read_parquet(CORPUS).sort("mol_id")
    n = corpus.height
    assert corpus["mol_id"].to_numpy().tolist() == list(range(n)), "mol_id is the corpus row"
    smiles = corpus["smiles"].to_list()
    bits = np.ascontiguousarray(np.load(ANCHOR_FP, mmap_mode="r"))
    assert bits.shape[0] == n
    skel = skeletons(smiles, workers, extend=False)
    scaf = scaffolds(smiles, workers)
    _, scaf_id = np.unique(scaf.astype(str), return_inverse=True)
    scaf_id = np.where(scaf.astype(str) == "", -1, scaf_id)
    alias_a, alias_b = aliases(corpus)
    a, b = neighbour_edges(bits)
    out = dict(skeleton=skel, scaffold=scaf_id.astype(np.int64), alias_a=alias_a, alias_b=alias_b,
               morgan_a=a.astype(np.int32), morgan_b=b.astype(np.int32))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def build(workers: int = 4, seeds: int = 4) -> tuple[pl.DataFrame, dict]:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    corpus = pl.read_parquet(CORPUS).sort("mol_id")
    n = corpus.height
    r = relations(workers)
    a, b = r["morgan_a"].astype(np.int64), r["morgan_b"].astype(np.int64)
    label = [(r["alias_a"], r["alias_b"]), label_edges(r["skeleton"], r["skeleton"] != 0),
             label_edges(r["scaffold"], r["scaffold"] >= 0)]
    family = components(n, np.concatenate([e[0] for e in label]), np.concatenate([e[1] for e in label]))
    ids, inverse, size = np.unique(family, return_inverse=True, return_counts=True)
    m = len(ids)
    judged = corpus["libs"].list.eval(pl.element().str.starts_with("enveda")).list.any().fill_null(False).to_numpy()
    judged = judged.astype(bool)
    load = np.bincount(inverse, weights=judged.astype(float))  # timsTOF molecules per family: what folds balance
    graph = coo_matrix((np.ones(len(a), np.float32), (inverse[a], inverse[b])), shape=(m, m)).tocsr()
    graph = graph + graph.T
    graph.setdiag(0)
    graph.eliminate_zeros()
    count, comp = connected_components(graph, directed=False)
    comp_size = np.bincount(comp, weights=size)
    comp_load = np.bincount(comp, weights=load)
    giant = int(np.argmax(comp_size))
    inside = np.flatnonzero(comp == giant)
    sub = graph[inside][:, inside].tocsr()
    weight = size[inside].astype(np.float64)
    best = None
    for seed in range(seeds):
        part = propagate(sub, weight, FOLDS, seed)
        trial = np.zeros(m, np.int8)
        trial[inside] = part
        cost = int(np.count_nonzero(buffers(np.where(comp[inverse] == giant, trial[inverse], 0), a, b)))
        if best is None or cost < best[0]:
            best = (cost, part)
    fam_fold = np.full(m, -1, np.int8)
    fam_fold[inside] = best[1]
    start = np.bincount(best[1], weights=load[inside], minlength=FOLDS)
    others = np.flatnonzero(np.arange(count) != giant)
    comp_fold = np.full(count, -1, np.int8)
    comp_fold[others] = assign(comp_load[others], comp_size[others], start)
    rest = fam_fold < 0
    fam_fold[rest] = comp_fold[comp[rest]]
    fold = fam_fold[inverse]
    buffer = buffers(fold, a, b)
    census = {
        "molecules": n, "tanimoto": TANIMOTO[0] / TANIMOTO[1], "families": m, "largest_families": np.sort(size)[-5:].tolist(),
        "closure_components": int(count), "giant_component": int(comp_size[giant]), "giant_families": int(len(inside)),
        "neighbour_edges": int(len(a)), "cut_edges": int((fold[a] != fold[b]).sum()),
        "folds": [{"molecules": int((fold == k).sum()), "families": int((fam_fold == k).sum()),
                   "timstof": int(judged[fold == k].sum()), "buffer": int(((buffer >> k) & 1).sum()),
                   "fit": int(fit_mask(fold, buffer, (k,)).sum())} for k in range(FOLDS)],
    }
    table = pl.DataFrame({"mol_id": corpus["mol_id"], "key": corpus["key"], "family": family.astype(np.uint32),
                          "component": comp[inverse].astype(np.uint32), "fold": fold, "buffer": buffer})
    return table, census


def load() -> pl.DataFrame:
    return pl.read_parquet(OUT / "folds.parquet")


if __name__ == "__main__":
    import os

    table, census = build(int(os.environ.get("CASMI_THREADS", "4")))
    table.write_parquet(OUT / "folds.parquet")
    (OUT / "folds.json").write_text(json.dumps(census, indent=2) + "\n")
    print(json.dumps(census, indent=2))
