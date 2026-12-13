from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.pipeline.crossfit import FOLDS, OUT, ROOT

CORPUS = ROOT / "data/corpus/structures.parquet"
ANCHOR_FP = ROOT / "data/e2s/isomers/anchors/fp.npy"
TANIMOTO = (13, 20)
MIN_SCAFFOLD_RINGS = 2
GENERATION = "s2"
CLUSTER_DEFINITION = "Taylor-Butina at Tanimoto >= 0.65 on alias + skeleton + 2+-ring Murcko scaffold within fold"
PROPAGATE_BALANCE = (5.0, 2.0, 1.5, 2.0)


def generation(path: Path | str | None = None) -> str:
    meta = OUT / "folds.json" if path is None else Path(path)
    if not meta.exists():
        return GENERATION
    return str(json.loads(meta.read_text()).get("generation", "s1"))


@njit(cache=True, inline="always")
def _pop(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True, parallel=True)
def _neighbour_edges(bits, folded, count, stop, p, q, cap):
    n = len(bits)
    out = np.full((n, cap), -1, np.int32)
    over = np.zeros(n, np.int64)
    for i in prange(n):
        k = 0
        for j in range(i + 1, stop[i]):
            limit = (q - p) * (count[i] + count[j])
            h = np.uint64(0)
            for w in range(folded.shape[1]):
                h += _pop(folded[i, w] ^ folded[j, w])
            if (p + q) * np.int64(h) > limit:
                continue
            h = np.uint64(0)
            for w in range(bits.shape[1]):
                h += _pop(bits[i, w] ^ bits[j, w])
            if (p + q) * np.int64(h) <= limit:
                if k < cap:
                    out[i, k] = j
                    k += 1
                else:
                    over[i] += 1
    return out, over


def neighbour_edges(bits: np.ndarray, threshold: tuple[int, int] = TANIMOTO) -> tuple[np.ndarray, np.ndarray]:
    p, q = threshold
    count = np.bitwise_count(bits).sum(axis=1, dtype=np.int64)
    order = np.argsort(count, kind="stable")
    order = order[count[order] > 0]
    c, b = count[order], np.ascontiguousarray(bits[order])
    if not len(b):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    folded = np.bitwise_xor.reduce(b.reshape(len(b), 8, -1), axis=1)
    stop = np.searchsorted(c, (q * c) // p, side="right")
    cap = 64
    while True:
        out, over = _neighbour_edges(b, folded, c, stop, p, q, cap)
        if not over.any():
            break
        cap *= 4
    i, k = np.nonzero(out >= 0)
    return order[i], order[out[i, k]]


def components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n))
    _, label = connected_components(g, directed=False)
    first = np.full(label.max() + 1, n, np.int64)
    np.minimum.at(first, label, np.arange(n, dtype=np.int64))
    return first[label]


def label_edges(labels: np.ndarray, valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    rows = np.arange(len(labels)) if valid is None else np.flatnonzero(valid)
    _, start, inverse = np.unique(labels[rows], return_index=True, return_inverse=True)
    return rows, rows[start[inverse]]


def _scaffolds(smiles: list[str]) -> tuple[list[str], list[int]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    names, rings = [], []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            names.append("")
            rings.append(0)
            continue
        Chem.RemoveStereochemistry(mol)
        try:
            scaf = MurckoScaffold.GetScaffoldForMol(mol)
            names.append(Chem.MolToSmiles(scaf))
            rings.append(int(scaf.GetRingInfo().NumRings()))
        except Exception:
            names.append("")
            rings.append(0)
    return names, rings


def scaffolds(smiles: list[str], workers: int) -> tuple[np.ndarray, np.ndarray]:
    import multiprocessing as mp

    chunks = [smiles[i:i + 4096] for i in range(0, len(smiles), 4096)]
    with mp.get_context("forkserver").Pool(workers) as pool:
        parts = list(pool.imap(_scaffolds, chunks))
    names = np.array([s for n, _ in parts for s in n], dtype=object)
    rings = np.array([r for _, rs in parts for r in rs], dtype=np.int16)
    return names, rings


def specific_scaffolds(rel: dict, min_rings: int = MIN_SCAFFOLD_RINGS) -> np.ndarray:
    return (rel["scaffold"] >= 0) & (rel["scaffold_rings"] >= min_rings)


@njit(cache=True)
def _butina_csr(indptr: np.ndarray, indices: np.ndarray, weight: np.ndarray) -> np.ndarray:
    m = len(weight)
    deg = np.empty(m, np.int64)
    for i in range(m):
        s = weight[i]
        for k in range(indptr[i], indptr[i + 1]):
            s += weight[indices[k]]
        deg[i] = s
    order = np.argsort(-deg, kind="mergesort")
    clu = np.full(m, -1, np.int64)
    cid = 0
    for idx in range(m):
        u = order[idx]
        if clu[u] != -1:
            continue
        clu[u] = cid
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            if clu[v] == -1:
                clu[v] = cid
        cid += 1
    return clu


def butina_clusters(
    n: int,
    family_inv: np.ndarray,
    family_size: np.ndarray,
    fold: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    from scipy.sparse import coo_matrix

    m = len(family_size)
    same = fold[a] == fold[b]
    u, v = family_inv[a[same]], family_inv[b[same]]
    keep = u != v
    u, v = u[keep], v[keep]
    g = coo_matrix((np.ones(len(u) * 2, np.int32), (np.r_[u, v], np.r_[v, u])), shape=(m, m)).tocsr()
    g.sum_duplicates()
    clu_fam = _butina_csr(g.indptr, g.indices, family_size.astype(np.int64))
    clu_mol = clu_fam[family_inv]
    first = np.full(int(clu_mol.max()) + 1, n, np.int64)
    np.minimum.at(first, clu_mol, np.arange(n, dtype=np.int64))
    return first[clu_mol]


def cluster_se_comparison(
    mol_ids: np.ndarray,
    values: np.ndarray,
    clusters: np.ndarray,
    edge_a: np.ndarray,
    edge_b: np.ndarray,
    weights: np.ndarray | None = None,
    draws: int = 2048,
    seed: int = 20261212,
) -> dict[str, float]:
    mol_ids = np.asarray(mol_ids, np.int64)
    values = np.asarray(values, np.float64)
    clusters = np.asarray(clusters, np.int64)
    w = np.ones(len(values), np.float64) if weights is None else np.asarray(weights, np.float64)
    w_sum = float(w.sum())
    mu = float((w * values).sum() / w_sum)
    we = w * (values - mu)
    ids, inv = np.unique(clusters, return_inverse=True)
    num = np.bincount(inv, weights=w * values)
    den = np.bincount(inv, weights=w)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ids), (draws, len(ids)))
    boot = num[pick].sum(1) / den[pick].sum(1)
    boot_se = float(boot.std())
    clu_we = np.bincount(inv, weights=we)
    mol_to_idx: dict[int, list[int]] = {}
    for idx, m in enumerate(mol_ids.tolist()):
        mol_to_idx.setdefault(m, []).append(idx)
    max_m = max(int(mol_ids.max()), int(edge_a.max()) if len(edge_a) else 0, int(edge_b.max()) if len(edge_b) else 0) + 1
    present = np.zeros(max_m, bool)
    present[mol_ids] = True
    keep = present[edge_a] & present[edge_b]
    cut_cov = 0.0
    seen: set[tuple[int, int]] = set()
    for ma, mb in zip(edge_a[keep].tolist(), edge_b[keep].tolist(), strict=True):
        for ia in mol_to_idx[ma]:
            for ib in mol_to_idx[mb]:
                if clusters[ia] == clusters[ib]:
                    continue
                pair = (ia, ib) if ia < ib else (ib, ia)
                if pair not in seen:
                    seen.add(pair)
                    cut_cov += 2.0 * we[ia] * we[ib]
    sandwich_se = float(np.sqrt(max(float((clu_we**2).sum()) + cut_cov, 0.0)) / w_sum)
    neff = float((den.sum() ** 2) / (den**2).sum())
    return {
        "boot_se": boot_se,
        "sandwich_se": sandwich_se,
        "se_gap": sandwich_se - boot_se,
        "clusters": int(len(ids)),
        "neff": neff,
    }


def assign(load: np.ndarray, start: np.ndarray, folds: int = FOLDS) -> np.ndarray:
    scale = np.maximum(load.sum(0) + start.sum(0), 1.0)
    unit = load / scale
    total = start / scale
    fold = np.empty(len(load), np.int8)
    for i in np.lexsort((np.arange(len(load)), -unit.sum(1))):
        dest = int(np.argmin(((total + unit[i]) ** 2).sum(1) - (total**2).sum(1)))
        fold[i] = dest
        total[dest] += unit[i]
    return fold


def propagate(
    adjacency,
    weight: np.ndarray,
    folds: int,
    seed: int,
    balance: float | tuple[float, ...] = 2.0,
    sweeps: int = 80,
) -> np.ndarray:
    from scipy.sparse import csr_matrix

    n = adjacency.shape[0]
    rng = np.random.default_rng(seed)
    label = rng.integers(0, folds, n)
    w_mat = weight[:, None].astype(np.float64) if weight.ndim == 1 else np.asarray(weight, np.float64)
    col_sum = w_mat.sum(0)
    target = np.maximum(col_sum / folds, 1.0)
    bal = np.full(w_mat.shape[1], balance, np.float64) if np.ndim(balance) == 0 else np.asarray(balance, np.float64)
    ref_sum = float(col_sum.max())
    col_scale = (ref_sum / np.maximum(col_sum, 1.0)) * bal
    for _ in range(sweeps):
        moved = 0
        for chunk in np.array_split(rng.permutation(n), 50):
            onehot = csr_matrix((np.ones(n), (np.arange(n), label)), shape=(n, folds))
            fload = np.asarray(onehot.T @ w_mat)
            pen = (w_mat[chunk] * col_scale[None, :]) @ (fload / target[None, :]).T
            score = (adjacency[chunk] @ onehot).toarray() - pen
            new = score.argmax(1)
            moved += int((new != label[chunk]).sum())
            label[chunk] = new
        if moved < n * 1e-4:
            break
    return label


def buffers(fold: np.ndarray, a: np.ndarray, b: np.ndarray, folds: int = FOLDS) -> np.ndarray:
    out = np.zeros(len(fold), np.uint8)
    cut = fold[a] != fold[b]
    np.bitwise_or.at(out, a[cut], (1 << fold[b[cut]]).astype(np.uint8))
    np.bitwise_or.at(out, b[cut], (1 << fold[a[cut]]).astype(np.uint8))
    return out


def fit_mask(fold: np.ndarray, buffer: np.ndarray, held: tuple[int, ...]) -> np.ndarray:
    bits = np.uint8(sum(1 << k for k in held))
    return ~np.isin(fold, held) & ((buffer & bits) == 0)


def label_mask(fold: np.ndarray, buffer: np.ndarray, judged: int, labels: int) -> np.ndarray:
    assert judged != labels
    return (fold == labels) & (((buffer >> judged) & 1) == 0)


def aliases(corpus: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    keys = corpus.select(pl.int_range(pl.len()).alias("row"), pl.concat_list("key", "train_ik14s").alias("k"))
    keys = keys.explode("k", empty_as_null=True).filter(pl.col("k").is_not_null() & (pl.col("k") != "")).unique()
    first = keys.group_by("k").agg(pl.col("row").min().alias("first"))
    pairs = keys.join(first, on="k")
    return pairs["row"].to_numpy(), pairs["first"].to_numpy()


def relations(workers: int = 4) -> dict:
    from casmi.core.chem import morgan_fingerprints
    from casmi.core.receipt import file_digest
    from casmi.core.structure.digests import skeletons

    path = OUT / "relations.npz"
    binding = json.dumps({"corpus": file_digest(CORPUS), "tanimoto": TANIMOTO, "version": 3})
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if "binding" in z.files and str(z["binding"]) == binding:
                return {k: z[k] for k in z.files if k != "binding"}
    corpus = pl.read_parquet(CORPUS).sort("mol_id")
    n = corpus.height
    assert corpus["mol_id"].to_numpy().tolist() == list(range(n)), "mol_id is the corpus row"
    smiles = corpus["smiles"].to_list()
    bits = np.array(np.load(ANCHOR_FP, mmap_mode="r"))
    assert bits.shape[0] == n
    empty = np.flatnonzero(~bits.any(axis=1))
    bits[empty] = morgan_fingerprints([smiles[i] for i in empty.tolist()])
    skel = skeletons(smiles, workers, extend=False)
    scaf, scaf_rings = scaffolds(smiles, workers)
    _, scaf_id = np.unique(scaf.astype(str), return_inverse=True)
    scaf_id = np.where(scaf.astype(str) == "", -1, scaf_id)
    alias_a, alias_b = aliases(corpus)
    a, b = neighbour_edges(bits)
    out = dict(
        skeleton=skel,
        scaffold=scaf_id.astype(np.int64),
        scaffold_rings=scaf_rings.astype(np.int16),
        alias_a=alias_a,
        alias_b=alias_b,
        morgan_a=a.astype(np.int32),
        morgan_b=b.astype(np.int32),
        bits=bits,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, binding=binding, **out)
    tmp.replace(path)
    return out


def _np_members(corpus: pl.DataFrame) -> np.ndarray:
    from casmi.pipeline.crossfit.catalogue import Catalogue

    cat = Catalogue()
    anchors = ROOT / "data/e2s/isomers/anchors"
    own = np.load(anchors / "own.npy")
    ext = cat.ext_row_of(corpus["key"].to_list())
    truth_row = np.where(own >= 0, own, np.where(ext >= 0, cat.n + ext, -1))
    col = {name: i for i, name in enumerate(cat.manifest["prior"])}
    have = np.flatnonzero(truth_row >= 0)
    order = np.argsort(truth_row[have])
    flags = np.zeros((corpus.height, 3), bool)
    flags[have[order]] = np.asarray(cat.prior[truth_row[have][order]])[:, [col["in_coconut"], col["in_lotus"], col["in_npatlas"]]] > 0
    return flags.any(axis=1)


def build(workers: int = 4, seeds: int = 6) -> tuple[pl.DataFrame, dict]:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    corpus = pl.read_parquet(CORPUS).sort("mol_id")
    n = corpus.height
    r = relations(workers)
    a, b = r["morgan_a"].astype(np.int64), r["morgan_b"].astype(np.int64)
    label = [
        (r["alias_a"], r["alias_b"]),
        label_edges(r["skeleton"], r["skeleton"] != 0),
        label_edges(r["scaffold"], specific_scaffolds(r)),
    ]
    family = components(n, np.concatenate([e[0] for e in label]), np.concatenate([e[1] for e in label]))
    ids, inverse, size = np.unique(family, return_inverse=True, return_counts=True)
    m = len(ids)
    from casmi.core.cache import CACHE, ValueStore

    judged = corpus["libs"].list.eval(pl.element().str.starts_with("enveda")).list.any().fill_null(False).to_numpy().astype(bool)
    np_timstof = judged & _np_members(corpus)
    np_score = ValueStore(CACHE / "np_score_rdkit", {"np_score": pl.Float64}).get(corpus["smiles"])
    np_like = (corpus.select("smiles").join(np_score, on="smiles", how="left", maintain_order="left")["np_score"] > 0).fill_null(False).to_numpy()
    per_mol = np.stack([np_timstof, np_like, judged, np.ones(n, bool)], axis=1).astype(np.float64)
    load = np.zeros((m, per_mol.shape[1]))
    np.add.at(load, inverse, per_mol)
    graph = coo_matrix((np.ones(len(a), np.float32), (inverse[a], inverse[b])), shape=(m, m)).tocsr()
    graph = graph + graph.T
    graph.setdiag(0)
    graph.eliminate_zeros()
    count, comp = connected_components(graph, directed=False)
    comp_size = np.bincount(comp, weights=size)
    comp_load = np.zeros((count, load.shape[1]))
    np.add.at(comp_load, comp, load)
    giant = int(np.argmax(comp_size))
    inside = np.flatnonzero(comp == giant)
    sub = graph[inside][:, inside].tocsr()
    others = np.flatnonzero(np.arange(count) != giant)
    best = None
    for seed in range(seeds):
        part = propagate(sub, load[inside], FOLDS, seed, balance=PROPAGATE_BALANCE)
        fam_fold = np.full(m, -1, np.int8)
        fam_fold[inside] = part
        start = np.zeros((FOLDS, load.shape[1]))
        np.add.at(start, part, load[inside])
        comp_fold = np.full(count, -1, np.int8)
        comp_fold[others] = assign(comp_load[others], start)
        rest = fam_fold < 0
        fam_fold[rest] = comp_fold[comp[rest]]
        trial_fold = fam_fold[inverse]
        buf_count = int(np.count_nonzero(buffers(trial_fold, a, b)))
        npt_f = [int(np_timstof[trial_fold == k].sum()) for k in range(FOLDS)]
        npl_f = [int(np_like[trial_fold == k].sum()) for k in range(FOLDS)]
        imbal = (max(npt_f) - min(npt_f)) / max(float(np.mean(npt_f)), 1.0) + (max(npl_f) - min(npl_f)) / max(float(np.mean(npl_f)), 1.0)
        obj = buf_count * (1.0 + 0.5 * imbal)
        if best is None or obj < best[0]:
            best = (obj, fam_fold, trial_fold)
    _, fam_fold, fold = best
    buffer = buffers(fold, a, b)
    cluster = butina_clusters(n, inverse, size, fold, a, b)
    census = {
        "generation": GENERATION,
        "cluster_definition": CLUSTER_DEFINITION,
        "min_scaffold_rings": MIN_SCAFFOLD_RINGS,
        "molecules": n,
        "tanimoto": TANIMOTO[0] / TANIMOTO[1],
        "families": m,
        "largest_families": np.sort(size)[-5:].tolist(),
        "closure_components": int(count),
        "giant_component": int(comp_size[giant]),
        "giant_families": int(len(inside)),
        "neighbour_edges": int(len(a)),
        "clusters": int(np.unique(cluster).size),
        "largest_clusters": np.sort(np.unique(cluster, return_counts=True)[1])[-5:].tolist(),
        "cut_edges": int((fold[a] != fold[b]).sum()),
        "folds": [
            {
                "molecules": int((fold == k).sum()),
                "families": int((fam_fold == k).sum()),
                "timstof": int(judged[fold == k].sum()),
                "np_timstof": int(np_timstof[fold == k].sum()),
                "np_timstof_clusters": int(np.unique(cluster[(fold == k) & np_timstof]).size),
                "np_like": int(np_like[fold == k].sum()),
                "buffer": int(((buffer >> k) & 1).sum()),
                "fit": int(fit_mask(fold, buffer, (k,)).sum()),
            }
            for k in range(FOLDS)
        ],
    }
    table = pl.DataFrame({
        "mol_id": corpus["mol_id"],
        "key": corpus["key"],
        "family": family.astype(np.uint32),
        "component": comp[inverse].astype(np.uint32),
        "cluster": cluster.astype(np.uint32),
        "fold": fold,
        "buffer": buffer,
    })
    return table, census


def load() -> pl.DataFrame:
    return pl.read_parquet(OUT / "folds.parquet")


@njit(cache=True, parallel=True)
def _nearest_sorted(bits, folded, count, fold, buffer, outside, fitted):
    n = len(bits)
    w_len = bits.shape[1]
    f_len = folded.shape[1]
    for i in prange(n):
        ci, own = count[i], fold[i]
        best, best_fit = 0.0, 0.0
        for j in range(i - 1, -1, -1):
            cj = count[j]
            bound = cj / max(ci, 1)
            if bound <= best_fit:
                break
            if fold[j] == own:
                continue
            clear = (buffer[j] >> own) & 1 == 0
            thresh = best_fit if clear else best
            if bound <= thresh:
                continue
            if thresh > 0.0:
                fh = np.uint64(0)
                for w in range(f_len):
                    fh += _pop(folded[i, w] ^ folded[j, w])
                if (1.0 + thresh) * float(fh) >= (1.0 - thresh) * float(ci + cj):
                    continue
            both = np.uint64(0)
            for w in range(w_len):
                both += _pop(bits[i, w] & bits[j, w])
            b_i = np.int64(both)
            t = b_i / max(ci + cj - b_i, 1)
            if t > best:
                best = t
            if clear and t > best_fit:
                best_fit = t
        for j in range(i + 1, n):
            cj = count[j]
            bound = ci / max(cj, 1)
            if bound <= best_fit:
                break
            if fold[j] == own:
                continue
            clear = (buffer[j] >> own) & 1 == 0
            thresh = best_fit if clear else best
            if bound <= thresh:
                continue
            if thresh > 0.0:
                fh = np.uint64(0)
                for w in range(f_len):
                    fh += _pop(folded[i, w] ^ folded[j, w])
                if (1.0 + thresh) * float(fh) >= (1.0 - thresh) * float(ci + cj):
                    continue
            both = np.uint64(0)
            for w in range(w_len):
                both += _pop(bits[i, w] & bits[j, w])
            b_i = np.int64(both)
            t = b_i / max(ci + cj - b_i, 1)
            if t > best:
                best = t
            if clear and t > best_fit:
                best_fit = t
        outside[i], fitted[i] = best, best_fit


def compute_nearest(bits: np.ndarray, fold: np.ndarray, buffer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = np.bitwise_count(bits).sum(axis=1).astype(np.int64)
    order = np.argsort(count, kind="stable")
    b_s = np.ascontiguousarray(bits[order])
    f_bits = np.ascontiguousarray(np.bitwise_xor.reduce(b_s.reshape(len(b_s), 8, -1), axis=1)) if b_s.shape[1] >= 8 and b_s.shape[1] % 8 == 0 else b_s
    c_s = np.ascontiguousarray(count[order])
    f_s = np.ascontiguousarray(fold[order].astype(np.int64))
    buf_s = np.ascontiguousarray(buffer[order].astype(np.int64))
    out_s = np.zeros(len(bits), np.float64)
    fit_s = np.zeros(len(bits), np.float64)
    _nearest_sorted(b_s, f_bits, c_s, f_s, buf_s, out_s, fit_s)
    outside = np.empty_like(out_s)
    fitted = np.empty_like(fit_s)
    outside[order] = out_s
    fitted[order] = fit_s
    return outside, fitted


def nearest(force: bool = False) -> pl.DataFrame:
    from casmi.core.receipt import file_digest

    path = OUT / "nearest.parquet"
    meta_path = OUT / "nearest.json"
    folds_digest = file_digest(OUT / "folds.parquet")
    fresh = path.exists() and meta_path.exists() and json.loads(meta_path.read_text()).get("folds") == folds_digest
    if force or not fresh:
        table = load().sort("mol_id")
        bits = relations()["bits"]
        outside, fitted = compute_nearest(bits, table["fold"].to_numpy(), table["buffer"].to_numpy())
        tmp = path.with_suffix(".tmp.parquet")
        pl.DataFrame({"mol_id": table["mol_id"], "nearest_outside_fold": outside, "nearest_in_fit": fitted}).write_parquet(tmp)
        tmp.replace(path)
        tmp_m = meta_path.with_suffix(".tmp.json")
        tmp_m.write_text(json.dumps({"folds": folds_digest, "generation": generation()}) + "\n")
        tmp_m.replace(meta_path)
    return pl.read_parquet(path)


def update_clusters(workers: int = 4) -> dict:
    from casmi.pipeline.crossfit import roster

    old_folds = load().sort("mol_id")
    old_roster = roster.load()
    r = relations(workers)
    n = old_folds.height
    a, b = r["morgan_a"].astype(np.int64), r["morgan_b"].astype(np.int64)
    fold = old_folds["fold"].to_numpy()
    ssa, ssb = label_edges(r["scaffold"], specific_scaffolds(r))
    same_spec = fold[ssa] == fold[ssb]
    ka, kb = label_edges(r["skeleton"], r["skeleton"] != 0)
    atomic = components(n, np.r_[r["alias_a"], ka, ssa[same_spec]], np.r_[r["alias_b"], kb, ssb[same_spec]])
    _, inv, size = np.unique(atomic, return_inverse=True, return_counts=True)
    new_cluster = butina_clusters(n, inv, size, fold, a, b).astype(np.uint32)
    new_folds = old_folds.with_columns(cluster=pl.Series(new_cluster))
    assert new_folds.drop("cluster").equals(old_folds.drop("cluster"))
    assert new_folds.group_by("cluster").agg(pl.col("fold").n_unique())["fold"].max() == 1
    clu_map = new_folds.select("mol_id", pl.col("cluster").alias("_new_cluster"))
    new_roster = old_roster.join(clu_map, on="mol_id", how="left", maintain_order="left").with_columns(cluster=pl.col("_new_cluster")).drop("_new_cluster")
    assert new_roster.drop("cluster").equals(old_roster.drop("cluster"))
    meta = json.loads((OUT / "folds.json").read_text())
    meta["generation"] = meta.get("generation", "s1")
    meta["cluster_definition"] = CLUSTER_DEFINITION
    meta["min_scaffold_rings"] = MIN_SCAFFOLD_RINGS
    meta["clusters"] = int(np.unique(new_cluster).size)
    meta["largest_clusters"] = np.sort(np.unique(new_cluster, return_counts=True)[1])[-5:].tolist()
    t = roster.judged(new_roster).with_columns(roster.cell(roster.judged(new_roster)))
    r_meta = json.loads((OUT / "roster.json").read_text())
    r_meta["cluster_definition"] = CLUSTER_DEFINITION
    r_meta["cells"] = {
        row["cell"]: {"bags": row["len"], "families": row["fam"], "clusters": row["clu"]}
        for row in t.group_by("cell").agg(pl.len(), pl.col("family").n_unique().alias("fam"), pl.col("cluster").n_unique().alias("clu")).sort("cell").to_dicts()
    }
    tmp_f = OUT / "folds.tmp.parquet"
    new_folds.write_parquet(tmp_f)
    tmp_f.replace(OUT / "folds.parquet")
    tmp_j = OUT / "folds.tmp.json"
    tmp_j.write_text(json.dumps(meta, indent=2) + "\n")
    tmp_j.replace(OUT / "folds.json")
    tmp_r = OUT / "roster.tmp.parquet"
    new_roster.write_parquet(tmp_r)
    tmp_r.replace(OUT / "roster.parquet")
    tmp_rj = OUT / "roster.tmp.json"
    tmp_rj.write_text(json.dumps(r_meta, indent=2) + "\n")
    tmp_rj.replace(OUT / "roster.json")
    return meta


if __name__ == "__main__":
    import argparse
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters-only", action="store_true")
    args = ap.parse_args()
    workers = int(os.environ.get("CASMI_THREADS", "4"))
    if args.clusters_only:
        print(json.dumps(update_clusters(workers), indent=2))
    else:
        table, census = build(workers)
        tmp = OUT / "folds.tmp.parquet"
        table.write_parquet(tmp)
        tmp.replace(OUT / "folds.parquet")
        tmp_j = OUT / "folds.tmp.json"
        tmp_j.write_text(json.dumps(census, indent=2) + "\n")
        tmp_j.replace(OUT / "folds.json")
        nearest(force=True)
        print(json.dumps(census, indent=2))
