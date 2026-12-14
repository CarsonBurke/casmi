from __future__ import annotations

import contextlib
import os
import sys
from functools import lru_cache

import numpy as np
from rdkit import Chem, RDConfig

_NP_MODEL = None
_NP_MOD = None
_SA_MOD = None

_BAD_SMARTS: tuple[tuple[str, float], ...] = (
    ("[#8]-[#8]", -4.0),
    ("[#7]~[#7]~[#7]", -3.0),
    ("[#6]=[#6]=[#6]", -3.0),
    ("[r3]=[r3]", -3.0),
    ("[CX4]([OX2H1])[OX2H1]", -2.5),
    ("[#8]-[#7]-[#8]", -2.5),
    ("[SX2;!R]-[SX2;!R]", -1.5),
    ("[CX3;!a;!$(C-C=[O,N])]=[CX3;!a;!$(C-C=[O,N])]-[OX2H1]", -1.2),
)
_BAD_PATS: list[tuple[Chem.Mol, float]] | None = None


def _ensure_models() -> tuple:
    global _NP_MODEL, _NP_MOD, _SA_MOD, _BAD_PATS
    if _NP_MOD is None:
        np_dir = os.path.join(RDConfig.RDContribDir, "NP_Score")
        sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if np_dir not in sys.path:
            sys.path.append(np_dir)
        if sa_dir not in sys.path:
            sys.path.append(sa_dir)
        import npscorer
        import sascorer

        _NP_MOD = npscorer
        _SA_MOD = sascorer
        _NP_MODEL = npscorer.readNPModel()
    if _BAD_PATS is None:
        pats: list[tuple[Chem.Mol, float]] = []
        for sm, pen in _BAD_SMARTS:
            p = Chem.MolFromSmarts(sm)
            if p is not None:
                pats.append((p, pen))
        _BAD_PATS = pats
    return _NP_MOD, _NP_MODEL, _SA_MOD, _BAD_PATS


def _has_anti_bredt(mol: Chem.Mol) -> bool:
    ri = mol.GetRingInfo()
    atom_rings = [set(r) for r in ri.AtomRings()]
    if len(atom_rings) < 2:
        return False
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic() or not b.IsInRing():
            continue
        a1 = b.GetBeginAtomIdx()
        a2 = b.GetEndAtomIdx()
        for bh, other in ((a1, a2), (a2, a1)):
            atom_bh = mol.GetAtomWithIdx(bh)
            ring_nbrs = [
                n.GetIdx()
                for n in atom_bh.GetNeighbors()
                if mol.GetBondBetweenAtoms(bh, n.GetIdx()).IsInRing()
            ]
            if len(ring_nbrs) < 3:
                continue
            containing = [r for r in atom_rings if bh in r]
            if len(containing) < 2:
                continue
            for i in range(len(containing)):
                ri_s = containing[i]
                for j in range(i + 1, len(containing)):
                    rj_s = containing[j]
                    shared = ri_s & rj_s
                    if len(shared) < 3 or other not in (ri_s | rj_s):
                        continue
                    only_i = ri_s - rj_s
                    only_j = rj_s - ri_s
                    if not (
                        any(n in only_i for n in ring_nbrs)
                        and any(n in only_j for n in ring_nbrs)
                        and any(n in shared for n in ring_nbrs)
                    ):
                        continue
                    union_ring_size = len(ri_s | rj_s) - len(shared) + 2
                    if max(len(ri_s), len(rj_s)) <= 7 and union_ring_size <= 8:
                        return True
    return False


def _has_excessive_fused_3rings(mol: Chem.Mol) -> bool:
    n_atoms = mol.GetNumAtoms()
    if n_atoms < 4:
        return False
    nbrs: list[set[int]] = [set() for _ in range(n_atoms)]
    for b in mol.GetBonds():
        u = b.GetBeginAtomIdx()
        v = b.GetEndAtomIdx()
        if u != v:
            nbrs[u].add(v)
            nbrs[v].add(u)
    tris_set: set[tuple[int, int, int]] = set()
    for u in range(n_atoms):
        nu = nbrs[u]
        if len(nu) < 2:
            continue
        for v in nu:
            if v <= u:
                continue
            common = nu & nbrs[v]
            for w in common:
                if w > v:
                    tris_set.add((u, v, w))
    if len(tris_set) <= 2:
        return False
    tris = [frozenset(t) for t in tris_set]
    n_t = len(tris)
    adj: list[list[int]] = [[] for _ in range(n_t)]
    for i in range(n_t):
        ti = tris[i]
        for j in range(i + 1, n_t):
            if len(ti & tris[j]) >= 2:
                adj[i].append(j)
                adj[j].append(i)
    seen = [False] * n_t
    for i in range(n_t):
        if seen[i]:
            continue
        stack = [i]
        seen[i] = True
        cnt = 0
        while stack:
            cur = stack.pop()
            cnt += 1
            for nxt in adj[cur]:
                if not seen[nxt]:
                    seen[nxt] = True
                    stack.append(nxt)
        if cnt > 2:
            return True
    return False


@lru_cache(maxsize=65536)
def _score_single_smiles(smi: str) -> tuple[bool, float, float]:
    if not smi:
        return False, 0.0, -5.0
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms() == 0:
        return False, 0.0, -5.0
    np_mod, np_model, sa_mod, bad_pats = _ensure_models()
    npsc = 0.0
    with contextlib.suppress(Exception):
        npsc = float(np_mod.scoreMol(m, np_model))
    sasc = 3.0
    with contextlib.suppress(Exception):
        sasc = float(sa_mod.calculateScore(m))
    pen = 0.0
    for pat, pval in bad_pats:
        if m.HasSubstructMatch(pat):
            pen += pval
    if _has_anti_bredt(m):
        pen -= 3.5
    if _has_excessive_fused_3rings(m):
        pen -= 3.5
    sa_thresh = 8.0 if npsc > 0.3 else 6.5
    if sasc > sa_thresh:
        pen -= 1.0 * (sasc - sa_thresh)
    return True, npsc, pen


def ertl_np_scores(smiles_list: list[str]) -> np.ndarray:
    np_mod, np_model, _, _ = _ensure_models()
    out = np.zeros(len(smiles_list), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        if not smi:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        with contextlib.suppress(Exception):
            out[i] = float(np_mod.scoreMol(m, np_model))
    return out


def estimate_query_np(top_cat_smiles: list[str], *, max_k: int = 8) -> float:
    smis = [s for s in top_cat_smiles[:max_k] if s]
    if not smis:
        return 0.0
    vals = ertl_np_scores(smis)
    return float(np.median(vals)) if len(vals) else 0.0


def score_chemical_prior(
    smiles_list: list[str],
    *,
    query_np_est: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(smiles_list)
    prior = np.zeros(n, dtype=np.float32)
    np_arr = np.zeros(n, dtype=np.float32)
    hyg_arr = np.zeros(n, dtype=np.float32)
    if n == 0:
        return prior, np_arr, hyg_arr
    _ensure_models()
    q_np = float(query_np_est)
    np_gate = 1.0 / (1.0 + np.exp(-2.5 * (q_np - 0.15)))
    for i, smi in enumerate(smiles_list):
        valid, npsc, pen = _score_single_smiles(smi)
        if not valid:
            hyg_arr[i] = -5.0
            prior[i] = -5.0
            continue
        np_term = float(np_gate * np.clip(npsc, -2.5, 3.0) - (1.0 - np_gate) * 0.4 * abs(npsc - q_np))
        np_arr[i] = npsc
        hyg_arr[i] = pen
        prior[i] = np_term + pen
    return prior, np_arr, hyg_arr
