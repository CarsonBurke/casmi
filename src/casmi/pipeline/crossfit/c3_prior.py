from __future__ import annotations

import contextlib
import os
import sys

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
    ("[CX3;!a]=[CX3;!a]-[OX2H1]", -1.2),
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
    np_mod, np_model, sa_mod, bad_pats = _ensure_models()
    q_np = float(query_np_est)
    np_gate = 1.0 / (1.0 + np.exp(-2.5 * (q_np - 0.15)))
    for i, smi in enumerate(smiles_list):
        if not smi:
            hyg_arr[i] = -5.0
            prior[i] = -5.0
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None or m.GetNumAtoms() == 0:
            hyg_arr[i] = -5.0
            prior[i] = -5.0
            continue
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
        if sasc > 6.5:
            pen -= 1.0 * (sasc - 6.5)
        np_term = float(np_gate * np.clip(npsc, -2.5, 3.0) - (1.0 - np_gate) * 0.4 * abs(npsc - q_np))
        np_arr[i] = npsc
        hyg_arr[i] = pen
        prior[i] = np_term + pen
    return prior, np_arr, hyg_arr
