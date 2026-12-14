from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.pipeline.crossfit import c3_site_score


def test_shift_site_prefers_shifted_ring_regioisomer() -> None:
    parent = "c1ccccc1C(=O)Nc1ccc(Cl)cc1"
    right_methyl = "c1ccccc1C(=O)Nc1ccc(Cl)c(C)c1"
    left_methyl = "Cc1ccccc1C(=O)Nc1ccc(Cl)cc1"
    delta = 14.01565
    p_mass = Descriptors.ExactMolWt(Chem.MolFromSmiles(parent))
    q_pmz = p_mass + delta + 1.007276
    frag_benzoyl = 105.0335
    frag_chloroaniline = 127.0183 + 1.007276
    d_peaks = np.array([[frag_benzoyl, 0.8], [frag_chloroaniline, 0.9]], dtype=np.float64)
    q_peaks = np.array([[frag_benzoyl, 0.8], [frag_chloroaniline + delta, 0.9]], dtype=np.float64)
    scores = c3_site_score.score_children_shift_sites(
        parent,
        [right_methyl, left_methyl],
        q_peaks,
        d_peaks,
        q_pmz,
        delta,
        "[M+H]+",
        "[M+H]+",
    )
    assert scores[0] > scores[1]


def test_expand_graph_switches_produces_same_formula_isomers() -> None:
    outs = c3_site_score.expand_graph_switches(["CCCCc1ccccc1"], ["CC(C)Cc1ccccc1"], max_per_seed=8, max_out=8)
    assert len(outs) > 0
    for smi, tag in outs:
        assert tag == "switch"
        assert Chem.MolFromSmiles(smi) is not None
