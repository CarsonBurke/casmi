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


def test_select_stratified_topk_reserves_minority_routes() -> None:
    scores = np.array([10.0 - 0.1 * i for i in range(40)] + [1.0, 0.9, 0.8], dtype=np.float64)
    routes = ["pc1:methyl"] * 40 + ["dcouple:acetal", "couple:ester", "spec2:a+b"]
    sel = c3_site_score.select_stratified_topk(scores, routes, max_gen=12, min_per_group=2)
    assert len(sel) == 12
    sel_set = set(sel.tolist())
    assert 40 in sel_set
    assert 41 in sel_set
    assert 42 in sel_set


def test_select_stratified_topk_never_starves_pms3_or_spec_with_all_eight_groups() -> None:
    prefixes = ["coco:a", "couple:a", "dcouple:a", "exchange:a", "pcmove:a", "pc1:a", "pms3:a", "spec:a"]
    routes = [p for p in prefixes for _ in range(30)]
    scores = np.array([20.0 - 0.05 * i for i in range(len(routes))], dtype=np.float64)
    pms_scores = np.zeros(len(routes), dtype=np.float64)
    pms_scores[6 * 30 + 29] = 100.0
    sel = c3_site_score.select_stratified_topk(
        scores, routes, max_gen=96, min_per_group=16, group_scores={"pms3": pms_scores}
    )
    assert len(sel) == 96
    grps = {c3_site_score.route_group(routes[i]) for i in sel.tolist()}
    assert grps == {"coco", "cpl", "dcpl", "exch", "iso", "pc1", "pms3", "spec"}
    assert (6 * 30 + 29) in set(sel.tolist())


def test_select_stratified_topk_handles_pc2_and_large_overflow() -> None:
    prefixes = ["coco:a", "couple:a", "dcouple:a", "exchange:a", "pcmove:a", "pc1:a", "pc2:a+b", "pms3:a", "spec:a"]
    routes = [p for p in prefixes for _ in range(40)]
    scores = np.zeros(len(routes), dtype=np.float64)
    pc1_start = 5 * 40
    for j in range(40):
        scores[pc1_start + j] = 100.0 - j
    sel = c3_site_score.select_stratified_topk(scores, routes, max_gen=192, min_per_group=28)
    assert len(sel) == 192
    assert c3_site_score.route_group("pc2:a+b") == "pc2"
    sel_set = set(sel.tolist())
    assert all((pc1_start + j) in sel_set for j in range(40))


def test_select_stratified_topk_unsorted_preserves_writer_quota_under_oversample() -> None:
    assert c3_site_score.route_group("wref:move:methyl") == "c3_writer"
    routes = ["pc1:a"] * 100 + ["c3_writer"] * 24 + ["pms3:a"] * 16
    scores = np.array([50.0 - 0.1 * i for i in range(100)] + [-5.0 - 0.1 * i for i in range(40)], dtype=np.float64)
    sel = c3_site_score.select_stratified_topk(
        scores,
        routes,
        max_gen=144,
        quota_gen=96,
        min_per_group=28,
        sort_by_score=False,
    )
    top96 = sel[:96].tolist()
    assert sum(1 for i in top96 if c3_site_score.route_group(routes[i]) == "c3_writer") == 24
    assert sum(1 for i in top96 if c3_site_score.route_group(routes[i]) == "pms3") == 16
