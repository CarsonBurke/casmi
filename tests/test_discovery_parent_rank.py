"""Eligibility, exact baseline and objective controls for measured parent ranking."""

import numpy as np
import polars as pl
from rdkit import Chem
from scipy.optimize import check_grad

from casmi.chem import MONOISOTOPIC, parse_adduct
from casmi.structure.graph import drawn_graph
from scripts.discovery.far_proposer import Search
from scripts.discovery.far_proposer_contacts import contacts, subset
from scripts.discovery.far_proposer_grammar import index
from scripts.discovery.parent_rank import N_FEATURES, Parts, matrix, predict, rescore
from scripts.discovery.parent_rank_fit import group_rows, optimize, risk, sample
from scripts.discovery.ring_assembly_search import RingSearch


def tiny():
    graphs = [
        tuple(v.astype(np.int64) for v in drawn_graph(Chem.MolFromSmiles(s)))
        for s in ["CCC", "CCO", "CCC", "CC", "CCCO"]
    ]
    table, _ = index(graphs)
    permitted = np.array([False, True, True, True, False])
    source_contacts, _ = contacts(table, graphs)
    masses = [6 * MONOISOTOPIC["C"] + h * MONOISOTOPIC["H"] for h in [12, 14]]
    scans = pl.DataFrame(
        {
            "adduct": ["[M+H]+"] * 2,
            "precursor_mz": [parse_adduct("[M+H]+").ion_mz(mass) for mass in masses],
            "ms2_mzs": [[43.0542, 55.04], [43.0542]],
            "ms2_normalized_intensities": [[0.4, 0.3], [0.1]],
        }
    )
    return table, source_contacts, permitted, scans


def test_source_omission_matches_physical_projection():
    table, contacts, keep, scans = tiny()
    allowed = subset(table, contacts, keep)
    full = Parts(table)
    projected = full.project(keep, contacts)
    physical = Parts(allowed)
    sim = np.array([1.0, 0.2, 0.3, 0.4, 0.99])
    for ring in (False, True):
        a = projected.space(full.query(scans, sim), ring)
        b = physical.space(physical.query(scans, sim[keep]), ring)
        assert len(a.pairs) > 0
        np.testing.assert_array_equal(a.pairs, b.pairs)
        np.testing.assert_array_equal(a.base, b.base)
        left = matrix(a.pairs, a.features)
        np.testing.assert_array_equal(left, matrix(b.pairs, b.features))
        model = np.arange(N_FEATURES, dtype=float) * 0.01
        np.testing.assert_allclose(a.base + left @ model, rescore(a, model))


def test_zero_model_reproduces_both_historical_drawings():
    table, _, _, scans = tiny()
    bank = Parts(table)
    sim = np.arange(5) / 5
    output = predict(bank, bank.query(scans, sim), np.zeros(N_FEATURES))
    assert output["old_bridge"] == output["fit_bridge"] == Search(table).propose(scans, sim)[0]
    assert output["old_ring"] == output["fit_ring"] == RingSearch(table).propose(scans, sim)[0]
    assert output["old_joint"] == output["fit_joint"]


def test_veto_removes_train_targets_and_all_contributing_owners():
    table, contacts, _, _ = tiny()
    bank = Parts(table)
    shared = next(i for i, owners in enumerate(table["owners"].to_list()) if 0 in owners and 2 in owners)
    rows = np.array([[1, 0, shared, shared], [3, 0, shared, shared]])
    idx = np.arange(5)
    disjoint = ~np.eye(5, dtype=bool)
    disjoint[1, 4] = False
    training = np.array([True, True, True, True, False])
    deploy = np.array([False, True, True, False, True])
    (only,) = group_rows(rows, bank, contacts, idx, disjoint, training, deploy)
    assert only[1] == 1
    assert set(only[0].owner) == {2}
    deploy[2] = False
    assert not list(group_rows(rows, bank, contacts, idx, disjoint, training, deploy))


def test_multiple_positives_and_tail_mass():
    from scripts.discovery.parent_rank import Space

    pairs = np.arange(48, dtype=np.int64)
    space = Space(pairs * 0.01, pairs, None)
    truth = np.array([[0, 3], [0, 7]])
    positions, count, correction = sample(space, np.arange(48), truth, limit=4)
    assert positions[:2].tolist() == [3, 7] and count == 2
    assert set(positions[2:6]) == set(pairs[-4:])
    assert len(np.unique(positions)) == len(positions)
    np.testing.assert_allclose(np.exp(correction).sum(), len(pairs))


def test_conditional_gradient_and_fit():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(9, N_FEATURES))
    base = rng.normal(size=9)
    args = (
        x,
        base,
        np.array([0, 5]),
        np.repeat([0, 1], [5, 4]),
        np.array([0, 1, 5]),
        np.array([0, 2]),
    )
    error = check_grad(lambda w: risk(w, *args)[0], lambda w: risk(w, *args)[1], np.ones(N_FEATURES) * 0.01)
    assert error < 1e-5
    weights, report = optimize([(x[:5], base[:5], 2), (x[5:], base[5:], 1)])
    assert report["after"] < report["before"]
    assert np.linalg.norm(risk(weights, *args)[1]) < 0.001


def test_model_requires_exact_support_and_never_uses_validation_model():
    import pytest

    from scripts.discovery.parent_rank_run import model_index

    masks = np.array([[True, False], [False, True], [True, True]])
    assert model_index(masks, masks[1]) == 1
    with pytest.raises(ValueError, match="eligibility"):
        model_index(masks, masks[-1])


def test_worker_rejects_forbidden_inputs(tmp_path):
    import pytest

    from scripts.discovery.parent_rank_issue import FILES, issue

    for name in FILES | {"answer.arrow"}:
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="unexpected input"):
        issue(tmp_path)


def test_joint_budget_and_empty_route():
    from scripts.discovery.parent_rank import joint

    bridge = [f"B{i}" for i in range(25)]
    ring = [f"R{i}" for i in range(25)]
    mixed = joint(bridge, ring)
    assert len(mixed) == 25
    assert mixed[4::5] == ring[:5]
    assert [x for x in mixed if x.startswith("B")] == bridge[:20]
    assert joint(bridge, []) == bridge[:20]
    assert joint([], ring) == ring[:5]


def test_judge_rejects_unsigned_paired_output(tmp_path):
    import pytest

    from scripts.discovery.parent_rank_judge import lock

    (tmp_path / "issue.json").write_text("{}")
    with pytest.raises(ValueError, match="unlocked"):
        lock(tmp_path)


def test_conditional_multi_positive_rank_ties():
    from scripts.discovery.parent_rank_control import parent_rank

    # Local IDs are compacted after source removal. Ties use ascending local pair index.
    ids = np.array([4, 7, 13])
    pairs = np.array([0, 1, 2, 4, 5, 8])
    truth = np.array([[4, 13], [7, 13]])
    assert parent_rank(np.ones(6), pairs, ids, truth) == 3
    assert parent_rank(np.array([0.0, 2.0, 1.0, 0.0, 3.0, 0.0]), pairs, ids, truth) == 1
