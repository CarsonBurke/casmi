"""Fit-only molecular decomposition controls."""

import numpy as np
from rdkit import Chem

from casmi.structure.graph import drawn_graph
from scripts.discovery.complement_grammar import Connector, catalog
from scripts.discovery.complement_learn_witness import Label
from scripts.discovery.cross_source_grammar import Unit
from scripts.discovery.cross_source_grammar import catalog as primitives


def graph(text):
    return tuple(x.astype(np.int64) for x in drawn_graph(Chem.MolFromSmiles(text)))


def test_class_labels_two_attachment_paths_no_false_hetero_contact():
    units = [Unit("acid", "chain", "O=C(O)C", 0.0), Unit("base", "amine", "NC", 0.0)]
    tables = list(primitives(units, {v.parent: graph(v.parent) for v in units}).values())
    links = catalog(
        [Connector("N", True, 0.2), Connector("C(=O)", False, 0.1)],
        {"CNC": graph("CNC"), "CC(=O)C": graph("CC(=O)C")},
    )
    labels = Label(tables, links)
    assert labels.cuts(graph("CC(=O)NC")) == [(0, 1, 0), (1, 0, 0)]
    assert not labels.cuts(graph("CC(=O)NN"))
    assert not labels.cuts(graph("CC(=O)N"))


def test_mass_alternatives_respect_the_open_element_and_valence():
    from scripts.discovery.complement_learn_fit import legal

    total = np.zeros(16, dtype=np.int64)
    total[:4] = [3, 9, 1, 1]
    features = np.zeros((5, 16), np.int16)
    features[:, :4] = [[2, 6, 1, 1], [2, 6, 0, 1], [3, 8, 1, 1], [1, 0, 1, 1], [6, 5, 0, 0]]
    limits = np.array([0, 2, 0, 0, 0])
    assert legal(0, total, features, limits, np.arange(5)).tolist() == [0, 1]
    assert legal(2, total, features, limits, np.arange(5)).tolist() == []
    limits[1] = 0
    assert legal(2, total, features, limits, np.arange(5)).tolist() == [1]


def test_ridge_gradient_invariant_to_masked_spectra():
    from scripts.discovery.complement_learn import FEATURES
    from scripts.discovery.complement_learn_fit import risk

    w = np.sin(np.arange(FEATURES + 3) * 0.1)
    x = np.sin(np.arange(12 * FEATURES).reshape(12, FEATURES) * 0.4)
    tags = np.arange(12).reshape(-1, 1) % 3 + FEATURES
    wins = np.array([2, 4, 1])
    e = np.cos(np.arange(12))
    starts = np.array([0, 4, 9, 12])
    active = np.array([0, 2])
    args = wins, x, tags, e, starts, active, FEATURES
    visible, grad = risk(w, *args)
    x[4:9] = np.nan
    assert risk(w, *args)[0] == visible
    eps = 1e-6
    finite = np.array(
        [(risk(w + v * eps, *args)[0] - risk(w - v * eps, *args)[0]) / (2 * eps) for v in np.eye(len(w))]
    )
    np.testing.assert_allclose(grad, finite, atol=1e-6)


def test_partition_correction_recovers_constant_tail():
    from scripts.discovery.complement_learn_fit import sample

    positive = np.arange(500) % 117 == 0
    base = np.zeros(500)
    ids, e = sample(base, positive)
    assert np.array_equal(ids[: positive.sum()], np.flatnonzero(positive))
    assert len(np.unique(ids)) == len(ids)
    assert abs(np.exp(e).sum() - 500.0) < 1e-10


def test_fused_score_reproduces_old_order_before_residual():
    from scripts.discovery.complement_learn import FEATURES, offsets, terms, width
    from scripts.discovery.complement_learn_issue import corrected
    from scripts.discovery.complement_search import Ends, Groups, bridge, ranges

    units = [
        Unit("acid", "chain", "O=C(O)C", 0.2),
        Unit("base", "amine", "NC", 0.3),
        Unit("base", "water", "OC", 0.1),
    ]
    tables = list(primitives(units, {v.parent: graph(v.parent) for v in units}).values())
    rules = [Connector("NC(C)C", True, 0.4), Connector("C(=O)OC", False, 0.5), Connector("O", True, 0.6)]
    links = catalog(rules, {"C" + v.text + "C": graph("C" + v.text + "C") for v in rules})
    ends = Ends(tables, links)
    t = terms(ends, tables)
    m = Groups(np.array([31.25, 59.09251, 122.04]), np.array([0, 2, 3]))
    gbest = np.arange(len(ends.gen.rep)) * 0.55
    mbest = np.arange(len(m.mass)) * 1.1
    centres = np.unique((ends.front[:, None] + m.mass[None, :] + 0.001).ravel())
    blocks, n = ranges(ends.front, m.mass, centres)
    x = np.arange(11.0, 310.0, 0.0137)
    y = np.abs(np.sin(x))
    original, base = bridge(blocks, n, centres, x, y, *ends.meta, m.mass, m.code, mbest, gbest)
    w = np.zeros((2, width(t)))
    w[0, FEATURES : FEATURES + len(t.mass)] = 1.0
    w[1, FEATURES + len(t.mass) : FEATURES + len(t.mass) + len(t.lm)] = 2.0
    groups, out = corrected(
        blocks, n, centres, x, y, ends.front, ends.g, ends.k, t, m.mass, m.code, mbest, gbest, offsets(t, w)
    )
    assert len(groups) > 5
    assert np.array_equal(original, groups) and np.array_equal(base, out[0])
    assert np.array_equal(out[1], base + 1.0)
    assert np.array_equal(out[2], base + 2.0)


def test_judge_preserves_paid_slots_and_rejects_cross_arm_candidate(monkeypatch):
    import polars as pl
    import pytest

    from scripts.discovery import complement_learn_judge as judge

    panel = pl.DataFrame({"opaque": ["q"], "truth_key": ["MATCH"], "smiles": ["x"]})

    def compare(names, *args, **kwargs):
        return np.array([b"MATCH" if name == "x" else b"" for name in names], dtype="S14")

    monkeypatch.setattr(judge, "keys_sharing", compare)
    offers = pl.DataFrame({"molecule_id": ["q"], **{key: [["y", "y", "x"]] for key in judge.LISTS}})
    assert judge.grade(panel, {"query": offers})["query"]["full"][0] == 1.0 / 3.0
    changed = offers.with_columns(pl.Series("full_union", [["other"]]))
    with pytest.raises((ValueError, RuntimeError, AssertionError), match="additional offers"):
        judge.grade(panel, {"query": changed})
