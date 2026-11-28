from types import SimpleNamespace

import numpy as np
import polars as pl

from scripts.specworld.evaluate_seeded_bridge import (
    _choose_near,
    _near_seeds,
    _near_training_distances,
    _paired_near,
    _role_frame,
    _synthetic,
    _synthetic_gate,
    _wilson,
    bond_edit_bounds,
)
from scripts.specworld.seed_analog_roles import MolTensors


def _graph(size, bonds):
    graph = np.zeros((size, size), np.uint8)
    for a, b, order in bonds:
        graph[a, b] = graph[b, a] = order
    return graph


def test_witness_certifies_deletions_and_reports_mapping_ambiguity():
    elements = np.array([6, 6, 6])
    path = _graph(3, [(0, 1, 1), (1, 2, 1)])
    assert bond_edit_bounds(elements, path, _graph(3, [(0, 1, 1)])) == (1, 1)
    # The same path under an alternate carbon indexing has two witnessed edits.
    assert bond_edit_bounds(elements, path, _graph(3, [(0, 1, 1), (0, 2, 1)])) == (0, 2)
    # Oxygen is a different pair class, so the histogram certifies the swap.
    elements = np.array([6, 6, 8])
    assert bond_edit_bounds(elements, path, _graph(3, [(0, 2, 1), (1, 2, 1)])) == (2, 2)


def test_near_role_uses_feasible_distance_and_nomination_tie_break():
    pairs = pl.DataFrame({
        "owner": [2, 2, 3, 4, 4, 4],
        "donor_rank": [3, 1, 1, 1, 2, 3],
        "lower": [0, 1, 4, 2, 3, 1],
        "upper": [2, 3, 5, 4, 3, 3],
    })
    assert _choose_near(pairs).select("owner", "donor_rank").rows() == [(2, 3), (4, 2)]


def test_real_seed_observes_no_bond_and_leaves_unmatched_formula_slots_unknown(monkeypatch):
    from casmi.chem import ELEMENT_INDEX

    item = SimpleNamespace(
        elements=np.array([[6, 6, 8]]),
        donor_elements=np.array([[[6, 6, 8], [0, 0, 0], [6, 7, 8]]]),
        donor_scans=np.array([[1, -1, 2]]),
    )
    keys = ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"]
    data = SimpleNamespace(flow=SimpleNamespace(scan_member=np.array([-1, 0, 1])),
                           graph_data=SimpleNamespace(rows=np.array([111, 222])),
                           keys=np.array([k.encode() for k in keys]))
    locked = SimpleNamespace(near=pl.DataFrame({"owner": [12], "donor_rank": [2], "upper": [3]}),
                             donors={12: [111, 222]}, donor_keys={12: keys})
    native = MolTensors(np.array([ELEMENT_INDEX[z] for z in ("N", "O", "C")]), np.array([1, 0, 0]),
                        np.array([1, 1, 3]), _graph(3, [(0, 1, 1), (0, 2, 1)]))

    def packed(base, member):
        assert base is data and member == 1
        return native

    monkeypatch.setattr("scripts.specworld.seed_analog_roles.packed_tensors", packed)
    seed, retained, residuals = _near_seeds(item, data, [12], locked)
    assert seed.observed_atoms.tolist() == [[True, False, True]]
    assert seed.observed_pairs[0, 0, 2] and seed.bonds[0, 0, 2] == 0
    assert not seed.observed_pairs[0, 0, 1]
    assert retained == [keys]
    assert residuals[0][0] is native
    assert residuals[0][1].tolist() == [2, -1, 1]


def test_synthetic_identity_and_edit_dose_are_stable_across_padding():
    path = _graph(5, [(i, i + 1, 1) for i in range(4)])
    item = SimpleNamespace(elements=np.full((1, 5), 6), bonds=path[None],
                           charges=np.full((1, 5), 2, np.uint8),
                           hydrogens=np.array([[3, 2, 2, 2, 3]], np.uint8))
    pad = SimpleNamespace(elements=np.pad(item.elements, ((0, 0), (0, 3))),
                          bonds=np.pad(item.bonds, ((0, 0), (0, 3), (0, 3))),
                          charges=np.pad(item.charges, ((0, 0), (0, 3))),
                          hydrogens=np.pad(item.hydrogens, ((0, 0), (0, 3))))
    identity = _synthetic(item, [780], 0)
    np.testing.assert_array_equal(identity.bonds, item.bonds)
    assert np.triu(identity.observed_pairs[0], 1).sum() == 10
    for dose in range(1, 9):
        seed = _synthetic(item, [780], dose)
        padded = _synthetic(pad, [780], dose)
        np.testing.assert_array_equal(seed.bonds, padded.bonds[:, :5, :5])
        np.testing.assert_array_equal(seed.observed_pairs, padded.observed_pairs[:, :5, :5])
        lower, upper = bond_edit_bounds(item.elements[0], path, seed.bonds[0])
        assert 0 <= lower <= upper == seed.distance[0] <= dose


def test_paired_near_union_preserves_incumbent_and_counts_model_swaps():
    ids = np.arange(56)
    posterior = pl.DataFrame({"owner": ids, "raw": ids < 3, "projected": ids < 5})
    sampled = pl.DataFrame({
        "owner": ids, "lane": ["near"] * 56, "incumbent_exact": ids == 0,
        "raw_exact": (ids >= 1) & (ids <= 4), "projected_exact": (ids >= 1) & (ids <= 6),
    })
    result = _paired_near(sampled, posterior)["lanes"]["projected"]
    assert (result["baseline"], result["generated"], result["incumbent"]) == (5, 6, 1)
    assert (result["baseline_seed_union"], result["generated_seed_union"]) == (5, 7)
    assert (result["paired_seed_union_gained"], result["paired_seed_union_lost"]) == (2, 0)


def test_synthetic_gate_requires_nonincreasing_owners_matched_raw_curve():
    rows = [{"lane": f"corrupt_{dose}", "owners": 768, "raw_exact": 768 - dose} for dose in range(9)]
    assert _synthetic_gate(rows)["passed"]
    rows[5]["raw_exact"] += 2
    assert not _synthetic_gate(rows)["passed"]
    assert np.isclose(_wilson(0, 768)[0], 0)
    assert np.isclose(_wilson(768, 768)[1], 1)


def test_near_distance_audit_uses_native_integral_graphs(monkeypatch):
    from casmi.chem import ELEMENT_INDEX
    from casmi.e2s.graphs import MolTensors
    from scripts.specworld import seed_analog_roles

    c, o, n = (ELEMENT_INDEX[z] for z in ("C", "O", "N"))
    bonds = _graph(3, [(0, 1, 1), (1, 2, 1)])
    graphs = [MolTensors(np.array([c, c, z]), np.zeros(3, np.int8), np.array([3, 2, 1]), bonds)
              for z in (o, n)]
    monkeypatch.setattr(seed_analog_roles, "packed_tensors", lambda data, member: graphs[member])
    data = SimpleNamespace(
        graph_data=SimpleNamespace(
            source=SimpleNamespace(members=pl.DataFrame({"mol_id": [10, 20]})),
            atom_counts=np.array([3, 3]), locked=np.array([0]), rows=np.array([100, 200]),
            counts=np.array([[2, 1, 0], [2, 0, 1]]),
        ),
        flow=SimpleNamespace(scan_member=np.array([-1, 1])),
        kekule=SimpleNamespace(member_supported=np.ones(2, dtype=bool)),
    )
    locked = SimpleNamespace(
        roles=pl.DataFrame({"owner": [10], "heavy_atoms": [3], "atoms": [[6, 6, 8]], "donor_scans": [[1]]}),
        near=pl.DataFrame({"owner": [10], "donor_rank": [1]}), donors={10: [200]},
    )
    row = _near_training_distances(data, locked).row(0, named=True)
    assert row["owner"] == 10 and not row["same_seed_formula"]
    assert row["near_integral_witness"] == row["near_seed_slot_witness"] == 6


def test_score_roles_allow_real_donors_after_synthetic_nulls():
    synthetic = {"dose": 0, "near_donor_rank": None, "near_donor_row": None, "incumbent_keys": []}
    near = {"dose": None, "near_donor_rank": 2, "near_donor_row": 500, "incumbent_keys": ["test"]}
    rows = _role_frame([synthetic] * 101 + [near])
    assert rows.row(-1, named=True) == near
