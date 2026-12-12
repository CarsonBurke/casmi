"""Small, unlabeled synthetic checks on the full-slate drawing audit."""

import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi.structure.graph import drawn_graph
from scripts.v34 import slate_drawings as audit
from scripts.v34 import slate_drawings_physics, slate_inputs


def _proposals():
    tab = pl.DataFrame(
        dict(
            uid=["x", "x"],
            mk=["a", "b"],
            metric_key=["r1", None],
            score=[4.0, None],
            smiles=["CC(C)=O", None],
            formula=["C3H6O", None],
            wrow=[1, 0],
            writer_formula=["C3H6O", "CH4"],
        )
    ).with_row_index("slot")
    raw = pl.DataFrame(
        dict(
            uid=["x"] * 3,
            mk=["a"] * 3,
            metric_key=["r2", "r1", "r0"],
            score=[4.0, 4.0, 6.0],
            route=["edit", "search", "alt"],
            is_c3=[1, 0, 0],
            is_alt_precursor_hyp=[0, 0, 1],
            smiles=["C=C(C)O", "CC(C)=O", "CC(=O)C"],
            formula=["C3H6O"] * 3,
        )
    )
    written = pl.DataFrame(dict(wrow=[0, 1], wmk=["b", "a"], written=["C", "C=C(C)O"]))
    return tab, raw, written


def test_primary_lexical_tie_beats_writer_and_alternative_precursor():
    tab, raw, written = _proposals()
    for order in (raw, raw.reverse()):
        rows, aliased = audit.representatives(tab, order, written)
        assert rows["physical"].to_list() == rows["inverse"].to_list() == ["CC(C)=O", "C"]
        assert aliased["metric_key"].to_list() == ["r1", "r2"]
    with pytest.raises(ValueError, match="wrong winner"):
        audit.representatives(tab, raw.filter(pl.col("metric_key") != "r1"), written)
    with pytest.raises(ValueError, match="writer key"):
        audit.representatives(tab, raw, written.with_columns(wmk=pl.lit("a")))


def _graphs():
    return {s: drawn_graph(Chem.MolFromSmiles(s)) for s in ("CC(C)=O", "CC(=O)C", "C=C(C)O", "C1CC1O")}


def test_graph_certificates_distinguish_tautomer_and_connectivity_under_mask_collision():
    graphs = _graphs()
    formulas = {s: audit.formula(g) for s, g in graphs.items()}
    assert set(formulas.values()) == {("C3H6O", 0)}
    x, y, z, w = graphs
    result, changed = audit.aliases(
        [(0, x, x), (1, x, y), (2, x, z), (3, x, w), (4, x, "absent")],
        graphs,
        formulas,
        dict.fromkeys(graphs, b"same"),
    )
    assert changed == [2, 3]
    assert result["classes"] == dict(
        literal=1, same_graph=1, same_skeleton_other_drawing=1, other_connectivity=1, no_graph=1
    )
    assert result["different_masks"] == 0
    ties = audit.collisions(
        list(graphs), graphs, np.zeros((4, 7)), np.zeros(4, int), np.array([0, 0, 0]), np.array([1, 2, 3])
    )
    assert ties["graph_equal"] == ties["same_skeleton_other_graph"] == ties["distinct_skeleton"] == 1


def test_formula_repair_is_neutral_only_and_preserves_other_groups():
    raw = np.array(["", "C3H6O", "", "", "C3H6O", "C3H6O"])
    repaired = audit.formula_repair(
        raw, [("C3H6O", 0), ("untrusted", 0), ("C3H6O", 1), ("C3H6O", -1), ("C3H6O", 0), ("C3H6O", 0)]
    )
    assert repaired.tolist() == ["C3H6O", "C3H6O", "", "", "C3H6O", "C3H6O"]
    assert raw[0] == ""
    owner = np.array([0, 0, 0, 0, 1, 1])
    obs = dict(intersection=np.array([5, 1, 1, 1, 1, 1, 10]), union=np.full(7, 10))
    neighborhoods, left, right = audit.neighborhoods(
        owner,
        slate_inputs.formula_groups(raw),
        slate_inputs.formula_groups(repaired),
        obs,
        dict(missing=raw == ""),
    )
    assert neighborhoods["added_near50"] == dict(pairs=1, owners=1, slots=2, missing=1)
    assert left.tolist() == [4] and right.tolist() == [5]


def _grid():
    owner = np.array([0, 0, 1])
    rows = np.array([13, 9, 13])
    scan_owner = np.array([1, 0, 1, 0])
    d = slate_inputs.schedule(owner, rows, scan_owner, 2)
    d.update(
        start=np.array([0, 2]),
        owner=owner,
        mol_rows=rows,
        formula_id=np.array([1, 1, 2]),
        generated=np.zeros(3, bool),
        scan_owner=scan_owner,
    )
    return d, [v.copy() for v in (owner, rows, d["formula_id"], d["generated"])]


@pytest.mark.parametrize("field", ["mol_rows", "formula_id", "slot_instance", "rows", "scan_ids", "slot_off"])
def test_projection_refuses_changed_occurrences_even_if_all_original_graphs_remain(field):
    d, args = _grid()
    audit.verify_grid(d, *args)
    if field == "slot_off":
        d[field][1] += 1
    elif field == "scan_ids":
        d[field][0] = -1
    else:
        d[field][[0, 2]] = d[field][[2, 0]] if field != "mol_rows" else [9, 13]
        if field == "rows":
            d[field][0] = 44
    with pytest.raises(ValueError):
        audit.verify_grid(d, *args)


def test_collision_evidence_keeps_empty_scans_and_requires_common_peak_order():
    owner = np.array([0, 0, 1, 1, 2, 2])
    d = slate_inputs.schedule(owner, np.arange(6), np.array([0, 1, 2, 0]), 3)
    d["off"] = np.r_[np.arange(7), 6, 6]
    obs = np.zeros((6, 16), np.float32)
    obs[:, 7] = 1
    obs[:4, 0] = 1
    obs[:, 4] = [0.3, 0.1, 0.2, 0, 0, 0]
    global_ = np.zeros((8, 4), np.float32)
    global_[:, 0] = [2, 0, 0.5, 0, 0, 0, -2, 0]

    def check():
        return slate_drawings_physics.compare(
            d, {"obs": obs, "global": global_}, np.array([0, 2, 4]), np.array([1, 3, 5])
        )

    result = check()
    assert result["pairs"] == 3 and result["scan_votes"] == 4 and result["peak_votes"] == 3
    assert result["same_support"] == 2 and result["empty"] == 1
    assert result["same_support_changed_p"] == result["same_support_twofold"] == 1
    assert result["above"] == {"0.0": 1, "0.01": 1, "0.1": 1, "1.0": 0}
    obs[1, 7] = 0.1
    with pytest.raises(ValueError, match="weights"):
        check()
