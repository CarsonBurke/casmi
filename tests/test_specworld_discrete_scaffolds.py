from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.specworld import evaluate_discrete_scaffolds as reader


def test_locked_scaffold_read_binds_physical_roles_and_as_drawn_candidates(tmp_path, monkeypatch):
    monkeypatch.setattr(reader, "PANEL_SIZE", 2)
    monkeypatch.setattr(reader, "DRAWS", 2)
    panel = pl.DataFrame({"owner": pl.Series([2, 5], dtype=pl.UInt32), "key": ["A" * 14, "B" * 14],
                          "heavy_atoms": [4, 4]})
    roles = panel.with_columns(donor_scans=pl.Series([[6, 7], [8, -1]]), donors=pl.Series([1, 0]))
    gate_input = {"gate": {"sha256": "fixed"}}
    monkeypatch.setattr(reader, "_gate_panel", lambda *_: (panel, gate_input))
    graph = SimpleNamespace(
        source=SimpleNamespace(members=pl.DataFrame({"mol_id": [2, 5, 7, 8, 9]})),
        atom_counts=np.array([4, 4, 3, 4, 5]), locked=np.array([0, 1]),
        rows=np.array([100, 101, 102, 103, 104]), binding={"locked_owners": 2},
    )
    flow = SimpleNamespace(
        scan_member=np.array([-1, -1, -1, -1, -1, -1, 2, 3, 4]),
        _donors=lambda _: np.array([[6, 7], [8, -1]]),
    )
    data = SimpleNamespace(
        graph_data=graph, flow=flow, binding={"flow_gradient_owners": 3},
        kekule=SimpleNamespace(member_supported=np.array([True, True, True, False, False])),
        kekule_binding={"row_count": 5},
    )
    draws = pl.DataFrame([
        {"owner": owner, "arm": arm, "draw": draw, "raw_key": key,
         "raw_smiles": smiles, "projected_key": key if draw else "", "projected_smiles": smiles if draw else ""}
        for arm in reader.ARMS
        for owner, key, smiles in ((2, "A" * 14, "C1CCC1"), (5, "B" * 14, "C1CCCC1"))
        for draw in range(2)
    ])
    roles_path, draws_path = tmp_path / "roles.parquet", tmp_path / "draws.parquet"
    roles.write_parquet(roles_path)
    draws.write_parquet(draws_path)
    decode_path = tmp_path / "decode.json"
    panel_digest = reader._panel_digest(panel)
    receipt.write(decode_path, {
        "format": reader.TAPE_FORMAT, "draws": 2, "steps": reader.STEPS,
        "graph_binding": graph.binding, "panel_digest": panel_digest, "inputs": gate_input,
        "recipe": {"snapshot": data.binding, "kekule_labels": data.kekule_binding},
        "outputs": {"roles": receipt.file_digest(roles_path)},
    })
    receipt.write(tmp_path / "development.json", {
        "format": reader.FORMAT + "-locked-report", "panel_digest": panel_digest,
        "draws": 2, "steps": reader.STEPS,
        "inputs": gate_input | {"decode_receipt": receipt.file_digest(decode_path)},
        "outputs": {"draws": receipt.file_digest(draws_path)},
    })
    args = SimpleNamespace(tape=tmp_path, development=tmp_path, kekule=tmp_path, gate=tmp_path / "gate.json")
    bound_roles, bound_draws, _, bound_panel = reader._read_locked(args, data)
    assert bound_panel == panel_digest
    assert reader._donor_rows(data, bound_roles) == {2: [102], 5: []}
    wrong_donors = bound_roles.with_columns(donor_scans=pl.Series([[6, 7], [7, -1]]))
    with pytest.raises(ValueError, match="donor scans differ"):
        reader._donor_rows(data, wrong_donors)
    truth = dict(panel.select("owner", "key").iter_rows())
    counts = reader._scaffold_counts(
        bound_draws, truth, {2: {"C1CC1"}, 5: set()},
        {"C1CCC1": "C1CCC1", "C1CCCC1": "C1CCCC1"}, {"C1CCCC1"},
    )["formula"]
    raw, projected = counts["raw"], counts["projected"]
    assert raw["cyclic"]["draws"] == 4
    assert raw["cyclic"]["distinct_owner_keys"] == raw["cyclic"]["exact_hit_owners"] == 2
    different = raw["donor_covered"]["different_from_all_donor_scaffolds"]
    assert different["draws"] == 2 and different["exact_hit_owners"] == 1
    assert projected["donor_covered"]["different_from_all_donor_scaffolds"]["draws"] == 1
    assert raw["absent_from_copy_clean_fit_scaffolds"]["exact_hit_owners"] == 1

    duplicate_draw = pl.concat([bound_draws.head(1), bound_draws.head(1), bound_draws.slice(2)])
    with pytest.raises(ValueError, match="draw ordinal"):
        reader._validate_draws(duplicate_draw, panel["owner"])
    draws.head(1).write_parquet(draws_path)
    with pytest.raises(ValueError, match="frozen forward input changed"):
        reader._read_locked(args, data)
