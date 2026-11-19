"""Cross-formula evidence must distinguish a matching key, an unresolved row, and a proved absence."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/toys"))
import peptide_absence


def test_other_formula_skeletons_need_verified_metric_keys(tmp_path, monkeypatch):
    iso = tmp_path / "e2s/isomers"
    (iso / "anchors").mkdir(parents=True)
    (iso / "meta.json").write_text(json.dumps({"build": "fixture", "skeleton": "certificate-v1", "rows": 5}))
    np.save(iso / "anchors/own.npy", np.full(4, -1, dtype=np.int32))
    np.save(iso / "anchors/group.npy", np.zeros(4, dtype=np.int32))
    np.save(iso / "group_off.npy", np.array([0, 2, 5]))
    np.save(iso / "skel.npy", np.array([10, 20, 10, 10, 30], np.uint64))
    t = pl.DataFrame(
        {
            "mol_id": [0, 1, 2, 3],
            "key": ["A", "B", "C", "D"],
            "formula": ["F"] * 4,
            "sequence": [None] * 4,
            "rank": [1, 2, 3, 4],
            "smiles": ["a", "b", "c", "d"],
        }
    )
    monkeypatch.setattr(peptide_absence, "target_panel", lambda *_: t)
    monkeypatch.setattr(peptide_absence, "target_skeletons", lambda *_: {"a": 10, "b": 20, "c": 30})

    def keys(rows, _iso):
        assert rows.tolist() == [0, 1, 2, 3, 4]
        return {0: "other", 1: "other", 2: "other", 3: "A", 4: None}

    monkeypatch.setattr(peptide_absence, "canonical_keys", keys)
    result = peptide_absence.run(tmp_path, tmp_path, "bond")["measurements"]
    assert [r["verdict"] for r in result] == [
        "present",
        "absent",
        "missing_row_keys",
        "missing_target_digest",
    ]
    assert (result[0]["matched_row"], result[1]["skeleton_rows"], result[2]["unchecked_rows"]) == (3, 1, 1)
