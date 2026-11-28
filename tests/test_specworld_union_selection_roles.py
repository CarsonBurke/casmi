import numpy as np
import polars as pl
import pytest

from scripts.specworld.union_selection_roles import project


def inputs():
    reserve = pl.DataFrame({
        "qid": [0, 1, 2, 3, 4],
        "mol_id": [10, 11, 12, 13, 14],
        "metric_key": ["A", "B", "C", "D", "E"],
        "formula": ["C2", "C3", "C4", "C5", "C3"],
        "spectra": [[200], [201], [203, 202], [204], [205]],
        "component": [0, 1, 2, 3, 4],
        "lane": ["selection"] * 4 + ["calibration"],
    })
    scaffolds = pl.DataFrame({
        "mol_id": [10, 11, 12, 13, 14],
        "scaffold": ["fit", "calibrate", "", "unique", "calibrate"],
    })
    fit = pl.DataFrame({"qid": [20, 21], "metric_key": ["F", "G"], "family": ["murcko:fit", "acyclic:G"]})
    scans = pl.DataFrame({
        "mol_id": [10, 11, 12, 12, 13, 14],
        "spec_row": [200, 201, 202, 203, 204, 205],
        "spec_id": [300, 301, 302, 303, 304, 305],
        "kept_for_lane": [True] * 6, "fit_copy": [False] * 6,
    })
    return reserve, scaffolds, fit, scans, np.arange(200, 206)


def test_plateau_roles_exclude_training_and_source_calibration_families():
    keys, queries, counts = project(*inputs())
    assert keys["qid"].to_list() == [12, 13]
    assert keys["family"].to_list() == ["acyclic:C", "murcko:unique"]
    assert keys["group"].to_list() == ["reserve:2", "reserve:3"]
    assert keys["fold"].to_list() == [4, 4]
    assert queries["spec_ids"].to_list() == [[303, 302], [304]]
    assert queries["reserve_qid"].to_list() == [2, 3]
    assert counts["selection_shared_fit_family"] == 1
    assert counts["selection_shared_calibration_family"] == 1
    assert counts["scans"] == 3


def test_selection_requires_physical_copy_veto():
    reserve, scaffolds, fit, scans, veto = inputs()
    with pytest.raises(ValueError, match="copy-veto"):
        project(reserve, scaffolds, fit, scans, veto[veto != 202])
