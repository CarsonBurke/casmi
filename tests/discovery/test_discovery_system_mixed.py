"""The factual mixed projection must physically remove withheld contributors."""

import numpy as np
import polars as pl
import pytest
from scipy import sparse

from scripts.discovery import system_mixed as run


def measurements():
    raw = pl.DataFrame(
        {
            "molecule_id": ["a", "a", "b"],
            "precursor_mz": [12.0, 15.0, 35.0],
            "adduct": ["[M+H]+"] * 3,
            "ms2_mzs": [[1.0]] * 3,
            "ms2_normalized_intensities": [[1.0]] * 3,
        }
    )
    allow = np.array([[0, 1, 1], [1, 0, 1]], bool)
    group = np.array([1, 0])
    rules = dict(
        queries=np.array(["a", "b"]),
        owners=np.array(["x", "y", "z"]),
        deployment=allow,
        group=group,
        matched=allow[group],
    )
    spec = dict(owners=2, scans=3, order_sha256=run.queries.order_digest(["a", "b"]))
    return raw, rules, spec


def test_inputs_fail_on_foreign_features_and_mismatched_owner_order():
    raw, rules, spec = measurements()
    assert run.validate_inputs(raw, rules, spec).to_list() == ["a", "b"]
    for rejected in (raw.with_columns(truth=pl.lit("x")), raw.reverse(), raw.head(2)):
        with pytest.raises(ValueError, match="physical input"):
            run.validate_inputs(rejected, rules, spec)
    with pytest.raises(ValueError, match="physical input"):
        run.validate_inputs(raw, dict(rules, queries=rules["queries"][::-1]), spec)


def test_reject_shifted_masks_and_unassigned_rows():
    raw, rules, spec = measurements()
    for field, value in [
        ("group", np.array([1, -1])),
        ("group", np.array([0, 1])),
        ("matched", ~rules["matched"]),
        ("matched", rules["matched"].astype(int)),
        ("deployment", np.ones((2, 3), bool)),
        ("deployment", np.zeros((2, 3), bool)),
    ]:
        with pytest.raises(ValueError, match="invalid deployment"):
            run.validate_inputs(raw, dict(rules, **{field: value}), spec)


def test_excluded_recordings_do_not_contribute_or_keep_novel_sites_observed(tmp_path):
    # Donor 1 is the only direct witness of x and the only owner of y.
    refs = (
        pl.DataFrame(
            {
                "drawing": [b"x", b"y", b"z"],
                "skeleton": [b"a", b"b", b"c"],
                "mass": [1.0, 2.0, 3.0],
                "atom": [0, 2, 3],
                "partners": [3, 1, 1],
                "owners": [[0, 1], [1], [2]],
            }
        ),
        np.array([2, 1, 1, 1], np.int32),
    )
    spectra = sparse.eye(5, format="csr"), np.array([0, 1, 1, 2, 2])
    prev = run.project(tmp_path, np.array([1, 0, 1], bool), refs, spectra, None)
    assert prev["fit"] == prev["parts"] == 2
    table = pl.read_ipc(tmp_path / "parts.arrow", memory_map=False)
    assert table["drawing"].to_list() == [b"x", b"z"]
    assert table["partners"].to_list() == [2, 1]
    assert table["owners"].to_list() == [[0], [1]]
    assert "skeleton" not in table.columns
    with np.load(tmp_path / "measured.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["owner"], [0, 1, 1])
        np.testing.assert_array_equal(z["indices"], [0, 3, 4])
    # Equal counts can conceal a different contributor set.
    with pytest.raises(ValueError, match="historical projection"):
        run.project(tmp_path, np.array([0, 1, 1], bool), refs, spectra, prev)


def test_partial_ballots_and_blank_interior_slots_stay_in_place():
    response = pl.DataFrame(
        {
            "molecule_id": ["a", "b"],
            "smiles": [["X", "", "Y"], []],
            "direct": [["XX"], ["ZZ"]],
            "routes": [4, 0],
        }
    )
    ids = response["molecule_id"]
    frame = run.ballot(ids, response)
    assert frame.columns == ["molecule_id", "smiles"]
    assert frame["smiles"].to_list() == [["X", None, "Y"] + [None] * 22, [None] * 25]
    with pytest.raises(ValueError, match="invalid mixed"):
        run.ballot(ids.reverse(), response)
    with pytest.raises(ValueError, match="invalid mixed"):
        run.ballot(ids, response.with_columns(routes=pl.lit(1, dtype=pl.Int64)))
    with pytest.raises(ValueError, match="budget"):
        run.ballot(ids, response.with_columns(routes=pl.lit(30, dtype=pl.Int64), smiles=pl.lit(["X"] * 26)))
