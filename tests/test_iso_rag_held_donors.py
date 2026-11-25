import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.iso_rag.held_donors import (
    REFERENCE_FORMAT,
    attach,
    attach_donors,
    eligible_fit_rows,
    verify_queries,
)


def test_reference_fit_intersection_closes_copies_and_corrected_keys():
    physical = pl.DataFrame({"spec_row": np.arange(8), "mol_id": np.array([1, 2, 3, 4, 5, 6, 7, 8], np.uint32)})
    fit = pl.DataFrame({"mol_id": [1, 2, 3, 4, 5, 6], "spectra": [[0], [1], [2], [3], [4], [5]]})
    measured = physical.filter(pl.col("spec_row") != 0)
    trusted = pl.DataFrame({"mol_id": [1, 2, 3, 4, 5, 7, 8], "metric_key": list("ABCDBFG")})
    got = eligible_fit_rows(physical, fit, measured, trusted, pl.Series(["B"]),
                            np.array([0, 1, 2, 3, 4, 5, 2, 7]), np.array([6]))
    assert got.tolist() == [3]
    bad = fit.with_columns(mol_id=pl.col("mol_id") + 1)
    with pytest.raises(ValueError, match="another physical store"):
        eligible_fit_rows(physical, bad, measured, trusted, pl.Series(["B"]), np.arange(8), np.array([6]))


def test_signed_held_queries_must_bind_every_scan_and_disjoint_components():
    roster = pl.DataFrame({"qid": [11, 12], "mol_id": [1, 2], "metric_key": ["A", "B"],
                           "spectra": [[10, 12], [14]], "lane": ["selection", "calibration"],
                           "formula": ["CH4", "H2O"], "component": [5, 6]})
    physical = pl.DataFrame({"spec_row": [10, 12, 14], "mol_id": [1, 1, 2], "spec_id": [21, 22, 23]})
    decisions = physical.with_columns(kept_for_lane=pl.lit(True))
    verify_queries(roster, decisions, physical)
    with pytest.raises(ValueError, match="component crosses"):
        verify_queries(roster.with_columns(component=pl.lit(9)), decisions, physical)
    with pytest.raises(ValueError, match="unadmitted"):
        verify_queries(roster, decisions.with_columns(kept_for_lane=pl.col("spec_row") != 12), physical)


def test_attach_uses_identical_slots_on_twins_and_rejects_identity_or_stale_scan():
    queries = pl.DataFrame({"qid": [1, 2], "spectra": [[9, 10], [11]], "lane": ["selection", "calibration"]})
    bags = pl.concat([queries.with_row_index("bag_id", offset=20), queries.with_row_index("bag_id", offset=30)])
    donors = pl.DataFrame({"qid": [1, 1], "lib_row": [29, 31], "key": ["K", "L"], "rank": [0, 1],
                           "query_row": [10, 10], "exact_eligible": [False, False]})
    result = attach_donors(bags, queries, donors)
    assert result.select("bag_id", "lib_row", "rank").rows() == [(20, 29, 0), (20, 31, 1), (30, 29, 0), (30, 31, 1)]
    with pytest.raises(ValueError, match="identity shortcut"):
        attach_donors(bags, queries, donors.with_columns(exact_eligible=pl.lit(True)))
    with pytest.raises(ValueError, match="foreign query acquisition"):
        attach_donors(bags, queries, donors.with_columns(query_row=pl.lit(11)))
    with pytest.raises(ValueError, match="native twins"):
        attach_donors(bags.filter(pl.col("bag_id") != 30), queries, donors)


def test_attachment_binds_signed_payload_and_held_ancestry(tmp_path):
    query_store = {"path": "/physical", "files": {}}
    directory = {name: tmp_path / name for name in ("geometry", "refs", "out")}
    for path in directory.values():
        path.mkdir()
    queries = pl.DataFrame({"qid": [1], "spectra": [[9]], "lane": ["selection"]})
    table = {
        "geometry": {"bags": pl.concat([queries.with_row_index("bag_id", offset=2),
                                        queries.with_row_index("bag_id", offset=3)]),
                     "lists_s3": pl.DataFrame({"bag_id": [2, 3], "row": [4, 5]}),
                     "drawings": pl.DataFrame({"row": [4, 5], "smiles": ["C", "N"]})},
        "refs": {"queries": queries, "donors": pl.DataFrame({"qid": [1], "lib_row": [20], "key": ["A"],
                                                           "rank": [0], "query_row": [9], "exact_eligible": [False]}),
                 "reference_structures": pl.DataFrame({"mol_id": [10], "smiles": ["C"]})},
    }
    ancestry = {"selection": {"sha256": "s"}, "fit_impact": {"sha256": "f"}}
    manifests = {}
    for name, files in table.items():
        path = directory[name]
        for stem, frame in files.items():
            frame.write_parquet(path / f"{stem}.parquet")
        manifests[name] = {"format": REFERENCE_FORMAT, "inputs": ancestry.copy(),
                           "stores": {"query_store": query_store, "reference_store": query_store},
                           "outputs": {file.name: receipt.file_digest(file) for file in path.glob("*.parquet")}}
        receipt.write(path / "manifest.json", manifests[name])

    result = attach(directory["refs"], directory["geometry"], directory["out"])
    assert result["counts"]["donor_slots"] == 2
    assert result["tables"]["donors"]["digest"] == receipt.file_digest(directory["out"] / "donors.parquet")
    assert "donor_width" not in result
    manifests["refs"].update(donor_width=25, peak_width=4)
    receipt.write(directory["refs"] / "manifest.json", manifests["refs"])
    wide = attach(directory["refs"], directory["geometry"], directory["out"])
    assert (wide["donor_width"], wide["peak_width"]) == (25, 4)
    receipt.write(directory["refs"] / "manifest.json", manifests["refs"] | {"peak_width": 25})
    with pytest.raises(ValueError, match="widths are inconsistent"):
        attach(directory["refs"], directory["geometry"], directory["out"])
    receipt.write(directory["refs"] / "manifest.json", manifests["refs"])
    manifests["geometry"]["inputs"]["selection"] = {"sha256": "wrong"}
    receipt.write(directory["geometry"] / "manifest.json", manifests["geometry"])
    with pytest.raises(ValueError, match="different held-lane ancestry"):
        attach(directory["refs"], directory["geometry"], directory["out"])
