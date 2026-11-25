import numpy as np
import polars as pl
import pytest

from scripts.omni_np.fitrows import choose_members, scan_rows


def test_e180_cohorts_preserve_public_owners_and_sparse_scan_budget():
    member_group = np.repeat(np.arange(40), 2)
    e180 = member_group >= 20
    counts = np.where(e180, 7, 3)
    counts[19] = 0
    keep = choose_members(member_group, e180, counts, .22)

    np.testing.assert_array_equal(keep, choose_members(member_group, e180, counts, .22))
    np.testing.assert_array_equal(keep[~e180], counts[~e180] > 0)
    assert np.all(keep[e180][::2] == keep[e180][1::2])
    assert 0 < sum(counts[keep & e180]) / sum(counts[keep]) <= .22
    worst_e180 = np.minimum(counts[keep & e180], 2).sum()
    assert worst_e180 / (sum(keep & ~e180) + worst_e180) <= .25


def test_scan_rows_bind_physical_positions_and_owner():
    members = pl.DataFrame({"mol_id": [100, 200, 300], "spectra": [[], [0, 2], [1]]})
    meta = pl.DataFrame({"mol_id": [200, 300, 200], "spec_id": [159, 15, 2]})

    rows, position = scan_rows(members, meta)
    np.testing.assert_array_equal(rows, [0, 2, 1])
    np.testing.assert_array_equal(position, [1, 1, 2])
    other_owner = members.with_columns(spectra=pl.Series([[], [1, 2], [0]]))
    with pytest.raises(ValueError, match="physical corpus owners"):
        scan_rows(other_owner, meta)


def test_exact_cut_cores_fill_and_reuse_missing_drawings(tmp_path, monkeypatch):
    from casmi.generate.products import cuts
    from scripts.omni_np import fitrows

    monkeypatch.setattr(fitrows, "CACHE", tmp_path)
    monkeypatch.setattr(fitrows, "grant", lambda: 1)
    wanted = pl.Series([core for core, _, _, _ in cuts("CCC")[1]], dtype=pl.String)
    spellings = pl.Series(["OCC", "c1ccccc1", "bad..smiles"])
    first = fitrows.extension_holds(spellings, wanted).sort("smiles")
    assert first.rows() == [("OCC", True, True), ("bad..smiles", False, False), ("c1ccccc1", True, False)]

    def unexpected(_):
        pytest.fail("a second pass over the same drawings must reuse the canonical cut records")

    monkeypatch.setattr(fitrows, "cut_cores_chunk", unexpected)
    assert first.equals(fitrows.extension_holds(spellings, wanted).sort("smiles"))


def test_final_owner_copies_use_physical_rows_and_frozen_policy(tmp_path, monkeypatch):
    from scripts.omni_np import fitrows

    # Owner 2 is embargoed. Its two acquisitions have a registered copy under unheld owner 1.
    meta = pl.DataFrame({"spec_id": [27, 38, 19, 11], "mol_id": [2, 1, 3, 2]})
    held = np.array([False, False, True, False])
    mirror = np.array([True, True, False, True])
    binding = {"n_min": 1, "generation": str(tmp_path / "generation"),
               "serving_meta": {"sha256": "meta"}, "arrays": {"a": {"sha256": "mirrors"}}}

    def closure(data, rows, selection):
        assert rows.equals(meta)
        np.testing.assert_array_equal(selection, [0, 3])
        return mirror, binding

    monkeypatch.setattr(fitrows, "selection_copy_mask", closure)
    blocked, report = fitrows.close_owner_copies(tmp_path, meta, held, {"outer_mirrors": binding})
    np.testing.assert_array_equal(blocked, mirror)
    assert report["origin_scans"] == 2
    assert report["additional_corpus_scans"] == 1
    with pytest.raises(ValueError, match="different registered mirror graph"):
        fitrows.close_owner_copies(tmp_path, meta, held, {"outer_mirrors": binding | {"n_min": 4}})


def test_spectrum_lists_project_subsets_without_changing_member_order():
    from scripts.omni_np.fitrows import spectrum_lists

    members = pl.DataFrame({"mol_id": [10, 20, 30, 40], "spectra": [[2, 0], [], [4], [1, 3]]})
    raw = pl.DataFrame({"mol_id": [10, 40, 10, 40, 30]})
    scans, positions = scan_rows(members, raw)
    keep = scans != 1
    counts = np.bincount(positions[keep], minlength=len(members))
    projected = members.with_columns(spectrum_lists(scans[keep], counts))

    assert projected.schema == members.schema
    assert projected["spectra"].to_list() == [[2, 0], [], [4], [3]]
    projected_scans, projected_positions = scan_rows(projected, raw)
    np.testing.assert_array_equal(projected_scans, scans[keep])
    np.testing.assert_array_equal(projected_positions, positions[keep])
