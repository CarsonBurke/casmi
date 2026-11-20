import numpy as np
import polars as pl

from scripts.toys.panel_coverage import library_counts, standardize


def test_membership_unions_aliases_anchors_and_cached_keys_once(tmp_path):
    store = tmp_path / "e2s/isomers"
    (store / "anchors").mkdir(parents=True)
    arrays = {
        "anchors/group": [0, 0],
        "anchors/own": [0, -1],
        "anchors/isomers": [3, 4],
        "group_off": [0, 4],
        "group_rep": [4],
        "ik14": np.array(["OTHER", "ALIAS", "RAW", "LAST"], dtype="S14"),
        "key_rows": [1, 2],
        "key": np.array(["B", "C"], dtype="S14"),
    }
    for name, data in arrays.items():
        np.save(store / name, data)
    lib = pl.DataFrame(
        {
            "mol_id": [0, 1, 2, 3],
            "key": ["A", "B", "C", "LAST"],
            "train_ik14s": [["A"], ["ALIAS"], ["C"], ["LAST"]],
            "n_spectra": [1, 2, 1, 0],
        }
    )
    # The inserted query uses a measured key whose anchor is absent.
    result = library_counts(tmp_path, np.array([0, 1]), lib)
    assert result["measured"].to_list() == [2, 3]
    assert result["rivals"].to_list() == [3, 4]


def test_reweight_only_over_observed_target_strata():
    target = pl.DataFrame({"pop_bin": ["1", "2–5", "6–20"], "mass": [0.5, 0.25, 0.25]})
    scores = pl.DataFrame(
        {"pop_bin": ["1", "1", "6–20", "101+"], "top1": [1.0, 0.0, 1.0, 0.0], "rr": [1.0, 0.5, 1.0, 0.0]}
    )
    r = standardize(scores, target)
    assert r["n"] == 4 and r["contributing"] == 3 and r["supported_mass"] == 0.75
    assert np.isclose(r["ess"], 3) and np.isclose(r["top1"], 2 / 3) and np.isclose(r["rr"], 5 / 6)
