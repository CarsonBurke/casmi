import numpy as np
import polars as pl
import pytest

from scripts.iso_rag.reference_guard import c1_pairs, copy_components, eligible_reference_rows

FIT_KEY = "AAAAAAAAAAAAAA"
HELD_KEY = "BBBBBBBBBBBBBB"
EXTERNAL_KEY = "CCCCCCCCCCCCCC"
OTHER_KEY = "DDDDDDDDDDDDDD"


def test_reference_roles_isolate_fit_selection_and_explicit_w1_exceptions():
    refs = pl.DataFrame({
        "spec_row": [0, 1, 2, 3, 4, 5, 6],
        "key": [FIT_KEY, HELD_KEY, EXTERNAL_KEY, FIT_KEY, HELD_KEY, OTHER_KEY, None],
    })
    held = [HELD_KEY, EXTERNAL_KEY]
    assert eligible_reference_rows(refs, [0, 1, 4], held, lane="fit")["spec_row"].to_list() == [0]
    assert eligible_reference_rows(refs, [2, 3, 6], held, lane="selection")["spec_row"].to_list() == [3]
    w1 = eligible_reference_rows(refs, [0, 1, 2, 4, 6], held, lane="w1",
                                 blocked_rows=[4], w1_held_keys=[HELD_KEY])
    assert w1["spec_row"].to_list() == [0, 1]
    with pytest.raises(ValueError, match="require W1"):
        eligible_reference_rows(refs, [1, 3], held, lane="selection", w1_held_keys=[HELD_KEY])
    with pytest.raises(ValueError, match="outside the held-key union"):
        eligible_reference_rows(refs, [0], held, lane="w1", w1_held_keys=[FIT_KEY])


def test_c1_pairing_uses_all_query_scans_and_closes_relabelled_copies():
    # Scoring scan is 0. Scan 1 has a different adduct, but its copies must
    # still be excluded from scoreable references for scan 0.
    acquisitions = pl.DataFrame({
        "spec_row": list(range(12)),
        "lib": ["gnps", "gnps", "massbank", "mona", "gnps", "massbank", "gnps", "massbank",
                "massbank", "massbank", "massbank", "massbank"],
        "high_res": [True] * 11 + [False],
        "mode": ["P"] * 10 + ["N", "P"],
        "adduct": ["[M+H]+", "[M+Na]+"] + ["[M+H]+"] * 10,
        "precursor_mz": [100.] * 9 + [100.03, 100., 100.],
    })
    refs = acquisitions.filter(pl.col("spec_row") >= 2).with_columns(
        pl.Series("key", [FIT_KEY, FIT_KEY, OTHER_KEY, FIT_KEY, FIT_KEY, OTHER_KEY, FIT_KEY,
                          FIT_KEY, FIT_KEY, FIT_KEY]),
    )
    # Rows 1+4 are exact copies carried under different labels and 2+3
    # carry processed manifestations. Sparse closure must merge all four.
    exact = np.array([0, 1, 2, 3, 1, 5, 6, 7, 8, 9, 10, 11])
    components = copy_components(exact, np.array([[4, 2], [2, 3]], dtype=np.int64))
    assert components[[1, 2, 3, 4]].tolist() == [1, 1, 1, 1]

    bags = pl.DataFrame({"bag_id": [42, 43, 44], "spectra": [[0, 1], [8], []],
                         "truth_key": [OTHER_KEY, FIT_KEY, OTHER_KEY], "cls": ["C3", "C2", "C1"]})
    candidates = pl.DataFrame({"bag_id": [42, 42, 44], "row": [551, 552, 553],
                               "key": [FIT_KEY, OTHER_KEY, FIT_KEY], "is_true": [False, True, True]})
    pairs = c1_pairs(bags, candidates, acquisitions, refs, components)
    assert pairs.rows() == [(42, 551, FIT_KEY, 0, 5), (42, 552, OTHER_KEY, 0, 7)]
    changed_truth = bags.with_columns(truth_key=pl.lit(FIT_KEY), cls=pl.lit("C1"))
    changed_labels = candidates.with_columns(is_true=~pl.col("is_true"))
    assert c1_pairs(changed_truth, changed_labels, acquisitions, refs, components).equals(pairs)


def test_c1_pairing_respects_same_library_aliases_and_native_metadata():
    acq = pl.DataFrame({"spec_row": [0, 1], "lib": ["massbank", "hmdb-massbank_ext"],
                        "high_res": [True, True], "mode": ["P", "P"],
                        "adduct": ["[M+H]+", "[M+H]+"], "precursor_mz": [100., 100.]})
    refs = acq.slice(1, 1).with_columns(key=pl.lit(FIT_KEY))
    bags = pl.DataFrame({"bag_id": [0], "spectra": [[0]]})
    candidates = pl.DataFrame({"bag_id": [0], "row": [7], "key": [FIT_KEY]})
    assert c1_pairs(bags, candidates, acq, refs, np.arange(2)).is_empty()
    with pytest.raises(ValueError, match="no signed metadata"):
        c1_pairs(bags, candidates, acq.slice(1, 1), refs, np.arange(2))
    with pytest.raises(ValueError, match="outside the spectrum store"):
        copy_components(np.arange(2), np.array([[1, 2]]))


def test_cross_adduct_opportunity_requires_matching_neutral_mass():
    acq = pl.DataFrame({"spec_row": [0, 1, 2, 3], "lib": ["gnps", "mona", "mona", "mona"],
                        "high_res": [True] * 4, "mode": ["P"] * 4,
                        "adduct": ["[M+H]+", "[M+Na]+", "[M+Na]+", "[2M+Na]+"],
                        "precursor_mz": [100., 121.98194, 100., 121.98194]})
    bags = pl.DataFrame({"bag_id": [0], "spectra": [[0]]})
    candidates = pl.DataFrame({"bag_id": [0], "row": [7], "key": [FIT_KEY]})
    refs = acq.slice(1).with_columns(key=pl.lit(FIT_KEY))
    assert c1_pairs(bags, candidates, acq, refs, np.arange(4)).is_empty()
    assert c1_pairs(bags, candidates, acq, refs, np.arange(4), cross_adduct=True)["lib_row"].to_list() == [1]
