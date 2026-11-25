import numpy as np
import polars as pl
import pytest

from casmi.isoformer.library import PEAK_FIELDS
from scripts.editsearch.c3_shift_inputs import WIDTH, generic_counts, shift_pairs, verify_bags, verify_donors


def test_exact_shift_and_unshifted_matches_keep_observed_positions():
    query = np.array([[31., .25], [64., .5], [114., .25]])
    donor = np.array([[31., .25], [50., .5], [100., .25]])
    valid, direct, shifted = shift_pairs(query, donor, 14., 14.0001, "[M+H]+", "[M+H]+")
    assert valid and len(direct) == 1 and len(shifted) == 2
    np.testing.assert_allclose(direct.query_mz, [31.])
    np.testing.assert_allclose(shifted.query_mz - shifted.donor_mz, [14., 14.])
    np.testing.assert_allclose(shifted.weight, [.5, .25])
    for adduct, observed in (("[M+Na]+", 14.), ("[2M+H]+", 14.), ("[M+H]+", 14.03)):
        valid, direct, shifted = shift_pairs(query, donor, 14., observed, "[M+H]+", adduct)
        assert not valid and not len(direct) and not len(shifted)


def test_ambiguous_ion_support_does_not_count_as_exclusive_shift():
    query = np.array([[64., .9], [83., .1]])
    donor = np.array([[50., .4], [64., .5], [69., .1]])
    valid, direct, shifted = shift_pairs(query, donor, 14., 14., "[M-H]-", "[M-H]-")
    assert valid and not len(direct)
    np.testing.assert_allclose(shifted.query_mz, [83.])
    valid, direct, shifted = shift_pairs(query, query, 0., 0., "[M-H]-", "[M-H]-")
    assert valid and len(direct) == 2 and not len(shifted)


def test_generic_counts_retain_actual_scan_and_donor_slot_axes():
    keys = np.array([[3, 18, 0], [3, 18, 1], [3, 19, 0]])
    values = np.zeros((len(keys), WIDTH, len(PEAK_FIELDS)), dtype=np.float16)
    good = np.zeros((len(keys), WIDTH), bool)
    direct = good.copy()
    loss_column = PEAK_FIELDS.index("neutral_loss_sqrt_i")
    direct_column = PEAK_FIELDS.index("direct_sqrt_i")
    values[[0, 1], [2, 2], loss_column] = [1., .4]
    values[1, 2, direct_column] = .5
    values[2, 0, loss_column] = .8
    direct[1, 2] = True
    good[[0, 1, 2], [2, 2, 0]] = True
    counts = generic_counts(keys, values, good, direct)
    assert counts[3, 18][2] == (2, 1)
    assert counts[3, 19][0] == (1, 1)
    assert counts[3, 19][2] == (0, 0)
    with pytest.raises(ValueError, match="mask"):
        generic_counts(keys, values, ~good, direct)


def donor_fixture():
    bags = pl.DataFrame({"qid": [7, 8], "bag_id": [7, 8], "spectra": [[0, 1], [2]]})
    donors = pl.DataFrame({"bag_id": [7, 7, 8], "lib_row": [7, 5, 4], "key": ["A" * 14, "B" * 14, "C" * 14],
                           "formula": ["C4H10", "C3H8", "C5H12"], "rank": [0, 1, 0],
                           "exact_eligible": [False] * 3, "query_row": [1, 0, 2], "sim": [.95, .85, .75]})
    ref_owners = np.arange(10) + 20
    at = ref_owners[donors["lib_row"].to_numpy()]
    atlas = donors.select("key", "formula").with_columns(pl.Series("mol_id", at), pl.Series("smiles", ["CCCC", "CCC", "CCCCC"]))
    origin = (donors.rename({"bag_id": "qid"}).drop("exact_eligible")
              .with_columns(pl.Series("mol_id", at), pl.Series("smiles", ["CCCC", "CCC", "CCCCC"]),
                            pl.Series("rank", [2, 4, 1])))
    return bags, donors, origin, atlas, ref_owners


def test_physical_and_metric_embargo_and_donor_order():
    bags, donors, origin, atlas, ref_owners = donor_fixture()
    owners = np.array([7, 7, 8])
    queries = bags.drop("bag_id")
    verify_bags(bags, queries, owners)
    blocked = np.zeros(len(ref_owners), bool)
    hold = pl.Series("key", ["H" * 14])
    result = verify_donors(donors, bags, origin, atlas, ref_owners, blocked, hold)
    assert result.select("qid", "lib_row", "smiles").rows() == [(7, 7, "CCCC"), (7, 5, "CCC"), (8, 4, "CCCCC")]
    with pytest.raises(ValueError, match="ordered query acquisitions"):
        verify_bags(bags.with_columns(pl.col("spectra").list.reverse()), queries, owners)
    with pytest.raises(ValueError, match="metric-key embargo"):
        verify_donors(donors, bags, origin, atlas, ref_owners, blocked, pl.Series("key", ["B" * 14]))
    with pytest.raises(ValueError, match="different physical query"):
        wrong = donors.with_columns(pl.lit(2).alias("query_row"))
        verify_donors(wrong, bags, origin, atlas, ref_owners, blocked, hold)
    with pytest.raises(ValueError, match="order differs"):
        verify_donors(donors, bags, origin.with_columns(pl.Series("rank", [4, 2, 1])), atlas, ref_owners, blocked, hold)
    blocked[7] = True
    with pytest.raises(ValueError, match="physical copy embargo"):
        verify_donors(donors, bags, origin, atlas, ref_owners, blocked, hold)
