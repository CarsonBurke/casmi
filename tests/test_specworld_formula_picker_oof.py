import numpy as np
import polars as pl
import pytest

from scripts.specworld.formula_picker_oof import match_recipients, recipient_scans


def test_formula_recipients_follow_exact_signed_order_and_owners():
    owners = pl.DataFrame({"qid": [21, 5], "fold": [1, 0]})
    routes = pl.DataFrame({"scan": [10, 12, 72], "mol_id": [5, 5, 21], "fold": [0, 0, 1]})
    scan_ids = np.array([-1, 10, 12, 72])
    views = np.array([[2, 1, 0], [3, 0, 0]])
    assert recipient_scans(owners, routes, scan_ids, views).to_dict(as_series=False) == {
        "qid": [5, 21], "fold": [0, 1], "spectra": [[12, 10], [72]],
    }
    with pytest.raises(ValueError, match="does not belong"):
        recipient_scans(owners, routes, scan_ids, views[::-1])


def test_matching_excludes_copy_groups_families_mass_and_unknown_context():
    group = np.array([0, 0, 1, 2, 3, 4])
    family = np.array([0, 1, 0, 3, 1, 2])
    mass = np.array([100., 100.5, 101., 101.9, 104., np.nan])
    got = match_recipients(np.arange(len(group)), np.zeros(len(group), dtype=np.int64), mass, group, family)
    np.testing.assert_array_equal(got, [3, 2, 1, 0, -1, -1])
