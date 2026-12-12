"""No model, chemical cache, holdout, or external input required."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery import system_donors as donor


def tables():
    q = pl.DataFrame({"molecule_id": ["q0", "q1", "q2"], "source": [["a"], ["a", "b"], ["a"]]})
    ref = pl.DataFrame({"molecule_id": ["r0", "r1", "r2", "r3"], "source": [["a", "b"], ["a"], ["b"], ["c"]]})
    old = np.array([[False, False, True, True], [False, True, False, True]], dtype=bool)
    return q, ref, old


def test_exact_multisource_veto_and_historical_reuse():
    q, ref, old = tables()
    a = donor.masks(q["source"], ref["source"], old, np.ones(4, bool))
    assert a["matched"].tolist() == [old[0].tolist(), [False, False, False, True], old[0].tolist()]
    assert np.array_equal(a["deployment"][a["group"]], a["matched"])
    assert a["historical"][a["group"]].tolist() == [0, -1, 0]
    assert np.array_equal(a["deployment"][0], old[0] & old[1])


def test_donor_withdrawal_invalidates_exact_reuse():
    q, ref, old = tables()
    a = donor.masks(q["source"], ref["source"], old, np.array([True, True, False, True]))
    assert a["deployment"].shape == (1, 4)
    assert a["historical"].tolist() == [-1]
    assert not a["matched"][:, :3].any()


@pytest.mark.parametrize("key", ["matched", "group", "historical", "deployment", "owners", "queries"])
def test_controller_rejects_tampered_fields(key):
    q, ref, old = tables()
    a = donor.masks(q["source"], ref["source"], old, np.ones(4, bool))
    a.update(queries=np.asarray(q["molecule_id"].to_list()), owners=np.asarray(ref["molecule_id"].to_list()))
    donor.verify(a, q, ref, old)
    if a[key].dtype == bool:
        a[key].flat[0] = ~a[key].flat[0]
    elif a[key].dtype.kind == "U":
        a[key] = a[key][::-1]
    else:
        a[key].flat[0] += 1
    with pytest.raises(ValueError, match="wrong"):
        donor.verify(a, q, ref, old)


def test_reject_unresolved_or_empty_or_ambiguous_masks():
    q, ref, old = tables()
    with pytest.raises(ValueError, match="invalid"):
        donor.masks([[]], ref["source"], old, np.ones(4, bool))
    with pytest.raises(ValueError, match="empty"):
        donor.masks([["a", "b", "c"]], ref["source"], old, np.ones(4, bool))
    with pytest.raises(ValueError, match="ambiguous"):
        donor.masks(q["source"], ref["source"], np.vstack([old, old[0]]), np.ones(4, bool))
