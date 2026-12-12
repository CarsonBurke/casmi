import numpy as np
import polars as pl

from scripts.discovery import prospective_history_contact as history


def test_identity_through_metric_and_raw_alias_is_global(monkeypatch):
    monkeypatch.setattr(history, "N", 2)
    table = pl.DataFrame(
        dict(mol_id=np.arange(3), key=[x * 14 for x in "abc"], train_ik14s=[["x" * 14], [], ["d" * 14]])
    )
    q = pl.DataFrame(dict(truth_key=["e" * 14], key=["y" * 14], truth_ik14=["d" * 14]))
    canonical = np.array([b"a" * 14, b"b" * 14, b"x" * 14])
    result = history.public_aliases(q, table, canonical)
    assert result.tolist() == [0, 1, 0]


def test_empty_core_or_unrecognized_heavy_skeleton_cannot_establish_contact():
    values = np.array([0, 1, 0, 2, 1])
    fit = np.array([True, True, False, False, False])
    assert history.direct_membership(values, fit, values > 0).tolist() == [False, True, False, False, True]


def test_read_guard_requires_exact_order_and_nested_scope():
    import pytest

    from scripts.discovery import prospective_history_masks as reader

    ids = np.array(["first", "second"])
    rows = {k: np.zeros(2, bool) for k in reader.FIELDS}
    rows["ids"] = ids
    rows["fit_family_clear"][:] = True
    assert reader.validate(ids, rows)["fit_family_clear"].all()
    with pytest.raises(ValueError, match="roster"):
        reader.validate(ids[::-1], rows)
    rows["fit_alias"][1] = True
    with pytest.raises(ValueError, match="inconsistent"):
        reader.validate(ids, rows)
