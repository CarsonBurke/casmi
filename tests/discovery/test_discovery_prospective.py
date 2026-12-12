import numpy as np
import pytest

from scripts.discovery import prospective_export as export
from scripts.discovery import prospective_families as families


def sample():
    return (
        np.arange(7),
        np.array([0, 1, 0, 1, 1, 1, 0]),
        np.array([1, 2, 1, 3, 3, 4, 5]),
        np.array([0, 3, 3, 4, 4, 5]),
    )


def test_preserve_every_acquisition_one_owner_per_family():
    ids, origin, owner, family = sample()
    ix, chosen, g = export.choose(ids, origin, owner, family, (None, 1))
    assert len(ix) == len(np.unique(family[owner[ix]])) == 3
    assert set(origin[ix]) == {0, 1}
    assert 2 not in owner[ix]
    for i, first in enumerate(ix):
        mask = (owner == owner[first]) & (origin == origin[first])
        np.testing.assert_array_equal(chosen[g == i], np.flatnonzero(mask))


def test_family_collisions_and_unknowns_fail_closed():
    ids, origin, owner, family = sample()
    with pytest.raises(ValueError):
        export.choose(ids, origin, owner, family, (None, 2))
    family[1] = -1
    with pytest.raises(ValueError):
        export.choose(ids, origin, owner, family, (None, 1))


def test_transitive_links_through_noneligible_rows():
    rows = np.arange(5)
    groups = families.closure(
        5, [families.links(rows, np.array([1, 1, 0, 2, 3])), families.links(rows, np.array([5, 4, 4, 3, 8]))]
    )
    blocked = families.touches(groups, rows == 0)
    assert blocked.tolist() == [True, True, True, False, False]


def test_opaque_ids_domain_separated():
    ids, _, _, _ = sample()
    assert set(export.opaque(b"owner", ids, b"a")).isdisjoint(export.opaque(b"scan", ids, b"a"))


def test_judge_axis_detects_order_and_scope_errors():
    import polars as pl

    from scripts.discovery import prospective_judge as judge

    raw = pl.DataFrame({"molecule_id": ["x", "x", "y"], "spectrum_id": ["1", "2", "3"]})
    scans = pl.DataFrame({"group": [0, 0, 1], "row": [0, 2, 9], "spectrum_id": raw["spectrum_id"]})
    owners = pl.DataFrame(
        {
            "mol_id": [1, 0],
            "molecule_id": ["x", "y"],
            "n_scans": [2, 1],
            "metric_key": ["k", "l"],
            "family": [1, 2],
        }
    )
    judge.validate_axis(["x", "y"], raw, scans, owners)
    for ids in (["x"], ["y", "x"], ["x", "y", "z"], ["x", "x"]):
        with pytest.raises(ValueError, match="query roster"):
            judge.validate_axis(ids, raw, scans, owners)
    for changed in (scans.reverse(), scans.head(2), scans.with_columns(row=pl.lit(0))):
        with pytest.raises(ValueError, match="scan assignment"):
            judge.validate_axis(["x", "y"], raw, changed, owners)


def test_bound_rejects_stale_acquisition(tmp_path):
    from scripts.discovery import prospective_custody as custody

    path = tmp_path / "ids"
    path.write_bytes(b"abc")
    before = custody.sha(path)
    assert custody.bound(path, before) == b"abc"
    path.write_bytes(b"bac")
    with pytest.raises(ValueError):
        custody.bound(path, before)


def test_post_draw_contact_axis_and_history():
    from scripts.discovery import prospective_masks

    doc = {
        "owners": ["q", "r", "s", "t"],
        "fit": [False, True, False, False],
        "development": [False, True, True, False],
        "historical_v13_family": [False, False, True, True],
    }
    result = prospective_masks._masks(doc["owners"], doc)
    assert result["train_clear"].tolist() == [True, False, False, True]
    assert result["train_and_v13_clear"].tolist() == [True, False, False, False]
    with pytest.raises(ValueError, match="order"):
        prospective_masks._masks(doc["owners"][::-1], doc)
    with pytest.raises(ValueError, match="axis"):
        prospective_masks._masks(doc["owners"], {**doc, "fit": [1, 0, 0, 1]})
