"""Adversarial, synthetic TRAIN components and directional candidate contacts."""

import numpy as np
import polars as pl
import pytest

from casmi.oof_folds import oof_fold_for_skel_or_ik14
from scripts.v35 import retrieved_split as split


def relay():
    skeletons = (s for s in range(1, 1000) if oof_fold_for_skel_or_ik14("A" * 14, s, 4) == 1)
    rows = []
    for i in range(13):
        key = chr(65 + i) * 14
        rows.append(
            dict(
                query_id=f"q{i}",
                owner_id=100 + i,
                fold_id=1,
                family_id=f"skel:{next(skeletons)}",
                component=f"{5 * i + 1:016x}",
                truth_formula=f"C{i + 2}H4",
                truth_key=key,
                aliases=[key],
                scan_ids=[1000 + i],
                foreign_owner_ids=[],
            )
        )

    # No common identifier spans this component. Each link is necessary.
    rows[1]["owner_id"] = rows[0]["owner_id"]
    rows[1]["aliases"].append("Z" * 14)
    rows[2]["aliases"].append("Z" * 14)
    rows[3]["family_id"] = rows[2]["family_id"]
    rows[4]["component"] = rows[3]["component"]
    rows[5]["truth_formula"] = rows[4]["truth_formula"]
    rows[6]["scan_ids"].append(rows[5]["scan_ids"][0])

    # q7 and q8 are two views with different outgoing candidate contacts.
    # q9 shares their fold through a component link but is a different owner.
    rows[8]["owner_id"] = rows[7]["owner_id"]
    rows[9]["component"] = rows[8]["component"]
    rows[7]["foreign_owner_ids"] = [rows[6]["owner_id"]]
    rows[8]["foreign_owner_ids"] = [rows[10]["owner_id"]]
    rows[11]["foreign_owner_ids"] = [rows[7]["owner_id"]]
    # Scan IDs cannot link a different owner's numeric ID across namespaces.
    rows[12]["scan_ids"] = [rows[0]["owner_id"]]
    return pl.DataFrame(rows)


def test_transitive_relay_and_negative_contacts_use_different_graphs():
    questions = relay()
    component, folds = split.family_split(questions)
    np.testing.assert_array_equal(component, [0] * 7 + [1] * 3 + [2, 3, 4])
    assert len(set(folds)) == 5
    for group in range(5):
        assert len(set(folds[component == group])) == 1
    # Removing the directed links must not change the held units.
    untouched = questions.with_columns(pl.lit([], dtype=pl.List(pl.Int64)).alias("foreign_owner_ids"))
    np.testing.assert_array_equal(split.family_folds(untouched), folds)
    np.testing.assert_array_equal(split.train_masks(untouched, folds), np.arange(5)[:, None] != folds)


@pytest.mark.parametrize("order", [list(range(13)), [8, 4, 10, 6, 11, 0, 3, 12, 2, 7, 1, 9, 5]])
def test_both_views_purged_for_either_contact_without_reciprocal_or_recursive_purge(order):
    # The second ordering changes which duplicate view occurs last. A mask
    # built by overwriting owner entries would lose one of the two contacts.
    questions = relay()[order]
    folds = split.family_folds(questions)
    fit = split.train_masks(questions, folds)
    outside = np.arange(13)
    for held, excluded in [
        (0, [0, 1, 2, 3, 4, 5, 6, 7, 8]),
        (9, [7, 8, 9, 11]),
        (10, [7, 8, 10]),
        (11, [11]),
        (12, [12]),
    ]:
        fold = folds[order.index(held)]
        expected = ~np.isin(outside[order], excluded)
        np.testing.assert_array_equal(fit[fold], expected)
