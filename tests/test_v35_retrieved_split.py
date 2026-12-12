"""Only synthetic, preprojected TRAIN custody rows enter these split tests."""

import hashlib

import numpy as np
import polars as pl
import pytest

from scripts.v35 import retrieved_split as split


def rows(n=15):
    out = []
    for i in range(1, 1000):
        if int.from_bytes(hashlib.sha256(i.to_bytes(8, "little")).digest()[:8], "little") % 4 != 1:
            continue
        j = len(out)
        key = chr(65 + j) * 14
        out.append(
            dict(
                query_id=f"pt:{j}",
                owner_id=j,
                family_id=f"skel:{i}",
                fold_id=1,
                component=f"{5 * j + 1:016x}",
                truth_formula=f"C{j + 1}H{2 * j + 4}",
                truth_key=key,
                aliases=[key],
                scan_ids=[j + 1],
                foreign_owner_ids=[],
            )
        )
        if len(out) == n:
            return out
    raise AssertionError("incomplete fixture")


@pytest.mark.parametrize(
    "field", ["owner_id", "family_id", "component", "truth_formula", "scan_ids", "aliases"]
)
def test_each_equivalence_key_closes_components_without_confusing_namespaces(field):
    rr = rows()
    if field == "aliases":
        rr[0][field].append(rr[1]["truth_key"])
    else:
        rr[0][field] = rr[1][field]
    q = pl.DataFrame(rr)
    components, folds = split.family_split(q)
    assert components[0] == components[1] and folds[0] == folds[1]
    assert len(np.unique(components)) == len(rr) - 1
    np.testing.assert_array_equal(np.bincount(folds), [3] * 5)
    assert components.dtype == folds.dtype == np.int64
    assert not components.flags.writeable and not folds.flags.writeable


def test_split_ignores_hits_and_ranks_and_is_invariant_to_row_order():
    rr = rows()
    rr[0]["aliases"].append("Z" * 14)
    rr[6]["aliases"].append("Z" * 14)
    rr[7]["family_id"] = rr[6]["family_id"]
    q = pl.DataFrame(rr).with_columns(target=pl.lit(-1), rank=pl.lit(None))
    c, f = split.family_split(q)
    assert c[0] == c[6] == c[7] and len(np.unique(c)) == 13
    for row in rr:
        row["aliases"].reverse()
    shuffled = pl.DataFrame(rr[::-1]).with_columns(target=pl.lit(1), rank=pl.lit(1))
    np.testing.assert_array_equal(split.family_components(shuffled), c[::-1])
    np.testing.assert_array_equal(split.family_folds(shuffled), f[::-1])
    masks = split.train_masks(shuffled, f[::-1])
    np.testing.assert_array_equal(masks, np.arange(5)[:, None] != f[::-1])
    assert masks.dtype == bool and not masks.flags.writeable


@pytest.mark.parametrize(
    "field,bad",
    [
        ("query_id", "pt:1"),
        ("owner_id", -1),
        ("fold_id", 0),
        ("family_id", "skel:0"),
        ("family_id", "skel:18446744073709551616"),
        ("family_id", "ik14:AAAAAAAAAAAAAA"),
        ("component", "0000000000000005"),
        ("component", "unresolved"),
        ("truth_formula", ""),
        ("truth_key", "B" * 14),
        ("aliases", []),
        ("aliases", ["A" * 14, None]),
        ("aliases", ["A" * 14, "malformed"]),
        ("scan_ids", []),
        ("scan_ids", [-1]),
    ],
)
def test_missing_unknown_or_held_identity_is_never_an_independent_group(field, bad):
    rr = rows()
    rr[0][field] = bad
    with pytest.raises(ValueError):
        split.family_split(pl.DataFrame(rr))


def test_recomputes_skeleton_fold_and_requires_resolved_fit_component():
    rr = rows()
    bad = next(
        i
        for i in range(1, 50)
        if int.from_bytes(hashlib.sha256(i.to_bytes(8, "little")).digest()[:8], "little") % 4 != 1
    )
    rr[0]["family_id"] = f"skel:{bad}"
    with pytest.raises(ValueError, match="skeleton fold"):
        split.family_split(pl.DataFrame(rr))
    with pytest.raises(ValueError, match="custody"):
        split.family_split(pl.DataFrame(rows()).drop("component"))
    with pytest.raises(ValueError, match="only 4 training components"):
        split.family_split(pl.DataFrame(rows(4)))


def test_foreign_contacts_require_certification_and_alignment():
    rr = rows()
    q = pl.DataFrame(rr)
    f = split.family_folds(q)
    with pytest.raises(ValueError, match="missing negative"):
        split.train_masks(q.drop("foreign_owner_ids"), f)
    with pytest.raises(ValueError, match="split mismatch"):
        split.train_masks(q, (f + 1) % 5)
    with pytest.raises(ValueError, match="invalid internal"):
        split.train_masks(q, f[:-1])
    for bad in (None, [None], [0], [100]):
        rr[0]["foreign_owner_ids"] = bad
        with pytest.raises(ValueError, match="uncertified|unresolved"):
            split.train_masks(pl.DataFrame(rr), f)


def test_negative_embargo_fails_if_it_would_train_on_no_owners():
    rr = rows()
    f = split.family_folds(pl.DataFrame(rr))
    for row in rr[1:]:
        row["foreign_owner_ids"] = [0]
    with pytest.raises(ValueError, match="no eligible owners"):
        split.train_masks(pl.DataFrame(rr), f)
