"""Adversarial fixtures for independent measured-bridge controls."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery.bridge_checks import (
    UNITS,
    exact_sign,
    first_rank,
    merged_groups,
    paired,
    rr_sign,
    structural_distance,
)
from scripts.discovery.bridge_checks_grade import protected, read_bound
from scripts.discovery.bridge_checks_issue import PHYSICAL, Y, anonymous, peak_overlap, shuffle_visible


def scans(**overrides):
    fields = dict(
        molecule_id=["hidden", "hidden", "other"],
        spectrum_id=["one", "two", "three"],
        source=["secret"] * 3,
        precursor_mz=[100.0] * 3,
        adduct=["[M+H]+"] * 3,
        ms2_mzs=[[12.0, 13, 14, 15, 17, 20, 30, 32, 39, 41, 98.5, 100]] * 3,
        ms2_normalized_intensities=[[1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 41, 100]] * 3,
    )
    return pl.DataFrame({**fields, **overrides})


def test_no_identifiers_or_source_survive():
    raw = scans()
    altered = scans(molecule_id=["a", "a", "b"], spectrum_id=["b", "c", "d"], source=["a"] * 3)
    out = anonymous(raw)
    assert set(out.columns) == {"molecule_id", *PHYSICAL}
    assert out["molecule_id"].to_list() == [1, 0, 0]
    assert out.equals(anonymous(altered))


def test_shuffle_keeps_zeros_exclusions_norm_and_eligible_multiset():
    raw = scans()
    out = shuffle_visible(raw)
    assert out.drop(Y).equals(raw.drop(Y))
    assert not out[Y].equals(raw[Y])
    visible = np.arange(1, 9)
    for left, right in zip(raw[Y], out[Y], strict=True):
        a, b = left.to_numpy(), right.to_numpy()
        assert np.array_equal(np.sort(a[visible]), np.sort(b[visible]))
        assert np.array_equal(np.delete(a, visible), np.delete(b, visible))


def test_overlap_ignores_precursor_and_checks_both_coordinates():
    raw = scans()
    duplicate = raw.head(1).with_columns(pl.lit(400.0).alias("precursor_mz"))
    cropped = duplicate.select(pl.col("ms2_mzs", Y).list.slice(2, 8))
    assert peak_overlap(raw, duplicate)["identical_scans"] == 3
    assert peak_overlap(raw, cropped) == {"identical_scans": 0, "shared_runs": 3, "width": 8}
    assert peak_overlap(raw, cropped.with_columns((pl.col(Y) + 1).alias(Y)))["shared_runs"] == 0
    assert peak_overlap(raw, cropped.select(pl.all().list.head(7)))["shared_runs"] == 0


def test_route_zero_is_valid_empty_survives_and_match_is_owner_specific():
    routes = np.full((4, 25), -1, np.int64)
    routes[0, :3] = 1, 0, 2
    routes[1, 0] = 1
    routes[3] = np.arange(25)
    winners = [{0, 2}, {2}, {1}, {24}]
    assert first_rank(routes, winners).tolist() == [2, 0, 0, 25]
    routes[0, 1] = -1
    with pytest.raises(ValueError, match="gapped"):
        first_rank(routes, winners)
    routes[0, 1] = 1
    with pytest.raises(ValueError, match="duplicate"):
        first_rank(routes, winners)


def test_family_join_is_transitive_and_disjoint_from_token_namespace():
    groups = merged_groups([2, 2, 4, 5, 6], [[], ["x"], ["x", 2], [2], [4]])
    assert groups.tolist() == [0, 0, 0, 0, 4]


def test_integer_signs_match_all_allocations_including_ties():
    from itertools import product

    contrast = np.array([1, -1, 2, 0, 3])
    weights = np.array(list(product((-1, 1), repeat=len(contrast))))
    expected = np.mean(np.abs(weights @ contrast) >= abs(contrast.sum()))
    assert exact_sign(contrast) == expected
    assert rr_sign(contrast) == (expected, True)
    assert exact_sign(np.zeros(25, int)) == rr_sign(np.zeros(25, int))[0] == 1.0
    estimate, exact = rr_sign(np.ones(18, np.int64))
    assert not exact and 1 / 131072 <= estimate < 0.001
    assert UNITS[3] + UNITS[6] == UNITS[2]


def test_family_sign_flip_keeps_discordant_owners_together():
    left = np.array([1, 1, 1, 0, 0, 2])
    right = np.array([0, 0, 0, 1, 0, 3])
    out = paired(left, right, np.array([0, 0, 0, 1, 2, 3]))
    assert out["query_only"] == 3 and out["placebo_only"] == out["both_hit"] == 1
    assert out["hit"]["delta"] == pytest.approx(2 / 6)
    assert out["hit"]["p"] == 1.0
    assert out["hit"]["equal_group"] == 0
    assert out["hit"]["drop_one"] == pytest.approx([-1 / 3, 3 / 5])
    assert out["rr"]["delta"] == pytest.approx((2 + 1 / 6) / 6)
    assert paired(left, right, np.zeros(6, int))["rr"]["drop_one"] is None


def test_integer_fingerprint_boundary_blocks_exact_tie():
    a = np.array([[(1 << 20) - 1]], np.uint64)
    b = np.array([[(1 << 13) - 1]], np.uint64)
    with pytest.raises(ValueError, match="near neighbour"):
        structural_distance(a, b)
    assert structural_distance(a, b - 1).item() == pytest.approx(0.6)


@pytest.mark.parametrize(
    "key", ["family_id", "skeleton", "owner_id", "truth_key", "opaque", "closure", "scan_ids", "scaffold"]
)
def test_cross_role_collision_fails_before_any_chemistry_lookup(key):
    def row(token):
        fields = {
            name: [token] for name in ("family_id", "skeleton", "owner_id", "truth_key", "opaque", "scaffold")
        }
        return pl.DataFrame({**fields, "closure": [[token]], "scan_ids": [[token]]})

    panel = row("held")
    fit = row("train").with_columns(panel[key])
    with pytest.raises(ValueError, match="cross-role|shared scaffold"):
        protected(panel, fit)


def test_receipt_mismatch_fails_before_reading_payload(tmp_path):
    path = tmp_path / "evidence"
    path.write_bytes(b"invalid JSON")
    with pytest.raises(ValueError, match="unbound input"):
        read_bound(path, "0" * 64)
