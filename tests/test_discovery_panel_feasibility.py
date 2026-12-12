"""Small independent fixtures only. No registered panel, model or chemistry store reads."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery import panel_feasibility as plan
from scripts.discovery import panel_feasibility_ancestry as ancestry


def fixture():
    return pl.DataFrame(
        {
            "mol_id": [0, 0, 1, 2, 3, 3, 4],
            "scan": [0, 1, 2, 3, 4, 5, 6],
            "family": [30, 30, 30, 31, 32, 32, 33],
            "copy_root": [80, 81, 81, 82, 83, 84, 85],
            "missing": [False, False, True, True, False, False, True],
            "supported": [True, False, True, False, True, True, False],
            "positive_energy": [True, False, True, False, True, True, False],
            "domain": ["qtof"] * 7,
        }
    )


def test_cross_links_match_brute_force_boundary_parity_collisions_and_duplicates():
    rng = np.random.default_rng(11)
    left = (rng.random((17, 2048)) < 0.025).astype(np.uint8)
    right = (rng.random((13, 2048)) < 0.025).astype(np.uint8)
    left[:3] = 0
    right[:2] = 0
    left[0, :13] = 1
    left[1, 256:269] = 1
    left[2, :12] = 1
    right[0, :20] = 1
    right[1] = left[3]
    left[4] = left[3]
    direct = (left[:, None] & right).sum(2) / (left[:, None] | right).sum(2)
    packed = [np.packbits(x, axis=1).view(np.uint64) for x in (left, right)]
    linked = ancestry.morgan_links(*packed)
    assert linked[:5].tolist() == [True, False, False, True, True]
    np.testing.assert_array_equal(linked, (direct >= 0.65).any(1))
    packed[1][0] = 0
    with pytest.raises(ValueError, match="empty"):
        ancestry.morgan_links(*packed)


def test_secondary_recording_is_checked_and_quarantine_closes_whole_family():
    frame = fixture()
    selected = frame[[0, 3]]
    expected = frame[[4, 5, 6]]
    held, excluded = plan.partition(frame, selected, expected)
    assert held["scan"].to_list() == [0, 1, 3]
    assert excluded["scan"].to_list() == [2]
    for bad in (frame[[1, 4, 5, 6]], frame[[2, 4, 5, 6]]):
        with pytest.raises(ValueError, match="leaks"):
            plan.partition(frame, selected, bad)
    with pytest.raises(ValueError, match="incomplete"):
        plan.partition(frame, selected, expected.head(2))
    with pytest.raises(ValueError, match="roster"):
        plan.partition(frame, selected, expected.with_columns(scan=pl.col("scan") + 100))
    with pytest.raises(ValueError, match="duplicates"):
        plan.partition(frame, frame[[0, 2]], expected)


def test_ownership_changes_rejected_on_nonrepresentative_recording():
    frame = fixture()
    assert len(ancestry.confirm_mapping(frame, frame.reverse())) == len(frame)
    wrong = frame.with_columns(mol_id=pl.when(pl.col("scan") == 1).then(4).otherwise("mol_id"))
    with pytest.raises(ValueError, match="changed owner"):
        ancestry.confirm_mapping(frame, wrong)


def test_metadata_support_excludes_conditions_seen_only_in_internal_validation():
    meta = pl.DataFrame(
        {
            "mol_id": np.arange(8),
            "scan": np.arange(8),
            "domain": ["A", "B", "A", "A", "A", "A", "B", "A"],
            "adduct": ["H", "H", "H", "H", "H", "Na", "H", "H"],
            "high_res": [True, True, True, False, True, True, True, True],
            "adduct_id": [0, 0, 0, 0, -1, 1, 0, 0],
        }
    )
    prior = meta[:2].select("mol_id", "scan").with_columns(fold=pl.Series([1, 0]))
    energy = np.array([[1, np.nan]] * len(meta))
    energy[2] = [0, np.inf]
    result = ancestry.support_flags(meta, prior, energy)
    assert result["supported"].to_list() == [True, False, False, False, False, False, False, True]
    with pytest.raises(ValueError, match="unaligned"):
        ancestry.support_flags(meta, prior, energy[:-1])


def test_natural_and_masked_prospective_allocations_keep_all_acquisitions(monkeypatch):
    frame = fixture()
    monkeypatch.setattr(plan.panel.Slots, "minimum", lambda *args: (1, 1))
    eligible = np.array([True, True, False, True, True, True, False])
    outside = {"train": pl.Series([0, 0, 2, 3])}
    natural = plan.allocate(frame, eligible, True, outside)
    mask = plan.allocate(frame, eligible, False, outside)
    assert natural["held"]["scans"] == 3
    assert natural["historical_support"]["absent_any"] == 0
    assert mask["held"]["scans"] == 4
    assert mask["excluded_outside_scans"] == {"train": 3}
    assert natural["stratum_sha256"] != mask["stratum_sha256"]
    reverse = plan.allocate(frame.reverse(), eligible[::-1], False, outside)
    assert reverse == mask
    assert sum(mask[k]["scans"] for k in ("held", "fit", "quarantine")) == len(frame)


def test_infeasible_and_locked_design_never_authorize_scoring():
    actual = plan.allocate(fixture(), np.ones(7, bool), True, {})
    assert not actual["feasible"] and "held" not in actual
    assert not plan.PROTOCOL["allow_evaluation"] and not plan.PROTOCOL["allow_promotion"]
    lock = plan.signature(plan.PROTOCOL)
    assert plan.signature(dict(reversed(list(plan.PROTOCOL.items()))), lock) == lock
    with pytest.raises(ValueError, match="changed"):
        plan.signature(dict(plan.PROTOCOL, allow_evaluation=True), lock)


def test_support_sensitivity_keeps_unsuitable_rows_of_admitted_owners(monkeypatch):
    frame = fixture().with_columns(supported=(pl.col("scan") == 0) | (pl.col("scan") == 3))
    monkeypatch.setattr(plan.panel.Slots, "minimum", lambda *args: (1, 1))
    result = plan.allocate(frame, frame["supported"].to_numpy(), True, {})
    support = result["historical_support"]
    assert result["held"]["scans"] == 3 and support["scans"] == 2
    assert support["owners_any"] == 2 and support["owners_all"] == 1
    assert support["supported_mass"] == [1.0, 1.0]
    assert support["equal_supported_effect_if_zero_elsewhere"] == [plan.EFFECT, plan.EFFECT]
