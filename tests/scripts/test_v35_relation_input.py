"""Tiny controlled losses of distinguishability, with no fitted models or labels."""

import numpy as np
import pytest

from scripts.v35 import relation_input as audit


def fixture(width=2, peaks=(1,)):
    n = len(peaks) * width
    rows = np.arange(width) + 94
    sid = np.repeat(np.arange(len(peaks)), width)
    start = np.arange(len(peaks) + 1) * width
    ordinal = np.arange(width)[::-1]
    axes = dict(
        start=np.array([0]),
        owner=np.zeros(width, np.int64),
        mol_rows=rows[ordinal],
        scan_owner=np.zeros(len(peaks), np.int64),
        scan_ids=sid,
        rows=np.tile(rows, len(peaks)),
        slot_off=np.arange(width + 1) * len(peaks),
        slot_instance=(ordinal[:, None] + start[:-1]).ravel(),
    )
    off = np.r_[0, np.repeat(peaks, width).cumsum()]
    g = np.zeros((n, 4), np.float32)
    x = np.zeros((off[-1], 16), np.float32)
    x[:, [0, 4, 5, 7]] = [1, 0.125, np.log(0.125), 0.2]
    return {"start": start, "ion_off": off, "obs": x, "global": g}, axes


def read(data, axes):
    return audit.audit(data, audit.validate(data["start"], **axes))


def test_identity_preserves_signed_zero_and_every_equal_rival():
    x = np.array([[1.0, 0.0], [1.0, -0.0], [0.0, 1.0]], np.float32)
    assert audit.equal(x).tolist() == [3, 3, 4]
    assert audit.equal(x[:, :0]).tolist() == [7, 7, 7]
    assert audit.equal(np.ones((42, 2), np.float32)).tolist() == [(1 << 42) - 1] * 42
    with pytest.raises(ValueError):
        audit.equal(np.zeros((43, 0), np.float32))


@pytest.mark.parametrize("tolerance", [0.0, 1e-6, 1e-3, 0.125])
def test_sweep_recovers_overlapping_nontransitive_intervals(tolerance):
    # Includes negatives, exact boundary values, chains and sparse matches on a later channel.
    x = np.arange(42, dtype=np.float32)[:, None] * np.array([[0.00025, 0.0005]], np.float32)
    x -= 0.002
    x[0:3, 0] = 0
    x[3] = x[0]
    x[4] = x[0] + 0.125
    exact = audit.equal(x)
    got = audit.windows(np.ascontiguousarray(x.T), exact, tolerance)
    want = []
    for a in x.astype(np.float64):
        near = (abs(x.astype(np.float64) - a) <= tolerance).all(-1)
        want.append((np.int64(1) << np.where(near)[0]).sum())
    assert got.tolist() == want


def test_equal_ordered_measurements_must_survive_every_acquisition():
    data, axes = fixture(3, (1, 0, 2))
    # The middle global-only scan disambiguates the last graph.
    data["global"][5, 3] = -0.5
    result = read(data, axes)
    assert result["per_acquisition"]["stages"]["active"]["pairs"] == 7
    all_scans = result["all_acquisitions"]
    assert all_scans["active_ties_broken_by_another"]["pairs"] == 2
    assert all_scans["stages"]["raw"]["pairs"] == 1
    assert all_scans["stages"]["active"]["slots"] == 2
    assert all_scans["stages"]["active"]["classes"] == 2
    assert all_scans["stages"]["active"]["slot_resolution"] == 2 / 3
    assert all_scans["active_both_matched"]["pairs"] == 1
    assert result["observations"]["empty_scans"] == 1


def test_second_scan_different_rival_tie_requires_intersection_by_slot():
    data, axes = fixture(3, (0, 0))
    data["global"][0, 3] = -0.125
    data["global"][5, 3] = -0.125
    result = read(data, axes)["all_acquisitions"]
    assert result["active_on_any_scan"]["pairs"] == 2
    assert result["stages"]["active"]["pairs"] == 0
    assert result["groups_without_positive_ions"] == 1


@pytest.mark.parametrize("stage", ["weight_rounding_only", "normalized_only", "masked_only"])
def test_precise_first_loss_stages(stage):
    data, axes = fixture()
    x = data["obs"]
    if stage == "weight_rounding_only":
        x[1, 7] = np.nextafter(x[1, 7], np.float32(1))
    if stage == "normalized_only":
        x[:, 9] = [11, 12]  # both normalized residuals saturate at 10/3
    if stage == "masked_only":
        x[:, 7] = 0
        x[:, 2] = [1, 2]
    report = read(data, axes)
    out = report["all_acquisitions"]
    assert out["stages"]["raw"]["pairs"] == 0
    assert out["stages"]["active"]["pairs"] == 1
    for key in ("weight_rounding_only", "normalized_only", "masked_only"):
        assert out[key]["pairs"] == int(stage == key)
    assert report["observations"]["distinct_zero"] == int(stage == "masked_only")
    assert report["observations"]["expanded_zero"] == 2 * int(stage == "masked_only")


def test_ion_order_is_part_of_the_input():
    data, axes = fixture(peaks=(2,))
    data["obs"][:, 2] = [0.5, 0.6, 0.6, 0.5]
    out = read(data, axes)["all_acquisitions"]
    assert out["stages"]["match"]["pairs"] == 1
    assert out["stages"]["active"]["pairs"] == 0
    assert out["near_milli_not_exact"]["pairs"] == 0


def test_close_values_are_not_equivalence_classes():
    data, axes = fixture(3, (0,))
    data["global"][:, 0] = [0, 5e-7, 3e-4]
    out = read(data, axes)["all_acquisitions"]
    assert out["near_micro_not_exact"]["pairs"] == 1
    assert out["near_milli_not_exact"]["pairs"] == 3
    assert out["stages"]["active"]["classes"] == 3
    assert "classes" not in out["stages"]["within_milli"]


@pytest.mark.parametrize("field", ["mol_rows", "slot_off", "rows", "scan_ids", "slot_instance"])
def test_shuffled_acquisition_or_slot_assignment_rejected(field):
    data, axes = fixture(peaks=(0, 1, 2))
    axes[field] = axes[field][::-1]
    with pytest.raises(ValueError):
        audit.validate(data["start"], **axes)


def test_unaligned_position_rejected():
    data, axes = fixture()
    data["obs"][1, 7] = 0.4
    with pytest.raises(ValueError, match="candidate-specific"):
        read(data, axes)


def test_low_precision_only_collapse_and_skip_resolution():
    from scripts.v35 import relation_input_precision as precision

    data, axes = fixture(2, (0,))
    data["global"][:, 0] = [-0.25, -0.2501]
    assignment = audit.validate(data["start"], **axes)
    masks, support = precision.assignment_masks(data, assignment)
    report = precision.components(masks, support, data["start"])
    assert report["bf16_extra"]["pairs"] == 1
    assert report["bf16_extra_neither_matched"]["pairs"] == 1
    assert report["bf16_extra_surviving_skip"]["pairs"] == 0
    assert report["clip_or_support"]["pairs"] == 0
    assert report["fp32_only"]["pairs"] == 0
    assert precision.multiplicities(masks["active"], assignment.start) == {1: 2}
    assert precision.multiplicities(masks["bf16"], assignment.start) == {2: 1}


def test_clipping_attribution_tracks_channel_without_inventing_fp32_loss():
    from scripts.v35 import relation_input_precision as precision

    data, axes = fixture(2, (0, 2))
    data["obs"][:, 9] = [11, 12, 12, 12]
    assignment = audit.validate(data["start"], **axes)
    masks, _ = precision.assignment_masks(data, assignment)
    merged = audit.reduce_masks(masks, assignment)
    channels = precision.attribution(data, assignment, merged)
    assert list(channels.values()) == [{"pairs": 1, "max_span": 1.0}]
    assert list(channels) == ["obs." + precision.OBS[9]]
    assert np.array_equal(merged["clipped"], merged["normal"])
    assert not np.array_equal(merged["shared"], merged["normal"])
