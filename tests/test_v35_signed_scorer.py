"""Source and numerical integrity of V35 between fitted state and score consumers."""

import numpy as np
import pytest
import torch

from casmi.v35.choice import ARMS, PeakCompetition
from scripts.v35 import features, issue, lineage, slates, train


def tape():
    x, g, _, _ = lineage.probe_inputs()
    widths = [3, 2, 3, 4]
    lengths = [4, 0, 4, 6]
    return dict(
        start=np.r_[0, np.cumsum(widths)],
        ion_off=np.r_[0, np.repeat(lengths, widths).cumsum()],
        obs=np.concatenate(
            [
                x[i, :k, :p].reshape(-1, 16).numpy()
                for i, (k, p) in enumerate(zip(widths, lengths, strict=True))
            ]
        ),
        **{"global": np.concatenate([g[i, :k].numpy() for i, k in enumerate(widths)])},
    )


def nets():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(53)
        return {a: PeakCompetition(a, width=4).double().eval() for a in ARMS}


def test_direct_issuer_same_as_independent_width_buckets_before_and_after_aggregation():
    data = tape()
    models = nets()
    expected = issue.score(models, data, "cpu")
    a, b, _, report = lineage.replay(data, models)
    assert report["empty_scans"] == 1 and lineage.passed(report["permutation"])
    assert lineage.passed(lineage.menu(expected, a, data["start"]))
    assert lineage.passed(lineage.menu(expected, b, data["start"]))
    off = np.array([0, 2, 4, 6, 7, 8, 9, 10, 11, 12])
    slots = np.array([0, 5, 1, 6, 2, 7, 3, 4, 8, 9, 10, 11])
    got = lineage.reduce_slots(a, off, slots)
    delivered = slates.means(expected, off, slots)
    assert lineage.passed(lineage.menu(delivered, got, np.array([0, 3, 5, 9])))
    with pytest.raises(ValueError, match="map"):
        lineage.reduce_slots(a, off, np.zeros_like(slots))


@pytest.mark.parametrize(
    "cause", ["nan", "missing", "weight", "repeated_global", "schema", "invalid_targets"]
)
def test_validate_before_clipping(cause):
    data = tape()
    if cause == "nan":
        data["obs"][0, 4] = np.nan
    elif cause == "missing":
        data["obs"][0, 6] = 1.0
    elif cause == "weight":
        data["obs"][0, 7] += 0.005
    elif cause == "repeated_global":
        data["obs"][0, 14:] += 2.0
    elif cause == "schema":
        data["route"] = np.arange(len(data["global"]))
    elif cause == "invalid_targets":
        data["target"] = np.zeros(4, dtype=np.int64)
    with pytest.raises(ValueError):
        lineage.physical(data)


def test_signed_order_and_score_are_two_independent_requirements():
    x = np.array([1.0, 1.0, 1.0 + 1e-13, -3.0, 2.0])
    reference = dict.fromkeys(ARMS, x)
    axis = np.array([0, 3, 5])
    for y in [x + 10, -x, x[[0, 2, 1, 3, 4]], np.round(x), np.nextafter(x, 2.0)]:
        result = lineage.menu(reference, dict(reference, full=y), axis)
        expected = np.array_equal(y, np.nextafter(x, 2.0))
        assert lineage.passed(result) == expected
    result = lineage.menu(reference, dict(reference, context=x + 0.002), axis)
    assert result["context"]["changed_groups"] == 0
    assert not lineage.passed(result)
    with pytest.raises(ValueError, match="arm order"):
        lineage.menu(reference, dict(reversed(reference.items())), axis)


def test_coverage_and_singletons_cannot_silently_pass():
    x = np.arange(4, dtype=float)
    for bad in ([0, 3], [1, 2, 4], [0, 1, 1, 4]):
        with pytest.raises(ValueError, match="score axis"):
            lineage.compare(x, x, np.array(bad))
    x[-1] = np.nan
    with pytest.raises(ValueError, match="score vector"):
        lineage.compare(x, x, np.array([0, 3, 4]))


def test_ion_permutation_preserves_exact_order():
    data = tape()
    models = nets()
    original = issue.score(models, data, "cpu")
    for a, b in zip(data["ion_off"][:-1], data["ion_off"][1:], strict=True):
        data["obs"][a:b] = data["obs"][a:b][::-1].copy()
    assert lineage.passed(lineage.menu(original, issue.score(models, data, "cpu"), data["start"]))


def test_one_ulp_measurement_copy_can_still_change_residual_order():
    """The shared observed-weight column does not itself make the likelihood residual shared."""
    data = tape()
    data["start"] = np.array([0, 2])
    data["ion_off"] = np.array([0, 1, 2])
    data["global"] = np.repeat(data["global"][:1], 2, axis=0)
    x = data["obs"] = np.repeat(data["obs"][:1], 2, axis=0)
    x[:, 4] = 0.25
    x[:, 5] = np.log(x[:, 4])
    x[:, 7] = 0.25
    x[1, 7] = np.nextafter(x[1, 7], np.float32(1.0))
    x[:, 9] = np.log(x[:, 7]) - x[:, 5]
    assert lineage.physical(data)["rounded_ions"] == 1
    batch = train.prepare(data, "cpu", training=False)[0]
    assert batch.x[0, 0, 0, 7] == batch.x[0, 1, 0, 7]
    changed = torch.where(batch.x[0, 0, 0] != batch.x[0, 1, 0])[0]
    assert changed.tolist() == [9, 14]
    model = PeakCompetition("unary", width=1).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.encoder[0].weight[0, 9] = 1.0
        model.local.weight[0, 0] = 1.0
        model.summary[0].weight[0, 0] = 1.0
        model.summary[-1].weight[0, 0] = 1.0
        scores = model(batch.x.double(), batch.g.double(), batch.w.double(), batch.valid)
    assert scores[0, 0] != scores[0, 1]


def test_realistic_fp32_division_roundoff_does_not_change_support():
    values = lineage.probe_inputs()
    x, g, w = features.normalize(*values)
    x2, g2, w2 = lineage.reciprocal_inputs(*values)
    torch.testing.assert_close(w, w2, rtol=0, atol=0)
    torch.testing.assert_close(x[..., 6], x2[..., 6], rtol=0, atol=0)
    torch.testing.assert_close(g[..., 0], g2[..., 0], rtol=0, atol=0)
    for original, emulation in ((x, x2), (g, g2)):
        torch.testing.assert_close(original, emulation, rtol=2 * np.finfo(np.float32).eps, atol=0)


def test_reversal_on_identical_physical_candidates_can_be_missed_by_scalar_error():
    # Two duplicate all-global rows are enough. Both pass a small absolute tolerance.
    state = {"global": np.zeros((2, 4)), "obs": np.empty((0, 16)), "ion_off": np.zeros(3, np.int64)}
    off = np.arange(3)
    instance = np.arange(2)
    x = np.array([0.0, 1e-15])
    y = x[::-1]
    control = (np.array([0, 2]), np.array([1, 1]), np.array([1.0, -1.0]), np.array([True, False]))
    proof = lineage.impact(state, off, instance, x, y, control)
    assert proof["owners"] == proof["pairs"] == proof["identical_pairs"] == 1
    assert proof["winner_set"] == 1 and proof["top25_set"] == 0
    assert proof["rr_bounds"]["all"] == pytest.approx(0.5 * 0.85 / 607)
    assert proof["rr_bounds"]["strict"] == 0
    assert not proof["source_differences"]


def test_count_all_pair_changes_and_cutoff():
    n = 26
    state = {"global": np.zeros((n, 4)), "obs": np.empty((0, 16)), "ion_off": np.zeros(n + 1, np.int64)}
    state["global"][-1, 1] = 1e-7
    off = np.arange(n + 1)
    x = np.arange(n, dtype=float)
    y = x.copy()
    y[[0, 25]] = x[[25, 0]]
    control = (np.array([0, n]), np.arange(n), x, np.ones(n, bool))
    impact = lineage.impact(state, off, np.arange(n), x, y, control)
    assert impact["pairs"] == 49 and impact["identical_pairs"] == 24
    assert impact["any_top25_order"] == impact["top25_set"] == 1
    assert impact["source_differences"] == {"g_obs": 1e-7}
    assert impact["rr_bounds"]["formula"] == 0
    assert impact["rr_bounds"]["all"] == pytest.approx(0.85 / 607)


def test_root_rounding_matches_binary32_nearest_and_masks_padding():
    values = lineage.probe_inputs()
    x, _, valid, live = values
    valid[0, 1] = False
    live[2, :, 5] = False
    normalized, g, w = lineage.rounded_inputs(*values)
    expected = np.sqrt(x[..., 4].double().numpy()).astype(np.float32)
    expected[~(live & valid[..., None]).numpy()] = 0
    np.testing.assert_array_equal(normalized[..., 4], expected)
    assert not normalized[0, 1].any() and not g[0, 1].any()
    assert not normalized[2, :, 5].any() and w[2, 5] == 0


def test_at_risk_bound_covers_every_legal_order_and_skips_the_other_owners():
    from itertools import permutations

    from scripts.v34.slate_contract_bound import worst_case

    issued = np.array([0.000001, 0.0, -0.0000005, 4.0, -1.0, 3.0])
    signed = dict.fromkeys(ARMS, issued)
    axis = np.array([0, 4, 6])
    np.testing.assert_array_equal(lineage._at_risk(signed, axis), [True, False])
    slots = np.array([0.0, -5.0, 3.0, 2.0])
    active = np.ones(4, bool)
    lower, upper = lineage.envelope(issued[:4], slots, active)
    for proposal in permutations(issued[:3]):
        trial = np.r_[proposal, 4.0]
        bound = worst_case(slots, active, issued[:4], trial)
        assert bound <= max(lower, upper) + 1e-14
    assert lineage.envelope(issued[:4], slots, active, np.arange(4)) == (0.0, 0.0)
    assert lineage.envelope(issued[4:], slots[:2], active[:2]) == (0.0, 0.0)


def test_restricted_tape_keeps_all_rivals_and_empty_acquisitions():
    data = tape()
    # Widths 3,2,3,4. Owner 0 has measurements 0 and 2. Owner 1 has no selected peaks.
    off = np.array([0, 2, 4, 6, 7, 8, 9, 10, 11, 12])
    slots = np.array([0, 5, 1, 6, 2, 7, 3, 4, 8, 9, 10, 11])
    values = np.array([0.3, 0.3, 0.5, 0.2, 0.2, 1.0, 2.0, 3.0, 4.0])
    control = (np.array([0, 3, 5, 9]), np.arange(9), values, np.ones(9, bool))
    restricted, a, b, coords, scores = lineage._subset(data, off, slots, control, dict.fromkeys(ARMS, values))
    np.testing.assert_array_equal(restricted["start"], [0, 3, 5, 8])
    np.testing.assert_array_equal(coords[0], [0, 3, 5])
    np.testing.assert_array_equal(scores["full"], values[:5])
    np.testing.assert_array_equal(a, off[:6])
    np.testing.assert_array_equal(b, slots[:8])
    assert lineage.physical(restricted)["empty_scans"] == 1
