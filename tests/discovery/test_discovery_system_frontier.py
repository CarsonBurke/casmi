import pytest

from scripts.discovery.system_frontier import MASKED, MEMBER, frontier


def cell(delta):
    return dict(
        n=10,
        delta=delta,
        baseline_misses=4,
        outside_retained=3,
        outside_union=1,
        new_hits=3,
        new_from_retained=1,
        new_pruned=1,
        new_unproposed=1,
    )


@pytest.mark.parametrize(
    ("m", "a", "gain", "loss", "tie"),
    [
        (-0.03, 0.17, {"below": 0.85}, {"above": 0.85}, [0.85, 0.85]),
        (0.03, -0.17, {"above": 0.85}, {"below": 0.85}, [0.85, 0.85]),
        (0.01, 0.01, "all", None, None),
        (-0.03, -0.01, None, "all", None),
        (0, 0, None, None, [0, 1]),
        (0, 0.1, {"below": 1}, None, [1, 1]),
        (-0.1, 0, None, {"above": 0}, [0, 0]),
    ],
)
def test_strict_break_even(m, a, gain, loss, tie):
    report = frontier({MEMBER: cell(m), MASKED: cell(a)})
    assert report["point"] == dict(gain=gain, loss=loss, break_even=tie)
    if tie == [0.85, 0.85]:
        assert report["delta"] == 0


def test_zero_miss_denominator_and_nested_ceiling():
    member = dict(
        cell(0),
        baseline_misses=0,
        outside_retained=0,
        outside_union=0,
        new_hits=0,
        new_from_retained=0,
        new_pruned=0,
        new_unproposed=0,
    )
    change = {MEMBER: member, MASKED: cell(0.1), "exact": {"delta": 0.015}}
    report = frontier(change, member_share=0.75)
    assert report["delta"] == 0.025
    assert report["classes"][MEMBER]["retained"]["recovery_fraction"] is None
    assert report["classes"][MASKED]["retained"]["recovery_fraction"] == 2 / 3
    assert report["rank1_ceiling"] == dict(issued_25=0.075, retained=0.05, union=0.025)


def test_interval_crossings_have_distinct_guaranteed_and_uncertain_regions():
    report = frontier(
        {MEMBER: cell(-0.1), MASKED: cell(0.1)},
        member_share=0.5,
        bounds={MEMBER: [-0.15, -0.05], MASKED: [0.05, 0.15]},
    )
    assert report["stress"] == dict(
        delta=[-0.05, 0.05], gain={"below": 0.25}, loss={"above": 0.75}, break_even=[0.25, 0.75]
    )
    assert report["point"]["break_even"] == [0.5, 0.5]


@pytest.mark.parametrize(
    "bad",
    [
        dict(n=0),
        dict(new_hits=4),
        dict(new_pruned=0, new_unproposed=2),
        dict(baseline_misses=3),
        dict(outside_union=False),
        dict(new_pruned=-1),
        dict(delta=float("nan")),
    ],
)
def test_malformed_counts_and_deltas_fail(bad):
    with pytest.raises(ValueError):
        frontier({MEMBER: cell(0.02) | bad, MASKED: cell(0.03)})


def test_malformed_share_bounds_and_anchor_fail():
    change = {MEMBER: cell(0.02), MASKED: cell(0.03)}
    with pytest.raises(ValueError):
        frontier(change, member_share=1.01)
    with pytest.raises(ValueError):
        frontier(change, bounds={MEMBER: [0.1, 0], MASKED: [0, 0.1]})
    with pytest.raises(ValueError):
        frontier(change | {"exact": {"delta": 0.05}})
