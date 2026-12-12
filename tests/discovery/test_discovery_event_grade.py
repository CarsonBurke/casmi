"""Validate a trial independent of any trained model or physical archive."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import event_grade as judge


def trial():
    return SimpleNamespace(
        ARMS=("count", "smooth", "smooth_joint"),
        COMPARISONS=(("count", "paired"), ("smooth", "count"), ("smooth_joint", "paired_joint")),
        PRIMARY=("smooth", "count"),
    )


def tapes():
    spec = trial()
    transfer = np.array([[1, 2, 3], [2, 3, 5], [1, -np.inf, -np.inf]], np.float32)
    valid = np.isfinite(transfer)
    base = SimpleNamespace(
        menu="M",
        sha256="B",
        transfer=transfer,
        joint=transfer + 1,
        transfer_miss=np.arange(3, dtype=np.float32),
        joint_miss=np.arange(3, dtype=np.float32) + 1,
    )

    def issued(arms, pin):
        shifts = np.array([1 + int(k.endswith("_joint")) for k in arms], np.float32)
        return SimpleNamespace(
            menu="M",
            sha256=pin,
            arms=arms,
            logits=transfer + shifts[:, None, None],
            miss=base.transfer_miss + shifts[:, None],
        )

    return (
        spec,
        issued(spec.ARMS, "new"),
        "new",
        issued(judge.old.ARMS, "old"),
        dict(menu="M", issue="old", offsets="B"),
        base,
        valid,
    )


def test_registry_and_custom_checks():
    spec, tape, pin, past, ref, base, valid = tapes()
    assert judge.declaration(spec) == (spec.COMPARISONS, spec.PRIMARY)
    del spec.PRIMARY
    assert judge.declaration(spec)[1] == spec.COMPARISONS[0]
    spec.grade_checks = lambda t, b, v: dict(sig=t.sha256, base=b.sha256, valid=int(v.sum()))
    result, proof = judge.verify(spec, tape, pin, past, ref, base, valid)
    assert proof["extra"] == dict(sig="new", base="B", valid=7)
    assert result.arms[-2:] == ("paired", "paired_joint")
    assert np.array_equal(result.logits[-1], past.logits[past.arms.index("paired_joint")])


@pytest.mark.parametrize(
    "name,change",
    [
        ("ARMS", ("duplicate", "duplicate")),
        ("ARMS", ("paired", "smooth")),
        ("ARMS", ("count_joint",)),
        ("PRIMARY", ("count", "smooth")),
        ("COMPARISONS", (("paired", "smooth"),)),
        ("COMPARISONS", ()),
        ("COMPARISONS", (("smooth", "count"), ("count", "smooth"))),
    ],
)
def test_illegal_registry(name, change):
    spec = trial()
    setattr(spec, name, change)
    with pytest.raises(ValueError):
        judge.declaration(spec)


@pytest.mark.parametrize("issue", ["offset", "old", "padding", "null", "extra", "baseline"])
def test_reject_changes_before_outcomes(issue):
    spec, tape, pin, past, ref, base, valid = tapes()
    if issue == "offset":
        tape.logits[-1, 0, 0] -= 0.2
    if issue == "old":
        past.sha256 = "unknown"
    if issue == "padding":
        tape.logits[1, 2, 1] = 0.0
    if issue == "null":
        tape.miss[0, 2] += 0.1
    if issue == "extra":
        spec.grade_checks = lambda *args: None
    if issue == "baseline":
        base.sha256 = "wrong"
    with pytest.raises(ValueError):
        judge.verify(spec, tape, pin, past, ref, base, valid)


def physical():
    sites = np.zeros((5, 48, 8), np.uint8)
    sites[1:, 0:2, 0] = 1
    sites[2, 0, 3] = 8
    sites[3, 0, 3] = 9
    sites[3, 0, 2] = 64
    values = np.zeros((5, 96, 16), np.float32)
    values[:, :2, 0] = 20
    values[:, :2, 9] = 2
    values[:, 1, 5] = 1
    values[1, 1, 5] = 0
    index = np.array([[1, 2, 3], [1, 2, 0], [3, 1, 0], [4, 0, 0], [1, 2, 0]], np.int32)
    events = np.array([0, 1, 0, 0, 1], np.uint8)
    off = np.array([0, 2, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0], np.int32).cumsum()
    bridge = SimpleNamespace(
        index=index,
        hit_off=off,
        values=values,
        hits=np.tile(events[:, None], (1, 8)),
        cut_off=np.array([0, 0, 5, 6, 10, 10]),
        whole=np.zeros((5, 24), np.uint8),
    )
    return bridge, sites, np.array([0, 1, 0, 0, 3])


def test_truncation_and_ragged_scan_support_do_not_charge_absences():
    masks, report = judge.opportunities(*physical())
    assert masks["chain"].tolist() == [True, False, False, False, False]
    assert masks["cuts_above"].tolist() == [True, False, False, False, False]
    assert masks["cuts_below"].tolist() == [False, True, True, False, False]
    assert masks["large_ring"].tolist() == [False, True, False, False, False]
    assert masks["incomplete_graph"].tolist() == [False, False, True, False, False]
    assert masks["cutless"].tolist() == [False, False, False, True, False]
    assert masks["scan_complete"].tolist() == [True, False, False, False, False]
    assert masks["scan_dropped"].tolist() == [False, True, False, False, False]
    assert report["hit_events"] == 4 and report["supported"] == 4
    assert report["incomplete_candidates"] == 2


def test_bad_measurement_does_not_silently_force_padding():
    b, sites, target = physical()
    b.values[0, 0, 0] = 0
    with pytest.raises(ValueError, match="measured"):
        judge.opportunities(b, sites, target)


def test_registered_rank_intervals_and_exact_assignment_accounting():
    args = tapes()
    merged, _ = judge.verify(*args)
    pairs = args[0].COMPARISONS
    native = args[-2].transfer
    target = np.array([1, 0, 3])
    metrics = judge.stats.evaluate(merged, target, native)
    y = np.ones(3, bool)
    family = np.arange(3)
    cell = judge.cell(metrics, family, y, pairs, 64, primary=True)
    assert set(cell["matched"]) == {" - ".join(p) for p in pairs}
    assert "miss_nll" in cell["matched"]["smooth - count"]
    expected = judge.stats.summarize(metrics, family, y, draws=64)
    assert cell["scores"] == expected["scores"]
    prices = dict(zip(metrics.names, (*merged.logits, native), strict=True))
    left = np.array([1, 1, 3])
    right = np.array([0, 2, 4])
    contrasts = judge.comparisons(prices, family, left, right, pairs, 64)
    assert contrasts["scores"]["smooth"]["pair_auc"] == 0.25
    assert contrasts["turnover"]["smooth - count"]["changed"] == 0
    witness = SimpleNamespace(right=right, masks={"exact": np.ones(3, bool)})
    t = judge.turnover(metrics, np.ones(3) / 3, target, witness, 3, pairs)
    assert not any(t["smooth - count"].values())
