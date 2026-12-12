"""Adversarial synthetic cases for the private prospective judge."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import panel_grade as grade

PINS = grade.Custody("a" * 64, "b" * 64)


def _key(i):
    return "Q" * 11 + "".join(chr(65 + i // (26**j) % 26) for j in range(3))


def _private():
    index = np.arange(grade.OWNERS)
    whole, extra = divmod(grade.SCANS, grade.OWNERS)
    return grade.Targets(
        owner=np.array([f"{i:020x}" for i in index]),
        family=index[::-1],
        absent=index >= grade.MEMBERS,
        target=np.array([_key(int(i)) for i in index]),
        scan_count=whole + (index < extra),
    )


def _take(rows, order):
    return grade.Targets(*(column[order] for column in rows))


def test_commitment_exact_counts_and_two_independent_permutations():
    rows = _private()
    sha = grade.target_digest(rows, PINS)
    assert sha != grade.target_digest(rows, PINS._replace(acquisitions="f" * 64))
    assert sha != grade.target_digest(rows, PINS._replace(grouping="f" * 64))
    expected = _take(rows, np.roll(np.arange(grade.OWNERS), 73))
    issue = SimpleNamespace(**expected._asdict(), lineage=json.dumps(PINS._asdict()))
    private = _take(rows, slice(None, None, -1))
    assert sha == grade.target_digest(private, PINS)
    aligned = grade._align(issue, private, PINS, sha)
    for actual, reference in zip(aligned, expected, strict=True):
        np.testing.assert_array_equal(actual, reference)

    changed = private._replace(target=np.roll(private.target, 1))
    with pytest.raises(ValueError, match="commitment"):
        grade._align(issue, changed, PINS, sha)
    with pytest.raises(ValueError, match="commitment"):
        grade._align(issue, private, PINS, np.array([sha]))
    with pytest.raises(ValueError, match="Acquisition"):
        grade._align(issue, private, PINS._replace(acquisitions="c" * 64), sha)
    foreign = issue.owner.copy()
    foreign[1] = "f" * 20
    with pytest.raises(ValueError, match="rosters"):
        issue.owner = foreign
        grade._align(issue, private, PINS, sha)
    issue.owner = expected.owner
    issue.scan_count = np.roll(issue.scan_count, 1)
    with pytest.raises(ValueError, match="acquisition"):
        grade._align(issue, private, PINS, sha)


def test_reject_private_aliases_and_denominator_changes_even_before_commitment():
    rows = _private()
    for name in ("family", "target", "owner"):
        column = getattr(rows, name).copy()
        column[1] = column[0]
        with pytest.raises(ValueError, match="Repeated"):
            grade.target_digest(rows._replace(**{name: column}), PINS)
    for bad in (
        _take(rows, slice(1, None)),
        rows._replace(family=rows.family.astype(float)),
        rows._replace(absent=rows.absent.astype(np.uint8)),
        rows._replace(absent=~rows.absent),
        rows._replace(scan_count=rows.scan_count + 1),
        rows._replace(target=np.full(grade.OWNERS, "bad")),
    ):
        with pytest.raises(ValueError):
            grade.target_digest(bad, PINS)


def test_null_slates_misses_and_ties_through_25_charge_every_family():
    # Empty, tie at 25-26, empty, unoffered answer, unsupported hit, empty.
    direct = np.r_[np.arange(26, 2, -1), 1.0, 1.000001, 0.0, 3.0, 2.0]
    treatment = direct.copy()
    treatment[[0, 24]] = treatment[[24, 0]]
    issue = SimpleNamespace(
        start=np.array([0, 0, 26, 26, 27, 29, 29]),
        keys=np.array([_key(j) for j in range(29)]),
        direct=direct,
        treatment=treatment,
        direct_cleared=treatment,
        treatment_cleared=direct,
        fallback=np.array([True, False, True, False, True, True]),
        scan_count=np.array([5, 4, 3, 2, 1, 9]),
    )
    target = np.array([_key(j) for j in (100, 24, 200, 300, 28, 400)])
    rr, offered = grade._outcomes(issue, target)
    np.testing.assert_array_equal(offered, [False, True, False, False, True, False])
    np.testing.assert_allclose(rr[1], [[0.02, 1], [1, 0.02]], atol=1e-15)
    np.testing.assert_array_equal(rr[4], np.full((2, 2), 0.5))
    assert not rr[~offered].any()
    population = grade._population(issue, np.arange(6), rr, offered)
    assert population["empty"] == 3 and population["missing_nonempty"] == 1
    assert population["fallback"] == 4 and population["fallback_nonempty"] == 1
    assert population["priors"]["full"]["delta"] == pytest.approx(0.98 / 6)
    assert population["priors"]["cleared"]["losses"] == 1
    assert population["priors"]["cleared"]["gross_loss"] == pytest.approx(0.98 / 6)
    issue.fallback[1] = True
    with pytest.raises(ValueError, match="Fallback"):
        grade._outcomes(issue, target)


def test_no_candidates_at_all_retains_full_denominator():
    rr, offered = grade._outcomes(SimpleNamespace(start=np.zeros(7, dtype=int)), None)
    assert rr.shape == (6, 2, 2) and not rr.any()
    assert offered.shape == (6,) and not offered.any()


def test_streamed_bootstrap_matches_literal_shared_stratified_draws():
    missing = np.array([True, False, False, False, True])
    base = np.array([0.1, 0.8, 0.5, 0.4, 0.3])
    delta = np.array([[0.3, -0.1], [-0.6, 0.1], [0.5, 0.2], [-0.1, 0.6], [0.7, -0.2]])
    rr = np.empty((len(base), 2, 2))
    rr[:, :, 0] = base[:, None]
    rr[:, :, 1] = base[:, None] + delta
    weighted = grade._intervals(rr, missing)
    rng = np.random.Generator(np.random.PCG64(0))
    # Independent dense reference, pairing within owner before averaging.
    member = delta[~missing][rng.integers(3, size=(8192, 3))].mean(axis=1)
    absent = delta[missing][rng.integers(2, size=(8192, 2))].mean(axis=1)
    for w in (0.15, 0.39):
        expected = (1 - w) * member + w * absent
        for j, prior in enumerate(("full", "cleared")):
            row = weighted[str(w)][prior]
            np.testing.assert_allclose(row["ci95"], np.quantile(expected[:, j], [0.025, 0.975]), atol=1e-15)
            assert row["delta"] == pytest.approx(
                (1 - w) * delta[~missing, j].mean() + w * delta[missing, j].mean()
            )


def test_joint_rule_requires_each_prior_at_both_weights_and_strict_positivity():
    rr = np.zeros((5, 2, 2))
    absent = np.array([False, True, True, False, False])
    rr[:, :, 1] = 0.25
    assert grade._joint(grade._intervals(rr, absent))
    rr[:, 1, 1] = 0.0
    assert not grade._joint(grade._intervals(rr, absent))
    rr[~absent, 1, 1] = 0.25
    rr[absent, 1, 0] = 0.5
    mixed = grade._intervals(rr, absent)
    assert mixed["0.15"]["cleared"]["ci95"][0] > 0 > mixed["0.39"]["cleared"]["ci95"][1]
    assert not grade._joint(mixed)


def test_signed_handoff_full_synthetic_design(tmp_path):
    from test_discovery_panel_issue import _groups, synthetic

    from scripts.discovery import panel_issue

    path = tmp_path / "synthetic"
    groups = _groups(grade.OWNERS, grade.SCANS)
    custody = grade.Custody("a" * 64, panel_issue.grouping(groups))
    private = _private()
    private.target[2] = "A" * 14  # loses half a point among members
    private.target[grade.MEMBERS] = "B" * 14  # gains half a point among absences
    private = _take(private, slice(None, None, -1))
    sha = grade.target_digest(private, custody)
    pin = synthetic(path, n=grade.OWNERS, scans=grade.SCANS)
    issue = panel_issue.load(path, pin)
    # A bad issue must fail before the judge touches even malformed targets.
    with pytest.raises(ValueError, match="issue commitment"):
        grade.grade(issue, None, custody=custody, issue_sha="0" * 64, target_sha=sha)
    with pytest.raises(ValueError, match="Independent issue"):
        grade.grade(issue, private, custody=custody, issue_sha=None, target_sha=sha)
    report = grade.grade(issue, private, custody=custody, issue_sha=pin, target_sha=sha)
    assert report["all"]["families"] == 2600 and report["all"]["scans"] == 36094
    assert report["members"]["owners"] == 2338 and report["absent"]["owners"] == 262
    assert report["all"]["offered"] == 2 and report["all"]["empty"] == 1
    assert report["all"]["missing_nonempty"] == 2597
    assert report["all"]["fallback_nonempty"] == 1
    assert report["members"]["priors"]["full"]["losses"] == 1
    assert report["absent"]["priors"]["full"]["wins"] == 1
    for w in (0.15, 0.39):
        estimates = report["weighted"][str(w)]
        assert estimates["full"]["delta"] == pytest.approx(w * 0.5 / 262 - (1 - w) * 0.5 / 2338)
        assert estimates["cleared"]["ci95"] == [0.0, 0.0]
    assert not report["all_four_positive"]
    assert not report["allow_evaluation"] and not report["allow_promotion"]
    assert report["opportunity"]["issue"] == pin
    encoded = json.dumps(report, allow_nan=False)
    assert private.owner[-1] not in encoded and private.target[-1] not in encoded

    # Recommit a different legal bag order. Canonical family ordering must
    # reproduce even the individual percentile endpoints bit for bit.
    other = tmp_path / "permuted"
    reverse = groups[::-1]
    pins = custody._replace(grouping=panel_issue.grouping(reverse))
    targets = _take(private, slice(None, None, -1))
    signing = grade.target_digest(targets, pins)
    digest = synthetic(
        other, n=grade.OWNERS, scans=grade.SCANS, groups=reverse, grouping_sha256=pins.grouping
    )
    again = grade.grade(
        panel_issue.load(other, digest), targets, custody=pins, issue_sha=digest, target_sha=signing
    )
    for name in ("all", "members", "absent", "weighted", "all_four_positive"):
        assert report[name] == again[name]


def test_resigned_same_count_scan_swap_fails_before_private_join(tmp_path):
    from test_discovery_panel_issue import _groups, synthetic

    from scripts.discovery import panel_issue

    groups = _groups(grade.OWNERS, grade.SCANS)
    custody = grade.Custody("a" * 64, panel_issue.grouping(groups))
    private = _private()
    sha = grade.target_digest(private, custody)
    a, b = groups[:2]
    assert len(a.scans) == len(b.scans)
    swapped = (a._replace(scans=b.scans), b._replace(scans=a.scans), *groups[2:])
    root = tmp_path / "swapped"
    pin = synthetic(
        root, n=grade.OWNERS, scans=grade.SCANS, groups=swapped, grouping_sha256=panel_issue.grouping(swapped)
    )
    issue = panel_issue.load(root, pin)
    np.testing.assert_array_equal(issue.scan_count, private.scan_count)
    with pytest.raises(ValueError, match="ordered scan grouping"):
        grade.grade(issue, private, custody=custody, issue_sha=pin, target_sha=sha)
