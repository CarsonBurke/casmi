"""Fixed measured-owner geometry, paired margins and dependent families."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import isomer_exchange as lab


def fixture():
    # Families connect owners in different formula groups. A fifth spectrum
    # has no retained structure but still scores every retained structure.
    group = np.array([0, 1, 0, 1, 0, 0])
    layout = lab.prior.stream.Layout(group, np.array([0, 3, 5]))
    c = SimpleNamespace(
        answers=np.array([0, 4, 1, 3, -1, 2]),
        family=np.array([0, 1, 1, 3, 4, 5]),
        bank=SimpleNamespace(group=group, rep_start=np.array([17, 85])),
        layout=layout,
        edges=lab.prior.Edges(
            np.array([0.8, 0.65, 0.8, 0.65, 0.0, 0.0]),
            np.array([0, 1, 2, 3]),
            np.array([1, 3, 5, 9]),
            np.array([0.8, 0.65, 0.8, 0.65]),
        ),
    )
    setting = ("example", "timstof", True, "positive", 0)
    obs = lab.signatures(np.arange(6), 6, [setting] * 6, np.array([[10.0]] * 6))
    score = np.array(
        [9.0, 4.0, 2.0, 10.0, 7.0, 5.0, 3.0, 1.0, 6.0, 3.0, 3.0, 1.0, 2.0, 5.0, 1.0, 6.0], np.float32
    )
    return c, obs, score


def test_support_and_threshold_independent_of_ranks():
    c, obs, _ = fixture()
    p, s = lab.roster(c, obs)
    assert s["all_pairs"] == 7 and s["supported_pairs"] == 4 and s["one_missing"] == 3
    assert s["strata"]["close"][0] == 2 and s["strata"]["very_close_complete"][0] == 1
    assert sorted(p.similarity) == [-1, -1, 0.65, 0.8]
    c.edges.value[0] = 0.79
    with pytest.raises(ValueError, match="asymmetric"):
        lab.roster(c, obs)


def test_protocol_requires_complete_multiset_and_known_energies():
    settings = [("example", "timstof", True, "positive", 0)] * 7 + [("example", "other", True, "positive", 0)]
    ids = np.array([0, 0, 1, 1, 2, 2, 3, 4])
    ce = np.array([[10], [20], [20], [10], [10], [10], [np.nan], [10]])
    result = lab.signatures(ids, 5, settings, ce)
    assert result.exact[0] == result.exact[1] and result.exact[0] != result.exact[2]
    assert result.instrument[0] == result.instrument[2]
    assert not result.protocols[1].isdisjoint(result.protocols[2])
    assert result.exact[3] == result.exact[4] == -1 and not result.protocols[3]
    assert result.instrument[3] >= 0 and result.instrument[4] == -1


def test_two_way_preference_and_other_rows_are_exact():
    c, obs, score = fixture()
    p, _ = lab.roster(c, obs)
    result = lab.margins(c, p, obs.instrument, score)
    pair = (p.a == 0) & (p.b == 2)
    # Both observations prefer A. The two other spectra favor A by 2 and 4.
    assert result.u[pair] == 5 and result.v[pair] == -2 and result.preference[pair] == 3
    assert lab.credit(result.u, result.v)[pair] == 1
    value = lab.leave_out(result.u[pair], result.v[pair], result.preference[pair])
    assert value["both"] == 0 and value["centered"] == 1
    assert np.isnan(result.preference[p.a == 1]).all()
    obs.instrument[4] = -1
    fixed = lab.donor_preference(c, score, p.a, p.b, obs.instrument)
    assert fixed[pair] == 4
    score[0] += 100
    assert lab.donor_preference(c, score, p.a, p.b)[pair] == 3


def test_additive_terms_cancel_and_ties_keep_half_credit():
    c, obs, score = fixture()
    p, _ = lab.roster(c, obs)
    prior = np.array([6.0, -3.0, 8.0, 5.0, 11.0])
    key = np.concatenate([np.arange(i, j) for i, j in zip(c.layout.starts, c.layout.ends, strict=True)])
    difficulty = np.repeat(np.arange(len(c.answers)), np.diff(c.layout.scores))
    a = lab.margins(c, p, obs.instrument, score)
    b = lab.margins(c, p, obs.instrument, score + prior[key] + difficulty)
    assert np.array_equal(a.u + a.v, b.u + b.v)
    valid = np.isfinite(a.preference)
    np.testing.assert_allclose((a.u - a.preference)[valid], (b.u - b.preference)[valid])
    null = lab.margins(c, p, obs.instrument, prior[key] + difficulty)
    assert np.all(lab.credit(null.u, null.v) == 0.5)
    assert not null.tolerant.any()


def test_transitive_families_and_no_support():
    family = np.array([[0, 2], [7, 8], [2, 3], [3, 4], [7, 7]])
    components = lab.component_labels(family)
    assert components[0] == components[2] == components[3]
    assert components[1] == components[4] != components[0]
    ids = lab.independent(family)
    assert all(not set(family[i]) & set(family[j]) for i in ids for j in ids if i != j)
    c, obs, score = fixture()
    p, _ = lab.roster(c, obs)
    m = lab.margins(c, p, obs.instrument, score)
    out = lab.report(c, p, p.similarity >= 0.65, {k: m for k in lab.ARMS})
    assert out["pairs"] == 2 and out["components"] == 1 and "bootstrap95" not in out
    assert lab.report(c, p, p.similarity > 1, {}) == {"pairs": 0}


def test_top_overlap_counts_only_strict_observed_failures(tmp_path, monkeypatch):
    c, obs, score = fixture()
    p, _ = lab.roster(c, obs)
    order = np.full((2, 6, lab.metric.MAX_RANK), -1, dtype="<i4")
    order[0, :, 0] = [17, 85, 17, 85, 17, 19]
    monkeypatch.setattr(lab.prior, "ROOT", tmp_path)
    (tmp_path / "grade").mkdir()
    order.tofile(tmp_path / "grade" / "order.i32")
    data = lab.first_support(c, p, score, {"order": lab.data.sha(order)})
    assert data["strict_errors"] == 2 and data["strict_close"] == 2
    assert data["with_measured_peer"]["very_close_complete"] == 1
    assert data["with_measured_peer"]["close"] == 2
    score[5] = score[6]
    data = lab.first_support(c, p, score, {"order": lab.data.sha(order)})
    assert data["strict_errors"] == 1 and data["strict_very_close"] == 0
