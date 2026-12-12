from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import inverse_view_grade as grade


def fixture():
    groups = np.array([[7, 2, 7, -1], [7, 9, -1, -1], [-1] * 4, [7, 7, 7, -1]])
    valid = groups >= 0
    sid = np.where(valid, np.arange(groups.size).reshape(groups.shape), -1)
    z = np.array([[3.0, 1.0, 3.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0] * 4, [2.0, 1.0, 0.0, 0.0]])
    m = SimpleNamespace(
        groups=groups, valid=valid, sid=sid, positions=sid * 3, native=z.astype(np.float32), scores=z
    )
    prices = {name: z.copy() for name in grade.NAMES}
    prices["anchor"][0, (0, 2)] += np.log([1.5, 0.5])
    prices["anchor"][3, (0, 2)] = z[3, (2, 0)]
    stats = dict(
        tail_power=np.array([0.1, 0.1, 0.0, 0.7]),
        peaks=np.array([3, 4, 0, 5]),
        anchors=np.array([1, 1, 0, 1]),
        slope=np.zeros(4),
    )
    reference = {
        grade.STEM + k: dict(prices=grade.sha(prices[k]), slots=grade.ISSUE.support(m))
        for k in grade.CONTROLS
    }
    return m, prices, stats, reference


def test_nonadjacent_role_groups_control_and_unlabeled_conservation():
    m, prices, stats, reference = fixture()
    proof = grade.check_prices(m, prices, stats, reference)
    assert max(v["max_log_mass_delta"] for v in proof["prices"].values()) < 1e-13
    assert proof["prices"]["half"]["kl_half_mean"] == 0.0
    modal = 2 * (np.exp(2.0) - 1) / (np.exp(2.0) + np.exp(1.0) + 1)
    assert np.isclose(proof["prices"]["anchor"]["kl_half_max"], modal)
    mixed = -np.log(0.75) / (2 + np.exp(-2.0))
    assert np.isclose(proof["prices"]["anchor"]["kl_half_mean"], (modal + mixed) / 3)
    stats["tail_power"][0] = 0
    with pytest.raises(ValueError, match="zero omitted power"):
        grade.check_prices(m, prices, stats, reference)
    stats["tail_power"][0] = 0.1
    prices["anchor"][1, 1] += 0.01
    with pytest.raises(ValueError, match="composition mass"):
        grade.check_prices(m, prices, stats, reference)
    prices["half"][1, 0] += 0.01
    with pytest.raises(ValueError, match="control mismatch"):
        grade.check_prices(m, prices, stats, reference)


def test_old_support_and_bad_stat_rejected():
    m, prices, stats, reference = fixture()
    stats["anchors"][0] = 4
    with pytest.raises(ValueError, match="owner statistics"):
        grade.check_prices(m, prices, stats, reference)
    m.positions[0, 0] += 1
    with pytest.raises(ValueError, match="control mismatch"):
        grade.check_prices(m, prices, stats, reference)
    with pytest.raises(ValueError, match="unregistered role"):
        grade.attach("test")


def test_tied_top_missing_owner_and_exact_log_ratio_decomposition():
    m, prices, stats, _ = fixture()
    rows, live, loss, terms = grade.measured(m, np.array([0, 0, 4, 0]), prices)
    assert live.tolist() == [True, True, False, True]
    np.testing.assert_allclose(rows["half"]["rr"], [0.75, 0.5, 0.0, 1.0])
    np.testing.assert_allclose(rows["anchor"]["rr"], [1.0, 0.5, 0.0, 1 / 3])
    np.testing.assert_allclose(loss["anchor"] - loss["half"], [-np.log(1.5), 0.0, 0.0, 2.0], atol=1e-12)
    slope, kl = terms["anchor", "half"]
    assert np.isclose(slope[0], -0.5 * np.log(3))
    assert np.isclose(kl[0], -0.5 * np.log(0.75))
    np.testing.assert_allclose(slope + kl, loss["anchor"] - loss["half"], atol=1e-12)
    assert np.all(kl >= -1e-14)
    missing = grade.profile(~live, stats, rows, live, loss, terms)
    assert missing["anchor_half"] is None and missing["scores"]["half"]["rr"] == 0.0
    assert missing["scores"]["half"]["nll"] is None


def test_quantile_ties_stay_together():
    masks, edges = grade.strata(np.array([0.0, 0.0, 0.5, 0.5, 0.75, 0.75, 0.75, 0.75]))
    assert edges["quartile"][-1] == 0.75
    assert masks["quartile_4"].sum() == 4
    for stem in ("quartile", "third"):
        assert np.all(sum(mask for k, mask in masks.items() if k.startswith(stem)) == 1)


def test_end_to_end_registered_family_grade(monkeypatch):
    m, prices, stats, _ = fixture()
    repeats = 16
    for k, v in vars(m).items():
        setattr(m, k, np.tile(v, (repeats, 1)))
    prices = {k: np.tile(v, (repeats, 1)) for k, v in prices.items()}
    stats = {k: np.tile(v, repeats) for k, v in stats.items()}
    labels = SimpleNamespace(
        family=np.repeat(np.arange(repeats), 4),
        cells={"all": np.ones(len(m.valid), bool)},
        offered=tuple(row[row >= 0][:1] for row in m.sid),
        positions=tuple(row[row >= 0][:1] for row in m.positions),
        groups=tuple(row[row >= 0][:1] for row in m.groups),
    )
    expected_rr = 2.25 / 4
    expected_loss = (np.log(2.0) + np.log(1.0 + np.exp(-1) + np.exp(-2))) / 3
    old = dict(kept=3 * repeats, nll=expected_loss, cells={"all": expected_rr})
    control = dict(
        arms={grade.STEM + k: old for k in grade.CONTROLS},
        rr={grade.STEM + k: expected_rr for k in grade.CONTROLS},
    )
    monkeypatch.setattr(grade, "attach", lambda role: (labels, control, {}))
    result = grade.grade("prospective", (m, prices, stats))
    assert len(result["contrasts"]) == 14
    primary = result["contrasts"][grade.PRIMARY]
    assert np.isclose(primary["delta"], (1 / 4 - 2 / 3) / 4)
    assert np.isclose(primary["nll"]["delta"], (2 - np.log(1.5)) / 3)
    assert result["upper_quartile"]["n"] == repeats
    assert np.isclose(result["upper_quartile"]["delta"], -2 / 3)
