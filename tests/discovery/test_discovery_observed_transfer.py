"""Transport controls independent of the raw catalogue and GPU."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import conditional_residual as model
from casmi.inverse import relational, residual_kernel
from scripts.discovery import observed_transfer as core


def menu(keys, *, shift=0):
    sid = np.asarray(keys, dtype=np.int32)
    groups = sid // 3
    live = sid >= 0
    native = np.where(live, sid * 0.5 + np.arange(len(sid))[:, None], 0.0).astype(np.float32)
    scores = np.where(live, native.astype(float) + shift * (1 + groups.astype(float)), 0.0)
    return SimpleNamespace(sid=sid, groups=groups, native=native, scores=scores)


def ions(n):
    x = np.zeros((n, 96, 16), np.float32)
    x[:, 0, 0] = (np.arange(n) % 2) + 1
    x[:, 0, 3] = 1
    return x


def projections(sid):
    assert sid.dtype == np.int64 and np.array_equal(np.unique(sid), sid)
    sites = np.zeros((len(sid), 48, 8), np.uint8)
    sites[:, 0, 0] = 1 + sid % 96
    sites[:, 1, 0] = 1 + sid % 96
    public = np.zeros((len(sid), 12), np.float32)
    public[:, 1] = sid % 4
    return sites, public


def state():
    v = residual_kernel.VOCAB
    memory = dict(
        graph=torch.arange(v * 5).reshape(v, 5).float() / 1e5,
        interaction=torch.stack([torch.ones(3 * v), -torch.ones(3 * v)]),
        active=torch.LongTensor([1, 2]),
    )
    d = {"memory": memory}
    for arm in core.ARMS:
        w = torch.linspace(-0.1, 0.1, len(model.feature_names(arm, range(core.PUBLIC))))
        w[0] = 0.75
        d[arm] = dict(coeff=w, outside=torch.zeros(11))
    return d


def test_direct_posterior_equivalence_ownership_and_energy():
    models = core.from_state(state(), device="cpu")
    a = menu([[1, 3, 2], [1, 2, -1], [-1, -1, -1]])
    b = menu([[2, 1, 4], [1, 3, -1], [-1, -1, -1]], shift=750.0)
    raw = ions(3)
    raw[2] = 0
    seen = []

    def project(sids):
        seen.append(sids)
        return projections(sids)

    out = core.score(models, raw, {"one": a, "two": b}, project)
    assert len(seen) == 1 and seen[0].tolist() == [1, 2, 3, 4]
    u = core.union({"one": a, "two": b})
    assert len(u.graph) == 7 and len(u.sid) == 4
    bank, active, coefficients = models
    x = torch.from_numpy(raw[:2])
    sites, public = projections(u.sid)
    graph = model.unique_codes(relational.rooted(torch.from_numpy(sites)))
    cells = model.ion_cells(x, x[..., 0] > 0)[:, active]
    for name, m in [("one", a), ("two", b)]:
        valid = m.sid[:2] >= 0
        addresses = m.sid[:2].clip(min=1) - 1
        z = torch.from_numpy(m.native[:2])
        pub = torch.from_numpy(public[addresses])
        context = bank.summarize(graph[addresses], cells)
        for j, arm in enumerate(core.ARMS):
            expected, _ = model.posterior(
                model.design(arm, z, context, pub), torch.from_numpy(valid), x, **coefficients[arm]
            )
            np.testing.assert_allclose(
                out[name].delta[j, :2][valid], (expected - z).numpy()[valid], atol=1e-6
            )
        assert not out[name].cross[:, m.sid < 0].any() and not out[name].preserve[:, m.sid < 0].any()
        for row, col in enumerate(m.sid):
            for group in np.unique(m.groups[row, col >= 0]):
                take = m.groups[row] == group
                scores = out[name].preserve[:, row, take]
                reference = m.scores[row, take]
                np.testing.assert_allclose(
                    np.logaddexp.reduce(scores, 1), np.logaddexp.reduce(reference), atol=1e-12
                )
                if take.sum() == 1:
                    assert (scores == reference).all()
    np.testing.assert_array_equal(out["one"].delta[:, 0, 0], out["two"].delta[:, 0, 1])


def test_empty_menu_never_requests_features():
    m = menu([[-1, -1]])

    def refused(*_):
        raise AssertionError("must not project missing candidates")

    answer = core.score(None, ions(1) * 0, {"one": m}, refused)["one"]
    for x in (answer.delta, answer.preserve, answer.cross):
        assert not x.any()


def test_union_can_span_more_than_one_kernel_width():
    menus = {str(i): menu([np.arange(i * 128, (i + 1) * 128)[::-1]]) for i in range(3)}
    models = core.from_state(state(), device="cpu")
    out = core.score(models, ions(1), menus, projections)
    for name, m in menus.items():
        single = core.score(models, ions(1), {"single": m}, projections, arms=("joint",))["single"]
        np.testing.assert_allclose(single.delta[0], out[name].delta[2], atol=1e-5)


def test_group_price_keeps_owner_specific_mass_for_large_offsets():
    m = menu([[1, 3, 2, 5], [1, 4, -1, -1]], shift=-1234.5)
    delta = np.array([[[21.0, -37.0, 12.0, 0.0], [1.0, 4.0, 0.0, 0.0]]], np.float32)
    out = core.transport(m, delta, arms=("joint",))
    for group in [0, 1]:
        take = m.groups[0] == group
        np.testing.assert_allclose(
            np.diff(out.preserve[0, 0, take]), np.diff(out.cross[0, 0, take]), atol=1e-12
        )
        np.testing.assert_allclose(
            np.logaddexp.reduce(out.preserve[0, 0, take]), np.logaddexp.reduce(m.scores[0, take]), atol=1e-12
        )
    np.testing.assert_array_equal(out.preserve[0, 1], m.scores[1])
    m.scores[0, 2] += 1
    with pytest.raises(ValueError, match="formula price"):
        core.transport(m, delta, arms=("joint",))


@pytest.mark.parametrize("attack", ["hole", "id", "group", "price", "native", "ion", "site", "ordinal"])
def test_refuse_corrupted_orders_or_missing_inputs(attack):
    m = menu([[1, 2, -1]])
    b = menu([[1, 2, -1]])
    x = ions(1)
    project = projections
    if attack == "hole":
        m.sid[0, 0] = -1
    elif attack == "id":
        m.sid[0, 0] = 2
    elif attack == "group":
        m.groups[0, 0] = 6
    elif attack == "price":
        m.scores[0, 2] = 2
    elif attack == "native":
        m.native[0, 1] += 1
    elif attack == "ion":
        x[:] = 0
    elif attack == "site":

        def project(sids):
            a, p = projections(sids)
            return a[:1], p
    elif attack == "ordinal":
        b.sid[0, 1] = -1
    with pytest.raises(ValueError):
        core.score(None, x, {"orig": m, "alt": b}, project)


def test_tied_answer_with_physical_order_and_empty_support():
    from scripts.discovery import observed_transfer_grade as grade

    m = menu([[1, 2, 4, 5], [1, 2, 4, 5], [-1, -1, -1, -1]])
    prices = np.array([[5.0, 1, 4, 4], [5.0, 3, 5 + 1e-7, 1], [0.0, 0, 0, 0]])
    out = grade.outcome(m, np.array([3, 2, 4]), prices)
    np.testing.assert_allclose(out["rr"], [5 / 12, 0.75, 0.0])
    np.testing.assert_allclose(out["within"], [0.75, 1.0, 0.0])
    np.testing.assert_allclose(out["oracle"], [5 / 12, 0.75, 0.0])
    np.testing.assert_array_equal(out["rank"], [3, 1, 0])
    np.testing.assert_array_equal(out["correct_group"], [False, True, False])


def test_restricted_truth_oracle_and_charged_coverage():
    from scripts.discovery import observed_transfer_grade as grade

    m = menu([[1, 2, 3, 4], [1, 2, 3, 4]])
    z = np.array([[8.0, 2.0, 5.0, 1.0], [5.0, 8.0, 6.0, 1.0]])
    out = grade.outcome(m, np.array([1, 4]), z)
    np.testing.assert_allclose(out["rr"], [1 / 3, 0])
    np.testing.assert_allclose(out["within"], [1 / 2, 0])
    np.testing.assert_allclose(out["oracle"], [1, 0])
    assert out["rr"].mean() == pytest.approx(1 / 6)


def test_count_each_alias_once_and_reject_physical_address_change():
    from scripts.discovery import observed_transfer_grade as grade

    m = menu([[4, 5]])
    m.positions = np.array([[17, 14]])
    labels = SimpleNamespace(offered=[np.array([4])], groups=[np.array([1])], positions=[np.array([17])])
    np.testing.assert_array_equal(grade.target_slots(m, labels), [0])
    labels.positions[0][0] = 19
    with pytest.raises(ValueError, match="address"):
        grade.target_slots(m, labels)
    labels.offered[0] = np.array([4, 5])
    with pytest.raises(ValueError, match="more than one"):
        grade.target_slots(m, labels)


def test_no_visible_test_judge():
    from scripts.discovery import observed_transfer_grade as grade

    pairs = grade.comparisons()
    assert len(set(pairs)) == 45 and (grade.PRIMARY, "evidence") in pairs
    with pytest.raises(ValueError, match="no visible"):
        grade.run("test")
