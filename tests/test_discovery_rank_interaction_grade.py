"""Synthetic split replay and one production-width integration check. No archive reads."""

from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
from test_discovery_common_choice_grade_integration import projection
from test_discovery_rank_objective_grade import two_axes
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import common_choice, rank_interaction
from scripts.discovery import rank_interaction_grade as judge


def test_wrong_arm_or_wrong_base_projection_rejected():
    with pytest.raises(ValueError, match="wrong interactions"):
        judge.Native(SimpleNamespace(PRIMARY="oracle"))
    x = {key: np.zeros((3, n)) for key, n in zip(judge.ARMS, (29, 30, 464, 49, 69), strict=True)}
    model = SimpleNamespace(PRIMARY="isomers", ARMS=judge.ARMS, PAIRS=judge.PAIRS)
    native = judge.Native(model)
    model.design = lambda menu, tape, raw: SimpleNamespace(x=x)
    menu = SimpleNamespace(owner=np.arange(3))
    native.design(menu, None, {"v8": object()})
    x["one_product"][0, 0] = 1.0
    with pytest.raises(ValueError, match="different base"):
        native.design(menu, None, {"v8": object()})


def test_only_fourteen_contrasts_and_exact_frozen_control_reproduction():
    historical, *args = two_axes()

    def fit(*data):
        prices, details = historical.fit_partition(*data)
        return {k: prices["full" if k == "isomers" else "conditional"] for k in judge.ARMS}, details

    paired = judge.grade(SimpleNamespace(ARMS=judge.ARMS, fit_partition=fit), *args)
    assert len(paired["paired"]["contrasts"]) == 14
    assert "simultaneous95" in paired["paired"]["contrasts"][judge.PRIMARY]["exact"]
    for detail in paired["splits"].values():
        row = detail["loss"]["exact"]
        for arm in judge.ARMS:
            assert row["arms"][arm]["rr"] == pytest.approx(detail["same_formula_exact"][arm])
    print(usage.process())


@pytest.mark.slow(reason="One complete production-width quadratic synthetic fit")
def test_interaction_control_matches_historical_fit_bitwise():
    payload, labels = projection(720)
    menu, tape, both = payload
    signature = judge.prior.freeze(payload)
    train = np.arange(len(menu.start)) < 620
    y = labels & train[menu.owner]
    train.flags.writeable = y.flags.writeable = False
    with threadpool_limits(limits=1):
        begin = perf_counter()
        design = judge.Native(rank_interaction).design(*payload)
        digest = judge.prior.freeze(design)
        before = perf_counter()
        z, diagnostics = rank_interaction.fit_partition(design, train, y)
        end = perf_counter()
        base = common_choice.design(menu, tape, both["v8"])
        expected, stats = common_choice.fit_partition(base, train, y)
    assert diagnostics["conditional"] == stats["conditional"]
    np.testing.assert_array_equal(z["conditional"], expected["conditional"])
    assert judge.prior.freeze(payload) == signature and judge.prior.freeze(design) == digest
    assert set(z) == set(judge.ARMS)
    for scores in z.values():
        assert scores.shape == y.shape and scores.dtype == np.float64 and np.isfinite(scores).all()
        mask = np.isfinite(menu.fallback)
        np.testing.assert_array_equal(scores[mask], menu.fallback[mask])
    print(dict(cost=usage.process(), design_s=before - begin, fit_s=end - before))
