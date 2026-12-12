"""Validate 37958 baseline parity on production-width synthetic menus only."""

import json
from time import perf_counter

import numpy as np
import pytest
from test_discovery_common_choice_grade_integration import projection
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import common_choice, common_e_neutral, rank_objective, rival_ions
from scripts.discovery import rank_objective_grade as judge


@pytest.mark.slow(reason="One full synthetic solve through the RR surrogate and the frozen control")
def test_v8_boundary_cost_and_frozen_conditional(monkeypatch):
    payload, labels = projection(720)
    menu, tape, archive = payload
    raw = archive["v8"]
    train = np.arange(len(menu.start)) < 620
    truth = labels & train[menu.owner]
    train.flags.writeable = truth.flags.writeable = False
    neutral = dict(raw)
    neutral["log_L_E"] = raw["ll_fwd"]
    neutral["delta_ll_E"] = np.zeros_like(raw["ll_fwd"])
    ions = np.random.default_rng(91).normal(size=(len(menu.owner), len(rival_ions.NAMES)))

    def measurements(menu_in, tape_in, raw_in):
        assert menu_in is menu and tape_in is tape and raw_in is raw
        return ions, rival_ions.NAMES

    def neutral_control(pin):
        assert pin == judge.NEUTRAL
        return neutral

    monkeypatch.setattr(rival_ions, "features", measurements)
    monkeypatch.setattr(common_e_neutral, "load", neutral_control)
    signature = judge.prior.freeze(payload)
    with threadpool_limits(limits=1):
        before = perf_counter()
        data = judge.Native(rank_objective).design(*payload)
        fingerprint = judge.prior.freeze(data)
        start = perf_counter()
        z, stats = rank_objective.fit_partition(data, train, truth)
        end = perf_counter()
        control = common_choice.design(menu, tape, raw)
        reference, reference_stats = common_choice.fit_partition(control, train, truth)
    assert judge.prior.freeze(payload) == signature and judge.prior.freeze(data) == fingerprint
    assert stats["conditional"] == reference_stats["conditional"]
    np.testing.assert_array_equal(z["conditional"], reference["conditional"])
    assert set(z) == set(judge.ARMS)
    for values in z.values():
        assert values.shape == menu.owner.shape and values.dtype == np.float64 and np.isfinite(values).all()
        fallback = np.isfinite(menu.fallback)
        np.testing.assert_array_equal(values[fallback], menu.fallback[fallback])
    assert json.dumps(stats, allow_nan=False)
    print(dict(process=usage.process(), design_s=start - before, fit_s=end - start))
