"""Synthetic, production-width menu for the trainer-to-external-judge boundary."""

import json
from time import perf_counter

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import choice_model, common_choice
from scripts.discovery import common_choice_grade as judge


def projection(n):
    rng = np.random.default_rng(20261211)
    sizes = np.full(n, 41)
    sizes[-1] = 25
    start = sizes.cumsum() - sizes
    owner = np.repeat(np.arange(n), sizes)
    slot = np.arange(len(owner)) - start[owner]
    shared = (slot >= 25) & (slot < 28)
    novel = slot >= 28
    rank = np.where(shared | novel, 1 + (slot * 7 + owner) % 16, 1)
    base = np.zeros((len(slot), 16))
    base[:, 0] = -np.log(np.where(novel, 1, 1 + slot))
    base[:, 1] = -np.log1p(np.where(novel, 0, slot / 3))
    base[:, 2] = novel
    base[:, 3] = -novel.astype(float) * np.log(rank)
    base[:, 4] = shared
    base[:, 5] = -shared.astype(float) * np.log(rank)

    def centered(v):
        return v - np.maximum.reduceat(v, start)[owner]

    inv = rng.normal(size=(len(slot), 4)) - 0.05 * slot[:, None]
    base[:, 6:10] = 0.5 * np.arcsinh(centered(inv))
    physics = np.where(novel[:, None], -np.inf, rng.normal(size=(len(slot), 3)))
    base[:, 10:13] = np.where(novel[:, None], 0.0, 0.5 * np.arcsinh(centered(physics)))
    base[:, 13] = novel * base[:, 6]
    base[:, 14] = shared * base[:, 6]
    base[:, 15] = shared * base[:, 10]
    outside = np.column_stack([np.ones(n), rng.random((n, 2))])
    fallback = np.where(owner == n - 1, -slot.astype(float), np.nan)
    simple = choice_model.Menu(owner, start, {"direct": base}, {"direct": outside}, fallback)

    length = rng.integers(8, 92, len(owner))
    length[::223] = 0
    atoms = np.zeros((len(slot), 16), np.int16)
    atoms[:, 0] = 10 + (owner % 29)
    atoms[:, 1] = 5 + slot % 3
    atoms[length == 0] = 0
    atoms[0, 0] = 7  # Unsupported spelling, known composition
    tape = {
        k: np.where(length, -rng.gamma(3.0, 1.0, len(owner)) * length * 0.06, np.nan).astype(np.float32)
        for k in ("native", "free", "prior")
    }
    tape["length"] = length
    menu = judge.numerical_menu(simple, tape)
    del tape["prior"]
    tape["formula"] = atoms

    def raw():
        forward = rng.normal(-14.0, 3.0, len(owner)).astype(np.float32)
        residual = rng.normal(0.0, 1.0, len(owner)).astype(np.float32)
        return dict(
            log_L_E=(forward + residual).astype(float),
            delta_ll_E=residual.astype(float),
            ll_fwd=forward.astype(float),
        )

    measurements = dict(v8=raw(), v10_48=raw())
    pos = rng.choice([0, 1, 2, 5, 25, 26, 28, -1], size=n, p=[0.50, 0.10, 0.04, 0.04, 0.14, 0.08, 0.04, 0.06])
    truth = slot == pos[owner]
    return (menu, tape, measurements), truth


@pytest.mark.slow(reason="One paired synthetic cost and projection check at the width of the real shortlist")
def test_integrated_fit_and_receipt_on_synthetic_shortlists():
    payload, labels = projection(720)
    menu, tape, _ = payload
    train = np.arange(len(menu.start)) < 620
    truth = labels & train[menu.owner]
    train.flags.writeable = truth.flags.writeable = False
    signature = judge.freeze(payload)
    model = judge.Matched(common_choice)
    with threadpool_limits(limits=1):
        begin = perf_counter()
        design = model.design(*payload)
        fingerprint = judge.freeze(design)
        before = perf_counter()
        z, stats = model.fit_partition(design, train, truth)
        after = perf_counter()
    assert judge.freeze(payload) == signature and judge.freeze(design) == fingerprint
    assert len(z) == 11 and set(z) == set(model.ARMS)
    assert (tape["length"] == 0).sum() > 50
    for values in z.values():
        assert values.shape == menu.owner.shape and values.dtype == np.float64 and np.isfinite(values).all()
        fallback = np.isfinite(menu.fallback)
        np.testing.assert_array_equal(values[fallback], menu.fallback[fallback])
    assert json.dumps(stats, allow_nan=False)
    print(dict(process=usage.process(), design_s=before - begin, paired_s=after - before))
