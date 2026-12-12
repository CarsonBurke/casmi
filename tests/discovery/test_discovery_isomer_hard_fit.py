from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import isomer_hard_fit as fit


def sample():
    population = np.array([0, 1, 16, 17, 31, 32, 33, 112, 8096, 43743], np.int64)
    total = np.minimum(population, 32)
    hard = np.minimum(population, 16).astype(np.int32)
    off = np.r_[0, total.cumsum()]
    weights = np.zeros(off[-1], dtype=np.float32)
    for i in range(len(total)):
        if total[i] > hard[i]:
            weights[off[i] + hard[i] : off[i + 1]] = np.log((population[i] - hard[i]) / (total[i] - hard[i]))
    return SimpleNamespace(
        population=population,
        off=off,
        hard_count=hard,
        log_weight=weights,
        owners=np.arange(10),
        group=np.arange(10),
        bits=np.zeros((off[-1], 1152), dtype=np.uint8),
        binding={},
    )


def test_matched_addresses_and_mass_only_change_weighting():
    bank = sample()
    flat, report = fit.proposal(bank)
    assert flat.bits is bank.bits and flat.off is bank.off and flat.binding is bank.binding
    assert report["stratified"] != report["hard"]
    assert report["different"] == 4 * 32
    for group, m in enumerate(bank.population):
        sl = slice(bank.off[group], bank.off[group + 1])
        np.testing.assert_allclose(np.exp(flat.log_weight[group]) * min(m, 32), m, rtol=1.0e-6)
        np.testing.assert_allclose(np.exp(bank.log_weight[sl]).sum(), m, rtol=1.0e-6)
        assert (bank.log_weight[sl][:16] == 0).all()


@pytest.mark.parametrize("bad", ["tail", "head", "count", "layout"])
def test_invalid_sampling_fails_before_training(bad):
    b = sample()
    if bad == "tail":
        b.log_weight[-1] = 0.0
    if bad == "head":
        b.log_weight[0] = 1.0
    if bad == "count":
        b.hard_count[-1] += 1
    if bad == "layout":
        b.off[-1] -= 1
    with pytest.raises(ValueError, match="support|weights"):
        fit.proposal(b)


def test_worker_requires_source_pin_and_fit_only_route(monkeypatch):
    import sys

    from scripts.discovery import fit_projection, fit_worker

    def forbidden(*args, **kwargs):
        raise AssertionError("whole-TRAIN route opened in worker")

    monkeypatch.setattr(fit.panel_nested, "Plan", forbidden)
    monkeypatch.setattr(fit.data, "fitting", forbidden)
    monkeypatch.setattr(fit.data, "receiver", forbidden)
    projected = object()
    state = {"fit_projection": "fake"}
    source = fit.contract_digest(state)
    reports = []
    monkeypatch.setattr(fit, "contract", lambda: state)
    monkeypatch.setattr(fit_projection, "load", lambda: projected)
    monkeypatch.setattr(fit_worker, "publish", lambda fd, w, r: reports.append((fd, w, r)))
    monkeypatch.setattr(fit, "run", lambda data: ({"a": data}, {"contract": state}))
    monkeypatch.setattr(sys, "argv", ["driver", "worker", "--sources", source, "--out-fd", "11"])
    fit.main()
    assert reports == [(11, {"a": projected}, {"contract": state})]
    with pytest.raises(ValueError, match="worker inputs"):
        fit.worker("different", 11)
    with pytest.raises(ValueError, match="model output"):
        fit.worker(source, 1)
    assert len(reports) == 1
