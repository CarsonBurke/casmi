"""Check the activation interventions directly against unmodified relation forwards."""

import json

import numpy as np
import pytest
import torch

from casmi.v35 import relational
from scripts.v35 import relation_mechanism as probe


def fixture():
    rng = torch.Generator().manual_seed(10)
    x = torch.randn(3, 4, 5, 16, dtype=torch.double, generator=rng)
    g = torch.randn(3, 4, 4, dtype=torch.double, generator=rng)
    w = torch.rand(3, 5, dtype=torch.double, generator=rng)
    valid = torch.ones(3, 4, dtype=torch.bool)
    valid[0, 2] = False
    w[0, 3] = 0
    w[1] = 0
    models, _ = probe.relation_fit.initialize()
    for model in models.values():
        model.double().requires_grad_(False).eval()
    models["recycled"].recycle.weight.normal_(std=0.15, generator=rng)
    return models, (x, g, w, valid)


@pytest.mark.parametrize("arm", probe.ARMS)
def test_interventions_match_forward_with_independent_or_self_only_messages(arm, monkeypatch):
    models, args = fixture()
    model = models[arm]
    _, paths = probe.replay(model, *args)
    valid = args[-1]
    original = relational.exchange
    for name, result in paths.items():
        calls = []

        def patch(a, b, v, ok, live, *, paired, name=name, calls=calls):
            calls.append(paired)

            def run(values, shared):
                return original(a, b, values, ok, live, paired=shared)

            if name == "no_project":
                return torch.zeros_like(v)
            if name == "diagonal":
                # Isolate the outgoing message of each sender j and restore
                # the joint term solely for its own receiving cell i=j.
                total = run(v, False)
                for j in range(v.shape[2]):
                    single = torch.zeros_like(v)
                    single[:, :, j] = v[:, :, j]
                    total[:, :, j] += (run(single, True) - run(single, False))[:, :, j]
                return total
            if name == "independent":
                return run(v, False)
            if name == "independent_first":
                return run(v, len(calls) == 2)
            if name == "independent_last":
                return run(v, len(calls) == 1)
            return run(v, True)

        with monkeypatch.context() as mp:
            mp.setattr(relational, "exchange", patch)
            if name == "no_recycle":
                mp.setattr(model, "arm", "paired")
            expected = model(*args)
        torch.testing.assert_close(result.logits[valid], expected[valid], atol=1e-13, rtol=0)
        assert torch.equal(result.logits[1], paths["native"].logits[1])
    assert not torch.equal(paths["independent"].logits, paths["diagonal"].logits)


def test_centered_power_and_margin_are_invariant_to_common_offsets_and_ignore_padding():
    valid = torch.tensor([[True, True, True, False], [True, True, False, False]])
    x = torch.tensor([[4.0, 3, 2, 800], [4, 4, 0, 8]])
    y = torch.tensor([[4.0, 3, 5, 0], [4, 3, 0, 8]])
    torch.testing.assert_close(probe.power(x, valid), torch.tensor([2.0 / 3, 0]))
    torch.testing.assert_close(probe.power(x, valid), probe.power(x + 24, valid))
    result = probe.movement(x, y + 4, valid)
    assert result["gap"].tolist() == [1, 0]
    assert result["changed"].tolist() == [True, True]
    assert result["strict"].tolist() == [True, False]
    assert result["shift"][0] == 0  # The third option displaced the leader.


def test_sample_retains_whole_rows_and_excludes_short_lists_and_metadata():
    off = np.r_[0, np.repeat([1, 0, 2], [4, 2, 6]).cumsum()]
    source = {
        "start": np.array([0, 4, 6, 12]),
        "ion_off": off,
        "global": np.arange(12),
        "obs": np.arange(16),
        "candidate": object(),
    }
    data, digest = probe.sample(source, 2)
    assert len(digest) == 64 and set(data) == {"start", "ion_off", "global", "obs"}
    np.testing.assert_array_equal(data["start"], [0, 4, 10])
    np.testing.assert_array_equal(data["global"], np.r_[:4, 6:12])
    np.testing.assert_array_equal(data["obs"], source["obs"])
    np.testing.assert_array_equal(np.diff(data["ion_off"]), [1] * 4 + [2] * 6)


def test_summary_includes_zero_ion_acquisitions_and_reconstructs_both_models():
    models, args = fixture()
    data = {k: x.numpy() for k, x in probe.trace(models, args).items()}
    full = probe.summarize(data, np.ones(3, bool))
    empty = probe.summarize(data, np.array([False, True, False]))
    for arm in probe.ARMS:
        assert full[arm]["error"] < 1e-13
        assert full[arm]["activation"]["first.relation"]["cov_rms"] > 0
        assert empty[arm]["activation"]["first.relation"]["ratio"] is None
        assert empty[arm]["paths"]["no_project"]["logit_rms"] == 0
    assert full["recycled"]["paths"]["no_recycle"]["logit_rms"] > 0
    json.dumps([full, empty, probe.parameters(models)], allow_nan=False)
