"""CPU parity and input isolation for the live four-arm scorer, using generated tensors only."""

import hashlib
import io

import numpy as np
import pytest
import torch

from casmi.v35.choice import ARMS, PeakCompetition
from scripts.v35 import issue, live_model


def weights():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        return {arm: PeakCompetition(arm).state_dict() for arm in ARMS}


def serialize(state):
    buf = io.BytesIO()
    torch.save(state, buf)
    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


def grid(widths, counts):
    rng = np.random.default_rng(35)
    start = np.r_[0, np.cumsum(widths, dtype=np.int64)]
    off = np.r_[0, np.repeat(counts, np.asarray(widths, dtype=np.int64)).cumsum(dtype=np.int64)]
    g = rng.standard_normal((start[-1], 4), dtype=np.float32)
    obs = rng.random((off[-1], 16), dtype=np.float32)
    obs[:, 0] = 1
    obs[:, 6] = 0
    obs[:, 14:] = np.repeat(g[:, 1::-1], np.diff(off), axis=0)
    for i, n in enumerate(counts):
        if n:
            obs[off[start[i]] : off[start[i + 1]], 7] = np.tile(rng.random(n, dtype=np.float32), widths[i])
    return {"start": start, "ion_off": off, "obs": obs, "global": g}


@pytest.fixture(scope="module")
def models():
    return live_model.load(*serialize(weights()), device="cpu")


@pytest.mark.parametrize(
    ("widths", "counts"),
    [
        ([3, 4, 42, 2, 1, 5], [4, 3, 1, 0, 2, 48]),
        ([2] * 1025, [0] * 1025),  # Multiple batches, including a global-only tail batch.
    ],
    ids=["ragged", "empty-peaks"],
)
def test_same_weights_and_exact_cpu_scores_as_signed_issue(widths, counts):
    state = weights()
    original = {}
    for arm, tensors in state.items():
        model = PeakCompetition(arm)
        model.load_state_dict(tensors, strict=True)
        original[arm] = model.double().eval()
    rng = torch.random.get_rng_state()
    actual = live_model.load(*serialize(state), device=torch.device("cpu"))
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert tuple(actual) == ARMS
    for model in actual.values():
        assert not model.training
        assert all(p.dtype == torch.float64 and not p.requires_grad for p in model.parameters())
    data = grid(widths, counts)
    before = {key: a.copy() for key, a in data.items()}
    reference = issue.score(original, data, "cpu")
    output = live_model.score(actual, data, "cpu")
    assert tuple(output) == tuple(reference) == ARMS
    for arm, values in output.items():
        assert values.dtype == np.float64 and values.shape == (sum(widths),)
        assert values.tobytes() == reference[arm].tobytes()
    for key in before:
        np.testing.assert_array_equal(data[key], before[key])


def test_empty_roster_has_no_votes(models):
    scores = live_model.score(models, grid([], []), "cpu")
    assert tuple(scores) == ARMS
    assert all(x.dtype == np.float64 and x.shape == (0,) for x in scores.values())


def test_check_digest_before_tensor_only_loading(monkeypatch):
    raw, pin = serialize(weights())
    decode = torch.load
    calls = []

    def checked(f, **kwargs):
        calls.append(kwargs)
        return decode(f, **kwargs)

    monkeypatch.setattr(torch, "load", checked)
    for bad in (raw[:-1], bytearray(raw)):
        with pytest.raises(ValueError, match="digest"):
            live_model.load(bad, pin, "cpu")
    assert not calls
    live_model.load(raw, pin, "cpu")
    assert calls == [{"weights_only": True, "map_location": "cpu"}]


def test_reject_unexpected_arms_and_state_fields():
    state = weights()
    for packet in (dict(reversed(state.items())), {"unary": state["unary"]}, state | {"target": 0}):
        with pytest.raises(ValueError, match="roster"):
            live_model.load(*serialize(packet), device="cpu")
    state["full"]["junk"] = torch.ones(1)
    with pytest.raises(ValueError, match="fields"):
        live_model.load(*serialize(state), device="cpu")
    del state["full"]["junk"], state["full"]["local.bias"]
    with pytest.raises(ValueError, match="fields"):
        live_model.load(*serialize(state), device="cpu")


def test_reject_noncanonical_weights_even_if_pinned():
    state = weights()
    a = state["unary"]["local.weight"]
    for bad in (a.double(), a[:1], a.T, a * float("inf"), a.clone().requires_grad_(), None):
        state["unary"]["local.weight"] = bad
        with pytest.raises(ValueError, match="tensor"):
            live_model.load(*serialize(state), device="cpu")


def test_model_only_predicts_complete_physical_slates(models):
    data = grid([2], [2])
    with pytest.raises(ValueError, match="models"):
        live_model.score(dict(models, full=models["pooled"]), data, "cpu")
    for key in ("target", "owner", "prior", "score", "mask"):
        with pytest.raises(ValueError, match="fields"):
            live_model.score(models, data | {key: np.array([0])}, "cpu")
    with pytest.raises(ValueError, match="1 to 42"):
        live_model.score(models, grid([43], [1]), "cpu")
    with pytest.raises(ValueError, match="0 to 48"):
        live_model.score(models, grid([1], [49]), "cpu")
    with pytest.raises(ValueError, match="equal counts"):
        live_model.score(models, data | {"ion_off": np.array([0, 1, 4])}, "cpu")
    for key in ("obs", "global"):
        with pytest.raises(ValueError, match="matrix"):
            live_model.score(models, data | {key: data[key].astype(np.float64)}, "cpu")
        forged = data[key].copy()
        forged[-1, 0] = np.nan
        with pytest.raises(ValueError, match="Nonfinite"):
            live_model.score(models, data | {key: forged}, "cpu")
