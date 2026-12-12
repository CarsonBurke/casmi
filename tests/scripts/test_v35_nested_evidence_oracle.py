"""Independent scalar checks of outside-event evidence and supervision."""

import math

import numpy as np
import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from casmi.v35 import nested
from casmi.v35.choice import PeakCompetition
from scripts.v35 import nested_train


def _grid():
    # A singleton without peaks, a tie with internal padding, a strict winner.
    dtype = torch.float64
    valid = torch.tensor([[0, 1, 0, 0], [1, 0, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    x = torch.arange(3 * 4 * 4 * 16, dtype=dtype).view(3, 4, 4, 16).sin()
    g = torch.arange(48, dtype=dtype).view(3, 4, 4).cos()
    w = torch.tensor([[0, 0, 0, 0], [0.2, 0, 0.1, 0.6], [0, 0, 0.8, 0.3]], dtype=dtype)
    logits = torch.tensor([[99, -2, 99, 99], [1, 99, 1, -1], [-3, 2, 99, 99]], dtype=dtype)
    return x.requires_grad_(), g.requires_grad_(), w.requires_grad_(), valid, logits.requires_grad_()


def _per_key(x, g, w, valid, logits):
    winner = logits[valid].max()
    rows = []
    for i in range(len(g)):
        if not valid[i]:
            rows.append(x.new_zeros(38))
            continue
        ions = [j for j in range(len(w)) if w[j] > 0]
        count = intensity = x.new_zeros(16)
        if ions:
            count = sum(x[i, j] for j in ions) / len(ions)
            intensity = sum(x[i, j] * w[j] for j in ions) / sum(w[j] for j in ions)
        rows.append(
            torch.cat(
                [
                    g[i, :1].asinh(),
                    g[i, 1:],
                    logits[i : i + 1].asinh(),
                    (logits[i : i + 1] - winner).asinh(),
                    count,
                    intensity,
                ]
            )
        )
    return torch.stack(rows)


def _odds(model, rows, summary):
    def affine(layer, vector):
        return layer.weight @ vector + layer.bias

    def activate(z):
        return z * z.sigmoid()

    vectors = []
    for row in rows:
        h = activate(affine(model.encode[0], row[:4] if summary else row))
        vectors.append(activate(affine(model.encode[2], h)))
    importance = [(model.vote.weight[0] @ v).exp() for v in vectors]
    average = sum(vectors) / len(vectors)
    peak = torch.stack(vectors).amax(0)
    soft = sum(v * a for v, a in zip(vectors, importance, strict=True)) / sum(importance)
    length = rows.new_tensor([math.log1p(len(rows))])
    h = activate(affine(model.read[0], torch.cat([average, peak, soft, length])))
    return affine(model.read[2], h)[0]


@pytest.mark.parametrize("arm", ["hard", "nested", "summary"])
def test_visible_evidence_and_gradients_against_single_scan_likelihood(arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(15)
        model = nested.Outside(arm, width=5).double()
    x, g, w, valid, s = _grid()
    features = nested.evidence(x, g, w, valid, s)
    rows = torch.stack([_per_key(*scan) for scan in zip(x, g, w, valid, s, strict=True)])
    torch.testing.assert_close(features, rows, atol=1e-13, rtol=1e-13)
    logit = model(features, valid)
    literal = torch.stack(
        [_odds(model, row[v], arm == "summary") for row, v in zip(rows, valid, strict=True)]
    )
    torch.testing.assert_close(logit, literal, atol=1e-13, rtol=1e-13)

    # Full pair picks the hidden slot, six-way picks the last visible slot,
    # four-way picks the first hidden slot. Each contributes once.
    target = logit.new_tensor([1, 0, 1])
    if arm == "nested":
        target = (target + logit.new_tensor([0.1, 0.8, 0.5])) / 2
    batch = nested_train.Batch(
        features, valid, logit.new_tensor([1, 0, 1]), logit.new_tensor([0.1, 0.8, 0.5])
    )
    loss = binary_cross_entropy_with_logits(logit, nested_train.labels(batch, arm))
    p = literal.sigmoid()
    reference = -(target * p.log() + (1 - target) * (-p).log1p()).mean()
    variables = (x, g, w, s, *model.parameters())
    actual = torch.autograd.grad(loss, variables)
    expected = torch.autograd.grad(reference, variables, allow_unused=True)
    for variable, a, b in zip(variables, actual, expected, strict=True):
        # Peak padding is a discrete mask, not an intensity parameter.
        live = w > 0 if variable is w else Ellipsis
        torch.testing.assert_close(
            a[live], (torch.zeros_like(a) if b is None else b)[live], atol=1e-13, rtol=1e-12
        )


def test_stopped_teacher_is_mass_of_hidden_valid_keys_with_ties_and_extreme_offsets():
    logits = torch.tensor(
        [
            [math.log(9), 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, math.log(4), math.log(4), math.log(4)],
            [1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.float64,
    )
    valid = torch.tensor(
        [[1, 0, 0, 1, 0, 0, 0], [1, 1, 0, 1, 1, 1, 1], [0, 1, 1, 0, 1, 0, 1]], dtype=torch.bool
    )
    logits = (logits + torch.tensor([[800.0], [-900.0], [1234.0]])).masked_fill(~valid, torch.nan)
    soft = nested.withheld_probability(logits.requires_grad_(), valid)
    assert not soft.requires_grad
    torch.testing.assert_close(soft, soft.new_tensor([0.1, 0.8, 0.5]), atol=1e-13, rtol=1e-13)


def test_hidden_rival_changes_teacher_without_changing_student():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(87)
        teacher = PeakCompetition("full").double()
        student = nested.Outside("nested")
    full = dict(start=np.array([0, 4]), ion_off=np.arange(5) * 2, obs=np.ones((8, 16), np.float32))
    full["global"] = np.zeros((4, 4), np.float32)

    def predict(strength, truth):
        full["global"][2:, 0] = strength
        full["obs"][4:, 7] = int(strength > 0)
        full["target"] = np.array([truth])
        (batch,) = nested_train.prepare(full, teacher, "cpu")
        return batch, student(batch.features, batch.valid)

    weak, a = predict(-10, 2)
    strong, b = predict(10, 1)
    assert weak.coarse.item() < 0.001 and strong.coarse.item() > 0.999
    assert weak.absent.item() == 1 and strong.absent.item() == 0
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    # The hard answer is decisive at the neutral logit, even against a confident teacher.
    for row, direction in ((weak, -1), (strong, 1)):
        odds = torch.zeros(1, requires_grad=True)
        loss = binary_cross_entropy_with_logits(odds, nested_train.labels(row, "nested"))
        assert torch.autograd.grad(loss, odds)[0].item() * direction > 0


def test_tied_visible_winners_allow_independent_key_and_peak_permutations():
    x, g, w, valid, s = _grid()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        model = nested.Outside("nested").double()
    truth = model(nested.evidence(x, g, w, valid, s), valid)
    index = [1, 3, 2, 0]
    peaks = [2, 0, 3, 1]
    ok = valid[:, index]
    moved = nested.evidence(x[:, index][:, :, peaks], g[:, index], w[:, peaks], ok, s[:, index])
    actual = model(moved, ok)
    torch.testing.assert_close(actual, truth, atol=1e-13, rtol=1e-13)
    leaves = (x, g, w, s)
    baseline = torch.autograd.grad(truth.sum(), leaves)
    for a, b in zip(torch.autograd.grad(actual.sum(), leaves), baseline, strict=True):
        torch.testing.assert_close(a, b, atol=1e-13, rtol=1e-12)
