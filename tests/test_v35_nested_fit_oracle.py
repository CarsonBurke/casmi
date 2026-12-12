"""Numerical checks for the nested trainer, using only synthetic CPU examples."""

import math

import numpy as np
import pytest
import torch

from scripts.v35 import nested_train as trainer


def _ragged_batches():
    # Unequal numbers of questions, multiple widths in two batches, a short
    # final batch, and a high-leverage singleton to exercise global clipping.
    specs = [
        ([1, 2, 1], [0.5, -1.0, 0.0], [1, 0, 0], [0.1, 0.8, 0.4]),
        ([5], [25.0], [1], [0.9]),
        ([3, 4], [0.25, 0.5], [0, 1], [0.2, 0.3]),
    ]
    for widths, value, hard, soft in specs:
        valid = torch.arange(max(widths))[None, :] < torch.tensor(widths)[:, None]
        x = torch.zeros((*valid.shape, 38), dtype=torch.double)
        x[..., 0] = torch.tensor(value)[:, None]
        x[..., 1] = 1.0
        x[~valid] = 1e5
        yield trainer.Batch(
            x, valid, torch.tensor(hard, dtype=torch.double), torch.tensor(soft, dtype=torch.double)
        )


class Probe(torch.nn.Module):
    """Expose the logit adjoint before clipping and each parameter state before the update."""

    def __init__(self, arm):
        super().__init__()
        self.beta = torch.nn.Parameter(torch.randn(2, dtype=torch.double) * 0.01)
        self.inputs = []
        self.before = []
        self.adjoint = []

    def forward(self, features, valid):
        self.inputs.append(features)
        self.before.append(self.beta.detach().numpy().copy())
        logits = features[:, 0, :2] @ self.beta
        logits.register_hook(lambda g: self.adjoint.append(g.numpy().copy()))
        return logits


@pytest.mark.parametrize("arm", ["hard", "nested", "summary"])
def test_independent_adamw_trajectory_on_uneven_batches(monkeypatch, arm):
    batches = list(_ragged_batches())
    monkeypatch.setattr(trainer.nested, "Outside", Probe)
    with torch.random.fork_rng(devices=[]):
        model, history = trainer.fit(batches, arm, "cpu", epochs=4)
    init = torch.Generator().manual_seed(421)
    beta = torch.randn(2, generator=init, dtype=torch.double).numpy() * 0.01
    first = np.zeros(2)
    second = np.zeros(2)
    step = 0
    clipped = set()
    order = np.random.default_rng(191)
    for epoch in range(4):
        lr = 0.0003 + 0.0027 * (1 + math.cos(math.pi * epoch / 4)) / 2
        total = 0.0
        for index in order.permutation(3):
            batch = batches[index]
            assert model.inputs[step] is batch.features
            np.testing.assert_allclose(model.before[step], beta, atol=1e-12, rtol=1e-11)
            x = batch.features[:, 0, :2].numpy()
            y = batch.absent.numpy()
            if arm == "nested":
                y = (y + batch.coarse.numpy()) / 2
            prediction = x @ beta
            total += (np.logaddexp(0, prediction) - y * prediction).sum()
            # Six questions in three updates. Every logit gets the same factor,
            # including the wide singleton, regardless of its bucket or label.
            adj = (1.0 / (1.0 + np.exp(-prediction)) - y) * (3.0 / 6)
            np.testing.assert_allclose(model.adjoint[step], adj, atol=1e-12, rtol=1e-11)
            grad = x.T @ adj
            norm = np.linalg.norm(grad)
            clipped.add(norm > 2.0)
            grad *= min(1.0, 2.0 / (norm + 1e-6))
            step += 1
            first = 0.9 * first + 0.1 * grad
            second = 0.999 * second + 0.001 * grad**2
            direction = (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
            beta = beta * (1 - 0.025 * lr) - lr * direction
        # The trainer records a float32 sum before dividing by the six owners.
        assert history[epoch] == pytest.approx(total / 6, abs=2e-7)
    assert clipped == {False, True}
    assert len(model.inputs) == len(model.adjoint) == 12
    assert not model.training
    np.testing.assert_allclose(model.beta.detach().numpy(), beta, atol=1e-12, rtol=1e-11)


def test_actual_heads_match_bitwise_when_supervision_matches():
    batches = [
        b._replace(features=b.features.float(), absent=b.absent.float(), coarse=b.absent.float().clone())
        for b in _ragged_batches()
    ]
    with torch.random.fork_rng(devices=[]):
        hard, history = trainer.fit(batches, "hard", "cpu", epochs=2)
        torch.randn(19)  # A previous fit or unrelated CPU operation cannot advance the paired start.
        nested, other = trainer.fit(batches, "nested", "cpu", epochs=2)
    assert history == other
    assert hard.state_dict().keys() == nested.state_dict().keys()
    for k, param in hard.state_dict().items():
        assert torch.equal(param, nested.state_dict()[k])


class TrainableTeacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(0.75))

    def forward(self, x, g, w, valid):
        return (self.gain * g[..., 0]).masked_fill(~valid, -torch.inf)


def test_target_crossing_the_visibility_boundary_only_changes_event_label():
    width = np.array([4, 2, 6, 8, 4])
    scores = np.zeros((width.sum(), 4), dtype=np.float32)
    scores[:, 0] = np.arange(len(scores)) / 10
    grid = {
        "start": np.r_[0, width.cumsum()],
        "global": scores,
        "ion_off": np.zeros(len(scores) + 1, dtype=np.int64),
        "obs": np.empty((0, 16), np.float32),
    }
    teacher = TrainableTeacher()
    visible = trainer.prepare(dict(grid, target=width // 2 - 1), teacher, "cpu")
    hidden = trainer.prepare(dict(grid, target=width // 2), teacher, "cpu")
    for a, b in zip(visible, hidden, strict=True):
        assert torch.equal(a.features, b.features)
        assert torch.equal(a.valid, b.valid)
        assert torch.equal(a.coarse, b.coarse)
        assert not a.absent.any() and b.absent.all()
        assert not b.features.requires_grad and not b.coarse.requires_grad
        diff = trainer.labels(b, "nested") - trainer.labels(a, "nested")
        torch.testing.assert_close(diff, torch.full_like(diff, 0.5))
    assert teacher.gain.requires_grad
    with torch.random.fork_rng(devices=[]):
        trainer.fit(hidden, "nested", "cpu", epochs=2)
    assert teacher.gain.grad is None
    assert teacher.gain.item() == 0.75
