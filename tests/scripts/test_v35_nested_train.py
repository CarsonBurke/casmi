import numpy as np
import pytest
import torch

from casmi.v35 import nested
from scripts.v35 import nested_train as tr


class Teacher(torch.nn.Module):
    def forward(self, x, g, w, valid):
        return g[..., 0].masked_fill(~valid, -torch.inf)


def fixture():
    width = np.array([2, 10, 4, 2, 6, 4])
    n = width.sum()
    g = np.zeros((n, 4), dtype=np.float32)
    g[:, 0] = np.arange(n) * 0.125
    k = np.repeat([0, 3, 1, 1, 3, 1], width)
    obs = np.ones((k.sum(), 16), np.float32)
    obs[:, 7] = 0.5
    return {
        "start": np.r_[0, width.cumsum()],
        "target": np.array([0, 8, 1, 1, 3, 0]),
        "global": g,
        "ion_off": np.r_[0, k.cumsum()],
        "obs": obs,
    }


def test_rebucket_scatters_teacher_and_event_to_same_query():
    raw = fixture()
    batches = tr.prepare(raw, Teacher(), "cpu")
    rows = 0
    for batch in batches:
        assert not batch.coarse.requires_grad
        origin = (batch.features[:, 0, 0].sinh() * 8).round().long().numpy()
        for i, start in enumerate(origin):
            q = np.searchsorted(raw["start"], start)
            stop = raw["start"][q + 1]
            w = stop - start
            p = np.exp(raw["global"][start:stop, 0].astype(float))
            hidden = p[w // 2 :].sum() / p.sum()
            assert batch.valid[i].sum() == w // 2
            assert batch.coarse[i].item() == pytest.approx(hidden)
            y = float(raw["target"][q] >= w // 2)
            for name in nested.ARMS:
                want = (y + hidden) * 0.5 if name == "nested" else y
                assert tr.labels(batch, name)[i].item() == pytest.approx(want)
            rows += 1
    assert rows == 6


def test_hidden_competitors_change_supervision_only():
    raw = fixture()
    before = tr.prepare(raw, Teacher(), "cpu")
    for lo, hi in zip(raw["start"][:-1], raw["start"][1:], strict=True):
        middle = (lo + hi) // 2
        raw["global"][middle:hi, 0] += 10
        raw["obs"][raw["ion_off"][middle] : raw["ion_off"][hi]] = 1e3
    after = tr.prepare(raw, Teacher(), "cpu")
    for a, b in zip(before, after, strict=True):
        assert torch.equal(a.features, b.features)
        assert torch.equal(a.absent, b.absent)
        assert (a.coarse < b.coarse).all()


def test_wrong_target_or_recipe_rejected():
    raw = fixture()
    raw["target"][2] = -1
    with pytest.raises(ValueError):
        tr.prepare(raw, Teacher(), "cpu")
    with pytest.raises(ValueError):
        tr.labels(None, "other")


def test_hard_and_distilled_share_parameters_and_learn_on_cpu():
    batches = tr.prepare(fixture(), Teacher(), "cpu")
    assert "nested_train.py" in tr.sources()
    models = {}
    for arm in nested.ARMS:
        net, loss = tr.fit(batches, arm, "cpu", epochs=2)
        assert np.isfinite(loss).all()
        models[arm] = net
    assert models["summary"].channels == 4
    assert any(
        not torch.equal(a, b)
        for a, b in zip(models["hard"].parameters(), models["nested"].parameters(), strict=True)
    )


def test_authenticate_before_loading_weights(tmp_path):
    path = tmp_path / "state.pt"
    path.write_bytes(b"not weights")
    with pytest.raises(ValueError, match="authentication"):
        tr.weights(path, "0" * 64)
