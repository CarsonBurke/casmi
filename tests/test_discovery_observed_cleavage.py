from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_cleavage as core
from scripts.discovery.observed_bridge_channel import Conditional


def test_effect_mass_preserved_per_owner_formula():
    groups = np.array([[3, 4, 3, -1], [4, 4, 4, 5], [-1, -1, -1, -1]])
    price = np.array([[1.0, -2.0, 0.8, 0.0], [4.0, 5.0, 1.0, 1.1], [0.0, 0.0, 0.0, 0.0]])
    delta = np.stack([np.arange(12).reshape(groups.shape) * 0.5 + i for i in range(3)]).astype(np.float32)
    delta[:, groups < 0] = 0
    out = core.applied(price, groups, delta)
    assert np.array_equal(out.cross, delta + price)
    assert np.array_equal(out.preserve[:, 0, 1], [-2] * 3)
    assert not out.preserve[:, 2].any()
    for row, group in ((0, 3), (1, 4), (1, 5)):
        slot = groups[row] == group
        old = np.exp(price[row, slot]).sum()
        assert np.allclose(np.exp(out.preserve[:, row, slot]).sum(1), old, atol=1e-12, rtol=0)
        assert np.array_equal(out.preserve[:, row, slot].argmax(1), out.cross[:, row, slot].argmax(1))


def test_virtual_owner_restoration():
    raw = SimpleNamespace(index=np.array([[3, 4, 0], [3, 0, 0], [0, 0, 0]]))
    v = Conditional(
        raw,
        np.array([1, 0, 0]),
        np.array([[3, -1], [1, -1], [0, -1]]),
        np.array([[3, 0], [4, 0], [3, 0]]),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    effect = np.zeros((3, 3, 2), np.float32)
    effect[:, :, 0] = np.array([3, 2, 1])
    out = core.restore(raw, v, effect)
    assert out.shape == (3, 3, 3)
    assert out[1].tolist() == [[1, 2, 0], [3, 0, 0], [0, 0, 0]]
    v.owner[0] = 0
    with pytest.raises(ValueError, match="physical or owner"):
        core.restore(raw, v, effect)


def test_padding_nonzero_fails():
    x = SimpleNamespace(index=np.array([[1, 0]]))
    with pytest.raises(ValueError, match="bad physical"):
        core.restore(x, x, np.ones((3, 1, 2), np.float32))


def test_changed_released_base_fails():
    raw = SimpleNamespace(index=np.array([[1, 0]]), scores=np.array([[3.0, 0.0]]), groups=np.array([[4, -1]]))
    delta = np.array([[[1, 0]], [[2, 0]], [[3, 0]]], np.float32)
    signed = SimpleNamespace(arms=("transfer", "provenance", "joint"), delta=delta, cross=delta + raw.scores)
    assert core.bases(raw, signed).tolist() == [[[4.0, 0.0]], [[6.0, 0.0]]]
    signed.cross[0, 0, 0] = 1.0
    with pytest.raises(ValueError, match="changed base"):
        core.bases(raw, signed)


def test_expanded_axes():
    result = core.Result(
        np.array([[4, -1]]), np.array([[[4.0, 0.0]], [[6.0, 0.0]]]), np.zeros((3, 3, 1, 2), np.float32)
    )
    values = dict(result.prices())
    assert len(values) == 38
    for name, price in values.items():
        assert np.array_equal(price, values[name.split(".")[0]])
