"""Tree flux must agree with literal atom accounting, including ring complements."""

import numpy as np
import pytest

from casmi.inverse import charge_tree as op


def words(pairs):
    src = np.asarray(pairs, np.int64).ravel()
    degree = np.bincount(src)
    start = np.cumsum(degree) - degree
    top = start[src] | (degree[src] << 10) | (np.argsort(src, kind="stable") << 17)
    return np.column_stack((np.zeros_like(top), top)).astype(np.uint32)


@pytest.mark.slow(reason="Cold Numba compile of the bounded production traversal")
def test_all_orientations_match_full_drawing_for_every_subset():
    rng = np.random.default_rng(885)
    pairs = np.array([[3, 5], [0, 1], [1, 2], [2, 3], [3, 4], [4, 1], [6, 4], [4, 2]])
    w = rng.normal(size=(7, 5))
    masks = ((np.arange(128)[:, None] >> np.arange(7)) & 1).astype(bool)
    for _ in range(6):
        rng.shuffle(pairs)
        pairs = pairs[:, ::-1].copy()
        tree, n = op.drawing(words(pairs))
        edge, *_ = op.decode(tree, n)
        src = pairs.ravel()
        atoms = src[edge]
        assert np.array_equal(np.sort(atoms), np.arange(7))
        flux = op.flux_reference(tree, w[atoms])
        boundary = masks[:, src] & ~masks[:, src[np.arange(len(src)) ^ 1]]
        exact = masks @ w
        predicted = boundary @ flux + masks.mean(1)[:, None] * w.sum(0)
        assert np.allclose(predicted, exact, atol=1e-13, rtol=0)
        assert np.array_equal(flux[::2], -flux[1::2])
        assert (flux[::2] != 0).any(1).sum() == 6
        assert not op.flux_reference(tree, np.ones(n)).any()
        grad = rng.normal(size=flux.shape)
        atom = op.transpose_reference(tree, n, grad)
        assert np.allclose((flux * grad).sum(0), (w[atoms] * atom).sum(0))


def test_depth_limit_and_padding():
    pairs = np.array([(i, i + 1) for i in range(127)])
    tree, n = op.drawing(words(pairs))
    assert n == 128 and op.decode(tree, n)[2][-1] == 127
    signal = np.arange(n) ** 2
    flux = op.flux_reference(tree, signal)
    assert np.allclose(flux[::2], (signal[:-1] - signal.mean()).cumsum())
    mass = op.transpose_reference(tree, n, flux)
    assert np.allclose(signal @ mass, flux @ flux)
    disconnected, n = op.drawing(words([(0, 1), (2, 3)]))
    assert n == -1 and np.all(disconnected == op.EMPTY)
    assert op.drawing(np.zeros((0, 2), np.uint32))[1] == 0


def test_bad_stars_and_bad_trees_fail_closed():
    tape = words([(0, 1), (0, 2), (0, 3)])
    tree, n = op.drawing(tape)
    tree[0] = op.EMPTY
    with pytest.raises(ValueError):
        op.decode(tree, n)
    tape[1, 1] = tape[0, 1]
    with pytest.raises(ValueError):
        op.drawing(tape)
    with pytest.raises(ValueError):
        op.drawing(tape[:-1])


def test_signed_projection_is_interval_local():
    a, b = words([(0, 1), (1, 2)]), words([(0, 1), (1, 2), (2, 0)])
    dest = np.full(7, 199, np.uint32)
    out = op.project(np.vstack((b, a)), *(np.array(x, np.int32) for x in ([3, 0], [2, 3], [0, 3])), dest)
    assert out == (6, 0, 3)
    assert np.array_equal(dest[:2], op.drawing(a)[0])
    assert np.array_equal(dest[3:6], op.drawing(b)[0])
    assert dest[2] == dest[6] == 199
