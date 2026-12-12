import numpy as np
import pytest

from casmi.models.inverse import composition_vote as vote


def sample():
    return dict(
        target=np.array([0, 0, 2, 3]),
        native=np.log([1.0, 3.0, 2.0, 5.0]),
        offer=np.array([0, 0, 0, 1, 2, 3]),
        address=np.array([7, 8, 7, 8, 9, 5]),
        logp=np.log([0.2, 0.8, 1.0, 0.5, 0.5, 1.0]),
        widths=np.array([2, 1, 0, 2, 1, 0]),
        n_targets=4,
    )


def test_convergent_paths_retain_exact_mass():
    x = vote.allocate(**sample())
    assert x.copies == 1 and x.converged == 1
    assert x.parent.address.tolist() == [0, 1, 2]
    assert np.allclose(np.exp(x.parent.value), [0.25, 0.75, 1.0])
    assert x.paired.address.tolist() == [5, 7, 8, 9]
    assert np.allclose(np.exp(x.paired.value), [1.0, 0.15, 0.475, 0.375])
    assert np.allclose(np.exp(x.uniform.value), [1.0, 0.125, 0.5, 0.375])
    assert np.allclose(np.exp(x.normalizer), [4.0, 1.0, 2.0, 1.0])


def test_stable_merge_across_laws_and_tied_children():
    x = vote.allocate(**sample())
    adjustment = np.zeros((4, 5))
    adjustment[0, :] = [0.0, 0.02, 0.6, 0.7, 0.8]
    order, within = vote.rank(x.uniform, x.uniform.address, adjustment, x.normalizer, depth=6, verify=True)
    assert order[0, 0].tolist() == [5, 8, 9, 7, -1, -1]
    assert order[0, -1].tolist() == [8, 5, 9, 7, -1, -1]
    assert within[0, :4].tolist() == [8, 9, 7, -1]
    assert np.all(within[1] == -1)


def test_empty_owners_and_extreme_shifts():
    zero = np.zeros(0, np.int32)
    x = vote.allocate(zero, zero, zero, zero, zero, zero, 3)
    order, within = vote.rank(x.paired, zero, np.ones((3, 7)), x.normalizer, verify=True)
    assert (order == -1).all() and (within == -1).all()
    target = np.arange(2000) % 37
    keys = np.arange(2000)[::-1]
    y = vote.Choice(target, keys, -np.arange(2000) % 11 * 1.0e-12)
    bonus = (np.arange(37)[:, None] % 4) * np.linspace(-1.0e7, 1.0e7, 9)
    result, _ = vote.rank(y, keys, bonus, np.arange(37) % 19, verify=True)
    assert result.shape == (2, 9, 128)


def test_incompatible_target_and_normalization_fail():
    args = sample()
    args["address"][-1] = 8
    with pytest.raises(ValueError, match="incompatible"):
        vote.allocate(**args)
    args = sample()
    args["logp"][-1] = -0.5
    with pytest.raises(ValueError, match="conditional"):
        vote.allocate(**args)
