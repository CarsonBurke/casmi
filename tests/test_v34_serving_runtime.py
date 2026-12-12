"""Exact synthetic checks for live, scan-parallel V34 projection."""

from types import SimpleNamespace

import numpy as np
import pytest

from casmi.v34 import serving
from scripts.v34 import slate_model


def sample(widths, lengths):
    """A graph-first grid with varying peak counts and a scrambled issuer layout."""
    rng = np.random.default_rng(111)
    widths = np.asarray(widths)
    scans = np.repeat(np.arange(len(widths)), widths)
    graphs = np.arange(len(scans)) - np.repeat(np.cumsum(widths) - widths, widths)
    order = np.lexsort((scans, graphs))
    ids, rows = scans[order], graphs[order]
    lengths = np.asarray(lengths)[ids]
    off = np.r_[0, lengths.cumsum()]
    scores = rng.normal(size=(len(rows), 4)).astype("f")
    obs = rng.normal(size=(off[-1], 16)).astype("f")
    obs[:, 0] = obs[:, 0] > -0.75
    obs[:, 1] = abs(obs[:, 1])
    obs[:, 4] = np.maximum(obs[:, 4], 0)
    obs[:, 6] = obs[:, 4] == 0
    obs[:, 7] = 0.05
    obs[::13, 7] += 1e-7
    obs[:, 14:] = np.repeat(scores[:, 1::-1], lengths, axis=0)
    names = ["raw", *rng.permutation(slate_model._LAYOUT[1:])]
    issuer = SimpleNamespace(
        names=names,
        scale=np.geomspace(0.2, 2, len(names)),
        beta=rng.normal(size=len(names)),
        shared=rng.random(len(names)) > 0.5,
    )
    return issuer, ids, rows, off, obs, scores


def test_restore_rejects_collisions_even_when_every_integer_key_matches():
    # (row 4, scan 3) and (row 5, scan 0) encode the same integer for stride 3.
    wrong = SimpleNamespace(rows=np.array([4]), scan_ids=np.array([3]))
    with pytest.raises(ValueError, match="grid"):
        serving.restore(wrong, np.array([0]), np.array([5]), 3)
    wrong = SimpleNamespace(rows=np.array([5, 5]), scan_ids=np.array([0, 0]))
    with pytest.raises(ValueError, match="grid"):
        serving.restore(wrong, np.array([0]), np.array([5]), 3)


def test_disjoint_parallel_partition_restores_every_bit_and_one_ordered_readout(monkeypatch):
    args = sample([2, 60, 31, 4, 6, 1, 3, 22], [0, 8, 4, 1, 48, 0, 8, 12])
    expected = slate_model.potentials(*args)
    monkeypatch.setattr(serving, "grant", lambda: 2)
    monkeypatch.setattr(serving, "_MIN_EDGES", 1)
    calls, shapes = [], []

    def project(issuer, ids, *other):
        calls.append(np.unique(ids))
        return slate_model.basis(issuer, ids, *other)

    def read(issuer, raw, z):
        shapes.append((raw.shape, z.shape))
        return slate_model.readout(issuer, raw, z)

    model = SimpleNamespace(_check_grid=slate_model._check_grid, basis=project, readout=read)
    actual = serving.potentials(model, *args)
    assert len(calls) > 1
    np.testing.assert_array_equal(np.sort(np.concatenate(calls)), np.arange(8))
    assert shapes == [((len(args[1]),), (len(args[1]), 100))]
    for k in expected:
        assert actual[k].tobytes() == expected[k].tobytes()


def test_fail_closed_before_slicing_and_on_bad_observations(monkeypatch):
    monkeypatch.setattr(serving, "grant", lambda: 2)
    monkeypatch.setattr(serving, "_MIN_EDGES", 1)
    args = sample([5, 2, 9], [1, 0, 4])
    bad_off, obs = args[3], args[4]
    bad_off[0] = 1
    with pytest.raises(ValueError, match="grid"):
        serving.potentials(slate_model, *args)
    bad_off[0] = 0
    obs[-1, 7] = -1
    with pytest.raises(ValueError, match="observations"):
        serving.potentials(slate_model, *args)


def test_single_scan_or_single_cpu_preserves_original_call(monkeypatch):
    monkeypatch.setattr(serving, "_MIN_EDGES", 1)
    args = sample([5], [0])
    calls = []

    def original(*args):
        calls.append(args)
        return None

    model = SimpleNamespace(_check_grid=slate_model._check_grid, potentials=original)
    monkeypatch.setattr(serving, "grant", lambda: 4)
    serving.potentials(model, *args)
    monkeypatch.setattr(serving, "grant", lambda: 1)
    serving.potentials(model, *args)
    assert calls == [args, args]
