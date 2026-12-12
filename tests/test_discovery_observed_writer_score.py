"""Physical order, missing-support and repeated native score projection."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from casmi.inverse.refit import unpack
from scripts.discovery import observed_writer_score as score


def model():
    def project(bits):
        return torch.cat([bits, bits[:, :1024]], 1)

    return NS(mass=torch.ones(1), training=False, candidate=project)


def test_sparse_repeated_owners_multiple_tiles(monkeypatch):
    monkeypatch.setattr(score, "TILE", 4)
    bits = np.arange(11 * 1152).astype(np.uint8).reshape(11, 1152)[:, ::-1]
    owners = np.array([2, 1, 3, 2, 1, 2, 3, 0])
    lookup = np.array([0, 5, 10, 5, 0, 5, 7, 1])
    query = torch.arange(4 * score.WIDTH).reshape(4, -1).remainder(19).float()
    native = score.Structure(model(), query, unpack)
    result = native(bits, owners, lookup)
    raw = np.unpackbits(bits, axis=1)
    expanded = np.column_stack((raw, raw[:, :1024]))
    assert np.array_equal(result, (expanded[lookup] * query.numpy()[owners]).sum(1))
    assert native(bits, owners[:0], lookup[:0]).shape == (0,)


@pytest.mark.parametrize("owner,index", [(1, 0), (-1, 0), (0, -1), (0, 1), (0, 0.5)])
def test_fail_outside_active_support(owner, index):
    score_fn = score.Structure(model(), torch.ones((1, score.WIDTH)), unpack)
    with pytest.raises(ValueError):
        score_fn(np.zeros((1, 1152), np.uint8), [owner], [index])


def test_missing_formula_owner_can_write_without_touching_admitted_queries():
    calls = []

    def encode(m, sparse, layout):
        flag = np.diff(layout.offsets)
        calls.append(flag.tolist())
        return torch.tensor(flag, dtype=torch.float32)[:, None].expand(-1, score.WIDTH).clone() * 3

    active = NS(owner=np.array([0, 1]), active=np.array([True, False]), visible=np.array([2, 0]))
    p = NS(routes=active, sparse=(np.array([0, 1, 2, 2]),))
    runtime = NS(encode=encode, unpack=unpack)
    q = torch.zeros(3, score.WIDTH)
    q[0] = 2
    scorer = score.Structure.encode(runtime, model(), p, admitted=q)
    assert scorer.query[:, 0].tolist() == [2, 3, 0]
    assert q[:, 0].tolist() == [2, 0, 0]
    assert calls == [[0, 1, 0]]
    assert score.Structure.encode(runtime, model(), p).query[:, 0].tolist() == [3, 3, 0]
    assert calls[1:] == [[1, 0, 0], [0, 1, 0]]
