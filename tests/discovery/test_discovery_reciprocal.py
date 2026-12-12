"""Direct per-bundle oracle for the V5 isomer assignment, with no real chemistry."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_discovery_density_oracle import _fixture, _oracle
from test_discovery_density_oracle import writer as writer
from test_v33_live_writer import bundle as bundle

from scripts.discovery import reciprocal as r


def test_all_pairs_exact_composition_different_owners():
    f = np.array([[3, 8, 1], [3, 6, 1], [3, 8, 1], [3, 8, 1]], np.int16)
    index = np.array([1, -1, 3, 2, 2, 0, -1])
    slot, peer, full = r._axis(index, f)
    assert list(zip(slot, peer, strict=True)) == [
        (2, 3),
        (2, 5),
        (3, 2),
        (3, 5),
        (4, 2),
        (4, 5),
        (5, 2),
        (5, 3),
    ]
    assert not np.any(full[[1, 6]])
    np.testing.assert_array_equal(full[slot], full[peer])
    with pytest.raises(ValueError, match="address"):
        r._axis(index[1:], f)


def _contrast(writer):
    a = _fixture(writer, False)
    tokens = a["tokens"].copy()
    tokens[0, :5] = writer.vocab.encode("COC")
    tokens[1] = 0
    p = SimpleNamespace(
        owner=a["index"].copy(),
        tokens=tokens,
        length=np.count_nonzero(tokens, axis=1),
        formula=a["formula"][a["index"]],
    )
    return a, p


@torch.inference_mode()
def test_likelihood_matches_each_spelling_and_measurement_separately(writer):
    a, p = _contrast(writer)
    result = r.score(writer.model, a, p, batch=2)
    original = result["slot"]
    assert (original == 1).any()
    live = p.length[original] > 0
    rows = original[live]
    paired = result["peer"][live]
    for col, t in enumerate((a["tokens"], p.tokens)):
        for side, other in enumerate((rows, paired)):
            src = {
                **a,
                "tokens": t[rows],
                "length": np.count_nonzero(t[rows], axis=1),
                "index": a["index"][other],
            }
            reference = _oracle(writer, src)
            for k in r.uniform.CONDITIONS:
                np.testing.assert_allclose(result[k][live, col, side], reference[k], rtol=0, atol=1e-5)
                assert np.isnan(result[k][~live]).all()
    np.testing.assert_array_equal(result["prior"][:, :, 0], result["prior"][:, :, 1])
    assert np.max(np.abs(np.diff(result["native"][live], axis=2))) > 0.0001
    np.testing.assert_array_equal(result["length"][~live], 0)


def test_peer_cannot_be_same_owner_or_substitute_formula(writer):
    a, p = _contrast(writer)
    p.formula = p.formula.copy()
    p.formula[0, 0] += 1
    with pytest.raises(ValueError, match="matched"):
        r.score(writer.model, a, p)
    p.owner[:] = 0
    with pytest.raises(ValueError, match="distinct"):
        r.score(writer.model, a, p)
