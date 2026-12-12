"""Signed contrast orientation, gain intervention and physical address checks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse.local_model import LocalModel
from scripts.discovery import local_cross_read as cross


def test_compact_uses_the_owner_group():
    catalogue = SimpleNamespace(off=np.array([0, 3, 7]), rep_start=np.array([9, 33]))
    idx = np.array([1, 0])
    order = np.array([[34, 35], [9, 11]])
    np.testing.assert_array_equal(cross.compact(catalogue, idx, order), [[4, 5], [0, 2]])
    with pytest.raises(ValueError):
        cross.compact(catalogue, idx, order[::-1])


def test_spectrum_pair_and_role_signs():
    p = SimpleNamespace(
        a=np.array([0]),
        b=np.array([1]),
        matched_ids=np.array([0, 1]),
        represented=np.array([0, 1]),
        original=np.array([[0, 1, 0], [1, 0, 1]]),
    )
    eye = torch.eye(2)
    m, s, r, _ = cross.compare(p, (eye, 2 * eye), (eye, eye.flip(1), eye.roll(1, 0), eye))
    np.testing.assert_array_equal(m, [[1, -1]])
    np.testing.assert_array_equal(s, [[1, 0, 1], [1, 0, 1]])
    np.testing.assert_array_equal(r, [[0, 1, 0, 1, -2, 1]] * 2)


def test_cross_intervention_matches_native_and_restores_parameters():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38161)
        model = LocalModel(spectral_channels=(2, 2, 2, 2), channels=(2, 2, 2, 2), hidden=8).eval()
    ix = torch.tensor([[0, 2, 4, 6], [1, 2, 5, 7]])
    inputs = (ix, torch.tensor([[1.0, 2.0, 1.0, 2.0], [1.0, 4.0, 2.0, 1.0]]))
    bits = np.array([[161], [70]], dtype=np.uint8)
    p = cross.Population(
        np.array([0]),
        np.array([1]),
        np.array([True]),
        inputs,
        inputs,
        bits,
        bits,
        np.array([0, 1]),
        np.array([[0] * 5, [1] * 5]),
        np.array([1, 0]),
        bits,
        bits,
    )
    before = model(*inputs, torch.from_numpy(np.unpackbits(bits, axis=1)).float()).detach()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    ref, results = cross.assay(model, p)
    np.testing.assert_allclose(ref[0][0], (before[:, 0] - before[:, 1]).numpy(), atol=1.0e-5)
    assert not np.array_equal(ref[0], results["joint", 0.0][0])
    torch.testing.assert_close(model.state_dict(), state, atol=0, rtol=0)


def test_select_external_rivals_and_collapse_duplicate_addresses():
    anchors = np.array([[[8, 3], [8, 9], [8, 1], [1, 6]], [[4, 5], [4, 2], [1, 4], [4, 8]]])
    target = np.array([8, 4])
    selected = cross.pick_rivals(anchors, target)
    np.testing.assert_array_equal(selected, [[8, 8, 1, 1], [4, 4, 1, 8]])
    scores = np.ones((2, 5))
    credit = cross.win(scores, np.column_stack((target, selected)))
    np.testing.assert_allclose(credit, [0.5, 1 / 3])
