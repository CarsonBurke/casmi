from __future__ import annotations

import numpy as np
import pytest
import torch

from casmi.pipeline.crossfit import judge, scorer


def test_loss_handles_lists_without_the_truth():
    rows = torch.tensor([[2.0, 0.0, -torch.inf], [1.0, 1.0, 1.0], [-torch.inf, -torch.inf, -torch.inf]], requires_grad=True)
    null = torch.tensor([0.0, 3.0, 0.5], requires_grad=True)
    target = torch.tensor([0, -1, -1])
    loss = scorer.loss_of(rows, null, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(null.grad).all() and torch.isfinite(rows.grad[:2, :2]).all()
    expected = -(torch.log_softmax(torch.tensor([2.0, 0.0, 0.0]), 0)[0] + torch.log_softmax(torch.tensor([1.0, 1.0, 1.0, 3.0]), 0)[3] + 0.0) / 3
    assert loss.item() == pytest.approx(expected.item(), abs=1e-6)
    assert null.grad[1] < 0 and rows.grad[1, 0] > 0


def test_places_count_rows_above_and_level_with_the_truth():
    rows = torch.tensor([[3.0, 1.0, 1.0, -torch.inf], [0.0, 2.0, 5.0, 2.0]])
    better, same = scorer.places(rows, torch.tensor([1.0, 2.0]))
    assert better.tolist() == [1, 1] and same.tolist() == [2, 2]


def test_mass_term_is_zero_at_zero_error_and_bounded_outside_the_window():
    model = scorer.Scorer(scorer.Config(width=32, layers=1, heads=2, embed=16, candidate_width=32))
    with torch.no_grad():
        model.ppm.copy_(torch.arange(1.0, 7.0))
    out = model.mass_term(torch.tensor([0.0, 10.0, 50.0, -10.0]))
    assert out[0] == 0 and out[1] == out[2] == 21 and out[3] == -1 + 2 - 3 + 4 - 5 + 6


def test_unpack_matches_numpy_bit_order():
    rng = np.random.default_rng(0)
    packed = rng.integers(0, 2**63, (5, 32), dtype=np.int64)
    ours = scorer.unpack(torch.from_numpy(packed)).numpy()
    assert (ours == np.unpackbits(packed.view(np.uint8), axis=1, bitorder="little")).all()


def test_headline_weights_measured_and_declared_cells():
    cells = np.array(["present|np|timstof"] * 4 + ["present|other|timstof"] * 4 + ["absent|other|timstof"] * 2)
    clusters = np.arange(10)
    rr = {"a": np.array([1, 1, 0, 0, 1, 1, 1, 1, 0, 0.0]), "b": np.zeros(10)}
    mix = judge.mixture(absent=0.4, natural=0.5)
    report = judge.headline(clusters, cells, rr, {"m": mix}, declared={"absent|np|timstof": {"a": 0.0, "b": 0.0}}, contrasts=(("a", "b"),), draws=64)
    assert report["cells"]["present|np|timstof"]["rr"]["a"][0] == 0.5
    assert report["mixtures"]["m"]["rr"]["a"][0] == pytest.approx(0.3 * 0.5 + 0.3 * 1.0)
    assert report["contrasts"]["a - b"]["m"][0] == pytest.approx(0.45)
    with pytest.raises(AssertionError):
        judge.headline(clusters, cells, rr, {"m": mix}, draws=8)
    with pytest.raises(AssertionError):
        judge.headline(clusters, cells, rr, {"m": {"present|np|timstof": 0.5}}, draws=8)
