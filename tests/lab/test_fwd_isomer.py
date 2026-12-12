import numpy as np
import torch

from casmi.inverse.train import rank_true
from casmi.studies.fwd_isomer import rank_average


def test_rank_true_counts_better_candidates_and_half_ties():
    # Two spectra: candidates 0-3 (true 0), 4-6 (true 4); candidate 3 is outside the ranked set.
    score = torch.tensor([2.0, 3.0, 2.0, 9.0, 5.0, 1.0, 0.0])
    among = torch.tensor([True, True, True, False, True, True, True])
    spec = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    rr, ce = rank_true(score, among, spec, torch.tensor([0, 4]), torch.tensor([True, False, False, False, True, False, False]))
    assert torch.allclose(rr, torch.tensor([1 / 2.5, 1.0]))  # one above, one tied; best
    assert torch.allclose(ce[0], torch.logsumexp(torch.tensor([2.0, 3.0, 2.0]), 0) - 2)


def test_rank_average_orders_by_mean_rank_within_spectrum():
    spec = np.array([0, 0, 0, 1, 1])
    a = np.array([3.0, 2.0, 1.0, 1.0, 2.0])
    b = np.array([1.0, 3.0, 2.0, 1.0, 2.0])
    among = np.array([True, True, True, True, False])
    out = rank_average(a, b, among, spec)
    # Spectrum 0: ranks by a 1, 2, 3 and by b 3, 1, 2: sums 4, 3, 5.
    assert np.allclose(out[:3], [-4, -3, -5]) and out[3] == -2 and out[4] == -np.inf
