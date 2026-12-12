from types import SimpleNamespace

import torch

from scripts.discovery.atom_response import combine


def test_concatenation_offsets_scans_and_peaks_independently():
    def sample():
        return SimpleNamespace(
            mz=torch.arange(5),
            intensity=torch.ones(5),
            pmz=torch.tensor([80.0, 130.0]),
            charge=torch.ones(2),
            adduct=torch.zeros(2),
            ce=torch.ones(2, 6),
            peak_off=torch.tensor([0, 2, 5]),
            owner_offsets=torch.tensor([0, 2]),
        )

    x, y = sample(), sample()
    out = combine(x, y)
    assert out.peak_off.tolist() == [0, 2, 5, 7, 10]
    assert out.owner_offsets.tolist() == [0, 2, 4]
    assert out.mz[7] == 2 and out.ce.shape == (4, 6)
    assert y.peak_off.tolist() == [0, 2, 5]
