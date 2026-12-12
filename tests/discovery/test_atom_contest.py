from types import SimpleNamespace

import numpy as np
import torch

from scripts.discovery import atom_contest as c
from scripts.discovery import atom_contest_data as data


def test_prefix_coordinates():
    prices = torch.arange(4 * 128).reshape(4, 128)
    view = c.Priced(SimpleNamespace(gather=lambda idx, length: idx), prices)
    x = torch.tensor([0, 14, 15, 20, 45, 59])
    raw, score = view.gather(x, 24)
    assert torch.equal(raw, torch.tensor([0, 14, 128, 133, 384, 398]))
    assert torch.equal(raw, score)
    assert c.eligible(torch.arange(5), torch.tensor([-1, 15, 14, 0, 127])).tolist() == [2, 3]


def test_lexical_and_nulls():
    x = np.zeros((3, 20))
    tie = np.tile(np.arange(20)[::-1], (3, 1))
    valid = np.zeros_like(x, dtype=bool)
    valid[0] = True
    valid[2, :2] = True
    x[0, 0] = 7
    p = data.leading(x, valid, tie)
    assert p[0, :3].tolist() == [0, 19, 18]
    assert (p[1] == -1).all()
    assert p[2, :3].tolist() == [41, 40, -1]
