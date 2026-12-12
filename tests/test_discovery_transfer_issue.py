import numpy as np
import pytest
import torch

from scripts.discovery import transfer_issue as issue


def test_reassignment_excludes_padding():
    x = torch.arange(12).reshape(2, 3, 2)
    peers = torch.tensor([[1, 0, -1], [2, 0, 1]])
    y = issue.reassign(x, peers)
    assert torch.equal(y[0, 2], torch.zeros(2))
    assert torch.equal(y[0, 0], x[0, 1])
    assert torch.equal(y[1], x[1, peers[1]])


def test_require_exact_identity_and_coverage():
    live = np.array([[True, False], [True, True]])
    p = np.arange(len(live))
    order = np.array([[0, -1], [1, 0]])
    logits = np.where(live, 1.0, -np.inf)[None].repeat(len(issue.ARMS), 0)
    null = np.zeros((len(issue.ARMS), len(live)))
    issue.validate(logits, null, live, p, order)
    for field in ("identity", "mask", "selection", "peer"):
        z, o, t, b = map(np.copy, (logits, null, p, order))
        if field == "identity":
            o[-1, 0] = 1e-4
        elif field == "mask":
            z[0, 0, 1] = 0
        elif field == "selection":
            b[1, 1] = 1
        else:
            t[0] = 1
        with pytest.raises(ValueError):
            issue.validate(z, o, live, t, b)
