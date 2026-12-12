import hashlib

import numpy as np
import torch

from scripts.discovery import observed_runtime, retrieval_overlay
from scripts.discovery import retrieval_production_issue as issue


def test_runtime_embeds_duplex(tmp_path):
    code = tmp_path / "runtime.py"
    code.write_bytes(retrieval_overlay.render())
    module = observed_runtime.module(code)
    with torch.device("meta"):
        model = module.Duplex("joint", width=9, hidden=6)
    assert model.mass.shape == (9, 6)
    torch.testing.assert_close(
        module.compress(torch.tensor([[0.09, 0.01, 0.0]])),
        retrieval_overlay.amplitude.compress(torch.tensor([[0.09, 0.01, 0.0]])),
    )
    assert hashlib.sha256(code.read_bytes()).hexdigest() != retrieval_overlay.parent.RUNTIME


def test_native_split_tiles():
    from types import SimpleNamespace

    out = issue.Receiver.__new__(issue.Receiver)
    span = SimpleNamespace(copies=[(0, 0, 0, 2), (1, 1, 2, 2)])
    out.plan = [None, (0, 3, span), None]
    out.cursor = (1, 0)
    out.partial = False
    out.checked = out.count = out.tiles = 0
    out.query = torch.tensor([[3.0, 1.0], [2.0, 4.0]])
    out.codes = torch.empty((3, 2))
    out.ids = [None, torch.tensor([0, 1])]
    out.prices = torch.full((4,), torch.nan)
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    out.push(issue.routing.Copy("history", 1, 0, 0, 1), x[:1], None, None, None, False)
    out.push(issue.routing.Copy("history", 1, 0, 1, 2), x[1:], None, None, None, False)
    np.testing.assert_equal(out.prices.numpy(), np.array([3.0, 1.0, 4.0, 6.0]))
    assert out.count == 4 and out.tiles == 1
