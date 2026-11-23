"""`casmi.regional.compile_blocks`: blocks compiled alone behind a boundary, inside a compiled caller."""

from __future__ import annotations

import pytest
import torch

from casmi.regional import compile_blocks


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ln, self.lin = torch.nn.LayerNorm(16), torch.nn.Linear(16, 16)

    def forward(self, x):
        return x + self.lin(self.ln(x)).relu()


class Net(torch.nn.Module):
    def __init__(self, layers=3):
        super().__init__()
        self.inp, self.out = torch.nn.Linear(8, 16), torch.nn.Linear(16, 2)
        self.blocks = torch.nn.ModuleList(Block() for _ in range(layers))

    def forward(self, x):
        h = self.inp(x).tanh()
        for b in self.blocks:
            h = b(h)
        return self.out(h).square().mean()


@pytest.mark.slow(reason="two Inductor CPU compiles (the block, the caller), forward and backward, cold: about 3 CPU-s")
def test_compiled_blocks_keep_the_state_dict_and_match_eager_gradients():
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    torch.manual_seed(0)
    eager = Net()
    net = Net()
    net.load_state_dict(eager.state_dict())
    keys = list(net.state_dict())
    compile_blocks(net.blocks, variants=4)
    compile_blocks(net.blocks, variants=4)  # idempotent
    assert list(net.state_dict()) == keys
    assert all(type(b).__name__ == "RegionalBlock" and isinstance(b, Block) for b in net.blocks)
    x = torch.randn(4, 8)
    loss = torch.compile(lambda m, x: m(x), dynamic=False)(net, x)
    loss.backward()
    ref = eager(x)
    ref.backward()
    torch.testing.assert_close(loss, ref)
    for p, q in zip(net.parameters(), eager.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
    # one block graph serves the three blocks; the caller stopped at them instead of inlining them
    assert counters["stats"]["unique_graphs"] == 1
    assert any("compiler.disable" in k for k in counters["graph_break"])
    net2 = Net()
    compile_blocks(net2.blocks, variants=4)
    net2.load_state_dict(eager.state_dict())  # a checkpoint loads into regional blocks unchanged

