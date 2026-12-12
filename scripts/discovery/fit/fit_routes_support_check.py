"""Precision fixtures for the streaming diagnostic, including mixed-stride offers."""

import torch

from casmi import usage
from scripts.discovery import fit_routes_support as support


def check():
    n = 171
    k = 8192
    owner = torch.arange(n, device="cuda", dtype=torch.int32).flip(0)
    state = support.initial(n)
    j = torch.arange(k, device="cuda")
    flags = (j % 32).float()
    flags[-1] = 63
    x = torch.full((n, k + 160), -torch.inf, dtype=torch.float64, device="cuda")
    scores = x[:, 160:]
    scores[1:] = ((j[None, :] + owner[1:, None]) % 97) * 0.1
    scores[:, -1] = -800
    scores[0, -1] = -torch.inf
    for i in range(3):
        scores[5:, i] = -torch.inf
        support.observe(state, owner, flags, scores, verify=True)
    support.observe(state, owner, flags[::2], scores[:, ::2], verify=True)
    assert torch.isneginf(state[owner[0]]).all()
    assert torch.isfinite(state[owner[1:]]).all()
    torch.testing.assert_close(
        state[owner[1:], 6],
        torch.full((n - 1,), -800.0, device="cuda", dtype=torch.float64)
        + torch.log(torch.tensor(3.0, device="cuda", dtype=torch.float64)),
    )
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(32):
        support.observe(state, owner, flags, scores)
    stop.record()
    stop.synchronize()
    print("ms", start.elapsed_time(stop) / 32, "device_GiB", torch.cuda.max_memory_reserved() / 2**30)


if __name__ == "__main__":
    with usage.Scope() as scope:
        check()
    print(usage.process(), scope.report())
