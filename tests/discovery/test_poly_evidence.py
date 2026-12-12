"""Check the interpretation and alignment of site evidence on a two-atom tree."""


import pytest
import torch
import torch.utils._triton  # noqa: F401

from casmi.inverse import poly_emitter as base
from casmi.inverse import poly_evidence as evidence
from casmi.inverse import poly_hydrogen
from scripts.discovery import poly_tree


def test_implicit_softmax_category():
    rates = torch.randn(4, 3, 3, requires_grad=True)
    p = rates.softmax(-1)[..., :2]
    grad = torch.randn_like(p)
    (d,) = torch.autograd.grad(p, rates, grad)
    torch.testing.assert_close(d[..., :2], evidence.tangent(p, grad))


@pytest.mark.gpu
def test_opposite_and_padding():
    torch.manual_seed(1)
    import numpy as np

    carriers = np.zeros((24, 17), dtype=np.float32)
    carriers[:, 16] = 1
    net = poly_hydrogen.Emitter(carriers).eval().requires_grad_(False).cuda()
    graph = base.Graph(
        torch.randn(1, 3, 128, device="cuda"),
        torch.tensor([[True, True, False]], device="cuda"),
        torch.tensor([[2, 49, 0]], device="cuda"),
        torch.randn(1, 128, device="cuda"),
    )

    def tree(order):
        return poly_tree.Schedule(
            *(
                torch.tensor([x], device="cuda", dtype=torch.int32)
                for x in (order, [1, -1, -1], [1, 0, 0], [0, 1, 0])
            )
        )

    obs = base.Acquisition(
        *(
            torch.tensor(x, device="cuda")
            for x in ([[13.0, 14.0, 15.0, 16.0, 18.0, 30.0, 31.0]], [31.0], [0], [1], [[30.0]])
        )
    )
    with torch.no_grad():
        left = evidence.evidence(net, graph, obs, tree([0, 1, 0]))
        right = evidence.evidence(net, graph, obs, tree([1, 0, 0]))
    for x, y in zip(left, right, strict=True):
        assert x.size(-1) == 32 and torch.isfinite(x).all()
        torch.testing.assert_close(x, y, rtol=2e-4, atol=1e-4)
    site = left[0][0]
    assert not site[2].any()
    torch.testing.assert_close(site[:, 3:6].sum(0), torch.zeros(3, device="cuda"), atol=1e-6, rtol=0)
    torch.testing.assert_close(site[0, 21:24], site[1, 24:27])
    torch.testing.assert_close(site[0, 15:18], site[1, 18:21])
