import pytest
import torch

from casmi.inverse import atom_endpoint as e


def test_exact_and_carrier_shift():
    # 71 and 49 are the two uncharged side masses.
    mz = torch.tensor([71 + e.H - e.E, 71 - e.E, 71 + e.H - e.E, 71 + 5 * e.H - e.E])
    lost = torch.tensor([49.0, 49 + e.H, 49.04, 49 - 4 * e.H])
    bits = e.witness(mz, lost, e.H * torch.ones(4), torch.ones(4), 71.0, 49.0)
    assert bits.tolist() == [7, 7, 1, 0]


@pytest.mark.skipif(not __import__("os").environ.get("ATOM_ENDPOINT_CUDA"), reason="scheduled fixture")
def test_kernel():
    from scripts.discovery.atom_endpoint_test import check

    check()
