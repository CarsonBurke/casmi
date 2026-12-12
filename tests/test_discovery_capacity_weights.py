import pytest
import torch
from torch.nn import functional as F

from scripts.discovery.capacity_weights import geometry


@pytest.mark.parametrize("d", [4, 8])
def test_common_rank_and_alignment_match_direct_products(d):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        m, odds, q, w = (
            torch.randn(shape, dtype=torch.float64) for shape in ((17, 8), (12, 8), (d, 8), (d, 12))
        )
    actual = geometry(m, odds, q, w)
    explicit = m @ odds.T
    learned = m @ q.T @ w
    expected = F.cosine_similarity(explicit.flatten(), learned.flatten(), dim=0)
    assert actual["alignment"] == pytest.approx(float(expected))
    for name, x in (("explicit", explicit), ("learned", learned)):
        power = torch.linalg.svdvals(x).square()
        assert actual[name]["rank"] == pytest.approx(float(power.sum().square() / power.square().sum()))
