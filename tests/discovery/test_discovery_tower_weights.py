import pytest
import torch

from scripts.discovery import tower_weights as audit


def test_composed_spectrum_matches_direct_svd():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        a = torch.randn(17, 7, dtype=torch.float64)
        b = torch.randn(7, 13, dtype=torch.float64)
        b[:, 10:] = b[:, :3]
    z = audit.product(a.T @ a, b @ b.T, keep=5)
    power = torch.linalg.svdvals(a @ b).square()
    p = power / power.sum()
    assert z["rank"] == pytest.approx(float(1 / p.square().sum()))
    assert z["top4"] == pytest.approx(float(p[:4].sum()))
    assert z["tail"] == pytest.approx(float(p[5:].sum()))


def test_residual_removes_scale_and_rejects_invalid_energy():
    a = torch.eye(4)
    change = a.roll(1, 0)
    r, scale, f = audit.residual(0.75 * a + change, a)
    torch.testing.assert_close(r, change)
    assert scale == pytest.approx(0.75)
    assert f == pytest.approx(1 / (1 + 0.75**2))
    assert audit.energy(a)["tail"] == 0
    with pytest.raises(ValueError):
        audit.energy(a * -1)
    with pytest.raises(ValueError):
        audit.energy(torch.diag(torch.tensor([1.0, -1.0])))


def test_only_explicit_products_can_escape_the_structure_width():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(30)
        m = torch.randn(20, 10)
        state = {
            "mass": m,
            "log_odds.weight": torch.randn(12, 10),
            "query.weight": torch.randn(3, 10),
            "structure.0.weight": torch.randn(3, 12),
        }
        result = audit.report(state, torch.randn_like(m))
    assert result["width"] == 10
    assert 3 < result["explicit"]["rank"] <= 10
    assert result["learned"]["rank"] <= 3
