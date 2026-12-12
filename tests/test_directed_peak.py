from types import SimpleNamespace

import torch

from scripts.discovery.directed_peak_inputs import directed, project


def test_assignment_mean_uses_directed_links_and_separate_depths():
    state = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.5, 1.0], [0.5, -1.0]]).repeat(1, 8)
    one = SimpleNamespace(
        candidate=torch.tensor([0, 0]),
        edge=torch.tensor([0, 1, 0]),
        hit=torch.tensor([[1, 0, 1], [1, 0, 0], [0, 0, 0]]),
        hit_live=torch.tensor([1, 1, 0]),
    )
    two = SimpleNamespace(
        candidate=torch.tensor([0, 0]),
        hit=torch.tensor([[1], [0]]),
        link=torch.tensor([[0, 3], [1, 2]]),
        hit_live=torch.tensor([1, 0]),
    )
    z, bad = project(state, one, two, 1, 1, 2)
    assert not bad and not z[0, 0, 0].any()
    assert z[0, 0, 1, :, 0].tolist() == [18, 11]
    assert z[0, 0, 1, 0, 1:3].tolist() == [-53, 64]
    assert z[0, 0, 1, 1, 1:3].tolist() == [74, -64]
    two.link = two.link.flip(1)
    assert torch.equal(project(state, one, two, 1, 1, 2)[0], z)
    assert directed(state)[0, 0] == 127


def test_conservation_and_eligible_negatives():
    from casmi.inverse.directed_peak import competing, normalized

    group = torch.tensor([[3, 7, 3, -1, 7, 8]])
    z = torch.tensor([[4.0, -2.0, 5.0, 0.0, 1.0, 3.0]], dtype=torch.double)
    after = normalized(z, group, torch.tensor([[1.0, -1.0, 0.0, 9.0, -3.0, 5.0]]))
    assert after[0, 3] == 0 and after[0, 5] == 3
    for g in (3, 7, 8):
        torch.testing.assert_close(z[group == g].logsumexp(0), after[group == g].logsumexp(0))
    assert competing(group, torch.tensor([4])).tolist() == [[False, True, False, False, True, False]]


def test_forecast_excludes_power_and_can_learn_oriented_evidence():
    from casmi.inverse.directed_peak import Reader

    r = Reader(width=64, depth=1)
    ions = torch.rand(2, 5, 16)
    ions[..., 1] += 10
    ions[..., 5] = torch.tensor([0, 1, 1, 0, 2])
    ions[..., 9] = 3
    x = torch.randn(2, 4, 5, 2, 16)
    n = torch.rand(2, 4, 5, 2)
    marks = torch.rand(2, 4, 5)
    assert not r(ions, x, n, marks)[0].any()
    with torch.no_grad():
        r.outputs.weight.normal_(std=0.2)
    changed = ions.clone()
    changed[..., 3:5] = torch.rand(2, 5, 2) * 0.001
    torch.testing.assert_close(r.forecast(ions, x, n), r.forecast(changed, x, n))
    out, aux = r(ions, x, n, marks)
    assert not torch.allclose(aux, r(changed, x, n, marks)[1])
    erase = r(ions, x, n, marks, mode="no_power")[0]
    torch.testing.assert_close(erase, r(changed, x, n, marks, mode="no_power")[0])
    p = torch.tensor([3, 1, 0, 2])
    ix = torch.tensor([1, 3, 4, 2, 0])
    other = r(ions[:, ix], x[:, p][:, :, ix], n[:, p][:, :, ix], marks[:, p][:, :, ix])
    torch.testing.assert_close(out[:, p], other[0])
    out.square().sum().backward()
    assert all(torch.isfinite(v.grad).all() for v in r.parameters())
    assert r.site.weight.grad.norm() > 0


def test_matched_removes_only_equal_formula_and_multiplicity_contrasts():
    from scripts.discovery.directed_peak_issue import matched

    sites = torch.arange(2 * 5 * 3 * 2 * 16).float().reshape(2, 5, 3, 2, 16)
    counts = torch.ones(2, 5, 3, 2)
    counts[:, 2, 0, 1] = 2
    counts[:, 4, 0, 0] = 2
    groups = torch.tensor([[7, 9, 7, 9, 7], [7, 7, 7, 7, 7]])
    means = matched(sites, counts, groups)
    for i in range(len(sites)):
        for j in range(5):
            for k in range(3):
                mask = (groups[i] == groups[i, j]) & (counts[i, :, k] == counts[i, j, k]).all(1)
                torch.testing.assert_close(means[i, j, k], sites[i, mask, k].mean(0))


def test_multiplicity_initialization_exactly_matches_zeroed_contacts():
    from casmi.inverse import directed_peak, peak_multiplicity

    ions = torch.rand(2, 5, 16)
    ions[..., 1] += 10
    count = torch.rand(2, 5, 5, 2)
    marks = torch.rand(2, 5, 5)
    x = torch.randn(*count.shape, 16)
    r = directed_peak.Reader(64, 1)
    r.outputs.weight.data.normal_(std=0.05)
    m = peak_multiplicity.Reader(64, 1)
    m.load_state_dict({k: v for k, v in r.state_dict().items() if k != "site.weight"})
    expected = r(ions, x, count, marks, mode="no_sites")
    got = m(ions, None, count, marks)
    torch.testing.assert_close(got, expected)
    got[0].sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_external_masses_after_inactive_aliases_and_empty_queries():
    import numpy as np

    from casmi.inverse.peak_reprice import reprice

    group = np.array([[3, 3, 3, 4, 3, 4], [-1] * 6])
    before = np.array([[1.0, -np.inf, -2.0, -3.0, -np.inf, 0.0], [-np.inf] * 6])
    delta = np.array([[0.5, 10.0, -0.5, 0.2, 9.0, 0.2], [0.0] * 6])
    after = reprice(before, group, delta)
    assert np.array_equal(after[~np.isfinite(before)], before[~np.isfinite(before)])
    assert np.array_equal(after[group == 4], before[group == 4])
    np.testing.assert_allclose(
        np.logaddexp.reduce(before[group == 3]), np.logaddexp.reduce(after[group == 3])
    )
    np.testing.assert_allclose(after[0, 0] - after[0, 2], 4)
