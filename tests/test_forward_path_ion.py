import torch

from casmi.forward.path_ion import PathIonEmission, slate_peak_context
from casmi.forward.readout import peak_features


def test_path_ion_emission_conserves_mass_and_ignores_invalid_links():
    model = PathIonEmission(2, 2, 1, 4)
    paths = torch.tensor([[.9, -.4], [-.2, 1.3]], requires_grad=True)
    cond = torch.tensor([[.1, .8], [-.9, .3]])
    features = torch.zeros(4, 1)
    link_path = torch.tensor([0, 1, 0, 1])
    link_ion = torch.tensor([0, 0, 1, 2])
    ion_scan = torch.tensor([0, 0, 1])
    valid = torch.tensor([True, True, True, False])
    out = model(paths, cond, features, link_path, link_ion, ion_scan, valid)
    assert torch.allclose(out.ion_log_mass[:2].exp().sum() + out.noise_log_mass[0].exp(), torch.tensor(1.))
    assert out.ion_log_mass[2] == -torch.inf
    assert out.noise_log_mass[1] == 0.
    ld = out.peak_log_density(
        torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([.8, -.4]),
        torch.tensor([0, 0, 1]), torch.tensor([7., 7.]),
    )
    assert ld[2] == -7.
    (-ld.sum()).backward()
    assert torch.isfinite(paths.grad).all() and paths.grad.abs().sum() > 0


def test_path_ion_emission_distinguishes_equal_mean_path_sets_by_condition():
    model = PathIonEmission(1, 1, 1, 1)
    with torch.no_grad():
        model.path.weight.fill_(1)
        model.condition.weight.fill_(1)
        model.transition.weight.zero_()
        model.transition.bias.zero_()
        model.release.weight.fill_(1)
        model.release.bias.zero_()
    # Each scan has one ion with heterogeneous paths and one with the same
    # mean path state. A preconditioner that retained only the mean ties them.
    path = torch.tensor([[-2.], [2.], [0.], [0.]])
    cond = torch.tensor([[.1], [-3.]])
    link_path = torch.arange(4).repeat(2)
    link_ion = torch.arange(4).repeat_interleave(2)
    ion_scan = torch.tensor([0, 0, 1, 1])
    transition = torch.zeros(8, 1)
    valid = torch.ones(8, dtype=torch.bool)
    out = model(path, cond, transition, link_path, link_ion, ion_scan, valid)
    delta = out.ion_log_mass[::2] - out.ion_log_mass[1::2]
    assert delta[0] > .01 and delta[1] < -.001
    assert not torch.allclose(delta[0], delta[1])



def test_slate_peak_features_pool_only_real_candidates_of_the_same_physical_peak():
    signal = torch.tensor([-0.5, -2., -torch.inf, -torch.inf, -torch.inf, 1.], requires_grad=True)
    groups = torch.tensor([0, 0, 0, 1, 1, 2])
    best, reach = slate_peak_context(signal, groups, 4)
    assert torch.equal(best, torch.tensor([-.5, -.5, -.5, -torch.inf, -torch.inf, 1.]))
    assert torch.allclose(reach, torch.tensor([2 / 3, 2 / 3, 2 / 3, 0., 0., 1.]))
    x = peak_features(signal, best, reach, torch.zeros(len(signal), 4))
    assert torch.isfinite(x).all()
    assert x[0, 2] == x[5, 2] == 0.
    assert x[1, 2] < 0. and x[2, 2] == -1.
    x[:, 2].sum().backward()
    assert torch.isfinite(signal.grad).all()
    assert signal.grad[0] < 0 < signal.grad[1]


def test_packed_path_rates_keep_charged_transitions_and_ignore_padding():
    model = PathIonEmission(2, 2, 1, 4)
    path = torch.tensor([[.7, -.2], [-.5, .8]], requires_grad=True)
    condition = torch.tensor([[.3, .2], [-.3, -.2]])
    transition = torch.tensor([[-1.], [0.], [1.]])
    from torch.nn.functional import linear, silu

    rf = torch.tensor([0, 1, 0, 1])
    row = torch.tensor([0, 0, 2, 3])
    scan = torch.tensor([0, 0, 1, 1])
    out = model.packed_rates(path, condition, transition, rf, row, scan)
    hidden = silu(model.path(path)[rf] + model.condition(condition)[scan[row]])
    basis = 1 + silu(model.transition(transition))
    logits = linear(hidden, basis * model.release.weight, model.release.bias.expand(len(basis)))
    log_rates = 12 * (logits / 12).tanh()
    torch.testing.assert_close(out[0], log_rates[:2].logsumexp(0))
    torch.testing.assert_close(out[2], log_rates[2])
    assert torch.isneginf(out[1]).all() and (out[3] == 0).all()
    (out[0] + out[2]).sum().backward()
    assert torch.isfinite(path.grad).all() and (path.grad != 0).all()
