"""Measurement normalization, derivatives, overlays and signed trainer ancestry."""

from types import SimpleNamespace

import pytest
import torch
from test_discovery_fit_routes_table import _batch, fixture

from casmi.inverse import conditional_cleavage, residual_background, residual_density, yield_reader
from casmi.inverse import precision_density as oracle
from casmi.inverse import precision_density_cuda as op
from casmi.inverse import precision_path as model


def _inputs():
    def pack(rows, first):
        info = torch.tensor(rows, dtype=torch.int32)
        hit = torch.zeros((len(rows), 8), dtype=torch.uint8)
        hit[:, 0] = info[:, 1]
        hit[:, 4:] = info[:, 2:4].short().contiguous().view(torch.uint8)
        return SimpleNamespace(
            candidate=info[:, 0].contiguous(),
            hit=hit,
            hit_live=info[:, 4].bool(),
            edge=torch.arange(len(rows), dtype=torch.int32) if first else None,
        )

    first = pack([(1, 0, 45, 5, 1), (1, 0, 360, -310, 1), (1, 1, 45, 5, 1), (1, 0, 45, 5, 0)], True)
    later = pack(
        [
            (1, 0, 45, 5, 1),
            (1, 0, -300, 350, 1),
            (2, 1, 45, 5, 1),
            (2, 0, 32767, -5, 1),
            (3, 0, 25, -32768, 1),
            (2, 1, -32768, -32768, 1),
        ],
        False,
    )
    peaks = torch.zeros(2, 96, 16)
    peaks[..., :3] = torch.tensor([180.0, 200.0, 380.0])
    return first, later, peaks, 2


def test_shifted_union_density_integrates_to_one():
    for e in (0.0, 22.0, -450.0, -4000.0, 4001.0, -31420.0, 13980.0):
        left, right = min(e, 0), max(e, 0)
        integral = 0.0
        for lo, hi in ((left - 2000, left + 2000), (max(left + 2000, right - 2000), right + 2000)):
            if hi == lo:
                continue
            x = torch.linspace(lo, hi, 8193, dtype=torch.float64)
            args = [torch.full_like(x, v) for v in (180.0, 380.0, 72.0, -9.0, -0.42)]
            y = 1 + oracle.basis(x, e - x, *args)
            assert torch.isfinite(y).all() and (y > 0).all()
            integral += torch.trapezoid(y, x[:, None], dim=0)
        expected = 4000 + min(abs(e), 4000)
        torch.testing.assert_close(integral / expected, torch.ones(4, dtype=x.dtype), atol=3e-6, rtol=3e-6)


def test_sign_censor_and_duplicate_equivalence():
    args = _inputs()
    peaks = args[2]
    s = op.support(*args, surviving=True)
    control = op.support(*args)
    assert s.site.tolist() == [96, 96, 97, -1, 96, 96, 193, 192, 288, -1]
    assert control.site.tolist()[-3:] == [-1, -1, -1]
    assert residual_density.leaders(s.signature).sum() == 7
    product, metadata = [torch.full((2, 96), x) for x in (45.0, 50.0)]
    params = model.probabilities(torch.zeros(2, 96, 6), product, metadata, torch.zeros_like(product))
    params.requires_grad_()
    lr = op.relative(s, peaks, params, chemistry=False)
    assert lr[0] == lr[4] and lr[0] > lr[1] and lr[0] > lr[5]
    assert lr[3] == 1 and lr[-1] == 1 and lr[7] > 1 and lr[8] > 1
    h = torch.autograd.grad(lr[7], params, retain_graph=True)[0][96]
    assert torch.count_nonzero(h[:3]) == 0 and h[3] > 0 and h[4] == -h[5] != 0
    g = torch.autograd.grad(lr[8], params)[0][96]
    assert torch.count_nonzero(g[:2]) == 2 and torch.count_nonzero(g[[2, 3, 5]]) == 0

    def weighted(t):
        return op.relative(s, peaks, t)

    measured = weighted(params)
    null = 0.5 + 0.5 * lr[[0, 1, 5]].mean()
    torch.testing.assert_close(measured[[0, 1, 4, 5]], lr[[0, 1, 4, 5]] / null)
    # Only two observations have nonzero derivatives in this check.
    base = params.detach().double()
    active = torch.tensor([0, 1, 96, 97])
    assert torch.autograd.gradcheck(
        lambda x: weighted(base.index_copy(0, active, x)), (base[active].requires_grad_(),)
    )


def test_affine_group_permutation_and_missing_observations():
    peaks = torch.zeros(1, 96, 16)
    peaks[:, :3, 0] = torch.tensor([110.0, 160.0, 175.0])
    peaks[:, :3, 2] = 175.0
    peaks[:, :3, 5] = torch.tensor([8.0, 7.0, 8.0])
    params = torch.arange(96 * 4, dtype=torch.float32).reshape(1, 96, 4) / 30
    params[:, 3:] = 10.0
    d, p = model.affine(peaks, params)
    assert p[0, 0] == p[0, 2] and d[0, 0] != d[0, 2]
    assert not torch.count_nonzero(p[0, 3:]) and not torch.count_nonzero(d[0, 3:])
    order = torch.arange(95, -1, -1)
    a, b = model.affine(peaks[:, order], params[:, order])
    assert torch.equal(a, d[:, order]) and torch.equal(b, p[:, order])


@pytest.mark.slow(reason="compile representative physical assignment")
def test_exact_initial_reader_and_owner_overlays():
    (args, rows), _ = _batch(fixture(2))
    peaks = args[1]
    context = torch.randn(*peaks.shape[:2], 48)
    same = yield_reader.cache(peaks)
    baseline = residual_background.Reader("chemistry")
    expected = baseline(*args, same)
    for arm in model.ARMS:
        net = model.Reader(arm)
        diff = net.load_state_dict(baseline.state_dict(), strict=False)
        assert all(k.startswith("precision.") for k in diff.unexpected_keys)
        assert all(k.startswith(("measurement.", "encode.")) for k in diff.missing_keys)
        actual = net(*args, same, context)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
        for mode in model.MODES:
            assert torch.isfinite(net(*args, same, context, mode=mode)).all()
        rows.restore(actual).square().sum().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        if arm == "calibrated":
            assert net.measurement.response[-1].bias.grad[6:].abs().sum() > 0

    owner = conditional_cleavage.Reader("posterior")
    head = model.Head()
    quality = same, owner.encode(context)
    base = head(owner, *args, quality, context)
    overlay = torch.zeros_like(args[3].marks, requires_grad=True)
    total, area = head.rates(owner, *args, quality, context, secondary_shift=overlay)
    assert area.shape == (len(peaks), 2) and total.shape == (area.numel() * peaks.shape[1],)
    score = owner.marginal((total, area), args[0][3], peaks, quality)
    torch.testing.assert_close(base, score, atol=0, rtol=0)
    score.sum().backward()
    assert overlay.grad[:, 24:28].abs().sum() > 0
    with pytest.raises(ValueError):
        head.rates(owner, *args, quality, context, secondary_shift=overlay[:1])


@pytest.mark.slow(reason="compile raw event assignment table")
def test_measured_training_step_reached_restored_owner():
    from scripts.discovery import precision_path_fit as trial

    (args, rows), _ = _batch(fixture(1))
    n = len(rows.ids)
    table = SimpleNamespace(
        batch=lambda ids, cap: (args, rows),
        neighbors=yield_reader.cache(torch.zeros(n, 96, 16)),
        scan_context=torch.randn(n, 96, 48),
        prior=torch.zeros(4, 2),
    )
    y = torch.tensor([1, 2, 0, 0])
    active = torch.tensor([True, True, True, False])
    for arm in model.ARMS:
        net = model.Reader(arm)
        metrics, bad = trial.measure(net, arm, table, torch.arange(4), None, y, active)
        assert not bad and metrics[-1] == 2
        assert torch.isfinite(metrics).all()
        metrics[0].backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_blind_control_axes_and_interventions(monkeypatch):
    from scripts.discovery import event_grade
    from scripts.discovery import precision_path_issue as issue

    assert event_grade.declaration(issue)[1] == ("calibrated", "chemistry")
    b = SimpleNamespace(overflow=torch.tensor(False))
    node = ((b,), torch.ones(1), torch.ones(1), SimpleNamespace(batch=b))
    table = SimpleNamespace(
        batch=lambda ids, cap: node,
        neighbors=torch.zeros(1),
        scan_context=torch.ones(1),
    )

    def model_for(name, count):
        def measure(*args, mode="aligned"):
            assert len(args) == count
            arm = name if mode == "aligned" else mode
            assert arm == name or name == "calibrated"
            return torch.tensor([[issue.ARMS.index(arm)]])

        return measure

    monkeypatch.setattr(
        issue,
        "reference",
        lambda: (model_for("chemistry", 5), model_for("complete", 6), model_for("quality", 6)),
    )
    monkeypatch.setattr(issue.parent, "reference", lambda: model_for("cross", 5))
    monkeypatch.setattr(issue.parent.parent, "reference", lambda: model_for("repeat", 5))
    nets = {k: model_for(k, 6) for k in model.ARMS}
    values, bad = issue.corrections(nets, table, torch.tensor([0]), None)
    assert not bad
    assert values.flatten().tolist() == [issue.ARMS.index(x.removesuffix("_joint")) for x in issue.ARMS]
