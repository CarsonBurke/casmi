from __future__ import annotations

import pytest
import torch
from torch import nn

from casmi.nn.training import ema_weights


class Old(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 8)
        self.norm = nn.LayerNorm(8)
        self.b = nn.Linear(8, 4)
        self.frozen = nn.Linear(4, 4)

    def trained(self):
        return [p for n, p in self.named_parameters() if not n.startswith("frozen")]


class New(Old):
    def __init__(self):
        nn.Module.__init__(self)
        self.b = nn.Linear(8, 4)
        self.frozen = nn.Linear(4, 4)
        self.norm = nn.LayerNorm(8)
        self.a = nn.Linear(4, 8)


def checkpoint(model):
    torch.manual_seed(0)
    avg = [torch.randn_like(p) for p in model.trained()]
    return {"model": model.state_dict(), "ema": {"avg": avg}}, avg


def test_the_ema_lands_by_name_across_a_registration_reorder():
    old = Old()
    saved, avg = checkpoint(old)
    names = [n for n, p in old.named_parameters() if not n.startswith("frozen")]
    want = dict(zip(names, avg, strict=True))
    new = New()
    assert [n for n, _ in new.named_parameters()] != [n for n, _ in old.named_parameters()]
    new.load_state_dict(ema_weights(new, saved))
    got = dict(new.named_parameters())
    for n, v in want.items():
        torch.testing.assert_close(got[n], v, rtol=0, atol=0)
    torch.testing.assert_close(got["frozen.weight"], old.frozen.weight, rtol=0, atol=0)


def test_a_list_that_does_not_fit_the_parameters_is_refused():
    saved, avg = checkpoint(Old())
    saved["ema"]["avg"] = avg[:-1]
    with pytest.raises(AssertionError):
        ema_weights(New(), saved)


def test_a_resume_refuses_a_checkpoint_registered_in_another_order():
    from casmi.nn.training import require_saved_order

    old = Old()
    saved, _ = checkpoint(old)
    require_saved_order(old, list(old.parameters()), saved["model"])
    new = New()
    with pytest.raises(RuntimeError, match="another order"):
        require_saved_order(new, list(new.parameters()), saved["model"])


def test_ema_applied_decontract_rescales_matrices_and_restores_live_weights():
    from casmi.nn.training import EMA

    torch.manual_seed(0)
    mat = nn.Parameter(torch.randn(8, 12))
    zero_mat = nn.Parameter(torch.zeros(4, 4))
    vec = nn.Parameter(torch.randn(8))
    ema = EMA([mat, zero_mat, vec], decay=0.9)
    with torch.no_grad():
        mat.mul_(3.0).add_(torch.randn_like(mat) * 0.5)
        zero_mat.fill_(1.5)
        vec.mul_(4.0)
    ema.update()
    with torch.no_grad():
        ema.avg[1].zero_()
    live_mat = mat.detach().clone()
    live_zero = zero_mat.detach().clone()
    live_vec = vec.detach().clone()
    avg_before = [t.detach().clone() for t in ema.avg]

    with ema.applied():
        torch.testing.assert_close(mat, avg_before[0], rtol=0, atol=0)
        torch.testing.assert_close(vec, avg_before[2], rtol=0, atol=0)
    torch.testing.assert_close(mat, live_mat, rtol=0, atol=0)

    with ema.applied(decontract=True):
        torch.testing.assert_close(mat.norm(), live_mat.norm(), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(mat / mat.norm(), avg_before[0] / avg_before[0].norm(), rtol=1e-6, atol=1e-6)
        assert torch.isfinite(zero_mat).all() and (zero_mat == 0).all()
        torch.testing.assert_close(vec, avg_before[2], rtol=0, atol=0)
    torch.testing.assert_close(mat, live_mat, rtol=0, atol=0)
    torch.testing.assert_close(zero_mat, live_zero, rtol=0, atol=0)
    torch.testing.assert_close(vec, live_vec, rtol=0, atol=0)
    for got, orig in zip(ema.avg, avg_before, strict=True):
        torch.testing.assert_close(got, orig, rtol=0, atol=0)


def test_ema_applied_decontract_is_finite_in_float16_for_zero_and_tiny_avg():
    from casmi.nn.training import EMA

    zero_mat = nn.Parameter(torch.ones(8, 8, dtype=torch.float16))
    tiny_mat = nn.Parameter(torch.full((8, 8), 10.0, dtype=torch.float16))
    ema = EMA([zero_mat, tiny_mat], decay=0.9)
    with torch.no_grad():
        ema.avg[0].zero_()
        ema.avg[1].fill_(1e-4)
    with ema.applied(decontract=True):
        assert torch.isfinite(zero_mat).all() and (zero_mat == 0).all()
        assert torch.isfinite(tiny_mat).all()
        torch.testing.assert_close(tiny_mat.float().norm(), torch.full((8, 8), 10.0).norm(), rtol=1e-2, atol=1e-2)
    assert (zero_mat == 1).all() and (tiny_mat == 10).all()


def test_freeze_gc_disables_freezes_and_restores_on_exit_and_error():
    import gc

    from casmi.nn.training import freeze_gc

    gc.enable()
    gc.unfreeze()
    assert gc.isenabled() and gc.get_freeze_count() == 0
    with freeze_gc():
        assert not gc.isenabled()
        assert gc.get_freeze_count() > 0
        with freeze_gc():
            assert not gc.isenabled()
            assert gc.get_freeze_count() > 0
        assert not gc.isenabled()
        assert gc.get_freeze_count() > 0
    assert gc.isenabled() and gc.get_freeze_count() == 0

    with pytest.raises(RuntimeError, match="boom"), freeze_gc():
        assert not gc.isenabled()
        raise RuntimeError("boom")
    assert gc.isenabled() and gc.get_freeze_count() == 0

