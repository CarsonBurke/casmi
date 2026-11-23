"""`casmi.training.ema_weights`: a checkpoint's EMA list lands on its parameters by name when the modules'
registration order has moved since the checkpoint was written (de5d91f1 moved a trunk block's layers)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from casmi.training import ema_weights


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
    """The same parameters, registered in another order."""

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
    from casmi.training import require_saved_order

    old = Old()
    saved, _ = checkpoint(old)
    require_saved_order(old, list(old.parameters()), saved["model"])
    new = New()
    with pytest.raises(RuntimeError, match="another order"):
        require_saved_order(new, list(new.parameters()), saved["model"])
