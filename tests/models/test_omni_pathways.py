"""Check the pathway treatment and formula-first control on the matched geometry."""

import pytest
import torch

from casmi.omni.contracts import StructureOut
from casmi.omni.pathways import FragmentPathways


@pytest.fixture
def geometry():
    states = torch.tensor([[-1.], [1.], [0.], [0.], [8.]], requires_grad=True)
    acq = {
        "u_ce": torch.tensor([[40., float("nan")], [0., 10.], [float("nan"), float("nan")]]),
        "u_adduct": torch.tensor([0, 0, 1]),
        "inst_spec": torch.tensor([1, 0, 2]),
        "spec_valid": torch.tensor([True, True, False]),
        "slot_formula": torch.tensor([0, 0, 1, 1, 2]),
        "formula_vec": torch.zeros((2, 1)),
        "row_spec": torch.tensor([0, 0, 1, 1, 2]),
        "row_formula": torch.tensor([0, 1, 0, 1, 0]),
        "pair_row": torch.arange(5).repeat_interleave(2),
        "pair_frag": torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4, 4]),
    }
    return StructureOut(states, torch.empty(0)), acq


def head(early):
    model = FragmentPathways(1, ("[M+H]+", "[M-H]-"), before_pooling=early, width=1)
    with torch.no_grad():
        model.fragment.weight.fill_(1.)
        model.fragment.bias.zero_()
        model.adduct.weight.zero_()
        model.energy.weight.zero_()
        model.energy.weight[1, 0] = 1.
    return model


@pytest.mark.parametrize("early", [False, True])
def test_pathways_initialize_to_identity_and_freeze_fragment_states(geometry, early):
    structure, batch = geometry
    model = head(early)
    prices = model(structure, None, batch, {}, None)["row_price"]
    assert prices.shape == (5, 1)
    assert torch.equal(prices, torch.zeros_like(prices))
    prices.sum().backward()
    assert structure.frag.grad is None
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.value.grad.item() > 0.


def test_formula_first_blends_paths_before_conditioning(geometry):
    structure, batch = geometry
    late, early = head(False), head(True)
    with torch.no_grad():
        late.value.fill_(1.)
        early.load_state_dict(late.state_dict())
    late_price = late(structure, None, batch, {}, None)["row_price"][:, 0]
    early_price = early(structure, None, batch, {}, None)["row_price"][:, 0]
    torch.testing.assert_close(late_price[::2][:-1], late_price[1::2])
    torch.testing.assert_close(early_price[1::2], late_price[1::2])
    assert not torch.isclose(early_price[0], late_price[0], atol=1e-4)
    assert not torch.isclose(early_price[2], late_price[2], atol=1e-4)
    assert not torch.isclose(early_price[0] - late_price[0], early_price[2] - late_price[2], atol=1e-4)
    assert early_price[-1] == late_price[-1] == 0.


def test_live_fragment_energy_nodes_start_at_v4_then_backpropagate(geometry):
    from casmi.forward.kinetics import INVALID, SpectrumTerms
    from casmi.omni.pathways import FragmentEnergyPathways

    structure, batch = geometry
    head = FragmentEnergyPathways(1, ("[M+H]+", "[M-H]-"), width=1)
    with torch.no_grad():
        head.fragment.weight.fill_(1.)
        head.fragment.bias.zero_()
        head.adduct.weight.zero_()
        head.energy.weight.zero_()
        head.energy.weight[1, 1] = 1.
    u1 = torch.zeros(3, 4, requires_grad=True)
    u2 = torch.tensor([[.5, 1.5, 0., 0.], [-1.5, .75, 0., 0.], [0., 0., 0., 0.]], requires_grad=True)
    log_pi = torch.tensor([[0., 0., INVALID, INVALID]]).expand(3, 4)
    spec = SpectrumTerms(u1, u2, log_pi, *([None] * 8))
    got = head(structure.frag, batch, spec)
    assert got.shape == (5, 4)
    assert torch.equal(got, torch.zeros_like(got))

    with torch.no_grad():
        head.value.fill_(1.)
    got = head(structure.frag, batch, spec)
    assert not torch.isclose(got[0, 0], got[0, 1])
    assert not torch.isclose(got[0, 0] - got[1, 0], got[0, 1] - got[1, 1])
    assert torch.count_nonzero(got[:, 2:]) == torch.count_nonzero(got[-1]) == 0
    got[:2, :2].sum().backward()
    assert structure.frag.grad[:4].abs().sum() > 0
    assert u2.grad[1, :2].abs().sum() > 0
    assert torch.count_nonzero(u2.grad[:, 2:]) == 0
