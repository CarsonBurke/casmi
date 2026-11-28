"""Contract tests for the native v5 acquisition and molecular bridges."""

from dataclasses import replace

import torch

from casmi.forward.data import N_BOND_CODES
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.molstore import N_ATOM_FEAT
from casmi.spectra import MAX_CE_VALUES
from casmi.specworld.contracts import MolBatch, SpecWorldConfig
from casmi.specworld.packed_physics import PackedHybridFragPhysics
from casmi.specworld.trunk import MolTrunk


def test_native_parameters_and_full_ce_ordinals():
    cfg = ForwardConfig(d_model=16, n_layers=1, n_heads=2, d_pair=8, library=False, noise_gate="peak")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        native = ForwardModel(cfg)
        torch.manual_seed(41)
        packed = PackedHybridFragPhysics(cfg)
    state = packed.state_dict()
    assert set(state) - set(native.state_dict()) == {"cond.ce_ordinals.weight"}
    for name, value in native.state_dict().items():
        torch.testing.assert_close(state[name], value, atol=0, rtol=0)

    i = torch.zeros(2, dtype=torch.long)
    ce = torch.full((2, MAX_CE_VALUES), torch.nan)
    ce[:, :3] = torch.tensor([[20., 40., 60.], [60., 40., 20.]])
    mass = torch.full((2,), 500.)
    reference = native.cond(i, i, i, i, ce, mass)
    torch.testing.assert_close(packed.cond(i, i, i, i, ce, mass), reference, atol=0, rtol=0)
    with torch.no_grad():
        packed.cond.ce_ordinals.weight[0, 0] = 1.
    result = packed.cond(i, i, i, i, ce, mass)
    assert (result[0] - result[1]).abs().max() > 1e-4
    missing = torch.full_like(ce, torch.nan)
    torch.testing.assert_close(packed.cond(i, i, i, i, missing, mass), native.cond(i, i, i, i, missing, mass))


def test_packed_graph_uses_shared_slot_and_fragment_contract():
    cfg = SpecWorldConfig(d_model=16, n_heads=2, d_slot=4)
    packed = PackedHybridFragPhysics(ForwardConfig(
        d_model=cfg.d_model, n_heads=cfg.n_heads, n_layers=1, d_pair=8, library=False, noise_gate="peak",
    )).eval()
    slots = MolTrunk(cfg).eval()
    atom = torch.zeros(1, 2, 3, N_ATOM_FEAT)
    mask = torch.tensor([[[True, True, False], [True, True, True]]])
    code = torch.full((1, 2, 3, 3), N_BOND_CODES, dtype=torch.long)
    wl = torch.zeros((1, 2, 3, cfg.wl_radii), dtype=torch.long)
    batch = MolBatch(atom, mask, code, wl, mask.any(-1), torch.zeros((1, 2), dtype=torch.long),
                     frag_mask=mask[:, :, None], frag_valid=mask.any(-1)[..., None])
    result = packed.mol.forward_state(batch, slots.encode_slots)
    result.validate(cfg)
    assert torch.isfinite(result.h_atom).all()
    assert (result.h_atom[~mask] == 0).all()
    expected = result.h_atom[:, 0].sum(1) / mask[:, 0].sum(-1, keepdim=True)
    torch.testing.assert_close(result.h_frag[:, 0, 0], expected)
    remasked = replace(batch, cand_valid=torch.tensor([[True, False]]))
    masked = packed.mol.forward_state(remasked, slots.encode_slots)
    torch.testing.assert_close(masked.h_atom[:, 0], result.h_atom[:, 0])
    assert (masked.h_atom[:, 1] == 0).all() and (masked.psi_slots[:, 1] == 0).all()
