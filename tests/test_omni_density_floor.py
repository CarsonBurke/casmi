"""The density detection floor (`casmi.forward.kinetics.Acquisition`'s `floor="density"`, `OmniConfig.floor`): the
domain row plus offsets piecewise linear in log2 of a spectrum's peak count; a domain-table checkpoint loads as the
same function (`load_kinetics`: the offsets fresh at zero); a run recorded before the field resumes; and the domain
bit's own dropout rate (`OConfig.drop_domain`). CPU only."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from casmi.forward.kinetics import Acquisition
from casmi.spectra import MAX_CE_VALUES

ADDUCTS = ("[M+H]+", "[M-H]-")


def batch(peaks, dom) -> dict[str, torch.Tensor]:
    S = len(peaks)
    ce = torch.full((S, MAX_CE_VALUES), math.nan)
    ce[:, 0] = 30.0
    return {"u_adduct": torch.zeros(S, dtype=torch.long), "u_domain": torch.as_tensor(dom),
            "u_ce": ce, "u_pmz": torch.full((S,), 400.0, dtype=torch.float64),
            "u_peaks": torch.as_tensor(peaks).clamp(max=128), "u_drop": torch.zeros(S, dtype=torch.long)}


def density(seed: int = 0) -> Acquisition:
    torch.manual_seed(seed)
    a = Acquisition(ADDUCTS, floor="density")
    with torch.no_grad():
        for p in (a.floor, a.log_detect, a.floor_density, a.detect_density):
            p.normal_()
    return a


def test_density_weights_are_hats_over_log2_counts():
    a = density()
    peaks = torch.tensor([0, 1, 2, 3, 4, 300, 512, 5000])
    w = a.density_weights(peaks)
    torch.testing.assert_close(w.sum(-1), torch.ones(len(peaks)))
    onehot = {0: 0, 1: 0, 2: 1, 4: 2, 512: 9, 5000: 9}  # below 1 and past 512: the end knots
    for i, p in enumerate(peaks.tolist()):
        if p in onehot:
            assert w[i, onehot[p]] == 1, p
    t = math.log2(3) - 1
    torch.testing.assert_close(w[3, 1:3], torch.tensor([1 - t, t]))
    assert (w[5] > 0).sum() == 2 and w[5, 8] > 0 and w[5, 9] > 0


def test_the_density_floor_is_the_domain_row_plus_the_counts_offset():
    a = density()
    peaks, dom = torch.tensor([5, 40, 128, 400]), torch.tensor([0, 1, 2, 3])
    cut = torch.tensor([False, False, True, True])
    terms = a(batch(peaks, dom), cut, peaks)
    w = a.density_weights(peaks)
    row = a.floor[dom, cut.long()]
    torch.testing.assert_close(terms.floor_shift, row + (w * a.floor_density[cut.long()]).sum(-1))
    torch.testing.assert_close(terms.log_detect, a.log_detect[dom] + w @ a.detect_density)
    # Without the raw counts it reads the kept ones (u_peaks, capped at 128 here): 400 reads as 128.
    kept = a(batch(peaks, dom), cut)
    torch.testing.assert_close(kept.floor_shift[3] - a.floor[3, 1], terms.floor_shift[2] - a.floor[2, 1])
    terms.floor_shift.sum().backward()
    assert a.floor_density.grad.abs().sum() > 0 and a.floor.grad.abs().sum() > 0


def test_at_zero_offsets_the_density_floor_is_rung_2s():
    torch.manual_seed(0)
    plain = Acquisition(ADDUCTS)
    with torch.no_grad():
        plain.floor.normal_()
        plain.log_detect.normal_()
    grown = Acquisition(ADDUCTS, floor="density")
    missing, unexpected = grown.load_state_dict(plain.state_dict(), strict=False)
    assert sorted(missing) == ["detect_density", "floor_density"] and not unexpected
    peaks, dom = torch.tensor([5, 128, 900]), torch.tensor([1, 2, 0])
    for p in (None, torch.tensor([7, 300, 900])):  # the domain form reads no count
        x, y = plain(batch(peaks, dom), None, p), grown(batch(peaks, dom), None, p)
        assert torch.equal(x.floor_shift, y.floor_shift) and torch.equal(x.log_detect, y.log_detect)
    with pytest.raises(ValueError, match="floor in"):
        Acquisition(ADDUCTS, floor="peaks")


def test_load_kinetics_leaves_the_offsets_fresh_and_loads_the_rest(tmp_path):
    from test_omni_train import _kin_checkpoint

    from casmi.forward.model import ForwardConfig
    from casmi.omni.model import OmniConfig, OmniModel
    from casmi.omni.train import load_kinetics

    cfg = ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32, n_adducts=2, noise_gate="peak", noise_dim=16,
                        library=False)
    path = tmp_path / "ema_7.pt"
    src = _kin_checkpoint(path, cfg, ADDUCTS)
    torch.manual_seed(0)
    net = OmniModel(OmniConfig(cfg, emission="kinetics", adducts=ADDUCTS, prior="none", query=True, floor="density"))
    rec = load_kinetics(net, path)
    assert sorted(rec["fresh"]) == ["emission.acquisition.detect_density", "emission.acquisition.floor_density"]
    assert not any(k.startswith("acquisition.") and "lib" not in k for k in rec["dropped"])
    acq, ref = net.emission.acquisition, src.emission.acquisition
    assert not acq.floor_density.any() and not acq.detect_density.any()
    for k, t in ref.state_dict().items():
        assert torch.equal(acq.state_dict()[k], t), k
    with pytest.raises(ValueError, match="floor in"):
        OmniConfig(cfg, floor="density")  # the pair emission has no detection floor


def test_a_run_recorded_before_a_network_field_resumes_at_its_default():
    from casmi.forward.model import ForwardConfig
    from casmi.omni.model import OmniConfig
    from casmi.omni.train import _omni_record, recorded_omni

    oc = OmniConfig(ForwardConfig(d_model=64, n_layers=2, n_heads=4, n_adducts=2, noise_gate="peak"),
                    emission="kinetics", adducts=ADDUCTS)
    old = {k: v for k, v in _omni_record(oc).items() if k != "floor"}
    assert recorded_omni(old) == _omni_record(oc)
    assert recorded_omni(old | {"floor": "density"}) != _omni_record(oc)
    assert recorded_omni(old | {"gone": 1}) != _omni_record(oc)  # a removed field still differs


def test_drop_domain_raises_the_domain_bit_alone():
    from types import SimpleNamespace

    from casmi.omni.contracts import DROP_BITS
    from casmi.omni.train import drop_rates

    def rates(**kw):  # the two fields `drop_rates` reads
        return drop_rates(SimpleNamespace(**({"cond_dropout": 0.0, "drop_domain": 0.0} | kw)))

    assert list(DROP_BITS) == ["domain", "adduct"]
    assert rates(cond_dropout=0.2) == (0.2, 0.2)
    assert rates(cond_dropout=0.2, drop_domain=0.5) == (0.5, 0.2)
    assert rates(cond_dropout=0.6, drop_domain=0.5) == (0.6, 0.6)
    # One draw per (slot, bit) against each bit's rate (`OmniCollator`): the adduct bits do not move.
    u = np.random.default_rng(0).random((1000, 2))
    low, high = u < np.asarray((0.2, 0.2)), u < np.asarray((0.5, 0.2))
    assert np.array_equal(low[:, 1], high[:, 1]) and (high[:, 0] >= low[:, 0]).all()
    assert 0.45 < high[:, 0].mean() < 0.55
