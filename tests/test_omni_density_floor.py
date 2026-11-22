"""The density detection floor (`casmi.forward.kinetics.Acquisition`'s `floor="density"`, `OmniConfig.floor`): the
floor and detection scale as piecewise-linear functions of log2 of a spectrum's peak count, reading no domain; their
warm start from a domain-table checkpoint (`load_kinetics` seeds them, drops the domain rows, marks them fresh); and
the domain bit's own dropout rate (`OConfig.drop_domain`). CPU only."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from casmi.data.domains import DOMAINS
from casmi.forward.kinetics import DENSITY_KNOTS, Acquisition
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
        a.floor_density.normal_()
        a.detect_density.normal_()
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


def test_the_density_floor_reads_the_count_and_the_cut_never_the_domain():
    a = density()
    peaks = torch.tensor([5, 40, 128, 400])
    cut = torch.tensor([False, False, True, True])
    terms = a(batch(peaks, [0, 1, 2, 3]), cut, peaks)
    other = a(batch(peaks, [3, 0, 1, 1]), cut, peaks)
    assert torch.equal(terms.floor_shift, other.floor_shift) and torch.equal(terms.log_detect, other.log_detect)
    assert not torch.equal(terms.u1, other.u1)  # the rest of the acquisition still reads it
    w = a.density_weights(peaks)
    want = (w * a.floor_density[cut.long()]).sum(-1)
    torch.testing.assert_close(terms.floor_shift, want)
    torch.testing.assert_close(terms.log_detect, w @ a.detect_density)
    # Without the raw counts it reads the kept ones (u_peaks, capped at 128 here): 400 reads as 128.
    kept = a(batch(peaks, [0, 1, 2, 3]), cut)
    assert torch.equal(kept.floor_shift[:3], terms.floor_shift[:3]) and kept.floor_shift[3] == terms.floor_shift[2]
    terms.floor_shift.sum().backward()
    assert a.floor_density.grad.abs().sum() > 0 and not hasattr(a, "floor") and not hasattr(a, "log_detect")


def test_the_domain_floor_is_rung_2s():
    torch.manual_seed(0)
    a = Acquisition(ADDUCTS)
    with torch.no_grad():
        a.floor.normal_()
        a.log_detect.normal_()
    peaks, dom = torch.tensor([5, 128]), torch.tensor([1, 2])
    t = a(batch(peaks, dom), None, torch.tensor([7, 900]))  # the count does not matter here; u_peaks' cut does
    torch.testing.assert_close(t.floor_shift, torch.stack([a.floor[1, 0], a.floor[2, 1]]))
    torch.testing.assert_close(t.log_detect, a.log_detect[dom])
    with pytest.raises(ValueError, match="seeds the density"):
        a.seed_density(a.floor, a.log_detect)
    with pytest.raises(ValueError, match="floor in"):
        Acquisition(ADDUCTS, floor="peaks")


def test_seed_density_is_the_domain_mean_at_every_knot():
    a = density()
    floor, detect = torch.randn(len(DOMAINS), 2), torch.randn(len(DOMAINS))
    a.seed_density(floor, detect)
    for c in (0, 1):
        torch.testing.assert_close(a.floor_density[c], floor[:, c].mean().expand(DENSITY_KNOTS))
    torch.testing.assert_close(a.detect_density, detect.mean().expand(DENSITY_KNOTS))
    t = a(batch(torch.tensor([3, 300]), [0, 1]), torch.tensor([False, True]), torch.tensor([3, 300]))
    torch.testing.assert_close(t.floor_shift, floor.mean(0))


def test_load_kinetics_seeds_the_density_floor_and_loads_the_rest(tmp_path):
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
    assert net.query.domain_keep.tolist().count(0.0) == 1
    rec = load_kinetics(net, path)
    assert {"acquisition.floor", "acquisition.log_detect"} <= set(rec["dropped"])
    assert sorted(rec["fresh"]) == ["emission.acquisition.detect_density", "emission.acquisition.floor_density"]
    acq, ref = net.emission.acquisition, src.emission.acquisition
    torch.testing.assert_close(acq.floor_density, ref.floor.mean(0)[:, None].expand(2, DENSITY_KNOTS))
    torch.testing.assert_close(acq.detect_density, ref.log_detect.mean().expand(DENSITY_KNOTS))
    for k, t in acq.state_dict().items():
        if k not in ("floor_density", "detect_density"):
            assert torch.equal(t, ref.state_dict()[k]), k
    ck = torch.load(path, weights_only=False)
    torch.save({**ck, "model": {k: t for k, t in ck["model"].items() if k != "f.acquisition.log_detect"}},
               tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="seeds from the domain rows"):
        load_kinetics(net, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="floor in"):
        OmniConfig(cfg, floor="density")  # the pair emission has no detection floor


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
