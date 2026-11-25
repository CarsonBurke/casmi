import numpy as np
import torch

from casmi.chem import ELEMENT_MASSES, formula_vector, parse_adduct, parse_formula
from casmi.forward.acquisition import augment
from casmi.forward.data import ITEMS
from casmi.forward.likelihood import mixture_likelihood
from casmi.forward.rearrangement import Palette, RearrangementHead, mix, support
from casmi.forward.residual_resident import residual_edges
from casmi.forward.train import MoleculeBatchSampler, TrainConfig


def vectors(*formulas):
    return np.stack([formula_vector(parse_formula(f)) for f in formulas])


def test_support_uses_theoretical_adduct_and_deduplicates_charged_ions():
    precursor = vectors("C6H12O3")[0]
    palette = Palette(vectors("C4H8O2", "C3H6O"), vectors("C2H4O"))
    cuts = vectors("C3H6O")
    ids, observed = support(palette, precursor, cuts, cuts @ ELEMENT_MASSES, "[M+Na]+")
    assert ids.tolist() == [0, 2]
    for i, name in enumerate(("[M+H]+", "[M+Na]+")):
        assert abs(observed[i] - parse_adduct(name).ion_mz(palette.products[0] @ ELEMENT_MASSES)) < 1e-9

    cut_shift = vectors("C4H7O2")
    term, _ = support(palette, precursor, cut_shift, cut_shift @ ELEMENT_MASSES, "[M+Na]+")
    assert set(term) == {1, 3}  # formula 0 is already in the cut's H-shifted support


def test_residual_mix_preserves_total_mass_and_keeps_empty_support_exact():
    weights = torch.tensor([[.30, .70], [.10, .90]])
    cut = weights.log()
    head = RearrangementHead(4, 5)
    terms = torch.tensor([[0, 1, 2], [0, 1, 2]])
    logits, share = head(torch.ones(2, 4), torch.zeros(2, 4), terms)
    allowed = torch.tensor([[True, False, True], [False, False, False]])
    a, b = mix(cut, torch.arange(2), logits, allowed, share)
    torch.testing.assert_close(a.exp().sum(1) + b.exp().sum(1), torch.ones(2))
    assert torch.equal(a[1], cut[1])
    assert torch.isneginf(b[~allowed]).all()
    (-b[allowed].sum() - a.sum()).backward()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters())


def test_residual_edges_and_likelihood_share_the_measurement_model():
    mz = torch.tensor([[100.0, 80.0], [100.0, 0.0]], dtype=torch.float64)
    valid = torch.tensor([[True, False], [False, False]])
    peak_spec = torch.tensor([0, 1])
    fields, bad = residual_edges(mz, valid, torch.tensor([100.0001, 100.0], dtype=torch.float64), peak_spec, 2)
    assert bad == 0 and fields["res_edge"].tolist() == [True, False]
    batch = {"item_valid": torch.ones(2, dtype=torch.long), "row_spec": peak_spec,
             "spec_valid": torch.ones(2, dtype=torch.bool), "peak_spec": peak_spec, "e_peak": torch.tensor([1]),
             "e_item": torch.tensor([ITEMS]), "domain_id": torch.zeros(2, dtype=torch.long),
             "mode": torch.zeros(2, dtype=torch.long), "e_mz": torch.tensor([100.0]), "e_dmz": torch.zeros(1),
             "peak_w": torch.ones(2), "log_range": torch.full((2,), 4.0), "res_valid": valid} | fields
    base = torch.zeros((2, ITEMS), requires_grad=True)
    r_logit = torch.zeros((2, 2), requires_grad=True)
    share = torch.zeros(2, requires_grad=True)
    params = (torch.zeros(2), torch.zeros((1, 2)), torch.zeros(1), torch.tensor(-7.0))
    incumbent = mixture_likelihood(batch, base, *params)["spec_ll"]
    enriched = mixture_likelihood(batch, base, *params, residual=(r_logit, share))["spec_ll"]
    assert enriched[0] > incumbent[0]
    assert enriched[1] == incumbent[1]
    enriched.sum().backward()
    assert all(torch.isfinite(x.grad).all() for x in (base, r_logit, share))


def test_acquisition_censor_keeps_base_peaks_and_measured_energies():
    ce = torch.tensor([[10., 20., 30.], [10., float("nan"), 25.], [float("nan")] * 3])
    w = torch.tensor([.9, .09, .01] * 3)
    batch = {"ce": ce, "peak_w": w, "peak_spec": torch.arange(3).repeat_interleave(3)}
    seen = []
    for step in range(20):
        altered = augment(batch, torch.tensor(step))
        kept = altered["peak_w"].reshape(3, 3)
        assert (kept[:, 0] > 0).all()
        torch.testing.assert_close(kept.sum(1), torch.ones(3))
        present = altered["ce"].isfinite()
        assert torch.equal(altered["ce"][present], ce[present])
        seen.extend(present[0].sum().reshape(1).tolist())
    assert set(seen) == {0, 1, 3}


def test_acquisition_variant_draws_single_scan_bags_without_changing_validation():
    groups = {m: np.arange(6) for m in range(100)}
    cfg = TrainConfig(acquisition_augmentation=True)
    training = MoleculeBatchSampler(groups, None, None, cfg, seed=0)
    assert {len(s) for _, s in training.items()} == {1, 2, 4}
    assert training.items() == training.items()
    validate = MoleculeBatchSampler(groups, None, None, cfg, seed=0, shuffle=False, all_spectra=True)
    assert sum(len(scans) for _, scans in validate.items()) == 600
