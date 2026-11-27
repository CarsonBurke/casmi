import math

import torch

from casmi.chem import ELECTRON, ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS
from casmi.e2s.gpumatch import COL_CARRIER, columns, item_mz
from casmi.forward.data import ITEMS
from casmi.forward.isotopes import isotopologue_reference
from casmi.kernels.match_lik import match_likelihood
from scripts.forward_v3.isotopes import IsotopeLikelihood


def test_chloride_satellite_matches_and_preserves_each_ion_weight():
    model = IsotopeLikelihood(("[M+Cl]-",))
    comp = torch.zeros((2, len(ELEMENTS)), dtype=torch.int64)
    comp[:, [ELEMENT_INDEX[e] for e in ("C", "H", "O")]] = torch.tensor([[7, 8, 2], [14, 18, 6]])
    masses = torch.as_tensor(ELEMENT_MASSES)
    neutral = comp.to(masses.dtype) @ masses
    chlorine = masses[ELEMENT_INDEX["Cl"]]
    pmz = (neutral[1] + chlorine + ELECTRON).reshape(1)
    batch = dict(
        row_mass=torch.stack((neutral[0], neutral.new_zeros(()))),
        row_h=torch.tensor([8, 0]),
        row_o=torch.tensor([2, 0]),
        row_spec=torch.tensor([0, 1]),
        row_formula=torch.tensor([0, 0]),
        inst_mol_formula=torch.tensor([1, 1]),
        formula_vec=comp,
        adduct_id=torch.zeros(2, dtype=torch.int64),
        spec_charge=torch.tensor([-1, 0]),
        spec_carrier_mass=torch.stack((chlorine, chlorine.new_zeros(()))),
        spec_carrier_h=torch.tensor([0, 0]),
        spec_pmz=torch.cat((pmz, pmz.new_zeros(1))),
        spec_valid=torch.tensor([True, False]),
        peak_spec=torch.tensor([0, 1]),
        peak_w=torch.tensor([1.0, 0.0]),
        domain_id=torch.zeros(2, dtype=torch.int64),
        mode=torch.zeros(2, dtype=torch.int32),
        log_range=torch.cat((pmz.log().float(), torch.zeros(1))),
    )
    shift, loss, carrier = columns(neutral.device)
    plain = (shift == 0) & (loss == 0)
    carrier_idx = torch.where(plain & (carrier == 1))[0].item()
    proton_idx = torch.where(plain & (carrier == 0))[0].item()
    logits = torch.zeros((2, ITEMS), requires_grad=True)
    with torch.no_grad():
        logits[0, carrier_idx] = 4.0
    rows, split = model.isotope_logits(batch, logits)
    orders = split[rows["iso_inv"]].reshape(3, *logits.shape)
    torch.testing.assert_close(orders.logsumexp(0), logits)
    isotope_pos = rows["iso_inv"].reshape(3, -1)[2, 0]
    assert rows["row_cols"][isotope_pos] == COL_CARRIER
    assert orders[2, 0, proton_idx].exp() == 0
    assert orders[2, 0, carrier_idx].exp() > 0

    reference = isotopologue_reference({"C": 7, "H": 8, "O": 2, "Cl": 1})
    neutral_loss = isotopologue_reference({"C": 7, "H": 10, "O": 4})
    weights = torch.tensor([1 + neutral_loss[1:, 0].sum(), reference[1, 0] * (1 + neutral_loss[1, 0]),
                            reference[2, 0]], dtype=torch.float32)
    torch.testing.assert_close((orders[:, 0, carrier_idx] - logits[0, carrier_idx]).exp(), weights / weights.sum())
    torch.testing.assert_close(rows["row_shift"][isotope_pos], torch.tensor(reference[2, 1]))
    observed = item_mz(neutral[0], torch.tensor(-1.0), chlorine, shift[carrier_idx], loss[carrier_idx],
                       carrier[carrier_idx]) + reference[2, 1]
    batch["peak_mz"] = torch.stack((observed, observed.new_zeros(())))
    gate = torch.full((2,), -1.0, requires_grad=True)
    measure = torch.zeros((1, 2)), torch.tensor([math.log(4.0)]), torch.tensor(math.log(.001))
    kwargs = dict(edges=32, hits=8, per_peak=True)
    mono = match_likelihood(batch, logits, gate, *measure, **kwargs)
    isotopic = model(batch, logits, gate, *measure, **kwargs)
    assert mono["explained"][0] == 0
    assert isotopic["explained"][0] > 0.99
    assert isotopic["spec_ll"][0] > mono["spec_ll"][0]
    isotopic["spec_ll"].sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[0, carrier_idx] > 0
    assert torch.isfinite(gate.grad).all()
