"""CE probability mathematics only; no neural CPU execution."""

import math

import torch

from casmi.inverse.objectives import adjusted_logits, retrieval_masks
from casmi.studies.sigreg_probe_loss_audit import NAMES, loss_diagnostic


def batch():
    return {
        "spec_valid": torch.tensor([True, True]),
        "mol_valid": torch.tensor([True, True, True, True, False]),
        "mol_hash": torch.tensor([10, 11, 20, 21, -1]),
        "target_hash": torch.tensor([10, 20]),
        "mol_formula": torch.tensor([[1, 2], [1, 2], [2, 3], [2, 3], [0, 0]]),
    }


def test_uniform_logits_partition_exact_mass_and_ce_gap():
    values = dict(zip(NAMES, loss_diagnostic(torch.zeros(2, 5), batch()).tolist(), strict=True))
    assert values["positive"] == 0.25
    assert values["owned_same_formula"] == 0.25
    assert values["other_owner_same_formula"] == 0
    assert values["different_formula"] == 0.5
    assert values["negative_total"] == 0.75
    assert math.isclose(values["global_ce"], math.log(4), rel_tol=1e-6)
    assert math.isclose(values["owned_formula_ce"], math.log(2), rel_tol=1e-6)
    assert math.isclose(values["global_minus_owned_ce"], math.log(2), rel_tol=1e-6)
    assert values["mean_owned_negative_count"] == 1
    assert values["mean_different_formula_negative_count"] == 2


def test_probability_mass_matches_actual_negative_logit_gradient_with_invalid_and_equivalent_masks():
    metadata = batch()
    metadata["spec_valid"][1] = False
    metadata["mol_hash"][3] = 10  # row0's equivalent target cannot contribute as a negative
    logits = torch.tensor([[1.0, -1.0, 0.5, 5.0, 99.0], [0.0] * 5], requires_grad=True)
    values = dict(zip(NAMES, loss_diagnostic(logits, metadata), strict=True))
    gradient = torch.autograd.grad(values["global_ce"], logits)[0]
    _, _, positive, _, eligible = retrieval_masks(metadata, 2, 5)
    actual_mass = gradient.masked_fill(~(eligible & ~positive), 0).sum()
    torch.testing.assert_close(values["negative_total"], actual_mass)
    torch.testing.assert_close(values["owned_same_formula"], gradient[0, 1])
    torch.testing.assert_close(values["different_formula"], gradient[0, 2])
    assert gradient[0, 3] == 0 and gradient[0, 4] == 0 and gradient[1].eq(0).all()
    assert values["global_minus_owned_ce"] >= 0


def test_same_formula_global_mass_and_no_off_owner_reference_fallback():
    metadata = batch()
    metadata["mol_formula"][:4] = torch.tensor([1, 2])
    logits = torch.zeros(2, 5)
    values = dict(zip(NAMES, loss_diagnostic(logits, metadata), strict=True))
    assert values["other_owner_same_formula"] == 0.5
    assert values["different_formula"] == 0
    assert values["same_formula_fraction_of_negative_mass"] == 1
    # Only one counted anchor: its own columns have no off-owner reference,
    # so the entire corrected row falls back to finite raw logits.
    metadata["spec_valid"][1] = False
    corrected, rows, _ = adjusted_logits(logits, metadata, 1.0, 32)
    assert not rows.any()
    torch.testing.assert_close(loss_diagnostic(corrected, metadata), loss_diagnostic(logits, metadata))
