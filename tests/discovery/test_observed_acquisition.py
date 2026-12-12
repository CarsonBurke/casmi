from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi import chem
from casmi.inverse import observed_acquisition as field
from scripts.discovery import observed_search_acquisition_fit as fit


def test_held_target_does_not_move_fit():
    n = 16
    x = torch.arange(64, dtype=torch.float64).reshape(32, -1)
    nuisance = torch.tensor([0.1, 0.03], dtype=x.dtype)
    orders = torch.tensor([2] * n)
    folds = np.arange(n) % 4 + 1
    answers = np.arange(n) % 2

    def fit_weights():
        return fit.regress(x, x, torch.zeros(32, dtype=x.dtype), orders, answers, folds, nuisance, 2)[0]

    before = fit_weights()
    answers[folds == 2] = 1 - answers[folds == 2]
    assert torch.equal(before, fit_weights())
    _, train, held = fit.partition(answers, folds, 2)
    assert set(folds[train]) == {1, 3, 4} and set(folds[held]) == {2}


def test_no_carrier_index_or_calibration_store():
    assert field.WIDTH == 22
    assert not any(name.startswith(("quality", "apex", "peak_direction", "chno")) for name in field.CARRIER)
    x = np.linspace(-1.0, 1.0, 2 * field.WIDTH).reshape(2, -1)
    w = np.sin(np.arange(field.WIDTH))
    np.testing.assert_allclose(field.transport(x, w), x.astype(np.float16) @ w, atol=1e-12)
    with pytest.raises(ValueError, match="invalid acquisition"):
        field.transport(x, w[:-1])


@pytest.mark.slow(reason="Compile unique physical branch projection")
def test_unique_measurement_controls_and_duplicate_cells():
    atoms = np.stack([chem.formula_vector(chem.parse_formula(f)) for f in ("C9H14O4", "C6H12O6")])
    g = SimpleNamespace(mass=atoms @ chem.ELEMENT_MASSES, formula=atoms)
    q = SimpleNamespace(
        _vocab=("[M+H]+", "[M-H]-"),
        owner_offsets=np.array([0, 2, 3]),
        precursor_mz=np.array([187.093, 187.093, 179.058]),
        adduct_id=np.array([0, 0, 1], np.int16),
        peak_off=np.array([0, 5, 13, 29]),
    )
    n = np.array([2, 0, 1])
    x = field.observations(q, n)
    assert x.counts.tolist() == [1, 0, 1] and x.values[:, :2].tolist() == [[2, 6.5], [1, 16]]
    groups = np.array([[0, 0, 1], [-1, -1, -1], [-1, 1, 1]])
    z = field.correction(q, n, g, groups, np.ones(field.WIDTH))
    assert z[0, 0] == z[0, 1] and z[2, 1] == z[2, 2] and not z[groups < 0].any()
    np.testing.assert_array_equal(
        field.correction(q, n, g, groups[:, ::-1], np.ones(field.WIDTH)), z[:, ::-1]
    )


def test_train_audit_reproduces_signed_fold_order():
    folds = np.array([4, 2, 1, 3, 2, 4, 3, 1])
    y = np.r_[0, -1, 0, 0, 0, 0, 0, 0]
    masked, train, held = fit.partition(y, folds, 3)
    assert train.tolist() == [2, 7, 1, 4, 0, 5]
    assert held.tolist() == [3, 6]
    assert masked.tolist() == [0, -1, 0, -1, 0, 0, -1, 0]
