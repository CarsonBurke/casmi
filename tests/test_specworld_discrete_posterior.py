from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from casmi.chem import ELEMENTS
from casmi.specworld.contracts import SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.substructure import FrozenSubstructure
from scripts.specworld import discrete_posterior as posterior


def test_calibration_partition_excludes_cross_key_copy_components(monkeypatch):
    flow = SimpleNamespace(
        scans=np.arange(7), scan_member=np.arange(7), key_ids=np.arange(7),
        fit=np.array([0, 1, 2, 3, 4]), held=np.array([5, 6]),
    )
    roots = np.array([0, 0, 2, 3, 4, 5, 6])
    monkeypatch.setattr(posterior, "_copy_roots", lambda flow: (roots, {}))
    monkeypatch.setattr(posterior, "CAL_KEYS", 1)
    monkeypatch.setattr(posterior, "AUDIT_KEYS", 1)

    grad, cal, audit = posterior._roles(flow)
    assert set(grad) >= {0, 1}
    assert set(np.concatenate((cal, audit))) <= {2, 3, 4}
    np.testing.assert_array_equal(np.sort(np.concatenate((grad, cal, audit))), flow.fit)
    assert len(grad) == 3


def test_shared_live_encoding_keeps_fingerprint_posterior_spectrum_only():
    cfg = SpecWorldConfig(d_model=32, n_heads=4, spec_layers=1, d_slot=8, dropout=0)
    model = FrozenSubstructure(cfg, 2).eval()
    query = SpecAnalogBatch(
        torch.tensor([[50., 72.]]), torch.tensor([[.6, .4]]), torch.tensor([[0, 0]]),
        torch.ones(1, 2, dtype=torch.bool), torch.tensor([[0]]),
        torch.full((1, 1, 3), torch.nan), torch.tensor([[120.]]), torch.ones(1, 1, dtype=torch.long),
    )
    query_with_donors = replace(
        query, analog_peak_mz=torch.tensor([[[50., 62.]]]), analog_peak_int=torch.ones(1, 1, 2),
        analog_pmz=torch.tensor([[110.]]), analog_valid=torch.ones(1, 1, dtype=torch.bool),
    )
    formula = torch.ones(1, len(ELEMENTS))
    without_donors, fp = model(query, formula)
    with patch.object(model, "_encode_query", wraps=model._encode_query) as encode:
        with_donors, fp_with_donors = model(query_with_donors, formula, with_analog=True)
    assert encode.call_count == 1
    assert fp.shape == (1, 8192)
    assert (fp >= 0).all() and (fp <= 1).all()
    torch.testing.assert_close(fp, fp_with_donors)
    assert without_donors.peak_shift_ev[..., :3].count_nonzero() == 0
    assert with_donors.peak_shift_ev[..., :3].count_nonzero() > 0
    torch.testing.assert_close(model(query_with_donors).h_peak, with_donors.h_peak)
    state, _ = model.encode(query_with_donors, with_analog=True)
    hypotheses = torch.stack((formula, formula * 2), dim=1)
    by_formula = model.probabilities(state, hypotheses)
    assert by_formula.shape == (1, 2, 8192)
    torch.testing.assert_close(by_formula[:, 0], fp)
    torch.testing.assert_close(by_formula[:, 1], model(query, formula * 2)[1])
