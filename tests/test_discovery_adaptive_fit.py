from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import adaptive_fit as fit


def test_recurrence_roles_bound_to_stored_measurements():
    x = SimpleNamespace(
        owners=np.array([1, 3]), owner_offsets=np.array([0, 1, 3]), scan=np.array([12, 21, 23])
    )
    s = SimpleNamespace(
        **vars(x),
        width=fit.recurrence_spectra.WIDTH,
        sha256=fit.recurrence_spectra.FIT,
        indptr=np.array([0, 2, 3]),
        indices=np.array([0, 69631, 65536]),
        values=np.array([1.0, -1.0, 0.1]),
    )
    index, weight = fit.upload(x, s, torch.device("cpu"))
    assert index.tolist() == [[0, 69631], [65536, 69632]]
    assert weight[0, 1] == -1 and weight[1, 1] == 0
    s.scan = s.scan[::-1]
    with pytest.raises(ValueError):
        fit.upload(x, s, torch.device("cpu"))


def test_new_evidence_and_replay_only_in_prespecified_trials():
    assert fit.REPLAY == ("replay", "adaptive")
    with torch.device("meta"):
        for name in fit.ARMS:
            model = fit.make(name)
            assert (model.mass.shape[0] == 69632) == (name in ("recurrence", "adaptive"))
            assert (model.mass.shape[1] == 2048) == (name in ("wide", "adaptive"))
            assert (model.query.out_features == 1024) == (name in ("structure", "adaptive"))
    with pytest.raises(ValueError):
        fit.make("joint")
