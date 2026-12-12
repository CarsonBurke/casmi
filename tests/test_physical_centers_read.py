"""A separate inventory must recover measured ticks and intentional sign interventions."""

import numpy as np
import pytest
from test_discovery_fit_routes_table import fixture

from scripts.discovery import physical_centers_read as check


@pytest.mark.slow(reason="Compile compact endpoint-inventory oracle on isotope fixtures")
@pytest.mark.parametrize("heavy", [0, 2])
def test_reconstructed_product_and_counterfactuals(heavy):
    data = fixture(heavy)
    v, t = data.bridge, data.paths
    points = np.flatnonzero(v.index)
    audit = check.audit(v, t, points)
    assert all(s["direct_mismatch"] == 0 and s["loss_mismatch"] == 0 for s in audit.values())
    assert all(s["uncensored"] == s["wrong_electron"] for s in audit.values())
    assert all(s["retained_heavy"] == s["wrong_heavy"] for s in audit.values())
    assert sum(s["uncensored"] for s in audit.values()) > 0
    assert bool(sum(s["retained_heavy"] for s in audit.values())) == bool(heavy)


def test_ordinary_and_alternative_carriers_do_not_merge():
    V = 4
    x = np.zeros((2, 96, 16), np.float32)
    x[:, 0, :8] = [100.0, 150.0, 250.0, 0.1, 10, 0, 6, 1]
    x[1, 0, 6] = 9
    ctx = np.zeros((2, 96, 48), np.uint16)
    a = np.zeros((2, 96, 4), np.int16)
    b = a.copy()
    a[:, 0, :] = [1, 23, 2, 1]
    b[:, 0, :] = [1, -200, 225, 2]
    use = x[..., 0] > 0
    nets = {k: check.trial.make(k) for k in check.trial.ARMS}
    result = check.earlier.block(nets, x, ctx, a, b, use, use, use)
    result["carrier"] = x[..., 6][use]
    stats = check.summarize([result])
    assert stats["tims_positive_strong"]["n"] == 2
    assert stats["tims_positive_proton_strong"]["n"] == 1
    assert stats["tims_positive_other_strong"]["n"] == 1
    assert stats["tims_positive_strong"]["physical"]["wins"] == [1.0] * V
