"""Physical units on one weak centroid shared by two synthetic graphs."""

import hashlib
import json
import math

import numpy as np
import pytest
import torch

from casmi.forward.physics_v5 import grass_safe_weights
from casmi.forward.serve_scorer import compute_peak_posterior_attribution
from casmi.v33.joint_forward_pairformer import _compute_channel_conditioned_row_col_states
from casmi.v34.physical_grid import GLOBAL_CHANNELS, OBS_CHANNELS, PhysicalGrid, PhysicalResponse
from casmi.v34.response import ResponseReader
from scripts.v33 import issue_physical as issue
from scripts.v34.fit_response import fit_scale, standardize


@pytest.fixture
def evidence():
    # A strong precursor outside the selected fragment window still sets the weight scale.
    weight, _ = grass_safe_weights(
        torch.tensor([1.0, 0.00046]) / 1.00046, torch.tensor([0, 0]), torch.tensor([True]), tau=0.01
    )
    w = weight[1].repeat(2)
    p = torch.tensor([1e-7, 1e-6])
    rows = torch.arange(2)
    edges = rows * 2  # one matched item per graph, one unmatched
    fragments = torch.arange(3)
    cuts = torch.tensor([1, 3, 2])
    noise = torch.full((2,), -6.0)
    ll = noise + math.log(2)
    # The older scorer shares the log-residual formula but uses the minimum cuts per row.
    attrib = compute_peak_posterior_attribution(
        log_p_det=torch.stack((p, 1 - p), 1).log(),
        iv=torch.tensor([3, 3]),
        ep=rows,
        ei=edges,
        dm=torch.zeros(2),
        emz=torch.full((2,), 100.0),
        n_edges=2,
        row_spec=rows,
        pair_row=torch.tensor([0, 0, 1]),
        pair_frag=fragments,
        frag_cuts=cuts,
        peak_spec=rows,
        peak_w_safe=w,
        peak_ll=ll,
        peak_noise=noise,
        log_range=-noise,
        domain_id=torch.zeros_like(rows),
        mode=torch.zeros_like(rows),
        offset_ppm=torch.zeros(1, 1),
        log_sigma_ppm=torch.zeros(1),
        log_sigma_abs=torch.zeros(1),
    )
    minimum = attrib[:, 4].clone()
    # Live Forward conditions the cut expectation on the matched item. X has 1:3 odds.
    _, depth, inverse = _compute_channel_conditioned_row_col_states(
        edges,
        torch.tensor([[1.0, 1.0], [3.0, 1.0], [1.0, 1.0]]).log(),
        None,
        torch.tensor([0, 2, 3]),
        torch.tensor([2, 1]),
        fragments,
        None,
        cuts / 3,
        n_items=2,
        d_fp=0,
    )
    attrib[:, 4] = depth[inverse]
    result = dict(
        obs_peak_matched=torch.ones(2),
        obs_peak_explained=torch.full((2,), 0.5),
        obs_peak_llr=torch.zeros(2),
        obs_peak_ll=ll,
        obs_p_pred=p,
        obs_w_safe=w,
        obs_attrib_6=attrib,
        ll_fwd=torch.tensor([-3.0, -4.0]),
        ll_obs=torch.tensor([-2.0, -2.5]),
        unmatched_mass=torch.tensor([0.2, 0.4]),
        smooth_log_m=torch.tensor([-0.2, -0.3]),
    )
    meta = dict(
        n_inst=2,
        inst_mc_rows=np.arange(2),
        unique_sids=np.array([0]),
        inst_to_uspec=np.zeros(2, int),
        inst_peak_counts=np.ones(2, int),
        inst_peak_starts=np.arange(2),
    )
    grid = PhysicalGrid.from_forward(result, meta, scan_ids=[0, 0], rows=[0, 1], off=[0, 1, 2], slots=[0, 0])
    return grid, minimum


def test_cut_order_reverses_under_row_minimum(evidence):
    grid, minimum = evidence
    torch.testing.assert_close(minimum, torch.tensor([1 / 3, 2 / 3]))
    torch.testing.assert_close(grid.obs[:, 12], torch.tensor([5 / 6, 2 / 3]))
    obs, g = grid.pairs([0], [[0, 1]])
    cols = issue._reduce(obs.numpy(), g.numpy(), np.array([1]))
    assert cols["evidence.shared.cuts"][0] == pytest.approx(1 / 6)


def test_weight_floor_reverses_absolute_error_before_calibration(evidence, monkeypatch):
    grid, _ = evidence
    p, w = grid.obs[:, 4], grid.obs[:, 7]
    assert 0 < w[0] < p[0] < p[1]
    assert abs(torch.log(w / p))[0] < abs(torch.log(w / p))[1]
    torch.testing.assert_close(grid.obs[:, 9], torch.tensor([math.log(10), 0.0]))
    obs, g = grid.pairs([0], [[0, 1]])
    cols = issue._reduce(obs.numpy(), g.numpy(), np.array([1]))
    assert cols["conditional.shared.under"][0] == pytest.approx(math.log(10 / 8), abs=1e-6)
    assert cols["conditional.shared.over"][0] == 0
    imbalance = (w - p) / (w + p + 1e-8)
    assert imbalance[1] < imbalance[0] < 0
    assert cols["conditional.shared.imbalance"][0] == pytest.approx(
        float(imbalance[0] - imbalance[1]), abs=1e-7
    )
    # Isolate the effect with a synthetic negative error coefficient and nonunit RMS.
    key = "conditional.shared.absolute"
    payload = json.dumps(
        dict(
            schema=issue.SCHEMA,
            forward=issue.FORWARD,
            columns=list(cols),
            scale=[0.5 if k == key else 1 for k in cols],
            beta=[-1 if k == key else 0 for k in cols],
        )
    ).encode()
    monkeypatch.setattr(issue, "PACKAGE", hashlib.sha256(payload).hexdigest())
    scores = issue.PhysicalIssuer(payload).score_grid(grid, [0, 0], [[0, 1], [1, 0]])
    np.testing.assert_allclose(scores["raw"], [1, -1])
    np.testing.assert_allclose(scores["conditional"], (1 - 2 * math.log(10)) * np.array([1, -1]), atol=2e-6)


def test_neural_scaling_preserves_channel_order_and_candidate_differences(evidence):
    grid, _ = evidence
    assert OBS_CHANNELS == issue.OBS and GLOBAL_CHANNELS == issue.GLOBAL
    torch.testing.assert_close(grid.obs[:, 14:], torch.tensor([[-2.0, -3.0], [-2.5, -4.0]]))
    x = grid.obs.unsqueeze(0)
    mean, scale = fit_scale(x.asinh(), torch.tensor([True]))
    reader = PhysicalResponse(
        grid,
        ResponseReader(16, width=4, layers=0).eval(),
        (mean, scale),
        [0],
        [0, 1],
        torch.zeros(1, 8),
        amp_dtype=None,
    )
    torch.testing.assert_close(reader.features, standardize(x, mean, scale)[0])
    # For two values the population SD before regularization is half the gap.
    gap = x[0, 0, 9].asinh() / 2
    expected = torch.asinh(gap / torch.sqrt(gap.square() + 1e-6))
    torch.testing.assert_close(reader.features[:, 9], torch.stack((expected, -expected)))
    assert reader.features[0, 5] < reader.features[1, 5]
