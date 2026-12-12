import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33 import joint_forward_pairformer as live
from casmi.v33 import weak_ions as weak
from casmi.v33.async_pack import prepack_joint_batch_host
from scripts.v33 import profile_weak_ions as diag


def _fixture():
    # .002 * 11 clears the .02 floor only as a sum. The 73 Da center is
    # vetoed solely by a raw peak. The near 45 Da bins share a support set.
    mz = [41.0] * 11 + [42.0, 43.0, 73.0, 45.0, 45.01, 95.0]
    pp = torch.tensor([[0.002] * 11 + [0.1, 0.001, 0.01, 0.019, 0.003, 0.01]])
    return dict(
        row_ion_mz=torch.tensor([mz], dtype=torch.float64),
        row_log_p_det=pp.log() + 3,
        row_spec=torch.tensor([0]),
        z_s_safe=torch.tensor([3.0]),
        row_item_valid=torch.ones_like(pp, dtype=torch.bool),
    )


def test_support_repeats_only_for_matching_lane_sets():
    z, sig = diag._rematch(
        _fixture(), live.JointForwardPairformerConfig(), np.zeros((1, 4), int), [41.0, 45.0, 45.01, 44.0]
    )
    np.testing.assert_allclose(z, [[0.022, 0.022, 0.022, 0.0]], rtol=2e-6)
    assert sig[1] == sig[2] and sig[0] != sig[1] and not sig[3]


def test_weak_measured_and_counterfactual_absent_columns_have_separate_denominators():
    cfg = live.JointForwardPairformerConfig()
    pack = SimpleNamespace(
        spectra=SimpleNamespace(
            off=np.array([0, 4]), mz=np.array([42.0, 43.0, 80.0, 95.0]), precursor_mz=[95.0]
        ),
        eff_bags=[SimpleNamespace(scan_raw_mz=[[73.0]])],
        bag_scans=[np.array([0])],
        cand_scan_inst_per_bag=[np.array([[0]])],
        obs_infos=[dict(obs_local_pk=np.array([0]), obs_scan_idx=np.array([0]))],
    )
    out = _fixture()
    legacy = diag._legacy(out, cfg, 1)
    positive = weak.positive_ion_bins(out, 0, 0.01)
    winners = [(0, 4100), (0, 4500), (0, 4501)]
    c, mass, p, signatures = diag._measure(pack, out, cfg, legacy, positive, winners)
    assert (c["outside"], c["veto_packed"], c["veto_raw_only"], c["admissible"]) == (0, 3, 1, 3)
    assert (c["legacy_eligible"], c["lane_floor"], c["weak"]) == (0, 1, 2)
    assert (
        c["observed_strong"]
        == c["beyond_quota_weak"]
        == c["beyond_quota_unsupported"]
        == c["separate_precursor_weak"]
        == 1
    )
    r = dict(abs_scan_idx=np.zeros(3), abs_mz=np.array([41.0, 45.0, 45.01]), abs_feat=np.zeros((3, 15)))
    result = diag._quality(r, cfg, dict(zip(winners, range(3), strict=True)), mass, p, signatures, set())
    assert result["repeated_support"] == 1
    assert result["rematch_upgraded"] == 2
    with pytest.raises(ValueError, match="covered"):
        diag._measure(pack, out, cfg, legacy, positive, [(0, 7300)])


def test_joint_inputs_use_one_training_slate_and_keep_comparable_budgets(toy_world):
    model = _make_joint_model(len(toy_world["adducts"])).eval()
    bag = toy_world["bags"][0]

    def packed(training):
        return prepack_joint_batch_host(
            [bag],
            toy_world["ms"],
            toy_world["packed"],
            model.joint_cfg,
            model.pairformer.cfg,
            training=training,
            batch_seed=110,
        )

    with pytest.raises(ValueError, match="training"):
        diag.inspect(packed(False), model)
    pack = packed(True)
    report = diag.inspect(pack, model)
    json.dumps(report, allow_nan=False)
    assert len(report["arms"]) == 5
    for name, stats in report["arms"].items():
        assert stats["slots"] <= model.joint_cfg.max_absent_peaks
        assert stats["rematch_failed"] == 0
        if name.endswith("_matched"):
            assert stats["slots"] == report["arms"]["legacy"]["slots"]
    counts = report["census"]
    assert counts["packed"] == sum(
        counts.get(k, 0) for k in ("observed", "separate_precursor", "beyond_quota")
    )
