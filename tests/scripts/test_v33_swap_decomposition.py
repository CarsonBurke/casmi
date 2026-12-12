"""Counterexamples for interpreting a swap or a seen-rival association in isolation."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from casmi.v33.joint_forward_pairformer import JointBagSpec, audit_train_truth_rival_bias
from scripts.v33.swap_decomposition import _Recorder, decompose


def _pair():
    bags = []
    keys = [("A", "B", "C", "D"), ("B", "A", "E", "F")]
    for i, names in enumerate(keys):
        ctx = np.zeros((4, 24), dtype=np.float32)
        ctx[:, 0] = [0, 0, 1, 1]
        ctx[:, 1:18] = 1
        ctx[:, 22] = [0, 0, 0.7, 0.8]
        bags.append(
            JointBagSpec(
                owner_id=str(i),
                cand_ik14=names,
                cand_mc_rows=np.array([ord(k) for k in names]),
                formula_ids=np.zeros(4, dtype=int),
                bag_formula="C4H10O",
                target=0,
                scan_ids=np.array([i]),
                scan_instrument_ids=np.array([i]),
                templates=[],
                scan_raw_mz=[np.array([50.0 + i])],
                scan_suppressed_mz=[np.array([80.0 + i])],
                ctx_feat=ctx,
                cand_phys_extra=np.zeros((4, 12), dtype=np.float32),
            )
        )
    return bags, keys


def test_same_formula_is_not_same_source_or_an_exchangeable_slate():
    bags, keys = _pair()
    result = decompose(bags, keys)
    assert result["counts"]["swaps"] == result["counts"]["both_answers_on_both_slates"] == 6
    assert result["counts"]["same_answer"] == result["counts"]["same_slate"] == 0
    # Each true key beats two unique rivals and ties the other catalogue key
    # without ever looking at the replacement acquisition.
    for probe in ("catalogue", "in_donor_slate"):
        assert result["all"][probe]["auroc"] == 0.8333
        assert result["same_source"][probe]["auroc"] == 0.5
    assert result["all"]["permuted_ppm"]["auroc"] == 0.5
    assert not result["allow_promotion"]


def test_seed_input_alone_keeps_destination_information_inside_generated_source():
    bags, keys = _pair()
    for bag in bags:
        bag.ctx_feat[:, 0] = 1
        bag.ctx_feat[:, 22] = [0.99, 0.01, 0.05, 0.4]
    result = decompose(bags, keys)
    assert result["all"]["catalogue"]["auroc"] == 0.5
    assert result["same_source"]["seed_similarity"]["auroc"] == 1.0
    # Changing the destination seed evidence leaves donor spectra untouched.
    for bag in bags:
        bag.ctx_feat[:, 22] = 0
    assert decompose(bags, keys)["all"]["seed_similarity"]["auroc"] == 0.5


def test_incomplete_swap_and_duplicate_acquisition_fail():
    bags, keys = _pair()
    recorder = _Recorder(bags, keys)
    with pytest.raises(ValueError, match="acquisition fields"):
        recorder._record(replace(bags[0], scan_ids=bags[1].scan_ids))
    with pytest.raises(ValueError, match="Ambiguous"):
        decompose([bags[0], replace(bags[1], scan_ids=bags[0].scan_ids)], keys)


def test_seen_rival_bias_can_be_negative_without_using_membership():
    bags, _ = _pair()
    # A graph-specific nuisance value that happens to be correlated with
    # exposure. No model and no score ever consult the supplied seen set.
    scores = [np.array([-0.3, -0.3, 0.0, 0.0])] * 2
    stub = SimpleNamespace(training=False, eval=lambda: None, joint_cfg=SimpleNamespace(k_total=128))
    report = audit_train_truth_rival_bias(
        stub,
        bags,
        None,
        None,
        {"A", "B"},
        score_override=scores,
    )
    assert report["n_compared_bags"] == 2
    assert report["mean_bag_bias_nats"] == -0.3 and not report["passed"]
