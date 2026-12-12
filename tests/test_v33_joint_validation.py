"""Joint validation must compare the same evidence and count the entire roster."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33.bilateral_pairformer import _binary_auroc_exact, _eval_ranking_metrics
from casmi.v33.joint_forward_pairformer import (
    _swap_cluster_ci95,
    audit_hybrid_vs_full_gradient_parity,
    audit_joint_same_formula_swap,
    audit_train_truth_rival_bias,
    evaluate_joint_v33_cleared_prior,
    take_bag_candidates,
)


def test_expected_rr_misses_and_cutoff():
    scores = np.zeros((5, 26))
    scores[0, :2] = [3.0, 3.00001]  # top tie by relative tolerance
    scores[1, 2:] = 1.0  # 24 better, tie at 25
    scores[2, 0] = np.nan
    scores[3, 0] = 1.0  # target was pruned
    scores[4, 0] = 1.0
    scores[4, 1:] = np.nan
    cv = np.ones_like(scores, dtype=bool)
    target = np.array([0, 1, 0, -1, 0])
    result = _eval_ranking_metrics(scores, cv, cv, target)
    assert result["n_bags"] == 5 and result["n_scored"] == 3
    assert result["mrr25"] == (0.75 + 0.02 + 1.0) / 5
    assert result["top1"] == 1.5 / 5
    assert np.isfinite(result["nll"])


@pytest.mark.parametrize("mode", ["dual_stream", "context_in_trunk", "posthoc_pi_only"])
def test_reusing_physics_preserves_cleared_scores_and_bias(toy_world, mode):
    model = _make_joint_model(len(toy_world["adducts"]), context_mode=mode)
    ms, spectra = toy_world["ms"], toy_world["packed"]
    bags = [toy_world["bags"][0], take_bag_candidates(toy_world["bags"][1], np.arange(4))]
    calls = []
    handle = model.register_forward_hook(lambda _, args, out: calls.append(len(args[0])))
    scores = {}
    report = evaluate_joint_v33_cleared_prior(model, bags, ms, spectra, full_scores_out=scores)
    handle.remove()
    assert model.training
    assert calls == ([2, 2] if mode == "context_in_trunk" else [2])
    model.eval()
    with torch.no_grad():
        ref = model(bags, ms, spectra, clear_priors=True)
    expected = _eval_ranking_metrics(
        *(ref[k].numpy() for k in ("ll_total", "cand_valid", "same_formula", "target"))
    )
    assert report["cleared_prior_total"] == expected
    cleared = scores["cleared_ll_phys"]
    np.testing.assert_array_equal(cleared, ref["ll_phys"].numpy())
    np.testing.assert_array_equal(scores["cleared_ll_total"], ref["ll_total"].numpy())
    np.testing.assert_array_equal(scores["cand_valid"], ref["cand_valid"].numpy())
    np.testing.assert_array_equal(scores["ll_total"], scores["ll_phys"] + scores["delta_ctx"])
    seen = {b.cand_ik14[1] for b in bags}
    live = audit_train_truth_rival_bias(model, bags, ms, spectra, seen)
    reused = audit_train_truth_rival_bias(model, bags, ms, spectra, seen, score_override=cleared)
    assert live == reused and live["n_compared_bags"] == len(bags)


def test_negative_memorization_bias_also_fails(toy_world):
    model = _make_joint_model(len(toy_world["adducts"]))
    bag = toy_world["bags"][0]
    scores = np.zeros(len(bag.cand_mc_rows))
    scores[1] = -0.3
    report = audit_train_truth_rival_bias(
        model, [bag], toy_world["ms"], toy_world["packed"], {bag.cand_ik14[1]}, score_override=[scores]
    )
    assert report["mean_bag_bias_nats"] == -0.3 and not report["passed"]


def test_swap_only_scores_deranged_pairs(toy_world):
    model = _make_joint_model(len(toy_world["adducts"]))
    bags = toy_world["bags"][:3]
    calls = []
    handle = model.register_forward_hook(lambda _, args, out: calls.extend(b.owner_id for b in args[0]))
    rep = audit_joint_same_formula_swap(model, bags, toy_world["ms"], toy_world["packed"], n_perms=2)
    handle.remove()
    assert calls == [b.owner_id for b in bags[:2]] * 2
    assert rep["n_matched_bags"] == 2 and rep["n_pairs"] == 4
    assert rep["ci_cluster"] == "formula"
    assert rep["ll_phys"]["n_clusters"] == 1


def test_duplicate_swaps_are_not_independent():
    values = [0.25, 0.75, 0.5, 0.75, 0.125, 0.5]
    groups = [0, 0, 1, 1, 2, 2]
    ci = _swap_cluster_ci95(values, groups, n_bootstrap=200, seed=914)
    assert ci == _swap_cluster_ci95(values * 3, groups * 3, n_bootstrap=200, seed=914)
    assert _binary_auroc_exact([1, 1, 0, 0], [1, 0, 1, -1]) == 0.625
    assert _binary_auroc_exact([1, 0, 0], [1, 1, -1]) == 0.75


def test_swap_requires_a_same_formula_rival(toy_world):
    model = _make_joint_model(len(toy_world["adducts"]))
    bags = [take_bag_candidates(b, np.array([0, 4])) for b in toy_world["bags"][:2]]
    # Swapping is possible and both targets survive, but the only rival in
    # each slate has a different formula. No AUROC threshold can fix that.
    rep = audit_joint_same_formula_swap(
        model, bags, toy_world["ms"], toy_world["packed"], n_perms=1, max_auroc=1.0,
    )
    assert rep["n_matched_bags"] == rep["n_pairs"] == 2
    assert rep["status"] == "vacuous" and not rep["passed"]
    for head in ("ll_phys", "ll_total"):
        assert rep[head]["status"] == "vacuous" and not rep[head]["passed"]
        assert rep[head]["same_formula_n_pairs"] == 0
        assert rep[head]["same_formula_auroc"] is None


def test_swap_breaks_destination_c1_and_retrieval_link(toy_world):
    model = _make_joint_model(len(toy_world["adducts"]))
    rows = np.arange(6, dtype=np.float32)[:, None]
    bags = [
        replace(b, cand_phys_extra=np.tile(rows, (1, 12)), ctx_feat=np.tile(rows, (1, 24)))
        for b in toy_world["bags"][:2]
    ]
    seen = []
    handle = model.register_forward_pre_hook(lambda _, args: seen.extend(args[0]))
    audit_joint_same_formula_swap(model, bags, toy_world["ms"], toy_world["packed"], n_perms=1)
    handle.remove()
    assert len(seen) == 2
    for b in seen:
        perm = b.cand_phys_extra[:, 8]
        assert sorted(perm.tolist()) == list(range(6)) and not np.array_equal(perm, rows[:, 0])
        np.testing.assert_array_equal(b.ctx_feat[:, 12:16], b.cand_phys_extra[:, 8:12])
        assert not b.ctx_feat[:, 1:12].any() and not b.ctx_feat[:, 16:18].any()


def test_gradient_comparison_pairs_candidates_and_stochastic_masks(toy_world):
    model = _make_joint_model(len(toy_world["adducts"]), dropout=0.3, prior_clear_prob=0.5, k_grad=2)
    bags = [replace(b, is_gen=np.ones(6, dtype=bool)) for b in toy_world["bags"][:2]]
    calls = []

    def capture(_, args, out):
        bag = args[0][0]
        calls.append((bag.cand_mc_rows.tolist(), bag.target))

    state = torch.get_rng_state()
    handle = model.register_forward_hook(capture)
    report = audit_hybrid_vs_full_gradient_parity(
        model, bags, toy_world["ms"], toy_world["packed"], max_k_total=4
    )
    handle.remove()
    assert torch.equal(torch.get_rng_state(), state)
    assert calls[:2] == calls[2:] and len(calls) == 4
    for (rows, t), bag in zip(calls[:2], bags, strict=True):
        assert len(rows) == 4 and t >= 0 and rows[t] == bag.cand_mc_rows[bag.target]
    assert report["max_abs_total_diff"] == 0.0
    assert report["pairformer"]["cosine"] > 0.9999
    assert report["top8_c3_rivals_total"] == 6
