"""Projection-probe readouts: tied keys, full source populations, and role-balanced nulls."""

import numpy as np
import pytest
import torch

from casmi.studies._sigreg_probe_eval import (
    _hub,
    _participation,
    evaluate,
    leave_query_out_hub,
    mismatch_readout,
    projection_inputs,
    reciprocal_ranks,
    role_permutation,
    summarize_validation,
)


def test_expected_ties_and_metric_key_collapse():
    rr25, rr, mid = reciprocal_ranks(np.array([1.0, 1.0, 1.0]), np.array([1, 1, 2]), 1)
    assert rr25 == pytest.approx(0.75) and rr == pytest.approx(0.75)
    assert mid == pytest.approx(2 / 3)
    scores = np.r_[0.0, np.ones(25)]
    rr25, rr, _ = reciprocal_ranks(scores, np.arange(26), 0)
    assert rr25 == 0 and rr == pytest.approx(1 / 26)
    with pytest.raises(ValueError):
        reciprocal_ranks(np.array([np.nan]), np.array([1]), 1)


def test_projection_staging_keeps_bfloat16_exponent_range_without_float16_roundtrip():
    features = np.array([[2.0**-70, 2.0**70], [1.0, -1.0]], dtype=np.float32)
    staged = projection_inputs(features, np.array([1, 0]), 3)
    assert staged.dtype == np.float32
    np.testing.assert_array_equal(staged[:2], features[[1, 0]])
    np.testing.assert_array_equal(staged[2], np.zeros(2))


def test_validation_sources_keep_hard_rivals_separate():
    plan = {
        "val_candidates": np.array([0, 1, 2]),
        "val_kind": np.array([0, 1, 3]),
        "val_offsets": np.array([0, 3]),
        "val_owner_idx": np.array([0, 0]),
    }
    result = summarize_validation([np.array([1.0, 0.0, 2.0]), np.array([1.0, 1.0, 1.0])], plan, np.arange(3))
    assert result["val_mrr"] == pytest.approx((1 + 0.75) / 2)
    assert result["val_hard_mrr"] == pytest.approx((0.5 + (1 + 0.5 + 1 / 3) / 3) / 2)
    assert len(result["val_per_owner_rr25"]) == 1
    plan["mol_usable"] = np.array([True, True, False])
    result = summarize_validation([np.array([1.0, 0.0, 2.0]), np.array([1.0, 1.0, 1.0])], plan, np.arange(3))
    assert result["val_hard_mrr"] == result["val_mrr"]
    plan["mol_usable"][0] = False
    assert summarize_validation([np.ones(3), np.ones(3)], plan, np.arange(3))["val_mrr"] == 0


def test_shuffled_bias_preserves_source_roles_and_is_repeatable():
    kind = np.array([0, 1, 1, 1, 3, 3, 3, 3])
    first = role_permutation(kind, 17)
    assert np.array_equal(first, role_permutation(kind, 17))
    assert np.array_equal(kind, kind[first]) and first[0] == 0
    assert not np.array_equal(first, np.arange(len(kind)))


def test_mismatch_readout_balances_roles_and_counts_ties():
    pairs = np.array([[0, 0, 1, 1], [1, 0, 1, 1], [2, 0, 1, 3]])
    result = mismatch_readout(np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]), pairs)
    assert result["role_balanced_owner_win"] == pytest.approx(0.375)
    assert result["roles"]["1"]["ties"] == 0.5
    assert mismatch_readout(np.empty((0, 2)), np.empty((0, 4), dtype=int))["role_balanced_owner_win"] is None


def test_fixed_reference_hubs_exclude_candidate_identity_and_average_finite_topk():
    mol = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    reference = torch.tensor([[1.0, 0.0], [0.5, 0.5]])
    hub, covered = _hub(mol, reference, np.array([7, 8]), np.array([7, 9]), topk=32)
    np.testing.assert_allclose(hub.numpy(), [0.5, 0.25])
    assert covered.all()
    hub, covered = _hub(mol[:1], reference[:1], np.array([7]), np.array([7]), topk=32)
    assert hub.item() == 0 and not covered.item()


@pytest.mark.parametrize("k", [0, 2, 8])
def test_leave_query_out_matches_explicit_reference_removal(k):
    mol = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    reference = torch.tensor([[1.0, 0.0], [0.5, 0.5], [-1.0, -1.0]])
    hashes, refhash = np.array([7, 8]), np.array([9, 10, 11])
    hub, covered, details = _hub(mol, reference, hashes, refhash, topk=k, details=True)
    actual, valid = leave_query_out_hub(
        np.array([0, 1]),
        0,
        hub.numpy(),
        covered.numpy(),
        details,
        query_scores=(reference[0] @ mol.T).numpy(),
        query_eligible=np.ones(2, bool),
    )
    expected, expected_valid = _hub(mol, reference[1:], hashes, refhash[1:], topk=k)
    np.testing.assert_allclose(actual, expected.numpy())
    np.testing.assert_array_equal(valid, expected_valid.numpy())


def test_participation_reports_sample_group_and_affine_reference_bounds():
    z = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0]]
    )
    result = _participation(z, 2, group_sizes=[2, 2])
    assert result["participation"] == pytest.approx(0.5)
    assert result["sample_ceiling"] == 0.75
    assert result["group_centering_ceiling"] == 0.5
    assert result["affine_prequantization_reference_ceiling"] == 0.5


@pytest.mark.parametrize(
    "bad",
    ["negative_reference", "negative_query", "large_mismatch", "duplicate_positive", "overlap_identity"],
)
def test_invalid_plan_rejected_before_any_projection(monkeypatch, bad):
    # Metadata-only preflight: no model or CUDA operation executes.
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: True)
    plan = {
        "val_candidates": np.array([0, 1]),
        "val_kind": np.array([0, 1]),
        "val_offsets": np.array([0, 2]),
        "val_spec_rows": np.array([1]),
        "val_owner_idx": np.array([0]),
        "ref_spec_rows": np.array([0]),
        "spec_hash": np.array([8, 9]),
        "mol_hash": np.array([9, 10]),
    }
    if bad == "negative_reference":
        plan["ref_spec_rows"] = np.array([-1])
    elif bad == "negative_query":
        plan["val_spec_rows"] = np.array([-1])
    elif bad == "large_mismatch":
        plan["mismatch_pairs"] = np.array([[2, 0, 1, 1]])
    elif bad == "duplicate_positive":
        plan["val_kind"] = np.array([0, 0])
    else:
        plan["spec_hash"] = np.array([9, 9])
    with pytest.raises(ValueError):
        evaluate(None, np.zeros((2, 3)), np.zeros((2, 3)), plan, "cuda")
