"""Exact live-scoring shortcuts. The dense scorer is an independent reference."""

import weakref
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.e2s import gpumatch
from casmi.v33 import joint_forward_pairformer as joint
from casmi.v33 import pass1
from casmi.v33 import serve_pipeline as serve
from casmi.v33.ion_index import IonIndex, bin_sparse_ions, peak_edges
from scripts.v33 import profile_live


@pytest.mark.parametrize("n_items", [42, 64])
@pytest.mark.parametrize("tol,ppm", [(0, 0), (0.015, 20.0)])
def test_ion_index_matches_dense_edges_at_ties_and_window_boundaries(n_items, tol, ppm):
    # Repeat masses, carriers and ion lanes. More than four hits per
    # channel and out-of-order queries must retain original edge order.
    mass = torch.tensor([2, 21.01, 46, 76, 255, 911.3333333333], dtype=torch.double).repeat_interleave(7).repeat(3)
    spec = torch.tensor([0, 7, 777], dtype=torch.int64).repeat_interleave(mass.numel() // 3)
    charge = torch.ones(778, dtype=torch.long)
    charge[7] = -1
    carrier = torch.full((778,), torch.nan, dtype=torch.double)
    carrier[7], carrier[777] = 46.005, 22.989218
    atoms = torch.full_like(mass, 8, dtype=torch.long)
    dense, valid = gpumatch.item_table(
        mass, atoms, atoms, charge[spec], carrier[spec], atoms, mass + 300,
        c=atoms, n=atoms, n_items=n_items,
    )
    rows, cols = torch.nonzero(valid, as_tuple=True)
    index = IonIndex(mass, charge, carrier, n_items)
    assert torch.equal(index.at(rows, cols, spec[rows]), dense[rows, cols])
    mz = dense[rows[::61], cols[::61]].flip(0)
    inst = spec[rows[::61]].flip(0)
    margin = torch.clamp(mz * (ppm * 1e-6), min=tol)
    mz = torch.cat((mz, mz - margin, mz + margin, mz + margin + 1e-9))
    inst = inst.repeat(4)
    reference = joint._match_absent_queries(dense, valid, spec, inst, mz, tol_da=tol, ppm_tol=ppm)
    actual = joint._match_absent_queries(index, valid, spec, inst, mz, tol_da=tol, ppm_tol=ppm)
    assert len(actual[0]) > 4
    for expected, found in zip(reference, actual, strict=True):
        assert torch.equal(found, expected)
    for mask in (torch.zeros_like(valid), valid):
        out = index.match(mask, spec, inst[:1], mz[:1] * 0, tol_da=0.0, ppm_tol=0.0)
        assert all(not x.numel() for x in out)


def test_vectorized_binning_respects_empty_masked_repeated_and_out_of_range_instances():
    sparse = (
        np.array([0, 4, 5]), np.array([4, 5, 5]),
        np.array([15.0, 15.0, 15.0, 22.0, 62.0]),
        np.array([0.4, 0.5, 0.25, 0.6, 0.1]),
    )
    bins, values = bin_sparse_ions(sparse, np.array([2, 1, 0, 0, 3]), np.array([1, 0, 1, 1, 1], bool), 0.01)
    np.testing.assert_array_equal(bins, [1500, 2200])
    np.testing.assert_array_equal(values, [[0, 0], [0, 0], [1.0, 0.6], [1.0, 0.6], [0, 0]])


def _compare_tensors(a, b):
    assert a.keys() == b.keys()
    for name in a:
        if a[name] is None:
            assert b[name] is None
        else:
            assert torch.equal(a[name], b[name]), name


def _gradients(module):
    return {name: None if x.grad is None else x.grad.clone() for name, x in module.named_parameters()}


def _storage_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.untyped_storage().nbytes()
    if isinstance(value, IonIndex):
        value = vars(value)
    if isinstance(value, dict):
        return sum(map(_storage_bytes, value.values()))
    return 0


@pytest.mark.parametrize("checkpoint", [False, True])
def test_likelihood_only_nll_and_backward_match_full_with_no_posterior_work(toy_world, checkpoint, monkeypatch):
    model = _make_joint_model(len(toy_world["adducts"])).forward_model
    model.cfg = replace(model.cfg, checkpoint_energies=checkpoint, checkpoint_cascade=checkpoint)
    bag = toy_world["bags"][0]
    batch, match, meta = joint.pack_mol_scan_instances(
        toy_world["ms"], toy_world["packed"], bag.cand_mc_rows, np.repeat(bag.scan_ids[0], 6), torch.device("cpu")
    )
    score = joint.score_bag_candidates_differentiable
    full = score(model, batch, match, edges=meta["edges_cap"])
    full["ll_fwd"].sum().backward()
    reference = _gradients(model)
    model.zero_grad(set_to_none=True)

    def fail(*args, **kwargs):
        pytest.fail("likelihood-only scoring should not build the fragment posterior")

    monkeypatch.setattr(joint, "_build_row_pair_csr", fail)
    fast = score(model, batch, match, edges=meta["edges_cap"], likelihood_only=True)
    assert list(fast) == ["ll_fwd"] and torch.equal(full["ll_fwd"], fast["ll_fwd"])
    fast["ll_fwd"].sum().backward()
    _compare_tensors(reference, _gradients(model))
    with pytest.raises(ValueError, match="likelihood_only"):
        score(model, batch, match, edges=meta["edges_cap"], likelihood_only=True, return_absent_state=True)


def test_served_pass1_uses_exact_likelihood_only_for_all_scans(toy_world, monkeypatch):
    fwd = _make_joint_model(len(toy_world["adducts"])).forward_model
    bags = toy_world["bags"][:2]
    args = (fwd, toy_world["ms"], toy_world["packed"], [b.cand_mc_rows for b in bags], [b.scan_ids for b in bags])
    calls = []

    def reference(*args, **kwargs):
        calls.append(kwargs.pop("likelihood_only"))
        return joint.score_bag_candidates_differentiable(*args, **kwargs)

    actual, stats = serve.score_pass1_forward_v10(*args, device=torch.device("cpu"), strict_no_failsafe=True)
    monkeypatch.setattr(pass1, "score_bag_candidates_differentiable", reference)
    expected, old_stats = serve.score_pass1_forward_v10(*args, device=torch.device("cpu"), strict_no_failsafe=True)
    assert calls == [True] and stats == old_stats and not stats["n_failed"]
    np.testing.assert_array_equal(actual, expected)


def test_chunk_reuse_is_bounded_by_payload_bytes_and_released_between_slates(toy_world, monkeypatch):
    model = _make_joint_model(len(toy_world["adducts"])).eval()
    # Four single-instance chunks still exercise both a split candidate
    # and a partially retained prefix without repeating full-slate scoring.
    bag = joint.take_bag_candidates(toy_world["bags"][0], np.array([0, 1]))
    args = ([bag], toy_world["ms"], toy_world["packed"])
    n = len(bag.cand_mc_rows) * len(bag.scan_ids)
    score = joint.score_bag_candidates_differentiable
    pack = joint.pack_mol_scan_instances
    budgets, calls, lifetime = [], [], []

    def get_shape(*args, **kwargs):
        batch, matching, meta = pack(*args, **kwargs)
        budgets.append(joint._deferred_score_bytes(meta["shape"], model.forward_model.n_items, model.forward_model.cfg.d_pair + 1))
        return batch, matching, meta

    def checked(*args, **kwargs):
        calls.append(kwargs["discovery_only"])
        result = score(*args, **kwargs)
        assert isinstance(result["row_ion_mz"], IonIndex)
        if not kwargs["discovery_only"]:
            assert _storage_bytes(result) <= budgets[-1]
        lifetime.append(weakref.ref(result["row_log_p_det"]))
        return result

    monkeypatch.setattr(joint, "pack_mol_scan_instances", get_shape)
    monkeypatch.setattr(joint, "score_bag_candidates_differentiable", checked)

    def run(limit):
        model.joint_cfg = replace(model.joint_cfg, eval_max_pairs=1, absent_min_p_pred=0.001, eval_reuse_max_bytes=limit)
        calls.clear()
        with torch.no_grad():
            result = model(*args, return_debug=True)
        assert not any(ref() is not None for ref in lifetime)
        assert result["peak_is_absent"].any()
        return result

    ref = run(0)
    assert len(calls) == 2 * n - 1 and sum(calls) == n - 1
    _compare_tensors(ref, run(budgets[0]))
    assert len(calls) == 2 * n - 2 and sum(calls) == n - 2
    _compare_tensors(ref, run(512 << 20))
    assert len(calls) == n and not any(calls)


@pytest.mark.parametrize("k_grad", [1, 6])
def test_compact_scoring_matches_dense_mixed_target_loss_and_releases_hybrid_state(toy_world, k_grad, monkeypatch):
    model = _make_joint_model(len(toy_world["adducts"]), k_grad=k_grad)
    model.joint_cfg = replace(model.joint_cfg, absent_min_p_pred=0.001)
    bags = [*toy_world["bags"][:2], replace(toy_world["bags"][2], target=-1)]
    args = (bags, toy_world["ms"], toy_world["packed"])
    score = joint.score_bag_candidates_differentiable
    csr = joint._build_row_pair_csr

    def run():
        model.zero_grad(set_to_none=True)
        out = model(*args, generator=torch.Generator().manual_seed(999), return_debug=True)
        loss, metrics = joint.joint_v33_loss(out)
        loss.backward()
        return out, metrics, _gradients(model)

    def reference(*args, **kwargs):
        kwargs.pop("compact_ions", None)
        kwargs.pop("likelihood_only", None)
        return score(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(joint, "score_bag_candidates_differentiable", reference)
        m.setattr(joint, "_build_row_pair_csr", lambda pair, n, **kwargs: csr(pair, n))
        ref, old_metrics, old_grads = run()

    lifetime = []

    def checked(*args, **kwargs):
        if torch.is_grad_enabled() and k_grad == 1:
            assert lifetime and all(ref() is None for ref in lifetime)
        result = score(*args, **kwargs)
        if not torch.is_grad_enabled():
            lifetime.append(weakref.ref(result["absent_chan_state"]["pair_chan_logit"]))
        return result

    monkeypatch.setattr(joint, "score_bag_candidates_differentiable", checked)
    actual, metrics, gradients = run()
    _compare_tensors(ref, actual)
    assert metrics == old_metrics and actual["target"][-1] == -1
    _compare_tensors(old_grads, gradients)


def test_peak_edges_join_only_matching_scans_even_in_interleaved_chunks():
    candidates = [(0, 1, 4, 0), (1, 0, 2, 1), (2, 0, 2, 0)]
    observations = [
        dict(n_obs=3, obs_scan_idx=[1, 0, 1], obs_local_pk=[1, 2, 3]),
        dict(n_obs=1, obs_scan_idx=[0], obs_local_pk=[5]),
    ]
    sources, _, dest = peak_edges(
        candidates, observations, torch.device("cpu"), observed_starts=np.array([0, 10, 20])
    )
    assert sources.tolist() == [5, 11, 13, 22]
    assert [d.tolist() for d in dest] == [[1, 0, 0, 0], [4, 2, 2, 2], [0, 0, 2, 1]]
    absences = [dict(n_abs=1, abs_scan_idx=[0], abs_mz=[61.1]), dict(n_abs=0)]
    inst, mz, dest = peak_edges(candidates, absences, torch.device("cpu"), observed_counts=np.array([3, 1]))
    assert inst.tolist() == [2] and mz.tolist() == [61.1]
    assert [d.tolist() for d in dest] == [[0], [2], [3]]


def test_profile_detects_small_rank_changes_and_rejects_changed_masks():
    ref = torch.arange(30).float()
    changed = ref.clone()
    changed[0], changed[-1] = 29.0, 0.0
    rank = profile_live._rank_delta(ref, changed)
    assert rank["top1_changed"] and rank["top25_overlap"] == 24 / 25
    assert rank["changed_slots"] == 2 and rank["max_rank_shift"] == 29
    assert rank["cosine"] < 1.0
    a = {"is_in_k_grad": torch.tensor([True, False])}
    with pytest.raises(ValueError, match="mask mismatch"):
        profile_live._compare(a, {"is_in_k_grad": ~a["is_in_k_grad"]})
    with pytest.raises(ValueError, match="nonfinite"):
        profile_live._compare({"ll_fwd": ref}, {"ll_fwd": ref * torch.nan})
