"""CPU-only unit tests (<2s each) for ``casmi.v33.async_pack``."""

from __future__ import annotations

import random
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pytest
import torch
from test_forward import ToySpectra

from casmi.e2s.kpack import PackedSpectra
from casmi.molstore import Heavy3CutMolStore, MolStore, build_store
from casmi.v33.async_pack import (
    AsyncJointBatchPrefetcher,
    build_budgeted_batches,
    materialize_host_batch_to_device,
    pack_mol_scan_host,
    pack_subset_from_host_batch,
    prepack_joint_batch_host,
    prewarm_mol_group_sizes_parallel,
    thread_safe_lookup_with_status,
)
from casmi.v33.bilateral_pairformer import BilateralPairformerConfig
from casmi.v33.joint_forward_pairformer import (
    JointBagSpec,
    JointForwardPairformerConfig,
    MolGroupSizeCache,
    TemplateSpectrum,
    pack_mol_scan_instances,
)

TOY_SMILES = [
    "CCCCCC(=O)O",
    "CCCC(=O)OCC",
    "CCC(=O)OCCC",
    "CC(=O)OCCCC",
    "CC(C)CCC(=O)O",
    "CCCCC(=O)O",
    "CCC(=O)OCC",
    "CC(=O)OCCC",
    "COC(=O)CCC",
    "CC(C)CC(=O)O",
]


def _assert_dicts_bitwise_equal(got: dict[str, torch.Tensor], ref: dict[str, torch.Tensor]) -> None:
    assert set(got.keys()) == set(ref.keys()), f"Key mismatch: {set(got.keys()) ^ set(ref.keys())}"
    for k in sorted(ref.keys()):
        a, b = got[k], ref[k]
        assert a.shape == b.shape, f"{k}: shape {a.shape} != {b.shape}"
        assert a.dtype == b.dtype, f"{k}: dtype {a.dtype} != {b.dtype}"
        if a.is_floating_point():
            nan_eq = torch.isnan(a) == torch.isnan(b)
            assert bool(nan_eq.all()), f"{k}: NaN pattern differs"
            eq = torch.isnan(a) | (a == b)
            assert bool(eq.all()), f"{k}: max_abs={(a - b).abs().max().item()}"
        else:
            assert torch.equal(a, b), f"{k}: tensor values differ"


@pytest.fixture(scope="module")
def async_pack_world(tmp_path_factory):
    root = tmp_path_factory.mktemp("v33_async_pack")
    store_dir = root / "molstore"
    build_store(TOY_SMILES, store_dir, workers=1, chunk=16)

    # Also build a copy with status==1 marked on two rows to exercise Heavy3CutMolStore overlay path!
    h3_dir = root / "molstore_h3"
    build_store(TOY_SMILES, h3_dir, workers=1, chunk=16)
    status_path = h3_dir / "status.npy"
    st = np.load(status_path).copy()
    st[1] = 1
    st[6] = 1
    np.save(status_path, st)

    ms = MolStore(store_dir)
    ms_h3 = Heavy3CutMolStore(h3_dir)
    toy_spec = ToySpectra(ms, np.random.default_rng(2026))
    packed = PackedSpectra.build(toy_spec, max_peaks=16, features=False)
    adducts = list(toy_spec.adducts.names)
    n_add = len(adducts)
    scans_per_mol: list[list[int]] = [[] for _ in range(len(TOY_SMILES))]
    for sid in range(len(packed.kept)):
        if bool(packed.kept[sid]):
            m_i = sid // n_add
            if 0 <= m_i < len(TOY_SMILES):
                scans_per_mol[m_i].append(sid)

    rng = np.random.default_rng(123)

    def _make_bag(cands: list[int], fids: list[int], truth_pos: int, owner: str) -> JointBagSpec:
        truth_mol = cands[truth_pos]
        sids = np.asarray(scans_per_mol[truth_mol][:2], dtype=np.int64)
        k_b = len(cands)
        ctx = rng.normal(0.0, 1.0, size=(k_b, 8)).astype(np.float32)
        ctx[:, 0] = (rng.random(k_b) < 0.25).astype(np.float32)
        phys_ex = rng.normal(0.0, 0.5, size=(k_b, 4)).astype(np.float32)
        tmpls = [
            TemplateSpectrum(
                mz=np.array([57.07, 73.03, 87.04, 101.06], dtype=np.float64),
                intensity=np.array([0.8, 1.0, 0.5, 0.3], dtype=np.float32),
                precursor_mz=float(packed.precursor_mz[sids[0]]),
                sim=0.82,
                sketch=rng.normal(0.0, 0.4, size=(4, 16)).astype(np.float32),
            )
        ]
        return JointBagSpec(
            cand_mc_rows=np.asarray(cands, dtype=np.int64),
            formula_ids=np.asarray(fids, dtype=np.int64),
            scan_ids=sids,
            target=truth_pos,
            cand_ik14=tuple(f"IK14_{m:02d}" for m in cands),
            bag_formula="C6H12O2",
            owner_id=owner,
            cand_phys_extra=phys_ex,
            ctx_feat=ctx,
            templates=tmpls,
        )

    bags = [
        _make_bag([0, 1, 2, 3, 5, 6], [0, 0, 0, 0, 1, 1], 0, "owner_0"),
        _make_bag([1, 2, 3, 4, 6, 7], [0, 0, 0, 0, 1, 1], 0, "owner_1"),
        _make_bag([5, 6, 7, 8, 0, 1], [1, 1, 1, 1, 0, 0], 0, "owner_2"),
        _make_bag([6, 7, 8, 9, 1, 2], [1, 1, 1, 1, 0, 0], 0, "owner_3"),
        _make_bag([2, 3, 4, 5, 8, 9], [0, 0, 0, 1, 1, 1], 1, "owner_4"),
        _make_bag([0, 2, 4, 6, 8, 9], [0, 0, 0, 1, 1, 1], 2, "owner_5"),
    ]
    return {
        "ms": ms,
        "ms_h3": ms_h3,
        "packed": packed,
        "adducts": adducts,
        "bags": bags,
        "scans_per_mol": scans_per_mol,
    }


def _make_cfgs(k_total: int = 6, k_grad: int = 3) -> tuple[JointForwardPairformerConfig, BilateralPairformerConfig]:
    pf_cfg = BilateralPairformerConfig(
        d_model=24,
        n_layers=1,
        n_heads=4,
        d_ff=48,
        dropout=0.0,
        max_obs_peaks=16,
        max_absent_peaks=8,
        sketch_dim=16,
        frag_post_dim=16,
        cand_phys_dim=8,
        ctx_dim=8,
        context_mode="dual_stream",
        prior_clear_prob=0.0,
        use_template_track=True,
        use_absent_peaks=True,
    )
    j_cfg = JointForwardPairformerConfig(
        k_total=k_total,
        k_grad=k_grad,
        frag_post_dim=16,
        identical_numerics=True,
        max_scans_per_bag=2,
        max_obs_peaks=16,
        max_absent_peaks=8,
        max_templates=2,
        max_tmpl_peaks=8,
    )
    return j_cfg, pf_cfg


@pytest.mark.parametrize("use_h3", [False, True])
def test_pack_host_and_subset_bitwise_identical_to_pack_mol_scan_instances(async_pack_world, use_h3: bool):
    ms = async_pack_world["ms_h3"] if use_h3 else async_pack_world["ms"]
    packed = async_pack_world["packed"]
    scans_per_mol = async_pack_world["scans_per_mol"]
    dev = torch.device("cpu")

    # Build parent instance list containing repeated mols, multi-scans, and status==1 mols (1 and 6).
    mc_rows = np.array([0, 0, 1, 1, 6, 6, 3, 3, 7, 7, 2, 2], dtype=np.int64)
    scan_ids = np.array(
        [
            scans_per_mol[0][0],
            scans_per_mol[0][1],
            scans_per_mol[0][0],
            scans_per_mol[0][1],
            scans_per_mol[6][0],
            scans_per_mol[6][1],
            scans_per_mol[0][0],
            scans_per_mol[0][1],
            scans_per_mol[6][0],
            scans_per_mol[6][1],
            scans_per_mol[2][0],
            scans_per_mol[2][1],
        ],
        dtype=np.int64,
    )

    ref_b, ref_m, ref_meta = pack_mol_scan_instances(ms, packed, mc_rows, scan_ids, dev, edge_mult=24)
    host = pack_mol_scan_host(ms, packed, mc_rows, scan_ids, edge_mult=24)
    got_b, got_m, got_meta = materialize_host_batch_to_device(host, dev)

    assert got_meta["shape"] == ref_meta["shape"]
    assert got_meta["n_inst"] == ref_meta["n_inst"]
    assert got_meta["edges_cap"] == ref_meta["edges_cap"]
    assert np.array_equal(got_meta["unique_sids"], ref_meta["unique_sids"])
    assert np.array_equal(got_meta["inst_to_uspec"], ref_meta["inst_to_uspec"])
    assert np.array_equal(got_meta["inst_peak_counts"], ref_meta["inst_peak_counts"])
    assert np.array_equal(got_meta["inst_peak_starts"], ref_meta["inst_peak_starts"])
    _assert_dicts_bitwise_equal(got_b, ref_b)
    _assert_dicts_bitwise_equal(got_m, ref_m)

    # Subset 1: K_grad-style out-of-order subset including status==1 rows (6 and 1) and duplicates!
    sub_mc = np.array([6, 6, 1, 1, 2, 2, 6], dtype=np.int64)
    sub_sid = np.array(
        [
            scans_per_mol[6][1],
            scans_per_mol[6][0],
            scans_per_mol[0][0],
            scans_per_mol[0][1],
            scans_per_mol[2][0],
            scans_per_mol[2][1],
            scans_per_mol[0][0],
        ],
        dtype=np.int64,
    )
    sub_ref_b, sub_ref_m, sub_ref_meta = pack_mol_scan_instances(ms, packed, sub_mc, sub_sid, dev, edge_mult=24)
    sub_got_b, sub_got_m, sub_got_meta = pack_subset_from_host_batch(host, sub_mc, sub_sid, packed, dev, edge_mult=24)
    assert sub_got_meta["shape"] == sub_ref_meta["shape"]
    assert np.array_equal(sub_got_meta["inst_peak_starts"], sub_ref_meta["inst_peak_starts"])
    _assert_dicts_bitwise_equal(sub_got_b, sub_ref_b)
    _assert_dicts_bitwise_equal(sub_got_m, sub_ref_m)

    # Subset 2: aux_nll-style single-molecule subset (status==1 mol 1).
    one_mc = np.array([1, 1], dtype=np.int64)
    one_sid = np.array([scans_per_mol[1][0], scans_per_mol[1][1]], dtype=np.int64)
    one_ref_b, one_ref_m, _ = pack_mol_scan_instances(ms, packed, one_mc, one_sid, dev, edge_mult=24)
    one_got_b, one_got_m, _ = pack_subset_from_host_batch(host, one_mc, one_sid, packed, dev, edge_mult=24)
    _assert_dicts_bitwise_equal(one_got_b, one_ref_b)
    _assert_dicts_bitwise_equal(one_got_m, one_ref_m)

    # Fail-closed on molecule absent from parent host batch.
    with pytest.raises(KeyError, match="not present in parent"):
        pack_subset_from_host_batch(
            host,
            np.array([9], dtype=np.int64),
            np.array([scans_per_mol[9][0]], dtype=np.int64),
            packed,
            dev,
        )


def test_thread_safe_size_cache_concurrent_heavy3cut(async_pack_world):
    ms_h3 = async_pack_world["ms_h3"]
    # Fresh cache with tiny compact threshold to stress concurrent compaction under 4 threads.
    cache = MolGroupSizeCache(ms_h3, compact_thresh=2)
    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def _worker(tid: int) -> None:
        try:
            barrier.wait()
            for r in range(10):
                mols = np.array([(tid + r) % 10, (tid + r + 1) % 10, 1, 6], dtype=np.int64)
                na, nb, nu, nf, st = thread_safe_lookup_with_status(cache, mols)
                assert na.shape == (4,)
                assert int(st[2]) == 1 and int(st[3]) == 1
                assert np.array_equal(na, ms_h3.group_sizes("atom_off", mols))
                assert np.array_equal(nf, ms_h3.group_sizes("frag_off", mols))
                assert np.array_equal(nu, ms_h3.group_sizes("formula_off", mols))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"Concurrent cache errors: {errors}"

    # Verify parallel prewarm helper populates every row cleanly.
    cache2 = MolGroupSizeCache(ms_h3)
    added = prewarm_mol_group_sizes_parallel(ms_h3, np.arange(len(TOY_SMILES), dtype=np.int64), threads=2, size_cache=cache2)
    assert added == len(TOY_SMILES)
    assert len(cache2) == len(TOY_SMILES)


def test_async_prefetcher_order_determinism_and_shutdown(async_pack_world):
    ms = async_pack_world["ms_h3"]
    packed = async_pack_world["packed"]
    bags = async_pack_world["bags"]
    j_cfg, pf_cfg = _make_cfgs(k_total=4, k_grad=2)  # force truncation (6 -> 4) to test per-batch RNG determinism!
    batches = build_budgeted_batches(bags, max_bags=2)
    assert len(batches) == 3

    results_by_workers: dict[int, list[tuple[list[str], list[np.ndarray], torch.Tensor]]] = {}
    for nw in (0, 1, 2, 4):
        out_list = []
        with AsyncJointBatchPrefetcher(
            batches,
            ms,
            packed,
            j_cfg,
            pf_cfg,
            training=True,
            num_workers=nw,
            prefetch_depth=2,
            seed=20261211,
        ) as prefetcher:
            for sub_bags, pre in prefetcher:
                owners = [b.owner_id for b in sub_bags]
                eff_cands = [c.copy() for c in pre.bag_cands]
                b_dev, _, _ = materialize_host_batch_to_device(pre, torch.device("cpu"))
                out_list.append((owners, eff_cands, b_dev["tok_feat"].clone()))
        results_by_workers[nw] = out_list

    ref = results_by_workers[0]
    for nw in (1, 2, 4):
        got = results_by_workers[nw]
        assert len(got) == len(ref)
        for (o_g, c_g, t_g), (o_r, c_r, t_r) in zip(got, ref, strict=True):
            assert o_g == o_r
            for cg, cr in zip(c_g, c_r, strict=True):
                assert np.array_equal(cg, cr), f"Truncation mismatch for num_workers={nw}"
            assert torch.equal(t_g, t_r), f"tok_feat mismatch for num_workers={nw}"

    # Verify early break cleanly shuts down pool without leaking or hanging.
    with AsyncJointBatchPrefetcher(
        batches,
        ms,
        packed,
        j_cfg,
        pf_cfg,
        training=True,
        num_workers=2,
        prefetch_depth=2,
        seed=42,
    ) as pf_early:
        first_seen = 0
        for _ in pf_early:
            first_seen += 1
            break
        assert first_seen == 1
    assert pf_early._pool is None


def test_build_budgeted_batches_invariants(async_pack_world):
    bags = async_pack_world["bags"]
    # Fixed mode
    fixed = build_budgeted_batches(bags, max_bags=2, max_cand_scans=None)
    assert [len(b) for b in fixed] == [2, 2, 2]
    assert [x.owner_id for g in fixed for x in g] == [x.owner_id for x in bags]

    # Budgeted mode: each bag has 6 cands * 2 scans = 12 cand-scans -> budget 15 yields size-1 batches!
    tight = build_budgeted_batches(bags, max_bags=4, max_cand_scans=15, k_total=6, max_scans_per_bag=2)
    assert [len(b) for b in tight] == [1, 1, 1, 1, 1, 1]

    # Budget 25 allows 2 bags (24 <= 25) per batch.
    med = build_budgeted_batches(bags, max_bags=4, max_cand_scans=25, k_total=6, max_scans_per_bag=2)
    assert [len(b) for b in med] == [2, 2, 2]

    # Huge single bag exceeding budget is emitted alone (never dropped).
    tiny = build_budgeted_batches(bags, max_bags=4, max_cand_scans=4, k_total=6, max_scans_per_bag=2)
    assert [len(b) for b in tiny] == [1, 1, 1, 1, 1, 1]
    assert [x.owner_id for g in tiny for x in g] == [x.owner_id for x in bags]


def test_async_prefetcher_propagates_worker_exception(async_pack_world):
    ms = async_pack_world["ms"]
    packed = async_pack_world["packed"]
    j_cfg, pf_cfg = _make_cfgs(k_total=6, k_grad=2)
    # Create a bag with an out-of-range mol index to trigger a deterministic worker failure.
    bad_bag = JointBagSpec(
        cand_mc_rows=np.array([999999], dtype=np.int64),
        formula_ids=np.array([0], dtype=np.int64),
        scan_ids=async_pack_world["bags"][0].scan_ids,
        target=0,
        owner_id="bad_owner",
    )
    batches = [[async_pack_world["bags"][0]], [bad_bag]]
    with pytest.raises((IndexError, ValueError)):
        with AsyncJointBatchPrefetcher(
            batches, ms, packed, j_cfg, pf_cfg, training=False, num_workers=2, prefetch_depth=2
        ) as pf:
            for _ in pf:
                pass


@pytest.mark.parametrize("mode", ["eval", "full_grad", "hybrid_with_aux_miss", "frozen_chunked"])
@pytest.mark.parametrize("use_h3", [False, True])
def test_joint_model_prepacked_all_bitwise_forward_and_grad_parity(async_pack_world, mode: str, use_h3: bool, monkeypatch):
    """End-to-end bitwise parity (0.0 diff on outputs AND every parameter gradient) with prepacked_all."""
    from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
    from casmi.v33 import JointForwardPairformerV33, joint_v33_loss

    ms = async_pack_world["ms_h3"] if use_h3 else async_pack_world["ms"]
    packed = async_pack_world["packed"]
    bags = async_pack_world["bags"][:2]
    n_adducts = len(async_pack_world["adducts"])

    torch.manual_seed(777)
    fwd_cfg = PhysicsV5Config(
        d_model=24,
        n_layers=1,
        n_heads=4,
        attn_pool_heads=2,
        n_adducts=n_adducts,
        library=False,
        noise_gate="peak",
        noise_dim=24,
        noise_layers=1,
        d_pair=24,
        frag_layers=1,
        frag_heads=4,
        frag_cascade=True,
        frag_cascade_dag="hybrid",
        n_energies=3,
        no_ce_quadrature=True,
        learned_stepped_weights=True,
        denoise_mode="raw",
        use_latent_ce=False,
        items_mode="v10_64",
        use_local_fg=True,
        stepped_weight_mlp=True,
        energy_before_hidden=True,
        checkpoint_cascade=False,
        checkpoint_energies=False,
    )
    k_grad = 6 if mode == "full_grad" else 1
    j_cfg, pf_cfg = _make_cfgs(k_total=6, k_grad=k_grad)
    if mode == "frozen_chunked":
        bags = bags[:1]
        pair_cap = int(ms.group_sizes("frag_off", bags[0].cand_mc_rows).sum() // 2)
        j_cfg = replace(j_cfg, freeze_forward=True, eval_max_pairs=pair_cap, absent_min_p_pred=0.0)
    model = JointForwardPairformerV33(ForwardPhysicsV5(fwd_cfg), pf_cfg, j_cfg)

    # A fresh zero residual head makes every feature gradient zero, hiding
    # projection or template differences. Exercise a learned readout instead.
    torch.nn.init.normal_(model.pairformer.head_out.weight, std=0.1)
    torch.nn.init.normal_(model.pairformer.stream_b.ctx_fc2.weight, std=0.1)
    is_train = mode != "eval"
    model.train(is_train)

    # For hybrid_with_aux_miss, use bags where at least one truth misses K_grad=1 (exercises Call #3 t_batch).
    if mode == "hybrid_with_aux_miss":
        bags = [async_pack_world["bags"][4], async_pack_world["bags"][5]]

    # Reference path (prepacked_all=None)
    gen_ref = torch.Generator().manual_seed(999)
    model.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(is_train):
        out_ref = model(bags, ms, packed, generator=gen_ref)
        loss_ref, _ = joint_v33_loss(out_ref, w_aux_nll=0.2, w_occ_bce=0.05)
        if is_train:
            loss_ref.backward()
    grads_ref = {
        name: (None if p.grad is None else p.grad.detach().clone())
        for name, p in model.named_parameters()
    }

    # Async-pack path (prepacked_all=prepacked, using pack_subset_from_host_batch for K_grad + aux_nll!)
    prepacked = prepack_joint_batch_host(bags, ms, packed, j_cfg, pf_cfg, training=is_train, batch_seed=1234)
    from casmi.v33 import async_pack, joint_forward_pairformer as joint

    def no_repeat(*_args, **_kwargs):
        pytest.fail("A prepacked batch must not revisit raw packs, templates or molecule stores")

    def checked_materialize(host, device):
        if mode == "frozen_chunked":
            assert host is not prepacked and host.meta["n_inst"] < len(prepacked.inst_mc_rows)
        return materialize_host_batch_to_device(host, device)

    monkeypatch.setattr(joint, "pack_mol_scan_instances", no_repeat)
    monkeypatch.setattr(joint, "get_mol_group_size_cache", no_repeat)
    monkeypatch.setattr(async_pack, "prepare_joint_inputs", no_repeat)
    monkeypatch.setattr(async_pack, "materialize_host_batch_to_device", checked_materialize)
    gen_pre = torch.Generator().manual_seed(999)
    model.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(is_train):
        out_pre = model(bags, ms, packed, generator=gen_pre, prepacked_all=prepacked)
        loss_pre, _ = joint_v33_loss(out_pre, w_aux_nll=0.2, w_occ_bce=0.05)
        if is_train:
            loss_pre.backward()

    for key in ("ll_fwd", "ll_phys", "ll_total", "aux_nll_truth", "is_in_k_grad"):
        assert torch.equal(out_pre[key], out_ref[key]), (
            f"mode={mode} use_h3={use_h3} {key}: max_abs={(out_pre[key].float() - out_ref[key].float()).abs().max().item()}"
        )
    if mode == "hybrid_with_aux_miss":
        any_truth_missed = any(
            not bool(out_ref["is_in_k_grad"][b_i, bags[b_i].target]) for b_i in range(len(bags))
        )
        assert any_truth_missed, "Expected at least one bag truth outside K_grad=1 to exercise aux_nll subset path"
    assert torch.equal(loss_pre, loss_ref), f"loss diff: {(loss_pre - loss_ref).abs().item()}"

    if mode == "frozen_chunked":
        assert all(p.grad is None for p in model.forward_model.parameters())
        assert model.frag_post_proj[1].weight.grad.abs().sum() > 0

    if is_train:
        for name, p in model.named_parameters():
            g_ref = grads_ref[name]
            g_pre = p.grad
            if g_ref is None:
                assert g_pre is None, f"grad presence mismatch on {name}"
            else:
                assert g_pre is not None, f"missing grad on {name}"
                assert torch.equal(g_pre, g_ref), (
                    f"mode={mode} use_h3={use_h3} grad {name}: max_abs={(g_pre - g_ref).abs().max().item()}"
                )


def test_joint_model_prepacked_all_fails_closed_on_mode_or_len_mismatch(async_pack_world):
    from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
    from casmi.v33 import JointForwardPairformerV33

    ms = async_pack_world["ms"]
    packed = async_pack_world["packed"]
    bags = async_pack_world["bags"][:2]
    j_cfg, pf_cfg = _make_cfgs(k_total=6, k_grad=2)
    fwd_cfg = PhysicsV5Config(
        d_model=24, n_layers=1, n_heads=4, attn_pool_heads=2,
        n_adducts=len(async_pack_world["adducts"]), library=False,
        noise_gate="peak", noise_dim=24, noise_layers=1, d_pair=24,
        frag_layers=1, frag_heads=4, frag_cascade=True, frag_cascade_dag="hybrid",
        n_energies=3, no_ce_quadrature=True, learned_stepped_weights=True,
        denoise_mode="raw", use_latent_ce=False, items_mode="v10_64",
        use_local_fg=True, stepped_weight_mlp=True, energy_before_hidden=True,
        checkpoint_cascade=False, checkpoint_energies=False,
    )
    model = JointForwardPairformerV33(ForwardPhysicsV5(fwd_cfg), pf_cfg, j_cfg)
    pre_train = prepack_joint_batch_host(bags, ms, packed, j_cfg, pf_cfg, training=True, batch_seed=7)

    model.eval()
    with pytest.raises(ValueError, match="prepacked_all.training"):
        model(bags, ms, packed, prepacked_all=pre_train)

    model.train()
    with pytest.raises(ValueError, match="expected 1"):
        model(bags[:1], ms, packed, prepacked_all=pre_train)
    with pytest.raises(ValueError, match="slate"):
        model(bags[::-1], ms, packed, prepacked_all=pre_train)
    with pytest.raises(ValueError, match="source"):
        model(bags, async_pack_world["ms_h3"], packed, prepacked_all=pre_train)
    model.joint_cfg = replace(j_cfg, k_total=4)
    with pytest.raises(ValueError, match="configuration"):
        model(bags, ms, packed, prepacked_all=pre_train)


def test_trainer_cli_accepts_async_pack_flags():
    from scripts.v33 import train_joint_v33 as jt

    parser = jt.build_arg_parser()
    args = parser.parse_args(
        [
            "--forward-ckpt",
            "dummy.pt",
            "--spectra-store",
            "dummy_spec.pt",
            "--train-bags",
            "dummy_bags.pt",
            "--out-dir",
            "dummy_out",
            "--async-pack-workers",
            "4",
            "--prefetch-depth",
            "6",
            "--max-cand-scans",
            "1024",
        ]
    )
    assert args.async_pack_workers == 4
    assert args.prefetch_depth == 6
    assert args.max_cand_scans == 1024


def test_optimizer_schedule_tracks_budgeted_shuffled_epochs(async_pack_world):
    from scripts.v33.train_joint_v33 import _count_optimizer_steps

    bags = async_pack_world["bags"]
    shards = {
        Path("a"): [replace(b, scan_ids=b.scan_ids[:1 if i % 2 else 2]) for i, b in enumerate(bags)],
        Path("b"): bags[:3],
    }
    work = {p: [len(b.cand_mc_rows) * len(b.scan_ids) for b in batch] for p, batch in shards.items()}
    rng = random.Random(56)
    count = 0
    for _ in range(4):
        order = list(shards)
        rng.shuffle(order)
        micro = 0
        for p in order:
            batch = list(shards[p])
            rng.shuffle(batch)
            micro += len(build_budgeted_batches(batch, max_bags=3, max_cand_scans=18))
        count += (micro + 1) // 2
    assert count > 8  # the fixed-size estimate misses extra optimizer updates
    assert _count_optimizer_steps(
        work, seed=56, epochs=4, batch_size=3, accum=2, max_cand_scans=18,
    ) == count
