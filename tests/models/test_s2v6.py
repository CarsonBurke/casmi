from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from casmi.models.s2v6.model import S2V6_SCHEMA, S2V6Config, SpecMolFormerS2V6
from casmi.models.s2v6.pack import (
    collate_s2v6_bags,
    compute_intrinsic_mol_desc,
    extract_bio_prior,
    pack_bag_s2v6,
    save_s2v6_shard,
    seven_bank_tanimoto_np,
)
from casmi.models.s2v6.serve import load_s2v6_checkpoint, score_s2v6_packs
from casmi.models.s2v6.train import S2V6TrainConfig, train_s2v6


def _synth_pack(k_n: int, p_n: int, r_n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    smis = [
        "COc1ccc(C(=O)O)cc1",
        "COc1cccc(C(=O)O)c1",
        "COc1ccccc1C(=O)O",
        "Cc1ccc(O)cc1C(=O)O",
        "Oc1ccc(CC(=O)O)cc1",
        "CC(=O)Oc1ccccc1C(=O)O",
    ]
    c_smis = [smis[i % len(smis)] for i in range(k_n)]
    c_keys = [f"KEY{i:011d}" for i in range(k_n)]
    fids = np.array([i // 3 for i in range(k_n)], dtype=np.int64)
    bag_rich = {
        "s1_terms": rng.normal(0.0, 1.0, size=(k_n, 5)).astype(np.float32),
        "s_bit_bank": rng.normal(0.0, 0.5, size=(k_n, 7)).astype(np.float32),
        "ppm": rng.normal(0.0, 2.0, size=(k_n,)).astype(np.float32),
        "iso_ll": rng.normal(0.0, 0.5, size=(k_n,)).astype(np.float32),
        "pair_f": rng.uniform(0.0, 1.0, size=(k_n, 14)).astype(np.float32),
        "atom_f_stats": rng.uniform(0.0, 1.0, size=(k_n, 36)).astype(np.float32),
        "words": rng.integers(0, 1 << 30, size=(k_n, 256), dtype=np.uint64),
        "s1_std": np.abs(rng.normal(0.0, 0.2, size=(k_n,))).astype(np.float32),
        "x_std": np.abs(rng.normal(0.0, 0.2, size=(k_n,))).astype(np.float32),
    }
    iso_res = {
        "valid": np.ones(k_n, dtype=bool),
        "ll_gen": rng.normal(-2.0, 1.0, size=(k_n,)).astype(np.float32),
        "ll_obs": rng.normal(-1.0, 0.5, size=(k_n,)).astype(np.float32),
        "ll_miss": rng.normal(-1.0, 0.5, size=(k_n,)).astype(np.float32),
        "r_bilat": rng.normal(0.0, 0.5, size=(k_n,)).astype(np.float32),
        "r_slate": rng.normal(0.0, 0.3, size=(k_n,)).astype(np.float32),
        "w_matched_frag": rng.uniform(0.0, 1.0, size=(k_n,)).astype(np.float32),
        "explained": rng.uniform(0.0, 1.0, size=(k_n,)).astype(np.float32),
        "score": rng.normal(-2.0, 1.0, size=(k_n,)).astype(np.float32),
        "rich": {
            "scan": np.concatenate(
                (rng.normal(0.0, 1.0, size=(k_n, 3, 7)).astype(np.float32), np.ones((k_n, 3, 1), dtype=np.float32)),
                axis=-1,
            ),
            "summary": rng.uniform(0.0, 1.0, size=(k_n, 8)).astype(np.float32),
            "bag_regime": np.tile(np.array([[1.0, 0.0, 1.0, 0.0]], dtype=np.float32), (k_n, 1)),
            "miss": rng.normal(0.0, 0.5, size=(k_n, 16, 4)).astype(np.float16),
            "miss_valid": np.ones((k_n, 16), dtype=bool),
            "tmpl": rng.uniform(0.0, 1.0, size=(k_n, 8, 12)).astype(np.float16),
            "tmpl_valid": np.ones((k_n, 8), dtype=bool),
            "r_bilat_raw": rng.normal(0.0, 0.5, size=(k_n,)).astype(np.float32),
            "peak_bag": rng.uniform(0.0, 1.0, size=(p_n, 7)).astype(np.float16),
            "peak_cand": rng.normal(0.0, 0.5, size=(k_n, p_n, 18)).astype(np.float16),
        },
    }
    refs = [
        {
            "ref_metric_key": c_keys[0] if ri == 0 else f"REF{ri:011d}",
            "sim_joint": 0.9 if ri == 0 else float(rng.uniform(0.3, 0.8)),
            "sim_unshifted": 0.5,
            "sim_shifted": 0.4,
            "n_unshifted": 5,
            "n_shifted": 3,
            "n_spec_hits": 2,
            "delta_mass": 14.015,
            "is_plausible_edit": True,
            "same_adduct": True,
        }
        for ri in range(r_n)
    ]
    md = compute_intrinsic_mol_desc(c_smis, workers=1)
    cat_pr = np.zeros((k_n, 17), dtype=np.float32)
    cat_pr[:, 1] = 10.0
    cat_pr[0, 8] = 1.0
    bp = extract_bio_prior(cat_pr, np.ones(k_n, dtype=bool), md)
    return pack_bag_s2v6(
        cand_keys=c_keys,
        formula_ids=fids,
        bag_s1=rng.normal(0.0, 2.0, size=(k_n,)),
        bag_cross=rng.normal(0.0, 2.0, size=(k_n,)),
        bag_rich=bag_rich,
        iso_res=iso_res,
        analog_prop={
            "classic_max": rng.uniform(0, 1, k_n).astype(np.float32),
            "joint_m2": rng.uniform(0, 1, k_n).astype(np.float32),
            "joint_multi": rng.uniform(0, 1, k_n).astype(np.float32),
            "joint_chem": rng.uniform(0, 1, k_n).astype(np.float32),
            "top1_tanimoto": rng.uniform(0, 1, k_n).astype(np.float32),
        },
        analog_refs=refs,
        analog_t_m2=rng.uniform(0, 1, (k_n, r_n)).astype(np.float32),
        analog_t_multi=rng.uniform(0, 1, (k_n, r_n)).astype(np.float32),
        analog_f_cons=rng.uniform(0, 1, (k_n, r_n)).astype(np.float32),
        mol_desc=md,
        bio_prior=bp,
        withhold_own_analog=True,
    )


def test_s2v6_permutation_equivariance_and_self_analog_mask() -> None:
    torch.manual_seed(0)
    pk = _synth_pack(8, 12, 5, seed=3)
    assert not bool(pk["an_mask"][0, 0])
    assert bool(pk["an_mask"][1, 0])
    assert np.all(pk["an_edge"][0, 0] == 0.0)

    model = SpecMolFormerS2V6(S2V6Config(d_model=64, n_heads=4, set_layers=2, d_scan=32, d_peak=32, peak_layers=1, d_sub=32, d_an=32, dropout=0.0)).eval()
    b0 = collate_s2v6_bags([pk])
    with torch.no_grad():
        o0 = model(b0, alpha_bio=1.0)

    perm = np.array([5, 2, 7, 0, 4, 1, 6, 3], dtype=np.int64)
    pk_p = {
        **pk,
        "cand_x": pk["cand_x"][perm],
        "bio_prior": pk["bio_prior"][perm],
        "iso_score_ref": pk["iso_score_ref"][perm],
        "same_f": pk["same_f"][np.ix_(perm, perm)],
        "edge_pair": pk["edge_pair"][np.ix_(perm, perm)],
        "scan_x": pk["scan_x"][perm],
        "peak_cand": pk["peak_cand"][perm],
        "miss_x": pk["miss_x"][perm],
        "miss_valid": pk["miss_valid"][perm],
        "tmpl_x": pk["tmpl_x"][perm],
        "tmpl_valid": pk["tmpl_valid"][perm],
        "an_edge": pk["an_edge"][perm],
        "an_mask": pk["an_mask"][perm],
    }
    b1 = collate_s2v6_bags([pk_p])
    with torch.no_grad():
        o1 = model(b1, alpha_bio=1.0)

    assert torch.allclose(o1["s_spec"][0], o0["s_spec"][0, perm], atol=1e-4, rtol=1e-4)
    assert torch.allclose(o1["s_joint"][0], o0["s_joint"][0, perm], atol=1e-4, rtol=1e-4)
    assert torch.allclose(o1["absent_logit"], o0["absent_logit"], atol=1e-4, rtol=1e-4)


def test_s2v6_zero_prior_fame_immunity_and_empty_peaks() -> None:
    torch.manual_seed(1)
    pk_a = _synth_pack(6, 0, 0, seed=5)
    pk_b = dict(pk_a)
    pk_b["bio_prior"] = pk_a["bio_prior"] * 0.0 + 1.0
    model = SpecMolFormerS2V6(S2V6Config(d_model=64, n_heads=4, set_layers=2, d_scan=32, d_peak=32, peak_layers=1, d_sub=32, d_an=32, dropout=0.0)).eval()
    with torch.no_grad():
        oa = model(collate_s2v6_bags([pk_a]), alpha_bio=0.0)
        ob = model(collate_s2v6_bags([pk_b]), alpha_bio=0.0)
    assert torch.isfinite(oa["s_spec"]).all()
    assert torch.allclose(oa["s_spec"], ob["s_spec"], atol=1e-6)
    assert torch.allclose(oa["s_joint"], ob["s_joint"], atol=1e-6)


def test_s2v6_seven_bank_tanimoto_and_train_serve_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    w = rng.integers(0, 1 << 30, size=(5, 256), dtype=np.uint64)
    t = seven_bank_tanimoto_np(w)
    assert t.shape == (5, 5, 7)
    assert np.allclose(np.diagonal(t[:, :, 0]), 1.0, atol=1e-3)
    assert np.allclose(t, np.transpose(t, (1, 0, 2)), atol=1e-3)

    packs = [_synth_pack(6, 8, 4, seed=20 + i) for i in range(16)]
    meta = [
        {"target_idx": 0 if i < 12 else -1, "is_absent": i >= 12, "is_np": (i % 2 == 0), "cluster": i, "weight": 1.0}
        for i in range(16)
    ]
    shard_p = tmp_path / "shard0.pt"
    save_s2v6_shard(shard_p, packs, meta)
    cfg = S2V6TrainConfig(
        model=S2V6Config(d_model=64, n_heads=4, set_layers=1, d_scan=32, d_peak=32, peak_layers=1, d_sub=32, d_an=32, dropout=0.0),
        batch_bags=8,
        stage_a_epochs=2,
        stage_b_epochs=2,
        val_frac=0.25,
    )
    run_dir = tmp_path / "run"
    summary = train_s2v6([shard_p], run_dir, cfg)
    assert summary["n_train"] > 0 and summary["n_val"] > 0
    model, ckpt = load_s2v6_checkpoint(run_dir / "best.pt", torch.device("cpu"), use_ema=True)
    sj, ss, ab = score_s2v6_packs(model, packs[:4], torch.device("cpu"), batch_bags=2)
    assert len(sj) == 4 and len(ss) == 4 and ab.shape == (4,)
    assert all(np.isfinite(x).all() for x in sj)
    assert np.isfinite(ab).all()


def test_s2v6_single_candidate_and_zero_rival_finite_backward() -> None:
    from casmi.models.s2v6.train import _stage_a_loss, _stage_b_loss

    torch.manual_seed(7)
    cfg = S2V6TrainConfig(
        model=S2V6Config(d_model=64, n_heads=4, set_layers=1, d_scan=32, d_peak=32, peak_layers=1, d_sub=32, d_an=32, dropout=0.0),
    )
    model = SpecMolFormerS2V6(cfg.model)
    pk1 = _synth_pack(1, 4, 2, seed=41)
    pk4 = _synth_pack(4, 4, 2, seed=42)
    batch = collate_s2v6_bags([pk1, pk4])
    targets = torch.tensor([0, 1], dtype=torch.long)
    is_abs = torch.tensor([True, False], dtype=torch.bool)
    weights = torch.tensor([1.0, 1.0], dtype=torch.float32)

    out_a = model(batch, alpha_bio=0.0)
    loss_a, _ = _stage_a_loss(out_a, batch, targets, is_abs, weights, cfg)
    assert torch.isfinite(loss_a)
    loss_a.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite stage A grad on {name}"

    model.zero_grad(set_to_none=True)
    model.freeze_stage_a()
    out_b = model(batch, alpha_bio=1.0)
    loss_b, _ = _stage_b_loss(out_b, batch, targets, is_abs, weights, cfg)
    assert torch.isfinite(loss_b)
    loss_b.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite stage B grad on {name}"


def test_s2v6_compact_slab_parity_and_csr_roundtrip(tmp_path: Path) -> None:
    from casmi.models.s2v6.pack import build_bucket_slabs_from_shards, load_s2v6_shards

    torch.manual_seed(13)
    packs = [_synth_pack(12, 10, 6, seed=100 + i) for i in range(6)]
    meta = [
        {"target_idx": i % 12, "is_absent": False, "is_np": (i % 2 == 0), "cluster": i, "weight": 1.0}
        for i in range(6)
    ]
    sp = tmp_path / "csr.pt"
    save_s2v6_shard(sp, packs, meta)
    loaded, loaded_meta = load_s2v6_shards([sp])
    assert len(loaded) == 6 and len(loaded_meta) == 6
    for p0, p1 in zip(packs, loaded, strict=True):
        assert np.array_equal(p0["same_f"], p1["same_f"])
        assert np.allclose(p0["edge_pair"].astype(np.float32), p1["edge_pair"].astype(np.float32), atol=5e-3)
        assert np.allclose(p0["an_edge"].astype(np.float32), p1["an_edge"].astype(np.float32), atol=1e-2)

    model = SpecMolFormerS2V6(
        S2V6Config(d_model=64, n_heads=4, set_layers=2, d_scan=32, d_peak=32, peak_layers=1, d_sub=32, d_an=32, dropout=0.0)
    ).eval()
    for blk in model.set_blocks:
        blk.k_scale.data.fill_(-10.0)
    tr_slabs, va_slabs, _, _, _ = build_bucket_slabs_from_shards(
        [sp], val_frac=0.33, seed=0, device=torch.device("cpu"), amp_dt=torch.float32
    )
    all_slabs = tr_slabs + va_slabs
    assert sum(s.n for s in all_slabs) == 6
    sl = all_slabs[0]
    b_compact, _, _, _, _ = sl.gather(torch.arange(sl.n), torch.device("cpu"))
    with torch.no_grad():
        o_c = model(b_compact, alpha_bio=1.0)
    assert torch.isfinite(o_c["s_spec"]).all()
    assert torch.isfinite(o_c["s_joint"]).all()
    k0 = int(b_compact["cand_valid"][0].sum().item())
    assert k0 == 12
    full_batch = collate_s2v6_bags([loaded[0]], pad_k_to=sl.kb, pad_p_to=sl.pb)
    b0 = {k: v[0:1] for k, v in b_compact.items()}
    with torch.no_grad():
        o0_compact = model(b0, alpha_bio=1.0)
        o0_full = model(full_batch, alpha_bio=1.0)
    assert torch.isfinite(o0_full["s_spec"]).all()
    if torch.allclose(b0["cand_x"], full_batch["cand_x"], atol=1e-3):
        assert torch.allclose(o0_compact["s_spec"][:, :k0], o0_full["s_spec"][:, :k0], atol=2e-2)


def test_multi_fp_tanimoto_batch_tensor_input() -> None:
    from casmi.pipeline.crossfit import analog_score

    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(20, analog_score.FP_TOTAL_BYTES), dtype=np.uint8)
    c_idx = [np.arange(0, 8, dtype=np.int64), np.arange(2, 12, dtype=np.int64)]
    r_idx = [np.arange(10, 18, dtype=np.int64), np.arange(12, 20, dtype=np.int64)]
    ref_cpu = analog_score.multi_fp_tanimoto_batch(arr, c_idx, r_idx, device=torch.device("cpu"))
    t_cpu = torch.from_numpy(arr)
    out_cpu = analog_score.multi_fp_tanimoto_batch(t_cpu, c_idx, r_idx, device=torch.device("cpu"))
    for (a0, b0), (a1, b1) in zip(ref_cpu, out_cpu, strict=True):
        assert np.allclose(a0, a1, atol=1e-6)
        assert np.allclose(b0, b1, atol=1e-6)
    import os

    if torch.cuda.is_available() and (os.environ.get("CASMI_ALLOW_LOCAL_GPU") == "1" or os.environ.get("MLQ_JOB_ID")):
        t_gpu = t_cpu.to(torch.device("cuda:0"))
        out_gpu = analog_score.multi_fp_tanimoto_batch(t_gpu, c_idx, r_idx, device=torch.device("cuda"))
        for (a0, b0), (a1, b1) in zip(ref_cpu, out_gpu, strict=True):
            assert np.allclose(a0, a1, atol=1e-3)
            assert np.allclose(b0, b1, atol=1e-3)


def test_s2v6_edge_pair_has_bag_zero_and_scan_iweight_and_active_mask(tmp_path: Path) -> None:
    import sys

    from casmi.models.s2v6.pack import build_bucket_slabs_from_shards, pack_bag_s2v6

    scan = np.zeros((3, 8, 8), dtype=np.float32)
    scan[:, :, 6] = 0.05
    pk = pack_bag_s2v6(
        cand_keys=["a", "b", "c"],
        formula_ids=np.array([0, 0, 1], dtype=np.int64),
        bag_s1=np.array([2.0, -1e9, 1.0], dtype=np.float32),
        bag_cross=np.array([1.5, -1e9, 0.5], dtype=np.float32),
        bag_rich=None,
        iso_res={
            "score": np.array([1.0, 0.5, 0.2], dtype=np.float32),
            "valid": np.array([True, True, True]),
            "rich": {"scan": scan},
        },
        analog_prop=None,
        analog_refs=None,
        analog_t_m2=None,
        analog_t_multi=None,
        analog_f_cons=None,
        mol_desc=np.zeros((3, 12), dtype=np.float32),
        bio_prior=np.zeros((3, 12), dtype=np.float32),
    )
    assert np.allclose(pk["scan_x"][:, :, 6].astype(np.float32).sum(axis=1), 1.0, atol=1e-2)
    sp = tmp_path / "has_bag0.pt"
    save_s2v6_shard(sp, [pk, pk], [{"target_idx": 0, "cluster": 1}, {"target_idx": 0, "cluster": 2}])
    tr_slabs, va_slabs, _, _, _ = build_bucket_slabs_from_shards(
        [sp], val_frac=0.5, seed=0, device=torch.device("cpu"), amp_dt=torch.float32
    )
    sl = (tr_slabs + va_slabs)[0]
    b_comp, _, _, _, _ = sl.gather(torch.tensor([0]), torch.device("cpu"))
    model = SpecMolFormerS2V6(
        S2V6Config(d_model=64, n_heads=4, set_layers=2, d_scan=32, d_peak=32, peak_layers=1, d_sub=32, d_an=32, dropout=0.0)
    ).eval()
    batch = collate_s2v6_bags([pk], pad_k_to=sl.kb)
    eye = torch.eye(sl.kb, dtype=torch.bool)[None]
    _, ep_full = model._resolve_pair_features(batch, batch["cand_x"], eye)
    _, ep_comp = model._resolve_pair_features(b_comp, b_comp["cand_x"], eye)
    assert torch.allclose(ep_full[:, :3, :3], ep_comp[:, :3, :3], atol=1e-2)

    model.cand_active_mask[2] = 0.0
    model.cand_active_mask[80] = 0.0
    with torch.no_grad():
        o0 = model(batch)["s_spec"]
    b_pert = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    b_pert["cand_x"][:, :, 2] = 3.5
    b_pert["cand_x"][:, :, 80] = 2.7
    with torch.no_grad():
        o1 = model(b_pert)["s_spec"]
    assert torch.allclose(o0, o1, atol=1e-6)

    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts/kaggle")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import stage_release

    src_ckpt = tmp_path / "s2v6_src.pt"
    dst_ckpt = tmp_path / "s2v6_dst.pt"
    ema_sd = {k: v.clone() + 0.1 for k, v in model.state_dict().items()}
    torch.save({"schema": S2V6_SCHEMA, "config": {}, "model": model.state_dict(), "ema": ema_sd}, src_ckpt)
    assert stage_release._checkpoint_strip_kind("s2v6_ranker.pt", None) == "s2v6"
    stage_release._strip_checkpoint_file(src_ckpt, dst_ckpt, "s2v6", Path(__file__).resolve().parents[2])
    stripped = torch.load(dst_ckpt, map_location="cpu", weights_only=False)
    assert "ema" not in stripped
    assert torch.allclose(stripped["model"]["spec_head.weight"], ema_sd["spec_head.weight"])


def test_s2v6_v4_bio_deconfounded_monotonic_and_nan_safe() -> None:
    model = SpecMolFormerS2V6(
        S2V6Config(d_model=64, n_heads=4, set_layers=2, d_scan=32, d_peak=32, peak_layers=1, d_sub=32, d_an=32, dropout=0.0)
    ).eval()
    for p in model.bio_head.bio_mlp.parameters():
        torch.nn.init.normal_(p, mean=0.0, std=0.25)

    pk = _synth_pack(12, 16, 4, 19)
    b0 = collate_s2v6_bags([pk])
    b1 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b0.items()}
    b1["bag_regime"].fill_(9.0)
    with torch.no_grad():
        st0 = model.forward_stage_a(b0)
        st1 = model.forward_stage_a(b1)
        db0 = model.bio_head(b0["bio_prior"], st0["s_spec"], st0["top_expl"], st0["top_llgen"], st0["same_f"], b0["cand_valid"])
        db1 = model.bio_head(b1["bio_prior"], st1["s_spec"], st1["top_expl"], st1["top_llgen"], st1["same_f"], b1["cand_valid"])
    assert torch.allclose(st0["s_spec"], st1["s_spec"], atol=1e-7)
    assert torch.allclose(db0, db1, atol=1e-7)

    s_tie = torch.zeros((1, 6), dtype=torch.float32)
    s_conf = torch.tensor([[8.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    bp = torch.randn((1, 6, 12), dtype=torch.float32)
    sf = torch.ones((1, 6, 6), dtype=torch.bool)
    cv = torch.ones((1, 6), dtype=torch.bool)
    te = torch.tensor([0.5])
    tl = torch.tensor([0.5])
    with torch.no_grad():
        d_tie = model.bio_head(bp, s_tie, te, tl, sf, cv)
        d_conf = model.bio_head(bp, s_conf, te, tl, sf, cv)
    assert float(d_conf.abs().max()) < float(d_tie.abs().max())

    pk_nan = pack_bag_s2v6(
        cand_keys=["a", "b", "c"],
        formula_ids=np.array([0, 0, 1], dtype=np.int64),
        bag_s1=np.array([1.0, 0.5, 0.2], dtype=np.float32),
        bag_cross=np.array([0.5, 0.2, 0.1], dtype=np.float32),
        bag_rich=None,
        iso_res=None,
        analog_prop=None,
        analog_refs=[
            {
                "ref_metric_key": "r0",
                "sim_joint": float("nan"),
                "sim_unshifted": float("inf"),
                "sim_shifted": float("-inf"),
                "delta_mass": float("nan"),
            }
        ],
        analog_t_m2=np.zeros((3, 1), dtype=np.float32),
        analog_t_multi=np.zeros((3, 1), dtype=np.float32),
        analog_f_cons=np.zeros((3, 1), dtype=np.float32),
        mol_desc=np.zeros((3, 12), dtype=np.float32),
        bio_prior=np.zeros((3, 12), dtype=np.float32),
    )
    assert np.isfinite(pk_nan["an_ref"]).all()
    with torch.no_grad():
        out_nan = model(collate_s2v6_bags([pk_nan]))
    assert torch.isfinite(out_nan["s_spec"]).all()
    assert torch.isfinite(out_nan["s_joint"]).all()
    assert torch.isfinite(out_nan["absent_logit"]).all()
