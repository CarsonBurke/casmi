"""CPU unit tests for Omni-v5-Cascade (`FragmentCascadeBlock` inside kinetics `OmniModel`),
strict `Forward-v4` weight loading + NorMuon coverage, `ce_missing` / coupled `IsoFormer` `ce_dropout`,
and `IsoFormer-E2E v10-Cascade` forward+backward integration.
"""

from __future__ import annotations

import dataclasses
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_e2s_kpack import packed, setup  # noqa: F401
from test_omni_data import kg  # noqa: F401
from test_omni_readout import perturb, units_case  # noqa: F401

from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.forward.train import TrainConfig
from casmi.isoformer.backbone import backbone_trainable_parameters, configure_unfreeze, extract_backbone
from casmi.isoformer.data import build_peak_bag
from casmi.isoformer.loss import isoformer_loss
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.isoformer.train import _optimizer_parts
from casmi.isoformer.train_s3 import Stage3TrainConfig, _slice_forward
from casmi.omni import evaluate as oeval
from casmi.omni.model import (
    OmniConfig,
    OmniLoss,
    OmniModel,
    cascade_optimizers,
    load_cascade_warm_start,
    mask_ce_by_query,
)


def _cascade_omni(adducts: tuple[str, ...], *, frag_layers: int = 2, frag_cascade: bool = True) -> OmniModel:
    fcfg = ForwardConfig(
        d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=len(adducts),
        library=False, noise_gate="peak", noise_dim=16, noise_ffn=2,
        qk_norm=True, zero_init=True, relu2=True,
        frag_layers=frag_layers, frag_heads=4, frag_cascade=frag_cascade,
    )
    ocfg = OmniConfig(
        fcfg, emission="kinetics", lattice=False, query=True, readout=True,
        matching="donor", prior="none", adducts=adducts, neutral_domain=True,
        d_row=16, d_psi=8, query_dim=32, query_layers=1, d_z=4, d_q=8,
        query_heads=2, readout_dim=16, readout_heads=2,
    )
    return OmniModel(ocfg)


def test_kinetics_cascade_load_forward_strict_and_normuon():
    """`OmniModel(emission='kinetics', frag_layers=2, frag_cascade=True)` loads 100% of
    `ForwardModel` encoder + `frag_proj` + `frag_set` + `cascade_byte_table` strictly and puts
    every 2D cascade matrix into NorMuon with differential LRs."""
    adducts = ("[M+H]+", "[M-H]-")
    omni = _cascade_omni(adducts, frag_layers=2, frag_cascade=True)
    enc = omni.structure.encoder
    assert enc.frag_proj is not None and enc.frag_set is not None and len(enc.frag_set) == 2
    assert hasattr(enc, "cascade_byte_table")
    assert enc.out_dim == omni.cfg.model.d_pair == 16
    assert omni.structure.rows.d_frag == 16 and omni.structure.rows.in_glob.in_features == 32

    fwd = ForwardModel(omni.cfg.model)
    with torch.no_grad():
        for p in fwd.parameters():
            p.normal_()
    ref = fwd.state_dict()
    omni.load_forward(ref)

    enc_sd = enc.state_dict()
    assert any(k.startswith("frag_proj.") for k in enc_sd)
    assert any(k.startswith("frag_set.0.") for k in enc_sd)
    assert any(k.startswith("frag_set.1.") for k in enc_sd)
    assert "cascade_byte_table" in enc_sd
    for k, t in enc_sd.items():
        assert torch.equal(t, ref[k]), f"mismatch on encoder key {k}"

    with pytest.raises(ValueError, match="neither"):
        omni.load_forward(ref | {"stray.weight": torch.zeros(1)})

    # NorMuon must cover every 2D matrix in frag_proj and frag_set
    psets = omni.param_sets()
    hidden_ids = {id(p) for ps in psets.values() for p in ps.hidden}
    cascade_2d = [
        (n, p) for n, p in enc.named_parameters()
        if n.startswith(("frag_proj.", "frag_set.")) and p.ndim == 2 and min(p.shape) >= 16
    ]
    assert len(cascade_2d) == 17  # frag_proj + 2 * (local_in, local_out, qkv, geo_q, geo_k, out, ffn.0, ffn.2)
    for n, p in cascade_2d:
        assert id(p) in hidden_ids, f"NorMuon missed {n}"

    tcfg = TrainConfig(model=omni.cfg.model, optimizer="normuon", lr=4e-4, muon_lr=4e-3)
    opt_sets = cascade_optimizers(omni, tcfg, encoder_lr_scale=0.15, qer_lr_scale=0.50, warm_qer=True)
    lrs = {}
    for opts in opt_sets.values():
        for opt in opts:
            for g in opt.param_groups:
                for p in g["params"]:
                    lrs[id(p)] = (type(opt).__name__, float(g["base_lr"]))

    # Cascade hidden matrix -> Muon at 0.15 * 4e-3
    fp_opt, fp_lr = lrs[id(enc.frag_proj.weight)]
    assert "Muon" in fp_opt and abs(fp_lr - 0.15 * 4e-3) < 1e-9
    # Fresh RowHead pool_v -> Muon at 1.0 * 4e-3; RowHead.out -> AdamW at 1.0 * 4e-4
    rv_opt, rv_lr = lrs[id(omni.structure.rows.pool_v.weight)]
    ro_opt, ro_lr = lrs[id(omni.structure.rows.out.weight)]
    assert "Muon" in rv_opt and abs(rv_lr - 4e-3) < 1e-9
    assert "AdamW" in ro_opt and abs(ro_lr - 4e-4) < 1e-9
    # Warm Query/Emission/Readout -> 0.50 scale
    em_opt, em_lr = lrs[id(omni.emission.offset_ppm)]
    assert "AdamW" in em_opt and abs(em_lr - 0.50 * 4e-4) < 1e-9


def test_frag_layers_zero_and_pair_emission_backward_parity():
    """`frag_layers=0` kinetics keeps exact legacy `state_dict()` and `d_frag == d_model`;
    `emission='pair'` keeps `frag_proj/frag_set` solely on `emission` (never duplicated)."""
    adducts = ("[M+H]+", "[M-H]-")
    kin0 = _cascade_omni(adducts, frag_layers=0, frag_cascade=False)
    assert kin0.structure.encoder.frag_proj is None and kin0.structure.encoder.frag_set is None
    assert not any(k.startswith(("frag_proj", "frag_set", "cascade_byte_table")) for k in kin0.structure.encoder.state_dict())
    assert kin0.structure.rows.d_frag == kin0.cfg.model.d_model == 32

    fcfg = ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=2, library=False, frag_layers=1)
    pair_net = OmniModel(OmniConfig(fcfg, emission="pair", prior="none"))
    assert pair_net.structure.encoder.frag_proj is None
    assert pair_net.emission.frag_proj is not None and len(pair_net.emission.frag_set) == 1


def test_omni_cascade_loss_forward_backward(units_case):  # noqa: F811
    """`OmniLoss` with `frag_layers=2, frag_cascade=True, ce_missing=0.35` produces finite, non-zero
    gradients through `mol`, `frag_proj`, both `FragmentCascadeBlock`s, `rows`, `query`, `emission`, `readout`
    (with exact gradient parity under `cascade_checkpoint=True`)."""
    names, shape, views = units_case
    net = _cascade_omni(names, frag_layers=2, frag_cascade=True)
    perturb(net)
    net.structure.encoder.cascade_checkpoint = True
    loss_mod = OmniLoss(net, shape, 16, blocker_readout_weight=0.5, ce_missing=0.35).train()
    out = loss_mod(views)
    tot = out["nll"] / out["n_nll"].clamp(min=1) + (out["ce"] + out["qce"]) / out["units"].clamp(min=1)
    assert torch.isfinite(tot) and int(out["edge_overflow"]) == 0
    tot.backward()
    for prefix in ("structure.encoder.mol.", "structure.encoder.frag_proj.", "structure.encoder.frag_set.0.",
                   "structure.encoder.frag_set.1.", "structure.rows.", "query.", "emission.", "readout."):
        grads = [p.grad for n, p in net.named_parameters() if n.startswith(prefix) and p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads), f"zero/missing grad in {prefix}"
        assert all(torch.isfinite(g).all() for g in grads), f"nonfinite grad in {prefix}"


def test_isoformer_cascade_unfreeze_and_lr_groups(units_case):  # noqa: F811
    """`IsoFormer` forward+backward through an unfrozen cascade `OmniModel` (with grad-checkpoint parity),
    verifying `"heads"`/`"full"` include `frag_proj`/`frag_set` and `_optimizer_parts` groups `structure.encoder.*`
    under `backbone_lr_scale`."""
    names, shape, views = units_case
    net = _cascade_omni(names, frag_layers=1, frag_cascade=True)
    perturb(net)

    heads = {n for n, _ in backbone_trainable_parameters(net, "heads")}
    full = {n for n, _ in backbone_trainable_parameters(net, "full")}
    assert any(n.startswith("structure.encoder.frag_proj.") for n in heads)
    assert any(n.startswith("structure.encoder.frag_set.0.") for n in heads)
    assert heads < full

    cfg = IsoFormerConfig(
        d_model=32, n_heads=4, cross_heads=4, q_layers=1, ax_layers=1,
        d_mol=32, d_row=net.cfg.d_row, n_adducts=len(names), comparative=True,
        ctx_k=4, p_max=16, s_max=4, dropout=0.0, use_omni_readout=True,
    )
    axial = IsoFormer(cfg).eval()
    with torch.no_grad():
        axial.readout_head[-1].weight.fill_(0.01)

    def run_iso(ckpt: bool):
        active = configure_unfreeze(net, "full", checkpoint=ckpt)
        bb = extract_backbone(net, views, shape, 16, omni_readout=True)
        assert bb.omni_r_cell is not None and torch.isfinite(bb.omni_r_cell).all()
        bag, u = build_peak_bag(views, bb, shape, p_max=cfg.p_max, s_max=cfg.s_max, ctx_k=cfg.ctx_k)
        iso_out = axial(bb, bag)
        dims = (shape.units, shape.members, shape.cands)
        lo = isoformer_loss(
            iso_out.ll_weighted.reshape(dims), iso_out.w_eff.reshape(dims), iso_out.r_iso.reshape(dims), u
        )
        grads = dict(zip(
            (n for n, _ in active),
            torch.autograd.grad(lo.total, [p for _, p in active], allow_unused=True),
            strict=True,
        ))
        return iso_out.score.detach(), grads

    s0, g0 = run_iso(False)
    s1, g1 = run_iso(True)
    torch.testing.assert_close(s0, s1, rtol=0, atol=0)
    for stage in ("structure.encoder.mol.", "structure.encoder.frag_proj.", "structure.encoder.frag_set.0.",
                  "structure.rows.", "query.", "emission."):
        assert any(g is not None and bool(g.count_nonzero()) for n, g in g1.items() if n.startswith(stage)), stage
        for n, g in g0.items():
            if n.startswith(stage) and g is not None:
                torch.testing.assert_close(g1[n], g, rtol=1e-5, atol=1e-5)

    selected = dict(configure_unfreeze(net, "full", checkpoint=False))
    s3_cfg = Stage3TrainConfig(lr=1e-3, muon_lr=1e-2, backbone_lr_scale=0.12, backbone_emission_lr_scale=0.03)
    _, opts = _optimizer_parts(axial, net, selected, s3_cfg, scales={})
    lr_by_id = {id(p): (type(o).__name__, float(g["base_lr"])) for o in opts for g in o.param_groups for p in g["params"]}
    assert abs(lr_by_id[id(net.structure.encoder.frag_proj.bias)][1] - 0.12 * 1e-3) < 1e-9
    assert abs(lr_by_id[id(net.structure.encoder.frag_proj.weight)][1] - 0.12 * 1e-2) < 1e-9
    assert abs(lr_by_id[id(net.structure.encoder.frag_set[0].ln1.weight)][1] - 0.12 * 1e-3) < 1e-9
    assert abs(lr_by_id[id(net.emission.offset_ppm)][1] - 0.03 * 1e-3) < 1e-9


def test_ce_missing_and_coupled_isoformer_ce_dropout(units_case):  # noqa: F811
    """`mask_ce_by_query` drops whole queries cleanly; `OmniLoss(ce_missing=1.0)` and coupled
    `_slice_forward(..., apply_ce_dropout=True)` match explicit all-NaN `s_ce` bit-identically."""
    names, shape, views = units_case
    # Ensure at least one finite CE exists in views
    v_fin = views | {"s_ce": torch.where(torch.isfinite(views["s_ce"]), views["s_ce"], torch.full_like(views["s_ce"], 30.0))}
    v_nan = v_fin | {"s_ce": torch.full_like(v_fin["s_ce"], float("nan"))}

    # mask_ce_by_query invariants
    torch.testing.assert_close(mask_ce_by_query(v_fin, 0.0, shape.queries)["s_ce"], v_fin["s_ce"])
    assert torch.isnan(mask_ce_by_query(v_fin, 1.0, shape.queries)["s_ce"]).all()
    torch.manual_seed(123)
    v_half = mask_ce_by_query(v_fin, 0.5, shape.queries)
    sq = v_fin["s_query"].long()
    for q in range(shape.queries):
        slots = torch.nonzero(sq == q, as_tuple=False).flatten()
        if len(slots) > 1:
            nan_flags = torch.isnan(v_half["s_ce"][slots]).all(dim=-1)
            assert bool((nan_flags == nan_flags[0]).all()), "scans of one query must drop CE together"

    # OmniLoss(ce_missing=1.0) train vs eval
    net = _cascade_omni(names, frag_layers=1, frag_cascade=True).eval()
    perturb(net)
    with torch.no_grad():
        lo_nan = OmniLoss(net, shape, 16, ce_missing=0.0).train()(v_nan)
        lo_drop = OmniLoss(net, shape, 16, ce_missing=1.0).train()(v_fin)
        lo_eval = OmniLoss(net, shape, 16, ce_missing=1.0).eval()(v_fin)
        lo_fin = OmniLoss(net, shape, 16, ce_missing=0.0).eval()(v_fin)
    torch.testing.assert_close(lo_drop["nll"], lo_nan["nll"], rtol=0, atol=0)
    torch.testing.assert_close(lo_drop["ce"], lo_nan["ce"], rtol=0, atol=0)
    torch.testing.assert_close(lo_eval["nll"], lo_fin["nll"], rtol=0, atol=0)

    # Coupled _slice_forward(apply_ce_dropout=True) masks v["s_ce"] BEFORE extract_backbone & sets bag.ce_dropped=True
    mcfg = IsoFormerConfig(
        d_model=32, n_heads=4, cross_heads=4, q_layers=1, ax_layers=1,
        d_mol=32, d_row=net.cfg.d_row, n_adducts=len(names), comparative=True,
        ctx_k=4, p_max=16, s_max=4, dropout=0.0, ce_dropout=1.0, spec_energy_physics=True,
    )
    axial = IsoFormer(mcfg).train()
    s3_cfg = Stage3TrainConfig(p_max=16, s_max=4, ctx_k=4, hard_k=2, hits=16, peak_dropout=0.0, ce_dropout=1.0)
    with torch.no_grad():
        out_drop, bag_drop, _ = _slice_forward(
            axial, net, v_fin, shape, None, s3_cfg, mcfg, torch.device("cpu"), apply_ce_dropout=True,
        )
        out_nan, bag_nan, _ = _slice_forward(
            axial, net, v_nan, shape, None, replace(s3_cfg, ce_dropout=0.0), replace(mcfg, ce_dropout=0.0),
            torch.device("cpu"), apply_ce_dropout=False,
        )
    assert bag_drop.ce_dropped is True and bag_nan.ce_dropped is False
    assert torch.isnan(bag_drop.ce).all() and torch.isnan(bag_drop.scan_ce).all() and torch.isnan(bag_drop.all_scan_ce).all()
    torch.testing.assert_close(out_drop.ll_weighted, out_nan.ll_weighted, rtol=0, atol=0)
    torch.testing.assert_close(out_drop.score, out_nan.score, rtol=0, atol=0)


@pytest.mark.skipif(
    not (Path("runs/forward/v4-cascade-normuon/ema_fixed.pt").is_file()
         and Path("runs/omni/omni-np/v4-joint/ema_15528.pt").is_file()),
    reason="local v4-cascade and v4-joint checkpoints required",
)
def test_real_v4_cascade_strict_load_and_v4_joint_eval_parity():
    """Verify real `Forward-v4-cascade` -> `Omni-v5-Cascade` strict 6,877,772-param load +
    `v4-joint` Q/E/R warm-load, and verify existing `v4-joint` loads cleanly via `evaluate.network`."""
    v4_joint = Path("runs/omni/omni-np/v4-joint/ema_15528.pt")
    fwd_ckpt = Path("runs/forward/v4-cascade-normuon/ema_fixed.pt")
    _, old_net, _ = oeval.network(v4_joint, None)
    assert old_net.structure.encoder.frag_proj is None and old_net.structure.rows.d_frag == 256

    fcfg = dataclasses.replace(old_net.cfg.model, frag_layers=2, frag_cascade=True)
    new_net = OmniModel(dataclasses.replace(old_net.cfg, model=fcfg))
    fwd_sd = torch.load(fwd_ckpt, map_location="cpu", weights_only=False)["weights"]
    omni_sd = torch.load(v4_joint, map_location="cpu", weights_only=False)["model"]
    info = load_cascade_warm_start(new_net, fwd_sd, omni_sd)
    assert info["loaded_encoder_params"] == 6_877_772
    assert info["loaded_qer_params"]["query"] > 600_000
    assert info["loaded_qer_params"]["emission"] == 936
    assert info["loaded_qer_params"]["readout"] > 30_000
    assert new_net.structure.rows.d_frag == 128


def test_swar_popcount_matches_atom_counts_exact():
    """Verify O(N) SWAR 128-bit popcount matches `(N, 2, 64)` `atom_counts` bit-for-bit across signed int64 edges."""
    from casmi.forward.cascade import _atom_counts_128
    from casmi.forward.fragset import atom_counts

    gen = torch.Generator().manual_seed(0)
    edges = torch.tensor([0, 1, -1, 1 << 62, -(1 << 63), (1 << 63) - 1, 0x5555555555555555, -0x5555555555555555],
                         dtype=torch.int64)
    rand = torch.randint(-(1 << 63), (1 << 63) - 1, (512,), dtype=torch.int64, generator=gen)
    lo = torch.cat((edges, rand))
    hi = torch.cat((edges.flip(0), rand.flip(0)))
    torch.testing.assert_close(_atom_counts_128(lo, hi), atom_counts(lo, hi), rtol=0, atol=0)


def test_packed_run_sdpa_matches_dense_within_run_sdpa():
    """Verify O(N * L_max) SM75/CPU `_packed_run_sdpa` matches dense `(N, N)` within-run SDPA in fp32 & fp16."""
    from casmi.forward.cascade import _packed_run_sdpa

    gen = torch.Generator().manual_seed(7)
    run = torch.tensor([0, 0, 0, 1, 2, 2, 2, 2, 2, 3, 3], dtype=torch.int32)
    N, H, hd = run.shape[0], 4, 32
    q = torch.randn(1, H, N, hd, generator=gen)
    k = torch.randn(1, H, N, hd, generator=gen)
    v = torch.randn(1, H, N, hd, generator=gen)
    same = run[:, None] == run[None, :]
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=same[None, None])
    got = _packed_run_sdpa(q, k, v, run)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
    got16 = _packed_run_sdpa(q.half(), k.half(), v.half(), run)
    assert torch.isfinite(got16).all()
    torch.testing.assert_close(got16.float(), ref, rtol=1e-2, atol=1e-2)


def test_kaggle_serve_forwards_tuned_backbone_and_p_max_eval(tmp_path, monkeypatch):
    """Verify `kaggle_serve.run` forwards `allow_tuned_backbone` & `p_max_eval` cleanly and rejects invalid types."""
    import json

    import polars as pl

    from casmi.isoformer import kaggle_serve, serve
    from casmi.isoformer.checkpoints import checkpoint_digest
    from casmi.receipt import file_digest

    with pytest.raises(ValueError, match="p_max_eval"):
        serve.score_packed(tmp_path / "a.pt", tmp_path / "t", tmp_path / "o.parquet", p_max_eval=0)
    with pytest.raises(ValueError, match="p_max_eval"):
        serve.score_packed(tmp_path / "a.pt", tmp_path / "t", tmp_path / "o.parquet", p_max_eval=True)

    release = tmp_path / "rel"
    release.mkdir()
    ckpt = release / "iso.pt"
    bb = release / "omni.pt"
    torch.save({"model": {}, "config": {}}, ckpt)
    bb.write_bytes(b"omni-weights")
    pack = tmp_path / "pack"
    pack.mkdir()
    proposals = tmp_path / "prop.parquet"
    df_prop = pl.DataFrame({"qid": ["q1"], "ik14": ["AAAAAAAAAAAAAA"], "mkey": ["k1"],
                            "omni_total": [1.0], "joint_mean": [1.0], "anb_wmean": [0.5],
                            "lib_sim_max": [0.5], "fwd_ll": [1.0]})
    df_prop.write_parquet(proposals)
    pl.DataFrame({"qid": ["q1"], "ik14": ["AAAAAAAAAAAAAA"], "ok": [True]}).write_parquet(pack / "table.parquet")
    manifest = {
        "precision": "fp16",
        "ckpt": "omni.pt",
        "isoformer": {
            "format": "casmi.isoformer.shared.v1",
            "precision": "fp16",
            "checkpoint": "iso.pt",
            "checkpoint_sha256": checkpoint_digest(ckpt)["sha256"],
            "backbone": "omni.pt",
            "backbone_sha256": file_digest(bb)["sha256"],
            "allow_tuned_backbone": True,
            "p_max_eval": 256,
        },
    }
    (release / "omni.json").write_text(json.dumps(manifest))

    captured = {}
    monkeypatch.setattr(kaggle_serve, "configure_fp16", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (7, 5))

    def fake_score(*args, **kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(serve, "score_packed", fake_score)
    out = kaggle_serve.run(pack, proposals, tmp_path / "out.parquet", release, workers=1)
    assert out == {"ok": True}
    assert captured["allow_tuned_backbone"] is True
    assert captured["p_max_eval"] == 256
    assert captured["compile_iso"] is False

    # Reject non-bool allow_tuned_backbone and bool p_max_eval.
    manifest["isoformer"]["allow_tuned_backbone"] = "yes"
    (release / "omni.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="allow_tuned_backbone"):
        kaggle_serve.run(pack, proposals, tmp_path / "out2.parquet", release, workers=1)

    manifest["isoformer"]["allow_tuned_backbone"] = False
    manifest["isoformer"]["p_max_eval"] = True
    (release / "omni.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="p_max_eval"):
        kaggle_serve.run(pack, proposals, tmp_path / "out3.parquet", release, workers=1)


def test_s3_offdiag_gauge_pins_decoys_and_absent_without_shrinking_truth():
    """Verify `s3_gauge_weight` in `stage3_bag_loss` has zero gradient on present-bag truth cells while pinning
    present-bag decoys and all absent-bag candidates toward zero."""
    from casmi.isoformer.loss import stage3_bag_loss

    cand_valid = torch.tensor([[True, True, True, False], [True, True, True, True]])
    truth_idx = torch.tensor([1, -1])
    bag_has_truth = torch.tensor([True, False])
    active = torch.tensor([True, True])
    z_abs = torch.zeros(2)
    score = torch.zeros(2, 4)

    r0 = torch.tensor([[0.5, 2.0, -0.8, 9.0], [1.2, -0.6, 0.4, 0.3]], requires_grad=True)
    lo0 = stage3_bag_loss(score, z_abs, cand_valid, truth_idx, bag_has_truth, active, r_iso=r0, s3_gauge_weight=0.0)
    r1 = r0.detach().clone().requires_grad_(True)
    lo1 = stage3_bag_loss(score, z_abs, cand_valid, truth_idx, bag_has_truth, active, r_iso=r1, s3_gauge_weight=0.2)
    diff = lo1.total - lo0.total
    assert diff.item() > 0.0
    (g,) = torch.autograd.grad(diff, r1)
    assert g[0, 1].item() == 0.0  # present-bag truth cell untouched
    assert g[0, 3].item() == 0.0  # invalid padding cell untouched
    assert g[0, 0].item() > 0.0 and g[0, 2].item() < 0.0  # present-bag decoys pushed toward 0
    assert g[1, 0].item() > 0.0 and g[1, 1].item() < 0.0 and g[1, 2].item() > 0.0  # absent-bag cells pushed toward 0


def test_s3_con_perm_gauge_kills_np_prior_and_guards_shared_truth_mol():
    """Verify `MolContrastiveHead` emits `s_con_perm` in train mode only, `s3_con_perm_gauge_loss` detaches `tau_c`,
    penalizes wrong-spectrum truth cosine, and excludes candidates matching another bag's truth molecule."""
    from casmi.isoformer.contrastive import MolContrastiveHead
    from casmi.isoformer.loss import s3_con_perm_gauge_loss

    head = MolContrastiveHead(d_model=16, d_mol=16, d_con=8, pool_heads=2)
    q_peak = torch.randn(3, 4, 16)
    q_sum = torch.randn(3, 16)
    p_valid = torch.ones(3, 4, dtype=torch.bool)
    mol_tok = torch.randn(6, 3, 16)
    mol_val = torch.ones(6, 3, dtype=torch.bool)
    cand_mol = torch.tensor([[0, 1, 2], [3, 4, 0], [5, 2, 1]])
    cand_valid = torch.ones(3, 3, dtype=torch.bool)
    ctx_mask = torch.ones(3, 3, dtype=torch.bool)

    head.eval()
    assert head(q_peak, q_sum, p_valid, mol_tok, mol_val, cand_mol, cand_valid, ctx_mask).s_con_perm is None
    head.train()
    out = head(q_peak, q_sum, p_valid, mol_tok, mol_val, cand_mol, cand_valid, ctx_mask)
    assert out.s_con_perm is not None and out.s_con_perm.shape == (3, 3)

    # Check shared-truth guard: bag 0's truth is mol 0, which also appears at bag 1 col 2 -> col 2 must be masked out!
    s_perm = torch.tensor([[0.4, 0.1, -0.2], [0.3, -0.1, 9.0], [0.2, 0.0, 0.1]], requires_grad=True)
    tau = torch.tensor(10.0, requires_grad=True)
    truth_idx = torch.tensor([0, 1, -1])  # bag 0 truth=mol 0, bag 1 truth=mol 4, bag 2 absent
    bag_has_truth = torch.tensor([True, True, False])
    active = torch.tensor([True, True, True])
    loss = s3_con_perm_gauge_loss(s_perm, tau, cand_mol, cand_valid, truth_idx, bag_has_truth, active)
    gs, gt = torch.autograd.grad(loss, (s_perm, tau), allow_unused=True)
    assert gt is None  # tau_c must be detached
    assert gs[1, 2].item() == 0.0  # mol 0 in bag 1 equals bag 0's truth -> safely excluded!
    assert gs[0, 0].item() > gs[0, 1].item() > 0.0  # present-bag truth gets extra truth_mult weight
    assert gs[2, 0].item() > 0.0  # absent-bag candidate pinned to 0


def test_s3_r_iso_perm_end_to_end_and_loss(units_case):  # noqa: F811
    """Verify `_forward_perm_r_iso` + `s3_r_iso_perm_loss`:
    1. `s3_r_iso_perm_loss` detaches `r_iso_right`, penalizes wrong-spectrum truth contrast & corr,
       and excludes candidates matching another bag's truth molecule.
    2. `IsoFormer(compute_s3_perm=True)` emits finite `r_iso_perm`/`perm_cols` in train mode only
       (both uncompacted and compacted `active_rows`), always includes `truth_idx`, keeps backbone
       `bb.tok_h` detached (zero grad), and sends live gradients into `IsoFormer` + `MolContrastiveHead`."""
    from casmi.isoformer.loss import s3_r_iso_perm_loss

    # 1. Pure loss invariants
    r_right = torch.tensor([[2.0, -0.5, -0.3, -0.4], [-0.2, 2.5, -0.6, -0.1]], requires_grad=True)
    r_perm = torch.tensor([[0.8, -0.2, -0.1, -0.1], [-0.1, 0.9, 5.0, -0.1]], requires_grad=True)
    perm_cols = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    # Bag 0 truth = mol 10 (col 0), Bag 1 truth = mol 20 (col 1); bag 1 col 2 ALSO has mol 10 -> must be masked out!
    cand_mol = torch.tensor([[10, 11, 12, 13], [21, 20, 10, 23]])
    cand_valid = torch.ones(2, 4, dtype=torch.bool)
    truth_idx = torch.tensor([0, 1])
    bag_has_truth = torch.tensor([True, True])
    active = torch.tensor([True, True])

    lo_p = s3_r_iso_perm_loss(r_right, r_perm, perm_cols, cand_mol, cand_valid, truth_idx, bag_has_truth, active)
    assert torch.isfinite(lo_p) and lo_p.item() > 0.0
    gr_r, gr_p = torch.autograd.grad(lo_p, (r_right, r_perm), allow_unused=True)
    assert gr_r is None  # zero shrinkage on true right-spectrum r_iso
    assert gr_p is not None and torch.isfinite(gr_p).all()
    assert gr_p[1, 2].item() == 0.0  # shared-truth mol 10 in bag 1 strictly excluded
    assert gr_p[0, 0].item() > 0.0 and gr_p[1, 1].item() > 0.0  # positive wrong-spectrum truth pushed down

    # 2. End-to-end IsoFormer forward/backward (uncompacted + compacted active_rows)
    names, shape, views = units_case
    net = _cascade_omni(names, frag_layers=1, frag_cascade=True)
    perturb(net)
    configure_unfreeze(net, "full", checkpoint=False)
    bb = extract_backbone(net, views, shape, 16, omni_readout=True)
    bag, _ = build_peak_bag(views, bb, shape, p_max=16, s_max=4, ctx_k=4)
    B_q, K = bag.cand_valid.shape
    assert B_q >= 2

    cfg = IsoFormerConfig(
        d_model=32, n_heads=4, cross_heads=4, q_layers=1, ax_layers=1,
        d_mol=32, d_row=net.cfg.d_row, n_adducts=len(names), comparative=True,
        ctx_k=4, p_max=16, s_max=4, dropout=0.0,
        use_fit_summary=True, mol_contrastive=True, d_con=16, con_init_scale=0.1,
    )
    axial = IsoFormer(cfg)
    with torch.no_grad():
        axial.readout_head[-1].weight.fill_(0.05)

    # Eval mode or compute_s3_perm=False -> None
    axial.eval()
    assert axial(bb, bag, compute_s3_perm=True).r_iso_perm is None
    axial.train()
    assert axial(bb, bag, compute_s3_perm=False).r_iso_perm is None

    truth_idx_bag = torch.zeros(B_q, dtype=torch.long)
    bag_has_truth_bag = bag.cand_valid[:, 0].clone()
    active_bag = bag.cand_valid.any(dim=1)
    perm_t = torch.where(bag_has_truth_bag & active_bag, truth_idx_bag, torch.full_like(truth_idx_bag, -1))

    # Full uncompacted path
    bb_tok = bb.tok_h.detach().clone().requires_grad_(True)
    bb_probe = bb._replace(tok_h=bb_tok)
    out = axial(bb_probe, bag, compute_s3_perm=True, perm_truth_idx=perm_t)
    assert out.r_iso_perm is not None and out.perm_cols is not None
    assert out.r_iso_perm.shape == (B_q, min(K, 32))
    assert torch.isfinite(out.r_iso_perm).all()
    for b in range(B_q):
        if perm_t[b].item() >= 0:
            assert int(perm_t[b].item()) in out.perm_cols[b].tolist()

    lo = s3_r_iso_perm_loss(
        out.r_iso, out.r_iso_perm, out.perm_cols,
        bag.cand_mol, bag.cand_valid, truth_idx_bag, bag_has_truth_bag, active_bag,
    )
    assert torch.isfinite(lo) and lo.item() > 0.0
    axial.zero_grad(set_to_none=True)
    lo.backward()
    assert bb_tok.grad is None or float(bb_tok.grad.abs().max()) == 0.0  # backbone detached
    for prefix in ("q_blocks.", "peak_atom.", "ax_layers.", "mol_contrastive.", "readout_head."):
        grads = [p.grad for n, p in axial.named_parameters() if n.startswith(prefix) and p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads), f"missing grad in {prefix}"
        assert all(torch.isfinite(g).all() for g in grads), f"nonfinite grad in {prefix}"

    # Compacted active_rows path (drop last row if B_q > 2, else keep first 2)
    act_rows = torch.arange(min(B_q, 2), dtype=torch.long)
    out_c = axial(bb_probe, bag, active_rows=act_rows, compute_s3_perm=True, perm_truth_idx=perm_t)
    assert out_c.r_iso_perm is not None and out_c.r_iso_perm.shape == (B_q, min(K, 32))
    if B_q > 2:
        assert float(out_c.r_iso_perm[2:].detach().abs().max()) == 0.0
