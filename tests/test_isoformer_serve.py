"""Joint serving taps the native computations in a single counted batch."""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from test_e2s_kpack import packed, setup  # noqa: F401
from test_e2s_ktrain import holding_shape

from casmi import receipt
from casmi.batchbuf import views
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.kinetics import adduct_tables
from casmi.forward.model import ForwardConfig
from casmi.isoformer.backbone import carrier_product_metadata, extract_backbone
from casmi.isoformer.checkpoints import checkpoint_digest
from casmi.isoformer.data import adduct_carrier_array, build_peak_bag, precompute_peak_bag_cpu
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.isoformer.serve import (
    _iso_columns,
    _omni_batch,
    batch_metadata,
    candidate_metadata,
    iso_head,
    load_guarded_evidence,
    score_packed,
    score_parity,
    select_slate,
    shared_backbone,
)
from casmi.omni.contracts import OmniShape
from casmi.omni.data import QueryCells, QueryReadCollator, QueryReadSet
from casmi.omni.model import OmniConfig, OmniModel
from casmi.omni.train import QueryRead


@pytest.mark.parametrize(("list_head", "stage3", "carrier_product"), [
    (False, False, False), (True, False, False), (True, True, False), (True, True, True),
])
def test_joint_read_matches_both_native_readers_and_executes_one_backbone(
    packed, list_head, stage3, carrier_product,  # noqa: F811
):
    if stage3 and "use_absent_head" not in IsoFormerConfig.__dataclass_fields__:
        pytest.skip("the current runtime predates Stage 3")
    store, ss = packed
    spectra = PackedSpectra.build(ss, max_peaks=32)
    cells = QueryCells.of_terms(np.repeat([0, 1], 2), np.zeros(4), np.repeat([0, 1], 2), np.tile([0, 1], 2))
    cands = 3 if stage3 else 2
    rs = QueryReadSet("toy", store, spectra, cells, cands=cands)
    rs.ends = np.array([1], np.int64)
    base = holding_shape(store, spectra, rs.i_mol, rs.i_spec)
    # Kinetic isotope rows can yield more matches than the fwd-v2 pair count on this fixture.
    sh = OmniShape(**(asdict(base) | {"units": 2, "cands": cands, "queries": 1, "raw_peaks": True, "edges": 1024,
                                    "formulas": base.formulas + 8}))
    counts = np.diff(spectra.off).astype(np.int32)
    buf = QueryReadCollator(store, spectra, sh, counts)(rs, 0)["buf"]
    v = views(buf, sh.layout()[0])
    adducts = tuple(ss.adducts.names)
    fwd = ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=len(adducts), noise_gate="peak")
    net = OmniModel(OmniConfig(fwd, emission="kinetics", adducts=adducts, query=True, readout=True,
                               query_dim=32, query_layers=1, query_heads=2, d_row=16, d_q=16,
                               readout_dim=32, readout_heads=4, readout_list=list_head)).eval()
    options = dict(use_absent_head=True, use_fit_summary=True, use_cand_ev=True, cand_struct_bias=True) if stage3 else {}
    cfg = IsoFormerConfig(d_model=32, n_heads=4, cross_heads=4, d_mol=32, d_row=16, n_adducts=len(adducts),
                          q_layers=1, ax_layers=1, ctx_k=2, comparative=True, p_max=12, s_max=2,
                          anchor_bb_log_rho=True, use_subformula_ann=True, frag_atom_bind=True, row_context=True,
                          **options)
    iso = IsoFormer(cfg).eval()
    with torch.no_grad():
        iso.readout_head[-1].weight.fill_(0.01)
        if list_head:
            net.readout.lists.h[-1].weight.fill_(0.025)
        if stage3:
            iso.ev_proj[-1].weight[0, :].fill_(0.3)
    carrier = adduct_carrier_array(net)
    pre = precompute_peak_bag_cpu(buf, sh, p_max=cfg.p_max, s_max=cfg.s_max, compute_ann=True,
                                  adduct_carrier=carrier)
    ref_bb = extract_backbone(net, v, sh, 4, read=True, carrier_product=carrier_product)
    bag, _ = build_peak_bag(v, ref_bb, sh, p_max=cfg.p_max, s_max=cfg.s_max, ctx_k=cfg.ctx_k,
                            compute_ann=cfg.use_subformula_ann, peak_dropout=0.0, pre=pre)
    meta = None
    if stage3:
        rows = pl.DataFrame({"qid": [1, 1], "ik14": ["a", "b"], "formula": ["C8", "C9"]})
        evidence = pl.DataFrame({"qid": [1, 1], "ik14": ["b", "a"], "lib_sim_max": [None, 0.8]})
        meta = batch_metadata(candidate_metadata(rows, evidence, cfg.n_ev_channels), sh, *rs.cells_of(0))
        # Native score-bags uses arbitrary formula vocab IDs and finite channel cells.
        values = torch.zeros((2, 3, 4))
        observed = torch.zeros_like(values, dtype=torch.bool)
        values[0, 0, 1] = 0.8
        observed[0, 0, 1] = True
        bag = bag._replace(cand_formula_id=torch.tensor([[18, 15, -1], [-1, -1, -1]]),
                           cand_ev=values, cand_ev_valid=observed)
    ref = iso(ref_bb, bag)
    native_omni = QueryRead(net, sh, 4)(v)

    counts = [0, 0, 0]
    handles = []
    for i, module in enumerate((net.structure.encoder.mol, net.query, net.emission)):
        def called(_module, _args, _output, i=i):
            counts[i] += 1
        handles.append(module.register_forward_hook(called))
    try:
        actual = shared_backbone(net, v, sh, 4, torch.from_numpy(carrier), carrier_product=carrier_product)
        planned = precompute_peak_bag_cpu(buf, sh, p_max=cfg.p_max, s_max=cfg.s_max, compute_ann=True,
                                          adduct_carrier=carrier, precompute_cell_slots=True)
        iso_score = iso_head(iso, actual.backbone, v, sh, planned, meta,
                             active_rows=torch.tensor([0]), edge_limit=int(actual.backbone.table.n))
        pre_list_score, r_cell, r_list = _omni_batch(actual.omni, net, v, sh, unique_scans=True)
    finally:
        for handle in handles:
            handle.remove()

    assert counts == [1, 1, 1]
    assert actual.backbone.table.n > 0
    bb = actual.backbone
    assert bb.formula_valid.sum() == v["m_formulas"].sum()
    assert (~bb.formula_valid).any()
    assert (bb.formula_mol[~bb.formula_valid] == 0).all()
    if carrier_product:
        assert bb.carrier_scan is not None
        assert bb.cut_counts is not None
        torch.testing.assert_close(bb.cut_counts.sum(-1), bb.formula_valid.float())
    else:
        assert bb.carrier_scan is bb.cut_counts is bb.peak_evidence_offset is None
    for name, a, b in zip(ref_bb._fields, actual.backbone, ref_bb, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0, equal_nan=True, msg=lambda msg, name=name: f"{name}: {msg}")
    for a, b in zip(iso_score[:5], ref[:5], strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    if stage3:
        torch.testing.assert_close(iso_score.z_absent, ref.z_absent, atol=0, rtol=0)
        z, prob = _iso_columns(iso_score, bag.cand_valid)[-2:]
        expected = torch.sigmoid(ref.z_absent[0] - torch.logsumexp(ref.score[0, :2], dim=-1))
        torch.testing.assert_close(z[0], ref.z_absent[0].expand_as(z[0]), atol=0, rtol=0)
        torch.testing.assert_close(prob[0], expected.expand_as(prob[0]), atol=0, rtol=0)
        no_ev = meta._replace(evidence=None, evidence_valid=None)
        fallback = iso_head(iso, actual.backbone, v, sh, pre, no_ev)
        native_missing = iso(ref_bb, bag._replace(cand_ev=None, cand_ev_valid=None))
        torch.testing.assert_close(fallback.score, native_missing.score, atol=0, rtol=0)
        assert not torch.equal(fallback.score, iso_score.score)
    torch.testing.assert_close(actual.omni.e.spec_ll, native_omni["spec_ll"], atol=0, rtol=0)
    torch.testing.assert_close(pre_list_score, native_omni["cell_ll"] + native_omni["cell_r"], atol=0, rtol=0)
    torch.testing.assert_close(r_cell, native_omni["cell_r"], atol=0, rtol=0)
    assert r_list.isfinite().all()
    if not list_head:
        assert not r_list.count_nonzero()
    else:
        native_list = _omni_batch(actual.omni, net, v, sh)[2]
        assert native_list.count_nonzero()
        torch.testing.assert_close(r_list, native_list, atol=1e-6, rtol=1e-6)


def test_carrier_product_metadata_masks_radicals_invalid_slots_and_padded_formulas():
    names = ("[M+H]+", "[M+Na]+", "[M]+", "[M+Cl]-", "[M-H2O-H]-")
    classes = torch.from_numpy(adduct_tables(names)["cls"])
    emission = SimpleNamespace(observe=SimpleNamespace(adduct_cls=classes),
                               log_sigma_ppm=torch.log(torch.tensor([4.0])),
                               log_sigma_abs=torch.log(torch.tensor([0.0005])))
    v = {"s_carrier_mass": torch.tensor([torch.nan, 22.99, 0.0, 34.97, torch.nan, 35.0, 35.0, 35.0])}
    batch = {
        "u_valid": torch.tensor([True, True, True, True, True, False, True, True]),
        "u_charge": torch.tensor([1, 1, 1, -1, -1, 1, 1, -2]),
        "u_adduct": torch.tensor([0, 1, 2, 3, 4, 3, 50, 3]),
        "u_domain": torch.zeros(8, dtype=torch.long),
        "u_pmz": torch.tensor([300.0, 400.0, 500.0, 600.0, 700.0, 0.0, 100.0, 200.0]),
        "u_ce": torch.tensor([[torch.nan, torch.nan], [10, 20], [20, torch.inf], [torch.nan, 50],
                              [30, 30], [600, 600], [40, 50], [80, 90]]),
        "formula_valid": torch.tensor([True, False, True]),
        "frag_cuts": torch.tensor([0, 1, 1, 3, 2, 0, 4]),
        "up_valid": torch.tensor([True, True, False]),
        "up_spec": torch.tensor([1, 3, 8]),
        "up_mz": torch.tensor([290.0, 450.0, 0.0]),
    }
    index = {"slot_formula": torch.tensor([0, 0, 0, 1, 2, 3, 2])}
    gate = torch.tensor([0.2, -0.4, torch.nan])
    values = carrier_product_metadata(SimpleNamespace(emission=emission), v, batch, index, gate)
    assert values["carrier_enabled"].tolist() == [False, True, False, True, False, False, False, False]
    assert values["carrier_adduct"].tolist() == [0, 1, 2, 3, 4, 0, 0, 3]
    torch.testing.assert_close(values["carrier_scan"][1, 3:], torch.tensor([0.1, 0.15, 0.2, 1.0, 1.0]))
    assert values["carrier_scan"][0, 3:].count_nonzero() == 0
    assert values["carrier_scan"][5].count_nonzero() == 0
    torch.testing.assert_close(values["cut_counts"], torch.tensor([[1/3, 2/3, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]]))
    var = (4e-6 * batch["up_mz"][:2]).square() + 5e-4**2
    expected = torch.log(torch.tensor([402.0, 602.0])) - 0.5 * torch.log(2 * torch.pi * var) - gate[:2]
    torch.testing.assert_close(values["peak_evidence_offset"], torch.cat([expected, torch.zeros(1)]))


def test_serving_rejects_original_and_copied_stage2_weights_before_cuda(tmp_path, monkeypatch):
    from casmi.isoformer.train_s3 import Stage3TrainConfig, _build_stage3_model

    checkpoint = tmp_path / "release-other-name.pt"
    checkpoint.write_bytes(b"stage2 weights")
    identity = receipt.file_digest(checkpoint)
    assert checkpoint_digest(checkpoint) == identity
    monkeypatch.setattr("casmi.isoformer.checkpoints.RETRACTED_STAGE2", {identity["sha256"]})
    table = tmp_path / "table"
    output = tmp_path / "scores.parquet"
    with pytest.raises(ValueError, match="retracted IsoFormer Stage 2"):
        score_packed(checkpoint, table, output)
    with pytest.raises(ValueError, match="retracted IsoFormer Stage 2"):
        checkpoint_digest(tmp_path / "isoformer" / "stage2-full" / "ema_best.pt")
    with pytest.raises(ValueError, match="retracted IsoFormer Stage 2"):
        _build_stage3_model(Stage3TrainConfig(init_stage2=str(checkpoint)), torch.device("cpu"))
    assert not output.exists()


def test_flex_score_modifiers_allow_half_under_float_inputs(monkeypatch):
    from casmi.isoformer import model

    def lower_in_half(q, k, v, *, score_mod, **kwargs):
        i = torch.tensor(0)
        score = torch.tensor(0.75, dtype=torch.float16)
        keep = score_mod(score, i, i, i, i)
        drop = score_mod(score, i, i, i, torch.tensor(1))
        assert keep == score
        assert torch.isneginf(drop)

    monkeypatch.setattr(model, "flex_attention", lower_in_half)
    qkv = torch.zeros((1, 1, 2, 2))
    valid = torch.tensor([[True, False]])
    idx = torch.tensor([0])
    model._compiled_flex_atom.__wrapped__(qkv, qkv, qkv, valid)
    model._compiled_flex_peak.__wrapped__(
        qkv, qkv, qkv, valid, torch.zeros((1, 2), dtype=torch.long), torch.zeros((1, 1, 1, 1)), idx,
    )
    model._compiled_flex_cand.__wrapped__(
        qkv, qkv, qkv, torch.eye(2, dtype=torch.bool)[None], torch.zeros((1, 1, 2, 2)), idx,
    )


def test_slate_preserves_order_and_formula_units():
    t = pl.DataFrame({"qid": [50, 50, 20], "ik14": ["a", "b", "a"], "row": [1, 2, 3],
                      "formula": ["C8", "C9", "C8"], "ok": [True, True, True]})
    q = pl.DataFrame({"qid": [20, 50], "spectra": [[2], [10, 9]]})
    supplied = t[[1, 2, 0]].select("qid", "ik14")
    whole, cells, cands = select_slate(t, q, supplied, False)
    assert whole.select("qid", "ik14").equals(supplied)
    assert cands == 2 and cells.query.tolist() == [1, 0, 1]
    assert cells.spec.tolist() == [2, 9, 10]
    split, cells, cands = select_slate(t, q, supplied, True)
    assert split.equals(whole) and cands == 1 and np.unique(cells.query).size == 3
    with pytest.raises(ValueError, match="missing from"):
        select_slate(t, q, pl.DataFrame({"qid": [99], "ik14": ["a"]}), False)
    with pytest.raises(ValueError, match="unpackable"):
        select_slate(t.with_columns(ok=pl.Series([True, False, True])), q, supplied, False)


def test_score_parity_checks_physical_keys_after_ordering():
    a = pl.DataFrame({"qid": [1, 2], "ik14": ["a", "b"], "score": [1., 2.],
                      "ll_weighted": [1., 2.], "r_iso": [0., 0.], "w_ll": [1., 1.]})
    assert score_parity(a, a.reverse())["bitwise"]
    routed = a.with_columns(z_absent=pl.Series([0.0, 0.0]), p_absent=pl.Series([0.3, 0.1]))
    assert score_parity(routed, routed.reverse())["max_abs"]["p_absent"] == 0
    with pytest.raises(ValueError, match="same finite rows"):
        score_parity(a, a.with_columns(qid=pl.Series([2, 3])))
    with pytest.raises(AssertionError):
        score_parity(a, a.with_columns(score=pl.col("score") + 1))


def test_kaggle_parity_receipt_checks_fp32_bits_and_both_routing_channels():
    import importlib.util
    from pathlib import Path

    runner = Path(__file__).resolve().parents[1] / "scripts/kaggle/isoformer_fp16_parity.py"
    spec = importlib.util.spec_from_file_location("isoformer_fp16_parity", runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    compare = module.compare

    scores = pl.DataFrame({"qid": [1, 1], "ik14": ["a", "b"], "score": [1., 2.], "ll_weighted": [1., 2.],
                           "r_iso": [0., -0.], "w_ll": [1., 1.], "z_absent": [0., 0.], "p_absent": [0.25, 0.25]})
    assert list(compare(scores, scores.reverse())["bit_mismatches"].values()) == [0] * 6
    changed = scores.with_columns(r_iso=pl.lit(0.), p_absent=pl.lit(0.3))
    report = compare(scores, changed)
    assert report["bit_mismatches"]["r_iso"] == 1
    assert report["bit_mismatches"]["p_absent"] == 2
    assert report["rank_mismatch_queries"] == 0
    with pytest.raises(ValueError, match="both routing channels"):
        compare(scores.drop("p_absent"), scores)


def test_guarded_evidence_is_bound_to_exact_slate_acquisitions_and_channel_file(tmp_path):
    t = pl.DataFrame({"qid": [7, 7, 12], "ik14": ["a", "b", "c"], "formula": ["C8", "C8", None]})
    q = pl.DataFrame({"qid": [7, 12], "spectra": [[8, 19], [20]]})
    supplied = t.select("qid", "ik14").with_columns(
        ana_wmean=pl.Series([0.2, np.inf, None]), writer_pmi=pl.Series([None, -2.0, 0.0]),
        rank=pl.Series([1, 0, 0]),
    ).reverse()
    t.write_parquet(tmp_path / "table.parquet")
    q.write_parquet(tmp_path / "queries.parquet")
    supplied.write_parquet(tmp_path / "channels.parquet")
    proof = tmp_path / "evidence.json"
    manifest = {"format": "isoformer-candidate-evidence-v1",
                "guard": {"sha256": "a" * 64, "overlap": {"key": 0, "series": 0, "copy": 0}},
                "slate": receipt.file_digest(tmp_path / "table.parquet"),
                "queries": receipt.file_digest(tmp_path / "queries.parquet"),
                "channels": receipt.file_digest(tmp_path / "channels.parquet")}
    receipt.write(proof, manifest)
    sha = receipt.file_digest(proof)["sha256"]
    loaded, _ = load_guarded_evidence(tmp_path, sha, tmp_path, None, 4)
    assert loaded.columns == ["qid", "ik14", "ana_wmean", "writer_pmi"]
    meta = candidate_metadata(t, loaded, 4)
    assert meta.formula.tolist() == [0, 0, -1]
    torch.testing.assert_close(meta.evidence, torch.tensor([[0.2, 0, 0, 0], [0, 0, -2, 0], [0, 0, 0, 0]]))
    assert meta.evidence_valid.tolist() == [[True, False, False, False], [False, False, True, False],
                                            [False, False, True, False]]
    padded = candidate_metadata(t, loaded, 5)
    assert not padded.evidence_valid[:, -1].any()
    with pytest.raises(ValueError, match="exactly"):
        candidate_metadata(t, loaded.head(2), 4)
    with pytest.raises(ValueError, match="SHA-256"):
        load_guarded_evidence(tmp_path, "evil", tmp_path, None, 4)
    q.reverse().write_parquet(tmp_path / "queries.parquet")
    with pytest.raises(ValueError, match="acquisition"):
        load_guarded_evidence(tmp_path, sha, tmp_path, None, 4)
    q.write_parquet(tmp_path / "queries.parquet")
    supplied.with_columns(writer_pmi=pl.lit(50.0)).write_parquet(tmp_path / "channels.parquet")
    with pytest.raises(ValueError, match="channels differ"):
        load_guarded_evidence(tmp_path, sha, tmp_path, None, 4)
