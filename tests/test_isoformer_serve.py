"""Joint serving taps the native computations in a single counted batch."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path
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
from casmi.isoformer.eval import bag_absent_probabilities
from casmi.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES, LibraryEvidence
from casmi.isoformer.model import (
    CandComparativeBlock,
    IsoFormer,
    IsoFormerConfig,
    _peak_attention_with_scan_bias,
)
from casmi.isoformer.serve import (
    _bound_fingerprints,
    _iso_columns,
    _omni_batch,
    batch_metadata,
    candidate_metadata,
    iso_head,
    library_query_map,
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


@pytest.mark.parametrize(("list_head", "stage3", "library_readout", "carrier_product"), [
    (False, False, None, False),
    (True, False, None, False),
    (True, True, None, False),
    (True, True, "peak", False),
    (True, True, "donor", False),
    (True, True, "wide", False),
    (True, True, "joint", False),
    (True, True, None, True),
    (True, True, "peak", True),
])
def test_joint_read_matches_both_native_readers_and_executes_one_backbone(
    packed, list_head, stage3, library_readout, carrier_product, monkeypatch,  # noqa: F811
):
    if stage3 and "use_absent_head" not in IsoFormerConfig.__dataclass_fields__:
        pytest.skip("the current runtime predates Stage 3")
    with_library = library_readout is not None
    donor_readout = library_readout in ("donor", "wide", "joint")
    wide_library = library_readout in ("wide", "joint")
    joint = library_readout == "joint"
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
    options = dict(use_absent_head=True, use_fit_summary=True, use_cand_ev=not with_library, cand_struct_bias=True,
                   library_analog=with_library, library_separate_alignments=with_library,
                   library_donor_readout=donor_readout, library_flash_analog=joint, library_topology=joint,
                   library_route_events="detach" if joint else "none") if stage3 else {}
    cfg = IsoFormerConfig(d_model=32, n_heads=4, cross_heads=4, d_mol=32, d_row=16, n_adducts=len(adducts),
                          q_layers=1, ax_layers=1, ctx_k=2, comparative=True, p_max=12, s_max=2,
                          anchor_bb_log_rho=True, use_subformula_ann=True, frag_atom_bind=True, row_context=True,
                          use_carrier_product=carrier_product, **options)
    iso = IsoFormer(cfg).eval()
    with torch.no_grad():
        iso.readout_head[-1].weight.fill_(0.01)
        if list_head:
            net.readout.lists.h[-1].weight.fill_(0.025)
        if stage3 and not with_library:
            iso.ev_proj[-1].weight[0, :].fill_(0.3)
        if donor_readout:
            iso.library_donor.analog_out.weight[0].fill_(0.5)
            iso.library_donor.exact_out.weight[1].fill_(0.5)
            if joint:
                iso.library_topology.sites.weight[0, 0].fill_(0.5)
        elif with_library:
            iso.library.out.weight[0].fill_(0.1)
        if carrier_product:
            iso.carrier_product.cut.bias.fill_(0.1)
            iso.carrier_product.retention.bias.fill_(0.2)
            iso.carrier_product.out.weight[0].fill_(0.1)
    carrier = adduct_carrier_array(net)
    pre = precompute_peak_bag_cpu(buf, sh, p_max=cfg.p_max, s_max=cfg.s_max, compute_ann=True,
                                  adduct_carrier=carrier)
    ref_bb = extract_backbone(net, v, sh, 4, read=True, carrier_product=carrier_product, fragment_routes=joint,
                              omni_readout=True)
    bag, _ = build_peak_bag(v, ref_bb, sh, p_max=cfg.p_max, s_max=cfg.s_max, ctx_k=cfg.ctx_k,
                            compute_ann=cfg.use_subformula_ann, peak_dropout=0.0, pre=pre)
    meta = library = None
    if stage3:
        rows = pl.DataFrame({"qid": [1, 1], "ik14": ["a", "b"], "formula": ["C8", "C9"]})
        evidence = (pl.DataFrame({"qid": [1, 1], "ik14": ["b", "a"], "lib_sim_max": [None, 0.8]})
                    if not with_library else None)
        meta = batch_metadata(candidate_metadata(rows, evidence, cfg.n_ev_channels), sh, *rs.cells_of(0))
        # Native score-bags uses arbitrary formula vocab IDs and finite channel cells.
        values = torch.zeros((2, 3, 4))
        observed = torch.zeros_like(values, dtype=torch.bool)
        values[0, 0, 1] = 0.8
        observed[0, 0, 1] = True
        bag = bag._replace(cand_formula_id=torch.tensor([[18, 15, -1], [-1, -1, -1]]),
                           cand_ev=values if not with_library else None, cand_ev_valid=observed if not with_library else None)
    if with_library:
        peaks = bag.valid.shape[1]
        donors = 25 if wide_library else 1
        pair = torch.ones((2, cands, donors, PAIR_FEATURES))
        same_key = torch.zeros((2, cands, donors), dtype=torch.bool)
        if donor_readout:
            same_key[0, 0, 0] = True
            pair[0, 0, 0, 1:] = 0
        present = None
        if wide_library:
            present = torch.zeros((2, donors), dtype=torch.bool)
            present[0, [0, 24]] = True
            pair[0, 0, -1, 0] = 0.5
        library = LibraryEvidence(torch.ones((2, peaks, 1, PEAK_FEATURES)), bag.valid[..., None], bag.valid[..., None],
                                  torch.ones((2, donors, DONOR_FEATURES)), pair, same_key, present)
        if joint:
            live = bag.cand_valid[..., None]
            ion = torch.zeros((2, peaks, donors, 3))
            ion[0, :, -1, 0] = bag.valid[0] * 0.25
            library = library._replace(
                flash_entropy=present.float(), same_metric_key=same_key,
                mcs_slot=torch.where(live, donors - 1, -1), mcs_valid=live,
                mcs_core=torch.where(live[..., None], -torch.ones((2, cands, 1, 2), dtype=torch.int64), 0),
                mcs_modified=torch.zeros((2, cands, 1, 2), dtype=torch.int64),
                topology_ion=ion, exact_scan_score=torch.zeros((2, cands)),
                exact_scan_valid=torch.zeros((2, cands), dtype=torch.bool),
            )
        if donor_readout:
            donor = iso.library_donor(library, bag.valid, bag.cand_valid, bag.ctx_mask, bag.w)
            assert donor[0, 0, 1] != 0  # exact reference
            assert donor[0, 1, 0] != 0  # analog reference
            assert not donor[~bag.cand_valid].count_nonzero()
    ref = iso(ref_bb, bag, library_features=library)
    if joint:
        with torch.no_grad():
            iso.library_topology.sites.weight.zero_()
            neutral = iso(ref_bb, bag, library_features=library)
            iso.library_topology.sites.weight[0, 0].fill_(0.5)
        assert (ref.r_iso - neutral.r_iso).max() > 0
        torch.testing.assert_close(ref.z_absent, neutral.z_absent, atol=0, rtol=0)
    native_omni = QueryRead(net, sh, 4)(v)

    counts = [0, 0, 0]
    handles = []
    for i, module in enumerate((net.structure.encoder.mol, net.query, net.emission)):
        def called(_module, _args, _output, i=i):
            counts[i] += 1
        handles.append(module.register_forward_hook(called))
    try:
        actual = shared_backbone(net, v, sh, 4, torch.from_numpy(carrier), carrier_product=carrier_product,
                                 fragment_routes=joint)
        planned = precompute_peak_bag_cpu(buf, sh, p_max=cfg.p_max, s_max=cfg.s_max, compute_ann=True,
                                          adduct_carrier=carrier, precompute_cell_slots=True)
        iso_score = iso_head(iso, actual.backbone, v, sh, planned, meta,
                             active_rows=torch.tensor([0]), edge_limit=int(actual.backbone.table.n),
                             library_features=library)
        with monkeypatch.context() as patch:
            import casmi.omni.readout as readout

            patch.setattr(readout, "_READOUT_EDGE_TILE", 1)
            tiled_score = iso_head(iso, actual.backbone, v, sh, planned, meta,
                                   active_rows=torch.tensor([0]), edge_limit=int(actual.backbone.table.n),
                                   library_features=library)
        for tiled, dense in zip(tiled_score[:5], iso_score[:5], strict=True):
            torch.testing.assert_close(tiled, dense, atol=1e-6, rtol=1e-6)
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
        z = _iso_columns(iso_score)[-1]
        torch.testing.assert_close(z[0], ref.z_absent[0].expand_as(z[0]), atol=0, rtol=0)
        if with_library:
            assert not torch.equal(iso(ref_bb, bag).score, iso_score.score)
        else:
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


def test_serving_binds_fingerprint_arrays_to_nominated_graph_rows(tmp_path):
    from casmi.inverse.fingerprint import FP_DIM
    from casmi.isoformer.fp_sidecar import FORMAT

    sidecar, graph = tmp_path / "fp", tmp_path / "packed"
    sidecar.mkdir()
    graph.mkdir()
    header = graph / "packed.json"
    header.write_text('{"rows_id": "candidate-graph-rows"}')
    files = {
        "row_to_local.npy": np.array([-1, 0, 1], dtype=np.int32),
        "fp_off.npy": np.array([0, 2, 3], dtype=np.int64),
        "fp_idx.npy": np.array([11, 22, 71], dtype=np.uint16),
        "fp_val.npy": np.array([2, 3, 4], dtype=np.uint8),
    }
    for name, arr in files.items():
        np.save(sidecar / name, arr)
    manifest = sidecar / "manifest.json"
    receipt.write(manifest, {
        "format": FORMAT, "fp_dim": FP_DIM, "packed": receipt.file_digest(header),
        "outputs": {name: receipt.file_digest(sidecar / name) for name in files},
    })
    witness = receipt.file_digest(manifest)
    rows = np.array([2, 1], dtype=np.int64)
    fp, proof = _bound_fingerprints(sidecar, witness["sha256"], graph, 3, rows)
    assert proof == witness
    assert [arr.tolist() for arr in fp.gather(rows)] == [[71, 11, 22], [4, 2, 3], [0, 1, 3]]
    with pytest.raises(ValueError, match="lacks one or more nominated molecules"):
        _bound_fingerprints(sidecar, witness["sha256"], graph, 3, np.array([0], dtype=np.int64))
    with pytest.raises(ValueError, match="trusted SHA-256"):
        _bound_fingerprints(sidecar, "wrong", graph, 3, rows)
    np.save(sidecar / "fp_val.npy", np.zeros_like(files["fp_val.npy"]))
    with pytest.raises(ValueError, match="array does not match"):
        _bound_fingerprints(sidecar, witness["sha256"], graph, 3, rows)
    header.write_text('{"rows_id": "other-graph-rows"}')
    with pytest.raises(ValueError, match="trusted counted graph pack"):
        _bound_fingerprints(sidecar, witness["sha256"], graph, 3, rows)
    np.save(sidecar / "fp_off.npy", np.array([0, 2, 11], dtype=np.int64))
    receipt.write(manifest, {
        "format": FORMAT, "fp_dim": FP_DIM, "packed": receipt.file_digest(header),
        "outputs": {name: receipt.file_digest(sidecar / name) for name in files},
    })
    with pytest.raises(ValueError, match="malformed CSR"):
        _bound_fingerprints(sidecar, receipt.file_digest(manifest)["sha256"], graph, 3, rows)


def test_bound_fingerprint_producer_publishes_one_graph_in_order(tmp_path, monkeypatch):
    from casmi.isoformer import fp_sidecar

    graph = tmp_path / "packed"
    graph.mkdir()
    header = graph / "packed.json"
    receipt.write(header, {"rows_id": "first", "molecules": 3})
    out = tmp_path / "fingerprints"
    arrays = (np.array([11, 22, 71], dtype=np.uint16), np.array([2, 3, 4], dtype=np.uint8),
              np.array([0, 2, 3], dtype=np.int64))
    fake = SimpleNamespace(
        root=tmp_path,
        found=lambda _: pl.DataFrame({"smiles": ["first", "second"], "row": [0, 1]}),
        rows=lambda smiles, workers: (smiles == "second").to_numpy().astype(np.int64),
        arrays=lambda: arrays,
    )
    monkeypatch.setattr(fp_sidecar, "fp_cache", lambda: fake)
    rows = np.array([2, 1, 1], dtype=np.int64)
    manifest = fp_sidecar.build_fp_sidecar(out, 3, rows, ["second", "first", "first"],
                                          packed_header=header, compute_missing=True)
    assert manifest["packed"] == receipt.file_digest(header)
    assert manifest["n_requested"] == 2
    trusted = receipt.file_digest(out / "manifest.json")["sha256"]
    fp, _ = _bound_fingerprints(out, trusted, graph, 3, rows)
    assert [values.tolist() for values in fp.gather(rows)] == [[71, 11, 22, 11, 22], [4, 2, 3, 2, 3], [0, 1, 3, 5]]

    other = tmp_path / "rejected"
    with pytest.raises(ValueError, match="one exact drawing"):
        fp_sidecar.build_fp_sidecar(other, 3, rows, ["second", "first", "second"], packed_header=header)
    with pytest.raises(ValueError, match="matching molecule count"):
        fp_sidecar.build_fp_sidecar(other, 4, rows, ["second", "first", "first"], packed_header=header)

    found = fake.found

    def changed(smiles):
        receipt.write(header, {"rows_id": "other", "molecules": 3})
        return found(smiles)

    fake.found = changed
    with pytest.raises(ValueError, match="row identity changed"):
        fp_sidecar.build_fp_sidecar(other, 3, rows, ["second", "first", "first"], packed_header=header)
    assert not other.exists()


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


def test_wide_slate_preserves_one_mixed_formula_comparative_unit():
    width = 512
    t = pl.DataFrame({
        "qid": [5] * width,
        "ik14": [str(i) for i in range(width)],
        "row": np.arange(width),
        "formula": [f"C{5 + i % 5}" for i in range(width)],
        "ok": [True] * width,
    })
    q = pl.DataFrame({"qid": [5], "spectra": [[10, 9]]})
    order = t.select("qid", "ik14").reverse()
    with pytest.raises(ValueError, match="exceeds 128 candidates"):
        select_slate(t, q, order, False)
    with pytest.raises(ValueError, match="exceeds 511 candidates"):
        select_slate(t, q, order, False, max_candidates=511)
    with pytest.raises(ValueError, match="max_candidates"):
        select_slate(t, q, order, False, max_candidates=513)

    rows, cells, cands = select_slate(t, q, order, False, max_candidates=width)
    assert cands == width and rows.select("qid", "ik14").equals(order)
    assert cells.spec.tolist() == [9, 10]
    assert cells.query.tolist() == [0] * width
    assert cells.row.tolist() == list(reversed(range(width)))


@pytest.mark.parametrize("dtype,autocast", [
    (torch.float32, False), (torch.float16, False), (torch.float32, True),
])
def test_wide_candidate_attention_matches_dense_full_list(dtype, autocast):
    g = torch.Generator().manual_seed(6)
    block = CandComparativeBlock(16, 2, context_size=32).eval().to(dtype=dtype)
    with torch.no_grad(), torch.autocast("cpu", torch.float16, enabled=autocast):
        block.out.weight.copy_(torch.rand(block.out.weight.shape, generator=g) * 0.3)
        x = torch.randn(3, 512, 3, 16, generator=g).to(dtype)
        bias = torch.randn(3, 2, 512, 512, generator=g).to(dtype) * 3
        valid = torch.rand(3, 512, generator=g) > 0.1
        context = torch.zeros_like(valid)
        context[0, 40:72] = True
        context[1, 315:319] = True
        compact = block(x, valid, context, bias)
        block.context_size = None
        dense = block(x, valid, context, bias)
    torch.testing.assert_close(compact, dense, atol=0.002, rtol=0.0005)


def test_wide_peak_attention_broadcasts_identical_scan_bias(monkeypatch):
    width = 512
    q = torch.randn(width, 2, 16, 8)
    k, v = torch.randn_like(q), torch.randn_like(q)
    valid = torch.arange(16)[None, :] < 13
    scan_idx = torch.arange(16)[None, :] // 8
    scan_bias = torch.randn(1, 2, 2, 2)
    dense = _peak_attention_with_scan_bias(q, k, v, valid.expand(width, -1), scan_idx.expand(width, -1),
                                           scan_bias.expand(width, -1, -1, -1))
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def check_shared_mask(q, k, v, *, attn_mask):
        assert attn_mask.shape == (width, 2, 16, 16) and attn_mask.stride(0) == 0
        return sdpa(q, k, v, attn_mask=attn_mask)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", check_shared_mask)
    wide = _peak_attention_with_scan_bias(q, k, v, valid, scan_idx, scan_bias, repeat_k=width)
    torch.testing.assert_close(wide, dense, atol=0, rtol=0)


def test_library_bags_bind_complete_candidate_and_scan_views(tmp_path):
    table = pl.DataFrame({"qid": [50, 50, 20], "ik14": ["a", "b", "a"], "row": [1, 2, 3],
                          "formula": ["C8", "C9", "C8"], "ok": [True, True, True]})
    queries = pl.DataFrame({"qid": [20, 50], "spectra": [[2], [10, 9]]})
    signed = table.with_columns(bag_id=pl.Series([7, 7, 11]))
    signed.reverse().write_parquet(tmp_path / "lists_s3.parquet")
    bags = pl.DataFrame({"bag_id": [7, 11], "spectra": [[9, 10], [2]]})
    bags.write_parquet(tmp_path / "bags.parquet")
    selected = table[[1, 2, 0]].select("qid", "ik14")
    rows, cells, _ = select_slate(table, queries, selected, False)
    assert library_query_map(tmp_path, rows, queries, cells).tolist() == [11, 7]
    with pytest.raises(ValueError, match="complete signed candidate roster"):
        library_query_map(tmp_path, rows[1:], queries, cells)
    with pytest.raises(ValueError, match="signed native candidate order"):
        library_query_map(tmp_path, rows.reverse(), queries, cells)
    pl.concat([signed.reverse(), signed.filter(qid=50).with_columns(bag_id=pl.lit(17, dtype=pl.Int64))]).write_parquet(
        tmp_path / "lists_s3.parquet")
    with pytest.raises(ValueError, match="complete signed candidate roster"):
        library_query_map(tmp_path, rows, queries, cells)
    assert library_query_map(tmp_path, rows, queries, cells, bag_ids=[7, 11]).tolist() == [11, 7]
    with pytest.raises(ValueError, match="one distinct signed bag"):
        library_query_map(tmp_path, rows, queries, cells, bag_ids=[7, 7])
    signed.with_columns(qid=pl.lit(50)).write_parquet(tmp_path / "lists_s3.parquet")
    native = signed.with_columns(qid=pl.col("bag_id"))
    native_queries = bags.rename({"bag_id": "qid"})
    native_rows, native_cells, _ = select_slate(native, native_queries, None, False)
    assert library_query_map(tmp_path, native_rows, native_queries, native_cells, "bag_id").tolist() == [11, 7]
    signed.reverse().write_parquet(tmp_path / "lists_s3.parquet")
    bags.with_columns(spectra=pl.Series([[9, 12], [2]])).write_parquet(tmp_path / "bags.parquet")
    with pytest.raises(ValueError, match="acquisitions differ"):
        library_query_map(tmp_path, rows, queries, cells)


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


def test_bag_absent_probabilities_keep_native_routing_precision_and_missing_rows():
    score = np.array([2.5, np.nan, 3.2, 1000., -6.0, -1000., 1.0], dtype=np.float32)
    bag = np.array([27, 13, 27, 30, 27, 31, 27])
    logits = {27: 4.5, 13: -12., 30: 0., 31: 0.}
    expected = np.zeros(len(score), dtype=np.float64)
    for bid, logit in logits.items():
        mask = bag == bid
        valid = score[mask].astype(np.float64)
        valid = valid[np.isfinite(valid)]
        if valid.size:
            maximum = float(valid.max())
            lse = maximum + float(np.log(np.exp(valid - maximum).sum()))
            expected[mask] = 1. / (1. + np.exp(-np.clip(logit - lse, -40., 40.)))
        else:
            expected[mask] = 1.
    z, p = bag_absent_probabilities(score, bag, logits)
    np.testing.assert_array_equal(z, [logits[bid] for bid in bag])
    np.testing.assert_array_equal(p.view(np.uint64), expected.view(np.uint64))
    np.testing.assert_array_equal(bag_absent_probabilities(score.astype(np.float64), bag, logits)[1], p)
    assert all(np.isnan(column).all() for column in bag_absent_probabilities(score, bag, {}))


@pytest.fixture
def parity_runner():
    runner = Path(__file__).resolve().parents[1] / "scripts/kaggle/isoformer_fp16_parity.py"
    spec = importlib.util.spec_from_file_location("isoformer_fp16_parity", runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_kaggle_parity_receipt_checks_fp32_bits_and_both_routing_channels(parity_runner):
    compare = parity_runner.compare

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
    with pytest.raises(ValueError, match="both routing channels"):
        compare(scores.drop("z_absent", "p_absent"), scores)
    no_routing = scores.drop("z_absent", "p_absent")
    placeholders = no_routing.with_columns(z_absent=pl.lit(float("nan")), p_absent=pl.lit(float("nan")))
    assert list(compare(no_routing, placeholders)["bit_mismatches"].values()) == [0] * 4


@pytest.mark.parametrize("query_key", ["qid", "bag_id"])
def test_kaggle_parity_preserves_signed_stage3_input_and_backbone(tmp_path, monkeypatch, parity_runner, query_key):
    runner = parity_runner
    sidecar, inputs = tmp_path / "sidecar", tmp_path / "signed"
    sidecar.mkdir()
    inputs.mkdir()
    (sidecar / "manifest.json").write_text("{}")
    sidecar_sha = receipt.file_digest(sidecar / "manifest.json")["sha256"]
    ckpt, backbone = tmp_path / "iso.pt", tmp_path / "v2.pt"
    ckpt.write_bytes(b"frozen iso")
    backbone.write_bytes(b"frozen omni")
    backbone_sha = receipt.file_digest(backbone)["sha256"]
    (tmp_path / "omni.json").write_text(json.dumps({"ckpt": "kin2.pt", "isoformer": {
        "checkpoint": ckpt.name, "checkpoint_sha256": checkpoint_digest(ckpt)["sha256"],
        "backbone": backbone.name, "backbone_sha256": backbone_sha, "requires_library": True,
    }}))
    (tmp_path / "count.json").write_text('{"widest": 7}')
    lists = pl.DataFrame({"qid": [55, 55, 55], "bag_id": [1, 2, 2], "rank": [0, 1, 0],
                         "ik14": ["c", "b", "a"], "ok": [True, True, True]})
    lists.write_parquet(inputs / "lists_s3.parquet")
    pl.DataFrame({"bag_id": [1, 2], "spectra": [[7], [7]]}).write_parquet(inputs / "bags.parquet")
    with pytest.raises(ValueError, match="manifest SHA-256"):
        runner.qualify(tmp_path, inputs, tmp_path, tmp_path / "out", 1, 4)
    with pytest.raises(ValueError, match="differs from the qualification binding"):
        runner.qualify(tmp_path, inputs, tmp_path, tmp_path / "out", 1, 4, sidecar, "0" * 64)

    monkeypatch.setattr(runner, "configure_fp16", lambda: None)
    monkeypatch.setattr(runner.torch, "cuda", SimpleNamespace(
        set_per_process_memory_fraction=lambda *_: None,
        get_device_properties=lambda _: SimpleNamespace(total_memory=8 * 2**30),
        empty_cache=lambda: None, reset_peak_memory_stats=lambda: None, max_memory_reserved=lambda: 0,
    ))
    monkeypatch.setattr(runner, "model", SimpleNamespace(IsoFormer=SimpleNamespace()))
    shared_keys = lists.filter(bag_id=2).sort("rank").select(pl.col(query_key).alias("qid"), "ik14")
    score_values = {name: pl.lit(0.25) for name in runner.serve.SCORE_NAMES + runner.serve.ABSENT_NAMES}

    def read_shared(path, table, out, *, slate, **kwargs):
        assert path == ckpt and table == tmp_path
        assert kwargs == dict(backbone=backbone, backbone_sha=backbone_sha, max_units=1, compile_iso=False,
                              library_sidecar=sidecar, library_inputs=inputs, library_sha=sidecar_sha,
                              library_query_key=query_key, library_bag_ids=[2])
        assert pl.read_parquet(slate).equals(shared_keys)
        shared_keys.with_columns(**score_values).write_parquet(out)
        return {"max_candidates": 2}

    def read_native(path, bags, tables, out, **kwargs):
        assert path == ckpt and bags == inputs and tables == {"default": tmp_path}
        assert kwargs == dict(cands=2, max_units=1, hits=7, backbone_ckpt=backbone,
                              backbone_sha256=backbone_sha, library_map={"default": sidecar}, bag_ids=[2])
        lists.filter(bag_id=2).with_columns(**score_values).write_parquet(out)

    monkeypatch.setattr(runner.serve, "score_packed", read_shared)
    monkeypatch.setattr(runner, "native", SimpleNamespace(score_bags=read_native))
    report = runner.qualify(tmp_path, inputs, tmp_path, tmp_path / "out", 1, 4, sidecar, sidecar_sha, query_key)
    assert report["inputs"]["library"]["sha256"] == sidecar_sha
    assert report["rank_mismatch_queries"] == 0
    assert list(report["bit_mismatches"].values()) == [0] * 6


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
