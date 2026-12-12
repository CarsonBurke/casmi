"""Unit tests for SpecWorld end-to-end integration (`data.py` + `model.py` + all 4 module contracts)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.chem import formula_vector, parse_formula
from casmi.e2s.kpack import PackedStore, pack_store
from casmi.molstore import N_ATOM_FEAT, MolStore, mol_cache
from casmi.specworld import (
    AnalogIndex,
    EditProposal,
    GeneratorInputs,
    GraftSpecWorldGenerator,
    MolBatch,
    NoOpEditor,
    PadCaps,
    SpecAnalogBatch,
    SpecWorld,
    SpecWorldConfig,
    SpecWorldMolCollator,
    check_unsealed,
    merge_mol_batches,
    pack_smiles_to_molbatch,
    specworld_joint_loss,
)
from casmi.specworld.editor import pack_actions
from casmi.specworld.editor_graph import build_editor_actions, pack_proposal
from casmi.specworld.physics import N_ELEMENTS, PhysicsChemistry


def _tiny_cfg() -> SpecWorldConfig:
    return SpecWorldConfig(
        d_model=32,
        n_heads=4,
        mol_layers=1,
        spec_layers=1,
        judge_layers=1,
        k_slots=4,
        d_slot=16,
        max_analogs=2,
        top_k_db=6,
        top_k_gen=2,
        top_k_diff=4,
        wl_radii=3,
        dropout=0.0,
    )


def _synthetic_inputs(cfg: SpecWorldConfig, b: int = 2, k: int = 6, a: int = 8, f: int = 6, p: int = 12):
    g = torch.Generator().manual_seed(42)
    atom_feat = torch.randn((b, k, a, N_ATOM_FEAT), generator=g)
    atom_mask = torch.ones((b, k, a), dtype=torch.bool)
    atom_mask[:, :, -1] = False
    bond_type = torch.randint(0, 5, (b, k, a, a), generator=g)
    bond_type = torch.triu(bond_type, 1)
    bond_type = bond_type + bond_type.transpose(-1, -2)
    wl_hash = torch.randint(1, 50, (b, k, a, cfg.wl_radii), generator=g)
    cand_valid = torch.ones((b, k), dtype=torch.bool)
    cand_valid[1, -1] = False
    formula_id = torch.where(cand_valid, 0, -1)
    frag_mask = torch.randint(0, 2, (b, k, f, a), generator=g).bool() & atom_mask[:, :, None, :]
    frag_mask[:, :, :, 0] = True
    frag_mass = torch.linspace(60.0, 220.0, f, dtype=torch.float64).view(1, 1, f).expand(b, k, f).clone()
    frag_valid = cand_valid[:, :, None].expand(b, k, f).clone()
    source_feat = torch.zeros((b, k, 3), dtype=torch.float32)
    source_feat[cand_valid, 0] = 1.0
    mol = MolBatch(atom_feat, atom_mask, bond_type, wl_hash, cand_valid, formula_id, frag_mask, frag_mass, frag_valid, source_feat)

    peak_mz = torch.linspace(61.007276, 221.007276, p, dtype=torch.float64).view(1, p).expand(b, p).clone()
    peak_int = torch.full((b, p), 1.0 / p, dtype=torch.float32)
    peak_scan_id = torch.zeros((b, p), dtype=torch.long)
    peak_valid = torch.ones((b, p), dtype=torch.bool)
    scan_adduct = torch.zeros((b, 1), dtype=torch.long)
    scan_ce = torch.tensor([[[20.0, 40.0, float("nan")]]]).expand(b, 1, 3).clone()
    scan_pmz = torch.full((b, 1), 250.15, dtype=torch.float64)
    scan_polarity = torch.ones((b, 1), dtype=torch.long)
    an_mz = torch.linspace(61.0, 200.0, 6, dtype=torch.float32).view(1, 1, 6).expand(b, 2, 6).clone()
    an_int = torch.full((b, 2, 6), 1.0 / 6, dtype=torch.float32)
    an_pmz = torch.full((b, 2), 236.13, dtype=torch.float32)
    an_valid = torch.ones((b, 2), dtype=torch.bool)
    spec = SpecAnalogBatch(
        peak_mz, peak_int, peak_scan_id, peak_valid, scan_adduct, scan_ce, scan_pmz, scan_polarity,
        an_mz, an_int, an_pmz, an_valid,
    )

    frag_counts = torch.zeros((b, k, f, N_ELEMENTS), dtype=torch.int16)
    frag_counts[..., 0] = 6  # C
    frag_counts[..., 1] = 10  # H
    scan_delta = torch.zeros((b, 1, N_ELEMENTS), dtype=torch.int16)
    scan_delta[..., 1] = 1  # +H
    scan_charge = torch.ones((b, 1), dtype=torch.long)
    chem = PhysicsChemistry(frag_counts, peak_scan_id, scan_charge, scan_pmz, scan_delta)
    return mol, spec, chem


def test_specworld_e2e_forward_and_contracts() -> None:
    cfg = _tiny_cfg()
    model = SpecWorld(cfg, n_adducts=16, physics_width=16, use_judge_confidence=True)
    mol, spec, chem = _synthetic_inputs(cfg, b=2, k=8)
    out = model(mol, spec, chem, db_budget=6)

    out.spec_state.validate(cfg)
    out.mol_state.validate(cfg)
    b, k, a = out.mol_state.atom_mask.shape
    p = out.spec_state.peak_valid.shape[1]
    assert k == 6  # retrieved down to db_budget=6
    out.physics.validate(b, k, p, a)
    out.judge.validate(b, k, min(k, cfg.top_k_diff))
    assert model.fidelity_head is None
    assert out.judge.pred_exact_match is not None
    assert ((out.judge.pred_exact_match >= 0.0) & (out.judge.pred_exact_match <= 1.0)).all()
    assert out.edits is None


@pytest.mark.parametrize("with_wrong_spectrum", [True, False])
def test_specworld_joint_loss_gradients_and_source_isolation(with_wrong_spectrum: bool) -> None:
    cfg = _tiny_cfg()
    model = SpecWorld(cfg, n_adducts=16, physics_width=16, use_judge_confidence=True)
    mol, spec, chem = _synthetic_inputs(cfg, b=2, k=6)
    w_spec = SpecAnalogBatch(
        spec.peak_mz + 7.5, spec.peak_intensity, spec.peak_scan_id, spec.peak_valid,
        spec.scan_adduct, spec.scan_ce, spec.scan_pmz, spec.scan_polarity,
    )
    correct = torch.zeros((2, 6), dtype=torch.bool)
    correct[:, 0] = True
    from_db = mol.cand_valid.clone()
    truth_idx = torch.zeros(2, dtype=torch.long)

    wrong = dict(wrong_spec=w_spec, wrong_chemistry=chem, wrong_valid=mol.cand_valid) if with_wrong_spectrum else {}
    losses = specworld_joint_loss(
        model, mol, spec, chem, correct, from_db, truth_idx, **wrong,
        apply_truth_deletion=True,
        generator=torch.Generator().manual_seed(7),
    )
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()

    # Every core trunk/physics/judge/confidence branch must receive finite gradients
    for name, mod in (
        ("mol_trunk", model.mol_trunk),
        ("spec_trunk", model.spec_trunk),
        ("physics", model.physics),
        ("judge_confidence", model.judge.confidence),
    ):
        assert mod is not None
        grads = [p.grad for p in mod.parameters() if p.requires_grad and p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads), f"missing/non-finite grad in {name}"
    # Strictly separated 3-param source prior MUST NOT receive gradients during spectrum training!
    assert model.judge.source.weight.grad is None


def test_specworld_conditional_editor_merges_db_and_gen() -> None:
    cfg = replace(_tiny_cfg(), top_k_gen=16)
    editor = GraftSpecWorldGenerator(cfg)
    model = SpecWorld(cfg, n_adducts=16, physics_width=16, editor=editor)
    mol, spec, chem = _synthetic_inputs(cfg, b=2, k=4)
    seed = EditProposal([["CCCO"], ["CCCO"]], torch.zeros(2, 1, dtype=torch.long),
                        torch.zeros(2, 1), torch.ones(2, 1, dtype=torch.bool))
    formulas = [["C3H8O"], ["C3H8O"]]
    seed_batch, fragments = pack_proposal(seed, formulas, fragments=True)
    rows = build_editor_actions(seed.smiles, formulas, seed_batch=seed_batch)
    counts = torch.tensor(formula_vector(parse_formula("C3H8O"))).view(1, 1, -1).expand(2, -1, -1)
    conditions = GeneratorInputs(
        seed_batch, replace(chem, frag_counts=fragments), formulas, counts,
        pack_actions(rows, counts), [set(), set()], [["C4H10O", "C3H8O", "C3H8O", "C3H8O"]] * 2,
    )
    out = model(mol, spec, chem, generator_inputs=conditions, editor_trigger=0.0)
    assert out.edits is not None and out.edits.valid.any(dim=1).all()
    assert out.mol_state.cand_valid.shape == (2, 20)
    assert out.judge.spec_logits.shape == (2, 20)
    assert out.mol_state.formula_id[:, 0].eq(1).all()
    assert out.mol_state.formula_id[:, 4:][out.edits.valid].eq(0).all()
    out.judge.validate(2, 20, cfg.top_k_diff)
    assert not out.edits.log_probs.requires_grad
    out.judge.spec_logits[:, 4:][out.edits.valid].mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.judge.parameters())
    assert all(p.grad is None for p in editor.parameters())


def test_mol_collator_pack_and_merge_roundtrip(tmp_path: Path) -> None:
    smiles = ["CCO", "c1ccccc1", "CCCO"]
    cache = mol_cache()
    mrows = cache.rows(pl.Series(smiles, dtype=pl.String), workers=1)
    store = MolStore(cache)
    packed_dir = tmp_path / "packed"
    pack_store([(store, int(r)) for r in mrows.tolist()], packed_dir, threads=1)

    collator = SpecWorldMolCollator(PackedStore(packed_dir), wl_radii=3)
    mol_db, cnt_db = collator.collate(
        rows=np.array([[0, 1]], dtype=np.int64),
        formula_id=np.array([[0, 1]], dtype=np.int64),
        cand_valid=np.array([[True, True]], dtype=bool),
        source_feat=np.array([[[1.0, 0.0, 1.0], [1.0, 1.0, 0.5]]], dtype=np.float32),
        caps=PadCaps(wl_radii=3),
    )
    mol_db.validate()
    assert (mol_db.wl_hash[mol_db.atom_mask] != 0).any()
    assert mol_db.frag_valid is not None and mol_db.frag_valid.any()

    mol_gen, cnt_gen = pack_smiles_to_molbatch([["CCCO"]], np.array([[0]], dtype=np.int64), wl_radii=3, workers=1)
    merged, merged_cnt = merge_mol_batches(mol_db, mol_gen, cnt_db, cnt_gen)
    merged.validate()
    assert merged.cand_valid.shape == (1, 3)
    assert merged.source_feat is not None and torch.all(merged.source_feat[0, 2] == 0.0)
    assert merged_cnt is not None and merged_cnt.shape[:2] == (1, 3)


def test_analog_index_leave_self_out_and_h2_seal() -> None:
    donors = pl.DataFrame({
        "bag_id": [1, 1, 1, 2, 2],
        "lib_row": [10, 20, 30, 20, 40],
        "key": ["SELFKEYAAAAAAA", "CLOSEKEYBBBBBB", "FARKEYCCCCCCCC", "CLOSEKEYBBBBBB", "BESTKEYDDDDDDD"],
        "sim": [0.99, 0.85, 0.62, 0.80, 0.92],
    })
    idx = AnalogIndex(donors, None, id_col="bag_id", max_analogs=4)  # type: ignore[arg-type]
    # Leave-self-out excludes SELFKEYAAAAAAA
    hits = idx.select(1, exclude_key="SELFKEYAAAAAAA")
    assert [r for r, _ in hits] == [20, 30]
    # Multi-scan merge deduplicates lib_row=20 (keeping max sim 0.85) and ranks 40 > 20 > 30
    multi = idx.select_any([1, 2], exclude_key="SELFKEYAAAAAAA")
    assert [r for r, _ in multi] == [40, 20, 30]
    assert multi[1][1] == pytest.approx(0.85)
    # Radius dropout at max_sim=0.80 drops 0.85 and keeps 0.62
    hits_r = idx.select(1, exclude_key="SELFKEYAAAAAAA", max_sim=0.80)
    assert [r for r, _ in hits_r] == [30]
    # Drop all returns empty
    assert idx.select(1, drop_all=True) == []
    # Sealed H2 path is strictly rejected
    with pytest.raises(ValueError, match="sealed H2"):
        check_unsealed(Path("data/splits/h2_frozen_20261127/queries.parquet"))


def test_resolve_donor_reference_store(tmp_path: Path) -> None:
    import json
    from casmi.specworld import resolve_donor_reference_store

    ref_dir = tmp_path / "lib_store"
    ref_dir.mkdir()
    d_dir = tmp_path / "donors"
    d_dir.mkdir()
    dp = d_dir / "donors.parquet"
    dp.write_bytes(b"")
    (d_dir / "input.json").write_text(json.dumps({"stores": {"reference_store": {"path": str(ref_dir)}}}))
    assert resolve_donor_reference_store(dp) == ref_dir.resolve()


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from scripts.specworld.eval_replace import load_specworld
    from scripts.specworld.train_joint import _save_ckpt

    cfg = _tiny_cfg()
    model = SpecWorld(cfg, n_adducts=16, physics_width=16)
    fake_ds = SimpleNamespace(
        mol_collator=SimpleNamespace(atom_dim=N_ATOM_FEAT),
        n_adducts=16,
        spec_collator=SimpleNamespace(adduct_vocab={"[M+H]+": 0}),
    )
    ckpt_path = tmp_path / "ema_fixed.pt"
    _save_ckpt(ckpt_path, model, None, cfg, fake_ds, step=123, header={"fit_binding": {"v": 1}})  # type: ignore[arg-type]
    loaded, state = load_specworld(ckpt_path, torch.device("cpu"))
    assert state["step"] == 123
    assert state["adduct_vocab"] == {"[M+H]+": 0}
    for k, v in model.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k]), f"mismatch on {k}"


def test_score_bag_chunked_bit_exact_and_swap_anti_prior() -> None:
    cfg = _tiny_cfg()
    model = SpecWorld(cfg, n_adducts=16, physics_width=16, use_fidelity_head=False).eval()
    mol, spec, chem = _synthetic_inputs(cfg, b=2, k=6, f=8)
    with torch.no_grad():
        ss = model.encode_spectrum(spec)
        ms = model.encode_molecules(mol)
        _, ph_ref, j_ref = model.score_bag(mol, ss, chem, mol_state=ms, use_source_prior=False)
        _, ph_ch, j_ch, ret_ch = model.score_bag_chunked(mol, ss, chem, max_frag_cells=32, use_source_prior=False)
    torch.testing.assert_close(ph_ch.ll_total, ph_ref.ll_total, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(j_ch.spec_logits, j_ref.spec_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(j_ch.p_absent, j_ref.p_absent, atol=1e-5, rtol=1e-5)
    assert ret_ch.shape == (2, 6)

    # Verify SwapGuard uniform-KL penalty in complex_judge_loss directly penalizes non-uniform wrong-spec logits
    from casmi.specworld.judge import complex_judge_loss

    model.train()
    w_spec = SpecAnalogBatch(
        spec.peak_mz + 7.5, spec.peak_intensity, spec.peak_scan_id, spec.peak_valid,
        spec.scan_adduct, spec.scan_ce, spec.scan_pmz, spec.scan_polarity,
    )
    ss_r = model.encode_spectrum(spec)
    ss_w = model.encode_spectrum(w_spec)
    ms_t = model.encode_molecules(mol)
    ph_r = model.physics(ms_t, ss_r, mol.frag_mass, mol.frag_mask, mol.frag_valid, chemistry=chem)
    ph_w = model.physics(ms_t, ss_w, mol.frag_mass, mol.frag_mask, mol.frag_valid, chemistry=chem)
    j_r = model.judge(ms_t, ss_r, ph_r)
    j_w = model.judge(ms_t, ss_w, ph_w)
    from dataclasses import replace as _dc_replace

    j_w_skewed = _dc_replace(
        j_w,
        spec_logits=torch.where(
            mol.cand_valid,
            torch.linspace(-1.0, 2.0, 6).unsqueeze(0).expand(2, 6),
            torch.tensor(-torch.inf),
        ),
    )
    correct = torch.zeros((2, 6), dtype=torch.bool)
    correct[:, 0] = True
    l_no_swap = complex_judge_loss(j_r, correct, perm=j_w_skewed, pair_weight=1.0, swap_weight=0.0)
    l_with_swap = complex_judge_loss(j_r, correct, perm=j_w_skewed, pair_weight=1.0, swap_weight=1.0)
    assert float(l_with_swap.item()) > float(l_no_swap.item())


def test_default_specworld_param_budget() -> None:
    cfg = SpecWorldConfig()
    model = SpecWorld(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    # Modules 1+2+3+fidelity should sit cleanly below 25M leaving headroom for Module 4 editor
    assert 5_000_000 <= n_params <= 20_000_000, f"unexpected SpecWorld param count: {n_params:,}"
    assert isinstance(model.editor, NoOpEditor)


def test_joint_save_checkpoint_round_trip(tmp_path):
    from types import SimpleNamespace

    from scripts.specworld.train_joint import FORMAT, _save_ckpt

    cfg = _tiny_cfg()
    model = SimpleNamespace(
        physics=SimpleNamespace(width=8), state_dict=lambda: {"weight": torch.tensor([3.])},
    )
    dataset = SimpleNamespace(
        mol_collator=SimpleNamespace(atom_dim=N_ATOM_FEAT),
        spec_collator=SimpleNamespace(adduct_vocab={"[M+H]+": 0}),
        n_adducts=1,
    )
    path = tmp_path / "step.pt"
    _save_ckpt(path, model, None, cfg, dataset, 25, {"fit_binding": {"fixture": "signed"}})
    state = torch.load(path, weights_only=True)
    assert state["format"] == FORMAT and state["step"] == 25
    assert state["fit_binding"] == {"fixture": "signed"}
    torch.testing.assert_close(state["model"]["weight"], torch.tensor([3.]))


def test_joint_reuses_shared_fragment_encoding_and_external_truth_draw():
    from casmi.specworld.fragment_geometry import CUT_EDGE_WIDTH, MAX_K, PARENT_WIDTH

    cfg = _tiny_cfg()
    model = SpecWorld(cfg, n_adducts=16, physics_width=16, use_judge_confidence=True)
    mol, spec, chem = _synthetic_inputs(cfg)
    geometry = mol.frag_valid.shape
    cuts = torch.ones(geometry, dtype=torch.int8)
    edges = torch.full((*geometry, MAX_K, CUT_EDGE_WIDTH), -1, dtype=torch.int16)
    edges[..., 0, :] = torch.tensor([0, 1, 1, 0, 0], dtype=torch.int16)
    parent = torch.full((*geometry, PARENT_WIDTH), -1, dtype=torch.int16)
    parent[..., 1:, 0] = 0
    mol = replace(mol, frag_cuts=cuts, frag_formula=torch.zeros_like(cuts, dtype=torch.int32),
                  frag_cut_edges=edges, frag_parent=parent, frag_complement=torch.full_like(cuts, -1, dtype=torch.int16))
    wrong = replace(spec, peak_mz=spec.peak_mz + 7.5)
    correct = torch.zeros_like(mol.cand_valid)
    correct[:, 0] = True
    truth = torch.zeros(len(correct), dtype=torch.long)
    inputs = (model, mol, spec, chem, correct, mol.cand_valid, truth)
    options = dict(wrong_spec=wrong, wrong_valid=mol.cand_valid)
    mask = torch.rand((len(correct), 1), generator=torch.Generator().manual_seed(7)) < .30
    with torch.autocast("cpu", dtype=torch.bfloat16):
        independent = specworld_joint_loss(*inputs, **options,
                                           wrong_chemistry=replace(chem, frag_counts=chem.frag_counts.clone()),
                                           generator=torch.Generator().manual_seed(7))
        shared = specworld_joint_loss(*inputs, **options, wrong_chemistry=chem, delete_db_truth=mask)
    for name in independent:
        torch.testing.assert_close(shared[name], independent[name])
    parameters = tuple(model.parameters())
    expected = torch.autograd.grad(independent["loss"], parameters, allow_unused=True)
    actual = torch.autograd.grad(shared["loss"], parameters, allow_unused=True)
    for grad, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(grad, reference, rtol=.02, atol=.002)


def test_joint_epoch_keeps_final_short_window():
    from casmi.specworld.data import SpecWorldV4Dataset

    data = object.__new__(SpecWorldV4Dataset)
    data.seed = 7
    data.train_indices = np.arange(5)
    data.scan_counts = np.ones(5, dtype=np.int64)
    data.scan_starts = data.scans = np.arange(5)
    data.owner_frag_cost = np.ones(5)
    data._make_bounded_batches = lambda indices, *args, **kwargs: iter((indices,))

    batches = list(data.batches(2, 1, 3, bucket_window=2, max_frag_cells=0))
    np.testing.assert_array_equal(np.sort(np.concatenate(batches)), data.train_indices)


def test_tight_fragment_buckets_use_largest_prefix_and_preserve_tail():
    from casmi.specworld.data import _fragment_buckets

    widths = np.array([128, 64, 256, 64, 2048, 64, 64, 128])
    batches = list(_fragment_buckets(np.arange(len(widths)), widths, 4, 16, 4096))
    assert [b.tolist() for b in batches] == [[1, 3, 5, 6], [0, 7], [2], [4]]
    np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(len(widths)))
