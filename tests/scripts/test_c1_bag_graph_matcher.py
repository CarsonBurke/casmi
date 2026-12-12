"""Unit tests for C1BagGraphMatcher (C1PeakFormer v4) and live exact_eligible C1 confirmation gate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.chem import PROTON
from casmi.isoformer.c1_bag_graph import (
    C1BagGraphConfig,
    C1BagGraphMatcher,
    build_cand_bag_composites_and_verif_kernel,
    build_mol_graph_frag_table,
    compute_empirical_peak_idf,
    extract_scans_v4,
    score_candidate_pairs_bag_graph,
    select_stratified_scans,
)
from casmi.isoformer.c1_matcher import ZERO_MATCH_FLOOR
from casmi.isoformer.library_live import live_donors
from casmi.spectra import SpectrumStore
from casmi.v8_unify.serve_c1_matcher import (
    _open_mol_store_for_c1,
    load_c1_matcher_checkpoint,
    score_live_c1_pairs,
)


def _make_store(tmp_path: Path, name: str, scans: list[dict]) -> SpectrumStore:
    out = tmp_path / name
    out.mkdir(parents=True, exist_ok=True)
    n = len(scans)
    mz_parts = [np.asarray(sc["mz"], dtype=np.float32) for sc in scans]
    in_parts = [np.asarray(sc["inten"], dtype=np.float32) for sc in scans]
    off = np.zeros(n + 1, dtype=np.int64)
    for i, m in enumerate(mz_parts):
        off[i + 1] = off[i] + len(m)
    mz = np.concatenate(mz_parts) if any(len(m) for m in mz_parts) else np.zeros(0, dtype=np.float32)
    inten = np.concatenate(in_parts) if any(len(x) for x in in_parts) else np.zeros(0, dtype=np.float32)
    adducts = [str(sc.get("adduct", "[M+H]+")) for sc in scans]
    adduct_vocab = sorted(set(adducts))
    adduct_idx = {a: i for i, a in enumerate(adduct_vocab)}
    (out / "adducts.txt").write_text("\n".join(adduct_vocab))
    np.save(out / "peak_off.npy", off)
    np.save(out / "mz.npy", mz)
    np.save(out / "intensity.npy", inten)
    np.save(out / "ce.npy", np.array([float(sc.get("ce", np.nan)) for sc in scans], dtype=np.float32))
    meta = pl.DataFrame(
        {
            "spec_row": np.arange(n, dtype=np.int64),
            "spec_id": [f"{name}_{i}" for i in range(n)],
            "mol_id": np.array([int(sc.get("mol_id", i)) for i, sc in enumerate(scans)], dtype=np.int64),
            "precursor_mz": np.array([float(sc["pmz"]) for sc in scans], dtype=np.float64),
            "adduct_id": np.array([adduct_idx[a] for a in adducts], dtype=np.int16),
            "lib_id": np.zeros(n, dtype=np.int8),
            "domain_id": np.zeros(n, dtype=np.int8),
            "mode": [str(sc.get("mode", "positive")) for sc in scans],
            "adduct": adducts,
            "lib": [str(sc.get("lib", "test")) for sc in scans],
            "high_res": [True] * n,
            "n_peaks": [len(sc["mz"]) for sc in scans],
        }
    )
    meta.write_parquet(out / "meta.parquet")
    return SpectrumStore(out)


@dataclass
class _MockMolStore:
    status: np.ndarray
    atom_feat: np.ndarray
    atom_off: np.ndarray
    bond_feat: np.ndarray
    bond_off: np.ndarray
    formula_mass: np.ndarray
    formula_off: np.ndarray
    frag_cuts: np.ndarray
    frag_formula: np.ndarray
    frag_off: np.ndarray


def _make_mock_mol_store(frag_specs: list[list[tuple[float, int]]]) -> _MockMolStore:
    """Create minimal MolStore mock with exact neutral fragment masses & cut counts per molecule."""
    n = len(frag_specs)
    atom_feat = np.tile(np.array([[0, 2, 1, 2, 1, 1, 6, 2, 4]], dtype=np.int8), (n * 4, 1))
    atom_off = np.arange(0, (n + 1) * 4, 4, dtype=np.int64)
    bond_feat = np.tile(np.array([[4, 1, 1]], dtype=np.int8), (n * 4, 1))
    bond_off = np.arange(0, (n + 1) * 4, 4, dtype=np.int64)

    fm_list: list[float] = []
    foff = [0]
    fc_list: list[int] = []
    ff_list: list[int] = []
    froff = [0]
    for spec in frag_specs:
        for idx, (mass, cuts) in enumerate(spec):
            fm_list.append(float(mass))
            fc_list.append(int(cuts))
            ff_list.append(idx)
        foff.append(len(fm_list))
        froff.append(len(fc_list))
    return _MockMolStore(
        status=np.zeros(n, dtype=np.int8),
        atom_feat=atom_feat,
        atom_off=atom_off,
        bond_feat=bond_feat,
        bond_off=bond_off,
        formula_mass=np.asarray(fm_list, dtype=np.float64),
        formula_off=np.asarray(foff, dtype=np.int64),
        frag_cuts=np.asarray(fc_list, dtype=np.int8),
        frag_formula=np.asarray(ff_list, dtype=np.int32),
        frag_off=np.asarray(froff, dtype=np.int64),
    )


def test_param_budget_and_fp16_bf16_finiteness() -> None:
    cfg = C1BagGraphConfig()
    model = C1BagGraphMatcher(cfg).eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert 3_000_000 <= n_params <= 5_200_000, f"Unexpected param count: {n_params:,}"

    # Verify BF16 / FP32 finiteness across ALL 4 stages including empty-mask rows
    bs, p = 3, 16
    sq, sr = 2, 2
    small_cfg = C1BagGraphConfig(d_model=64, n_heads=4, d_ff=128, p_max=p, s_q_max=sq, s_r_max=sr, dropout=0.0)
    m = C1BagGraphMatcher(small_cfg).eval()

    pf = torch.randn(bs, p, small_cfg.scan_peak_dim)
    pm = torch.zeros(bs, p, dtype=torch.bool)
    pm[:2, :10] = True
    sc = torch.randn(bs, small_cfg.scan_ctx_dim)
    mz = torch.rand(bs, p) * 200.0 + 60.0
    nl = (320.0 - mz).clamp_min(0.0)
    dc = torch.tensor([0.0, 21.9819, 0.0])
    hc = torch.tensor([False, True, False])
    pctx = torch.randn(bs, small_cfg.pair_ctx_dim)

    cf = torch.randn(bs, p, small_cfg.comp_peak_dim)
    c_me = mz.clone()
    mol_f = torch.randn(bs, small_cfg.mol_feat_dim)
    ver_f = torch.randn(bs, small_cfg.graph_verif_dim)
    g_msk = torch.tensor(
        [
            [[True, False], [True, True]],
            [[True, True], [False, False]],
            [[False, False], [False, False]],
        ]
    )
    sp_g = g_msk.clone()
    sa_g = g_msk.clone()
    mf = torch.tensor([0.8, 0.4, 0.0])
    hp = torch.tensor([True, True, False])

    with torch.no_grad():
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            h, z = m.encode_scans(pf, pm, sc)
            pe, pl = m.encode_scan_pairs(h, mz, nl, pm, h, mz, nl, pm, dc, hc, pctx)
            cb_e, cb_l, gm_e = m.encode_bag_composite(cf, mz, c_me, nl, pm, cf, mz, c_me, nl, pm, mol_f, ver_f)
            g_emb = pe[:, None, None, :].expand(bs, sq, sr, small_cfg.d_model).contiguous()
            g_log = pl[:, None, None].expand(bs, sq, sr).contiguous()
            qz_g = z[:, None, :].expand(bs, sq, small_cfg.d_model).contiguous()
            rz_g = z[:, None, :].expand(bs, sr, small_cfg.d_model).contiguous()
            ce_t, ml_t, mpl_t = m.pool_scan_grid(
                g_emb, g_log, g_msk, qz_g, rz_g, sp_g, sa_g, cb_e, cb_l, gm_e, mf, mf, mf, hp
            )
            cl_t = m.compete_query_bags(
                ce_t.unsqueeze(0),
                ml_t.unsqueeze(0),
                mpl_t.unsqueeze(0),
                cb_l.unsqueeze(0),
                torch.tensor([[0.8, 0.3, 0.0]]),
                torch.tensor([[True, True, True]]),
                has_any_peak_match=hp.unsqueeze(0),
            )
        for t in (h, z, pe, pl, cb_e, cb_l, gm_e, ce_t, ml_t, mpl_t, cl_t):
            assert torch.isfinite(t).all()
        assert float(h[2].abs().max()) == 0.0
        assert float(z[2].abs().max()) == 0.0
        assert float(ml_t[2]) == ZERO_MATCH_FLOOR
        assert float(cl_t[0, 2]) == ZERO_MATCH_FLOOR


def test_bag_to_bag_permutation_invariance_and_competitive_equivariance() -> None:
    torch.manual_seed(123)
    p = 12
    sq, sr = 3, 4
    cfg = C1BagGraphConfig(d_model=64, n_heads=4, d_ff=128, p_max=p, s_q_max=sq, s_r_max=sr, dropout=0.0)
    model = C1BagGraphMatcher(cfg).eval()

    # 1. Peak-set permutation invariance in encode_scans + encode_scan_pairs + encode_bag_composite
    bs = 2
    q_f = torch.randn(bs, p, cfg.scan_peak_dim)
    r_f = torch.randn(bs, p, cfg.scan_peak_dim)
    q_mz = torch.rand(bs, p) * 250.0 + 60.0
    r_mz = torch.rand(bs, p) * 250.0 + 60.0
    q_nl = (350.0 - q_mz).clamp_min(0.0)
    r_nl = (350.0 - r_mz).clamp_min(0.0)
    q_m = torch.zeros(bs, p, dtype=torch.bool)
    r_m = torch.zeros(bs, p, dtype=torch.bool)
    q_m[:, :8] = True
    r_m[:, :9] = True
    q_ctx = torch.randn(bs, cfg.scan_ctx_dim)
    r_ctx = torch.randn(bs, cfg.scan_ctx_dim)
    dc = torch.tensor([0.0, 21.9819])
    hc = torch.tensor([False, True])
    pctx = torch.randn(bs, cfg.pair_ctx_dim)

    perm_q = torch.randperm(p)
    perm_r = torch.randperm(p)
    with torch.no_grad():
        qh1, qz1 = model.encode_scans(q_f, q_m, q_ctx)
        rh1, rz1 = model.encode_scans(r_f, r_m, r_ctx)
        pe1, pl1 = model.encode_scan_pairs(qh1, q_mz, q_nl, q_m, rh1, r_mz, r_nl, r_m, dc, hc, pctx)

        qh2, qz2 = model.encode_scans(q_f[:, perm_q], q_m[:, perm_q], q_ctx)
        rh2, rz2 = model.encode_scans(r_f[:, perm_r], r_m[:, perm_r], r_ctx)
        pe2, pl2 = model.encode_scan_pairs(
            qh2, q_mz[:, perm_q], q_nl[:, perm_q], q_m[:, perm_q],
            rh2, r_mz[:, perm_r], r_nl[:, perm_r], r_m[:, perm_r],
            dc, hc, pctx,
        )
    assert torch.allclose(qz1, qz2, atol=1e-4)
    assert torch.allclose(pe1, pe2, atol=1e-4)
    assert torch.allclose(pl1, pl2, atol=1e-4)

    # 1b. Peak-set permutation invariance in encode_bag_composite (Stage 1B)
    qc_f = torch.randn(bs, p, cfg.comp_peak_dim)
    rc_f = torch.randn(bs, p, cfg.comp_peak_dim)
    qc_me = q_mz - 0.01
    rc_me = r_mz - 0.01
    mol_f = torch.randn(bs, cfg.mol_feat_dim)
    ver_f = torch.randn(bs, cfg.graph_verif_dim)
    with torch.no_grad():
        cbe1, cbl1, gme1 = model.encode_bag_composite(
            qc_f, q_mz, qc_me, q_nl, q_m, rc_f, r_mz, rc_me, r_nl, r_m, mol_f, ver_f
        )
        cbe2, cbl2, gme2 = model.encode_bag_composite(
            qc_f[:, perm_q], q_mz[:, perm_q], qc_me[:, perm_q], q_nl[:, perm_q], q_m[:, perm_q],
            rc_f[:, perm_r], r_mz[:, perm_r], rc_me[:, perm_r], r_nl[:, perm_r], r_m[:, perm_r],
            mol_f, ver_f,
        )
    assert torch.allclose(cbe1, cbe2, atol=1e-4)
    assert torch.allclose(cbl1, cbl2, atol=1e-4)
    assert torch.allclose(gme1, gme2, atol=1e-4)

    # 2. 2D Axial Scan-Grid (Sq x Sr) permutation invariance under arbitrary Q-scan and R-scan permutations!
    g_emb = torch.randn(bs, sq, sr, cfg.d_model)
    g_log = torch.randn(bs, sq, sr)
    g_msk = torch.tensor(
        [
            [[True, True, True, False], [True, True, False, False], [False, False, False, False]],
            [[True, True, True, True], [True, True, True, True], [True, False, True, False]],
        ]
    )
    qz_g = torch.randn(bs, sq, cfg.d_model)
    rz_g = torch.randn(bs, sr, cfg.d_model)
    sp_g = torch.ones_like(g_msk)
    sa_g = torch.ones_like(g_msk)
    cb_e = torch.randn(bs, cfg.d_model)
    cb_l = torch.randn(bs)
    gm_e = torch.randn(bs, cfg.d_model)
    mf = torch.tensor([0.8, 0.5])
    hp = torch.tensor([True, True])

    pq_s = torch.tensor([2, 0, 1])
    pr_s = torch.tensor([3, 1, 0, 2])
    with torch.no_grad():
        ce1, ml1, mpl1 = model.pool_scan_grid(g_emb, g_log, g_msk, qz_g, rz_g, sp_g, sa_g, cb_e, cb_l, gm_e, mf, mf, mf, hp)
        ce2, ml2, mpl2 = model.pool_scan_grid(
            g_emb[:, pq_s][:, :, pr_s],
            g_log[:, pq_s][:, :, pr_s],
            g_msk[:, pq_s][:, :, pr_s],
            qz_g[:, pq_s],
            rz_g[:, pr_s],
            sp_g[:, pq_s][:, :, pr_s],
            sa_g[:, pq_s][:, :, pr_s],
            cb_e, cb_l, gm_e, mf, mf, mf, hp,
        )
    assert torch.allclose(ce1, ce2, atol=1e-4)
    assert torch.allclose(ml1, ml2, atol=1e-4)
    assert torch.allclose(mpl1, mpl2, atol=1e-4)

    # 3. Within-bag candidate permutation equivariance & pure competitive suppression (M=1 exact equality)
    bq, c = 2, 4
    c_emb = torch.randn(bq, c, cfg.d_model)
    m_log = torch.tensor([[2.2, 0.5, -0.3, ZERO_MATCH_FLOOR], [1.4, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR]])
    mp_log = m_log.clone()
    cb_log = m_log.clone()
    g1_f = torch.tensor([[0.9, 0.2, 0.1, 0.0], [0.8, 0.0, 0.0, 0.0]])
    c_msk = torch.tensor([[True, True, True, True], [True, True, False, False]])
    h_pk = torch.tensor([[True, True, True, False], [True, False, False, False]])
    perm_c = torch.tensor([2, 0, 3, 1])
    with torch.no_grad():
        out1 = model.compete_query_bags(c_emb, m_log, mp_log, cb_log, g1_f, c_msk, has_any_peak_match=h_pk)
        out2 = model.compete_query_bags(
            c_emb[:, perm_c], m_log[:, perm_c], mp_log[:, perm_c], cb_log[:, perm_c], g1_f[:, perm_c],
            c_msk[:, perm_c], has_any_peak_match=h_pk[:, perm_c],
        )
    assert torch.allclose(out1[:, perm_c], out2, atol=1e-4)
    assert bool((out1 <= m_log + 1e-6).all())
    assert float(out1[1, 0]) == pytest.approx(float(m_log[1, 0]), abs=0.0)
    assert float(out1[0, 3]) == ZERO_MATCH_FLOOR
    assert float(model.calibrated_prob(out1)[0, 3]) == 0.0


def test_zero_ce_parity_stratification_graph_frags_and_swapguard_zero_fp(tmp_path: Path) -> None:
    # Query: 0%-CE [M+H]+ & [M-H]- scans of molecule A (exact mass 300.100, 1-cut neutral frag 138.047 & 177.061)
    # Ref A (true match): multi-CE [M+H]+ (10/40 eV) + [M+Na]+ + [M-H]-
    # Ref B (regioisomer decoy): same formula, different 1-cut fragments (152.063, 163.045)
    # Ref C (SwapGuard foreign spectrum): 0 matched fragment peaks -> MUST hit exact ZERO_MATCH_FLOOR & c1_prob == 0.0!
    qstore = _make_store(
        tmp_path,
        "qstore",
        [
            {"mol_id": 1, "lib": "enveda-np-examples", "mode": "positive", "adduct": "[M+H]+", "pmz": 300.100 + PROTON, "ce": np.nan,
             "mz": [138.047 + PROTON, 177.061 + PROTON, 300.100 + PROTON], "inten": [1.0, 0.7, 0.5]},
            {"mol_id": 1, "lib": "enveda-np-examples", "mode": "negative", "adduct": "[M-H]-", "pmz": 300.100 - PROTON, "ce": np.nan,
             "mz": [138.047 - PROTON, 177.061 - PROTON, 300.100 - PROTON], "inten": [1.0, 0.6, 0.4]},
        ],
    )
    rstore = _make_store(
        tmp_path,
        "rstore",
        [
            {"mol_id": 10, "lib": "gnps", "mode": "positive", "adduct": "[M+H]+", "pmz": 300.100 + PROTON, "ce": 15.0,
             "mz": [138.047 + PROTON, 177.061 + PROTON, 300.100 + PROTON], "inten": [0.9, 1.0, 0.8]},
            {"mol_id": 10, "lib": "gnps", "mode": "positive", "adduct": "[M+H]+", "pmz": 300.100 + PROTON, "ce": 45.0,
             "mz": [91.055, 138.047 + PROTON, 177.061 + PROTON], "inten": [0.4, 1.0, 0.5]},
            {"mol_id": 10, "lib": "gnps", "mode": "positive", "adduct": "[M+Na]+", "pmz": 300.100 + 22.98922, "ce": 25.0,
             "mz": [138.047 + 22.98922, 177.061 + 22.98922, 300.100 + 22.98922], "inten": [1.0, 0.6, 0.7]},
            {"mol_id": 20, "lib": "enveda-180", "mode": "positive", "adduct": "[M+H]+", "pmz": 300.100 + PROTON, "ce": 20.0,
             "mz": [152.063 + PROTON, 163.045 + PROTON, 300.100 + PROTON], "inten": [1.0, 0.8, 0.6]},
        ],
    )
    structs = pl.DataFrame(
        {
            "mol_id": [10, 20],
            "key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
            "formula": ["C17H16O5", "C17H16O5"],
            "mass": [300.100, 300.100],
            "smiles": ["COc1ccc(C(=O)c2ccccc2)cc1O", "COc1cccc(C(=O)c2ccccc2O)c1"],
        }
    )
    mock_ms = _make_mock_mol_store(
        [
            [(138.047, 1), (177.061, 1), (90.047, 2)],
            [(152.063, 1), (163.045, 1), (90.047, 2)],
        ]
    )
    k2r = {"AAAAAAAAAAAAAA": 0, "BBBBBBBBBBBBBB": 1}

    # Verify IDF computation & 0%-CE scan extraction
    mz_idf, nl_idf = compute_empirical_peak_idf(np.array([0, 1, 2, 3], dtype=np.int64), np.array([10, 10, 10, 20]), rstore)
    _, _, _, _, q_ctx, _, _, _ = extract_scans_v4(np.array([0, 1], dtype=np.int64), qstore, mz_idf, nl_idf, p_max=16)
    assert float(q_ctx[0, 8]) == 0.0  # ce_known == 0 on 0%-CE scan
    assert float(q_ctx[0, 9]) > 0.0   # physical precursor survival proxy > 0!

    # Verify stratified scan selection preserves both polarities & adducts
    chosen = select_stratified_scans(
        np.arange(10, dtype=np.int64),
        np.array([1, 1, 1, 1, 1, 1, -1, -1, 1, 1]),
        np.array([0, 0, 0, 0, 1, 1, 0, 0, 2, 2]),
        np.array([10, 20, 30, 40, 15, 35, 20, 40, 20, 40], dtype=np.float32),
        max_scans=5,
    )
    assert len(chosen) == 5
    # Must cover negative polarity (indices 6 or 7) and sodium/ammonium buckets (4/5, 8/9)
    assert any(x in (6, 7) for x in chosen)
    assert any(x in (4, 5) for x in chosen)
    assert any(x in (8, 9) for x in chosen)

    # End-to-end scoring + checkpoint round-trip via load_c1_matcher_checkpoint
    pairs = pl.DataFrame(
        {
            "bag_id": [1, 1, 1, 1, 1],
            "row": [0, 0, 0, 0, 1],
            "key": ["AAAAAAAAAAAAAA", "AAAAAAAAAAAAAA", "AAAAAAAAAAAAAA", "AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
            "query_row": [0, 0, 0, 1, 0],
            "lib_row": [0, 1, 2, 0, 3],
        }
    )
    cfg = C1BagGraphConfig(d_model=64, n_heads=4, d_ff=128, p_max=16, dropout=0.0)
    model = C1BagGraphMatcher(cfg).eval()
    model.set_idf_tables(mz_idf, nl_idf)

    out = score_candidate_pairs_bag_graph(
        pairs, qstore, rstore, model, torch.device("cpu"),
        ref_structures=structs, mol_store=mock_ms, key_to_mol_row=k2r, use_fp16=False,
    )
    row_a = out.filter(pl.col("key") == "AAAAAAAAAAAAAA")
    row_b = out.filter(pl.col("key") == "BBBBBBBBBBBBBB")
    assert int(row_a["c1_max_n_matched"][0]) >= 2
    assert np.isfinite(float(row_a["c1_logit"][0]))
    assert 0.0 <= float(row_a["c1_prob"][0]) <= 1.0
    # Foreign/SwapGuard decoy B has 0 matched fragment peaks -> EXACT 0.0 prob & ZERO_MATCH_FLOOR!
    assert int(row_b["c1_max_n_matched"][0]) == 0
    assert float(row_b["c1_logit"][0]) == pytest.approx(ZERO_MATCH_FLOOR, abs=1e-4)
    assert float(row_b["c1_prob"][0]) == 0.0

    # Checkpoint save & auto-detect load via serve_c1_matcher
    ck_p = tmp_path / "bag_graph_test.pt"
    torch.save({"cfg": cfg.to_dict(), "state_dict": model.state_dict()}, ck_p)
    loaded, meta = load_c1_matcher_checkpoint(ck_p, torch.device("cpu"))
    assert meta["arch"] == "c1_bag_graph"
    out2 = score_live_c1_pairs(
        pairs, qstore, rstore, loaded, torch.device("cpu"),
        use_fp16=False, ref_structures=structs, mol_store=mock_ms, key_to_mol_row=k2r,
    )
    assert np.allclose(out["c1_logit"].to_numpy(), out2["c1_logit"].to_numpy(), atol=1e-5)

    # Verify graph-fragment verification actually hits on Molecule A vs misses on decoy B,
    # AND composite builder is bit-for-bit invariant to scan_locs permutation (even with tied base peaks).
    mol_tbl = build_mol_graph_frag_table(
        ["C17H16O5", "C17H16O5"], np.array([300.100, 300.100]), mol_store=mock_ms, mol_rows=np.array([0, 1])
    )
    assert bool(mol_tbl.has_graph.all())
    qf_t, qmz_t, qnl_t, qm_t, _, qpol_t, qcar_t, qeff_t = extract_scans_v4(
        np.array([0, 1], dtype=np.int64), qstore, mz_idf, nl_idf, p_max=16
    )
    rf_t, rmz_t, rnl_t, rm_t, _, rpol_t, rcar_t, reff_t = extract_scans_v4(
        np.array([0, 1, 2, 3], dtype=np.int64), rstore, mz_idf, nl_idf, p_max=16
    )
    _, _, _, _, _, _, _, _, _, _, verif_ab = build_cand_bag_composites_and_verif_kernel(
        np.array([[0, 1, 0], [0, 1, 0]], dtype=np.int32),
        np.array([2, 2], dtype=np.int32),
        np.array([[0, 1, 2], [3, 0, 0]], dtype=np.int32),
        np.array([3, 1], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        qf_t, qmz_t, qnl_t, qm_t, qpol_t, qcar_t, qeff_t,
        rf_t, rmz_t, rnl_t, rm_t, rpol_t, rcar_t, reff_t,
        mol_tbl.exact_mass, mol_tbl.frag_off, mol_tbl.frag_mass, mol_tbl.frag_cuts, mol_tbl.has_graph,
        16,
    )
    # Reversed scan order must produce bit-for-bit identical composites & verif!
    _, _, _, _, _, _, _, _, _, _, verif_ab_rev = build_cand_bag_composites_and_verif_kernel(
        np.array([[1, 0, 0], [1, 0, 0]], dtype=np.int32),
        np.array([2, 2], dtype=np.int32),
        np.array([[2, 1, 0], [3, 0, 0]], dtype=np.int32),
        np.array([3, 1], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        qf_t, qmz_t, qnl_t, qm_t, qpol_t, qcar_t, qeff_t,
        rf_t, rmz_t, rnl_t, rm_t, rpol_t, rcar_t, reff_t,
        mol_tbl.exact_mass, mol_tbl.frag_off, mol_tbl.frag_mass, mol_tbl.frag_cuts, mol_tbl.has_graph,
        16,
    )
    assert float(verif_ab[0, 0]) > 0.5, "True molecule A 1-cut fragments should explain query peaks"
    assert float(verif_ab[1, 0]) == 0.0, "Decoy B 1-cut fragments should NOT explain Molecule A query peaks"
    assert np.allclose(verif_ab, verif_ab_rev, atol=1e-6)

    # End-to-end scoring + pair-order permutation invariance + checkpoint round-trip
    out_rev = score_candidate_pairs_bag_graph(
        pairs.reverse(), qstore, rstore, model, torch.device("cpu"),
        ref_structures=structs, mol_store=mock_ms, key_to_mol_row=k2r, use_fp16=False,
    )
    assert np.allclose(
        out.sort("key")["c1_logit"].to_numpy(),
        out_rev.sort("key")["c1_logit"].to_numpy(),
        atol=1e-5,
    )

    # Verify MolGraphFragTable builds cleanly with formula-only fallback (mol_store=None)
    tbl_fb = build_mol_graph_frag_table(["C17H16O5"], np.array([300.100]), mol_store=None)
    assert tbl_fb.mol_feat.shape == (1, 24)
    assert bool(tbl_fb.has_graph[0]) is False


def test_live_donors_c1_gate_eliminates_unconfirmed_e180_decoys(tmp_path: Path) -> None:
    """Verify `live_donors(..., c1_confirmed_keys=...)` blocks unconfirmed `enveda-180` same-formula decoys."""
    qstore = _make_store(
        tmp_path,
        "q_live",
        [{"mol_id": 1, "lib": "enveda-np-examples", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
          "mz": [139.055, 178.068, 301.107], "inten": [1.0, 0.8, 0.5]}],
    )
    rstore = _make_store(
        tmp_path,
        "r_live",
        [
            {"mol_id": 100, "lib": "enveda-180", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
             "mz": [153.070, 164.052, 301.107], "inten": [1.0, 0.9, 0.5]},  # Unconfirmed same-formula decoy!
            {"mol_id": 101, "lib": "gnps", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
             "mz": [139.055, 178.068, 301.107], "inten": [0.9, 1.0, 0.3]},  # Genuine C1-confirmed match!
        ],
    )
    active = pl.DataFrame({"qid": [1], "spectra": [[0]]})
    hits = pl.DataFrame({"qid": [1, 1], "mol_id": [100, 101], "lib_row": [0, 1], "sim": [0.85, 0.80]})
    owners = pl.DataFrame(
        {"mol_id": [100, 101], "formula": ["C17H16O5", "C17H16O5"], "metric_key": ["DECOYAAAAAAAAA", "TRUEBBBBBBBBBB"]}
    )

    # Without C1 gate (legacy qlib != rlib bug): BOTH unconfirmed e180 decoy AND true donor get exact_eligible=True!
    d_raw, rep_raw = live_donors(active, active, hits, qstore, rstore, owners, quarantine=False)
    assert rep_raw["exact_eligible_slots"] == 2
    assert rep_raw["exact_eligible_c1_gated"] is False

    # With C1 confirmation gate: ONLY the C1-confirmed match gets exact_eligible=True; decoy is blocked!
    d_gated, rep_gated = live_donors(
        active, active, hits, qstore, rstore, owners,
        quarantine=False,
        c1_confirmed_keys={(1, "TRUEBBBBBBBBBB")},
    )
    assert rep_gated["exact_eligible_raw_same_ion"] == 2
    assert rep_gated["exact_eligible_rejected_unconfirmed"] == 1
    assert rep_gated["exact_eligible_slots"] == 1
    assert rep_gated["exact_eligible_c1_gated"] is True
    assert bool(d_gated.filter(pl.col("key") == "DECOYAAAAAAAAA")["exact_eligible"][0]) is False
    assert bool(d_gated.filter(pl.col("key") == "TRUEBBBBBBBBBB")["exact_eligible"][0]) is True

    # Empty confirmation set (`set()`) MUST reject ALL donors (0 exact_eligible)!
    d_empty, rep_empty = live_donors(
        active, active, hits, qstore, rstore, owners,
        quarantine=False,
        c1_confirmed_keys=set(),
    )
    assert rep_empty["exact_eligible_raw_same_ion"] == 2
    assert rep_empty["exact_eligible_rejected_unconfirmed"] == 2
    assert rep_empty["exact_eligible_slots"] == 0
    assert rep_empty["exact_eligible_c1_gated"] is True
    assert bool(d_empty["exact_eligible"].any()) is False


def test_open_mol_store_packed_dir_full_and_compact(tmp_path: Path) -> None:
    """Verify `_open_mol_store_for_c1` opens BOTH direct `packed_dir` (`packed.json`) and parent `mat_dir`,
    and `build_mol_graph_frag_table` produces identical features for full and compact `PackedStore`."""
    from casmi.e2s.kpack import PackedStore, compact_store, pack_store
    from casmi.fragpart import Producer
    from casmi.molstore import MAX_K, MolStore, build_store

    smiles = ["CC(=O)Oc1ccccc1C(=O)O", "COc1ccc(C=O)cc1O"]
    build_store(smiles, tmp_path / "mol", workers=1)
    ms = MolStore(tmp_path / "mol")
    mat_dir = tmp_path / "mat"
    full_dir = mat_dir / "packed"
    pack_store([(ms, 0), (ms, 1)], full_dir)
    compact_dir = tmp_path / "compact_packed"
    compact_store(full_dir, compact_dir, Producer("casmi.molstore.process_smiles", "test", "enumeration", MAX_K))

    mat_slate = pl.DataFrame(
        {"qid": [1, 1], "row": [0, 1], "metric_key": ["KEYASPIRINAAAA", "KEYVANILLINBBB"]}
    )
    # Direct packed_dir (as passed by `serve.py: packed_dir = mat_dir / "packed"`)
    ps_direct, mc_d, k2r_d = _open_mol_store_for_c1(full_dir, mat_slate, use_mol_cache_fallback=False)
    assert isinstance(ps_direct, PackedStore)
    assert mc_d is None
    assert k2r_d == {"KEYASPIRINAAAA": 0, "KEYVANILLINBBB": 1}

    # Parent mat_dir containing `packed/packed.json`
    ps_parent, _, k2r_p = _open_mol_store_for_c1(mat_dir, mat_slate, use_mol_cache_fallback=False)
    assert isinstance(ps_parent, PackedStore)
    assert k2r_p == k2r_d

    # Compact PackedStore (`part is not None`) must match full PackedStore bit-for-bit!
    ps_compact, _, _ = _open_mol_store_for_c1(compact_dir, mat_slate, use_mol_cache_fallback=False)
    assert isinstance(ps_compact, PackedStore) and ps_compact.part is not None

    tbl_full = build_mol_graph_frag_table(
        ["C9H8O4", "C8H8O3"], np.array([180.0423, 152.0473]), mol_store=ps_direct, mol_rows=np.array([0, 1])
    )
    tbl_comp = build_mol_graph_frag_table(
        ["C9H8O4", "C8H8O3"], np.array([180.0423, 152.0473]), mol_store=ps_compact, mol_rows=np.array([0, 1])
    )
    assert bool(tbl_full.has_graph.all()) and bool(tbl_comp.has_graph.all())
    assert np.allclose(tbl_full.mol_feat, tbl_comp.mol_feat, atol=1e-6)
    assert np.array_equal(tbl_full.frag_off, tbl_comp.frag_off)
    assert np.allclose(tbl_full.frag_mass, tbl_comp.frag_mass, atol=1e-6)
    assert np.array_equal(tbl_full.frag_cuts, tbl_comp.frag_cuts)


def test_sparse_bipartite_stratification_preserves_matches_and_guards_empty_grid(tmp_path: Path) -> None:
    """Verify >s_max sparse bipartite graphs: (1) matched-first stratification retains matched scans,
    and (2) a candidate whose post-stratification grid loses all matched pairs is floored to ZERO_MATCH_FLOOR
    without corrupting Stage-3 M=1 scoring of a sibling candidate."""
    # Build 10 query scans & 10 ref scans:
    # - Candidate A: matched on (q=9, r=9), plus 9 unmatched pairs (q=0..8, r=0..8) with s_q_max=2, s_r_max=2.
    #   Matched-first stratification MUST keep (q=9, r=9) so Candidate A is active!
    # - Candidate B: 4 matched diagonal pairs (q=0..3, r=0..3) at distinct CEs, PLUS we restrict s_q_max=2, s_r_max=2
    #   on a disjoint matched pair set where q picks {0, 3} and r picks {1, 2} (disjoint indices -> empty grid!).
    q_scans = []
    r_scans = []
    for i in range(10):
        q_scans.append(
            {
                "mol_id": 1, "mode": "positive", "adduct": "[M+H]+", "pmz": 300.1 + PROTON, "ce": float(10 + 5 * i),
                "mz": [100.0 + 10.0 * i, 150.0 + 10.0 * i, 300.1 + PROTON], "inten": [1.0, 0.8, 0.4],
            }
        )
        r_scans.append(
            {
                "mol_id": 10, "mode": "positive", "adduct": "[M+H]+", "pmz": 300.1 + PROTON, "ce": float(10 + 5 * i),
                "mz": [100.0 + 10.0 * i, 150.0 + 10.0 * i, 300.1 + PROTON], "inten": [1.0, 0.8, 0.4],
            }
        )
    # Ref scan 10..15 with disjoint peaks for unmatched pairs
    for i in range(6):
        r_scans.append(
            {
                "mol_id": 10, "mode": "positive", "adduct": "[M+H]+", "pmz": 300.1 + PROTON, "ce": float(12 + 5 * i),
                "mz": [71.0 + i, 83.0 + i, 300.1 + PROTON], "inten": [1.0, 0.7, 0.5],
            }
        )
    qstore = _make_store(tmp_path, "q_sparse", q_scans)
    rstore = _make_store(tmp_path, "r_sparse", r_scans)
    cfg = C1BagGraphConfig(d_model=64, n_heads=4, d_ff=128, p_max=16, s_q_max=2, s_r_max=2, dropout=0.0)
    model = C1BagGraphMatcher(cfg).eval()

    # Case 1: Candidate A has 1 matched pair (9, 9) buried among 6 unmatched pairs (0..5, 10..15).
    pairs_a = pl.DataFrame(
        {
            "bag_id": [1] * 7,
            "row": [0] * 7,
            "key": ["CANDAAAAAAAAAA"] * 7,
            "query_row": [0, 1, 2, 3, 4, 5, 9],
            "lib_row": [10, 11, 12, 13, 14, 15, 9],
        }
    )
    out_a = score_candidate_pairs_bag_graph(pairs_a, qstore, rstore, model, torch.device("cpu"), use_fp16=False)
    assert float(out_a["c1_logit"][0]) > ZERO_MATCH_FLOOR + 1.0, "Matched-first stratification must preserve (9, 9)"

    # Case 2: Candidate B has 4 matched pairs where q={0,1,2,3} has CEs 10,15,20,25 (stratified picks extremes {0,3})
    # paired ONLY with r={1,0,3,2} whose CEs are 15,10,25,20 (stratified picks extremes {0,3}):
    # Surviving (q, r) pairs among {0,3} x {0,3} are {(0,0),(0,3),(3,0),(3,3)}, NONE of which is in {(0,1),(1,0),(2,3),(3,2)}!
    # So Candidate B's post-stratification grid is EMPTY -> MUST be floored to ZERO_MATCH_FLOOR AND must NOT
    # perturb Candidate A's exact M=1 competitive logit!
    q_scans2 = [
        {"mol_id": 1, "mode": "positive", "adduct": "[M+H]+", "pmz": 300.1 + PROTON, "ce": 10.0,
         "mz": [111.0, 211.0, 300.1 + PROTON], "inten": [1.0, 0.8, 0.4]},
        {"mol_id": 1, "mode": "positive", "adduct": "[M+H]+", "pmz": 300.1 + PROTON, "ce": 15.0,
         "mz": [122.0, 222.0, 300.1 + PROTON], "inten": [1.0, 0.8, 0.4]},
        {"mol_id": 1, "mode": "positive", "adduct": "[M+H]+", "pmz": 300.1 + PROTON, "ce": 20.0,
         "mz": [133.0, 233.0, 300.1 + PROTON], "inten": [1.0, 0.8, 0.4]},
        {"mol_id": 1, "mode": "positive", "adduct": "[M+H]+", "pmz": 300.1 + PROTON, "ce": 25.0,
         "mz": [144.0, 244.0, 300.1 + PROTON], "inten": [1.0, 0.8, 0.4]},
    ]
    r_scans2 = [
        {"mol_id": 20, "mode": "positive", "adduct": "[M+H]+", "pmz": 300.1 + PROTON, "ce": 10.0,
         "mz": [122.0, 222.0, 300.1 + PROTON], "inten": [1.0, 0.8, 0.4]},  # matches q=1
        {"mol_id": 20, "mode": "positive", "adduct": "[M+H]+", "pmz": 300.1 + PROTON, "ce": 15.0,
         "mz": [111.0, 211.0, 300.1 + PROTON], "inten": [1.0, 0.8, 0.4]},  # matches q=0
        {"mol_id": 20, "mode": "positive", "adduct": "[M+H]+", "pmz": 300.1 + PROTON, "ce": 20.0,
         "mz": [144.0, 244.0, 300.1 + PROTON], "inten": [1.0, 0.8, 0.4]},  # matches q=3
        {"mol_id": 20, "mode": "positive", "adduct": "[M+H]+", "pmz": 300.1 + PROTON, "ce": 25.0,
         "mz": [133.0, 233.0, 300.1 + PROTON], "inten": [1.0, 0.8, 0.4]},  # matches q=2
    ]
    qstore2 = _make_store(tmp_path, "q_ghost", q_scans2)
    rstore2 = _make_store(tmp_path, "r_ghost", r_scans2)
    pairs_sole = pl.DataFrame({"bag_id": [1], "row": [0], "key": ["SOLOAAAAAAAAAA"], "query_row": [0], "lib_row": [1]})
    pairs_with_ghost = pl.concat(
        [
            pairs_sole,
            pl.DataFrame(
                {
                    "bag_id": [1, 1, 1, 1],
                    "row": [1, 1, 1, 1],
                    "key": ["GHOSTBBBBBBBBB"] * 4,
                    "query_row": [0, 1, 2, 3],
                    "lib_row": [1, 0, 3, 2],
                }
            ),
        ]
    )
    out_solo = score_candidate_pairs_bag_graph(pairs_sole, qstore2, rstore2, model, torch.device("cpu"), use_fp16=False)
    out_both = score_candidate_pairs_bag_graph(
        pairs_with_ghost, qstore2, rstore2, model, torch.device("cpu"), use_fp16=False
    )
    row_ghost = out_both.filter(pl.col("key") == "GHOSTBBBBBBBBB")
    row_solo_in_both = out_both.filter(pl.col("key") == "SOLOAAAAAAAAAA")
    assert float(row_ghost["c1_logit"][0]) == pytest.approx(ZERO_MATCH_FLOOR, abs=1e-4)
    assert float(row_ghost["c1_prob"][0]) == 0.0
    assert float(row_solo_in_both["c1_logit"][0]) == pytest.approx(float(out_solo["c1_logit"][0]), abs=1e-5)


def test_p1_zero_pair_shard_and_prebuilt_c1_store_gate_fail_closed(tmp_path: Path) -> None:
    """P1 regression: zero-pair shard returns empty `C1CandidateStore` + empty `set()` (blocking ALL unconfirmed
    exact_eligible donors), `require_c1_gate=True` fails closed on `None`, and prebuilt `C1CandidateStore`
    derives identical confirmed keys to freshly scored stores."""
    from casmi.e2s.kpack import pack_store
    from casmi.isoformer.c1_sidecar import C1CandidateStore
    from casmi.molstore import MolStore, build_store
    from casmi.v8_unify.serve_c1_matcher import build_live_c1_store
    from casmi.v10_native.serve import derive_c1_confirmed_keys

    # Build a 2-molecule PackedStore so both candidate rows have valid packed graphs
    build_store(["CC(=O)Oc1ccccc1C(=O)O", "COc1ccc(C=O)cc1O"], tmp_path / "mol", workers=1)
    ms = MolStore(tmp_path / "mol")
    packed_dir = tmp_path / "packed"
    pack_store([(ms, 0), (ms, 1)], packed_dir)

    qstore = _make_store(
        tmp_path,
        "q_zero",
        [{"mol_id": 1, "lib": "enveda-np-examples", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
          "mz": [139.055, 178.068, 301.107], "inten": [1.0, 0.8, 0.5]}],
    )
    rstore = _make_store(
        tmp_path,
        "r_zero",
        [
            {"mol_id": 100, "lib": "enveda-180", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
             "mz": [153.070, 164.052, 301.107], "inten": [1.0, 0.9, 0.5]},
            {"mol_id": 101, "lib": "gnps", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
             "mz": [139.055, 178.068, 301.107], "inten": [0.9, 1.0, 0.3]},
        ],
    )
    # Candidate slate with keys absent from ref_structures -> 0 C1 pairs!
    mat_slate_zero = pl.DataFrame(
        {"qid": [1, 1], "row": [0, 1], "metric_key": ["UNMATCHEDAAAAA", "UNMATCHEDBBBBB"]}
    )
    rstruct_zero = pl.DataFrame({"mol_id": [100], "key": ["OTHERKEYCCCCCC"]})
    queries_df = pl.DataFrame({"qid": [1], "spectra": [[0]]})
    dummy_ckpt = tmp_path / "unused_ckpt.pt"

    zero_store, zero_tel = build_live_c1_store(
        dummy_ckpt,
        mat_slate_zero,
        queries_df,
        qstore,
        rstore,
        rstruct_zero,
        torch.device("cpu"),
        quarantine=False,
        packed_dir=packed_dir,
    )
    assert isinstance(zero_store, C1CandidateStore)
    assert len(zero_store.keys) == 0
    assert zero_tel["n_pairs"] == 0

    confirmed_zero = derive_c1_confirmed_keys(
        zero_store, mat_slate_zero, gate_enabled=True, packed_dir=packed_dir, require_graph_coverage=True
    )
    assert confirmed_zero == set() and confirmed_zero is not None

    # Live donors with zero-pair shard `set()` MUST reject ALL unconfirmed exact_eligible donors
    hits = pl.DataFrame({"qid": [1, 1], "mol_id": [100, 101], "lib_row": [0, 1], "sim": [0.85, 0.80]})
    owners = pl.DataFrame(
        {"mol_id": [100, 101], "formula": ["C17H16O5", "C17H16O5"], "metric_key": ["DECOYAAAAAAAAA", "TRUEBBBBBBBBBB"]}
    )
    d_zero, rep_zero = live_donors(
        queries_df, queries_df, hits, qstore, rstore, owners,
        quarantine=False, c1_confirmed_keys=confirmed_zero, require_c1_gate=True,
    )
    assert rep_zero["exact_eligible_slots"] == 0
    assert rep_zero["exact_eligible_c1_gated"] is True
    assert not bool(d_zero["exact_eligible"].any())

    # Defense in depth: `require_c1_gate=True` fails closed even if `c1_confirmed_keys=None`
    d_none_fc, rep_none_fc = live_donors(
        queries_df, queries_df, hits, qstore, rstore, owners,
        quarantine=False, c1_confirmed_keys=None, require_c1_gate=True,
    )
    assert rep_none_fc["exact_eligible_slots"] == 0
    assert rep_none_fc["exact_eligible_c1_gated"] is True
    assert not bool(d_none_fc["exact_eligible"].any())

    # Prebuilt `C1CandidateStore` (no `c1_mapped`) honors exact-donor gate identically to freshly scored store
    mat_slate = pl.DataFrame(
        {"qid": [1, 1], "row": [0, 1], "metric_key": ["DECOYAAAAAAAAA", "TRUEBBBBBBBBBB"], "ik14": ["DECOYAAAAAAAAA", "TRUEBBBBBBBBBB"]}
    )
    c1_df = pl.DataFrame(
        {
            "qid": [1, 1],
            "row": [0, 1],
            "ik14": ["DECOYAAAAAAAAA", "TRUEBBBBBBBBBB"],
            "c1_logit": [-3.0, 4.5],
            "c1_prob": [0.05, 0.95],
            "c1_max_n_matched": [1, 4],
            "c1_compat_pol_match_frac": [0.0, 1.0],
            "c1_has_graph": [True, True],
        }
    )
    prebuilt = C1CandidateStore.from_dataframe(c1_df, id_col="qid", min_prob=0.80)
    conf_prebuilt = derive_c1_confirmed_keys(
        prebuilt, mat_slate, c1_mapped=None, gate_enabled=True, packed_dir=packed_dir, require_graph_coverage=True
    )
    conf_fresh = derive_c1_confirmed_keys(
        prebuilt, mat_slate, c1_mapped=c1_df, gate_enabled=True, packed_dir=packed_dir, require_graph_coverage=True
    )
    assert conf_prebuilt == {(1, "TRUEBBBBBBBBBB")}
    assert conf_fresh == conf_prebuilt
    d_pre, rep_pre = live_donors(
        queries_df, queries_df, hits, qstore, rstore, owners,
        quarantine=False, c1_confirmed_keys=conf_prebuilt, require_c1_gate=True,
    )
    assert rep_pre["exact_eligible_slots"] == 1
    assert bool(d_pre.filter(pl.col("key") == "TRUEBBBBBBBBBB")["exact_eligible"][0]) is True
    assert bool(d_pre.filter(pl.col("key") == "DECOYAAAAAAAAA")["exact_eligible"][0]) is False


def test_p1_flash_only_fallback_embargo_and_union_cache_binding(tmp_path: Path) -> None:
    """P1 regression: flash-only fallback enforces `exclude_keys` BEFORE top-K ranking, and Union RAG cache
    reuse binds `(donor_index_identity, query_scans_identity, exclude_keys_digest)` and fails closed on drift."""
    import json

    from casmi.v10_native.serve import (
        _filter_flash_hybrid_hits,
        _try_reuse_union_rag_hits,
        _union_rag_cache_binding,
    )

    # 1. Flash-only fallback enforces `exclude_keys` BEFORE top-K ranking
    ref_root = tmp_path / "ref"
    ref_root.mkdir()
    pl.DataFrame(
        {
            "mol_id": [10, 20, 30],
            "key": ["EMBARGOEDAAAAA", "CLEANBBBBBBBBB", "TRAINEEC14CCCC"],
            "train_ik14s": [["EMBARGOEDAAAAA"], ["CLEANBBBBBBBBB"], ["BLOCKEDALIASDD"]],
        }
    ).write_parquet(ref_root / "structures.parquet")

    raw_h = pl.DataFrame(
        {
            "qid": [1, 1, 1],
            "mol_id": [10, 20, 30],
            "lib_row": [0, 1, 2],
            "sim": [0.99, 0.85, 0.90],
        }
    )
    hq_qids = pl.Series("qid", [1], dtype=pl.Int64).implode()
    filtered = _filter_flash_hybrid_hits(
        raw_h,
        hq_qids,
        ref_root,
        exclude_keys={"EMBARGOEDAAAAA", "BLOCKEDALIASDD"},
        top_k=1,
    )
    # Embargoed top-1 (sim=0.99) and train_ik14s-aliased (sim=0.90) are removed BEFORE top-1 -> CLEAN survives!
    assert filtered["mol_id"].to_list() == [20]

    # 2. Union RAG cache binding & invalidation on exclude_keys / query scans / donor index / missing meta
    q_dir = tmp_path / "qstore"
    q_dir.mkdir()
    (q_dir / "meta.parquet").write_bytes(b"qmeta-v1")
    r_sp = ref_root / "spectra_store"
    r_sp.mkdir()
    (r_sp / "meta.parquet").write_bytes(b"rmeta-v1")
    se_ck = tmp_path / "se.pt"
    se_ck.write_bytes(b"ckpt-v1")
    se_idx = tmp_path / "se_idx"
    se_idx.mkdir()
    (se_idx / "embeddings.npy").write_bytes(b"emb-v1")
    (se_idx / "keys.parquet").write_bytes(b"keys-v1")
    (se_idx / "meta.json").write_text('{"v":1}')

    q_sub = pl.DataFrame({"qid": [1, 2], "spectra": [[0, 1], [2]]})
    b_orig = _union_rag_cache_binding(
        q_sub, q_dir, se_ck, se_idx, ref_root, exclude_keys={"KEYAAAAAAAAAAA"}
    )
    cache_dir = tmp_path / "cache_p1"
    cache_dir.mkdir()
    cached_hits = cache_dir / "union_rag_hits.parquet"
    pl.DataFrame({"qid": [1, 2], "mol_id": [20, 20], "lib_row": [1, 1], "sim": [0.8, 0.7]}).write_parquet(cached_hits)
    (cache_dir / "union_rag_qids.json").write_text(json.dumps([1, 2]))
    (cache_dir / "union_rag_meta.json").write_text(json.dumps(b_orig))

    # Exact match reuses cleanly (including subset of qids)
    out_reuse = tmp_path / "reused.parquet"
    b_sub = _union_rag_cache_binding(
        q_sub.filter(pl.col("qid") == 1), q_dir, se_ck, se_idx, ref_root, exclude_keys={"KEYAAAAAAAAAAA"}
    )
    res_ok = _try_reuse_union_rag_hits(cached_hits, {1}, b_sub, out_reuse)
    assert res_ok is not None and res_ok[1]["reused_pass1"] is True

    # Changed exclude_keys MUST invalidate cache!
    b_diff_excl = _union_rag_cache_binding(
        q_sub, q_dir, se_ck, se_idx, ref_root, exclude_keys={"KEYAAAAAAAAAAA", "NEWBLOCKEDBBBB"}
    )
    assert _try_reuse_union_rag_hits(cached_hits, {1, 2}, b_diff_excl, out_reuse) is None

    # Changed scan list for a query MUST invalidate cache!
    q_sub_diff = pl.DataFrame({"qid": [1, 2], "spectra": [[0, 3], [2]]})
    b_diff_scan = _union_rag_cache_binding(
        q_sub_diff, q_dir, se_ck, se_idx, ref_root, exclude_keys={"KEYAAAAAAAAAAA"}
    )
    assert _try_reuse_union_rag_hits(cached_hits, {1, 2}, b_diff_scan, out_reuse) is None

    # Changed donor index MUST invalidate cache!
    (se_idx / "meta.json").write_text('{"v":2}')
    b_diff_idx = _union_rag_cache_binding(
        q_sub, q_dir, se_ck, se_idx, ref_root, exclude_keys={"KEYAAAAAAAAAAA"}
    )
    assert _try_reuse_union_rag_hits(cached_hits, {1, 2}, b_diff_idx, out_reuse) is None

    # Missing union_rag_meta.json (legacy unverified cache) MUST fail closed!
    (cache_dir / "union_rag_meta.json").unlink()
    assert _try_reuse_union_rag_hits(cached_hits, {1, 2}, b_orig, out_reuse) is None


def test_p2_full_store_copy_quarantine_and_missing_packed_graph_coverage(tmp_path: Path) -> None:
    """P2 regression: (1) `build_live_c1_pairs` quarantines against the FULL bound acquisition store, not just
    query scans in the pair roster; (2) missing packed graph rows are denied exact C1 confirmation."""
    from casmi.e2s.kpack import pack_store
    from casmi.isoformer.c1_sidecar import C1CandidateStore
    from casmi.molstore import MolStore, build_store
    from casmi.v8_unify.serve_c1_matcher import build_live_c1_pairs
    from casmi.v10_native.serve import derive_c1_confirmed_keys

    # 1. Full-store copy quarantine:
    # q_row=0 is in the C1 pair roster for qid=1 (distinct peaks); q_row=1 is another acquisition in `qstore`
    # NOT in `queries_df` (no nominees) whose peak list is an exact copy of ref `lib_row=0`!
    qstore = _make_store(
        tmp_path,
        "q_full_quar",
        [
            {"mol_id": 1, "lib": "enveda-np-examples", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
             "mz": [101.01, 151.02, 201.03, 301.107], "inten": [1.0, 0.8, 0.6, 0.4]},
            {"mol_id": 2, "lib": "enveda-np-examples", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
             "mz": [139.055, 178.068, 221.080, 301.107], "inten": [1.0, 0.9, 0.5, 0.3]},
        ],
    )
    rstore = _make_store(
        tmp_path,
        "r_full_quar",
        [
            {"mol_id": 100, "lib": "gnps", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
             "mz": [139.055, 178.068, 221.080, 301.107], "inten": [1.0, 0.9, 0.5, 0.3]},  # Copy of q_row=1!
            {"mol_id": 100, "lib": "gnps", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
             "mz": [115.040, 165.050, 245.060, 301.107], "inten": [0.9, 0.7, 0.6, 0.4]},  # Clean independent scan
        ],
    )
    cands = pl.DataFrame({"qid": [1], "metric_key": ["TARGETKEYAAAAA"]})
    queries_df = pl.DataFrame({"qid": [1], "spectra": [[0]]})  # Only q_row=0, NOT q_row=1!
    rstruct = pl.DataFrame({"mol_id": [100], "key": ["TARGETKEYAAAAA"]})

    pairs_q, stats_q = build_live_c1_pairs(cands, queries_df, qstore, rstore, rstruct, quarantine=True)
    assert stats_q["n_quarantined"] == 1
    assert pairs_q["lib_row"].to_list() == [1], "lib_row=0 (copy of non-roster q_row=1) must be quarantined"

    # 2. Missing packed graph coverage denies exact C1 confirmation (fail closed)
    build_store(["CC(=O)Oc1ccccc1C(=O)O"], tmp_path / "mol_cov", workers=1)
    ms = MolStore(tmp_path / "mol_cov")
    packed_dir = tmp_path / "packed_cov"
    pack_store([(ms, 0)], packed_dir)

    mat_slate = pl.DataFrame(
        {"qid": [1, 1], "row": [0, 99], "metric_key": ["HASGRAPHAAAAAA", "NOGRAPHBBBBBBB"]}
    )
    c1_df = pl.DataFrame(
        {
            "qid": [1, 1],
            "row": [0, 99],
            "ik14": ["HASGRAPHAAAAAA", "NOGRAPHBBBBBBB"],
            "c1_logit": [5.0, 5.0],
            "c1_prob": [0.98, 0.98],
            "c1_max_n_matched": [4, 4],
            "c1_compat_pol_match_frac": [1.0, 1.0],
            "c1_has_graph": [True, False],
        }
    )
    c1_st = C1CandidateStore.from_dataframe(c1_df, id_col="qid", min_prob=0.80)

    # Both c1_has_graph=False AND absent PackedStore row 99 deny confirmation; valid row 0 succeeds
    conf_with_mapped = derive_c1_confirmed_keys(
        c1_st, mat_slate, c1_mapped=c1_df, gate_enabled=True, packed_dir=packed_dir, require_graph_coverage=True
    )
    assert conf_with_mapped == {(1, "HASGRAPHAAAAAA")}

    # Even without c1_mapped (prebuilt store), missing PackedStore row 99 is denied!
    conf_prebuilt = derive_c1_confirmed_keys(
        c1_st, mat_slate, c1_mapped=None, gate_enabled=True, packed_dir=packed_dir, require_graph_coverage=True
    )
    assert conf_prebuilt == {(1, "HASGRAPHAAAAAA")}

    # Missing packed_dir fails closed to empty set()
    conf_no_dir = derive_c1_confirmed_keys(
        c1_st, mat_slate, c1_mapped=None, gate_enabled=True, packed_dir=tmp_path / "nonexistent", require_graph_coverage=True
    )
    assert conf_no_dir == set()


def test_r4_p1_2_raw_enol_exclusion_blocks_keto_owner_via_train_ik14s_in_c1_and_rag(tmp_path: Path) -> None:
    """R4-P1-2: A raw enol exclusion key matching a reference owner's `train_ik14s` whose canonical
    `key`/`metric_key` is the keto form excludes that owner in BOTH C1 pairing/scoring AND live RAG
    (for both global `exclude_keys` and per-query `per_qid_exclude_keys`)."""
    from casmi.v8_unify.serve_c1_matcher import build_live_c1_pairs

    keto_key = "KETOKEYAAAAAAA"
    enol_key = "ENOLKEYBBBBBBB"
    ctrl_key = "CTRLKEYCCCCCCC"

    qstore = _make_store(
        tmp_path,
        "q_enol",
        [
            {"mol_id": 1, "lib": "enveda-np-examples", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
             "mz": [139.055, 178.068, 301.107], "inten": [1.0, 0.8, 0.5]},
            {"mol_id": 2, "lib": "enveda-np-examples", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
             "mz": [139.055, 178.068, 301.107], "inten": [0.9, 0.7, 0.6]},
        ],
    )
    rstore = _make_store(
        tmp_path,
        "r_enol",
        [
            {"mol_id": 42, "lib": "gnps", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
             "mz": [139.055, 178.068, 301.107], "inten": [0.95, 0.85, 0.4]},
            {"mol_id": 43, "lib": "massbank", "mode": "positive", "adduct": "[M+H]+", "pmz": 301.107,
             "mz": [145.060, 190.070, 301.107], "inten": [1.0, 0.75, 0.3]},
        ],
    )
    ref_structs = pl.DataFrame(
        {
            "mol_id": [42, 43],
            "key": [keto_key, ctrl_key],
            "formula": ["C17H16O5", "C17H16O5"],
            "train_ik14s": [[keto_key, enol_key], [ctrl_key]],
        }
    )
    queries_df = pl.DataFrame({"qid": [1, 2], "spectra": [[0], [1]]})
    # Candidate slate carries ONLY the canonical keto key (both metric_key and ik14 are KETOKEYAAAAAAA!)
    cands = pl.DataFrame(
        {
            "qid": [1, 1, 2, 2],
            "metric_key": [keto_key, ctrl_key, keto_key, ctrl_key],
            "ik14": [keto_key, ctrl_key, keto_key, ctrl_key],
        }
    )

    # 1a. Baseline (no exclusions): keto owner pairs for both qid=1 and qid=2
    pairs_base, _ = build_live_c1_pairs(cands, queries_df, qstore, rstore, ref_structs, quarantine=False)
    assert set(pairs_base.select("bag_id", "key").iter_rows()) == {
        (1, keto_key), (1, ctrl_key), (2, keto_key), (2, ctrl_key),
    }

    # 1b. Global raw enol exclusion -> excludes keto owner for ALL queries in C1 pairing!
    pairs_g, _ = build_live_c1_pairs(
        cands, queries_df, qstore, rstore, ref_structs, quarantine=False, exclude_keys={enol_key}
    )
    assert set(pairs_g.select("bag_id", "key").iter_rows()) == {(1, ctrl_key), (2, ctrl_key)}

    # 1c. Per-query raw enol exclusion on qid=1 ONLY -> excludes keto owner for qid=1 while keeping qid=2!
    pairs_pq, _ = build_live_c1_pairs(
        cands, queries_df, qstore, rstore, ref_structs, quarantine=False, per_qid_exclude_keys={1: {enol_key}}
    )
    assert set(pairs_pq.select("bag_id", "key").iter_rows()) == {(1, ctrl_key), (2, keto_key), (2, ctrl_key)}

    # 1d. Direct `score_live_c1_pairs` also blocks raw enol via ref_structures.train_ik14s!
    cfg = C1BagGraphConfig(d_model=32, n_heads=2, d_ff=64, p_max=8, dropout=0.0)
    model = C1BagGraphMatcher(cfg).eval()
    scored_g = score_live_c1_pairs(
        pairs_base, qstore, rstore, model, torch.device("cpu"),
        use_fp16=False, ref_structures=ref_structs, exclude_keys={enol_key},
    )
    assert keto_key not in set(scored_g["key"].to_list())
    scored_pq = score_live_c1_pairs(
        pairs_base, qstore, rstore, model, torch.device("cpu"),
        use_fp16=False, ref_structures=ref_structs, per_qid_exclude_keys={1: {enol_key}},
    )
    assert (1, keto_key) not in set(scored_pq.select("bag_id", "key").iter_rows())
    assert (2, keto_key) in set(scored_pq.select("bag_id", "key").iter_rows())

    # 2. Live RAG `live_donors`: raw enol exclusion blocks keto owner via `train_ik14s` BEFORE donor ranking!
    hits = pl.DataFrame(
        {
            "qid": [1, 1, 2, 2],
            "mol_id": [42, 43, 42, 43],
            "lib_row": [0, 1, 0, 1],
            "sim": [0.95, 0.80, 0.95, 0.80],
        }
    )
    owners_rag = ref_structs.rename({"key": "metric_key"})
    don_g, rep_g = live_donors(
        queries_df, queries_df, hits, qstore, rstore, owners_rag, quarantine=False, exclude_keys={enol_key}
    )
    assert rep_g["excluded_donor_rows"] == 2
    assert set(don_g.select("bag_id", "key").iter_rows()) == {(1, ctrl_key), (2, ctrl_key)}

    don_pq, rep_pq = live_donors(
        queries_df, queries_df, hits, qstore, rstore, owners_rag, quarantine=False, per_qid_exclude_keys={1: {enol_key}}
    )
    assert rep_pq["excluded_donor_rows"] == 1
    assert set(don_pq.select("bag_id", "key").iter_rows()) == {(1, ctrl_key), (2, keto_key), (2, ctrl_key)}


def test_v5_canonical_key_inferred_high_res_and_precursor_window(tmp_path: Path) -> None:
    """Verify C1 v5 retrieval fixes:
    1. Canonical `key` column is preferred over raw `ik14` when `metric_key` is absent.
    2. Scans with metadata `high_res=False` but high-res m/z precision are recovered while
       true nominal/0.1-Da low-res scans are still rejected.
    3. Default `precursor_da=0.05` recovers 0.04-Da precursor matches.
    """
    from casmi.v8_unify.serve_c1_matcher import _infer_physical_high_res_kernel, build_live_c1_pairs

    qstore = _make_store(
        tmp_path,
        "q_v5",
        [
            {
                "mol_id": 1,
                "lib": "enveda-np-examples",
                "mode": "positive",
                "adduct": "[M+H]+",
                "pmz": 300.100 + PROTON,
                "ce": 20.0,
                "mz": [138.0472, 177.0615, 301.1073],
                "inten": [1.0, 0.7, 0.5],
            },
        ],
    )
    # Build ref store with 3 scans:
    # row 0: high_res=False in meta, BUT genuinely high-res m/z precision (should be RECOVERED!)
    # row 1: high_res=False in meta, AND genuinely 0.1-Da low-res (should be REJECTED!)
    # row 2: high_res=True, 0.04 Da precursor offset (should be RECOVERED under default precursor_da=0.05!)
    rstore = _make_store(
        tmp_path,
        "r_v5",
        [
            {
                "mol_id": 10,
                "lib": "riken",
                "mode": "positive",
                "adduct": "[M+H]+",
                "pmz": 300.100 + PROTON,
                "ce": 20.0,
                "mz": [138.0472, 177.0615, 215.0834, 301.1073],
                "inten": [1.0, 0.7, 0.4, 0.5],
            },
            {
                "mol_id": 20,
                "lib": "massbank",
                "mode": "positive",
                "adduct": "[M+H]+",
                "pmz": 300.100 + PROTON,
                "ce": 20.0,
                "mz": [138.0, 177.1, 215.1, 301.1],
                "inten": [1.0, 0.7, 0.4, 0.5],
            },
            {
                "mol_id": 30,
                "lib": "gnps",
                "mode": "positive",
                "adduct": "[M+H]+",
                "pmz": 300.140 + PROTON,
                "ce": 20.0,
                "mz": [138.0472, 177.0615, 301.1473],
                "inten": [1.0, 0.7, 0.5],
            },
            {
                "mol_id": 40,
                "lib": "mona",
                "mode": "positive",
                "adduct": "[M+H]+",
                "pmz": 300.100 + PROTON,
                "ce": 20.0,
                # Unit-spaced spectrum with constant +0.04 Da shift (`k + 0.04`): MUST be rejected!
                "mz": [100.04, 101.04, 150.04, 200.04],
                "inten": [1.0, 0.8, 0.6, 0.5],
            },
        ],
    )
    # Mark rows 0, 1, 3 as high_res=False in rstore.meta
    rstore.meta = rstore.meta.with_columns(
        pl.Series("high_res", [False, False, True, False], dtype=pl.Boolean)
    )
    inferred = _infer_physical_high_res_kernel(
        np.array([0, 1, 2, 3], dtype=np.int64),
        np.asarray(rstore.mz, dtype=np.float32),
        np.asarray(rstore.peak_off, dtype=np.int64),
    )
    assert inferred.tolist() == [True, False, True, False]

    ref_structs = pl.DataFrame(
        {
            "mol_id": [10, 20, 30, 40],
            "key": ["CANONKEYAAAAAA", "LOWRESKEYBBBBB", "OFFSETKEYCCCCC", "SHIFTUNITDDDDD"],
        }
    )
    # Candidates table has `key` + `ik14` (NO `metric_key` column — reproduces lists_s3 bug!)
    cands = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1],
            "key": ["CANONKEYAAAAAA", "LOWRESKEYBBBBB", "OFFSETKEYCCCCC", "SHIFTUNITDDDDD"],
            "ik14": ["RAWTAUTOMERAAA", "LOWRESKEYBBBBB", "OFFSETKEYCCCCC", "SHIFTUNITDDDDD"],
        }
    )
    queries_df = pl.DataFrame({"qid": [1], "spectra": [[0]]})
    pairs, _ = build_live_c1_pairs(
        cands, queries_df, qstore, rstore, ref_structs, quarantine=False, exclude_same_lib=True
    )
    paired_keys = set(pairs["key"].to_list())
    assert "CANONKEYAAAAAA" in paired_keys
    assert "OFFSETKEYCCCCC" in paired_keys
    assert "LOWRESKEYBBBBB" not in paired_keys
    assert "SHIFTUNITDDDDD" not in paired_keys


def test_v5_default_full_store_quarantine_above_50k_and_optin_active_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `build_live_c1_pairs` ALWAYS runs full-store quarantine by default even when `len(query_store) > 50,000`,
    and only restricts to active query-bag scans when `quarantine_active_only=True` is explicitly passed.
    """
    import casmi.v8_unify.serve_c1_matcher as scm

    qstore = _make_store(
        tmp_path,
        "q_big",
        [
            {
                "mol_id": 1,
                "lib": "enveda-np-examples",
                "mode": "positive",
                "adduct": "[M+H]+",
                "pmz": 300.100 + PROTON,
                "ce": 20.0,
                "mz": [138.0472, 177.0615, 301.1073],
                "inten": [1.0, 0.7, 0.5],
            },
        ],
    )
    rstore = _make_store(
        tmp_path,
        "r_big",
        [
            {
                "mol_id": 10,
                "lib": "gnps",
                "mode": "positive",
                "adduct": "[M+H]+",
                "pmz": 300.100 + PROTON,
                "ce": 20.0,
                "mz": [138.0472, 177.0615, 301.1073],
                "inten": [1.0, 0.7, 0.5],
            },
        ],
    )
    ref_structs = pl.DataFrame({"mol_id": [10], "key": ["CANONKEYAAAAAA"]})
    cands = pl.DataFrame({"qid": [1], "metric_key": ["CANONKEYAAAAAA"]})
    queries_df = pl.DataFrame({"qid": [1], "spectra": [[0]]})

    # Simulate a >50k query store via lightweight wrapper
    class _BigStoreProxy:
        def __init__(self, inner):
            self._inner = inner

        def __len__(self) -> int:
            return 60_005

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    seen_lens: list[int] = []

    def _fake_quarantine(_qs, _rs, all_q, used_r):
        seen_lens.append(len(all_q))
        return np.asarray(used_r, dtype=np.int64)

    monkeypatch.setattr(scm, "quarantine_donors", _fake_quarantine)

    # Default (`quarantine_active_only=False`): full-store quarantine across all 60,005 rows!
    pairs_default, stats_default = scm.build_live_c1_pairs(
        cands, queries_df, _BigStoreProxy(qstore), rstore, ref_structs, quarantine=True  # type: ignore[arg-type]
    )
    assert seen_lens[-1] == 60_005
    assert pairs_default.is_empty()
    assert stats_default["n_quarantined"] == 1

    # Explicit opt-in (`quarantine_active_only=True`): restricts to active query-bag scans (len=1)
    pairs_opt, _ = scm.build_live_c1_pairs(
        cands, queries_df, _BigStoreProxy(qstore), rstore, ref_structs, quarantine=True, quarantine_active_only=True  # type: ignore[arg-type]
    )
    assert seen_lens[-1] == 1
    assert pairs_opt.is_empty()


def test_v5_pinned_64char_h2_embargo_digests() -> None:
    """Verify full 64-char SHA-256 constants are pinned in both training & scoring scripts."""
    import ast

    root = Path(__file__).resolve().parents[2]
    digests = {}
    for rel in ("scripts/c1_matcher/score_v5_slates.py", "scripts/c1_matcher/train_eval_bag_graph.py"):
        tree = ast.parse((root / rel).read_text())
        vals = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                nm = node.targets[0].id
                if nm in ("PINNED_LIB2_STRUCTURES_SHA256", "PINNED_H2_EMBARGO_MASK_SHA256") and isinstance(node.value, ast.Constant):
                    vals[nm] = str(node.value.value)
        assert len(vals.get("PINNED_LIB2_STRUCTURES_SHA256", "")) == 64
        assert len(vals.get("PINNED_H2_EMBARGO_MASK_SHA256", "")) == 64
        digests[rel] = vals
    assert digests["scripts/c1_matcher/score_v5_slates.py"] == digests["scripts/c1_matcher/train_eval_bag_graph.py"]


def test_v6_similarity_guided_scan_selection_and_invariance() -> None:
    """v6 similarity-guided stratified selection locks in top-k_best scans and is strictly permutation-invariant."""
    from casmi.isoformer.c1_bag_graph import select_matched_stratified_scans

    n = 30
    sids = np.arange(100, 100 + n, dtype=np.int64)
    pols = np.ones(n, dtype=np.int8)
    aks = np.zeros(n, dtype=np.int8)
    ces = np.linspace(10.0, 80.0, n, dtype=np.float32)
    scores = np.full(n, 0.25, dtype=np.float64)
    counts = np.full(n, 5, dtype=np.int64)
    # Plant 4 high-similarity scans at arbitrary positions
    best_idx = [3, 11, 19, 27]
    for k, idx in enumerate(best_idx):
        scores[idx] = 0.90 + 0.02 * k
        counts[idx] = 25 + k

    sel1 = select_matched_stratified_scans(sids, pols, aks, ces, scores, counts, max_scans=12, k_best=6)
    assert len(sel1) == 12
    for idx in best_idx:
        assert int(sids[idx]) in set(sel1.tolist()), "Top-scoring ref scan must NEVER be dropped!"

    # Strictly permutation-invariant w.r.t. input order
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    sel2 = select_matched_stratified_scans(
        sids[perm], pols[perm], aks[perm], ces[perm], scores[perm], counts[perm], max_scans=12, k_best=6
    )
    assert np.array_equal(sel1, sel2)


def test_v6_sub_ppm_coherence_under_systematic_drift(tmp_path: Path) -> None:
    """v6 _compute_pair_v6_extra_kernel detects tight sub-ppm coherence even under +10 ppm systematic drift."""
    from casmi.isoformer.c1_bag_graph import (
        SCAN_PEAK_DIM_V6,
        _compute_pair_v6_extra_kernel,
    )

    pmz = 400.2000 + PROTON
    base_mzs = np.array([120.0450, 165.0700, 210.0950, 255.1200, 310.1450], dtype=np.float64)
    intens = np.array([1.0, 0.8, 0.6, 0.4, 0.2], dtype=np.float32)
    # Scan 0: reference; Scan 1: +10 ppm systematic offset; Scan 2: random +/- 12 ppm scatter
    shifted_mzs = base_mzs * (1.0 + 10.0e-6)
    noisy_mzs = base_mzs * (1.0 + np.array([-15e-6, -7e-6, 0.0, 8e-6, 16e-6]))

    store = _make_store(
        tmp_path,
        "v6_ppm",
        [
            {"mol_id": 1, "pmz": pmz, "ce": 20.0, "mz": base_mzs.tolist(), "inten": intens.tolist()},
            {"mol_id": 1, "pmz": pmz, "ce": 20.0, "mz": shifted_mzs.tolist(), "inten": intens.tolist()},
            {"mol_id": 2, "pmz": pmz, "ce": 20.0, "mz": noisy_mzs.tolist(), "inten": intens.tolist()},
        ],
    )
    mz_idf = np.full(40000, 0.8, dtype=np.float32)
    nl_idf = np.full(40000, 0.8, dtype=np.float32)
    s_feat, s_mz, s_nl, s_mask, s_ctx, _, _, _ = extract_scans_v4(
        np.array([0, 1, 2], dtype=np.int64), store, mz_idf, nl_idf, p_max=16, scan_peak_dim=SCAN_PEAK_DIM_V6
    )
    assert s_feat.shape == (3, 16, SCAN_PEAK_DIM_V6)

    ex = _compute_pair_v6_extra_kernel(
        np.array([1, 2], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
        np.zeros(2, dtype=np.float32),
        np.ones(2, dtype=np.bool_),
        s_mz, s_nl, s_feat, s_mask, s_ctx,
        s_mz, s_nl, s_feat, s_mask, s_ctx,
    )
    assert ex.shape == (2, 14)
    # Pair 0 (+10 ppm systematic drift) has near-1.0 drift-corrected coherence; Pair 1 (random scatter) is low!
    assert float(ex[0, 7]) > 0.90, f"Expected high sub-ppm coherence under systematic drift, got {ex[0, 7]}"
    assert float(ex[1, 7]) < 0.25, f"Expected low sub-ppm coherence under random scatter, got {ex[1, 7]}"


def test_v6_end_to_end_scoring_invariance_and_zero_floor(tmp_path: Path) -> None:
    """C1 Matcher v6: finite outputs, M=1 comp==marg, ZERO_MATCH_FLOOR on 0-peak decoys, 0.0 ULP scan/peak invariance."""
    pmz = 300.1000 + PROTON
    q_mzs = [110.0500, 155.0750, 210.1000, 260.1250]
    q_ins = [0.9, 1.0, 0.6, 0.4]
    store = _make_store(
        tmp_path,
        "v6_e2e",
        [
            {"mol_id": 1, "pmz": pmz, "ce": 20.0, "mz": q_mzs, "inten": q_ins},
            {"mol_id": 1, "pmz": pmz, "ce": 40.0, "mz": q_mzs[::-1], "inten": [0.5, 0.8, 1.0, 0.3]},
            {"mol_id": 2, "pmz": pmz, "ce": 20.0, "mz": [110.0502, 155.0751, 210.1003, 260.1252], "inten": [0.8, 1.0, 0.5, 0.4]},
            {"mol_id": 3, "pmz": pmz, "ce": 20.0, "mz": [95.0100, 141.0300, 189.0500], "inten": [1.0, 0.7, 0.5]},
        ],
    )
    ref_structs = pl.DataFrame(
        {
            "mol_id": [2, 3],
            "key": ["KEYMATCHAAAAAA", "KEYZEROBBBBBBB"],
            "formula": ["C16H20N2O4", "C16H20N2O4"],
            "mass": [300.1000, 300.1000],
        }
    )
    pairs = pl.DataFrame(
        {
            "bag_id": [1, 1, 1, 1],
            "row": [0, 0, 1, 1],
            "key": ["KEYMATCHAAAAAA", "KEYMATCHAAAAAA", "KEYZEROBBBBBBB", "KEYZEROBBBBBBB"],
            "query_row": [0, 1, 0, 1],
            "lib_row": [2, 2, 3, 3],
        }
    )
    cfg = C1BagGraphConfig.v6(d_model=64, n_heads=4, d_ff=128, p_max=16)
    torch.manual_seed(7)
    model = C1BagGraphMatcher(cfg).eval()
    dev = torch.device("cpu")

    out1 = score_candidate_pairs_bag_graph(pairs, store, store, model, dev, ref_structures=ref_structs, use_fp16=False)
    out2 = score_candidate_pairs_bag_graph(pairs.reverse(), store, store, model, dev, ref_structures=ref_structs, use_fp16=False)

    assert out1.height == 2
    r_match = out1.filter(pl.col("key") == "KEYMATCHAAAAAA")
    r_zero = out1.filter(pl.col("key") == "KEYZEROBBBBBBB")
    # 0-matched-peak decoy strictly floored
    assert float(r_zero["c1_prob"][0]) == 0.0
    assert float(r_zero["c1_logit"][0]) == ZERO_MATCH_FLOOR
    # Sole active candidate: comp_logit == marg_logit
    assert abs(float(r_match["c1_logit"][0]) - float(r_match["c1_marg_logit"][0])) < 1e-5
    # Exact 0.0 ULP invariance to pair row permutation
    assert float(out1.filter(pl.col("key") == "KEYMATCHAAAAAA")["c1_logit"][0]) == float(
        out2.filter(pl.col("key") == "KEYMATCHAAAAAA")["c1_logit"][0]
    )

    # Checkpoint round-trip via load_c1_matcher_checkpoint
    ckpt_p = tmp_path / "v6_test.pt"
    torch.save({"cfg": cfg.to_dict(), "state_dict": model.state_dict()}, ckpt_p)
    loaded, meta = load_c1_matcher_checkpoint(ckpt_p, dev)
    assert meta["arch_version"] == 6
    out3 = score_candidate_pairs_bag_graph(pairs, store, store, loaded, dev, ref_structures=ref_structs, use_fp16=False)
    assert float(out3.filter(pl.col("key") == "KEYMATCHAAAAAA")["c1_logit"][0]) == float(r_match["c1_logit"][0])


def test_p1_h2_alias_closure_rejects_train_ik14s_and_canonical_smiles() -> None:
    """P1 #1: fixed-point filter_h2_alias_closure rejects 3-owner chains (A -> B -> C) via metric_keys & train_ik14s."""
    from casmi.v8_unify.serve_c1_matcher import filter_h2_alias_closure

    # 3-owner chain:
    # Row 0 (masked H2): tautomer A of 2-pyridone ("O=c1cccc[nH]1")
    # Row 1 (unmasked!): tautomer B ("Oc1ccccn1", shares canonical metric_key with Row 0) + introduces alias "BRIDGEKEYYYYYY"
    # Row 2 (unmasked!): different SMILES ("CCO"), NO direct hit to Row 0, but train_ik14s hits "BRIDGEKEYYYYYY" from Row 1!
    # Row 3 (unmasked!): clean molecule ("c1ccccc1") -> MUST survive!
    st = pl.DataFrame(
        {
            "mol_id": [0, 1, 2, 3],
            "key": ["H2MASKEDKEYAAA", "FAKEALTKEYBBBB", "CHAIN3KEYCCCCC", "CLEANBENZENEDD"],
            "smiles": ["O=c1cccc[nH]1", "Oc1ccccn1", "CCO", "c1ccccc1"],
            "train_ik14s": [
                ["H2MASKEDKEYAAA"],
                ["FAKEALTKEYBBBB", "BRIDGEKEYYYYYY"],
                ["BRIDGEKEYYYYYY"],
                ["CLEANBENZENEDD"],
            ],
        }
    )
    h2_drop = np.array([True, False, False, False], dtype=np.bool_)
    clean, h2_keys, h2_mids, stats = filter_h2_alias_closure(st, h2_drop, workers=1)
    assert stats["h2_alias_closure_leak_check"] == 0
    assert stats["n_alias_dropped_post_mask"] == 2
    assert clean["mol_id"].to_list() == [3]
    assert {0, 1, 2}.issubset(h2_mids)
    assert "BRIDGEKEYYYYYY" in h2_keys


def test_p1_same_precursor_derangement_swapguard(tmp_path: Path) -> None:
    """P1 #2: derangement swaps within 0.05 Da, rejects overlapping scan sets ([0,1] vs [0,2]), and separates matched vs fallback."""
    from casmi.v8_unify.serve_c1_matcher import build_same_precursor_derangement

    store = _make_store(
        tmp_path,
        "sg_derange",
        [
            {"mol_id": 0, "pmz": 300.100 + PROTON, "mz": [100.0, 200.0], "inten": [1.0, 0.5]},
            {"mol_id": 1, "pmz": 300.105 + PROTON, "mz": [105.0, 205.0], "inten": [1.0, 0.5]},
            {"mol_id": 2, "pmz": 300.110 + PROTON, "mz": [110.0, 210.0], "inten": [1.0, 0.5]},
            {"mol_id": 3, "pmz": 300.115 + PROTON, "mz": [115.0, 215.0], "inten": [1.0, 0.5]},
            {"mol_id": 4, "pmz": 500.200 + PROTON, "mz": [150.0, 250.0], "inten": [1.0, 0.5]},
            {"mol_id": 5, "pmz": 700.300 + PROTON, "mz": [160.0, 260.0], "inten": [1.0, 0.5]},
        ],
    )
    # Bag 10 ([0, 1]) & Bag 11 ([0, 2]) OVERLAP on scan 0 -> MUST NOT be paired with each other!
    # Bag 20 ([3]) is disjoint and within 0.05 Da -> pairs with Bag 10 (matched!);
    # Bag 11 ([0, 2]) has no disjoint 0.05 Da partner left -> fallback alongside isolated 30 & 40!
    bags = pl.DataFrame(
        {"bag_id": [10, 11, 20, 30, 40], "spectra": [[0, 1], [0, 2], [3], [4], [5]]}
    )
    perm, stats = build_same_precursor_derangement(bags, store, id_col="bag_id", precursor_da=0.05)
    assert stats["n_fixed_points"] == 0
    assert stats["n_same_precursor_deranged"] == 2
    assert stats["n_unmatched_fallback"] == 3
    matched_df = perm.filter(pl.col("sg_matched_precursor"))
    assert matched_df.height == 2
    orig_map = {int(b): set(int(x) for x in s) for b, s in bags.iter_rows()}
    for bid, new_sps in matched_df.select("bag_id", "spectra").iter_rows():
        assert orig_map[int(bid)].isdisjoint(set(int(x) for x in new_sps)), (
            "Matched derangement must have strictly disjoint scan sets!"
        )
        orig_r = min(orig_map[int(bid)])
        assert abs(float(store.precursor_mz[orig_r]) - float(store.precursor_mz[new_sps[0]])) <= 0.05


def test_p1_equal_intensity_peak_cap_zero_ulp_invariance(tmp_path: Path) -> None:
    """P1 #4a: Equal-intensity peaks at the p_max cap are tie-broken deterministically by m/z (0.0 ULP invariant)."""
    from casmi.isoformer.c1_bag_graph import SCAN_PEAK_DIM_V6

    pmz = 400.200 + PROTON
    # 5 fragment peaks, 3 tied at intensity 0.50, p_max=4 (so cap splits the 3-way tie!)
    mzs_fwd = [110.0500, 150.0700, 200.0900, 250.1100, 300.1300]
    ins_fwd = [1.00, 0.80, 0.50, 0.50, 0.50]
    store = _make_store(
        tmp_path,
        "tie_cap",
        [
            {"mol_id": 1, "pmz": pmz, "ce": 20.0, "mz": mzs_fwd, "inten": ins_fwd},
            {"mol_id": 1, "pmz": pmz, "ce": 20.0, "mz": mzs_fwd[::-1], "inten": ins_fwd[::-1]},
        ],
    )
    mz_idf = np.full(40000, 0.8, dtype=np.float32)
    nl_idf = np.full(40000, 0.8, dtype=np.float32)
    feat, mz, nl, mask, ctx, _, _, _ = extract_scans_v4(
        np.array([0, 1], dtype=np.int64), store, mz_idf, nl_idf, p_max=4, scan_peak_dim=SCAN_PEAK_DIM_V6
    )
    assert np.array_equal(mz[0], mz[1]), f"Peak m/z differed under reversal: {mz[0]} vs {mz[1]}"
    assert np.array_equal(feat[0], feat[1]), "Peak features differed under equal-intensity reversal!"
    assert np.array_equal(mask[0], mask[1])
    assert np.array_equal(ctx[0], ctx[1])


def test_p1_v6_pure_stratified_parity_no_match_cherrypicking(tmp_path: Path) -> None:
    """P1 #3: v6 serving & uncapped multi-scan calibration (10 q-scans > s_q_max=8, 14 r-scans > s_r_max=12) match 0.0 ULP."""
    pmz = 350.150 + PROTON
    # 10 query scans (> s_q_max=8) + 14 ref scans (> s_r_max=12)
    scans = []
    for qi in range(10):
        scans.append({"mol_id": 0, "pmz": pmz, "ce": 12.0 + 6.0 * qi, "mz": [120.05, 180.08, 240.11], "inten": [1.0, 0.8, 0.6]})
    for ri in range(14):
        mzs = [120.05, 180.08, 240.11] if ri == 13 else [120.05, 130.0 + ri, 210.0 + ri]
        scans.append({"mol_id": 1, "pmz": pmz, "ce": 10.0 + 5.0 * ri, "mz": mzs, "inten": [1.0, 0.7, 0.5]})
    store = _make_store(tmp_path, "v6_parity", scans)
    ref_structs = pl.DataFrame({"mol_id": [1], "key": ["PARITYKEYAAAAA"], "formula": ["C20H22N2O4"], "mass": [350.15]})
    q_all = list(range(10))
    r_all = list(range(10, 24))
    pairs = pl.DataFrame(
        {
            "bag_id": [1] * (len(q_all) * len(r_all)),
            "row": [0] * (len(q_all) * len(r_all)),
            "key": ["PARITYKEYAAAAA"] * (len(q_all) * len(r_all)),
            "query_row": [q for q in q_all for _ in r_all],
            "lib_row": [r for _ in q_all for r in r_all],
        }
    )
    # Pre-stratify BOTH query (8) & ref (12) using select_stratified_scans
    sel_q8 = select_stratified_scans(
        np.asarray(q_all, dtype=np.int64), np.ones(10, dtype=np.int8), np.zeros(10, dtype=np.int8),
        np.array([12.0 + 6.0 * qi for qi in range(10)], dtype=np.float32), 8
    )
    sel_r12 = select_stratified_scans(
        np.asarray(r_all, dtype=np.int64), np.ones(14, dtype=np.int8), np.zeros(14, dtype=np.int8),
        np.array([10.0 + 5.0 * ri for ri in range(14)], dtype=np.float32), 12
    )
    pairs_pre = pairs.filter(pl.col("query_row").is_in(sel_q8.tolist()) & pl.col("lib_row").is_in(sel_r12.tolist()))

    cfg = C1BagGraphConfig.v6(d_model=64, n_heads=4, d_ff=128, p_max=16)
    torch.manual_seed(11)
    model = C1BagGraphMatcher(cfg).eval()
    dev = torch.device("cpu")
    out_full = score_candidate_pairs_bag_graph(pairs, store, store, model, dev, ref_structures=ref_structs, use_fp16=False)
    out_pre = score_candidate_pairs_bag_graph(pairs_pre, store, store, model, dev, ref_structures=ref_structs, use_fp16=False)
    # Exact 0.0 ULP equality on uncapped multi-scan query (10->8) x ref (14->12) bag!
    assert float(out_full["c1_logit"][0]) == float(out_pre["c1_logit"][0])


def test_p1_quarantine_active_only_uses_full_queries_df(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 #4b: quarantine_active_only=True quarantines against ALL scans in queries_df, not just candidate-filtered rows."""
    import casmi.v8_unify.serve_c1_matcher as scm

    qstore = _make_store(
        tmp_path,
        "q_full_df",
        [
            {"mol_id": 0, "lib": "qlib", "pmz": 300.100 + PROTON, "ce": 20.0, "mz": [138.0472, 177.0615], "inten": [1.0, 0.7]},
            {"mol_id": 1, "lib": "qlib", "pmz": 450.200 + PROTON, "ce": 20.0, "mz": [199.0512, 240.0815], "inten": [1.0, 0.7]},
        ],
    )
    rstore = _make_store(
        tmp_path,
        "r_full_df",
        [{"mol_id": 10, "lib": "rlib", "pmz": 300.100 + PROTON, "ce": 20.0, "mz": [138.0472, 177.0615], "inten": [1.0, 0.7]}],
    )
    ref_structs = pl.DataFrame({"mol_id": [10], "key": ["CANONKEYAAAAAA"]})
    # Only qid=1 has a candidate, while qid=2 is also in queries_df (scan row 1)
    cands = pl.DataFrame({"qid": [1], "metric_key": ["CANONKEYAAAAAA"]})
    queries_df = pl.DataFrame({"qid": [1, 2], "spectra": [[0], [1]]})

    seen_q: list[list[int]] = []

    def _fake_q(_qs, _rs, all_q, used_r):
        seen_q.append(sorted(int(x) for x in all_q.tolist()))
        return np.zeros(0, dtype=np.int64)

    monkeypatch.setattr(scm, "quarantine_donors", _fake_q)
    scm.build_live_c1_pairs(
        cands, queries_df, qstore, rstore, ref_structs, quarantine=True, quarantine_active_only=True
    )
    assert seen_q[-1] == [0, 1], f"Expected full queries_df scan rows [0, 1], got {seen_q[-1]}"


def test_p1_same_adduct_dimer_pair_parity_serving_and_calibration(tmp_path: Path) -> None:
    """P1 #3b: Same-adduct dimer ([2M+H]+, neutral_mass=NaN, |pmz_q - pmz_r| <= 0.05) matches identically in serving & calib."""
    import sys

    from casmi.v8_unify.serve_c1_matcher import build_live_c1_pairs

    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    from scripts.c1_matcher.train_eval_bag_graph import _build_calib_compatible_pairs

    # [2M+H]+ dimer has n_mol=2 -> monomer neutral_mass is NaN/None; same-adduct |pmz_q - pmz_r| = 0.02 <= 0.05
    store = _make_store(
        tmp_path,
        "dimer_parity",
        [
            {"mol_id": 10, "lib": "qlib", "adduct": "[2M+H]+", "pmz": 601.200, "mz": [150.05, 301.10], "inten": [1.0, 0.8]},
            {"mol_id": 10, "lib": "rlib", "adduct": "[2M+H]+", "pmz": 601.220, "mz": [150.05, 301.10], "inten": [0.9, 1.0]},
            {"mol_id": 10, "lib": "rlib", "adduct": "[2M+H]+", "pmz": 601.500, "mz": [150.05, 301.10], "inten": [0.9, 1.0]},
        ],
    )
    ref_structs = pl.DataFrame({"mol_id": [10], "key": ["DIMERKEYAAAAAA"]})
    cands = pl.DataFrame({"qid": [1], "metric_key": ["DIMERKEYAAAAAA"]})
    queries_df = pl.DataFrame({"qid": [1], "spectra": [[0]]})

    serve_pairs, _ = build_live_c1_pairs(
        cands, queries_df, store, store, ref_structs, precursor_da=0.05, quarantine=False, exclude_same_lib=True
    )
    assert serve_pairs.height == 1
    assert serve_pairs.select("query_row", "lib_row").to_dicts() == [{"query_row": 0, "lib_row": 1}]

    val_groups = pl.DataFrame({"key": ["DIMERKEYAAAAAA"], "lib_canon": ["qlib"], "spectra": [[0]]})
    clean_ref = pl.DataFrame({"spec_row": [0, 1, 2], "key": ["DIMERKEYAAAAAA"] * 3, "lib_canon": ["qlib", "rlib", "rlib"]})
    cal_pairs, _ = _build_calib_compatible_pairs(
        val_groups,
        clean_ref,
        store,
        np.array([0, 1, 2], dtype=np.int64),
        absent_keys=set(),
        precursor_da=0.05,
        rng=np.random.default_rng(0),
    )
    assert cal_pairs.height == 1
    assert cal_pairs.select("query_row", "lib_row").to_dicts() == [{"query_row": 0, "lib_row": 1}]


def test_p1_calib_filter_before_35_key_cap_no_eviction_by_incompatible_rivals(tmp_path: Path) -> None:
    """P1: Filtering runs BEFORE the 35-key cap so 100 incompatible 300 Da rivals in a [200, 400] Da span never evict 200/400 Da keys."""
    import sys

    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    from scripts.c1_matcher.train_eval_bag_graph import _build_calib_compatible_pairs

    # Query bag spans neutral masses 200 Da and 400 Da; 100 incompatible rivals sit at 300 Da;
    # two compatible non-truth candidates sit at 200 Da and 400 Da.
    scans = [
        {"mol_id": 0, "lib": "qlib", "adduct": "[M+H]+", "pmz": 200.100 + PROTON, "mz": [100.05, 150.08], "inten": [1.0, 0.7]},
        {"mol_id": 0, "lib": "qlib", "adduct": "[M+H]+", "pmz": 400.200 + PROTON, "mz": [120.05, 250.10], "inten": [1.0, 0.7]},
        {"mol_id": 1, "lib": "rlib", "adduct": "[M+H]+", "pmz": 200.100 + PROTON, "mz": [100.05, 150.08], "inten": [1.0, 0.7]},
        {"mol_id": 2, "lib": "rlib", "adduct": "[M+H]+", "pmz": 400.200 + PROTON, "mz": [120.05, 250.10], "inten": [1.0, 0.7]},
    ]
    ref_rows = [2, 3]
    ref_keys = ["COMPAT200AAAAA", "COMPAT400AAAAA"]
    ref_libs = ["rlib", "rlib"]
    for i in range(100):
        scans.append(
            {
                "mol_id": 100 + i,
                "lib": "rlib",
                "adduct": "[M+H]+",
                "pmz": 300.150 + PROTON,
                "mz": [110.05, 210.09],
                "inten": [1.0, 0.6],
            }
        )
        ref_rows.append(4 + i)
        ref_keys.append(f"RIVAL{i:09d}")
        ref_libs.append("rlib")

    store = _make_store(tmp_path, "calib_35cap_span", scans)
    val_groups = pl.DataFrame({"key": ["QUERYBAGAAAAAA"], "lib_canon": ["qlib"], "spectra": [[0, 1]]})
    clean_ref = pl.DataFrame({"spec_row": ref_rows, "key": ref_keys, "lib_canon": ref_libs})
    cal_pairs, _ = _build_calib_compatible_pairs(
        val_groups,
        clean_ref,
        store,
        np.arange(len(scans), dtype=np.int64),
        absent_keys={"QUERYBAGAAAAAA"},
        precursor_da=0.05,
        rng=np.random.default_rng(42),
    )
    assert set(cal_pairs["key"].to_list()) == {"COMPAT200AAAAA", "COMPAT400AAAAA"}
    assert cal_pairs.select("query_row", "lib_row").sort(["query_row", "lib_row"]).to_dicts() == [
        {"query_row": 0, "lib_row": 2},
        {"query_row": 1, "lib_row": 3},
    ]

