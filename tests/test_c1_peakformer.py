"""Unit tests for C1PeakFormer (SpecDenoise ABC, bi-directional peak-set cross-attention, within-bag competition)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.isoformer.c1_matcher import ZERO_MATCH_FLOOR
from casmi.isoformer.c1_peakformer import (
    C1PeakFormer,
    C1PeakFormerConfig,
    _compute_pairwise_mass_features,
    compute_compat_match_fracs_v2,
    extract_denoised_scan_peaks,
    score_candidate_pairs_peakformer,
)
from casmi.spectra import SpectrumStore


def _make_tiny_store(tmp_path: Path, scans: list[dict]) -> SpectrumStore:
    out = tmp_path / "tiny_store"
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
    np.save(out / "ce.npy", np.array([float(sc.get("ce", 20.0)) for sc in scans], dtype=np.float32))
    meta = pl.DataFrame(
        {
            "spec_row": np.arange(n, dtype=np.int64),
            "spec_id": [f"S{i}" for i in range(n)],
            "mol_id": np.array([int(sc.get("mol_id", i)) for i, sc in enumerate(scans)], dtype=np.int64),
            "precursor_mz": np.array([float(sc["pmz"]) for sc in scans], dtype=np.float64),
            "adduct_id": np.array([adduct_idx[a] for a in adducts], dtype=np.int16),
            "lib_id": np.zeros(n, dtype=np.int8),
            "domain_id": np.zeros(n, dtype=np.int8),
            "mode": [str(sc.get("mode", "pos")) for sc in scans],
            "adduct": adducts,
            "lib": [str(sc.get("lib", "test")) for sc in scans],
            "high_res": [True] * n,
        }
    )
    meta.write_parquet(out / "meta.parquet")
    return SpectrumStore(out)


def test_param_budget_and_fp16_finiteness() -> None:
    cfg = C1PeakFormerConfig()
    model = C1PeakFormer(cfg).eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert 900_000 <= n_params <= 1_600_000, f"Unexpected param count: {n_params}"

    # Verify FP16/BF16 finiteness including empty scan & zero-match candidate
    bs = 4
    p = cfg.p_max
    q_feat = torch.randn(bs, p, cfg.peak_in_dim)
    r_feat = torch.randn(bs, p, cfg.peak_in_dim)
    q_mz = torch.rand(bs, p) * 400.0 + 50.0
    r_mz = torch.rand(bs, p) * 400.0 + 50.0
    q_nl = (500.0 - q_mz).clamp_min(0.0)
    r_nl = (500.0 - r_mz).clamp_min(0.0)
    q_mask = torch.zeros(bs, p, dtype=torch.bool)
    r_mask = torch.zeros(bs, p, dtype=torch.bool)
    q_mask[:3, :10] = True
    r_mask[:3, :12] = True
    # Row 3 has 0 valid peaks in both Q and R (empty scan edge case)
    delta_car = torch.zeros(bs)
    has_car = torch.zeros(bs, dtype=torch.bool)
    pair_ctx = torch.randn(bs, cfg.pair_ctx_dim)

    with torch.no_grad():
        qe = model.encode_scans(q_feat, q_mask)
        re = model.encode_scans(r_feat, r_mask)
        pe, plog = model.encode_scan_pairs(qe, q_mz, q_nl, q_mask, re, r_mz, r_nl, r_mask, delta_car, has_car, pair_ctx)
        assert torch.isfinite(qe).all()
        assert torch.isfinite(re).all()
        assert torch.isfinite(pe).all()
        assert torch.isfinite(plog).all()
        assert float(qe[3].abs().max()) == 0.0

        # BF16 check on CPU (always available)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            qe_b = model.encode_scans(q_feat, q_mask)
            re_b = model.encode_scans(r_feat, r_mask)
            pe_b, pl_b = model.encode_scan_pairs(
                qe_b, q_mz, q_nl, q_mask, re_b, r_mz, r_nl, r_mask, delta_car, has_car, pair_ctx
            )
        assert torch.isfinite(pe_b).all()
        assert torch.isfinite(pl_b).all()


def test_specdenoise_abc_filtering_and_precursor_token(tmp_path: Path) -> None:
    # pmz = 301.107:
    #  - 100.050: valid fragment
    #  - 150.080: valid fragment
    #  - 150.500: forbidden mass-defect electronic noise (frac=0.50, max_pos=0.208, 1-max_neg=0.802) -> Filter C drops!
    #  - 300.900: precursor ringing (|mz - pmz| = 0.207 in (0.05, 0.55)) -> Filter A drops!
    #  - 301.107: true precursor survival peak (|mz - pmz| = 0.0 <= 0.05) -> KEPT as is_precursor=1.0!
    #  - 302.110: C13 above-precursor isotope (mz > pmz + 0.45) -> Filter B drops!
    store = _make_tiny_store(
        tmp_path,
        [
            {
                "pmz": 301.107,
                "mz": [100.050, 150.080, 150.500, 300.900, 301.107, 302.110],
                "inten": [0.5, 1.0, 0.9, 0.8, 0.7, 0.6],
            }
        ],
    )
    feat, mz, nl, mask = extract_denoised_scan_peaks(np.array([0], dtype=np.int64), store, p_max=16)
    kept_mzs = np.sort(mz[0, mask[0]])
    assert len(kept_mzs) == 3, f"Expected 3 kept peaks, got {kept_mzs}"
    assert np.allclose(kept_mzs, [100.050, 150.080, 301.107], atol=1e-3)
    # Exactly 1 precursor token with is_precursor=1.0 and nl=0.0
    is_prec = feat[0, mask[0], 4]
    assert int((is_prec > 0.5).sum()) == 1
    prec_pos = int(np.flatnonzero(is_prec > 0.5)[0])
    assert abs(float(mz[0, prec_pos]) - 301.107) < 1e-3
    assert abs(float(nl[0, prec_pos])) < 1e-6


def test_peak_set_and_bag_permutation_invariance() -> None:
    torch.manual_seed(42)
    cfg = C1PeakFormerConfig(d_model=64, n_heads=4, d_ff=128, dropout=0.0, p_max=16)
    model = C1PeakFormer(cfg).eval()

    bs, p = 3, 16
    q_feat = torch.randn(bs, p, cfg.peak_in_dim)
    r_feat = torch.randn(bs, p, cfg.peak_in_dim)
    q_mz = torch.rand(bs, p) * 300.0 + 50.0
    r_mz = torch.rand(bs, p) * 300.0 + 50.0
    q_nl = (400.0 - q_mz).clamp_min(0.0)
    r_nl = (400.0 - r_mz).clamp_min(0.0)
    q_mask = torch.zeros(bs, p, dtype=torch.bool)
    r_mask = torch.zeros(bs, p, dtype=torch.bool)
    q_mask[:, :9] = True
    r_mask[:, :11] = True
    dc = torch.tensor([0.0, 21.9819, -21.9819])
    hc = torch.tensor([False, True, True])
    pctx = torch.randn(bs, cfg.pair_ctx_dim)

    perm_q = torch.randperm(p)
    perm_r = torch.randperm(p)

    with torch.no_grad():
        qe1 = model.encode_scans(q_feat, q_mask)
        re1 = model.encode_scans(r_feat, r_mask)
        pe1, pl1 = model.encode_scan_pairs(qe1, q_mz, q_nl, q_mask, re1, r_mz, r_nl, r_mask, dc, hc, pctx)

        qe2 = model.encode_scans(q_feat[:, perm_q], q_mask[:, perm_q])
        re2 = model.encode_scans(r_feat[:, perm_r], r_mask[:, perm_r])
        pe2, pl2 = model.encode_scan_pairs(
            qe2, q_mz[:, perm_q], q_nl[:, perm_q], q_mask[:, perm_q],
            re2, r_mz[:, perm_r], r_nl[:, perm_r], r_mask[:, perm_r],
            dc, hc, pctx,
        )

    assert torch.allclose(pe1, pe2, atol=1e-4)
    assert torch.allclose(pl1, pl2, atol=1e-4)

    # Candidate-bag PMA permutation invariance over M scan pairs
    m = 5
    emb_m = torch.randn(2, m, cfg.d_model)
    log_m = torch.randn(2, m)
    msk_m = torch.tensor([[True, True, True, True, False], [True, True, False, False, False]])
    sp_m = torch.ones_like(msk_m)
    perm_m = torch.tensor([3, 1, 4, 0, 2])
    with torch.no_grad():
        ce1, ml1, mpl1 = model.pool_candidate_bags(emb_m, log_m, msk_m, same_pol_mask=sp_m)
        ce2, ml2, mpl2 = model.pool_candidate_bags(
            emb_m[:, perm_m], log_m[:, perm_m], msk_m[:, perm_m], same_pol_mask=sp_m[:, perm_m]
        )
    assert torch.allclose(ce1, ce2, atol=1e-4)
    assert torch.allclose(ml1, ml2, atol=1e-4)
    assert torch.allclose(mpl1, mpl2, atol=1e-4)


def test_within_bag_competition_equivariance_and_zero_match_floor() -> None:
    torch.manual_seed(7)
    cfg = C1PeakFormerConfig(d_model=64, n_heads=4, d_ff=128, dropout=0.0, p_max=16)
    model = C1PeakFormer(cfg).eval()

    bq, c = 2, 5
    cand_emb = torch.randn(bq, c, cfg.d_model)
    marg_logit = torch.tensor([[2.5, 0.4, 0.4, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR], [1.2, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR]])
    max_pl = torch.tensor([[2.1, 0.2, 0.3, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR], [1.0, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR]])
    cand_mask = torch.tensor([[True, True, True, True, False], [True, True, False, False, False]])
    has_pk = torch.tensor([[True, True, True, False, False], [True, False, False, False, False]])

    perm_c = torch.tensor([4, 2, 0, 3, 1])
    with torch.no_grad():
        out1 = model.compete_query_bags(cand_emb, marg_logit, max_pl, cand_mask, has_any_peak_match=has_pk)
        out2 = model.compete_query_bags(
            cand_emb[:, perm_c], marg_logit[:, perm_c], max_pl[:, perm_c], cand_mask[:, perm_c], has_any_peak_match=has_pk[:, perm_c]
        )

    # Exact permutation equivariance (including exact tie 0.4 == 0.4 and M=1 active row)
    assert torch.allclose(out1[:, perm_c], out2, atol=1e-4)
    # Zero-match floor strictly enforced
    assert float(out1[0, 3]) == ZERO_MATCH_FLOOR
    assert float(out1[0, 4]) == ZERO_MATCH_FLOOR
    assert float(out1[1, 1]) == ZERO_MATCH_FLOOR
    assert float(model.calibrated_prob(out1)[0, 3]) == 0.0
    assert float(model.calibrated_prob(out1)[1, 1]) == 0.0


def test_pure_competitive_suppression_invariants_and_v1_compat() -> None:
    torch.manual_seed(11)
    cfg = C1PeakFormerConfig(d_model=64, n_heads=4, d_ff=128, dropout=0.0, p_max=16, suppress_only=True)
    model = C1PeakFormer(cfg).eval()

    # Force strongly positive bias in comp_head to verify suppression can never inflate marg_logit
    with torch.no_grad():
        model.comp_head[-1].bias.fill_(5.0)

    bq, c = 3, 5
    cand_emb = torch.randn(bq, c, cfg.d_model)
    marg_logit = torch.tensor(
        [
            [2.5, 0.4, -1.2, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR],  # M=3 active
            [1.2, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR],  # M=1 active + 1 zero-match
            [-0.8, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR, ZERO_MATCH_FLOOR],  # M=1 active solo
        ]
    )
    max_pl = marg_logit.clone()
    cand_mask = torch.tensor(
        [
            [True, True, True, True, False],
            [True, True, False, False, False],
            [True, False, False, False, False],
        ]
    )
    has_pk = torch.tensor(
        [
            [True, True, True, False, False],
            [True, False, False, False, False],
            [True, False, False, False, False],
        ]
    )

    with torch.no_grad():
        comp = model.compete_query_bags(cand_emb, marg_logit, max_pl, cand_mask, has_any_peak_match=has_pk)

    # Pure suppression invariant: comp_logit <= marg_logit + 1e-6 for EVERY candidate
    assert bool((comp <= marg_logit + 1e-6).all()), f"Found inflation: max diff={(comp - marg_logit).max().item()}"
    # Multi-candidate bag actually suppresses (comp < marg) when comp_head outputs > 0
    assert bool((comp[0, :3] < marg_logit[0, :3] - 1e-3).all())
    # Exact equality when M=1 active candidate (rows 1 and 2)
    assert float(comp[1, 0]) == pytest.approx(float(marg_logit[1, 0]), abs=0.0)
    assert float(comp[2, 0]) == pytest.approx(float(marg_logit[2, 0]), abs=0.0)
    # Zero-match floor preserved
    assert float(comp[0, 3]) == ZERO_MATCH_FLOOR
    assert float(comp[1, 1]) == ZERO_MATCH_FLOOR

    # Single-column C=1 bag exact equality
    with torch.no_grad():
        comp_c1 = model.compete_query_bags(
            cand_emb[:, :1], marg_logit[:, :1], max_pl[:, :1], cand_mask[:, :1], has_any_peak_match=has_pk[:, :1]
        )
    assert torch.equal(comp_c1, marg_logit[:, :1])

    # Backward compatibility: v1 checkpoint dict without `suppress_only` loads with suppress_only=False
    v1_dict = cfg.to_dict()
    del v1_dict["suppress_only"]
    cfg_v1 = C1PeakFormerConfig.from_dict(v1_dict)
    assert cfg_v1.suppress_only is False
    model_v1 = C1PeakFormer(cfg_v1).eval()
    with torch.no_grad():
        model_v1.comp_head[-1].bias.fill_(5.0)
        comp_v1 = model_v1.compete_query_bags(cand_emb, marg_logit, max_pl, cand_mask, has_any_peak_match=has_pk)
    assert bool((comp_v1[0, :3] > marg_logit[0, :3]).all())


def test_cross_adduct_neutral_loss_and_cross_ce_subset_features() -> None:
    # [M+Na]+ (pmz=323.089) vs [M+H]+ (pmz=301.107), delta_carrier = +21.982 Da
    # Neutral loss 162.053 Da (hexose loss):
    #   Q ([M+Na]+): mz = 161.036, nl = 162.053
    #   R ([M+H]+):  mz = 139.054, nl = 162.053
    # Note: |mz_q - mz_r| = 21.982 (NO direct mz match!), but |nl_q - nl_r| = 0.000 AND |(mz_q - delta_car) - mz_r| = 0.000!
    q_mz = torch.tensor([[161.036, 200.050]])
    q_nl = torch.tensor([[162.053, 123.039]])
    r_mz = torch.tensor([[139.054, 178.068]])
    r_nl = torch.tensor([[162.053, 123.039]])
    dc = torch.tensor([21.982])
    hc = torch.tensor([True])

    f_qr, f_rq = _compute_pairwise_mass_features(q_mz, q_nl, r_mz, r_nl, dc, hc)
    # Direct mz RBF at (0, 0) is ~0, while NL RBF (idx 6) and carrier RBF (idx 12) are ~1.0!
    assert float(f_qr[0, 0, 0, 0]) < 1e-4
    assert float(f_qr[0, 0, 0, 6]) > 0.99
    assert float(f_qr[0, 0, 0, 12]) > 0.99
    # Exact symmetry in unsigned channels between Q->R and R->Q
    assert torch.allclose(f_qr[0, 0, 0, 6], f_rq[0, 0, 0, 6], atol=1e-5)


def test_end_to_end_scoring_and_compat_fracs(tmp_path: Path) -> None:
    # Scan 0: query [M+H]+ 10 eV (subset of 40 eV)
    # Scan 1: ref [M+H]+ 40 eV (same molecule, superset of fragments)
    # Scan 2: ref [M+Na]+ 20 eV (same molecule, cross-adduct sharing neutral losses)
    # Scan 3: unrelated molecule with 0 matching fragment peaks (only shares precursor!)
    store = _make_tiny_store(
        tmp_path,
        [
            {"mol_id": 1, "adduct": "[M+H]+", "pmz": 301.107, "ce": 10.0, "mz": [139.054, 178.068, 301.107], "inten": [1.0, 0.6, 0.9]},
            {"mol_id": 1, "adduct": "[M+H]+", "pmz": 301.107, "ce": 40.0, "mz": [85.028, 111.044, 139.054, 178.068, 301.107], "inten": [0.7, 0.8, 1.0, 0.5, 0.1]},
            {"mol_id": 1, "adduct": "[M+Na]+", "pmz": 323.089, "ce": 20.0, "mz": [161.036, 200.050, 323.089], "inten": [1.0, 0.5, 0.4]},
            {"mol_id": 2, "adduct": "[M+H]+", "pmz": 301.107, "ce": 20.0, "mz": [91.055, 119.049, 215.070, 301.107], "inten": [1.0, 0.8, 0.7, 0.5]},
        ],
    )
    pairs = pl.DataFrame(
        {
            "bag_id": [10, 10, 10],
            "row": [0, 0, 1],
            "key": ["AAAAAAAAAAAAAA", "AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
            "query_row": [0, 0, 0],
            "lib_row": [1, 2, 3],
        }
    )
    cfg = C1PeakFormerConfig(d_model=64, n_heads=4, d_ff=128, dropout=0.0, p_max=16)
    model = C1PeakFormer(cfg).eval()
    out = score_candidate_pairs_peakformer(pairs, store, store, model, torch.device("cpu"), use_fp16=False)
    assert out.height == 2
    row_a = out.filter(pl.col("key") == "AAAAAAAAAAAAAA")
    row_b = out.filter(pl.col("key") == "BBBBBBBBBBBBBB")
    assert int(row_a["c1_max_n_matched"][0]) >= 2
    assert int(row_b["c1_max_n_matched"][0]) == 0
    assert float(row_b["c1_logit"][0]) == pytest.approx(ZERO_MATCH_FLOOR, abs=1e-4)
    assert float(row_b["c1_prob"][0]) == 0.0
    assert np.isfinite(float(row_a["c1_logit"][0]))
    assert 0.0 <= float(row_a["c1_prob"][0]) <= 1.0

    pol_mf, add_mf, ce_mf = compute_compat_match_fracs_v2(
        np.array([4, 0, 3]),
        np.array([1.0, 1.0, 0.0]),
        np.array([1.0, 1.0, 0.0]),
        np.array([0.2, 0.8, 0.1]),
        np.array([1.0, 1.0, 1.0]),
    )
    # Same-pol pairs: indices 0 (hit) and 1 (miss) -> 0.5; CE-compat same-pol: index 0 (hit, ce_diff=0.2<=0.4) -> 1.0!
    assert pol_mf == pytest.approx(0.5)
    assert add_mf == pytest.approx(0.5)
    assert ce_mf == pytest.approx(1.0)


def test_cross_polarity_and_min_rel_001_diagnostic_ions(tmp_path: Path) -> None:
    # Verify:
    # 1. min_rel=0.001 retains low-intensity (0.15% of base peak) diagnostic fragments while dropping <0.1% noise.
    # 2. Cross-polarity [M+H]+ (pmz=301.107) vs [M-H]- (pmz=299.092, delta_carrier=+2.01455 Da) aligns both
    #    neutral losses and carrier-shifted fragments and scores cleanly without zero-match flooring.
    store = _make_tiny_store(
        tmp_path,
        [
            {
                "mol_id": 1,
                "mode": "positive",
                "adduct": "[M+H]+",
                "pmz": 301.1073,
                "mz": [139.0545, 178.0680, 211.0750, 225.0900, 301.1073],
                "inten": [1.0, 0.5, 0.0015, 0.0004, 0.3],
            },
            {
                "mol_id": 1,
                "mode": "negative",
                "adduct": "[M-H]-",
                "pmz": 299.0927,
                "mz": [137.0399, 176.0534, 299.0927],
                "inten": [1.0, 0.6, 0.2],
            },
        ],
    )
    _, mz_t, _, mask_t = extract_denoised_scan_peaks(np.array([0], dtype=np.int64), store, p_max=16, min_rel=0.001)
    kept = np.sort(mz_t[0, mask_t[0]])
    # 211.0750 (rel=0.0015 >= 0.001) MUST be retained; 225.0900 (rel=0.0004 < 0.001) MUST be dropped
    assert any(abs(float(x) - 211.0750) < 1e-3 for x in kept), f"Low-int diagnostic ion dropped: {kept}"
    assert not any(abs(float(x) - 225.0900) < 1e-3 for x in kept), f"Below min_rel noise retained: {kept}"

    pairs = pl.DataFrame(
        {"bag_id": [1], "row": [0], "key": ["AAAAAAAAAAAAAA"], "query_row": [0], "lib_row": [1]}
    )
    cfg = C1PeakFormerConfig(d_model=64, n_heads=4, d_ff=128, dropout=0.0, p_max=16, suppress_only=True)
    model = C1PeakFormer(cfg).eval()
    out = score_candidate_pairs_peakformer(pairs, store, store, model, torch.device("cpu"), use_fp16=False)
    assert out.height == 1
    assert int(out["c1_max_n_matched"][0]) >= 2
    assert float(out["c1_logit"][0]) > ZERO_MATCH_FLOOR + 1.0
    assert 0.0 < float(out["c1_prob"][0]) < 1.0
