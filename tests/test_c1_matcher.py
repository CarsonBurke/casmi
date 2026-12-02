"""Unit tests for C1NeuralMatcher: 3-coordinate alignment, permutation invariance, FP16 finiteness, and V4 embargo."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.isoformer.c1_matcher import (
    BAG_STAT_DIM,
    PAIR_CTX_DIM,
    PEAK_FEAT_DIM,
    ZERO_MATCH_FLOOR,
    C1MatcherConfig,
    C1NeuralMatcher,
    build_adduct_carrier_table,
    compute_c1_fusion_boost,
    compute_compat_match_fracs,
    extract_scan_pair_features,
    score_candidate_pairs_neural,
)
from casmi.spectra import SpectrumStore
from scripts.c1_matcher.train_eval import _mine_tanimoto_hard_neighbors
from scripts.iso_rag.reference_guard import c1_pairs, copy_components, eligible_reference_rows


def _write_mini_store(
    path: Path,
    *,
    precursors: list[float],
    peaks_list: list[list[tuple[float, float]]],
    adducts: list[str],
    modes: list[str],
    libs: list[str],
    mol_ids: list[int],
    ces: list[float] | None = None,
    high_res: list[bool] | None = None,
) -> SpectrumStore:
    path.mkdir(parents=True, exist_ok=True)
    n = len(precursors)
    if high_res is None:
        high_res = [True] * n
    if ces is None:
        ces = [20.0] * n
    mz_parts = [np.array([p[0] for p in pks], dtype=np.float32) for pks in peaks_list]
    in_parts = [np.array([p[1] for p in pks], dtype=np.float32) for pks in peaks_list]
    off = np.zeros(n + 1, dtype=np.int64)
    for i, m in enumerate(mz_parts):
        off[i + 1] = off[i] + len(m)
    mz = np.concatenate(mz_parts) if any(len(m) for m in mz_parts) else np.zeros(0, dtype=np.float32)
    inten = np.concatenate(in_parts) if any(len(x) for x in in_parts) else np.zeros(0, dtype=np.float32)

    adduct_vocab = sorted(set(adducts))
    adduct_idx = {a: i for i, a in enumerate(adduct_vocab)}
    (path / "adducts.txt").write_text("\n".join(adduct_vocab))
    np.save(path / "peak_off.npy", off)
    np.save(path / "mz.npy", mz)
    np.save(path / "intensity.npy", inten)
    np.save(path / "ce.npy", np.array(ces, dtype=np.float32))
    meta = pl.DataFrame({
        "spec_row": np.arange(n, dtype=np.int64),
        "spec_id": [f"S{i}" for i in range(n)],
        "mol_id": np.array(mol_ids, dtype=np.int64),
        "precursor_mz": np.array(precursors, dtype=np.float64),
        "adduct_id": np.array([adduct_idx[a] for a in adducts], dtype=np.int16),
        "lib_id": np.zeros(n, dtype=np.int8),
        "domain_id": np.zeros(n, dtype=np.int8),
        "mode": modes,
        "adduct": adducts,
        "lib": libs,
        "high_res": high_res,
        "n_peaks": np.array([len(m) for m in mz_parts], dtype=np.int32),
    })
    meta.write_parquet(path / "meta.parquet")
    return SpectrumStore(path)


def test_three_coordinate_alignment_and_drift_coherence(tmp_path: Path):
    """Verify direct, neutral-loss, and exact carrier-shift alignment + signed ppm coherence."""
    car, pol = build_adduct_carrier_table(["[M+H]+", "[M+Na]+", "[M-H]-"])
    assert np.isclose(car[1] - car[0], 21.981942, atol=1e-4)
    assert pol.tolist() == [1, 1, -1]

    # Neutral mass M = 300.142724 -> [M+H]+ = 301.1500, [M+Na]+ = 323.131942
    mh = 301.1500
    mna = mh + (car[1] - car[0])
    q_peaks = [(105.034, 0.5), (149.060, 0.8), (205.090, 1.0), (241.110, 0.6)]
    # Ref [M+Na]+: two direct fragments + two Na-carrier-shifted fragments with coherent +12 ppm drift
    drift = 1.0 + 12e-6
    r_cross = [
        (105.034 / drift, 0.4),
        (149.060 / drift, 0.7),
        ((205.090 + (mna - mh)) / drift, 0.9),
        ((241.110 + (mna - mh)) / drift, 0.5),
    ]
    # Decoy with random +/-20 ppm errors on the same masses
    r_noisy = [
        (105.034 * (1.0 + 20e-6), 0.4),
        (149.060 * (1.0 - 20e-6), 0.7),
        ((205.090 + (mna - mh)) * (1.0 + 18e-6), 0.9),
        ((241.110 + (mna - mh)) * (1.0 - 18e-6), 0.5),
    ]
    r_empty = [(322.9, 1.0)]  # above prec - 1.6 -> 0 fragment peaks

    store = _write_mini_store(
        tmp_path / "s",
        precursors=[mh, mna, mna, mna],
        peaks_list=[q_peaks, r_cross, r_noisy, r_empty],
        adducts=["[M+H]+", "[M+Na]+", "[M+Na]+", "[M+Na]+"],
        modes=["positive"] * 4,
        libs=["massbank", "gnps", "gnps", "gnps"],
        mol_ids=[1, 1, 2, 3],
        ces=[20.0, 40.0, 40.0, 40.0],
    )
    pf, pm, ctx, nm = extract_scan_pair_features(
        np.array([0, 0, 0]), np.array([1, 2, 3]), store, store
    )
    assert nm[0] == 4
    assert nm[1] == 4
    assert nm[2] == 0
    assert pm[0].sum() == 4
    assert pm[2].sum() == 0
    # Cross-adduct carrier_cos > 0.3 and same_adduct == 0, same_pol == 1
    assert ctx[0, 5] > 0.3
    assert ctx[0, 21] == 0.0
    assert ctx[0, 22] == 1.0
    # Coherent +12 ppm drift has MUCH smaller signed_ppm_std (ctx[:, 18]) than random +/-20 ppm decoy!
    assert ctx[0, 18] < ctx[1, 18] * 0.25
    # v2 unmatched-peak negative evidence: full 4/4 match vs empty 0/4 match
    assert ctx.shape[1] == PAIR_CTX_DIM == 28
    assert ctx[0, 24] == 0.0 and ctx[0, 25] == 0.0
    assert np.isclose(ctx[0, 26], 1.0, atol=1e-5)
    assert ctx[0, 27] == 0.0
    assert ctx[2, 24] == 1.0 and ctx[2, 25] == 1.0
    assert ctx[2, 26] == 0.0 and ctx[2, 27] == 1.0


def test_unmatched_intense_peak_negative_evidence(tmp_path: Path):
    """Verify unmatched top-10 fraction and max unmatched intensity flag missing diagnostic base peaks."""
    mh = 301.1500
    q_peaks = [(105.034, 0.5), (149.060, 0.8), (205.090, 1.0)]
    # Close structural isomer shares 105 & 149, but has a completely different base peak at 255.120!
    r_isomer = [(105.034, 0.4), (149.060, 0.5), (255.120, 1.0)]
    store = _write_mini_store(
        tmp_path / "iso",
        precursors=[mh, mh],
        peaks_list=[q_peaks, r_isomer],
        adducts=["[M+H]+", "[M+H]+"],
        modes=["positive", "positive"],
        libs=["massbank", "gnps"],
        mol_ids=[1, 2],
    )
    _, _, ctx, nm = extract_scan_pair_features(np.array([0]), np.array([1]), store, store)
    assert nm[0] == 2
    assert ctx[0, 24] > 0.40  # query base peak (1.0 / 2.3 = 0.435) unmatched
    assert ctx[0, 25] > 0.50  # ref base peak (1.0 / 1.9 = 0.526) unmatched
    assert np.isclose(ctx[0, 26], 0.5, atol=1e-5)  # 2 / (3 + 3 - 2) = 0.5
    assert np.isclose(ctx[0, 27], 1.0, atol=1e-5)  # both base peaks (1.0) unmatched


def test_tanimoto_hard_neighbor_miner():
    """Verify Numba popcount Tanimoto miner selects [0.55, 0.98] different-key neighbors and skips others."""
    fp = np.zeros((4, 32), dtype=np.uint64)
    # g0: 8 bits set (0..7)
    fp[0, 0] = np.uint64(0xFF)
    # g1: same key as g0, 8 bits (Tan=1.0 -> must be skipped!)
    fp[1, 0] = np.uint64(0xFF)
    # g2: different key, 6 shared + 2 diff -> inter=6, union=10, Tan=0.60 (must be selected!)
    fp[2, 0] = np.uint64(0x3F | (0x3 << 8))
    # g3: different key, 1 shared + 7 diff -> inter=1, union=15, Tan=0.067 (too low -> skipped)
    fp[3, 0] = np.uint64(0x1 | (0x7F << 16))
    pop = np.array([8, 8, 8, 8], dtype=np.int32)
    key_id = np.array([10, 10, 20, 30], dtype=np.int32)
    ord_m = np.array([0, 1, 2, 3], dtype=np.int32)
    lo = np.array([0, 0, 0, 0], dtype=np.int32)
    hi = np.array([4, 4, 4, 4], dtype=np.int32)
    anchors = np.array([0, 3], dtype=np.int32)

    g1, g2, tan = _mine_tanimoto_hard_neighbors(ord_m, lo, hi, fp, pop, key_id, anchors, 0.55, 0.98)
    assert g1[0] == 0 and g2[0] == 2 and np.isclose(tan[0], 0.60, atol=1e-4)
    assert g1[1] == -1 and g2[1] == -1


def test_permutation_invariance_and_zero_match_floor():
    """Verify exact permutation invariance over peak-pair tokens and scan pairs, plus zero-match floor."""
    torch.manual_seed(42)
    cfg = C1MatcherConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0, t_max=8, m_max=6)
    model = C1NeuralMatcher(cfg).eval()

    b, m, t = 3, 6, 8
    pf = torch.randn(b, m, t, cfg.peak_feat_dim)
    pm = torch.zeros(b, m, t, dtype=torch.bool)
    pm[0, :4, :5] = True
    pm[1, :3, :3] = True
    # Bag 2 has 0 peak matches across all pairs
    pc = torch.randn(b, m, cfg.pair_ctx_dim)
    pair_mask = torch.zeros(b, m, dtype=torch.bool)
    pair_mask[0, :4] = True
    pair_mask[1, :3] = True
    pair_mask[2, :2] = True
    has_pk = torch.tensor([True, True, False])
    bmf = torch.tensor([0.75, 0.33, 0.0])

    with torch.no_grad():
        bl0, mpl0 = model(pf, pm, pc, pair_mask, has_any_peak_match=has_pk, bag_match_frac=bmf)
        p0 = model.calibrated_prob(bl0)

    # Hard zero-match floor on bag 2 (and calibrated_prob == 0.0)
    assert float(bl0[2]) == ZERO_MATCH_FLOOR
    assert float(mpl0[2]) == ZERO_MATCH_FLOOR
    assert float(p0[2]) == 0.0

    # Permute peak tokens within each scan pair AND permute scan pairs within each bag
    perm_t = torch.tensor([4, 2, 0, 7, 1, 6, 3, 5])
    perm_m = torch.tensor([3, 0, 5, 1, 4, 2])
    pf_p = pf[:, perm_m][:, :, perm_t]
    pm_p = pm[:, perm_m][:, :, perm_t]
    pc_p = pc[:, perm_m]
    pair_mask_p = pair_mask[:, perm_m]

    with torch.no_grad():
        bl1, mpl1 = model(pf_p, pm_p, pc_p, pair_mask_p, has_any_peak_match=has_pk, bag_match_frac=bmf)

    torch.testing.assert_close(bl0, bl1, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mpl0, mpl1, atol=1e-5, rtol=1e-5)


def test_fp16_finiteness_and_param_budget():
    """Verify FP16/BF16 finiteness on empty, partial, and full bags + compact parameter budget."""
    torch.manual_seed(7)
    model = C1NeuralMatcher(C1MatcherConfig()).eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert 300_000 < n_params < 800_000, f"Unexpected param count: {n_params}"

    b, m, t = 4, 5, 16
    pf = torch.randn(b, m, t, PEAK_FEAT_DIM)
    pm = torch.zeros(b, m, t, dtype=torch.bool)
    pm[0, :3, :8] = True
    pm[1, 0, :1] = True  # single peak
    # bag 2: valid pair_mask but 0 peaks; bag 3: all pair_mask False
    pc = torch.randn(b, m, PAIR_CTX_DIM)
    pair_mask = torch.zeros(b, m, dtype=torch.bool)
    pair_mask[0, :3] = True
    pair_mask[1, 0] = True
    pair_mask[2, :2] = True

    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        bl, mpl = model(
            pf,
            pm,
            pc,
            pair_mask,
            has_any_peak_match=torch.tensor([True, True, False, False]),
            bag_match_frac=torch.tensor([0.67, 1.0, 0.0, 0.0]),
        )
    assert torch.isfinite(bl).all()
    assert torch.isfinite(mpl).all()
    assert float(bl[2]) == ZERO_MATCH_FLOOR
    assert float(bl[3]) == ZERO_MATCH_FLOOR


def test_v4_embargo_and_neural_scoring_pipeline(tmp_path: Path):
    """End-to-end test: V4 embargo (copy component, same-lib, held-key) + score_candidate_pairs_neural."""
    mh = 301.1500
    mnh4 = mh + 17.02655
    q_peaks = [(105.034, 0.5), (149.060, 0.8), (205.090, 1.0), (241.110, 0.6)]
    r_cross = [(105.048, 0.4), (149.072, 0.7), (205.090 + 17.02655, 0.9), (241.110 + 17.02655, 0.5)]
    r_decoy = [(88.111, 0.9), (133.222, 0.8), (191.333, 1.0)]

    store = _write_mini_store(
        tmp_path / "store",
        precursors=[mh, mnh4, mh, mh, mh, mh],
        peaks_list=[q_peaks, r_cross, q_peaks, q_peaks, q_peaks, r_decoy],
        adducts=["[M+H]+", "[M+NH4]+", "[M+H]+", "[M+H]+", "[M+H]+", "[M+H]+"],
        modes=["positive"] * 6,
        libs=["massbank", "gnps", "massbank", "gnps", "gnps", "gnps"],
        mol_ids=[10, 10, 10, 10, 20, 30],
    )
    key_t, key_h, key_d = "T" * 14, "H" * 14, "D" * 14
    meta = store.meta.with_columns(
        key=pl.Series([key_t, key_t, key_t, key_t, key_h, key_d], dtype=pl.String)
    )
    components = copy_components(np.arange(6, dtype=np.int64), np.array([[0, 3]], dtype=np.int64))
    eligible = eligible_reference_rows(
        meta.filter(pl.col("spec_row") > 0),
        role_rows=np.arange(1, 6, dtype=np.int64),
        held_keys=[key_t, key_h],
        lane="w1",
        blocked_rows=[],
        w1_held_keys=[key_t],
    )
    bags = pl.DataFrame({"bag_id": [1], "spectra": [[0]]})
    cands = pl.DataFrame({"bag_id": [1, 1, 1], "row": [100, 101, 102], "key": [key_t, key_h, key_d]})
    pairs = c1_pairs(bags, cands, meta, eligible, components, precursor_da=0.02, cross_adduct=True)
    assert set(pairs["lib_row"].to_list()) == {1, 5}
    assert key_h not in pairs["key"].to_list()

    model = C1NeuralMatcher(C1MatcherConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0)).eval()
    out = score_candidate_pairs_neural(pairs, store, store, model, torch.device("cpu"), use_fp16=False)
    by_key = {r["key"]: r for r in out.iter_rows(named=True)}
    assert by_key[key_t]["c1_max_n_matched"] == 4
    assert by_key[key_t]["c1_match_frac"] == 1.0
    assert np.isfinite(by_key[key_t]["c1_logit"])
    assert by_key[key_d]["c1_max_n_matched"] == 0
    assert by_key[key_d]["c1_match_frac"] == 0.0
    assert by_key[key_d]["c1_compat_pol_match_frac"] == 0.0
    assert by_key[key_d]["c1_compat_add_match_frac"] == 0.0
    assert by_key[key_d]["c1_logit"] == ZERO_MATCH_FLOOR
    assert by_key[key_d]["c1_prob"] == 0.0


def test_compatible_scan_consistency_ignores_opposite_polarity_and_cross_adduct(tmp_path: Path):
    """Verify compat_pol_match_frac never penalizes [M+H]+ query for [M-H]- scans, and compat_add_match_frac isolates same-adduct."""
    assert BAG_STAT_DIM == 7
    # Pure helper check: 1 matching [M+H]+, 1 non-matching [M+Na]+, 3 non-matching [M-H]-
    nm = np.array([5, 0, 0, 0, 0], dtype=np.int32)
    same_pol = np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    same_add = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    pol_mf, add_mf = compute_compat_match_fracs(nm, same_pol, same_add)
    assert np.isclose(pol_mf, 0.5, atol=1e-6)
    assert np.isclose(add_mf, 1.0, atol=1e-6)

    # Fallback when 0 same-adduct scans exist -> compat_add == compat_pol
    pol_mf2, add_mf2 = compute_compat_match_fracs(
        np.array([4, 0, 0], dtype=np.int32),
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
    )
    assert np.isclose(pol_mf2, 1.0, atol=1e-6)
    assert np.isclose(add_mf2, 1.0, atol=1e-6)

    # End-to-end check through score_candidate_pairs_neural with [M+H]+ query and mixed [M+H]+ / [M+Na]+ / [M-H]- library
    mh = 301.1500
    mna = 323.131942
    mneg = 299.1354
    q_peaks = [(105.034, 0.5), (149.060, 0.8), (205.090, 1.0)]
    r_nomatch = [(77.111, 0.9), (121.222, 0.8), (188.333, 1.0)]
    store = _write_mini_store(
        tmp_path / "compat",
        precursors=[mh, mh, mna, mneg, mneg, mneg],
        peaks_list=[q_peaks, q_peaks, r_nomatch, r_nomatch, r_nomatch, r_nomatch],
        adducts=["[M+H]+", "[M+H]+", "[M+Na]+", "[M-H]-", "[M-H]-", "[M-H]-"],
        modes=["positive", "positive", "positive", "negative", "negative", "negative"],
        libs=["massbank", "gnps", "gnps", "gnps", "gnps", "gnps"],
        mol_ids=[1, 1, 1, 1, 1, 1],
    )
    pairs = pl.DataFrame({
        "bag_id": [1, 1, 1, 1, 1],
        "row": [10, 10, 10, 10, 10],
        "key": ["A" * 14] * 5,
        "query_row": [0, 0, 0, 0, 0],
        "lib_row": [1, 2, 3, 4, 5],
    })
    model = C1NeuralMatcher(C1MatcherConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0)).eval()
    out = score_candidate_pairs_neural(pairs, store, store, model, torch.device("cpu"), use_fp16=False)
    row = out.row(0, named=True)
    assert np.isclose(row["c1_match_frac"], 0.20, atol=1e-5)
    assert np.isclose(row["c1_compat_pol_match_frac"], 0.50, atol=1e-5)
    assert np.isclose(row["c1_compat_add_match_frac"], 1.00, atol=1e-5)


def test_within_bag_relative_margin_fusion():
    """Verify gate, soft, and excess margin fusion suppress close-isomer/tied FPs while keeping clear winners."""
    df = pl.DataFrame({
        "bag_id": [1, 1, 2, 2, 3, 3, 4, 5, 5],
        "ik14": ["WIN", "LOSE", "ISO1", "ISO2", "TIE1", "TIE2", "SOLO", "GOOD", "LOWPK"],
        "c1_prob": [0.85, 0.20, 0.62, 0.58, 0.80, 0.80, 0.75, 0.75, 0.90],
        "c1_max_n_matched": [5, 4, 4, 4, 5, 5, 4, 4, 1],  # LOWPK has <2 peaks -> ineligible (p=0.0)
    })

    # Hard gate: prob >= 0.50, margin >= 0.10, w = 20.0
    g = compute_c1_fusion_boost(df, prob_thresh=0.50, weight=20.0, min_peaks=2, margin_mode="gate", margin_thresh=0.10)
    gb = {(r["bag_id"], r["ik14"]): r["_boost"] for r in g.iter_rows(named=True)}
    assert np.isclose(gb[(1, "WIN")], (0.85 - 0.50) * 20.0)
    assert gb[(1, "LOSE")] == 0.0
    assert gb[(2, "ISO1")] == 0.0  # close isomer margin 0.04 < 0.10 -> suppressed!
    assert gb[(2, "ISO2")] == 0.0
    assert gb[(3, "TIE1")] == 0.0  # exact tie margin 0.0 < 0.10 -> suppressed!
    assert gb[(3, "TIE2")] == 0.0
    assert np.isclose(gb[(4, "SOLO")], (0.75 - 0.50) * 20.0)  # sole candidate -> margin=0.75
    assert np.isclose(gb[(5, "GOOD")], (0.75 - 0.50) * 20.0)  # LOWPK ineligible -> GOOD margin=0.75
    assert gb[(5, "LOWPK")] == 0.0

    # Soft margin: prob >= 0.50, scale = 0.20, w = 20.0
    s = compute_c1_fusion_boost(df, prob_thresh=0.50, weight=20.0, min_peaks=2, margin_mode="soft", margin_scale=0.20)
    sb = {(r["bag_id"], r["ik14"]): r["_boost"] for r in s.iter_rows(named=True)}
    assert np.isclose(sb[(1, "WIN")], (0.85 - 0.50) * 20.0)  # margin 0.65 >= 0.20 -> full weight
    assert np.isclose(sb[(2, "ISO1")], (0.62 - 0.50) * 20.0 * (0.04 / 0.20))  # attenuated 5x!
    assert sb[(3, "TIE1")] == 0.0  # tie margin 0.0 -> 0 boost

    # Excess margin: prob >= 0.50, margin_thresh = 0.10, w = 20.0
    e = compute_c1_fusion_boost(df, prob_thresh=0.50, weight=20.0, min_peaks=2, margin_mode="excess", margin_thresh=0.10)
    eb = {(r["bag_id"], r["ik14"]): r["_boost"] for r in e.iter_rows(named=True)}
    assert np.isclose(eb[(1, "WIN")], (0.65 - 0.10) * 20.0)
    assert eb[(2, "ISO1")] == 0.0
    assert eb[(3, "TIE1")] == 0.0


def test_build_live_c1_pairs_cross_polarity_neutral_mass_and_swapguard(tmp_path: Path):
    """Fix #4: build_live_c1_pairs matches neutral mass across polarities by default and stays SwapGuard-clean."""
    from casmi.v8_unify.serve_c1_matcher import build_live_c1_pairs

    # Neutral mass M = 300.142724 -> [M+H]+ = 301.1500, [M-H]- = 299.135448
    mh = 301.1500
    mneg = 299.135448
    q_peaks = [(105.034, 0.5), (149.060, 0.8), (205.090, 1.0)]
    r_nomatch = [(77.111, 0.9), (121.222, 0.8), (188.333, 1.0)]
    q_store = _write_mini_store(
        tmp_path / "q_store",
        precursors=[mh],
        peaks_list=[q_peaks],
        adducts=["[M+H]+"],
        modes=["positive"],
        libs=["massbank"],
        mol_ids=[10],
    )
    r_store = _write_mini_store(
        tmp_path / "r_store",
        precursors=[mneg, mneg],
        peaks_list=[r_nomatch, q_peaks],
        adducts=["[M-H]-", "[M-H]-"],
        modes=["negative", "negative"],
        libs=["gnps", "gnps"],
        mol_ids=[10, 20],
    )
    ref_structs = pl.DataFrame({"mol_id": [10, 20], "key": ["A" * 14, "B" * 14]})
    cands = pl.DataFrame({"qid": [1, 1], "ik14": ["A" * 14, "B" * 14]})
    queries_df = pl.DataFrame({"qid": [1], "spectra": [[0]]})

    # Default allow_cross_polarity=True matches both neutral-mass cross-polarity pairs
    pairs_on, stats_on = build_live_c1_pairs(
        cands, queries_df, q_store, r_store, ref_structs, quarantine=False, exclude_same_lib=True
    )
    assert stats_on["n_pairs"] == 2
    assert set(pairs_on["key"].to_list()) == {"A" * 14, "B" * 14}

    # Explicit allow_cross_polarity=False excludes opposite-polarity references
    pairs_off, stats_off = build_live_c1_pairs(
        cands,
        queries_df,
        q_store,
        r_store,
        ref_structs,
        quarantine=False,
        exclude_same_lib=True,
        allow_cross_polarity=False,
    )
    assert stats_off["n_pairs"] == 0
    assert pairs_off.is_empty()

    # SwapGuard check: 0-matched-peak cross-polarity decoy gets hard ZERO_MATCH_FLOOR and c1_prob == 0.0
    model = C1NeuralMatcher(C1MatcherConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0)).eval()
    out = score_candidate_pairs_neural(pairs_on, q_store, r_store, model, torch.device("cpu"), use_fp16=False)
    by_key = {r["key"]: r for r in out.iter_rows(named=True)}
    assert by_key["A" * 14]["c1_max_n_matched"] == 0
    assert by_key["A" * 14]["c1_logit"] == ZERO_MATCH_FLOOR
    assert by_key["A" * 14]["c1_prob"] == 0.0
    assert np.isfinite(by_key["B" * 14]["c1_logit"])
