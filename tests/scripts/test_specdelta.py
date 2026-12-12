"""Focused unit tests for SpecDelta v1 fragment-aligned delta-spectrum analog physics."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.molstore import atom_features, bond_features, process_smiles
from casmi.specworld.specdelta import (
    N_PAIR_FEATURES,
    PROTON_MASS,
    atom_conservation_scores,
    score_candidate_against_analogs,
    wl_atom_hashes,
)


def _pack_mol(smiles: str):
    rec = process_smiles(smiles)
    assert rec.status != 2, f"Failed to featurise {smiles}"
    # Sort formulas by mass (as PackedStore(sort_formulas=True) does)
    order = np.argsort(rec.formula_mass)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    f_mass = rec.formula_mass[order]
    f_form = inv[rec.frag_formula].astype(np.int32)
    mol = Chem.MolFromSmiles(smiles)
    mass = float(Descriptors.ExactMolWt(mol))
    return rec, f_form, f_mass, mass


def test_wl_atom_hashes_permutation_invariance() -> None:
    smi = "Cc1ccc(C(=O)c2ccc(O)cc2)cc1"
    mol = Chem.MolFromSmiles(smi)
    af = atom_features(mol)
    b, bf = bond_features(mol)
    h1 = wl_atom_hashes(af, b, bf)

    # Permute atom indices and reverse bond order
    rng = np.random.default_rng(7)
    perm = rng.permutation(af.shape[0])
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    af_p = af[perm]
    b_p = np.column_stack([inv[b[:, 1]], inv[b[:, 0]]])[::-1].astype(np.int16)
    bf_p = bf[::-1].copy()
    h2 = wl_atom_hashes(af_p, b_p, bf_p)

    np.testing.assert_array_equal(h2, h1[perm])


def test_synthetic_isomer_conserved_vs_shifted_separation() -> None:
    """Two exact-same-formula positional isomers C1 vs C2 relative to analog A.

    Analog A: 4-hydroxybenzophenone (`O=C(c1ccccc1)c1ccc(O)cc1`), mass ~198.068 Da.
      - Ring 1 (phenyl) acylium ion: [C7H5O]+ (~105.0335 Da)
      - Ring 2 (4-hydroxyphenyl) acylium ion: [C7H5O2]+ (~121.0284 Da)
    True isomer C1: methyl on Ring 2 (`Cc1cc(O)ccc1C(=O)c1ccccc1`), +CH2 (+14.01565 Da):
      - Ring 1 peak CONSERVED at 105.0335
      - Ring 2 peak SHIFTED to 121.0284 + 14.01565 = 135.0441
    Rival isomer C2: methyl on Ring 1 (`Cc1ccc(C(=O)c2ccc(O)cc2)cc1`), exact same formula & mass!
      - C2 puts the modification on Ring 1 instead of Ring 2 -> contradicts BOTH peaks!
    """
    smi_a = "O=C(c1ccccc1)c1ccc(O)cc1"
    smi_c1 = "Cc1cc(O)ccc1C(=O)c1ccccc1"
    smi_c2 = "Cc1ccc(C(=O)c2ccc(O)cc2)cc1"

    rec_a, _, _, mass_a = _pack_mol(smi_a)
    rec_c1, ff1, fm1, mass_c1 = _pack_mol(smi_c1)
    rec_c2, ff2, fm2, mass_c2 = _pack_mol(smi_c2)
    assert abs(mass_c1 - mass_c2) < 1e-6

    delta_m = mass_c1 - mass_a  # +14.01565 Da
    h_a = wl_atom_hashes(rec_a.atom_feat, rec_a.bonds, rec_a.bond_feat)

    # Analog spectrum S_A: peaks at 105.0335 (Ring1-CO+) and 121.0284 (Ring2-CO+)
    mz_a = np.array([105.03349, 121.02841], dtype=np.float64)
    w_a = np.array([0.5, 0.5], dtype=np.float32)

    # Query spectrum S_Q (of C1): Ring 1 CONSERVED (105.0335), Ring 2 SHIFTED (+14.01565 -> 135.0441)
    mz_q = np.array([105.03349, 121.02841 + delta_m], dtype=np.float64)
    w_q = np.array([0.7, 0.3], dtype=np.float32)
    pmz_q = mass_c1 + PROTON_MASS

    def _run(rec, ff, fm, mass, mirror=False):
        return score_candidate_against_analogs(
            mz_q,
            w_q,
            pmz_q,
            PROTON_MASS,
            mass,
            rec.atom_feat,
            rec.bonds,
            rec.bond_feat,
            rec.frag_lo,
            rec.frag_hi,
            rec.frag_cuts,
            ff,
            fm,
            np.array([1], dtype=np.uint8),
            np.array([0.85], dtype=np.float32),
            np.array([mass_a], dtype=np.float64),
            mz_a,
            w_a,
            np.array([0, len(mz_a)], dtype=np.int32),
            h_a,
            np.array([0, h_a.shape[0]], dtype=np.int32),
            mirror,
            0,
        )[0]

    f1 = _run(rec_c1, ff1, fm1, mass_c1)
    f2 = _run(rec_c2, ff2, fm2, mass_c2)
    f1_mir = _run(rec_c1, ff1, fm1, mass_c1, mirror=True)

    assert f1.shape == (N_PAIR_FEATURES,)
    # Both see 1 conserved peak and 1 shifted peak
    assert f1[4] == pytest.approx(1.0)
    assert f1[5] == pytest.approx(1.0)
    # True isomer C1 must strictly beat rival C2 on conserved, shifted, and exact_delta_score!
    assert f1[13] > f2[13], f"Expected C1 cons_centered_sum > C2: {f1[13]} vs {f2[13]}"
    assert f1[14] > f2[14], f"Expected C1 shift_centered_sum > C2: {f1[14]} vs {f2[14]}"
    assert f1[25] > f2[25], f"Expected C1 exact_delta_score > C2: {f1[25]} vs {f2[25]}"
    assert f1[25] > 0.0 and f2[25] < 0.0
    # Mirror-shift control destroys shifted peak match
    assert f1_mir[5] == pytest.approx(0.0)
    assert f1[25] > f1_mir[25]


def test_exact_match_masking_and_vanished_peak() -> None:
    smi_a = "O=C(c1ccccc1)c1ccc(O)cc1"
    smi_c1 = "Cc1cc(O)ccc1C(=O)c1ccccc1"
    smi_c2 = "Cc1ccc(C(=O)c2ccc(O)cc2)cc1"

    rec_a, _, _, mass_a = _pack_mol(smi_a)
    rec_c1, ff1, fm1, mass_c1 = _pack_mol(smi_c1)
    rec_c2, ff2, fm2, mass_c2 = _pack_mol(smi_c2)
    h_a = wl_atom_hashes(rec_a.atom_feat, rec_a.bonds, rec_a.bond_feat)

    # Analog has 105.0335 and 121.0284; Query ONLY has 105.0335 (121.0284 VANISHED!)
    mz_a = np.array([105.03349, 121.02841], dtype=np.float64)
    w_a = np.array([0.5, 0.5], dtype=np.float32)
    mz_q = np.array([105.03349], dtype=np.float64)
    w_q = np.array([1.0], dtype=np.float32)
    pmz_q = mass_c1 + PROTON_MASS

    # Masked exact match (ana_valid = [0]) must return all zeros
    f_masked = score_candidate_against_analogs(
        mz_q, w_q, pmz_q, PROTON_MASS, mass_c1,
        rec_c1.atom_feat, rec_c1.bonds, rec_c1.bond_feat,
        rec_c1.frag_lo, rec_c1.frag_hi, rec_c1.frag_cuts, ff1, fm1,
        np.array([0], dtype=np.uint8), np.array([0.99], dtype=np.float32),
        np.array([mass_a], dtype=np.float64), mz_a, w_a, np.array([0, 2], dtype=np.int32),
        h_a, np.array([0, h_a.shape[0]], dtype=np.int32), False, 0,
    )[0]
    np.testing.assert_array_equal(f_masked, np.zeros(N_PAIR_FEATURES, dtype=np.float32))

    # Vanished peak 121.0284: C2 left Ring 2 intact -> contradicts vanished peak (vanish_centered_contra > C1)!
    f1 = score_candidate_against_analogs(
        mz_q, w_q, pmz_q, PROTON_MASS, mass_c1,
        rec_c1.atom_feat, rec_c1.bonds, rec_c1.bond_feat,
        rec_c1.frag_lo, rec_c1.frag_hi, rec_c1.frag_cuts, ff1, fm1,
        np.array([1], dtype=np.uint8), np.array([0.85], dtype=np.float32),
        np.array([mass_a], dtype=np.float64), mz_a, w_a, np.array([0, 2], dtype=np.int32),
        h_a, np.array([0, h_a.shape[0]], dtype=np.int32), False, 0,
    )[0]
    f2 = score_candidate_against_analogs(
        mz_q, w_q, pmz_q, PROTON_MASS, mass_c2,
        rec_c2.atom_feat, rec_c2.bonds, rec_c2.bond_feat,
        rec_c2.frag_lo, rec_c2.frag_hi, rec_c2.frag_cuts, ff2, fm2,
        np.array([1], dtype=np.uint8), np.array([0.85], dtype=np.float32),
        np.array([mass_a], dtype=np.float64), mz_a, w_a, np.array([0, 2], dtype=np.int32),
        h_a, np.array([0, h_a.shape[0]], dtype=np.int32), False, 0,
    )[0]
    # C1 modified Ring 2 (so vanishes 121.0284 naturally), C2 kept Ring 2 conserved -> higher contradiction
    assert f2[24] > f1[24], f"Expected C2 vanish_centered_contra > C1: {f2[24]} vs {f1[24]}"
    assert f1[25] > f2[25]


def test_specdelta_net_masking_and_mu_cons_invariance() -> None:
    """Verify SpecDeltaNetV1 all-masked zero output and strict mu_cons invariance of shift_align head."""
    import torch

    from casmi.specworld.clean_slim_issuer import is_allowed_extra_physics_col
    from casmi.specworld.specdelta_model import SpecDeltaConfig, SpecDeltaNetV1

    torch.manual_seed(0)
    model = SpecDeltaNetV1(SpecDeltaConfig(d_model=32, n_heads=2, n_layers=1, d_shift=16)).eval()

    x = torch.randn(2, 4, 6, N_PAIR_FEATURES)
    valid = torch.ones(2, 4, 6, dtype=torch.bool)
    valid[0, 1, :] = False  # candidate with zero valid non-exact analogs

    s_full, s_shift = model(x, valid)
    assert s_full.shape == (2, 4) and s_shift.shape == (2, 4)
    assert torch.isfinite(s_full).all() and torch.isfinite(s_shift).all()
    # All-masked candidate must output exact 0.0
    assert float(s_full[0, 1].item()) == 0.0
    assert float(s_shift[0, 1].item()) == 0.0

    # Perturbing mu_cons (index 3) MUST NOT change sdelta_shift_align (0.0 ULP invariant!)
    x2 = x.clone()
    x2[..., 3] = x2[..., 3] + 10.0
    _, s_shift2 = model(x2, valid)
    assert torch.allclose(s_shift, s_shift2, atol=0.0, rtol=0.0)

    # Explicit pure-physics allowlist check for Clean Slim-Stack Issuer v2 (only SwapGuard-passing sdelta_score)
    assert is_allowed_extra_physics_col("sdelta_score")
    assert not is_allowed_extra_physics_col("sdelta_shift_align")
    assert not is_allowed_extra_physics_col("sdelta_catalogue_flag")
    assert not is_allowed_extra_physics_col("sdelta_in_library")
    assert not is_allowed_extra_physics_col("sdelta_pc_sids")


def test_upstream_mu_cons_perturbation_zero_ulp_shift_align() -> None:
    """Perturbing `mu_cons` UPSTREAM inside `score_candidate_analog_pair` (which alters feat[3] and
    all centered/contradiction features) MUST leave `sdelta_shift_align` 0.0 ULP invariant."""
    import torch

    from casmi.specworld.specdelta import score_candidate_analog_pair
    from casmi.specworld.specdelta_model import SpecDeltaConfig, SpecDeltaNetV1

    smi_a = "O=C(c1ccccc1)c1ccc(O)cc1"
    smi_c1 = "Cc1cc(O)ccc1C(=O)c1ccccc1"
    rec_a, _, _, mass_a = _pack_mol(smi_a)
    rec_c1, ff1, fm1, mass_c1 = _pack_mol(smi_c1)
    h_a = wl_atom_hashes(rec_a.atom_feat, rec_a.bonds, rec_a.bond_feat)
    h_c = wl_atom_hashes(rec_c1.atom_feat, rec_c1.bonds, rec_c1.bond_feat)
    ac, am = atom_conservation_scores(h_c, h_a)

    mz_a = np.array([105.03349, 121.02841], dtype=np.float64)
    w_a = np.array([0.5, 0.5], dtype=np.float32)
    delta_m = mass_c1 - mass_a
    mz_q = np.array([105.03349, 121.02841 + delta_m], dtype=np.float64)
    w_q = np.array([0.7, 0.3], dtype=np.float32)
    pmz_q = mass_c1 + PROTON_MASS

    f_lo = score_candidate_analog_pair(
        mz_q, w_q, pmz_q, PROTON_MASS, mz_a, w_a, delta_m, 0.85,
        rec_c1.atom_feat.shape[0], ac, am,
        rec_c1.frag_lo, rec_c1.frag_hi, rec_c1.frag_cuts, ff1, fm1,
        mu_cons_override=0.15,
    )
    f_hi = score_candidate_analog_pair(
        mz_q, w_q, pmz_q, PROTON_MASS, mz_a, w_a, delta_m, 0.85,
        rec_c1.atom_feat.shape[0], ac, am,
        rec_c1.frag_lo, rec_c1.frag_hi, rec_c1.frag_cuts, ff1, fm1,
        mu_cons_override=0.85,
    )
    # Upstream mu_cons perturbation must actually change mu_cons and centered features
    assert f_lo[3] != f_hi[3]
    assert f_lo[13] != f_hi[13] and f_lo[14] != f_hi[14] and f_lo[25] != f_hi[25]

    torch.manual_seed(1)
    model = SpecDeltaNetV1(SpecDeltaConfig(d_model=32, n_heads=2, n_layers=1, d_shift=16)).eval()
    v = torch.ones(1, 1, 1, dtype=torch.bool)
    _, s_lo = model(torch.from_numpy(f_lo).view(1, 1, 1, N_PAIR_FEATURES), v)
    _, s_hi = model(torch.from_numpy(f_hi).view(1, 1, 1, N_PAIR_FEATURES), v)
    assert torch.allclose(s_lo, s_hi, atol=0.0, rtol=0.0)


def test_embargo_hard_rivals_and_canonical_keto_enol_keys() -> None:
    """Verify live embargo filtering via real `metric_keys()` (bytes->str decode) and canonical keto/enol parity."""
    import polars as pl

    from casmi.chem import metric_keys
    from casmi.specworld.specdelta import (
        _decode_mkey,
        canonical_keys_for_candidates,
        filter_embargoed_mc_rows,
        select_query_only_top_m_analogs,
    )

    # 1. Real `metric_keys()` returns bytes; `_decode_mkey` & `canonical_keys_for_candidates` must decode cleanly
    raw_mks = metric_keys(["CC(=O)C", "CC(O)=C", "c1ccccc1"])
    decoded = [_decode_mkey(k) for k in raw_mks.tolist()]
    assert decoded[0] == "CSCPPACGZOOCGX" and decoded[1] == "CSCPPACGZOOCGX"
    assert not decoded[0].startswith("b'")

    df_taut = pl.DataFrame({"smiles": ["CC(=O)C", "CC(O)=C"]})
    ks = canonical_keys_for_candidates(df_taut)
    assert ks == ["CSCPPACGZOOCGX", "CSCPPACGZOOCGX"]

    # 2. Fail-closed when only raw ik14 is present (no metric_key/key/smiles)
    with pytest.raises(ValueError, match="refusing unsafe raw 'ik14' fallback"):
        canonical_keys_for_candidates(pl.DataFrame({"ik14": ["AAAAAAAAAAAAAA"]}))

    # 3. Live embargo filtering on cached hard-rival rows using REAL `metric_keys()` output!
    mc_rows = np.array([[10, 20, 30, -1], [20, 40, 50, 60]], dtype=np.int64)
    # Row 20 is acetone (embargoed via real decoded metric_key!), Row 40 is enol tautomer (also embargoed!)
    lut = {10: decoded[2], 20: decoded[0], 30: "CLEANKEY000002", 40: decoded[1], 50: "CLEANKEY000003"}
    forbid = {"CSCPPACGZOOCGX"}
    filtered, n_drop = filter_embargoed_mc_rows(mc_rows, lut, forbid)
    assert n_drop == 4  # row 20 (x2), row 40 (x1), row 60 missing (x1)
    assert filtered.tolist() == [[10, -1, 30, -1], [-1, -1, 50, -1]]

    # 4. Query-only top-M selection parity: never pre-removes owner key at rank 0
    top_i = np.array([0, 1, 2, 3], dtype=np.int64)
    top_v = np.array([0.99, 0.85, 0.80, 0.75], dtype=np.float32)
    bank_keys = ["CSCPPACGZOOCGX", "KEY00000000001", "KEY00000000002", "KEY00000000003"]
    pol_rows = np.array([10, 20, 30, 40], dtype=np.int64)
    sel = select_query_only_top_m_analogs(top_i, top_v, bank_keys, pol_rows, top_m=2)
    assert [idx for idx, _ in sel] == [0, 1]


def test_swapguard_strict_derangement_and_fail_closed_metrics() -> None:
    """Verify closed 1-to-1 derangement (preserving 2-cycles), full-panel 80% denominator, and fail-closed NaNs."""
    import math

    import polars as pl

    from casmi.specworld.specdelta import (
        build_matched_swapguard_perm as _build_matched_swapguard_perm,
    )
    from casmi.specworld.specdelta import (
        swapguard_metrics as _swapguard_metrics,
    )

    # Stratum A: bags 0&1 share scan 100, bags 2&3 disjoint; Stratum B: 2-cycle (10,11) + dead-end (12 shares scan with both 10 & 11); Singleton C: 99
    bags = pl.DataFrame(
        {
            "bag_id": [0, 1, 2, 3, 10, 11, 12, 99],
            "spectra": [[100, 101], [100, 102], [103], [104], [200], [201], [200, 201], [300]],
            "truth_formula": ["C10H10O", "C10H10O", "C11H12O", "C12H14O", "C20H20O2", "C21H22O2", "C22H24O2", "C30H30O3"],
            "pool": ["np", "np", "np", "np", "pub", "pub", "pub", "solo"],
            "adducts": [["[M+H]+"]] * 8,
        }
    )
    pmap = _build_matched_swapguard_perm(bags)
    # Singleton 99 and dead-end 12 must NOT be matched; valid 2-cycle (10 <-> 11) MUST survive!
    assert 99 not in pmap and 12 not in pmap
    assert set(pmap.keys()) == {0, 1, 2, 3, 10, 11}
    # Closed bijection: set(donors) == set(targets)!
    scans_to_bid = {tuple(r[1]): int(r[0]) for r in bags.select("bag_id", "spectra").iter_rows()}
    donors_set = {scans_to_bid[tuple(v)] for v in pmap.values()}
    assert donors_set == set(pmap.keys()), "Derangement is not a closed bijection!"

    scan_by_bid = {int(r[0]): set(r[1]) for r in bags.select("bag_id", "spectra").iter_rows()}
    pool_by_bid = {int(r[0]): str(r[1]) for r in bags.select("bag_id", "pool").iter_rows()}
    form_by_bid = {int(r[0]): str(r[1]) for r in bags.select("bag_id", "truth_formula").iter_rows()}
    for bid, d_scans in pmap.items():
        d_bid = scans_to_bid[tuple(d_scans)]
        assert d_bid != bid
        assert pool_by_bid[d_bid] == pool_by_bid[bid]
        assert form_by_bid[d_bid] != form_by_bid[bid]
        assert scan_by_bid[bid].isdisjoint(set(d_scans))

    # Fail-closed metrics: constant scores -> NaN & pass_strict=False
    const_df = pl.DataFrame(
        {
            "bag_id": [0, 0, 0, 1, 1, 1],
            "ik14": ["A", "B", "C", "D", "E", "F"],
            "is_true": [True, False, False, True, False, False],
            "s": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    res = _swapguard_metrics(const_df, const_df, "s", n_panel_total=2)
    assert math.isnan(res["med_rho"]) and math.isnan(res["z_perm_true"])
    assert res["pass_strict"] is False

    # Required explicit n_panel_total: even if all 10 scored bags match, n_panel_total=100 MUST fail (10 < 80)!
    rows_r, rows_p = [], []
    for b in range(10):
        for k in range(4):
            rows_r.append((b, f"K{k}", k == 0, float(3 - k)))
            rows_p.append((b, f"K{k}", k == 0, float(k)))
    df_r = pl.DataFrame(rows_r, schema=["bag_id", "ik14", "is_true", "s"], orient="row")
    df_p = pl.DataFrame(rows_p, schema=["bag_id", "ik14", "is_true", "s"], orient="row")
    res_cov = _swapguard_metrics(df_r, df_p, "s", n_panel_total=100)
    assert res_cov["n_panel_total"] == 100 and res_cov["n_total"] == 10
    assert res_cov["pass_strict"] is False


def test_owner_scan_lists_store_row_schema(tmp_path) -> None:
    """Verify `load_owner_scan_lists` projects `store_row` (not `row`), filters HR & polarity, and caps at max_scans."""
    import polars as pl

    from casmi.specworld.specdelta import load_owner_scan_lists

    sp_path = tmp_path / "spectra.parquet"
    pl.DataFrame(
        {
            "mol_id": [1, 1, 1, 1, 2, 3],
            "store_row": [10, 11, 12, 13, 20, 30],
            "mode": ["positive", "positive", "negative", "positive", "negative", "positive"],
            "high_res": [True, True, True, False, True, False],
        }
    ).write_parquet(sp_path)

    scan_lists = load_owner_scan_lists(
        sp_path,
        np.array([1, 2, 3], dtype=np.int64),
        np.array([False, True, False], dtype=np.bool_),
        np.array([99, 98, 97], dtype=np.int64),
        max_scans=8,
    )
    # mol 1 pos HR -> [10, 11] (excludes neg row 12 and low-res row 13)
    # mol 2 neg HR -> [20]
    # mol 3 pos HR empty -> falls back to [97]
    assert scan_lists == [[10, 11], [20], [97]]


def test_sodium_adduct_carrier_mass_matching() -> None:
    """Verify `[M+Na]+` carrier mass resolution (+22.98922 Da) restores conserved explained weight."""
    from casmi.analogs_embed import adduct_neutral_offset_lut
    from casmi.specworld.specdelta import resolve_store_carrier_mass, score_candidate_analog_pair

    add_off_lut, _ = adduct_neutral_offset_lut(["[M+H]+", "[M+Na]+", "[M-H]-"])
    cm_na = resolve_store_carrier_mass(1, add_off_lut, is_neg=False)
    cm_h = resolve_store_carrier_mass(0, add_off_lut, is_neg=False)
    assert cm_na == pytest.approx(22.98922, abs=1e-3)
    assert cm_h == pytest.approx(PROTON_MASS, abs=1e-3)

    # Synthetic [M+Na]+ conserved peak for phenyl-CO fragment: neutral C7H4O (104.02621) + Na+ (22.98922)
    smi_a = "O=C(c1ccccc1)c1ccc(O)cc1"
    smi_c1 = "Cc1cc(O)ccc1C(=O)c1ccccc1"
    rec_a, _, _, mass_a = _pack_mol(smi_a)
    rec_c1, ff1, fm1, mass_c1 = _pack_mol(smi_c1)
    h_a = wl_atom_hashes(rec_a.atom_feat, rec_a.bonds, rec_a.bond_feat)
    h_c = wl_atom_hashes(rec_c1.atom_feat, rec_c1.bonds, rec_c1.bond_feat)
    ac, am = atom_conservation_scores(h_c, h_a)

    mz_na = np.array([104.02621 + cm_na], dtype=np.float64)
    w_one = np.array([1.0], dtype=np.float32)
    pmz_na = mass_c1 + cm_na
    delta_m = mass_c1 - mass_a

    f_wrong_h = score_candidate_analog_pair(
        mz_na, w_one, pmz_na, cm_h, mz_na, w_one, delta_m, 0.85,
        rec_c1.atom_feat.shape[0], ac, am,
        rec_c1.frag_lo, rec_c1.frag_hi, rec_c1.frag_cuts, ff1, fm1,
    )
    f_right_na = score_candidate_analog_pair(
        mz_na, w_one, pmz_na, cm_na, mz_na, w_one, delta_m, 0.85,
        rec_c1.atom_feat.shape[0], ac, am,
        rec_c1.frag_lo, rec_c1.frag_hi, rec_c1.frag_cuts, ff1, fm1,
    )
    assert f_wrong_h[8] == pytest.approx(0.0)
    assert f_right_na[8] == pytest.approx(1.0)

    # 2-scan alignment regression: scan 0 has NaN precursor + [M+Na]+ carrier, scan 1 has finite precursor + [M+H]+
    from casmi.specworld.specdelta import resolve_first_valid_precursor_and_carrier

    pmz_sel, cm_sel = resolve_first_valid_precursor_and_carrier(
        [float("nan"), 301.142], [1, 0], add_off_lut, is_neg=False
    )
    assert pmz_sel == pytest.approx(301.142)
    assert cm_sel == pytest.approx(PROTON_MASS, abs=1e-3)

    # Negative-mode missing-precursor parity: both helpers return -PROTON_MASS when no scan has a valid precursor
    from types import SimpleNamespace

    from casmi.specworld.specdelta import build_consensus_from_packed

    pmz_neg, cm_neg = resolve_first_valid_precursor_and_carrier([float("nan")], [2], add_off_lut, is_neg=True)
    fake_sp = SimpleNamespace(
        precursor_mz=np.array([float("nan")]),
        off=np.array([0, 1]),
        mz=np.array([150.0]),
        w=np.array([1.0], dtype=np.float32),
        charge=np.array([-1]),
        carrier_mass=np.array([float("nan")]),
    )
    _, _, pmz_pk, cm_pk, _ = build_consensus_from_packed(fake_sp, [0])
    assert pmz_neg == 0.0 and pmz_pk == 0.0
    assert cm_neg == pytest.approx(-PROTON_MASS) and cm_pk == pytest.approx(-PROTON_MASS)


def test_promote_verified_artifacts_atomic_rollback_on_failure(tmp_path) -> None:
    """Verify immutable generation staging + single atomic symlink flip (`current -> generations/gen_*`)."""
    import os

    import polars as pl

    from casmi.specworld.specdelta import promote_verified_artifacts

    out_dir = tmp_path / "run"
    out_dir.mkdir()
    cand_pt = out_dir / "candidate.pt"
    cand_pt.write_bytes(b"OLD_WEIGHTS")
    df_old = pl.DataFrame({"qid": [1], "ik14": ["OLD"], "sdelta_score": [0.1]})
    df_new = pl.DataFrame({"qid": [1], "ik14": ["NEW"], "sdelta_score": [0.9]})

    # 1. Publish generation 1
    gen1 = promote_verified_artifacts(
        cand_pt, out_dir,
        {"h1.parquet": df_old, "np500.parquet": df_old},
        ["sdelta_score"], {"promoted": True},
    )
    cur = out_dir / "current"
    assert cur.is_symlink() and cur.resolve() == gen1.resolve()
    assert (cur / "best.pt").read_bytes() == b"OLD_WEIGHTS"
    assert pl.read_parquet(cur / "export/h1.parquet")["ik14"].to_list() == ["OLD"]

    # 2. Failure during generation 2 staging leaves `current` pointing to gen1 untouched and cleans gen2!
    cand_pt.write_bytes(b"NEW_WEIGHTS")

    def _boom_on_second(df: pl.DataFrame, dst) -> None:
        if dst.name == "np500.parquet":
            raise OSError("simulated disk full")
        df.write_parquet(dst)

    with pytest.raises(OSError, match="simulated disk full"):
        promote_verified_artifacts(
            cand_pt, out_dir,
            {"h1.parquet": df_new, "np500.parquet": df_new},
            ["sdelta_score"], {"promoted": True},
            write_parquet_fn=_boom_on_second,
        )
    assert cur.resolve() == gen1.resolve()
    assert (cur / "best.pt").read_bytes() == b"OLD_WEIGHTS"
    assert pl.read_parquet(cur / "export/h1.parquet")["ik14"].to_list() == ["OLD"]
    assert len(list((out_dir / "generations").iterdir())) == 1

    # 3. Clean generation 2 switches `current` atomically in EXACTLY ONE os.replace call!
    replace_calls = {"n": 0}

    def _counting_replace(src, dst) -> None:
        replace_calls["n"] += 1
        os.replace(src, dst)

    gen2 = promote_verified_artifacts(
        cand_pt, out_dir,
        {"h1.parquet": df_new, "np500.parquet": df_new},
        ["sdelta_score"], {"promoted": True},
        replace_fn=_counting_replace,
    )
    assert replace_calls["n"] == 1
    assert cur.resolve() == gen2.resolve()
    assert (cur / "best.pt").read_bytes() == b"NEW_WEIGHTS"
    assert pl.read_parquet(cur / "export/h1.parquet")["ik14"].to_list() == ["NEW"]
    import json

    rep_d = json.loads((cur / "eval_report.json").read_text())
    assert rep_d["generation_dir"] == str(gen2.resolve())
    assert "current" not in rep_d["export_dir"] and str(gen2.resolve()) in rep_d["export_dir"]


def test_v2_neutral_loss_delta_and_vanished_contradictions() -> None:
    """Verify SpecDelta v2 44-dim neutral-loss delta alignment and vanished-peak contradictions."""
    from casmi.specworld.specdelta import (
        N_PAIR_FEATURES_V2,
        score_candidate_against_analogs_v2,
    )

    smi_a = "O=C(c1ccccc1)c1ccc(O)cc1"
    smi_c1 = "Cc1cc(O)ccc1C(=O)c1ccccc1"  # methyl on Ring 2 (+14.01565)
    smi_c2 = "Cc1ccc(C(=O)c2ccc(O)cc2)cc1"  # methyl on Ring 1 (+14.01565)

    rec_a, _, _, mass_a = _pack_mol(smi_a)
    rec_c1, ff1, fm1, mass_c1 = _pack_mol(smi_c1)
    rec_c2, ff2, fm2, mass_c2 = _pack_mol(smi_c2)
    h_a = wl_atom_hashes(rec_a.atom_feat, rec_a.bonds, rec_a.bond_feat)
    h_c1 = wl_atom_hashes(rec_c1.atom_feat, rec_c1.bonds, rec_c1.bond_feat)
    h_c2 = wl_atom_hashes(rec_c2.atom_feat, rec_c2.bonds, rec_c2.bond_feat)

    delta_m = mass_c1 - mass_a
    pmz_a = mass_a + PROTON_MASS
    pmz_q = mass_c1 + PROTON_MASS

    # Analog A has Ring 1 ion (105.0335 -> NL is Ring 2) and Ring 2 ion (121.0284 -> NL is Ring 1)
    # Query C1 has conserved Ring 1 ion (105.0335 -> shifted NL = Ring 2 + CH2) and shifted Ring 2 ion (135.0441 -> conserved NL = Ring 1)
    mz_a = np.array([105.03349, 121.02841], dtype=np.float64)
    w_a = np.array([0.5, 0.5], dtype=np.float32)
    mz_q = np.array([105.03349, 121.02841 + delta_m], dtype=np.float64)
    w_q = np.array([0.6, 0.4], dtype=np.float32)

    def _run_v2(rec, h_c, ff, fm, mass, mz_q_in, w_q_in):
        return score_candidate_against_analogs_v2(
            mz_q_in, w_q_in, pmz_q, PROTON_MASS, mass,
            h_c, rec.frag_lo, rec.frag_hi, rec.frag_cuts, ff, fm,
            np.array([1], dtype=np.uint8), np.array([0.85], dtype=np.float32),
            np.array([mass_a], dtype=np.float64), np.array([pmz_a], dtype=np.float64),
            mz_a, w_a, np.array([0, len(mz_a)], dtype=np.int32),
            h_a, np.array([0, h_a.shape[0]], dtype=np.int32), False, 0,
        )[0]

    f1 = _run_v2(rec_c1, h_c1, ff1, fm1, mass_c1, mz_q, w_q)
    f2 = _run_v2(rec_c2, h_c2, ff2, fm2, mass_c2, mz_q, w_q)
    assert f1.shape == (N_PAIR_FEATURES_V2,)
    # Both conserved NL (index 26) and shifted NL (index 27) must match!
    assert f1[26] == pytest.approx(1.0)
    assert f1[27] == pytest.approx(1.0)
    # C1 has positive complementary-NL alignment on BOTH conserved NL (idx 30) and shifted NL (idx 31), beating C2!
    assert f1[30] > f2[30], f"Expected C1 nl_cons_comp_centered_sum > C2: {f1[30]} vs {f2[30]}"
    assert f1[31] > f2[31], f"Expected C1 nl_shift_comp_centered_sum > C2: {f1[31]} vs {f2[31]}"
    assert f1[43] > f2[43] and f1[43] > 0.0 and f2[43] < 0.0

    # Vanished peak test: 121.0284 vanished completely (neither at 121.0284 nor at 135.0441)
    mz_q_van = np.array([105.03349], dtype=np.float64)
    w_q_van = np.array([1.0], dtype=np.float32)
    fv1 = _run_v2(rec_c1, h_c1, ff1, fm1, mass_c1, mz_q_van, w_q_van)
    fv2 = _run_v2(rec_c2, h_c2, ff2, fm2, mass_c2, mz_q_van, w_q_van)
    assert fv1[36] == pytest.approx(0.5)  # strong vanished peak weight >= 0.05
    # C2 left Ring 2 intact -> higher zero-shift contradiction (idx 37 & 39), lower modified-site vanish support (idx 38)
    assert fv2[37] > fv1[37], f"Expected C2 vanish_zero_contra_pos > C1: {fv2[37]} vs {fv1[37]}"
    assert fv1[38] > fv2[38], f"Expected C1 vanish_mod_support > C2: {fv1[38]} vs {fv2[38]}"
    assert fv2[39] > fv1[39], f"Expected C2 vanish_strong_contra > C1: {fv2[39]} vs {fv1[39]}"


def test_v2_sibling_contrast_permutation_equivariance_and_mu_cons_invariance() -> None:
    """Verify SpecDeltaNetV2 permutation equivariance over K siblings, exact zero masking, and 0.0 ULP mu_cons invariance."""
    import torch

    from casmi.specworld.specdelta import N_PAIR_FEATURES_V2, score_candidate_analog_pair_v2
    from casmi.specworld.specdelta_model import SpecDeltaNetV2, SpecDeltaV2Config

    torch.manual_seed(42)
    # Default config param count should be in the compact ~2.0-2.8M range
    full_model = SpecDeltaNetV2(SpecDeltaV2Config())
    assert 2_000_000 <= full_model.param_count() <= 2_900_000

    model = SpecDeltaNetV2(
        SpecDeltaV2Config(d_model=64, n_heads=4, n_analog_layers=2, n_sibling_layers=1, ffn_dim=96, d_shift=32)
    ).eval()

    x = torch.randn(2, 6, 8, N_PAIR_FEATURES_V2)
    valid = torch.ones(2, 6, 8, dtype=torch.bool)
    cand_valid = torch.ones(2, 6, dtype=torch.bool)
    cand_valid[0, 5] = False  # padded candidate slot
    valid[1, 3, :] = False    # candidate with 0 valid analogs

    sf, ss = model(x, valid, cand_valid)
    assert sf.shape == (2, 6) and ss.shape == (2, 6)
    assert torch.isfinite(sf).all() and torch.isfinite(ss).all()
    assert float(sf[0, 5].item()) == 0.0 and float(ss[0, 5].item()) == 0.0
    assert float(sf[1, 3].item()) == 0.0 and float(ss[1, 3].item()) == 0.0

    # Permutation equivariance over K siblings!
    perm = torch.tensor([3, 0, 5, 2, 4, 1], dtype=torch.long)
    sf_p, ss_p = model(x[:, perm], valid[:, perm], cand_valid[:, perm])
    assert torch.allclose(sf_p, sf[:, perm], atol=1e-5, rtol=1e-5)
    assert torch.allclose(ss_p, ss[:, perm], atol=1e-5, rtol=1e-5)

    # Upstream mu_cons perturbation MUST leave sdelta_shift_align 0.0 ULP invariant!
    smi_a = "O=C(c1ccccc1)c1ccc(O)cc1"
    smi_c1 = "Cc1cc(O)ccc1C(=O)c1ccccc1"
    rec_a, _, _, mass_a = _pack_mol(smi_a)
    rec_c1, ff1, fm1, mass_c1 = _pack_mol(smi_c1)
    h_a = wl_atom_hashes(rec_a.atom_feat, rec_a.bonds, rec_a.bond_feat)
    h_c = wl_atom_hashes(rec_c1.atom_feat, rec_c1.bonds, rec_c1.bond_feat)
    ac, am = atom_conservation_scores(h_c, h_a)
    mz_a = np.array([105.03349, 121.02841], dtype=np.float64)
    w_a = np.array([0.5, 0.5], dtype=np.float32)
    delta_m = mass_c1 - mass_a
    mz_q = np.array([105.03349, 121.02841 + delta_m], dtype=np.float64)
    w_q = np.array([0.7, 0.3], dtype=np.float32)

    f_lo = score_candidate_analog_pair_v2(
        mz_q, w_q, mass_c1 + PROTON_MASS, PROTON_MASS, mz_a, w_a, mass_a + PROTON_MASS, delta_m, 0.85,
        rec_c1.atom_feat.shape[0], ac, am, rec_c1.frag_lo, rec_c1.frag_hi, rec_c1.frag_cuts, ff1, fm1,
        mu_cons_override=0.15,
    )
    f_hi = score_candidate_analog_pair_v2(
        mz_q, w_q, mass_c1 + PROTON_MASS, PROTON_MASS, mz_a, w_a, mass_a + PROTON_MASS, delta_m, 0.85,
        rec_c1.atom_feat.shape[0], ac, am, rec_c1.frag_lo, rec_c1.frag_hi, rec_c1.frag_cuts, ff1, fm1,
        mu_cons_override=0.85,
    )
    assert f_lo[30] != f_hi[30] and f_lo[43] != f_hi[43]
    v = torch.ones(1, 1, 1, dtype=torch.bool)
    cv = torch.ones(1, 1, dtype=torch.bool)
    _, s_lo = model(torch.from_numpy(f_lo).view(1, 1, 1, N_PAIR_FEATURES_V2), v, cv)
    _, s_hi = model(torch.from_numpy(f_hi).view(1, 1, 1, N_PAIR_FEATURES_V2), v, cv)
    assert torch.allclose(s_lo, s_hi, atol=0.0, rtol=0.0)


def test_p1_audit_fixes_k64_rescore_primary_export_and_ik14_join(tmp_path) -> None:
    """Regression tests for codex-retainer P1 fixes:
    1. `score_prepacked_eval_v2(keep_bag_ik_keys=...)` rescores the filtered sibling slate BEFORE attention.
    2. `promote_verified_artifacts` filters out `variant == 'truth_masked'` rows (never .max() across variants).
    3. `attach_extra_physics_parquets` joins on `('qid', 'ik14')` when both have `ik14`, recovering tautomer scores.
    """
    import sys
    from pathlib import Path

    import polars as pl
    import torch

    from casmi.specworld.clean_slim_issuer import attach_extra_physics_parquets
    from casmi.specworld.specdelta import N_PAIR_FEATURES_V2, promote_verified_artifacts
    from casmi.specworld.specdelta_model import SpecDeltaNetV2, SpecDeltaV2Config

    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.specworld.train_eval_specdelta_v2 import score_prepacked_eval_v2

    # 1. k64 slate rescoring differs from post-filtering k128 sibling-contrast logits
    p_dir = tmp_path / "panel"
    p_dir.mkdir()
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, 4, N_PAIR_FEATURES_V2)).astype(np.float16)
    v = np.ones((4, 4), dtype=np.bool_)
    np.save(p_dir / "x.npy", x)
    np.save(p_dir / "valid.npy", v)
    pl.DataFrame(
        {
            "bag_id": [1, 1, 1, 1],
            "qid": [10, 10, 10, 10],
            "ik14": ["A", "B", "C", "D"],
            "formula": ["C10H10O"] * 4,
            "is_true": [True, False, False, False],
        }
    ).write_parquet(p_dir / "meta.parquet")

    m = SpecDeltaNetV2(
        SpecDeltaV2Config(d_model=32, n_heads=2, n_analog_layers=1, n_sibling_layers=1, ffn_dim=32, d_shift=16)
    ).eval()
    df_all, _ = score_prepacked_eval_v2(m, p_dir, torch.device("cpu"))
    df_sub, _ = score_prepacked_eval_v2(m, p_dir, torch.device("cpu"), keep_bag_ik_keys={(1, "A"), (1, "B")})
    assert df_sub.height == 2 and set(df_sub["ik14"].to_list()) == {"A", "B"}
    # Scores on {A, B} alone MUST differ from {A, B} inside {A, B, C, D} (true sibling-contrast rescoring!)
    s_all_ab = df_all.filter(pl.col("ik14").is_in(["A", "B"])).sort("ik14")["sdelta_score"].to_numpy()
    s_sub_ab = df_sub.sort("ik14")["sdelta_score"].to_numpy()
    assert not np.allclose(s_all_ab, s_sub_ab, atol=1e-6)

    # 2. promote_verified_artifacts drops truth_masked rows rather than taking .max() across variants
    out_dir = tmp_path / "pub"
    out_dir.mkdir()
    cand_pt = out_dir / "cand.pt"
    cand_pt.write_bytes(b"W")
    df_var = pl.DataFrame(
        {
            "qid": [1, 1],
            "ik14": ["K1", "K1"],
            "variant": ["primary", "truth_masked"],
            "sdelta_score": [0.25, 9.99],
        }
    )
    gen = promote_verified_artifacts(cand_pt, out_dir, {"np500.parquet": df_var}, ["sdelta_score"], {"promoted": True})
    exp = pl.read_parquet(gen / "export/np500.parquet")
    assert exp.height == 1 and exp["sdelta_score"][0] == pytest.approx(0.25)

    # 3. attach_extra_physics_parquets joins on (qid, ik14) when both have ik14 (preserving ik14 != metric_key tautomers)
    ext_p = tmp_path / "ext.parquet"
    pl.DataFrame({"qid": [1, 1], "ik14": ["TAUT_RAW_A", "STD_B"], "sdelta_score": [1.5, -0.5]}).write_parquet(ext_p)
    slate = pl.DataFrame(
        {
            "qid": [1, 1],
            "ik14": ["TAUT_RAW_A", "STD_B"],
            "metric_key": ["CANON_KEY_A", "STD_B"],
        }
    )
    enriched, cols = attach_extra_physics_parquets(slate, [ext_p])
    assert cols == ("sdelta_score",)
    assert enriched["sdelta_score"].to_list() == [1.5, -0.5]

    # 4. swapguard_metrics MUST exclude truth_masked bags from the MRR denominator (never halve perm_mrr!)
    from casmi.specworld.specdelta import swapguard_metrics

    sg_rows = []
    for b in range(12):
        # 12 primary bags (truth ranked #1 -> perm_mrr = 1.0!) + 12 truth_masked bags (no truth -> 0.0!)
        for k in range(4):
            sg_rows.append((b, f"K{k}", k == 0, "primary", float(3 - k)))
            sg_rows.append((100 + b, f"K{k}", False, "truth_masked", float(3 - k)))
    df_sg = pl.DataFrame(sg_rows, schema=["bag_id", "ik14", "is_true", "variant", "s"], orient="row")
    sg_res = swapguard_metrics(df_sg, df_sg, "s", n_panel_total=12)
    assert sg_res["n_total"] == 12
    assert sg_res["perm_mrr"] == pytest.approx(1.0)
    assert sg_res["rand_mrr"] == pytest.approx(0.52083, abs=1e-4)
    assert sg_res["pass_strict"] is False

    # 5. Primary-only Kuhn matching gives strictly distinct primary donors (`set(donors) == set(targets)`)
    from casmi.specworld.specdelta import build_matched_swapguard_perm, issuer_swapguard_metrics

    bags_mix = pl.DataFrame(
        {
            "bag_id": [0, 1, 2, 10, 11, 12],
            "variant": ["primary", "primary", "primary", "truth_masked", "truth_masked", "truth_masked"],
            "spectra": [[10], [20], [30], [10], [20], [30]],
            "truth_formula": ["C10H10O", "C11H12O", "C12H14O", "C10H10O", "C11H12O", "C12H14O"],
            "pool": ["np"] * 6,
            "adducts": [["[M+H]+"]] * 6,
        }
    )
    pmap_prim = build_matched_swapguard_perm(bags_mix.filter(pl.col("variant") == "primary"))
    assert set(pmap_prim.keys()) == {0, 1, 2}
    donor_scans = [tuple(v) for v in pmap_prim.values()]
    assert len(set(donor_scans)) == 3  # 0 donor reuse across primary targets!

    # 6. Pre-promotion issuer_swapguard_metrics fails closed on high perm_mrr even when only ~50% have truth
    r_rows, p_rows = [], []
    for q in range(20):
        for k in range(4):
            r_rows.append((q, f"K{k}", k == 0, float(3 - k)))
            # Only 10/20 perm queries contain truth, and all 10 rank truth #1 -> perm_mrr = 0.50 > 0.095 -> FAIL!
            p_rows.append((q, f"K{k}", (q < 10 and k == 0), float(3 - k)))
    ir_df = pl.DataFrame(r_rows, schema=["qid", "ik14", "is_true", "s"], orient="row")
    ip_df = pl.DataFrame(p_rows, schema=["qid", "ik14", "is_true", "s"], orient="row")
    isg = issuer_swapguard_metrics(ir_df, ip_df, "s", id_col="qid", n_panel_total=20)
    assert isg["n_with_truth_in_perm"] == 10
    assert isg["perm_mrr"] == pytest.approx(0.5)
    assert isg["pass_strict"] is False

    # 7. Truncating permuted scores to half the authoritative roster MUST fail closed (`roster_complete=False`, `pass_strict=False`)
    ip_good = pl.DataFrame(
        [(q, f"K{k}", (q < 10 and k == 0), float(k)) for q in range(20) for k in range(4)],
        schema=["qid", "ik14", "is_true", "s"],
        orient="row",
    )
    full_keys = ip_good.select("qid", "ik14").unique()
    isg_trunc = issuer_swapguard_metrics(
        ir_df, ip_good.head(ip_good.height // 2), "s", id_col="qid", n_panel_total=20, expected_perm_keys=full_keys
    )
    assert isg_trunc["roster_complete"] is False
    assert isg_trunc["pass_strict"] is False







