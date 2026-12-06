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
    """If any export write fails during staging, live best.pt & export parquets stay untouched and staging is cleaned."""
    import polars as pl

    from casmi.specworld.specdelta import promote_verified_artifacts

    run_dir = tmp_path / "run"
    exp_dir = tmp_path / "export"
    run_dir.mkdir()
    exp_dir.mkdir()
    cand_pt = run_dir / "candidate.pt"
    best_pt = run_dir / "best.pt"
    rep_p = run_dir / "eval_report.json"
    cand_pt.write_bytes(b"NEW_WEIGHTS")
    best_pt.write_bytes(b"OLD_WEIGHTS")
    live_h1 = exp_dir / "h1.parquet"
    pl.DataFrame({"qid": [1], "ik14": ["OLD"], "sdelta_score": [0.1]}).write_parquet(live_h1)

    df_new = pl.DataFrame({"qid": [1], "ik14": ["NEW"], "sdelta_score": [0.9]})

    def _boom_on_second(df: pl.DataFrame, dst) -> None:
        if dst.name == "np500.parquet":
            raise OSError("simulated disk full")
        df.write_parquet(dst)

    with pytest.raises(OSError, match="simulated disk full"):
        promote_verified_artifacts(
            cand_pt, best_pt, exp_dir, rep_p,
            {"h1.parquet": df_new, "np500.parquet": df_new},
            ["sdelta_score"], {"promoted": True},
            write_parquet_fn=_boom_on_second,
        )
    # Existing live artifacts untouched and staging directory cleaned up!
    assert best_pt.read_bytes() == b"OLD_WEIGHTS"
    assert pl.read_parquet(live_h1)["ik14"].to_list() == ["OLD"]
    assert not any(tmp_path.glob(".*_staging_*"))
    assert not any(tmp_path.glob(".*_backup_*"))

    # Inject failure on the 2nd os.replace (after h1.parquet was already replaced!): must restore h1.parquet!
    import os

    calls = {"n": 0}

    def _boom_on_second_replace(src, dst) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated replace failure")
        os.replace(src, dst)

    with pytest.raises(OSError, match="simulated replace failure"):
        promote_verified_artifacts(
            cand_pt, best_pt, exp_dir, rep_p,
            {"h1.parquet": df_new, "np500.parquet": df_new},
            ["sdelta_score"], {"promoted": True},
            replace_fn=_boom_on_second_replace,
        )
    assert best_pt.read_bytes() == b"OLD_WEIGHTS"
    assert pl.read_parquet(live_h1)["ik14"].to_list() == ["OLD"]
    assert not (exp_dir / "np500.parquet").exists()
    assert not any(tmp_path.glob(".*_staging_*"))
    assert not any(tmp_path.glob(".*_backup_*"))

    # Happy path promotes cleanly
    promote_verified_artifacts(
        cand_pt, best_pt, exp_dir, rep_p,
        {"h1.parquet": df_new, "np500.parquet": df_new},
        ["sdelta_score"], {"promoted": True},
    )
    assert best_pt.read_bytes() == b"NEW_WEIGHTS"
    assert pl.read_parquet(live_h1)["ik14"].to_list() == ["NEW"]
    assert rep_p.is_file()


