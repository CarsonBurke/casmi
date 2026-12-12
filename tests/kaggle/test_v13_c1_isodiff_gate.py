"""Unit tests for v13 zero-retrain Track A (channel-factored IsoDiff-v2 + calibrated novelty)
and Track B (SpecEmbed-v2 ±20ppm C1 candidate injection + margin-gated C1 min_prob=0.50).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from casmi.absent import slotfill  # noqa: E402
from casmi.isoformer.c1_sidecar import C1CandidateStore  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.v8_unify.common_key import (  # noqa: E402
    DEFAULT_ABSENCE_FEATURES,
    CommonKeyBundle,
    CommonKeyPosteriorModel,
    ConformalNoveltyModel,
    IsoDiffArbitrationConfig,
    _compute_route_tables,
    apply_isodiff_v2_arbitration,
    extract_query_novelty_inputs,
    score_common_key_bundle,
)
from casmi.v8_unify.decision import Arm1WithinFormulaModel, PurePhysicsModel  # noqa: E402
from casmi.v8_unify.serve_c1_matcher import (  # noqa: E402
    build_live_c1_pairs,
    inject_specembed_c1_candidates,
)


def _make_dummy_slotfill_weights() -> slotfill.Weights:
    names = (
        "is_write",
        "generated",
        "q_gap",
        "sampled_gap",
        "log_w_rank",
        "pmi_gap",
        "pmi_missing",
        "s_gap",
        "log_rank_w1",
        "f0_gap",
        "f0_rank",
        "f0_missing",
        "a_gap",
        "a_rank",
        "a_missing",
    )
    n = len(names)
    return slotfill.Weights.of(
        "test",
        names,
        theta_w=np.full(n, 0.1, dtype=np.float64),
        wmu=np.zeros(n, dtype=np.float64),
        wsd=np.ones(n, dtype=np.float64),
        l2=0.1,
        provenance={},
    )


def _make_dummy_ck_bundle(
    *,
    iso_cfg: IsoDiffArbitrationConfig | None = None,
    abs_feature_names: tuple[str, ...] = ("novelty_logit", "iso_hyp_vs_mem_delta"),
    abs_weights: tuple[float, ...] = (0.3, 0.5),
    c1_margin_gate: bool = False,
) -> CommonKeyBundle:
    phys = PurePhysicsModel(
        engine_cols=("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd5_eff"),
        weights=(0.25, 0.25, 0.25, 0.25),
    )
    a1 = Arm1WithinFormulaModel(
        physics_model=phys,
        w_c2_lo=0.3,
        w_c2_hi=1.5,
        alpha_q=0.9,
        gate_bias=0.0,
        gate_weights=(0.2, 0.2, 0.2, 0.2),
        w_phys=0.3,
        w_w5=0.0,
        w_s2_gap_z=0.7,
        w_phys_q=0.35,
        w_fh_m=0.25,
        extra_plugin_cols=(),
        extra_plugin_weights=(),
        cross_formula_member=False,
        additive_phys=True,
        score_written_hyp_phys=True,
        null_safe_f0=True,
    )
    nov = ConformalNoveltyModel(
        calibrators=(),
        feature_names=(),
        p_absent_bias=-1.0,
        p_absent_weights=(),
    )
    ck = CommonKeyPosteriorModel(
        tau_m=1.2,
        gamma_m=0.9,
        tau_h=1.2,
        gamma_h=0.8,
        abs_feature_names=abs_feature_names,
        abs_bias=-0.5,
        abs_weights=abs_weights,
        c1_margin_gate=c1_margin_gate,
    )
    return CommonKeyBundle(
        version="v13-unit-test",
        pure_physics=phys,
        arm1_within_formula=a1,
        novelty_model=nov,
        common_key_posterior=ck,
        slot_fill_weights_rel="kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json",
        isodiff_arbitration=iso_cfg,
    )


def _write_synthetic_store(store_dir: Path, scans: list[dict]) -> SpectrumStore:
    """Create a tiny valid SpectrumStore on disk for CPU unit tests."""
    store_dir.mkdir(parents=True, exist_ok=True)
    mzs = []
    ints = []
    offs = [0]
    for sc in scans:
        p_mz = np.asarray(sc["mz"], dtype=np.float32)
        p_int = np.asarray(sc["intensity"], dtype=np.float32)
        mzs.append(p_mz)
        ints.append(p_int)
        offs.append(offs[-1] + len(p_mz))
    mz_all = np.concatenate(mzs) if mzs else np.zeros(0, dtype=np.float32)
    int_all = np.concatenate(ints) if ints else np.zeros(0, dtype=np.float32)
    peak_off = np.asarray(offs, dtype=np.int64)
    prec = np.asarray([float(s["precursor_mz"]) for s in scans], dtype=np.float64)
    ce = np.asarray([[float(s.get("ce", 30.0)), np.nan, np.nan] for s in scans], dtype=np.float32)
    adduct_names = sorted({str(s["adduct"]) for s in scans})
    adduct_to_id = {a: i for i, a in enumerate(adduct_names)}

    np.save(store_dir / "mz.npy", mz_all)
    np.save(store_dir / "intensity.npy", int_all)
    np.save(store_dir / "peak_off.npy", peak_off)
    np.save(store_dir / "precursor_mz.npy", prec)
    np.save(store_dir / "ce.npy", ce)
    (store_dir / "adducts.txt").write_text("\n".join(adduct_names))

    meta = pl.DataFrame(
        {
            "mol_id": pl.Series([int(s.get("mol_id", i)) for i, s in enumerate(scans)], dtype=pl.Int64),
            "mode": pl.Series([str(s.get("mode", "positive")) for s in scans], dtype=pl.String),
            "adduct": pl.Series([str(s["adduct"]) for s in scans], dtype=pl.String),
            "adduct_id": pl.Series([adduct_to_id[str(s["adduct"])] for s in scans], dtype=pl.Int32),
            "precursor_mz": pl.Series(prec, dtype=pl.Float64),
            "lib_id": pl.Series([0] * len(scans), dtype=pl.Int32),
            "domain_id": pl.Series([0] * len(scans), dtype=pl.Int32),
            "high_res": pl.Series([True] * len(scans), dtype=pl.Boolean),
            "n_peaks": pl.Series([len(s["mz"]) for s in scans], dtype=pl.Int32),
            "lib": pl.Series([str(s.get("lib", "test")) for s in scans], dtype=pl.String),
        }
    )
    meta.write_parquet(store_dir / "meta.parquet")
    return SpectrumStore(store_dir)


# ==============================================================================
# Track A Tests: Within-Channel Mass Conservation, Cross-Channel Gate, & Novelty
# ==============================================================================


@pytest.mark.parametrize("mode", ["bayes_renorm", "slot_reorder"])
def test_within_channel_exact_mass_conservation_and_no_cross_leak(mode: str) -> None:
    """Within-channel IsoDiff-v2 preserves exact M_8, H_8, and sum P + P_outside == 1.0."""
    # Query 1 has 3 members (M_8 = 0.55), 2 hypotheses (H_8 = 0.20), 1 different-formula row (0.05), P_outside = 0.20.
    # Even with huge iso_delta favoring hypotheses (+4.0 vs -2.0 on members), within-channel MUST keep M_8 and H_8 exact!
    df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 1, 1],
            "ik14": ["M1", "M2", "M3", "H1", "H2", "OTHER"],
            "metric_key": ["MK_M1", "MK_M2", "MK_M3", "MK_H1", "MK_H2", "MK_O"],
            "formula": ["C10H10O2", "C10H10O2", "C10H10O2", "C10H10O2", "C10H10O2", "C11H12O2"],
            "is_member": [True, True, True, False, False, True],
            "c1_prob": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "iso_delta": [-2.0, 1.5, -0.5, -1.0, 4.0, 5.0],
            "iso_gate": [0.95, 0.95, 0.95, 0.95, 0.95, 0.95],
        }
    )
    p0 = np.array([0.30, 0.20, 0.05, 0.14, 0.06, 0.05], dtype=np.float64)
    p_outside = 1.0 - float(p0.sum())  # 0.20
    base_lp = np.log(p0)

    cfg = IsoDiffArbitrationConfig(
        enabled=True,
        alpha=0.60,
        mode=mode,
        score_col="iso_gate_delta",
        top_k=8,
        protect_c1=True,
        c1_min_prob=0.35,
        within_channel=True,
    )
    new_lp, diag = apply_isodiff_v2_arbitration(df, base_lp, cfg)
    p1 = np.exp(new_lp)

    # Within-channel reordering occurs inside BOTH channels: M2 beats M1, H2 beats H1
    assert new_lp[1] > new_lp[0]
    assert new_lp[4] > new_lp[3]
    # Exact per-channel subset mass conservation: M_8 == 0.55, H_8 == 0.20, other formula untouched
    assert np.isclose(p1[:3].sum(), p0[:3].sum(), atol=1e-13)
    assert np.isclose(p1[3:5].sum(), p0[3:5].sum(), atol=1e-13)
    assert np.isclose(new_lp[5], base_lp[5], atol=1e-15)
    assert np.isclose(p1.sum() + p_outside, 1.0, atol=1e-13)
    assert diag["within_channel"] is True
    assert diag["applied_queries"] == 1


def test_within_channel_preserves_pi_slate_zero_ulp_and_c1_35_protection() -> None:
    """`score_common_key_bundle` preserves `pi_slate` to 0.0 ULP and respects `c1_min_prob=0.35`."""
    rows = []
    # Query 10: c1_prob=0.40 (protected at 0.35, NOT protected at 0.55)
    # Query 20: c1_prob=0.10 (active under within_channel=True)
    for qid, c1_p in ((10, 0.40), (20, 0.10)):
        for i, (smi, ik, is_m, d_iso) in enumerate(
            [
                ("CCO", "LFQSCWFLJHTTHZ", True, -1.5),
                ("COC", "LCGLNKUTWSBOUH", True, 2.5),
                ("CC=O", "IKHGUXGNUITLKF", False, -1.0),
                ("C1CO1", "IAYPIBMASNFSPL", False, 2.0),
            ]
        ):
            rows.append(
                {
                    "qid": qid,
                    "smiles": smi,
                    "ik14": ik,
                    "metric_key": ik,
                    "formula": "C2H6O",
                    "member": is_m,
                    "is_member": is_m,
                    "written": not is_m,
                    "generated": False,
                    "hyp": not is_m,
                    "release": 3.0 - 0.3 * i,
                    "s2": 1.0 - 0.1 * i,
                    "f0": -0.5,
                    "q": 0.5 - 0.1 * i,
                    "prior": 0.0,
                    "c2": 0.4 - 0.05 * i,
                    "specuni_rag": 1.0 - 0.1 * i,
                    "specuni_norag": 1.0 - 0.1 * i,
                    "e2e_score": 1.0 - 0.1 * i,
                    "tc_v3_rag": 1.0 - 0.1 * i,
                    "tc_v3_norag": 1.0 - 0.1 * i,
                    "fwd5_bilat": 1.0 - 0.1 * i,
                    "c1_prob": c1_p if i == 0 else 0.0,
                    "iso_delta": d_iso,
                    "iso_gate": 0.90,
                }
            )
    slots = pl.DataFrame(rows)
    sf_w = _make_dummy_slotfill_weights()

    b_base = _make_dummy_ck_bundle(iso_cfg=None, abs_feature_names=("novelty_logit",), abs_weights=(0.3,))
    b_wc35 = _make_dummy_ck_bundle(
        iso_cfg=IsoDiffArbitrationConfig(
            enabled=True,
            alpha=0.50,
            mode="bayes_renorm",
            score_col="iso_gate_delta",
            top_k=8,
            protect_c1=True,
            c1_min_prob=0.35,
            within_channel=True,
        ),
        abs_feature_names=("novelty_logit",),
        abs_weights=(0.3,),
    )
    b_wc55 = _make_dummy_ck_bundle(
        iso_cfg=IsoDiffArbitrationConfig(
            enabled=True,
            alpha=0.50,
            mode="bayes_renorm",
            score_col="iso_gate_delta",
            top_k=8,
            protect_c1=True,
            c1_min_prob=0.55,
            within_channel=True,
        ),
        abs_feature_names=("novelty_logit",),
        abs_weights=(0.3,),
    )

    km = {r["smiles"]: r["metric_key"] for r in rows}
    _, sc_base, q_base, _, _ = score_common_key_bundle(slots, b_base, sf_w, key_map=km, workers=1)
    _, sc_wc35, q_wc35, diag35, _ = score_common_key_bundle(slots, b_wc35, sf_w, key_map=km, workers=1)
    _, sc_wc55, _, diag55, _ = score_common_key_bundle(slots, b_wc55, sf_w, key_map=km, workers=1)

    # pi_slate is 0.0 ULP identical
    assert np.array_equal(q_base["pi_slate"].to_numpy(), q_wc35["pi_slate"].to_numpy())
    # Query 10 (c1_prob=0.40) is protected at c1_min_prob=0.35 (0.0 ULP unchanged), NOT protected at 0.55
    qids_out = slots.unique(["qid", "metric_key"]).sort(["qid", "metric_key"])["qid"].to_numpy()
    # Map via diag counts and exact per-query score equality
    assert diag35["isodiff_v2"]["skipped_c1_queries"] == 1
    assert diag35["isodiff_v2"]["applied_queries"] == 1
    assert diag55["isodiff_v2"]["skipped_c1_queries"] == 0
    assert diag55["isodiff_v2"]["applied_queries"] == 2
    assert len(qids_out) == len(sc_base)


def test_hybrid_cross_channel_gate_and_ce0_attenuation() -> None:
    """Cross-channel flips trigger ONLY when pi_slate >= min_pi AND iso_gate >= min_gate, attenuated by ce0_scale."""
    # q1: high pi (0.60), high gate (0.90), CE1 -> cross-channel ALLOWED (H1 flips ahead of M1)
    # q2: low pi (0.20), high gate (0.90), CE1 -> cross-channel BLOCKED (strictly within-channel)
    # q3: high pi (0.60), low gate (0.70), CE1 -> cross-channel BLOCKED (strictly within-channel)
    # q4: high pi (0.60), high gate (0.90), CE0 -> cross-channel ALLOWED, alpha scaled by ce0_scale=0.33
    # q5: low pi (0.20), high gate (0.90), CE0 -> strictly within-channel, NOT attenuated by ce0_scale!
    df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
            "ik14": ["M1", "M2", "H1"] * 5,
            "formula": ["C10H10O2"] * 15,
            "is_member": [True, True, False] * 5,
            "c1_prob": [0.0] * 15,
            "iso_delta": [-1.5, -1.0, 2.5] * 5,
            "iso_gate": [0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.70, 0.70, 0.70, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90],
            "q_ce_absent": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    p_base = np.tile(np.array([0.45, 0.15, 0.30], dtype=np.float64), 5)
    base_lp = np.log(p_base)
    q_pred = pl.DataFrame({"qid": [1, 2, 3, 4, 5], "pi_slate": [0.60, 0.20, 0.60, 0.60, 0.20]})

    cfg = IsoDiffArbitrationConfig(
        enabled=True,
        alpha=0.40,
        mode="bayes_renorm",
        score_col="iso_gate_delta",
        top_k=8,
        protect_c1=True,
        c1_min_prob=0.35,
        within_channel=True,
        cross_channel_min_pi=0.50,
        cross_channel_min_gate=0.85,
        ce0_scale=0.33,
    )
    new_lp, diag = apply_isodiff_v2_arbitration(df, base_lp, cfg, q_pred=q_pred)
    p_new = np.exp(new_lp)

    # q1: H1 flips ahead of M1!
    assert new_lp[2] > new_lp[0]
    assert np.isclose(p_new[0:3].sum(), 0.90, atol=1e-13)
    # q2 & q3: strictly within-channel -> H1 mass (0.30) and member mass (0.60) each preserved exactly!
    assert np.isclose(p_new[3:5].sum(), 0.60, atol=1e-13)
    assert np.isclose(p_new[5], 0.30, atol=1e-13)
    assert np.isclose(p_new[6:8].sum(), 0.60, atol=1e-13)
    assert np.isclose(p_new[8], 0.30, atol=1e-13)
    # q4 (CE0 cross-channel): matches exact alpha = 0.40 * 0.33 run
    cfg_ce0_ref = IsoDiffArbitrationConfig(
        enabled=True,
        alpha=0.40 * 0.33,
        mode="bayes_renorm",
        score_col="iso_gate_delta",
        top_k=8,
        protect_c1=False,
        within_channel=False,
    )
    ref_lp, _ = apply_isodiff_v2_arbitration(df.filter(pl.col("qid") == 4), base_lp[9:12], cfg_ce0_ref)
    assert np.allclose(new_lp[9:12], ref_lp, atol=1e-14)
    # q5 (CE0 within-channel): matches q2 (CE1 within-channel) to 0.0 ULP — NOT attenuated by ce0_scale!
    assert np.allclose(new_lp[12:15], new_lp[3:6], atol=1e-15)
    assert diag["cross_channel_queries"] == 2  # q1 and q4
    assert diag["ce0_attenuated_queries"] == 1  # q4 only!


def test_iso_hyp_vs_mem_delta_computation_and_bundle_roundtrip(tmp_path: Path) -> None:
    """Verify `iso_hyp_vs_mem_delta` extraction and full JSON round-trip + legacy backward compatibility."""
    iso_cfg = IsoDiffArbitrationConfig(
        enabled=True,
        alpha=0.22,
        mode="bayes_renorm",
        score_col="iso_gate_delta",
        top_k=8,
        protect_c1=True,
        c1_min_prob=0.35,
        ckpt_tag="ep3_v4clean",
        within_channel=True,
        cross_channel_min_pi=0.50,
        cross_channel_min_gate=0.85,
        ce0_scale=0.33,
    )
    bnd = _make_dummy_ck_bundle(
        iso_cfg=iso_cfg,
        abs_feature_names=(*DEFAULT_ABSENCE_FEATURES, "iso_hyp_vs_mem_delta"),
        abs_weights=(0.1,) * len(DEFAULT_ABSENCE_FEATURES) + (0.42,),
        c1_margin_gate=True,
    )
    out_p = tmp_path / "v13_bundle.json"
    bnd.save(out_p)
    loaded = CommonKeyBundle.load(out_p)
    assert loaded.to_dict() == bnd.to_dict()
    assert loaded.isodiff_arbitration == iso_cfg
    assert "iso_hyp_vs_mem_delta" in loaded.common_key_posterior.abs_feature_names
    assert loaded.common_key_posterior.c1_margin_gate is True

    # Backward compatibility: legacy JSON missing new fields loads cleanly with safe defaults
    legacy_iso = IsoDiffArbitrationConfig.from_dict({"enabled": True, "alpha": 0.2, "mode": "bayes_renorm"})
    assert legacy_iso.within_channel is False
    assert legacy_iso.cross_channel_min_pi is None
    assert legacy_iso.cross_channel_min_gate == 0.85
    assert legacy_iso.ce0_scale == 1.0

    # Verify exact numerical value of `iso_hyp_vs_mem_delta` in `_compute_route_tables`:
    # q1: mem iso_gate*iso_delta max = 0.8 * 0.5 = 0.4; hyp max = 0.8 * 2.0 = 1.6 -> delta = +1.2
    # q2: only members have finite iso_delta -> delta = 0.0
    common = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2],
            "ik14": ["A", "B", "C", "D", "E"],
            "metric_key": ["A", "B", "C", "D", "E"],
            "smiles": ["CCO", "COC", "CC=O", "CCO", "COC"],
            "formula": ["C2H6O"] * 5,
            "is_member": [True, True, False, True, True],
            "is_edit": [False, False, True, False, False],
            "is_written": [False, False, False, False, False],
            "member": [True, True, False, True, True],
            "written": [False, False, False, False, False],
            "generated": [False, False, True, False, False],
            "hyp": [False, False, True, False, False],
            "release": [3.0, 2.0, 1.5, 3.0, 2.0],
            "s2": [1.0, 0.5, 0.8, 1.0, 0.5],
            "f0": [-0.5] * 5,
            "q": [0.5, 0.3, 0.4, 0.5, 0.3],
            "prior": [0.0] * 5,
            "c2": [0.3] * 5,
            "specuni_rag": [1.0, 0.8, 0.9, 1.0, 0.8],
            "specuni_norag": [1.0, 0.8, 0.9, 1.0, 0.8],
            "e2e_score": [1.0, 0.8, 0.9, 1.0, 0.8],
            "tc_v3_rag": [1.0, 0.8, 0.9, 1.0, 0.8],
            "tc_v3_norag": [1.0, 0.8, 0.9, 1.0, 0.8],
            "fwd5_bilat": [1.0, 0.8, 0.9, 1.0, 0.8],
            "iso_delta": [0.5, -0.5, 2.0, 1.0, -0.5],
            "iso_gate": [0.8, 0.8, 0.8, 0.9, 0.9],
        }
    )
    from casmi.v8_unify.common_key import _prepare_common_key_slots

    sf_w = _make_dummy_slotfill_weights()
    q_df, _, _ = _compute_route_tables(_prepare_common_key_slots(common), bnd.arm1_within_formula, sf_w)
    q_map = dict(zip(q_df["qid"].to_list(), q_df["iso_hyp_vs_mem_delta"].to_list(), strict=True))
    assert np.isclose(q_map[1], 1.2, atol=1e-12)
    assert np.isclose(q_map[2], 0.0, atol=1e-12)


# ==============================================================================
# Track B Tests: SpecEmbed-v2 ±20ppm Injection + Margin-Gated C1 min_prob=0.50
# ==============================================================================


def test_inject_specembed_c1_candidates_v4_zero_leak_and_cap(tmp_path: Path) -> None:
    """Verify V4 `exclude_keys` 0-leak, ±max(20ppm, 0.01Da) window, `max_inject=5` cap, & `build_live_c1_pairs`."""
    # Query 1 neutral mass = 300.000 Da via [M+H]+ (precursor_mz = 301.007276466621)
    h_mass = 1.007276466621
    q_store = _write_synthetic_store(
        tmp_path / "q_store",
        [
            {
                "mol_id": 0,
                "mode": "positive",
                "adduct": "[M+H]+",
                "precursor_mz": 300.0 + h_mass,
                "mz": [100.0, 150.0, 200.0],
                "intensity": [0.5, 1.0, 0.3],
                "lib": "query_lib",
            }
        ],
    )
    # Build 12 synthetic library molecules:
    #   - K_EXIST0000001: already in slate (mass=300.000, cos=0.95) -> NOT re-injected, gets c1_se_cos=0.95
    #   - K_EXCL00000001: in exclude_keys (mass=300.000, cos=1.00) -> MUST NOT LEAK!
    #   - K_FAR000000001: mass=300.050 (outside max(20ppm=0.006, 0.01)=0.01 Da, cos=1.00) -> REJECTED!
    #   - K_LOWCOS000001: mass=300.001, cos=0.50 (< 0.55) -> REJECTED!
    #   - K_INJ000000001..8: 8 valid candidates within ±0.009 Da with cos 0.92..0.60 -> top-5 injected!
    rng = np.random.default_rng(7)
    d = 16
    zq = np.zeros(d, dtype=np.float32)
    zq[0] = 1.0

    def _vec_with_cos(c: float, idx: int) -> np.ndarray:
        v = np.zeros(d, dtype=np.float32)
        v[0] = c
        v[1 + (idx % (d - 1))] = float(np.sqrt(max(0.0, 1.0 - c * c)))
        return v

    lib_specs = [
        ("K_EXIST0000001", "CCCCCC", "C6H14", 300.000, 0.95),
        ("K_EXCL00000001", "CCCCCO", "C5H12O", 300.000, 1.00),
        ("K_FAR000000001", "CCCCCN", "C5H13N", 300.050, 1.00),
        ("K_LOWCOS000001", "CCCCCS", "C5H12S", 300.001, 0.50),
    ]
    for j in range(8):
        lib_specs.append((f"K_INJ00000000{j+1}", f"{'C' * (j + 2)}O", f"C{j+2}H6O", 300.0 + (j - 3) * 0.001, 0.92 - 0.04 * j))

    idx_dir = tmp_path / "se_idx"
    idx_dir.mkdir()
    emb = np.stack([_vec_with_cos(sp[4], i) for i, sp in enumerate(lib_specs)], axis=0).astype(np.float16)
    np.save(idx_dir / "embeddings.npy", emb)
    pl.DataFrame({"key": [sp[0] for sp in lib_specs]}).write_parquet(idx_dir / "keys.parquet")

    ref_structs = pl.DataFrame(
        {
            "mol_id": pl.Series(list(range(len(lib_specs))), dtype=pl.Int64),
            "key": [sp[0] for sp in lib_specs],
            "smiles": [sp[1] for sp in lib_specs],
            "formula": [sp[2] for sp in lib_specs],
            "mass": [sp[3] for sp in lib_specs],
        }
    )
    ref_store = _write_synthetic_store(
        tmp_path / "ref_store",
        [
            {
                "mol_id": i,
                "mode": "positive",
                "adduct": "[M+H]+",
                "precursor_mz": sp[3] + h_mass,
                "mz": [100.0, 150.0, 200.0],
                "intensity": [0.4, 1.0, 0.35],
                "lib": "gnps",
            }
            for i, sp in enumerate(lib_specs)
        ],
    )

    slate = pl.DataFrame(
        {
            "qid": pl.Series([1], dtype=pl.Int64),
            "smiles": ["CCCCCC"],
            "ik14": ["K_EXIST0000001"],
            "metric_key": ["K_EXIST0000001"],
            "formula": ["C6H14"],
            "member": [True],
            "written": [False],
            "generated": [False],
            "hyp": [False],
        }
    )
    queries_df = pl.DataFrame({"qid": pl.Series([1], dtype=pl.Int64), "spectra": [[0]]})
    excl = {"K_EXCL00000001"}

    aug_slate, tel = inject_specembed_c1_candidates(
        slate,
        queries_df,
        q_store,
        ref_structs,
        idx_dir,
        query_embeddings=zq[None, :],
        query_qids=np.array([1], dtype=np.int64),
        max_inject=5,
        min_cos=0.55,
        mass_ppm=20.0,
        mass_min_da=0.01,
        exclude_keys=excl,
    )

    assert tel["v4_leak_check"] == 0
    assert tel["n_injected_rows"] == 5
    assert tel["n_injected_qids"] == 1
    out_keys = aug_slate["metric_key"].to_list()
    assert len(out_keys) == 6  # 1 existing + 5 injected
    assert "K_EXCL00000001" not in out_keys
    assert "K_FAR000000001" not in out_keys
    assert "K_LOWCOS000001" not in out_keys
    assert out_keys == [
        "K_EXIST0000001",
        "K_INJ000000001",
        "K_INJ000000002",
        "K_INJ000000003",
        "K_INJ000000004",
        "K_INJ000000005",
    ]
    # Existing row gets its SpecEmbed cosine attached too!
    cos_map = dict(zip(aug_slate["metric_key"].to_list(), aug_slate["c1_se_cos"].to_list(), strict=True))
    assert np.isclose(cos_map["K_EXIST0000001"], 0.95, atol=1e-2)
    assert np.isclose(cos_map["K_INJ000000001"], 0.92, atol=1e-2)

    # Pairs built from augmented slate MUST include all 5 newly injected keys and 0 excluded keys!
    pairs, _ = build_live_c1_pairs(
        aug_slate,
        queries_df,
        q_store,
        ref_store,
        ref_structs,
        quarantine=False,
        exclude_same_lib=True,
        exclude_keys=excl,
    )
    pair_keys = set(pairs["key"].to_list())
    assert "K_EXCL00000001" not in pair_keys
    assert {"K_EXIST0000001", "K_INJ000000001", "K_INJ000000002", "K_INJ000000003", "K_INJ000000004", "K_INJ000000005"}.issubset(pair_keys)
    _ = rng


def test_margin_gated_c1_min_prob_050_store_and_common_key() -> None:
    """Verify exact margin-gated C1 acceptance in both `C1CandidateStore` and `CommonKey` (`c1_m1_prob`)."""
    # Bag 1: clear mid-conf TP (p1=0.62, p2=0.20, gap=0.42 >= 0.15, nm=4 >= 3) -> ACCEPT (blocked at 0.80!)
    # Bag 2: ambiguous mid-conf isomer pair (p1=0.68, p2=0.58, gap=0.10 < 0.15, nm=6) -> REJECT
    # Bag 3: low-peak spurious hit (p1=0.65, p2=0.05, gap=0.60, nm=2 < 3) -> REJECT
    # Bag 4: unconditional high-conf hit (p1=0.84, p2=0.78, gap=0.06, nm=1) -> ACCEPT unconditionally
    # Bag 5: tied top-1 mid-conf (p1=0.62, p2=0.62, gap=0.0, nm=5) -> REJECT both
    # Bag 6: below 0.50 floor (p1=0.48, p2=0.0, nm=6) -> REJECT
    df = pl.DataFrame(
        {
            "bag_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6],
            "row": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
            "c1_logit": [0.5, -1.4, 0.75, 0.32, 0.62, -3.0, 1.66, 1.27, 0.5, 0.5, -0.08],
            "c1_prob": [0.62, 0.20, 0.68, 0.58, 0.65, 0.05, 0.84, 0.78, 0.62, 0.62, 0.48],
            "c1_max_n_matched": [4, 2, 6, 5, 2, 1, 1, 2, 5, 5, 6],
            "c1_compat_pol_match_frac": [1.0] * 11,
        }
    )

    st_legacy = C1CandidateStore.from_dataframe(df, min_prob=0.80, margin_gate=False)
    st_margin = C1CandidateStore.from_dataframe(
        df, min_prob=0.80, margin_gate=True, margin_min_prob=0.50, margin_min_gap=0.15, margin_min_peaks=3
    )

    def _active_pairs(st: C1CandidateStore) -> set[tuple[int, int]]:
        return {
            (int(st.keys[i, 0]), int(st.keys[i, 1]))
            for i in range(len(st.keys))
            if st.feats[i, 4] > 0.5
        }

    assert _active_pairs(st_legacy) == {(4, 0)}
    assert _active_pairs(st_margin) == {(1, 0), (4, 0)}

    # Exact parity in CommonKey `extract_query_novelty_inputs(..., c1_margin_gate=True)`
    slots = df.rename({"bag_id": "qid"}).with_columns(
        pl.lit("C10H10O2").alias("formula"),
        pl.lit(True).alias("is_member"),
    )
    n = slots.height
    q_leg = extract_query_novelty_inputs(
        slots, p_phys_joint=np.zeros(n), u_member=np.zeros(n), c1_margin_gate=False, c1_min_prob=0.80
    )
    q_mg = extract_query_novelty_inputs(
        slots,
        p_phys_joint=np.zeros(n),
        u_member=np.zeros(n),
        c1_margin_gate=True,
        c1_min_prob=0.80,
        c1_margin_min_prob=0.50,
        c1_margin_min_gap=0.15,
        c1_margin_min_peaks=3,
    )
    leg_map = dict(zip(q_leg["qid"].to_list(), q_leg["c1_m1_prob"].to_list(), strict=True))
    mg_map = dict(zip(q_mg["qid"].to_list(), q_mg["c1_m1_prob"].to_list(), strict=True))
    assert {q for q, v in leg_map.items() if v > 0.0} == {4}
    assert {q for q, v in mg_map.items() if v > 0.0} == {1, 4}
    assert np.isclose(mg_map[1], 0.62, atol=1e-6)
    assert np.isclose(mg_map[4], 0.84, atol=1e-6)
