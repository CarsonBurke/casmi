"""Unit tests for v12-Grand end-to-end serving wiring (zero GPU required):
  1. CommonKey auto-dispatch (`is_common_key_bundle_path`) + `IsoDiffArbitrationConfig` round-trip
     + exact Bayesian posterior mass conservation (`sum P(k|S) + P_outside(S) == 1.0`) & C1 protection.
  2. Live RegimeTrust parity: `compute_specuni_basin_std_from_ckpts` bit-identical to offline
     `compute_specuni_basin_std`, zero double-counting of `fwd5_lce_bilat` in `add_bilat_forward_column`,
     and finite preservation across multi-route `dedupe_to_common_keys`.
  3. `--ortho-fwd5-latent-ce` and `--isodiff-v2-ckpt` staging, header schema, AST import audit,
     2-shard `_merge_shards_and_allocate` parity, and `release_gate.py` checks (including fail-loud checks).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from casmi.v8_unify.common_key import (  # noqa: E402
    CommonKeyBundle,
    CommonKeyPosteriorModel,
    ConformalNoveltyModel,
    IsoDiffArbitrationConfig,
    apply_isodiff_v2_arbitration,
    dedupe_to_common_keys,
    is_common_key_bundle_path,
)
from casmi.v8_unify.decision import (  # noqa: E402
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    UnifiedBundle,
    add_bilat_forward_column,
    compute_specuni_basin_std,
    compute_specuni_basin_std_from_ckpts,
)
from casmi.v10_native.release_gate import check_stage_receipt, check_staged_dataset  # noqa: E402
from casmi.v10_native.serve import OrthogonalPhysicsConfig, V10NativeConfig  # noqa: E402
from scripts.v10_release.build_kaggle_v10 import LIBRARY_STORE_FILES, stage_v10_dataset  # noqa: E402
from scripts.v10_release.run_v10_stage import _merge_shards_and_allocate  # noqa: E402


def _make_dummy_ck_bundle(*, iso_cfg: IsoDiffArbitrationConfig | None = None, regime_feats: tuple[str, ...] = ()) -> CommonKeyBundle:
    phys = PurePhysicsModel(
        engine_cols=("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd5_eff", "fwd45_eff"),
        weights=(0.30, 0.24, 0.10, 0.23, 0.13),
        regime_feature_names=regime_feats,
        regime_bias=(0.0, 0.0, 0.0, 0.0, 0.0) if regime_feats else (),
        regime_weights=tuple(tuple(0.0 for _ in regime_feats) for _ in range(5)) if regime_feats else (),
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
        extra_plugin_cols=("c1_prob",),
        extra_plugin_weights=(0.15,),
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
        abs_feature_names=("novelty_logit",),
        abs_bias=-0.5,
        abs_weights=(0.3,),
    )
    return CommonKeyBundle(
        version="v12-grand-test",
        pure_physics=phys,
        arm1_within_formula=a1,
        novelty_model=nov,
        common_key_posterior=ck,
        slot_fill_weights_rel="kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json",
        isodiff_arbitration=iso_cfg,
    )


def test_common_key_bundle_autodetect_and_roundtrip(tmp_path: Path) -> None:
    iso = IsoDiffArbitrationConfig(enabled=True, alpha=0.30, mode="bayes_renorm", score_col="iso_gate_delta", top_k=8, ckpt_tag="ep1")
    ck = _make_dummy_ck_bundle(iso_cfg=iso)
    ck_p = tmp_path / "v12_grand_bundle.json"
    ck.save(ck_p)
    assert is_common_key_bundle_path(ck_p) is True
    raw = json.loads(ck_p.read_text())
    assert raw["format"] == "v12_common_key_v1"
    loaded = CommonKeyBundle.load(ck_p)
    assert loaded.to_dict() == ck.to_dict()
    assert loaded.isodiff_arbitration == iso

    # Backward compatibility: UnifiedBundle must NOT be detected as CommonKey
    v11 = UnifiedBundle(
        version="v11-unify-test",
        pure_physics=ck.pure_physics,
        arm1_within_formula=ck.arm1_within_formula,
        arm2_cross_channel=Arm2CrossChannelInterleave(
            pi_bias=-0.5,
            pi_weights=(0.2,),
            pi_feature_names=("h1_m_level",),
            tau_m=1.0,
            gamma_m=0.8,
            tau_h=1.0,
            gamma_h=0.8,
        ),
        slot_fill_weights_rel="slot_fill.json",
    )
    v11_p = tmp_path / "v11_bundle.json"
    v11_p.write_text(
        json.dumps(
            {
                "version": v11.version,
                "pure_physics": v11.pure_physics.to_dict(),
                "arm1_within_formula": v11.arm1_within_formula.to_dict(),
                "arm2_cross_channel": v11.arm2_cross_channel.to_dict(),
                "slot_fill_weights": v11.slot_fill_weights_rel,
            }
        )
    )
    assert is_common_key_bundle_path(v11_p) is False


@pytest.mark.parametrize("mode", ["bayes_renorm", "slot_reorder"])
def test_isodiff_arbitration_mass_conservation_and_c1_protection(mode: str) -> None:
    df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 2, 2],
            "ik14": ["A", "B", "C", "D", "E", "F"],
            "metric_key": ["MK_A", "MK_B", "MK_C", "MK_D", "MK_E", "MK_F"],
            "formula": ["C10H10O2", "C10H10O2", "C10H10O2", "C11H12O2", "C8H8O", "C8H8O"],
            "c1_prob": [0.10, 0.05, 0.0, 0.0, 0.92, 0.10],
            "iso_delta": [-0.5, 2.0, -0.3, 5.0, -2.0, 3.0],
            "iso_gate": [0.8, 0.8, 0.8, 0.8, 0.9, 0.9],
        }
    )
    # Normalized log-probabilities per query (with P_outside = 0.2 -> sum exp(lp) = 0.8)
    p_q1 = np.array([0.40, 0.25, 0.05, 0.10])
    p_q2 = np.array([0.50, 0.30])
    base_lp = np.log(np.concatenate([p_q1, p_q2]))

    cfg = IsoDiffArbitrationConfig(enabled=True, alpha=0.5, mode=mode, score_col="iso_gate_delta", top_k=8, protect_c1=True)
    new_lp, diag = apply_isodiff_v2_arbitration(df, base_lp, cfg)

    # Query 1: B must flip ahead of A; D (different formula) untouched; exact Top-8 same-formula mass preserved!
    assert new_lp[1] > new_lp[0]
    assert np.isclose(new_lp[3], base_lp[3], atol=1e-12)
    assert np.isclose(np.exp(new_lp[:3]).sum(), np.exp(base_lp[:3]).sum(), atol=1e-12)
    assert np.isclose(np.exp(new_lp[:4]).sum(), 0.80, atol=1e-12)

    # Query 2: C1 >= 0.80 protected -> strictly 0.0 diff!
    assert np.allclose(new_lp[4:], base_lp[4:], atol=1e-15)
    assert diag["applied_queries"] == 1
    assert diag["skipped_c1_queries"] == 1
    assert diag["rank1_flips"] == 1


def test_su_basin_std_ckpt_parity_and_fwd5_lce_no_double_count() -> None:
    rng = np.random.default_rng(42)
    gids = np.repeat(np.arange(1, 5, dtype=np.int64), 12)
    n = len(gids)
    names = [
        "v26_physics_sev2_pf3",
        "data10x_v1_sev2_pf3",
        "v25_freshtrunk_sev2_pf3",
        "v7_arch_sev2_pf3",
        "v28_scratch_v26_sev2_pf3",
        "v29_clean_scratch_sev2_pf3",
    ]
    arrs = [rng.normal(size=n) for _ in names]
    pm_off = {nm: {"norag": arr} for nm, arr in zip(names, arrs, strict=True)}
    sd_off = compute_specuni_basin_std(pm_off, gids, field="norag")

    # Full paths & short staging tags must both match offline bit-for-bit
    full_paths = [Path(f"/tmp/stage/specuni/{nm}/ema_stage2b.pt") for nm in names]
    short_paths = [Path(f"/tmp/stage/specuni/{t}/ema_stage2b.pt") for t in ("v26_phys", "d10x1", "v25_fresh", "v7_arch", "v28_scratch", "v29_clean")]
    sd_full = compute_specuni_basin_std_from_ckpts(full_paths, arrs, gids)
    sd_short = compute_specuni_basin_std_from_ckpts(short_paths, arrs, gids)
    assert np.allclose(sd_full, sd_off, atol=0.0, equal_nan=True)
    assert np.allclose(sd_short, sd_off, atol=0.0, equal_nan=True)

    # Zero double-counting when live serve emits fwd5_bilat=stock, fwd5_stock_bilat=stock, fwd5_lce_bilat=lce
    stock = rng.normal(loc=-5.0, scale=1.5, size=n)
    lce = stock + rng.normal(loc=0.4, scale=0.6, size=n)
    df_live = pl.DataFrame(
        {"qid": gids, "formula": ["C10H12O2"] * n, "fwd5_bilat": stock, "fwd5_stock_bilat": stock, "fwd5_lce_bilat": lce}
    )
    df_off = pl.DataFrame({"qid": gids, "formula": ["C10H12O2"] * n, "fwd5_lce_bilat": lce})
    out_live = add_bilat_forward_column(df_live, group=("qid",))
    out_off = add_bilat_forward_column(df_off, group=("qid",))
    # Up to per-query additive constant, fwd5_eff must match lce exactly (zero double-counting of lce - stock)
    for q in range(1, 5):
        m = gids == q
        a = out_live["fwd5_eff"].to_numpy()[m]
        b = out_off["fwd5_eff"].to_numpy()[m]
        assert np.allclose(a - a.mean(), b - b.mean(), atol=1e-12)


def test_dedupe_to_common_keys_preserves_v12_regime_and_isodiff_cols() -> None:
    # Same (qid, smiles) via member (null v12 cols) and edit (finite v12 cols) -> finite values must survive!
    df = pl.DataFrame(
        {
            "qid": [1, 1],
            "ik14": ["X1", "X1"],
            "smiles": ["CCO", "CCO"],
            "formula": ["C2H6O", "C2H6O"],
            "member": [True, False],
            "written": [False, False],
            "release": [1.0, 0.5],
            "fwd5_lce_bilat": [None, -2.5],
            "fwd5_explained": [None, 0.82],
            "fwd5_unmatched": [None, 0.18],
            "su_basin_std": [None, 0.35],
            "q_has_na": [None, 1.0],
            "iso_delta": [None, 0.65],
            "iso_gate": [None, 0.77],
        }
    )
    out, _ = dedupe_to_common_keys(df, key_map={"CCO": "LFQSCWFLJHTTHZ"}, workers=1)
    assert out.height == 1
    assert np.isclose(out["fwd5_lce_bilat"][0], -2.5)
    assert np.isclose(out["fwd5_explained"][0], 0.82)
    assert np.isclose(out["fwd5_unmatched"][0], 0.18)
    assert np.isclose(out["su_basin_std"][0], 0.35)
    assert np.isclose(out["q_has_na"][0], 1.0)
    assert np.isclose(out["iso_delta"][0], 0.65)
    assert np.isclose(out["iso_gate"][0], 0.77)


def test_merge_shards_computes_identical_su_basin_std(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    ckpts = [
        Path("/fake/specuni/v26_physics_sev2_pf3/ema_stage2b.pt"),
        Path("/fake/specuni/v28_scratch_v26_sev2_pf3/ema_stage2b.pt"),
        Path("/fake/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt"),
    ]
    rows = []
    for q in (10, 20, 30, 40):
        for j in range(6):
            rows.append(
                {
                    "qid": q,
                    "ik14": f"IK{q}_{j}",
                    "smiles": "C" * (j + 2),
                    "metric_key": f"MK{q}_{j}",
                    "formula": f"C{j+2}H{2*(j+2)+2}",
                    "member": True,
                    "written": False,
                    "hyp": False,
                    "__m0_rag": float(rng.normal()),
                    "__m0_norag": float(rng.normal()),
                    "__m0_fwd": float(rng.normal()),
                    "__m0_pabs": 0.1,
                    "__m1_rag": float(rng.normal()),
                    "__m1_norag": float(rng.normal()),
                    "__m1_fwd": float(rng.normal()),
                    "__m1_pabs": 0.1,
                    "__m2_rag": float(rng.normal()),
                    "__m2_norag": float(rng.normal()),
                    "__m2_fwd": float(rng.normal()),
                    "__m2_pabs": 0.1,
                }
            )
    full_df = pl.DataFrame(rows).sort(["qid", "ik14", "metric_key"])
    sh0 = tmp_path / "sh0"
    sh1 = tmp_path / "sh1"
    sh0.mkdir()
    sh1.mkdir()
    full_df.filter(pl.col("qid").is_in([10, 30])).write_parquet(sh0 / "shard_scores.parquet")
    full_df.filter(pl.col("qid").is_in([20, 40])).write_parquet(sh1 / "shard_scores.parquet")

    cfg = V10NativeConfig()
    _, _ = _merge_shards_and_allocate(
        [sh0, sh1],
        len(ckpts),
        cfg=cfg,
        key_map={r["smiles"]: r["metric_key"] for r in rows},
        out_serve_dir=tmp_path / "serve",
        workers=1,
        ckpt_paths=ckpts,
    )
    merged_sl = pl.read_parquet(tmp_path / "serve/scored_slate.parquet")
    assert "su_basin_std" in merged_sl.columns
    expected_sd = compute_specuni_basin_std_from_ckpts(
        ckpts,
        [full_df[f"__m{i}_norag"].to_numpy() for i in range(3)],
        full_df["qid"].to_numpy(),
    )
    assert np.allclose(merged_sl["su_basin_std"].to_numpy(), expected_sd, atol=1e-12, equal_nan=True)


@pytest.mark.slow(reason="stages full src/casmi tree and runs transitive AST import + SHA-256 audit")
def test_stage_v10_dataset_isodiff_fwd5_lce_and_release_gate(tmp_path: Path) -> None:
    # Build minimal dummy checkpoints & library to test full staging + AST audit + release_gate
    ck_dir = tmp_path / "ckpts"
    ck_dir.mkdir()
    su_p = ck_dir / "v29_clean_scratch_sev2_pf3" / "ema_stage2b.pt"
    su_p.parent.mkdir(parents=True)
    su_p.write_bytes(b"su")
    c1_p = ck_dir / "peakformer_v3" / "best.pt"
    c1_p.parent.mkdir(parents=True)
    c1_p.write_bytes(b"c1")
    e2e_p = ck_dir / "e2e_v2" / "best.pt"
    e2e_p.parent.mkdir(parents=True)
    e2e_p.write_bytes(b"e2e")
    tc_p = ck_dir / "tcv3" / "best.pt"
    tc_p.parent.mkdir(parents=True)
    tc_p.write_bytes(b"tc")
    f5_p = ck_dir / "fwd5" / "ema_best.pt"
    f5_p.parent.mkdir(parents=True)
    f5_p.write_bytes(b"f5")
    f45_p = ck_dir / "fwd45" / "best.pt"
    f45_p.parent.mkdir(parents=True)
    f45_p.write_bytes(b"f45")
    iso_p = ck_dir / "isodiff_v2" / "epoch1_v4clean.pt"
    iso_p.parent.mkdir(parents=True)
    iso_p.write_bytes(b"iso")
    sf_p = ck_dir / "slot_fill.json"
    sf_p.write_text("{}\n")

    lib_dir = tmp_path / "library_open_v2"
    (lib_dir / "spectra_store").mkdir(parents=True)
    pl.DataFrame({"mol_id": [1], "key": ["LFQSCWFLJHTTHZ"], "smiles": ["CCO"]}).write_parquet(lib_dir / "structures.parquet")
    for fn in LIBRARY_STORE_FILES:
        if fn.endswith(".parquet"):
            pl.DataFrame({"spectrum_id": ["s1"], "adduct": ["[M+H]+"], "mode": ["pos"]}).write_parquet(
                lib_dir / "spectra_store" / fn
            )
        else:
            (lib_dir / "spectra_store" / fn).write_bytes(b"st")

    bun_p = ck_dir / "v12_grand_bundle.json"
    bun = _make_dummy_ck_bundle(
        iso_cfg=IsoDiffArbitrationConfig(enabled=True, alpha=0.25, mode="bayes_renorm", ckpt_tag="ep1"),
        regime_feats=("has_na", "fwd5_expl_top10", "su_basin_std"),
    )
    bun.save(bun_p)

    out_ds = tmp_path / "staged_v12_grand"
    summary = stage_v10_dataset(
        repo_root=_REPO_ROOT,
        arm_name="v12-grand-unit-test",
        specuni_ckpts=[("v29_clean_scratch_sev2_pf3", su_p)],
        c1_ckpt=c1_p,
        library_gnps_dir=lib_dir,
        out_dir=out_ds,
        orthogonal_physics={
            "enabled": True,
            "w_e2e": 0.25,
            "w_tc": 0.10,
            "w_fwd40": 0.25,
            "w_fwd45": 0.15,
            "tc_use_rag": True,
            "tc_no_tta": True,
            "e2e_tta_mode": "fast_v2_step_e3_nan",
            "fwd5_latent_ce": True,
        },
        e2e_ckpt=e2e_p,
        tcv3_ckpt=tc_p,
        fwd5_ckpt=f5_p,
        fwd45_ckpt=f45_p,
        v11_unify_bundle=bun_p,
        slot_fill_weights=sf_p,
        formula_head={"enabled": True},
        isodiff_v2_ckpt=iso_p,
        isodiff_v2_top_k=8,
        k_member=64,
        k_edit=16,
        k_written=16,
        commit_stub=True,
    )
    assert summary["missing_imports"] == []
    hdr = json.loads((out_ds / "casmi-v10-release.json").read_text())
    assert hdr["orthogonal_physics"]["fwd5_latent_ce"] is True
    assert hdr["orthogonal_physics"]["e2e_tta_mode"] == "fast_v2_step_e3_nan"
    assert hdr["isodiff_v2"] == {"enabled": True, "ckpt_relpath": "isodiff_v2/epoch1_v4clean.pt", "top_k": 8}

    gate_rep = check_staged_dataset(out_ds, verify_sha256=True, production_mode=True)
    assert gate_rep.passed, gate_rep.format_report()
    assert gate_rep.metrics["bundle_format"] == "v12_common_key_v1"

    # Fail-loud check: if header disables isodiff_v2 while bundle enables isodiff_arbitration -> MUST FAIL
    hdr["isodiff_v2"] = {"enabled": False}
    (out_ds / "casmi-v10-release.json").write_text(json.dumps(hdr, indent=2))
    bad_rep = check_staged_dataset(out_ds, verify_sha256=False, production_mode=True)
    assert not bad_rep.passed
    assert any(f.code == "BUNDLE_ISODIFF_NOT_STAGED" for f in bad_rep.hard_fails)


def test_release_gate_receipt_v12_common_key_and_isodiff_checks() -> None:
    good_receipt = {
        "format": "casmi-v10-stage-v1",
        "bundle_format": "v12_common_key_v1",
        "write_stats": {"total_rows": 8, "v10_rows": 8, "stage_a_fallback_rows": 0, "const_fallback_rows": 0},
        "submission": {"rows": 8, "min_answers": 25, "max_answers": 25, "duplicate_metric_keys": 0, "bytes": 4096},
        "decision": {
            "v12_common_key": {
                "bundle_format": "v12_common_key_v1",
                "dup_metric_key_qids": 0,
                "nan_count": 0,
                "pi_p50": 0.12,
                "pi_slate_p50": 0.12,
            }
        },
        "isodiff_v2": {"enabled": True, "bags_scored": 8, "rows_scored": 60, "nan_count": 0, "peak_vram_gib": 1.82},
        "shards": [{"config": {"quarantine": True}, "c1_live": {"n_quarantined": 0}, "library_live": {"vetoed_rows": 0}, "peak_vram_gib": 4.2}],
        "wall_s": 42.0,
    }
    rep_ok = check_stage_receipt(good_receipt, production_mode=False, max_vram_gib=6.0)
    assert rep_ok.passed, rep_ok.format_report()
    assert rep_ok.metrics["isodiff_v2_bags"] == 8

    # IsoDiff NaNs must hard-fail
    bad_receipt = {**good_receipt, "isodiff_v2": {**good_receipt["isodiff_v2"], "nan_count": 3}}
    rep_bad = check_stage_receipt(bad_receipt, production_mode=False, max_vram_gib=6.0)
    assert not rep_bad.passed
    assert any(f.code == "ISODIFF_V2_NANS" for f in rep_bad.hard_fails)


def test_orthogonal_physics_config_fwd5_latent_ce_default_and_roundtrip() -> None:
    c0 = OrthogonalPhysicsConfig()
    assert c0.fwd5_latent_ce is False
    c1 = OrthogonalPhysicsConfig(enabled=True, fwd5_latent_ce=True)
    assert OrthogonalPhysicsConfig.from_dict(c1.to_dict()).fwd5_latent_ce is True


def test_rag_free_novelty_zero_ulp_invariance_to_library_decoys() -> None:
    """Smoking-Gun #1 invariant: spiking `specuni_rag`/`tc_v3_rag` by +25 on a library decoy
    changes `pi_slate(q)` and `p_absent(q)` by EXACTLY 0.0 when `rag_free_novelty=True`!"""
    from casmi.absent import slotfill
    from casmi.v8_unify.common_key import (
        RAG_FREE_CONFORMAL_SIGNALS,
        RAG_FREE_NOVELTY_FEATURES,
        CommonKeyPosteriorModel,
        ConformalNoveltyModel,
        _compute_route_tables,
        dedupe_to_common_keys,
    )

    sf_w = slotfill.Weights.of(
        "test",
        ("f0_gap", "f0_rank"),
        np.array([0.5, -0.2], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([1.0, 1.0], dtype=np.float64),
        0.1,
        {},
    )
    bnd = _make_dummy_ck_bundle()
    ck_rf = CommonKeyPosteriorModel(
        tau_m=1.2,
        gamma_m=0.8,
        tau_h=1.2,
        gamma_h=0.6,
        abs_feature_names=("h1_mbase_lvl", "h1_vs_m1_pq", "h1_vs_m1_tc", "novelty_logit", "mem_ent", "u_m1_margin_z", "c1_m1_prob"),
        abs_bias=-0.5,
        abs_weights=(0.2, 0.4, 0.3, 0.5, 0.2, -0.3, -0.5),
        rag_free_novelty=True,
    )
    rows = []
    for q in (1, 2):
        for j in range(4):
            rows.append({
                "qid": q, "ik14": f"M{q}_{j}", "smiles": "C" * (j + 2), "formula": "C4H10",
                "member": True, "written": False, "generated": False,
                "release": 2.0 - 0.3 * j, "s2": 1.5 - 0.2 * j, "s": 1.0 - 0.2 * j, "q": 0.5, "prior": 0.1,
                "f0": -0.2, "a": 0.1, "sampled": 0.0, "w_rank": 0.0,
                "specuni_rag": 0.8 - 0.2 * j, "specuni_norag": 0.5 - 0.2 * j, "specuni_fwd": 0.4 - 0.1 * j,
                "e2e_score": 1.0 - 0.2 * j, "tc_v3_rag": 0.9 - 0.2 * j, "tc_v3_norag": 0.6 - 0.2 * j,
                "fwd5_lce_bilat": -2.0 - 0.3 * j, "fwd5_stock_bilat": -2.1 - 0.3 * j, "fwd5_bilat": -2.1 - 0.3 * j,
                "fwd45_tta_ll": -3.0 - 0.2 * j, "c1_prob": 0.1,
            })
        for j in range(2):
            rows.append({
                "qid": q, "ik14": f"H{q}_{j}", "smiles": "C" * (j + 6), "formula": "C4H10",
                "member": False, "written": True, "generated": True,
                "release": 1.0 - 0.2 * j, "s2": 0.8 - 0.2 * j, "s": 0.5, "q": 0.2, "prior": 0.1,
                "f0": -0.3, "a": 0.2, "sampled": 1.0, "w_rank": float(j + 1),
                "specuni_rag": 0.3 - 0.1 * j, "specuni_norag": 0.3 - 0.1 * j, "specuni_fwd": 0.2,
                "e2e_score": 0.7 - 0.1 * j, "tc_v3_rag": 0.4 - 0.1 * j, "tc_v3_norag": 0.4 - 0.1 * j,
                "fwd5_lce_bilat": -1.8 - 0.2 * j, "fwd5_stock_bilat": -1.9 - 0.2 * j, "fwd5_bilat": -1.9 - 0.2 * j,
                "fwd45_tta_ll": -2.8 - 0.2 * j, "c1_prob": 0.0,
            })
    df_clean = pl.DataFrame(rows)
    df_poison = df_clean.with_columns(
        pl.when(pl.col("ik14") == "M1_2").then(pl.col("specuni_rag") + 25.0).otherwise(pl.col("specuni_rag")).alias("specuni_rag"),
        pl.when(pl.col("ik14") == "M1_2").then(pl.col("tc_v3_rag") + 25.0).otherwise(pl.col("tc_v3_rag")).alias("tc_v3_rag"),
        pl.when(pl.col("ik14") == "M1_2").then(pl.col("e2e_score") + 25.0).otherwise(pl.col("e2e_score")).alias("e2e_score"),
    )
    km = {r["smiles"]: f"MK_{r['ik14']}" for r in rows}
    c_clean, km = dedupe_to_common_keys(df_clean, km, workers=1)
    c_poison, km = dedupe_to_common_keys(df_poison, km, workers=1)

    q_clean, _, _ = _compute_route_tables(c_clean, bnd.arm1_within_formula, sf_w, rag_free_novelty=True)
    nov_rf = ConformalNoveltyModel(
        calibrators=(),
        feature_names=RAG_FREE_NOVELTY_FEATURES,
        p_absent_bias=-0.2,
        p_absent_weights=tuple(0.1 for _ in RAG_FREE_NOVELTY_FEATURES),
    )
    assert all(not (c.endswith("_rag") or "rag_lift" in c) for c, _ in RAG_FREE_CONFORMAL_SIGNALS)
    assert all(not (c.endswith("_rag") or "rag_lift" in c) for c in RAG_FREE_NOVELTY_FEATURES)

    _, qp_clean, _ = ck_rf.score(c_clean, bnd.arm1_within_formula, sf_w, nov_rf)
    _, qp_poison, _ = ck_rf.score(c_poison, bnd.arm1_within_formula, sf_w, nov_rf)
    assert np.array_equal(qp_clean["pi_slate"].to_numpy(), qp_poison["pi_slate"].to_numpy())
    assert np.array_equal(qp_clean["p_absent"].to_numpy(), qp_poison["p_absent"].to_numpy())
    assert np.array_equal(qp_clean["h1_vs_m1_pq"].to_numpy(), qp_poison["h1_vs_m1_pq"].to_numpy())
    assert np.array_equal(qp_clean["h1_vs_m1_tc"].to_numpy(), qp_poison["h1_vs_m1_tc"].to_numpy())
    # JSON round-trip preserves rag_free_novelty=True
    assert CommonKeyPosteriorModel.from_dict(ck_rf.to_dict()).rag_free_novelty is True
    assert q_clean.height == 2


def test_packed_dag_sdpa_is_compiler_disabled() -> None:
    """SM75/T4 packed SDPA fallbacks use `.tolist()` bucketing and must never be Dynamo-traced."""
    from casmi.forward import cascade

    for fn in (cascade._packed_dag_sdpa, cascade._build_packed_sdpa_plan):
        assert hasattr(fn, "_torchdynamo_disable") or getattr(fn, "__wrapped__", None) is not None


def test_codex_p1_p2_invariants_lce_isodiff_and_specuni_parity(tmp_path: Path) -> None:
    """Regression suite for Codex pre-Kaggle findings (P1-2, P1-4, P2-1, P2-2, P2-3)."""
    from casmi.absent import slotfill
    from casmi.forward.latent_ce import AnchoredLatentCEConfig, infer_anchored_latent_ce_bag
    from casmi.v8_unify.common_key import score_common_key_bundle
    from casmi.v10_native.serve import combine_specuni_ensemble

    # P1-2: require_fwd5_latent_ce=True round-trips and refuses silent fallback to stock fwd5_bilat
    bnd_lce = CommonKeyBundle(
        **{
            **{f: getattr(_make_dummy_ck_bundle(), f) for f in ("version", "pure_physics", "arm1_within_formula", "novelty_model", "common_key_posterior", "slot_fill_weights_rel", "isodiff_arbitration")},
            "require_fwd5_latent_ce": True,
        }
    )
    bp = tmp_path / "ck_lce.json"
    bnd_lce.save(bp)
    assert CommonKeyBundle.load(bp).require_fwd5_latent_ce is True

    sf_w = slotfill.Weights.of(
        "test", ("f0_gap",), np.array([0.5], dtype=np.float64), np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64), 0.1, {}
    )
    df_stock_only = pl.DataFrame({
        "qid": [1, 1], "ik14": ["A", "B"], "smiles": ["CC", "CCC"], "formula": ["C2H6", "C3H8"],
        "member": [True, True], "written": [False, False], "generated": [False, False],
        "release": [1.0, 0.5], "s2": [1.0, 0.5], "s": [1.0, 0.5], "q": [0.5, 0.5], "prior": [0.1, 0.1],
        "f0": [-0.1, -0.2], "a": [0.0, 0.0], "sampled": [0.0, 0.0], "w_rank": [0.0, 0.0],
        "specuni_rag": [0.5, 0.2], "specuni_norag": [0.5, 0.2], "specuni_fwd": [0.5, 0.2],
        "e2e_score": [0.5, 0.2], "tc_v3_rag": [0.5, 0.2], "tc_v3_norag": [0.5, 0.2],
        "fwd5_bilat": [-1.0, -2.0], "fwd45_tta_ll": [-1.0, -2.0], "c1_prob": [0.0, 0.0],
    })
    with pytest.raises(RuntimeError, match="require_fwd5_latent_ce"):
        score_common_key_bundle(df_stock_only, bnd_lce, sf_w, key_map={"CC": "MK_A", "CCC": "MK_B"})

    # P1-2 & P2-1 in release_gate: require_fwd5_latent_ce without fwd5_latent_ce fails; unused staged IsoDiff fails
    ds = tmp_path / "ds_bad"
    (ds / "configs").mkdir(parents=True)
    bnd_lce.save(ds / "configs/bundle.json")
    (ds / "casmi-v10-release.json").write_text(json.dumps({
        "zero_nist": True,
        "zero_pc_sids": True,
        "quarantine": False,
        "v11_unify_bundle_relpath": "configs/bundle.json",
        "orthogonal_physics": {"enabled": True, "fwd5_latent_ce": False},
        "isodiff_v2": {"enabled": True, "top_k": 8},
    }))
    rep = check_staged_dataset(ds, verify_sha256=False, production_mode=False)
    codes = {f.code for f in rep.hard_fails}
    assert "BUNDLE_REQUIRES_FWD5_LCE" in codes
    assert "STAGED_ISODIFF_UNUSED" in codes

    # P1-4: Freezing Pass-1 CE posterior q_se produces identical scores for Pass-1 rows inside Pass-2 bag
    rng = np.random.default_rng(7)
    L_p1 = rng.normal(-2.0, 0.5, size=(4, 3, 6))
    L_p2_extra = rng.normal(-1.5, 0.5, size=(2, 3, 6))
    has_ce = np.array([True, False, True])
    sc_p1, q_se_p1 = infer_anchored_latent_ce_bag(L_p1, has_ce, AnchoredLatentCEConfig())
    L_mixed = np.concatenate([L_p1, L_p2_extra], axis=0)
    sc_p2_frozen = np.sum(L_mixed * q_se_p1[None, :, :], axis=(1, 2))
    assert np.allclose(sc_p2_frozen[:4], sc_p1, atol=1e-12, rtol=0.0)

    # P2-3: 1-GPU vs 2-GPU combine_specuni_ensemble is 0.0 ULP invariant to equal weight forms & row permutation
    n_models = 5
    qids = np.array([10, 10, 10, 20, 20, 20, 30, 30], dtype=np.int64)
    per_r = [rng.normal(0.0, 1.0, size=len(qids)) for _ in range(n_models)]
    per_n = [rng.normal(0.0, 1.0, size=len(qids)) for _ in range(n_models)]
    per_f = [rng.normal(0.0, 1.0, size=len(qids)) for _ in range(n_models)]
    per_p = [rng.uniform(0.0, 1.0, size=len(qids)) for _ in range(n_models)]
    o1 = combine_specuni_ensemble(per_r, per_n, per_f, per_p, qids, weights=None)
    o2 = combine_specuni_ensemble(per_r, per_n, per_f, per_p, qids, weights=np.full(n_models, 1.0 / n_models))
    perm = np.array([7, 2, 5, 0, 4, 1, 6, 3], dtype=np.int64)
    inv_perm = np.argsort(perm)
    o3 = combine_specuni_ensemble(
        [a[perm] for a in per_r], [a[perm] for a in per_n], [a[perm] for a in per_f], [a[perm] for a in per_p], qids[perm], weights=None
    )
    for a1, a2, a3 in zip(o1, o2, o3, strict=True):
        assert np.array_equal(a1, a2)
        assert np.array_equal(a1, a3[inv_perm])


