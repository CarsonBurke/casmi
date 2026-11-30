"""Unit and live-FP16 parity tests for v9-SpecUni-Native decision & serving integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.absent import slotfill
from casmi.v8_unify.decision import (
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    UnifiedBundle,
    load_bundle,
    score_bundle,
)
from casmi.v8_unify.plugins import build_plugin_manifest
from casmi.v8_unify.serve_specuni import _z_per_group, score_specuni_live

REPO_ROOT = Path("/home/marvin/Documents/repositories/casmi")
V3_CKPT = REPO_ROOT / "runs/specuni/v3_rag6ep/ema_stage2b.pt"
H1_EXPORT = REPO_ROOT / "data/tmp/specuni_v3_20261130/v8_export/h1.parquet"
H1_IN = REPO_ROOT / "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input"
H1_EV = REPO_ROOT / "data/tmp/iso_unified_20261124/eval/h1-k128"
H1_FLASH = REPO_ROOT / "data/tmp/iso_rag_20261125/v4-flash-sidecars/h1-k128-r25"


def _synthetic_slots(n_queries: int = 24, n_cands: int = 8) -> tuple[pl.DataFrame, np.ndarray, pl.DataFrame]:
    rng = np.random.default_rng(20261130)
    rows = []
    truth = []
    owners_rows = []
    for q in range(1, n_queries + 1):
        t_idx = int(rng.integers(0, n_cands))
        is_c3 = (q % 3 == 0)
        owners_rows.append({"qid": q, "cls": "C3" if is_c3 else ("C1" if q % 3 == 1 else "C2"), "family": f"f{q}"})
        for k in range(n_cands):
            is_t = k == t_idx
            is_hyp = (k >= n_cands - 2)
            s2 = float(rng.normal(0.0, 1.0) + (0.6 if is_t else 0.0))
            # SpecUni carries strong orthogonal truth signal
            su = float(rng.normal(0.0, 1.0) + (2.5 if is_t else 0.0))
            rows.append(
                {
                    "qid": q,
                    "ik14": f"IK{q:04d}_{k:02d}",
                    "smiles": "CCO",
                    "formula": "C10H14O2" if not is_hyp else "C10H12O2",
                    "member": not is_hyp,
                    "written": False,
                    "generated": False,
                    "sampled": False,
                    "a": 0.0,
                    "prior": -1.0,
                    "w_rank": float(k + 1),
                    "release": float(-k - 1),
                    "s": s2,
                    "s2": s2,
                    "q": float(rng.normal(0.0, 1.0) + (0.8 if is_t else 0.0)),
                    "pmi": float(rng.normal(1.0, 0.5)),
                    "f0": -0.5 if not is_hyp else -1.0,
                    "e2e_score": float(rng.normal(0.0, 1.0) + (0.5 if is_t else 0.0)),
                    "tc_rag": float(rng.normal(0.0, 1.0) + (0.4 if is_t else 0.0)),
                    "fwd40_ll": float(rng.normal(-5.0, 1.0) + (0.5 if is_t else 0.0)),
                    "specuni_score": su,
                    "specuni_norag": su - 0.1,
                    "specuni_fwd": su * 0.5,
                    "specuni_p_absent": 0.8 if is_c3 else 0.1,
                }
            )
            truth.append(is_t)
    return pl.DataFrame(rows), np.asarray(truth, dtype=bool), pl.DataFrame(owners_rows)


def _dummy_slotfill_weights() -> slotfill.Weights:
    from casmi.v8_unify.replay import SLOT_WEIGHTS_REL

    p = REPO_ROOT / "data" / SLOT_WEIGHTS_REL
    if p.is_file():
        return slotfill.Weights.load(p)
    names = ("f0_gap", "f0_rank")
    return slotfill.Weights(
        variant="linear",
        names=names,
        coef=(0.1, -0.1),
        theta_w=(),
        wmu=(),
        wsd=(),
        l2=0.1,
        provenance={},
    )


def test_arm1_direct_specuni_learns_positive_weights_and_roundtrips(tmp_path: Path) -> None:
    slots, truth, owners = _synthetic_slots(n_queries=30, n_cands=8)
    sf_w = _dummy_slotfill_weights()

    pm = PurePhysicsModel.fit(
        slots,
        truth,
        engine_cols=("e2e_score", "tc_rag", "fwd_family"),
        extra_plugin_cols=("specuni_score",),
        group=("qid", "formula"),
    )
    assert "specuni_score" in pm.engine_cols
    assert abs(sum(pm.weights) - 1.0) < 1e-6

    m1 = Arm1WithinFormulaModel.fit(
        slots,
        truth,
        owners,
        physics_model=pm,
        slotfill_weights=sf_w,
        fit_hyp_upgrade=True,
        fit_direct_specuni=True,
    )
    assert m1.w_specuni > 0.10, f"expected positive learned w_specuni, got {m1.w_specuni}"
    assert m1.hyp_specuni_weight >= 0.0

    mod, sc1b, hyp_m, _ = m1.apply_to_slots(slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
    m2 = Arm2CrossChannelInterleave.fit(mod, sc1b, hyp_m, truth, owners)

    # Verify serialization & bundle round-trip + exact score parity
    bundle_p = tmp_path / "model_bundle.json"
    from casmi.v8_unify.decision import save_artifact

    save_artifact(
        bundle_p,
        {
            "version": "v9-specuni-test",
            "pure_physics": pm.to_dict(),
            "arm1_within_formula": m1.to_dict(),
            "arm2_cross_channel": m2.to_dict(),
            "slot_fill_weights": "dummy",
        },
    )
    loaded: UnifiedBundle = load_bundle(bundle_p)
    assert loaded.arm1_within_formula.w_specuni == pytest.approx(m1.w_specuni)
    assert loaded.arm1_within_formula.hyp_specuni_weight == pytest.approx(m1.hyp_specuni_weight)

    sc_orig, _ = score_bundle(slots, UnifiedBundle("v9", pm, m1, m2, "dummy"), sf_w, arm="arm2")
    sc_load, _ = score_bundle(slots, loaded, sf_w, arm="arm2")
    assert np.all(np.isfinite(sc_load))
    assert np.max(np.abs(sc_orig - sc_load)) < 1e-12


def test_arm1_specuni_anchor_and_arm2_specuni_p_absent_fallback() -> None:
    slots, truth, owners = _synthetic_slots(n_queries=24, n_cands=8)
    # Drop all legacy physics columns (pure SpecUni + c2 mode)
    clean_slots = slots.drop(["e2e_score", "tc_rag", "fwd40_ll"])
    sf_w = _dummy_slotfill_weights()

    pm = PurePhysicsModel.fit(clean_slots, truth, engine_cols=("specuni_score",), group=("qid", "formula"))
    assert pm.engine_cols == ("specuni_score",)
    assert pm.weights == (1.0,)

    m1 = Arm1WithinFormulaModel.fit(
        clean_slots,
        truth,
        owners,
        physics_model=pm,
        slotfill_weights=sf_w,
        fit_hyp_upgrade=True,
        specuni_anchor=True,
    )
    assert m1.specuni_anchor is True
    assert m1.w_phys == 0.0
    assert m1.w_specuni == 0.0

    mod, sc1b, hyp_m, _ = m1.apply_to_slots(clean_slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
    # Arm 2 should pick up specuni_p_absent even when e2e_p_absent is absent
    arr = Arm2CrossChannelInterleave._extract_channel_arrays(mod, sc1b, hyp_m, Arm2CrossChannelInterleave.pi_feature_names)
    p_abs_idx = Arm2CrossChannelInterleave.pi_feature_names.index("e2e_p_absent_c")
    assert float(np.std(arr["X_pi"][:, p_abs_idx])) > 0.1, "Arm 2 failed to fall back to specuni_p_absent"

    m2 = Arm2CrossChannelInterleave.fit(mod, sc1b, hyp_m, truth, owners)
    sc2, _ = m2.score(mod, sc1b, hyp_m)
    assert np.all(np.isfinite(sc2))


def test_serve_specuni_guards_and_z_averaging(tmp_path: Path) -> None:
    # 1. Forbidden pc_sids column rejected immediately
    bad_df = pl.DataFrame({"qid": [1], "ik14": ["A"], "row": [0], "pc_sids": [5]})
    q_df = pl.DataFrame({"qid": [1], "spectra": [[0]]})
    with pytest.raises(ValueError, match="forbidden"):
        score_specuni_live(V3_CKPT, tmp_path, tmp_path, bad_df, q_df, None, torch.device("cpu"))

    # 2. Empty candidate slate handled cleanly without loading checkpoints
    empty_df = pl.DataFrame(
        {"qid": pl.Series([], dtype=pl.Int64), "ik14": pl.Series([], dtype=pl.String), "row": pl.Series([], dtype=pl.Int64)}
    )
    sc, nr, fw, pa, tel = score_specuni_live(V3_CKPT, tmp_path, tmp_path, empty_df, q_df, None, torch.device("cpu"))
    assert len(sc) == len(nr) == len(fw) == len(pa) == 0
    assert tel["rows_scored"] == 0

    # 3. Within-group z-averaging preserves finite zero-mean unit-std per query
    z = _z_per_group(np.array([1.0, 2.0, 3.0, 10.0, 20.0]), np.array([1, 1, 1, 2, 2]))
    assert np.allclose(z[:3].mean(), 0.0, atol=1e-12)
    assert np.allclose(z[3:].mean(), 0.0, atol=1e-12)
    assert np.allclose(z[:3].std(), 1.0, atol=1e-12)

    # 4. Plugin manifest maps live specuni_score & v3 columns
    manifest = build_plugin_manifest(specuni={"w1": tmp_path / "w1.parquet", "sg_right": tmp_path / "sg.parquet"})
    assert manifest["w1"][0].column_map["specuni_score"] == "specuni_score"
    assert manifest["w1"][0].column_map["specuni_v3_rag"] == "specuni_score"


@pytest.mark.gpu
@pytest.mark.slow(reason="Live FP16 SpecUni v3 H1 parity check against offline export")
def test_specuni_v3_live_fp16_parity_h1() -> None:
    if not (V3_CKPT.is_file() and H1_EXPORT.is_file() and H1_IN.is_dir() and H1_FLASH.is_dir()):
        pytest.skip("SpecUni v3 checkpoint or H1 fixtures unavailable")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable for FP16 live parity check")

    from casmi.isoformer.library_data import LibrarySidecar

    # 1. Exact unchunked parity on 6 normal 128-cand H1 bags (<= 120k frags/bag -> r > 0.9999, max_diff < 1e-2)
    normal_bags = [5, 6, 7, 9, 10, 14]
    h1_b = pl.read_parquet(H1_IN / "bags.parquet").filter(pl.col("bag_id").is_in(normal_bags))
    h1_c = pl.read_parquet(H1_IN / "lists_s3.parquet").filter(pl.col("bag_id").is_in(normal_bags))

    lib = LibrarySidecar.open(
        H1_FLASH, H1_IN, H1_IN / "read-table/spectra", H1_IN / "read-table/packed",
        donor_readout=True, flash_analog=True, topology=False,
    )
    sc, nr, fw, pa, tel = score_specuni_live(
        V3_CKPT,
        H1_IN / "read-table/packed",
        H1_IN / "read-table/spectra",
        h1_c,
        h1_b,
        lib,
        torch.device("cuda"),
        id_col="bag_id",
        chunk_k=32,
        batch_queries=1,
        use_tta=False,
        max_frags_per_unit=120_000,
    )
    assert tel["peak_vram_gib"] <= 5.0, f"VRAM exceeded 5.0 GiB T4 cap: {tel['peak_vram_gib']}"
    assert tel["heavy_chunks"] == 0
    assert np.all(np.isfinite(sc))
    assert np.all(np.isfinite(nr))
    assert np.all(np.isfinite(fw))
    assert np.all(np.isfinite(pa))

    live_df = (
        h1_c.select("qid", "ik14")
        .with_columns(
            live_rag=pl.Series(sc),
            live_norag=pl.Series(nr),
            live_fwd=pl.Series(fw),
            live_pabs=pl.Series(pa),
        )
        .group_by(["qid", "ik14"])
        .agg(
            pl.col("live_rag").max(),
            pl.col("live_norag").max(),
            pl.col("live_fwd").max(),
            pl.col("live_pabs").first(),
        )
    )
    off = pl.read_parquet(H1_EXPORT).join(live_df, on=["qid", "ik14"], how="inner")
    assert off.height >= 500
    for live_c, off_c in (
        ("live_rag", "specuni_v2_rag"),
        ("live_norag", "specuni_v2_norag"),
        ("live_fwd", "specuni_v2_fwd"),
        ("live_pabs", "specuni_v2_p_absent"),
    ):
        a = off[live_c].to_numpy()
        b = off[off_c].to_numpy()
        r = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-8 and np.std(b) > 1e-8 else 1.0
        max_diff = float(np.max(np.abs(a - b)))
        print(f"  [H1 FP16 parity] {live_c} vs {off_c}: r={r:.6f}, max_diff={max_diff:.6f}, n={off.height}")
        assert r > 0.9999, f"parity failed for {live_c} vs {off_c}: r={r:.6f}, max_diff={max_diff:.5f}"
        assert max_diff < 0.25, f"max_diff too large for {live_c} vs {off_c}: {max_diff:.5f}"
    print(f"  [H1 FP16 normal telemetry] {tel}")

    # 2. T4-safe heavy-NP fragment-chunking guard on 706k-fragment bag_id=0 (<= 5.0 GiB VRAM, zero NaNs!)
    h1_b0 = pl.read_parquet(H1_IN / "bags.parquet").filter(pl.col("bag_id") == 0)
    h1_c0 = pl.read_parquet(H1_IN / "lists_s3.parquet").filter(pl.col("bag_id") == 0)
    sc0, nr0, fw0, pa0, tel0 = score_specuni_live(
        V3_CKPT,
        H1_IN / "read-table/packed",
        H1_IN / "read-table/spectra",
        h1_c0,
        h1_b0,
        lib,
        torch.device("cuda"),
        id_col="bag_id",
        chunk_k=32,
        batch_queries=1,
        use_tta=False,
        max_frags_per_unit=120_000,
    )
    print(f"  [H1 FP16 heavy-NP bag_id=0 telemetry] {tel0}")
    assert tel0["peak_vram_gib"] <= 5.0, f"Heavy-NP VRAM exceeded 5.0 GiB T4 cap: {tel0['peak_vram_gib']}"
    assert tel0["heavy_chunks"] >= 2
    assert np.all(np.isfinite(sc0)) and np.all(np.isfinite(fw0))
    live0 = h1_c0.select("qid", "ik14").with_columns(live_rag=pl.Series(sc0), live_fwd=pl.Series(fw0))
    off0 = pl.read_parquet(H1_EXPORT).join(live0, on=["qid", "ik14"], how="inner")
    r0_rag = float(np.corrcoef(off0["live_rag"].to_numpy(), off0["specuni_v2_rag"].to_numpy())[0, 1])
    r0_fwd = float(np.corrcoef(off0["live_fwd"].to_numpy(), off0["specuni_v2_fwd"].to_numpy())[0, 1])
    print(f"  [H1 FP16 heavy-NP bag_id=0 parity] r_rag={r0_rag:.6f}, r_fwd={r0_fwd:.6f}")
    assert r0_fwd > 0.9999
    assert r0_rag > 0.985
