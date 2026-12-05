"""Unit tests for the 100% Native Zero-LightGBM SpecWorld Arm (`casmi.specworld.native_arm`)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.specworld.native_arm import (
    PLUGIN_SLOT_SPECUNI_V30,
    PLUGIN_SLOT_URA_V21,
    JudgeRegistry,
    OpenSupportKeyPosterior,
    ProposalTape,
    assert_no_lightgbm_loaded,
    assert_zero_lgbm_columns,
    average_posteriors,
    batch_analog_tanimoto_u64,
    compute_common_scale_physics,
    db_anchored_zscore_per_query,
    score_pure_physics_swapguard,
)


def _make_synthetic_tape(n_queries: int = 24, seed: int = 7) -> tuple[ProposalTape, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    owner_qids: list[int] = []
    owner_c3: list[bool] = []
    owner_w: list[float] = []
    truth_flags: list[bool] = []

    for q in range(1, n_queries + 1):
        is_c3 = (q % 4 == 0)
        owner_qids.append(q)
        owner_c3.append(is_c3)
        owner_w.append(1.0)
        # 8 DB candidates
        for j in range(8):
            is_t = (not is_c3) and (j == 0)
            sig = 2.8 if is_t else float(rng.normal(0.0, 0.7))
            rows.append(
                {
                    "qid": q,
                    "metric_key": f"DBKEY{q:04d}J{j:04d}",
                    "ik14": f"DBKEY{q:04d}J{j:04d}",
                    "smiles": f"C{'C' * (j + 2)}O",
                    "formula": "C6H12O6" if j < 5 else "C6H10O5",
                    "is_db": True,
                    "is_c1": (q % 6 == 1) and is_t,
                    "is_edit": False,
                    "is_written": False,
                    "specuni_norag": sig + float(rng.normal(0.0, 0.2)),
                    "specuni_fwd": sig * 0.7 + float(rng.normal(0.0, 0.2)),
                    "fwd5_lce_bilat": sig * 1.1 + float(rng.normal(0.0, 0.2)),
                    "fwd6_lce_bilat": sig * 1.1 + float(rng.normal(0.0, 0.2)),
                    "fwd45_ll": sig * 0.8 + float(rng.normal(0.0, 0.2)),
                    "e2e_v2_score": sig * 0.9 + float(rng.normal(0.0, 0.2)),
                    "tc_v3_norag": sig * 0.6 + float(rng.normal(0.0, 0.2)),
                    "s1u_v5": sig * 0.5 + float(rng.normal(0.0, 0.2)),
                    "fwd5_explained": 0.82 if is_t else float(rng.uniform(0.25, 0.55)),
                    "fwd6_explained": 0.80 if is_t else float(rng.uniform(0.25, 0.55)),
                    "fh_logp": -0.2 if j < 5 else -3.5,
                    "fh_prob": 0.85 if j < 5 else 0.10,
                    "abs_ppm": 1.2 if j < 5 else 8.5,
                    "fh_rank": 1 if j < 5 else 2,
                    "ana_lib_max": 0.82 if is_t else float(rng.uniform(0.15, 0.45)),
                    "ana_lib_cos_tan": 0.75 if is_t else float(rng.uniform(0.10, 0.35)),
                    "ana_uni_max": 0.84 if is_t else float(rng.uniform(0.15, 0.48)),
                    "in_coconut": bool(is_t or j < 2),
                    "in_lotus": bool(is_t),
                    "np_likeness": 1.2 if is_t else float(rng.normal(0.0, 0.5)),
                    "pc_literature": 12.0 if is_t else 0.0,
                    "pc_synonyms": 6.0 if is_t else 1.0,
                    "pc_patents": 2.0 if is_t else 0.0,
                    "in_hmdb": bool(is_t),
                    "in_chebi": False,
                    "in_lipidmaps": False,
                    "in_npatlas": False,
                    "c1_prob": 0.95 if ((q % 6 == 1) and is_t) else 0.02,
                    "writer_score": float("nan"),
                }
            )
            truth_flags.append(is_t)
        # 4 Written C3 candidates
        for j in range(4):
            is_t = is_c3 and (j == 0)
            sig = 3.6 if is_t else float(rng.normal(-0.4, 0.6))
            rows.append(
                {
                    "qid": q,
                    "metric_key": f"WRKEY{q:04d}J{j:04d}",
                    "ik14": f"WRKEY{q:04d}J{j:04d}",
                    "smiles": f"C{'C' * (j + 3)}N",
                    "formula": "C6H12O6",
                    "is_db": False,
                    "is_c1": False,
                    "is_edit": False,
                    "is_written": True,
                    "specuni_norag": sig + float(rng.normal(0.0, 0.15)),
                    "specuni_fwd": sig * 0.8 + float(rng.normal(0.0, 0.15)),
                    "fwd5_lce_bilat": sig * 1.1 + float(rng.normal(0.0, 0.15)),
                    "fwd6_lce_bilat": sig * 1.1 + float(rng.normal(0.0, 0.15)),
                    "fwd45_ll": sig * 0.8 + float(rng.normal(0.0, 0.15)),
                    "e2e_v2_score": sig * 0.9 + float(rng.normal(0.0, 0.15)),
                    "tc_v3_norag": sig * 0.6 + float(rng.normal(0.0, 0.15)),
                    "s1u_v5": sig * 0.5 + float(rng.normal(0.0, 0.15)),
                    "fwd5_explained": 0.88 if is_t else float(rng.uniform(0.20, 0.50)),
                    "fwd6_explained": 0.86 if is_t else float(rng.uniform(0.20, 0.50)),
                    "fh_logp": -0.2,
                    "fh_prob": 0.85,
                    "abs_ppm": 1.2,
                    "fh_rank": 1,
                    "ana_lib_max": 0.85 if is_t else float(rng.uniform(0.15, 0.40)),
                    "ana_lib_cos_tan": 0.78 if is_t else float(rng.uniform(0.10, 0.30)),
                    "ana_uni_max": 0.87 if is_t else float(rng.uniform(0.15, 0.42)),
                    "in_coconut": False,
                    "in_lotus": False,
                    "np_likeness": 1.4 if is_t else 0.0,
                    "pc_literature": 0.0,
                    "pc_synonyms": 0.0,
                    "pc_patents": 0.0,
                    "in_hmdb": False,
                    "in_chebi": False,
                    "in_lipidmaps": False,
                    "in_npatlas": False,
                    "c1_prob": 0.0,
                    "writer_score": 2.0 if is_t else float(rng.normal(0.0, 0.5)),
                }
            )
            truth_flags.append(is_t)

    df = pl.DataFrame(rows)
    tape = ProposalTape(rows=df)
    return (
        tape,
        np.asarray(truth_flags, dtype=np.bool_),
        np.asarray(owner_qids, dtype=np.int64),
        np.asarray(owner_c3, dtype=np.bool_),
        np.asarray(owner_w, dtype=np.float64),
    )


def test_cold_zero_lightgbm_blocked_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Strictly verify full fit -> save -> load -> issue_top25 works with `sys.modules['lightgbm'] = None`."""
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    assert_no_lightgbm_loaded("test-cold-blocked")

    tape, truth, o_qids, o_c3, o_w = _make_synthetic_tape(24, seed=11)
    model = OpenSupportKeyPosterior.fit(tape.rows, truth, o_qids, o_c3, o_w)
    issued, q_states, probs = model.issue_top25(tape, k=25)

    assert issued.height == 24
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0 + 1e-12)

    # Verify exact probability conservation across all 4 open-support events
    total_mass = (
        q_states["p_in_db"].to_numpy()
        + q_states["p_omitted_mass"].to_numpy()
        + q_states["p_absent_cov"].to_numpy()
        + q_states["p_absent_unwritten"].to_numpy()
    )
    np.testing.assert_allclose(total_mass, 1.0, atol=1e-12)

    # Verify JSON roundtrip exact 0.0 ULP parity
    p = tmp_path / "native_posterior.json"
    model.save(p)
    reloaded = OpenSupportKeyPosterior.load(p)
    _, _, probs2 = reloaded.issue_top25(tape, k=25)
    assert float(np.max(np.abs(probs - probs2))) == 0.0

    # Verify average_posteriors works cleanly
    avg = average_posteriors([model, reloaded])
    _, _, probs3 = avg.issue_top25(tape, k=25)
    assert float(np.max(np.abs(probs - probs3))) < 1e-12


def test_assert_no_lightgbm_fails_closed_when_injected(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = types.ModuleType("lightgbm")
    monkeypatch.setitem(sys.modules, "lightgbm", fake)
    with pytest.raises(RuntimeError, match="lightgbm is loaded"):
        assert_no_lightgbm_loaded("test-guard")


def test_forbidden_legacy_columns_rejected_and_stripped() -> None:
    with pytest.raises(ValueError, match="forbidden legacy"):
        assert_zero_lgbm_columns(["qid", "ik14", "s2", "pc_sids"])
    with pytest.raises(ValueError, match="forbidden legacy"):
        assert_zero_lgbm_columns(["qid", "release", "f0"])

    raw = pl.DataFrame(
        {
            "qid": [1, 1],
            "metric_key": ["KEYAAAAAAAAAAA", "KEYAAAAAAAAAAA"],
            "ik14": ["KEYAAAAAAAAAAA", "KEYAAAAAAAAAAA"],
            "smiles": ["CCO", "CCO"],
            "is_db": [True, False],
            "is_written": [False, True],
            "s2": [1.23, None],
            "pc_sids": [42, 0],
            "specuni_norag": [1.5, 1.8],
        }
    )
    tape = ProposalTape.from_raw_offers(raw)
    assert tape.rows.height == 1
    assert "s2" not in tape.rows.columns
    assert "pc_sids" not in tape.rows.columns
    assert bool(tape.rows["is_db"][0]) is True
    assert bool(tape.rows["is_written"][0]) is True
    assert int(tape.rows["n_routes_merged"][0]) == 2
    assert float(tape.rows["specuni_norag"][0]) == pytest.approx(1.8)


def test_db_anchored_common_scale_zero_ulp_invariance_and_no_f0_crush() -> None:
    """Appending written C3 candidates must NOT perturb DB scores (0.0 ULP) and strong written wins cleanly."""
    reg = JudgeRegistry()
    db_only = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1],
            "is_db": [True, True, True, True],
            "formula": ["C6H12O6"] * 4,
            "specuni_norag": [0.2, 0.8, 1.1, 1.5],
            "fwd5_lce_bilat": [-1.0, 0.0, 0.5, 1.2],
            "fwd6_lce_bilat": [-1.2, 0.1, 0.4, 1.0],
        }
    )
    with_written = pl.concat(
        [
            db_only,
            pl.DataFrame(
                {
                    "qid": [1, 1],
                    "is_db": [False, False],
                    "formula": ["C6H12O6", "C6H12O6"],
                    "specuni_norag": [3.5, -0.5],
                    "fwd5_lce_bilat": [3.8, -0.8],
                    "fwd6_lce_bilat": [3.6, -0.9],
                }
            ),
        ],
        how="vertical",
    )
    p0 = compute_common_scale_physics(db_only, reg)
    p1 = compute_common_scale_physics(with_written, reg)
    for col in ("phys_consensus", "z_su_nr", "z_fwd5", "z_fwd6b"):
        assert float(np.max(np.abs(p0[col] - p1[col][:4]))) == 0.0
    # Strong written candidate (row 4) must strictly exceed max DB candidate on common scale
    assert float(p1["phys_consensus"][4]) > float(np.max(p1["phys_consensus"][:4])) + 1.5


def test_pluggable_judge_slots_specuni_v30_and_ura_v21(tmp_path: Path) -> None:
    reg = JudgeRegistry()
    df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1],
            "ik14": ["A", "B", "C", "D"],
            "is_db": [True, True, True, True],
            "formula": ["C6H12O6"] * 4,
            "specuni_norag": [0.1, 0.2, 0.3, 0.4],
        }
    )
    v30_p = tmp_path / "specuni_v30.parquet"
    ura_p = tmp_path / "ura_v21.parquet"
    pl.DataFrame({"qid": [1, 1, 1, 1], "ik14": ["A", "B", "C", "D"], "specuni_v30_norag": [5.0, 0.0, 0.0, 0.0]}).write_parquet(v30_p)
    pl.DataFrame({"qid": [1, 1, 1, 1], "ik14": ["A", "B", "C", "D"], "ura_v21_lik": [4.0, 0.0, 0.0, 0.0]}).write_parquet(ura_p)

    df2 = reg.attach_plugin_parquet(df, v30_p, PLUGIN_SLOT_SPECUNI_V30)
    df2 = reg.attach_plugin_parquet(df2, ura_p, PLUGIN_SLOT_URA_V21)
    out = compute_common_scale_physics(df2, reg)
    assert "z_plugin_specuni_v30" in out
    assert "z_plugin_ura_v21" in out
    assert float(out["phys_consensus"][0]) > float(out["phys_consensus"][3])

    r_sc, p_sc = score_pure_physics_swapguard(df2, df2, reg)
    np.testing.assert_allclose(r_sc, p_sc, atol=1e-12)


def test_numba_popcount_tanimoto_exact_match() -> None:
    rng = np.random.default_rng(123)
    cand_bits = rng.integers(0, 2, size=(12, 2048), dtype=np.uint8)
    ana_bits = rng.integers(0, 2, size=(5, 2048), dtype=np.uint8)
    cand_u64 = np.packbits(cand_bits, axis=1, bitorder="little").view(np.uint64)
    ana_u64 = np.packbits(ana_bits, axis=1, bitorder="little").view(np.uint64)
    ana_cos = np.array([0.9, 0.8, 0.7, 0.6, 0.5], dtype=np.float32)

    m_tan, cw_tan, sm_tan = batch_analog_tanimoto_u64(cand_u64, ana_u64, ana_cos, 5)
    # Exact Python reference
    w = ana_cos / ana_cos.sum()
    for i in range(12):
        tans = []
        for j in range(5):
            inter = int((cand_bits[i] & ana_bits[j]).sum())
            union = int((cand_bits[i] | ana_bits[j]).sum())
            tans.append(inter / union if union > 0 else 0.0)
        assert float(m_tan[i]) == pytest.approx(max(tans), abs=1e-5)
        assert float(cw_tan[i]) == pytest.approx(float(np.dot(w, tans)), abs=1e-5)
        assert 0.0 <= float(sm_tan[i]) <= 1.0


def test_db_anchored_zscore_handles_all_nan_and_singleton() -> None:
    z, fin = db_anchored_zscore_per_query(
        np.array([np.nan, 1.0, np.nan]),
        np.array([1, 2, 2]),
        np.array([True, True, False]),
    )
    assert np.all(np.isfinite(z))
    assert not fin[0] and fin[1] and not fin[2]


def test_db_anchored_zscore_zero_ulp_invariance_with_fewer_than_three_db_anchors() -> None:
    """Appending an unsupported writer must leave DB scores 0.0 ULP identical even with 1 or 2 DB anchors!"""
    for n_db in (1, 2):
        v_db = np.array([1.2] if n_db == 1 else [1.2, 2.4], dtype=np.float64)
        q_db = np.ones(n_db, dtype=np.int64)
        m_db = np.ones(n_db, dtype=np.bool_)
        z0, _ = db_anchored_zscore_per_query(v_db, q_db, m_db, sd_floor=0.25)

        v_aug = np.concatenate((v_db, np.array([9.5, -4.0], dtype=np.float64)))
        q_aug = np.ones(n_db + 2, dtype=np.int64)
        m_aug = np.array([True] * n_db + [False, False], dtype=np.bool_)
        z1, _ = db_anchored_zscore_per_query(v_aug, q_aug, m_aug, sd_floor=0.25)
        assert float(np.max(np.abs(z0 - z1[:n_db]))) == 0.0


def test_empty_db_slate_separates_omitted_from_absent_unwritten() -> None:
    """Empty DB slate (`has_db=False`) must keep `p_omitted_mass = 1 - p_absent > 0`, never forcing `p_absent ~ 1`!"""
    tape, truth, o_qids, o_c3, o_w = _make_synthetic_tape(24, seed=19)
    model = OpenSupportKeyPosterior.fit(tape.rows, truth, o_qids, o_c3, o_w)

    # Filter one query down to written-only (empty DB slate)
    empty_db = tape.rows.filter((pl.col("qid") == 1) & ~pl.col("is_db"))
    key_prob, qs = model.score_posterior(empty_db)
    assert qs.height == 1
    assert bool(qs["has_db"][0]) is False
    assert float(qs["p_in_db"][0]) == 0.0
    assert float(qs["p_absent"][0]) < 0.99
    assert float(qs["p_omitted_mass"][0]) == pytest.approx(1.0 - float(qs["p_absent"][0]), abs=1e-12)
    assert float(qs["p_in_db"][0] + qs["p_omitted_mass"][0] + qs["p_absent_cov"][0] + qs["p_absent_unwritten"][0]) == pytest.approx(1.0, abs=1e-12)
    assert float(np.sum(key_prob)) == pytest.approx(float(qs["p_absent_cov"][0]), abs=1e-12)


def test_rediscovered_db_key_never_receives_absent_mass() -> None:
    """A catalogue key rediscovered by a writer stays strictly in `K_DB` and receives ZERO `p_absent` mass."""
    tape, truth, o_qids, o_c3, o_w = _make_synthetic_tape(24, seed=23)
    model = OpenSupportKeyPosterior.fit(tape.rows, truth, o_qids, o_c3, o_w)

    # Mark DB key 0 of query 1 as ALSO rediscovered by a writer (`is_db=True, is_written=True`)
    q1 = tape.rows.filter(pl.col("qid") == 1).with_columns(
        pl.when(pl.col("metric_key") == "DBKEY0001J0000").then(True).otherwise(pl.col("is_written")).alias("is_written")
    )
    key_prob, qs = model.score_posterior(q1)
    is_db = q1["is_db"].to_numpy()
    assert float(np.sum(key_prob[is_db])) == pytest.approx(float(qs["p_in_db"][0]), abs=1e-12)
    assert float(np.sum(key_prob[~is_db])) == pytest.approx(float(qs["p_absent_cov"][0]), abs=1e-12)


def test_unscored_tail_row_never_promoted_by_s1u_v5_or_zero_fill() -> None:
    """An unscored row missing all Stage-B engines must NEVER beat finite Stage-B scored rows via s1u_v5 or 0-fill."""
    reg = JudgeRegistry()
    df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 1],
            "is_db": [True, True, True, True, True],
            "formula": ["C6H12O6"] * 5,
            "specuni_norag": [0.1, 0.5, 1.2, np.nan, np.nan],
            "fwd5_lce_bilat": [-0.2, 0.4, 1.1, np.nan, np.nan],
            "fwd6_lce_bilat": [-0.1, 0.3, 1.0, np.nan, np.nan],
            "s1u_v5": [0.1, 0.2, 0.3, 9.9, np.nan],
        }
    )
    out = compute_common_scale_physics(df, reg)
    assert out["has_core_phys"][2] == 1.0
    assert out["has_core_phys"][3] == 0.0
    assert out["has_core_phys"][4] == 0.0
    assert float(out["phys_consensus"][3]) == pytest.approx(-2.5)
    assert float(out["phys_consensus"][4]) == pytest.approx(-2.5)
    assert float(out["phys_consensus"][2]) > float(out["phys_consensus"][3]) + 2.0


def test_rho_cov_written_only_is_empirically_learned_not_hardcoded() -> None:
    """`rho_cov_written_only` must respond empirically to training-fold written C3 coverage (no hardcoded 0.72)."""
    tape, truth, o_qids, o_c3, o_w = _make_synthetic_tape(48, seed=29)
    m_high = OpenSupportKeyPosterior.fit(tape.rows, truth, o_qids, o_c3, o_w)
    # Zero out half of the written C3 truths to simulate lower writer recall
    truth_lo = truth.copy()
    c3_wri_pos = np.flatnonzero(truth & (~tape.rows["is_db"].to_numpy()))
    truth_lo[c3_wri_pos[::2]] = False
    m_low = OpenSupportKeyPosterior.fit(tape.rows, truth_lo, o_qids, o_c3, o_w)
    assert m_high.rho_cov_written_only > m_low.rho_cov_written_only + 0.15


def test_proposal_tape_from_raw_offers_is_idempotent() -> None:
    """Re-running `ProposalTape.from_raw_offers` on an already-canonicalized tape must succeed cleanly."""
    tape, *_ = _make_synthetic_tape(8, seed=37)
    t1 = ProposalTape.from_raw_offers(tape.rows)
    t2 = ProposalTape.from_raw_offers(t1.rows)
    assert t2.rows.height == t1.rows.height
    assert t2.rows["n_routes_merged"].to_list() == t1.rows["n_routes_merged"].to_list()


def test_score_posterior_zero_ulp_invariance_under_unsupported_writer_appends() -> None:
    """Appending all-NaN unsupported writers (even sharing formulas!) must leave DB posteriors 0.0 ULP invariant."""
    tape, truth, o_qids, o_c3, o_w = _make_synthetic_tape(16, seed=41)
    model = OpenSupportKeyPosterior.fit(tape.rows, truth, o_qids, o_c3, o_w)

    base_db = tape.rows.filter(pl.col("is_db"))
    kp0, qs0 = model.score_posterior(base_db)

    # Append 3 completely unscored (all-NaN physics/c2) writers per query with matching formula
    extra_rows = []
    for q in base_db["qid"].unique().sort().to_list():
        for j in range(3):
            extra_rows.append(
                {
                    "qid": int(q),
                    "metric_key": f"UNSUP{int(q):04d}W{j:04d}",
                    "ik14": f"UNSUP{int(q):04d}W{j:04d}",
                    "smiles": "CCCCCC",
                    "formula": "C10H16O",
                    "is_db": False,
                    "is_c1": False,
                    "is_edit": False,
                    "is_written": True,
                    "is_hyp": False,
                    "is_nondb_source": False,
                }
            )
    ext_df = pl.DataFrame(extra_rows)
    for c, dt in base_db.schema.items():
        if c not in ext_df.columns:
            ext_df = ext_df.with_columns(pl.lit(None, dtype=dt).alias(c))
    with_unsup = pl.concat([base_db, ext_df.select(base_db.columns)], how="vertical")
    kp1, qs1 = model.score_posterior(with_unsup)

    db_m = with_unsup["is_db"].to_numpy()
    assert float(np.max(np.abs(kp1[db_m] - kp0))) == 0.0
    assert float(np.max(np.abs(kp1[~db_m]))) == 0.0
    assert float(np.max(np.abs(qs1["p_in_db"].to_numpy() - qs0["p_in_db"].to_numpy()))) == 0.0
    assert float(np.max(np.abs(qs1["p_absent"].to_numpy() - qs0["p_absent"].to_numpy()))) == 0.0
    assert float(np.max(np.abs(qs1["p_omitted"].to_numpy() - qs0["p_omitted"].to_numpy()))) == 0.0


def test_average_posteriors_exact_affine_logit_parity() -> None:
    """`average_posteriors` must match the exact mean of standardized fold logits even when mu/sd differ sharply."""
    from casmi.specworld.native_arm import _average_standardized_linear

    ws = [[2.0, -1.0], [0.5, 3.0]]
    bs = [0.2, -0.4]
    mus = [[10.0, 1.0], [2.0, 5.0]]
    sds = [[0.5, 2.0], [4.0, 0.25]]
    w_a, b_a, mu_a, sd_a = _average_standardized_linear(ws, bs, mus, sds)
    rng = np.random.default_rng(7)
    X = rng.normal(loc=5.0, scale=3.0, size=(20, 2))
    true_mean = 0.5 * (
        ((X - np.array(mus[0])) / np.array(sds[0])) @ np.array(ws[0]) + bs[0]
        + ((X - np.array(mus[1])) / np.array(sds[1])) @ np.array(ws[1]) + bs[1]
    )
    avg_logit = ((X - np.array(mu_a)) / np.array(sd_a)) @ np.array(w_a) + b_a
    assert float(np.max(np.abs(avg_logit - true_mean))) < 1e-12


def test_plugin_judge_directly_moves_score_posterior_rankings() -> None:
    """Plugging in `SpecUni v30` must directly change `score_posterior` rankings even when `w_db[phys_consensus]==0`."""
    tape, truth, o_qids, o_c3, o_w = _make_synthetic_tape(16, seed=43)
    model = OpenSupportKeyPosterior.fit(tape.rows, truth, o_qids, o_c3, o_w)
    # Force w_db["phys_consensus"] = 0.0 to simulate a collinearity-zeroed consensus weight
    w_db_z = list(model.w_db)
    w_db_z[model.db_feature_names.index("phys_consensus")] = 0.0
    from dataclasses import replace

    m_zero = replace(model, w_db=tuple(w_db_z))
    q1 = tape.rows.filter((pl.col("qid") == 1) & pl.col("is_db"))
    # Clone row 1 twice with identical baseline features and opposite SpecUni v30 scores -> plug-in must break the tie!
    r_a = q1.slice(1, 1).with_columns(pl.lit("PLUGKEY0000001").alias("metric_key"), pl.lit(10.0).alias("specuni_v30_norag"))
    r_b = q1.slice(1, 1).with_columns(pl.lit("PLUGKEY0000002").alias("metric_key"), pl.lit(-10.0).alias("specuni_v30_norag"))
    q1_v30 = pl.concat([q1.with_columns(pl.lit(0.0).alias("specuni_v30_norag")), r_a, r_b], how="vertical")
    reg_v30 = JudgeRegistry(m_zero.engines)
    reg_v30.register(PLUGIN_SLOT_SPECUNI_V30)
    kp_v30, _ = m_zero.score_posterior(q1_v30, registry=reg_v30)
    assert float(kp_v30[-2]) > float(kp_v30[-1]) * 3.0


def test_proposal_tape_without_ik14_min_agg_and_empty_issue() -> None:
    """`ProposalTape` works without `ik14`, uses `.min()` for `abs_ppm/fh_rank/w_rank`, and `issue_top25` handles empty."""
    raw = pl.DataFrame(
        {
            "qid": [1, 1],
            "metric_key": ["KEY00000000001", "KEY00000000001"],
            "smiles": ["CCO", "CCO"],
            "is_db": [True, False],
            "is_written": [False, True],
            "abs_ppm": [4.5, 0.8],
            "fh_rank": [3, 1],
            "w_rank": [10, 2],
            "specuni_norag": [0.5, 1.2],
        }
    )
    tape = ProposalTape.from_raw_offers(raw)
    assert tape.rows.height == 1
    assert float(tape.rows["abs_ppm"][0]) == pytest.approx(0.8)
    assert int(tape.rows["fh_rank"][0]) == 1
    assert int(tape.rows["w_rank"][0]) == 2

    tape_s, truth, o_qids, o_c3, o_w = _make_synthetic_tape(8, seed=47)
    model = OpenSupportKeyPosterior.fit(tape_s.rows, truth, o_qids, o_c3, o_w)
    empty_tape = ProposalTape(rows=tape_s.rows.head(0), key_map={})
    iss, qs, kp = model.issue_top25(empty_tape)
    assert iss.height == 0 and iss.schema == {"qid": pl.Int64, "smiles": pl.List(pl.String)}
    assert qs.height == 0 and len(kp) == 0


@pytest.mark.slow(reason="spawns fresh Python subprocess to verify cold zero-lightgbm import isolation")
def test_serve_cli_cold_subprocess_zero_lightgbm(tmp_path: Path) -> None:
    """Run `scripts/specworld/serve_native_zero_lgbm.py` in a fresh subprocess with `lightgbm` hard-blocked!"""
    import json
    import subprocess

    tape, truth, o_qids, o_c3, o_w = _make_synthetic_tape(16, seed=31)
    model = OpenSupportKeyPosterior.fit(tape.rows, truth, o_qids, o_c3, o_w)
    model_p = tmp_path / "model.json"
    offers_p = tmp_path / "offers.parquet"
    out_dir = tmp_path / "served"
    model.save(model_p)
    tape.rows.write_parquet(offers_p)

    wt_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; sys.modules['lightgbm'] = None; "
        f"sys.path.insert(0, {str(wt_root / 'src')!r}); "
        f"sys.path.insert(0, {str(wt_root)!r}); "
        "from pathlib import Path; "
        "from scripts.specworld.serve_native_zero_lgbm import run_native_zero_lgbm_serve; "
        f"rec = run_native_zero_lgbm_serve(Path({str(offers_p)!r}), Path({str(model_p)!r}), Path({str(out_dir)!r})); "
        "assert rec['lightgbm_in_sys_modules'] is False; "
        "assert rec['nan_count'] == 0 and rec['dup_qids'] == 0 and rec['n_queries'] == 16; "
        "print('COLD_ZERO_LGBM_OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "COLD_ZERO_LGBM_OK" in res.stdout
    receipt = json.loads((out_dir / "receipt.json").read_text())
    assert receipt["lightgbm_in_sys_modules"] is False
    assert receipt["n_queries"] == 16
