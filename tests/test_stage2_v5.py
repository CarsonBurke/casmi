"""Unit tests for Stage2-v5 feature isolation, monotone constraints, spread_floor, swap_clean, non-NP copies & caching."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.stage2_v5.features import (  # noqa: E402
    CURATED_FLAG_COLS,
    POPULARITY_LOG1P_CAPS,
    RAW_POPULARITY_COLS,
    PanelFeatureCache,
    build_features,
    clear_np_db_features,
    drop_writer_features,
    fit_spread_floors,
)
from scripts.stage2_v5.train_eval import _h1_preservation, fit_oof_panel, predict_zero_shot  # noqa: E402


def _synthetic_panel(n_queries: int = 30, n_cands: int = 12, seed: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    q_rows = []
    c_rows = []
    for q in range(n_queries):
        fam = f"fam_{q % 10}"
        mass = 300.0 + 15.0 * (q % 20)
        q_rows.append(
            {
                "qid": q,
                "family": fam,
                "truth_key": f"KEY_{q:03d}_00",
                "spectra": [1000 + q],
                "physical_neutral_mass": mass,
                "ce_present": bool(q % 3 != 0),
                "has_negative": bool(q % 4 == 0),
                "has_na": bool(q % 5 == 0),
                "has_cl": False,
                "max_two_cut_hit": float(rng.uniform(0.5, 1.0)),
                "max_forward_explained": float(rng.uniform(0.3, 0.9)),
                "n_scans": 4,
                "median_peaks": 25.0,
            }
        )
        for c in range(n_cands):
            is_true = c == 0
            sig = 2.0 if is_true else 0.0
            c_rows.append(
                {
                    "qid": q,
                    "ik14": f"IK{q:04d}_{c:02d}XXXXXX",
                    "key": f"KEY_{q:03d}_{c:02d}",
                    "formula": f"C{10 + (c % 3)}H20O2",
                    "is_true": is_true,
                    "e2e_rag": float(sig + rng.normal(0.0, 0.8)),
                    "e2e_norag": float(0.8 * sig + rng.normal(0.0, 0.8)),
                    "e2e_p_absent": 0.1,
                    "fwd_ll": float(sig + rng.normal(0.0, 1.0)),
                    "fwd_explained": float(np.clip(0.5 + 0.2 * is_true + rng.normal(0.0, 0.1), 0.0, 1.0)),
                    "tc_norag": float(0.9 * sig + rng.normal(0.0, 0.7)),
                    "tc_rag": float(1.1 * sig + rng.normal(0.0, 0.7)),
                    "tc_bi": float(0.6 * sig + rng.normal(0.0, 0.8)),
                    "writer": float(-20.0 + 3.0 * is_true + rng.normal(0.0, 2.0)),
                    "writer_pmi": float(0.5 * sig + rng.normal(0.0, 0.5)),
                    "writer_v5": float(-18.0 + 3.2 * is_true + rng.normal(0.0, 2.0)),
                    "writer_v5_pmi": float(0.6 * sig + rng.normal(0.0, 0.5)),
                    "two_cut_hit": float(np.clip(0.6 + 0.2 * is_true + rng.normal(0.0, 0.1), 0.0, 1.0)),
                    "in_k128": 1.0 if c < 8 else 0.0,
                    "in_pubchem": bool(is_true or c % 3 == 0),
                    "in_coconut": bool(is_true or c % 4 == 0),
                    "in_lotus": bool(c % 5 == 0),
                    "in_hmdb": False,
                    "in_chebi": False,
                    "in_lipidmaps": False,
                    "in_npatlas": False,
                    "in_library": bool(c % 6 == 0),
                    "generated": bool(c >= 8),
                    "n_routes": 2 if c >= 8 else 0,
                    "np_likeness": float(rng.normal(0.5, 1.0)),
                    "pc_literature": 50000 if c == 1 else (10 if is_true else 0),
                    "pc_patents": 20000 if c == 1 else 0,
                    "pc_synonyms": 10000 if c == 1 else 2,
                    "pc_sids": 8000 if c == 1 else 3,
                    "pc_n_cids": 500 if c == 1 else 1,
                    "coconut_organisms": 1000 if c == 1 else 1,
                    "lotus_organisms": 0,
                }
            )
    return pl.DataFrame(c_rows).sort("qid", "ik14"), pl.DataFrame(q_rows).sort("qid")


def test_arm_feature_isolation_and_popularity_caps() -> None:
    rows, queries = _synthetic_panel()
    cache = PanelFeatureCache.from_panel(rows, queries)
    floors = fit_spread_floors(rows, queries, np.ones(len(queries), dtype=bool), cache=cache)

    X_noprov, sp_noprov = build_features(rows, queries, floors, arm="noprov", cache=cache)
    X_noprov_uncached, _ = build_features(rows, queries, floors, arm="noprov")
    np.testing.assert_allclose(X_noprov, X_noprov_uncached, equal_nan=True)

    X_nopop, sp_nopop = build_features(rows, queries, floors, arm="nopop", cache=cache)
    X_cap, sp_cap = build_features(rows, queries, floors, arm="capped_prior", cache=cache)
    X_sc, sp_sc = build_features(rows, queries, floors, arm="noprov", swap_clean=True, cache=cache)

    # noprov has zero DB / popularity / formula count features.
    assert set(sp_noprov.names).isdisjoint(CURATED_FLAG_COLS)
    assert set(sp_noprov.names).isdisjoint(RAW_POPULARITY_COLS)
    assert "np_likeness" not in sp_noprov.names
    assert "is_known_db" not in sp_noprov.names

    # swap_clean noprov excludes structural-prior writer_canon, writer_v5, and tc_bi, retaining writer_pmi_z.
    assert "writer_pmi_z" in sp_sc.names
    assert "writer_z" not in sp_sc.names
    assert "writer_v5_z" not in sp_sc.names
    assert "tc_bi_z" not in sp_sc.names
    assert X_sc.dtype == np.float32

    # nopop has curated DB flags + np_likeness + dual writer, ZERO popularity.
    assert "in_coconut" in sp_nopop.names
    assert "in_hmdb" in sp_nopop.names
    assert "writer_v5_z" in sp_nopop.names
    assert "writer_v4v5_mean_z" in sp_nopop.names
    assert set(sp_nopop.names).isdisjoint(RAW_POPULARITY_COLS)
    assert not any(n.startswith("cap_") for n in sp_nopop.names)

    # capped_prior caps extreme counts strictly at POPULARITY_LOG1P_CAPS, enforces +1 monotonicity, and bans pc_sids.
    assert not any("sid" in n for n in sp_cap.names)
    assert "phys_max_z" not in sp_cap.names
    idx = {n: i for i, n in enumerate(sp_cap.names)}
    assert X_cap[:, idx["cap_pc_literature"]].max() == pytest.approx(POPULARITY_LOG1P_CAPS["pc_literature"], abs=1e-5)
    assert X_cap[:, idx["cap_pc_synonyms"]].max() == pytest.approx(POPULARITY_LOG1P_CAPS["pc_synonyms"], abs=1e-5)
    assert X_cap[:, idx["cap_pc_patents"]].max() == pytest.approx(POPULARITY_LOG1P_CAPS["pc_patents"], abs=1e-5)
    assert X_cap[:, idx["cap_pc_n_cids"]].max() == pytest.approx(POPULARITY_LOG1P_CAPS["pc_n_cids"], abs=1e-5)
    assert X_cap[:, idx["cap_organisms"]].max() == pytest.approx(POPULARITY_LOG1P_CAPS["organisms"], abs=1e-5)
    for col in (
        "e2e_rag_pct",
        "fwd_ll_pct",
        "tc_primary_pct",
        "core_phys_mean_pct",
        "core_phys_min_pct",
        "cap_pc_literature",
        "cap_pc_synonyms",
        "cap_pc_patents",
        "cap_pc_n_cids",
        "cap_organisms",
        "cap_syn_qgap",
        "cap_syn_fgap",
        "cap_syn_pct",
        "cap_lit_qgap",
        "cap_cid_qgap",
        "cap_pop_composite_delta",
        "cap_pop_composite_qgap",
        "cap_pop_composite_fgap",
        "cap_prior_pct",
        "cap_formula_syn_max",
    ):
        assert sp_cap.monotone[idx[col]] == 1

    # clear_np_db_features zeroes NP-DB & generation flags while preserving PubChem & physics.
    X_clr = clear_np_db_features(X_cap, sp_cap)
    assert np.all(X_clr[:, idx["in_coconut"]] == 0.0)
    assert np.all(X_clr[:, idx["n_curated_dbs"]] == 0.0)
    assert np.all(X_clr[:, idx["formula_np_count"]] == 0.0)
    assert np.all(X_clr[:, idx["generated"]] == 0.0)
    assert np.all(np.isnan(X_clr[:, idx["np_likeness"]]))
    np.testing.assert_array_equal(X_clr[:, idx["in_pubchem"]], X_cap[:, idx["in_pubchem"]])
    np.testing.assert_array_equal(X_clr[:, idx["formula_pub_share"]], X_cap[:, idx["formula_pub_share"]])
    np.testing.assert_array_equal(X_clr[:, idx["cap_pc_literature"]], X_cap[:, idx["cap_pc_literature"]])
    np.testing.assert_array_equal(X_clr[:, idx["e2e_rag_z"]], X_cap[:, idx["e2e_rag_z"]])

    # drop_writer_features matches an all-NaN writer DataFrame bit-identically and never perturbs 3-engine core physics!
    X_dw = drop_writer_features(X_cap, sp_cap)
    rows_nowr = rows.with_columns(
        pl.lit(None, pl.Float64).alias("writer"),
        pl.lit(None, pl.Float64).alias("writer_pmi"),
        pl.lit(None, pl.Float64).alias("writer_v5"),
        pl.lit(None, pl.Float64).alias("writer_v5_pmi"),
    )
    X_nowr, _ = build_features(rows_nowr, queries, floors, arm="capped_prior")
    np.testing.assert_allclose(X_dw, X_nowr, equal_nan=True)
    assert np.all(X_dw[:, idx["writer_any_finite"]] == 0.0)
    assert np.all(X_dw[:, idx["writer_q_coverage"]] == 0.0)
    for col in ("core_phys_mean_pct", "core_phys_min_pct", "core_phys_std_pct", "core_phys_mean_z", "core_phys_min_z"):
        np.testing.assert_array_equal(X_cap[:, idx[col]], X_nowr[:, idx[col]])


def test_spread_floor_suppresses_flat_perm_noise() -> None:
    rows, queries = _synthetic_panel()
    floors = fit_spread_floors(rows, queries, np.ones(len(queries), dtype=bool))
    flat_perm = rows.with_columns((pl.col("tc_norag") * 1e-4).alias("tc_norag"))
    X_r, sp = build_features(rows, queries, floors, arm="noprov", swap_clean=True)
    X_p, _ = build_features(flat_perm, queries, floors, arm="noprov", swap_clean=True)
    i_tc = sp.names.index("tc_norag_z")
    assert np.std(X_r[:, i_tc]) > 0.5
    assert np.std(X_p[:, i_tc]) < 1e-3


def test_oof_swapguard_non_np_copies_and_zero_shot() -> None:
    rows, queries = _synthetic_panel(n_queries=30, n_cands=12, seed=42)
    rng = np.random.default_rng(99)
    n = len(rows)
    swap_rows = rows.with_columns(
        pl.Series("e2e_rag", rng.normal(0.0, 0.8, n)),
        pl.Series("e2e_norag", rng.normal(0.0, 0.8, n)),
        pl.Series("fwd_ll", rng.normal(0.0, 1.0, n)),
        pl.Series("fwd_explained", rng.uniform(0.2, 0.8, n)),
        pl.Series("tc_norag", rng.normal(0.0, 1e-3, n)),
        pl.Series("tc_rag", rng.normal(0.0, 1e-3, n)),
        pl.Series("tc_bi", rng.normal(0.0, 1e-3, n)),
        pl.Series("writer", rng.normal(-20.0, 2.0, n)),
        pl.Series("writer_pmi", rng.normal(0.0, 0.5, n)),
        pl.Series("writer_v5", rng.normal(-18.0, 2.0, n)),
        pl.Series("writer_v5_pmi", rng.normal(0.0, 0.5, n)),
        pl.Series("two_cut_hit", rng.uniform(0.4, 0.9, n)),
    )
    swap_queries = queries.with_columns(
        pl.Series("spectra", [[2000 + int(q)] for q in queries["qid"].to_list()])
    )

    fit = fit_oof_panel(
        rows,
        queries,
        arm="noprov",
        include_s1=False,
        include_shelf_flag=False,
        rounds=20,
        num_leaves=7,
        min_child_samples=10,
        lr=0.1,
        threads=1,
        swap_clean=True,
        swapped_rows=swap_rows,
        swapped_queries=swap_queries,
    )
    assert fit["mrr"] > 0.75
    assert fit["swap"]["perm_mrr"] < 0.45
    assert abs(fit["swap"]["median_rho"]) < 0.35

    # non_np_share + writer_drop_share cleared training copies train cleanly and return held non_np_mrr.
    fit_nnp = fit_oof_panel(
        rows,
        queries,
        arm="capped_prior",
        include_s1=False,
        include_shelf_flag=False,
        rounds=20,
        num_leaves=7,
        min_child_samples=10,
        lr=0.1,
        threads=1,
        non_np_share=0.30,
        writer_drop_share=0.35,
    )
    assert fit_nnp["mrr"] > 0.75
    assert fit_nnp["non_np_mrr"] > 0.70

    rows2, queries2 = _synthetic_panel(n_queries=15, n_cands=12, seed=7)
    zs_scores = predict_zero_shot(
        fit_nnp["boosters"],
        fit_nnp["floors"],
        rows2,
        queries2,
        arm="capped_prior",
        include_s1=False,
        include_shelf_flag=False,
    )
    assert zs_scores.shape == (len(rows2),)
    assert np.all(np.isfinite(zs_scores))

    pres = _h1_preservation(np.array([1.0, 0.5, 1.0, 1.0]), np.array([1.0, 1.0, 0.5, 0.25]))
    assert pres == {"base_top1": 2, "new_top1": 3, "kept": 1, "lost": 1, "gained": 2, "preservation_rate": 0.5}


def test_shelf_k128_boundary() -> None:
    rows, queries = _synthetic_panel(n_queries=30, n_cands=12, seed=11)
    shelf = rows.with_columns(
        *[
            pl.when(pl.col("in_k128") > 0.5).then(pl.col(c)).otherwise(None).alias(c)
            for c in ("e2e_rag", "e2e_norag", "fwd_ll", "fwd_explained", "tc_norag", "tc_rag", "tc_bi", "two_cut_hit")
        ]
    )
    floors = fit_spread_floors(shelf, queries, np.ones(len(queries), dtype=bool))
    X, sp = build_features(shelf, queries, floors, arm="nopop", include_shelf_flag=True)
    i_flag = sp.names.index("in_k128")
    i_e2e = sp.names.index("e2e_rag_z")
    i_wr = sp.names.index("writer_v4v5_mean_z")
    non_k128 = X[:, i_flag] == 0.0
    assert non_k128.any()
    assert np.all(np.isnan(X[non_k128, i_e2e]))
    assert np.all(np.isfinite(X[non_k128, i_wr]))

    fit = fit_oof_panel(
        shelf,
        queries,
        arm="nopop",
        include_s1=False,
        include_shelf_flag=True,
        rounds=20,
        num_leaves=7,
        min_child_samples=10,
        lr=0.1,
        threads=1,
        non_np_share=0.30,
    )
    assert fit["mrr"] > 0.70
    assert np.all(np.isfinite(fit["scores"]))


def test_export_bundle_roundtrip_parity_and_shuffle_invariance(tmp_path: Path) -> None:
    from casmi.stage2_v5.serve import export_stage2_bundle
    from scripts.stage2_v5.export_bundle import fit_full_booster, verify_exported_bundle

    rows, queries = _synthetic_panel(n_queries=24, n_cands=10, seed=19)
    for arm in ("capped_prior", "nopop"):
        booster, spec, floors = fit_full_booster(
            rows,
            queries,
            arm=arm,
            include_s1=False,
            include_shelf_flag=True,
            rounds=15,
            num_leaves=7,
            min_child_samples=10,
            lr=0.1,
            threads=1,
            non_np_share=0.30,
            writer_drop_share=0.35,
        )
        bdir = tmp_path / f"bundle_{arm}"
        export_stage2_bundle(bdir, booster, spec, floors, tag=f"test-{arm}")
        ver = verify_exported_bundle(bdir, booster, spec, floors, rows, queries)
        assert ver["roundtrip_bitexact"] is True
        assert ver["shuffle_invariant"] is True
        assert ver["mask_writer_bitexact"] is True
        assert ver["zero_pc_sids"] is True
        assert ver["eval_mrr"] > 0.75


def test_union_feature_extension_bundle_uses_the_training_transform(tmp_path: Path) -> None:
    from casmi.stage2_v5.serve import Stage2V5Ranker, export_stage2_bundle
    from casmi.stage2_v5.union_features import FEATURE_VERSION, augment_features
    from scripts.stage2_v5.export_bundle import fit_full_booster

    rows, queries = _synthetic_panel(n_queries=10, n_cands=8, seed=21)
    position = np.arange(len(rows)) % 8
    rows = rows.with_columns(
        e2e_rag=pl.Series(np.where(position < 2, 5., 0.)),
        fwd_ll=pl.Series(np.where(position == 0, 5., 0.)),
        physics_v5=pl.Series(np.where(position < 6, np.cos(position), np.nan)),
        substructure_ll=pl.Series(np.where(position < 6, np.sin(position), np.nan)),
        substructure_rank=pl.Series(np.where(position < 6, position + 1., np.nan)),
        formula_logp=pl.Series(np.where(position < 6, -.5 * (position // 2 + 1), np.nan)),
        formula_rank=pl.Series(np.where(position < 6, position // 2 + 1., np.nan)),
        from_incumbent=pl.Series(position > 1),
        from_v7=pl.Series(position < 6),
        from_legacy_formula=pl.Series(position == 5),
    ).sort("qid", "ik14")
    booster, spec, floors = fit_full_booster(
        rows, queries, arm="capped_prior", include_s1=False, include_shelf_flag=True,
        rounds=5, num_leaves=5, min_child_samples=5, lr=.1, threads=1,
        non_np_share=.3, writer_drop_share=.35, extra_features=augment_features,
    )
    base, base_spec = build_features(
        rows, queries, floors, arm="capped_prior", include_s1=False, include_shelf_flag=True,
    )
    matrix, supplied_spec = augment_features(rows, base, base_spec)
    assert supplied_spec == spec
    export_stage2_bundle(tmp_path, booster, spec, floors, tag="union-fixture", feature_extension=FEATURE_VERSION)
    ranker = Stage2V5Ranker(tmp_path)
    np.testing.assert_array_equal(ranker.score_frame(rows.reverse(), queries.reverse()), booster.predict(matrix)[::-1])
    with pytest.raises(ValueError, match="Stage2 feature extension"):
        export_stage2_bundle(tmp_path, booster, spec, floors, tag="invalid", feature_extension="unknown")


def test_clean_writer_bundle_preserves_the_training_transform(tmp_path: Path) -> None:
    from casmi.stage2_v5.clean_writer_features import FEATURE_VERSION, RAW_RANK, RAW_SCORES, clean_features
    from casmi.stage2_v5.serve import Stage2V5Ranker, export_stage2_bundle
    from scripts.stage2_v5.export_bundle import fit_full_booster

    rows, queries = _synthetic_panel(n_queries=10, n_cands=8, seed=21)
    rank = np.arange(len(rows)) % 8 + 1
    rows = rows.with_columns(
        pl.Series(RAW_RANK, np.where(rank <= 4, rank, np.nan)),
        *(pl.Series(name, np.where(rank <= 4, (i + 1) * np.cos(rank), np.nan))
          for i, name in enumerate(RAW_SCORES)),
    ).sort("qid", "ik14")
    booster, spec, floors = fit_full_booster(
        rows, queries, arm="capped_prior", include_s1=False, include_shelf_flag=True,
        rounds=5, num_leaves=5, min_child_samples=5, lr=.1, threads=1, extra_features=clean_features,
    )
    base, base_spec = build_features(
        rows, queries, floors, arm="capped_prior", include_s1=False, include_shelf_flag=True,
    )
    matrix, supplied_spec = clean_features(rows, base, base_spec)
    assert supplied_spec == spec
    export_stage2_bundle(tmp_path, booster, spec, floors, tag="clean-writer-fixture", feature_extension=FEATURE_VERSION)
    ranker = Stage2V5Ranker(tmp_path)
    np.testing.assert_array_equal(ranker.score_frame(rows.reverse(), queries.reverse()), booster.predict(matrix)[::-1])


def test_graph_bundle_uses_packed_fingerprints_and_masks_writer(tmp_path: Path) -> None:
    from casmi.isoformer.fp_sidecar import FORMAT, FpSidecar
    from casmi.stage2_v5.consensus_panel import GRAPH_COLUMNS, attach_consensus
    from casmi.stage2_v5.serve import Stage2V5Ranker, export_stage2_bundle
    from scripts.stage2_v5.export_bundle import fit_full_booster, verify_exported_bundle

    rows, queries = _synthetic_panel(n_queries=12, n_cands=10, seed=25)
    rows = rows.with_row_index("row").drop("pc_sids")
    fp_dir = tmp_path / "fps"
    fp_dir.mkdir()
    (fp_dir / "manifest.json").write_text(f'{{"format":"{FORMAT}","fp_dim":7168}}')
    mol_rows = np.arange(len(rows), dtype=np.int32)
    fp_idx = np.column_stack([mol_rows % 3, 10 + mol_rows % 5]).astype(np.uint16).ravel()
    np.save(fp_dir / "row_to_local.npy", mol_rows)
    np.save(fp_dir / "fp_idx.npy", fp_idx)
    np.save(fp_dir / "fp_val.npy", np.ones(len(fp_idx), dtype=np.uint8))
    np.save(fp_dir / "fp_off.npy", np.arange(0, len(fp_idx) + 1, 2, dtype=np.int64))
    fp = FpSidecar(fp_dir)

    featured = attach_consensus(rows, sidecar=fp, swap_clean=False, include_writer_mask=True)
    assert featured.filter(pl.col("in_k128") == 0)[GRAPH_COLUMNS[0]].is_nan().all()
    assert featured.filter(pl.col("in_k128") > 0)["graph_delta_writer"].abs().max() > 0
    assert featured.filter(pl.col("in_k128") > 0)["masked_graph_delta_writer"].abs().max() == 0
    reversed_graph = attach_consensus(rows.reverse(), sidecar=fp, swap_clean=False)
    np.testing.assert_array_equal(featured.select(*GRAPH_COLUMNS), reversed_graph.select(*GRAPH_COLUMNS).reverse())

    booster, spec, floors = fit_full_booster(
        featured, queries, arm="noprov", include_s1=False, include_shelf_flag=True,
        rounds=5, num_leaves=7, min_child_samples=3, lr=.1, threads=1, writer_drop_share=.5,
    )
    bundle = tmp_path / "bundle"
    export_stage2_bundle(bundle, booster, spec, floors, tag="graph-fixture")
    ranker = Stage2V5Ranker(bundle)
    with pytest.raises(ValueError, match="packed fingerprint sidecar"):
        ranker.score_frame(rows, queries)
    verified = verify_exported_bundle(bundle, booster, spec, floors, rows, queries, fp_sidecar=fp)
    assert verified["max_abs_diff"] == 0
    assert verified["max_shuffle_diff"] == 0
    assert verified["mask_writer_bitexact"]
