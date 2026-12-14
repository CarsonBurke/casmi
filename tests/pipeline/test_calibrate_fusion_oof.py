from __future__ import annotations

import ast
import importlib.util
import io
import json
import sys
import time
import tokenize
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.pipeline.crossfit import inference as cf_inf
from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/crossfit/calibrate_fusion_oof.py"
STAGE_RELEASE_PATH = REPO_ROOT / "scripts/kaggle/stage_release.py"
TEST_PATH = Path(__file__).resolve()


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_calibrator():
    return _load_module("calibrate_fusion_oof_mod", SCRIPT_PATH)


def _assert_no_comments_or_docstrings(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    tokens = list(tokenize.generate_tokens(io.StringIO(src).readline))
    comments = [tok for tok in tokens if tok.type == tokenize.COMMENT]
    assert comments == [], f"found # comments in {path}: {comments[:5]}"

    tree = ast.parse(src, filename=str(path))
    doc_nodes: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and ast.get_docstring(node, clean=False) is not None
        ):
            name = getattr(node, "name", "<module>")
            lineno = getattr(node, "lineno", 1)
            doc_nodes.append((str(name), int(lineno)))
    assert doc_nodes == [], f"found docstrings in {path}: {doc_nodes[:5]}"


def _make_synthetic_oof_parquets(
    tmp_path: Path,
    *,
    seed: int = 20261214,
    n_cands: int = 24,
) -> dict[str, Path]:
    rng = np.random.default_rng(seed)

    def _build_rows(
        prefix: str,
        strata_counts: list[tuple[str, int]],
        *,
        shared_cluster_pool: list[str] | None = None,
    ) -> pl.DataFrame:
        rows: list[dict[str, object]] = []
        row_counter = 0
        for st, count in strata_counts:
            is_fame_stratum = st in ("c2_np_highlit", "c2_other_highlit")
            is_c1_stratum = st.startswith("c1_")
            for i in range(count):
                mid = f"{prefix}_{st}_{i:04d}"
                if shared_cluster_pool is not None and i < len(shared_cluster_pool):
                    clu = shared_cluster_pool[i]
                else:
                    clu = f"clu_{prefix}_{row_counter // 2:04d}"
                row_counter += 1
                truth_pos = int(rng.integers(0, n_cands))
                keys = [f"KEY_{mid}_{j:02d}" for j in range(n_cands)]
                tkey = keys[truth_pos]

                s1 = rng.normal(0.0, 1.0, size=n_cands)
                cross = rng.normal(0.0, 1.8, size=n_cands)
                ll_gen = rng.normal(0.0, 0.8, size=n_cands)
                bilat = rng.normal(0.0, 0.8, size=n_cands)
                slate = rng.normal(0.0, 1.5, size=n_cands)
                an = rng.normal(0.0, 0.12, size=n_cands)
                prior = rng.normal(0.0, 2.5, size=n_cands)

                s1[truth_pos] += 0.9
                ll_gen[truth_pos] += 2.2
                bilat[truth_pos] += 1.4
                an[truth_pos] += 0.55

                distractor = (truth_pos + 1) % n_cands
                cross[distractor] += 2.6
                slate[distractor] += 2.4
                if is_fame_stratum:
                    prior[truth_pos] += 2.5
                else:
                    prior[distractor] += 4.5

                iso = ll_gen + bilat + slate
                c1_prob = 0.92 if is_c1_stratum else float(rng.uniform(0.0, 0.25))
                if is_c1_stratum:
                    s1[distractor] += 3.0
                    ll_gen[distractor] += 3.5

                rows.append(
                    {
                        "molecule_id": mid,
                        "truth_key": tkey,
                        "cluster": clu,
                        "stratum": st,
                        "cat_keys": keys,
                        "cat_scores": [0.0] * n_cands,
                        "cat_iso": iso.tolist(),
                        "cat_iso_ll_gen": ll_gen.tolist(),
                        "cat_iso_bilat": bilat.tolist(),
                        "cat_iso_slate": slate.tolist(),
                        "cat_iso_explained": [0.5] * n_cands,
                        "cat_s1": s1.tolist(),
                        "cat_cross": cross.tolist(),
                        "cat_prior": prior.tolist(),
                        "cat_an": an.tolist(),
                        "cat_an_tan": [0.4] * n_cands,
                        "c1_prob": c1_prob,
                        "has_iso": True,
                    }
                )
        return pl.DataFrame(rows)

    shared_clusters = [f"shared_clu_{i:03d}" for i in range(10)]
    panel_df = _build_rows(
        "panel",
        [
            ("c2_np_highlit", 24),
            ("c2_np_modlit", 24),
            ("c2_np_lowlit", 30),
            ("c2_np_not_pc", 30),
            ("c2_other_highlit", 20),
            ("c2_other_lowlit", 24),
            ("c1_np", 16),
        ],
        shared_cluster_pool=shared_clusters,
    )
    c2_df = _build_rows(
        "c2",
        [
            ("c2_np_highlit", 24),
            ("c2_np_modlit", 30),
            ("c2_np_lowlit", 36),
        ],
        shared_cluster_pool=shared_clusters,
    )
    ext_df = _build_rows(
        "ext",
        [("c2_np_not_pc", 36)],
    )

    p_panel = tmp_path / "c3_oof_panel_all.parquet"
    p_c2 = tmp_path / "c3_oof_c2_all.parquet"
    p_ext = tmp_path / "c3_oof_ext_all.parquet"
    panel_df.write_parquet(p_panel)
    c2_df.write_parquet(p_c2)
    ext_df.write_parquet(p_ext)
    return {"panel": p_panel, "c2": p_c2, "ext": p_ext}


def test_bit_exact_score_parity_with_inference() -> None:
    cal = _load_calibrator()
    rng = np.random.default_rng(42)

    configs = [
        cal.FusionWeights(
            w_bag=0.25,
            w_cross=1.1,
            w_cross_post=0.6,
            w_iso=1.0,
            w_iso_ll_gen=None,
            w_iso_bilat=None,
            w_iso_slate=None,
            w_an=6.0,
            alpha_prior=0.25,
            prior_margin_scale=0.0,
        ),
        cal.FusionWeights(
            w_bag=0.25,
            w_cross=1.2,
            w_cross_post=0.45,
            w_iso=1.0,
            w_iso_ll_gen=1.75,
            w_iso_bilat=0.85,
            w_iso_slate=0.35,
            w_an=4.5,
            alpha_prior=0.30,
            prior_margin_scale=1.75,
        ),
        cal.FusionWeights(
            w_bag=1.0,
            w_cross=0.8,
            w_cross_post=0.2,
            w_iso=2.0,
            w_iso_ll_gen=1.5,
            w_iso_bilat=None,
            w_iso_slate=0.0,
            w_an=12.0,
            alpha_prior=0.45,
            prior_margin_scale=2.5,
        ),
        cal.FusionWeights(
            w_bag=0.5,
            w_cross=1.0,
            w_cross_post=1.0,
            w_iso=1.0,
            w_iso_ll_gen=0.0,
            w_iso_bilat=0.0,
            w_iso_slate=0.0,
            w_an=0.0,
            alpha_prior=0.20,
            prior_margin_scale=0.5,
        ),
    ]

    row_specs = [
        (True, True, ["A", "B", "C", "D", "E", "F"]),
        (False, True, ["K0", "K1", "K2", "K3", "K4"]),
        (True, False, ["U0", "U1", "U2", "U3"]),
        (True, True, ["DUP", "DUP", "X", "Y", ""]),
        (True, True, ["SINGLE"]),
        (False, False, []),
    ]

    for w in configs:
        cfg = w.to_pipeline_config()
        rows_for_frame: list[dict[str, object]] = []
        expected_list: list[np.ndarray] = []

        for r_idx, (has_iso, has_an, keys) in enumerate(row_specs):
            n_c = len(keys)
            s1 = rng.normal(0.0, 2.0, size=n_c)
            cross = rng.normal(0.0, 1.5, size=n_c)
            ll = rng.normal(0.0, 1.2, size=n_c) if has_iso else np.zeros(n_c, dtype=np.float64)
            bil = rng.normal(0.0, 0.7, size=n_c) if has_iso else np.zeros(n_c, dtype=np.float64)
            sl = rng.normal(0.0, 0.5, size=n_c) if has_iso else np.zeros(n_c, dtype=np.float64)
            iso = ll + bil + sl
            an = rng.normal(0.0, 0.3, size=n_c) if has_an else np.zeros(n_c, dtype=np.float64)
            prior = rng.normal(0.0, 3.0, size=n_c)

            if n_c >= 2 and r_idx == 3:
                s1[1] = s1[0]
                cross[1] = cross[0]
                ll[1] = ll[0]
                bil[1] = bil[0]
                sl[1] = sl[0]
                iso[1] = iso[0]
                an[1] = an[0]

            eff_wx = cfg.effective_w_cross_post() if has_iso else cfg.w_cross
            base_i = s1 + eff_wx * cross
            ref_sc = cf_inf._compute_candidate_scores(
                cfg,
                base_i,
                prior,
                iso,
                an,
                has_iso_i=has_iso,
                has_an_i=has_an,
                cand_iso_ll_gen_i=ll if has_iso else None,
                cand_iso_bilat_i=bil if has_iso else None,
                cand_iso_slate_i=sl if has_iso else None,
                cand_iso_valid_i=None,
                cat_keys=keys,
            )
            single_sc = cal.score_single_row(
                w,
                s1,
                cross,
                prior,
                iso,
                an,
                has_iso=has_iso,
                has_an=has_an,
                iso_ll_gen=ll if has_iso else None,
                iso_bilat=bil if has_iso else None,
                iso_slate=sl if has_iso else None,
                cat_keys=keys,
            )
            assert np.array_equal(single_sc, ref_sc), f"single parity mismatch row={r_idx} w={w}"
            expected_list.append(ref_sc)

            rows_for_frame.append(
                {
                    "molecule_id": f"m_{r_idx}",
                    "truth_key": keys[0] if keys else "",
                    "cluster": f"c_{r_idx}",
                    "stratum": "c2_np_lowlit",
                    "cat_keys": keys,
                    "cat_s1": s1.tolist(),
                    "cat_cross": cross.tolist(),
                    "cat_iso": iso.tolist(),
                    "cat_iso_ll_gen": ll.tolist(),
                    "cat_iso_bilat": bil.tolist(),
                    "cat_iso_slate": sl.tolist(),
                    "cat_an": an.tolist(),
                    "cat_prior": prior.tolist(),
                    "c1_prob": 0.1,
                    "has_iso": has_iso,
                }
            )

        ds = cal.pack_oof_frames([("panel", pl.DataFrame(rows_for_frame))])
        mat_sc = cal.score_dataset(ds, w)
        for r_idx, ref_sc in enumerate(expected_list):
            k_i = len(ref_sc)
            assert np.array_equal(mat_sc[r_idx, :k_i], ref_sc), f"matrix parity mismatch row={r_idx} w={w}"

        sub_idx = np.array([3, 0, 1, 5], dtype=np.int64)
        sub_sc = cal.score_dataset(ds, w, row_idx=sub_idx)
        for loc_i, orig_i in enumerate(sub_idx.tolist()):
            ref_sc = expected_list[orig_i]
            assert np.array_equal(sub_sc[loc_i, : len(ref_sc)], ref_sc)


def test_legacy_parquet_fallback_and_tiebreak_ranking() -> None:
    cal = _load_calibrator()
    keys_26 = [f"K{i:02d}" for i in range(26)]
    df = pl.DataFrame(
        [
            {
                "molecule_id": "m_tie",
                "truth_key": "K02",
                "cluster": "c0",
                "stratum": "n_lo",
                "cat_keys": ["K00", "K01", "K02", "K03"],
                "cat_s1": [1.0, 2.0, 1.0, 0.5],
                "cat_cross": [0.0, 0.0, 0.0, 0.0],
                "cat_iso": [0.0, 0.0, 0.0, 0.0],
                "cat_an": [0.0, 0.0, 0.0, 0.0],
                "cat_prior": [0.0, 0.0, 0.0, 0.0],
                "c1_prob": 0.0,
                "has_iso": False,
            },
            {
                "molecule_id": "m_legacy",
                "truth_key": "K01",
                "cluster": "c1",
                "stratum": "n_npc",
                "cat_keys": ["K00", "K01", "K02"],
                "cat_s1": [1.0, 0.5, 0.0],
                "cat_cross": [0.0, 0.0, 0.0],
                "cat_iso": [0.0, 3.0, 0.1],
                "cat_iso_ll_gen": [0.0, 0.0, 0.0],
                "cat_iso_bilat": [0.0, 0.0, 0.0],
                "cat_iso_slate": [0.0, 0.0, 0.0],
                "cat_an": [0.0, 0.0, 0.0],
                "cat_prior": [0.0, 0.0, 0.0],
                "c1_prob": 0.0,
                "has_iso": True,
            },
            {
                "molecule_id": "m_rank25",
                "truth_key": "K25",
                "cluster": "c2",
                "stratum": "n_hi",
                "cat_keys": keys_26,
                "cat_s1": [float(26 - i) for i in range(26)],
                "cat_cross": [0.0] * 26,
                "cat_iso": [0.0] * 26,
                "cat_an": [0.0] * 26,
                "cat_prior": [0.0] * 26,
                "c1_prob": 0.0,
                "has_iso": False,
            },
        ]
    )
    ds = cal.pack_oof_frames([("panel", df)])
    assert ds.has_iso_comp[1] is np.bool_(False)

    w = cal.FusionWeights(
        w_bag=1.0,
        w_cross=0.0,
        w_cross_post=0.0,
        w_iso=2.0,
        w_iso_ll_gen=5.0,
        w_iso_bilat=5.0,
        w_iso_slate=5.0,
        w_an=0.0,
        alpha_prior=0.0,
        prior_margin_scale=0.0,
    )
    sc = cal.score_dataset(ds, w)
    assert np.allclose(sc[1, :3], np.array([1.0, 6.5, 0.2]))

    ranks, rr, top1, hit25 = cal.compute_rank_metrics(ds, sc)
    assert int(ranks[0]) == 2
    assert rr[0] == pytest.approx(1.0 / 3.0)
    assert top1[0] == 0.0
    assert hit25[0] == 1.0

    assert int(ranks[1]) == 0
    assert rr[1] == pytest.approx(1.0)
    assert top1[1] == 1.0
    assert hit25[1] == 1.0

    assert int(ranks[2]) == 25
    assert rr[2] == 0.0
    assert top1[2] == 0.0
    assert hit25[2] == 0.0


def test_strict_cluster_grouped_cv_zero_overlap(tmp_path: Path) -> None:
    cal = _load_calibrator()
    paths = _make_synthetic_oof_parquets(tmp_path, seed=101, n_cands=12)
    ds = cal.load_oof_dataset(
        panel_paths=[paths["panel"]],
        c2_paths=[paths["c2"]],
        ext_paths=[paths["ext"]],
    )
    folds_a = cal.assign_cluster_folds(ds.clusters, n_folds=5)
    folds_b = cal.assign_cluster_folds(ds.clusters, n_folds=5)
    assert np.array_equal(folds_a, folds_b)
    cal.verify_zero_cluster_overlap(ds.clusters, folds_a)

    by_fold: list[set[str]] = [set() for _ in range(5)]
    for clu, f in zip(ds.clusters, folds_a.tolist(), strict=True):
        assert 0 <= f < 5
        by_fold[f].add(clu)
    for f1 in range(5):
        assert len(by_fold[f1]) > 0
        for f2 in range(f1 + 1, 5):
            assert by_fold[f1].isdisjoint(by_fold[f2])

    bad_folds = folds_a.copy()
    shared_idx = [i for i, c in enumerate(ds.clusters) if c == "shared_clu_000"]
    assert len(shared_idx) >= 2
    bad_folds[shared_idx[1]] = (int(bad_folds[shared_idx[0]]) + 1) % 5
    with pytest.raises(ValueError, match="split across folds"):
        cal.verify_zero_cluster_overlap(ds.clusters, bad_folds)


def test_optimizer_improves_oof_rr_and_respects_bounds(tmp_path: Path) -> None:
    cal = _load_calibrator()
    paths = _make_synthetic_oof_parquets(tmp_path, seed=2026, n_cands=24)
    ds = cal.load_oof_dataset(
        panel_paths=[paths["panel"]],
        c2_paths=[paths["c2"]],
        ext_paths=[paths["ext"]],
    )
    bad_start = cal.FusionWeights(
        w_bag=0.25,
        w_cross=2.0,
        w_cross_post=2.0,
        w_iso=1.0,
        w_iso_ll_gen=0.1,
        w_iso_bilat=0.1,
        w_iso_slate=2.5,
        w_an=0.1,
        alpha_prior=0.45,
        prior_margin_scale=0.0,
    )
    t0 = time.perf_counter()
    report = cal.run_cluster_cv(
        ds,
        bad_start,
        n_folds=5,
        c1_max=0.5,
        fix_w_bag=True,
        alpha_prior_max=0.50,
        optimize=True,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"CV optimization too slow: {elapsed:.2f}s"

    metrics = report["metrics"]
    base_c2_comp = float(metrics["baseline"]["c2_only"]["composite_obj"])
    oof_c2_comp = float(metrics["oof_cv"]["c2_only"]["composite_obj"])
    assert oof_c2_comp > base_c2_comp + 0.15, f"expected strong OOF gain: base={base_c2_comp:.4f} oof={oof_c2_comp:.4f}"

    for bench in ("panel", "c2", "ext"):
        b_rr = float(metrics["baseline"]["c2_only"]["benches"][bench]["rr"])
        o_rr = float(metrics["oof_cv"]["c2_only"]["benches"][bench]["rr"])
        assert o_rr > b_rr + 0.10, f"bench {bench} did not improve OOF: {b_rr:.4f} -> {o_rr:.4f}"

    for st in ("n_lo", "n_npc", "o_lo"):
        b_rr = float(metrics["baseline"]["c2_only"]["panel_strata"][st]["rr"])
        o_rr = float(metrics["oof_cv"]["c2_only"]["panel_strata"][st]["rr"])
        assert o_rr > b_rr + 0.10, f"stratum {st} did not improve OOF: {b_rr:.4f} -> {o_rr:.4f}"

    all_w_dicts = [report["recommended_weights"], report["full_fit_weights"], report["fold_median_weights"]] + [
        fr["weights"] for fr in report["fold_reports"] if "weights" in fr
    ]
    for wd in all_w_dicts:
        assert float(wd["w_bag"]) == pytest.approx(0.25)
        for k in (
            "w_bag",
            "w_cross",
            "w_cross_post",
            "w_iso",
            "w_iso_ll_gen",
            "w_iso_bilat",
            "w_iso_slate",
            "w_an",
            "alpha_prior",
            "prior_margin_scale",
        ):
            if wd[k] is not None:
                assert float(wd[k]) >= 0.0, f"negative weight {k}={wd[k]}"
        assert 0.0 <= float(wd["alpha_prior"]) <= 0.50

    rec = report["recommended_weights"]
    assert float(rec["w_iso_ll_gen"]) > float(rec["w_iso_slate"])
    assert float(rec["w_an"]) > 0.5

    out_json = tmp_path / "fusion_cal.json"
    rc = cal.main(
        [
            "--panel",
            str(paths["panel"]),
            "--c2",
            str(paths["c2"]),
            "--ext",
            str(paths["ext"]),
            "--w-bag",
            "0.25",
            "--w-cross-post",
            "2.0",
            "--w-iso-ll-gen",
            "0.1",
            "--w-iso-bilat",
            "0.1",
            "--w-iso-slate",
            "2.5",
            "--w-an",
            "0.1",
            "--alpha-prior",
            "0.45",
            "--c1-max",
            "0.5",
            "--optimize",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    flags = saved["stage_release_flags"]
    expected_flags = {
        "--w-bag",
        "--w-cross-post",
        "--w-iso-ll-gen",
        "--w-iso-bilat",
        "--w-iso-slate",
        "--w-an",
        "--alpha-prior",
        "--prior-margin-scale",
    }
    assert expected_flags.issubset(set(flags))
    ov = saved["pipeline_config_overrides"]
    cfg_check = PipelineConfig(stage1_kind="bag", use_isophys=True, use_analog=True, **ov)
    assert cfg_check.w_bag == pytest.approx(0.25)
    assert 0.0 <= cfg_check.alpha_prior <= 0.50


def test_cli_modes_pipeline_config_and_legacy_optimize(tmp_path: Path) -> None:
    cal = _load_calibrator()
    paths = _make_synthetic_oof_parquets(tmp_path, seed=99, n_cands=16)

    cfg = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_analog=True,
        w_bag=0.25,
        w_cross=1.0,
        w_cross_post=0.8,
        w_iso=1.0,
        w_iso_ll_gen=1.2,
        w_iso_bilat=0.9,
        w_iso_slate=0.4,
        w_an=5.0,
        alpha_prior=0.2,
        prior_margin_scale=1.5,
    )
    cfg_path = tmp_path / "pipeline_config.json"
    cfg.save(cfg_path)

    eval_json = tmp_path / "eval_only.json"
    rc = cal.main(
        [
            "--panel",
            str(paths["panel"]),
            "--pipeline-config",
            str(cfg_path),
            "--out-json",
            str(eval_json),
        ]
    )
    assert rc == 0
    eval_rep = json.loads(eval_json.read_text(encoding="utf-8"))
    assert "oof_cv" not in eval_rep["metrics"]
    assert eval_rep["baseline_weights"]["w_iso_ll_gen"] == pytest.approx(1.2)
    assert eval_rep["baseline_weights"]["prior_margin_scale"] == pytest.approx(1.5)

    legacy_df = pl.read_parquet(paths["c2"]).drop(
        ["cat_iso_ll_gen", "cat_iso_bilat", "cat_iso_slate", "cat_iso_explained", "cat_an_tan"]
    )
    legacy_path = tmp_path / "c3_oof_c2_legacy.parquet"
    legacy_df.write_parquet(legacy_path)

    med_json = tmp_path / "legacy_med.json"
    rc_leg = cal.main(
        [
            "--c2",
            str(legacy_path),
            "--w-bag",
            "0.25",
            "--w-iso",
            "0.2",
            "--w-an",
            "0.1",
            "--alpha-prior",
            "0.45",
            "--optimize",
            "--recommend",
            "median",
            "--out-json",
            str(med_json),
        ]
    )
    assert rc_leg == 0
    leg_rep = json.loads(med_json.read_text(encoding="utf-8"))
    assert leg_rep["has_iso_components"] is False
    assert leg_rep["recommend"] == "median"
    assert leg_rep["recommended_weights"] == leg_rep["fold_median_weights"]
    assert float(leg_rep["recommended_weights"]["alpha_prior"]) <= 0.50


def test_zero_comments_and_zero_docstrings() -> None:
    _assert_no_comments_or_docstrings(SCRIPT_PATH)
    _assert_no_comments_or_docstrings(TEST_PATH)
