from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.core.chem import metric_key
from casmi.pipeline.crossfit import folds, lgb_baseline, rankeval
from casmi.pipeline.crossfit.setrank import FactorizedTabMSetRanker, FeaturePreprocessor, SetRankConfig
from casmi.pipeline.crossfit.setrank_serve import (
    load_fps,
    load_peaks,
    load_query_bits,
    load_schema,
    load_setrank_fold,
    rank_top_k_predictions,
    score_panel_ensemble,
    score_panel_oof,
    score_panel_with_model,
    write_offline_keys,
    write_serve_csv,
)

_VALID_SMILES = (
    "CCO",
    "CCC",
    "CCCC",
    "CCCCC",
    "CCCCCC",
    "CCCO",
    "CCCCO",
    "CCCCCO",
    "c1ccccc1",
    "Cc1ccccc1",
    "CCc1ccccc1",
    "c1ccc(O)cc1",
    "c1ccc(N)cc1",
    "c1ccc(F)cc1",
    "c1ccc(Cl)cc1",
    "CC(=O)O",
    "CCC(=O)O",
    "CCCC(=O)O",
    "CC(=O)C",
    "CCC(=O)C",
    "CC(C)O",
    "CC(C)C",
    "C1CCCCC1",
    "C1CCCC1",
    "C1CCC1",
    "c1ccncc1",
    "c1ccoc1",
    "c1ccsc1",
    "COc1ccccc1",
    "CCOC",
)


def _load_script(mod_name: str, rel_path: str):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = Path(__file__).resolve().parents[2] / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_fps(rng: np.random.Generator, n_rows: int, n_bytes: int = 32) -> tuple[np.ndarray, np.ndarray]:
    u8 = rng.integers(1, 255, size=(n_rows, n_bytes), dtype=np.uint8)
    lut = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.int16)
    pop = lut[u8].sum(axis=1, dtype=np.int16)
    assert int((pop > 0).sum()) == n_rows
    return u8, pop


def _write_synthetic_panel(
    out_dir: Path,
    *,
    bag_ids: list[int],
    mol_ids: list[int],
    seed: int = 101,
    n_peaks: int = 6,
    with_ref_peaks: bool = True,
    unsorted: bool = False,
) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for bi, (bag_id, mol_id) in enumerate(zip(bag_ids, mol_ids, strict=True)):
        n_unique = 10 + (bi % 4)
        smi_idxs = rng.choice(len(_VALID_SMILES), size=n_unique, replace=False).tolist()
        cand_smiles = [_VALID_SMILES[idx] for idx in smi_idxs]
        cand_smiles.append(cand_smiles[0])
        n_cands = len(cand_smiles)
        t_pos = bi % n_unique
        true_key = metric_key(cand_smiles[t_pos])
        assert true_key is not None
        for ci, smi in enumerate(cand_smiles):
            mk = metric_key(smi)
            assert mk is not None
            is_t = mk == true_key
            bonus = 2.0 if is_t else 0.0
            rows.append(
                {
                    "bag": int(bag_id),
                    "mol_id": int(mol_id),
                    "formula": f"F{ci % 3}",
                    "smiles": smi,
                    "metric_key": mk,
                    "is_true": bool(is_t),
                    "log_p_ppm": float(rng.normal(0.0, 0.5)),
                    "ll_fwd_sum": float(rng.normal(0.0, 1.0) + bonus),
                    "fwd_ll_obs": float(rng.normal(0.0, 1.0) + 0.5 * bonus),
                    "s_c1": float(rng.normal(0.0, 1.0) + 0.7 * bonus),
                    "log_p_iso": float(rng.normal(0.0, 0.5)),
                    "in_coconut": float(1.0 if (ci % 2 == 0) else 0.0),
                    "is_c3": float(1.0 if (ci % 4 == 0) else 0.0),
                    "in_brics": float(1.0 if (ci % 3 == 0) else 0.0),
                    "log1p_pc_literature": float(max(0.0, rng.normal(1.5, 0.8) + 0.5 * bonus)),
                    "log1p_patents": float(max(0.0, rng.normal(0.8, 0.6))),
                    "np_likeness": float(rng.normal(0.0, 1.0)),
                    "log1p_n_cands": float(np.log1p(n_cands)),
                    "log1p_n_formulas": float(np.log1p(min(3, n_cands))),
                    "log1p_formula_isomers": float(np.log1p(max(1, n_cands // 3))),
                    "formula_share": float(1.0 / min(3, n_cands)),
                }
            )

    df = pl.DataFrame(rows)
    if unsorted:
        perm = rng.permutation(df.height)
        df = df[perm.tolist()]

    out_dir.mkdir(parents=True, exist_ok=True)
    panel_path = out_dir / "panel.parquet"
    df.write_parquet(panel_path)

    n_rows = df.height
    fp_u8, fp_pop = _make_fps(rng, n_rows)
    np.save(out_dir / "fp_u8.npy", fp_u8)
    np.save(out_dir / "fp_pop.npy", fp_pop)

    peak_cand = rng.normal(0.0, 1.5, size=(n_rows, n_peaks, 4)).astype(np.float16)
    peak_cand[..., 1] = rng.random((n_rows, n_peaks)).astype(np.float16)
    peak_cand[..., 3] = (rng.random((n_rows, n_peaks)) > 0.4).astype(np.float16)
    peak_cand_valid = rng.random(n_rows) > 0.1
    uniq_bags = np.array(sorted(set(bag_ids)), dtype=np.int64)
    peak_bag_feat = rng.normal(0.0, 1.0, size=(len(uniq_bags), n_peaks, 12)).astype(np.float16)
    peak_bag_feat[..., -2] = rng.random((len(uniq_bags), n_peaks)).astype(np.float16)
    peak_bag_feat[..., -1] = np.float16(1.0)
    peak_bag_feat[:, -1:, -1] = np.float16(0.0)

    np.save(out_dir / "peak_cand.npy", peak_cand)
    np.save(out_dir / "peak_cand_valid.npy", peak_cand_valid)
    np.save(out_dir / "peak_bag_ids.npy", uniq_bags)
    np.save(out_dir / "peak_bag_feat.npy", peak_bag_feat)
    if with_ref_peaks:
        ref_peak_cand = rng.random((n_rows, n_peaks, 4)).astype(np.float16)
        np.save(out_dir / "ref_peak_cand.npy", ref_peak_cand)

    schema_dict = {
        "spectral_cols": ["ll_fwd_sum", "fwd_ll_obs", "s_c1", "log_p_iso"],
        "prior_cols": [
            "in_coconut",
            "is_c3",
            "in_brics",
            "log1p_pc_literature",
            "log1p_patents",
            "np_likeness",
        ],
        "shape_cols": ["log1p_n_cands", "log1p_n_formulas", "log1p_formula_isomers", "formula_share"],
        "np_clear_cols": ["in_coconut", "log1p_pc_literature", "log1p_patents"],
        "monotone_prior_cols": ["in_coconut", "log1p_pc_literature", "log1p_patents"],
        "core_engine_cols": ["ll_fwd_sum", "s_c1", "log_p_iso"],
        "ppm_col": "log_p_ppm",
        "lit_col": "log1p_pc_literature",
        "np_flag_cols": ["in_coconut"],
    }
    schema_path = out_dir / "panel_schema.json"
    schema_path.write_text(json.dumps(schema_dict, indent=2) + "\n", encoding="utf-8")
    return panel_path, schema_path


def test_serve_setrank_v6_oof_ensemble_and_rr_parity(tmp_path: Path, monkeypatch, capsys) -> None:
    train_mod = _load_script("_train_setrank_mod", "scripts/crossfit/train_setrank.py")
    serve_mod = _load_script("_serve_setrank_mod", "scripts/crossfit/serve_setrank.py")

    n_bags = 12
    bag_ids = [100 + i for i in range(n_bags)]
    mol_ids = list(range(n_bags))
    folds_df = pl.DataFrame(
        {
            "mol_id": pl.Series(mol_ids, dtype=pl.Int64),
            "fold": pl.Series([i % 2 for i in range(n_bags)], dtype=pl.Int64),
            "buffer": pl.Series([0] * n_bags, dtype=pl.UInt8),
        }
    )
    monkeypatch.setattr(folds, "load", lambda: folds_df)

    panel_dir = tmp_path / "panel"
    panel_path, schema_path = _write_synthetic_panel(
        panel_dir,
        bag_ids=bag_ids,
        mol_ids=mol_ids,
        seed=303,
        n_peaks=6,
        with_ref_peaks=True,
    )
    run_dir = tmp_path / "run_v6"
    rc = train_mod.main(
        [
            "--panel",
            str(panel_path),
            "--schema",
            str(schema_path),
            "--out-dir",
            str(run_dir),
            "--device",
            "cpu",
            "--no-compile",
            "--use-peaks",
            "--use-bayesian-fusion",
            "--use-substructure-consensus",
            "--use-prior-set-context",
            "--residual-prior",
            "--epochs",
            "2",
            "--patience",
            "0",
            "--batch-size",
            "6",
            "--d-model",
            "16",
            "--d-prior",
            "16",
            "--d-peak",
            "8",
            "--n-peak-heads",
            "2",
            "--k-ens",
            "2",
            "--top-k",
            "8",
            "--seed",
            "307",
        ]
    )
    assert rc == 0
    assert (run_dir / "fold0.pt").is_file()
    assert (run_dir / "fold1.pt").is_file()
    assert (run_dir / "oof.parquet").is_file()
    assert (run_dir / "zp.parquet").is_file()

    work_df, oof_scores, zp_scores = score_panel_oof(
        run_dir,
        panel_path,
        schema_path,
        device="cpu",
        batch_size=64,
    )
    assert work_df.height == len(oof_scores) == len(zp_scores)
    assert np.isfinite(oof_scores).all()
    assert np.isfinite(zp_scores).all()

    train_oof_bags = pl.read_parquet(run_dir / "oof.parquet").sort("bag")
    train_zp_bags = pl.read_parquet(run_dir / "zp.parquet").sort("bag")
    serve_oof_bags = rankeval.reduce_candidates(
        work_df.select("bag", "metric_key", "formula", "is_true").with_columns(pl.Series("_score", oof_scores)),
        score_col="_score",
    ).sort("bag")
    serve_zp_bags = rankeval.reduce_candidates(
        work_df.select("bag", "metric_key", "formula", "is_true").with_columns(pl.Series("_score", zp_scores)),
        score_col="_score",
    ).sort("bag")

    assert serve_oof_bags["bag"].to_list() == train_oof_bags["bag"].to_list()
    assert np.allclose(serve_oof_bags["rr"].to_numpy(), train_oof_bags["rr"].to_numpy(), atol=1e-12)
    assert np.allclose(serve_oof_bags["top1"].to_numpy(), train_oof_bags["top1"].to_numpy(), atol=1e-12)
    assert np.allclose(serve_oof_bags["recall_at_25"].to_numpy(), train_oof_bags["recall_at_25"].to_numpy(), atol=1e-12)
    assert np.allclose(serve_zp_bags["rr"].to_numpy(), train_zp_bags["rr"].to_numpy(), atol=1e-12)

    capsys.readouterr()
    for mode in ("oof", "ensemble"):
        out_csv = tmp_path / f"serve_{mode}.csv"
        out_keys = tmp_path / f"offline_{mode}.json"
        rc_serve = serve_mod.main(
            [
                "--run-dir",
                str(run_dir),
                "--panel",
                str(panel_path),
                "--schema",
                str(schema_path),
                "--out-csv",
                str(out_csv),
                "--out-offline-keys",
                str(out_keys),
                "--mode",
                mode,
                "--id-col",
                "bag",
                "--device",
                "cpu",
                "--batch-size",
                "64",
                "--verify",
            ]
        )
        assert rc_serve == 0
        captured = capsys.readouterr().out
        cli_parity = json.loads(captured)
        assert cli_parity["pass"] is True

        offline = json.loads(out_keys.read_text(encoding="utf-8"))
        parity = rankeval.verify_serve_parity(offline, out_csv, max_rank=25)
        assert parity["pass"] is True
        assert parity["n_queries"] == n_bags
        assert parity["missing_ids"] == 0
        assert parity["extra_ids"] == 0
        assert parity["duplicate_id_rows"] == 0
        assert parity["duplicate_key_rows"] == 0
        assert parity["invalid_smiles_rows"] == 0
        assert parity["top1_match_rate"] == 1.0
        assert parity["top25_exact_rate"] == 1.0
        assert parity["fallback_rate"] == 0.0

    _, schema = load_schema(schema_path)
    ens_df, ens_oof, ens_zp = score_panel_ensemble(run_dir, panel_path, schema_path, device="cpu", batch_size=64)
    ubags = ens_df["bag"].unique(maintain_order=True).to_numpy()
    fp_u8, fp_pop = load_fps(panel_path, None, ens_df.height, True)
    peaks = load_peaks(panel_path, None, ens_df.height, ubags, True)
    f0 = load_setrank_fold(run_dir / "fold0.pt", torch.device("cpu"))
    f1 = load_setrank_fold(run_dir / "fold1.pt", torch.device("cpu"))
    o0, z0, n0 = score_panel_with_model(
        f0.model, ens_df, schema, f0.spec_cols, f0.prior_cols, f0.core_engine_cols, f0.cat_categories, "cpu",
        fp_u8=fp_u8, fp_pop=fp_pop, peaks=peaks, batch_size=64,
    )
    o1, z1, n1 = score_panel_with_model(
        f1.model, ens_df, schema, f1.spec_cols, f1.prior_cols, f1.core_engine_cols, f1.cat_categories, "cpu",
        fp_u8=fp_u8, fp_pop=fp_pop, peaks=peaks, batch_size=64,
    )
    assert n0.shape == (n_bags,) and n1.shape == (n_bags,)
    assert np.isfinite(n0).all() and np.isfinite(n1).all()
    assert np.allclose(ens_oof, 0.5 * (o0 + o1), atol=1e-6)
    assert np.allclose(ens_zp, 0.5 * (z0 + z1), atol=1e-6)

    unlabeled_dir = tmp_path / "unlabeled_panel"
    unlabeled_dir.mkdir(parents=True, exist_ok=True)
    unlabeled_path = unlabeled_dir / "panel.parquet"
    pl.read_parquet(panel_path).drop("is_true").write_parquet(unlabeled_path)
    un_df, un_oof, un_zp = score_panel_ensemble(
        run_dir, unlabeled_path, schema_path, device="cpu", fp_dir=panel_dir, batch_size=64
    )
    assert un_df.height == ens_df.height
    assert np.allclose(un_oof, ens_oof, atol=1e-6)
    assert np.allclose(un_zp, ens_zp, atol=1e-6)

    sub_df, sub_oof, sub_zp = score_panel_oof(
        run_dir, panel_path, schema_path, device="cpu", batch_size=64, folds_subset=[0]
    )
    assert sub_df["bag"].n_unique() == 6
    assert np.isfinite(sub_oof).all() and np.isfinite(sub_zp).all()


def test_v5_legacy_ckpt_and_unsorted_row_alignment(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panel_v5"
    panel_path, schema_path = _write_synthetic_panel(
        panel_dir,
        bag_ids=[10, 20, 30, 40],
        mol_ids=[0, 1, 2, 3],
        seed=505,
        with_ref_peaks=False,
        unsorted=False,
    )
    _, schema = load_schema(schema_path)
    df_sorted = pl.read_parquet(panel_path)
    _, feature_names, group_map = lgb_baseline.build_features(df_sorted.head(0), schema)
    spec_cols = [c for c in feature_names if group_map[c] == "spectral" and not c.endswith(("_fgap", "_fmax_gap"))]
    prior_cols = [c for c in feature_names if group_map[c] in ("prior", "shape")]
    core_engine_cols = ["ll_fwd_sum", "s_c1", "log_p_iso"]

    mat = lgb_baseline.build_features(df_sorted, schema)[0].to_numpy()
    spec_idx = [feature_names.index(c) for c in spec_cols]
    prior_idx = [feature_names.index(c) for c in prior_cols]
    spec_prep = FeaturePreprocessor(n_bins=12).fit(mat[:, spec_idx])
    prior_prep = FeaturePreprocessor(n_bins=12).fit(mat[:, prior_idx])

    cfg_v5 = SetRankConfig(
        d_model=16,
        d_prior=16,
        n_bins=12,
        k_ens=2,
        top_k=8,
        use_tanimoto=False,
        use_substructure_consensus=False,
        use_prior_set_context=False,
        use_bayesian_fusion=False,
        spec_asinh_clip=6.0,
        use_peaks=False,
    )
    torch.manual_seed(99)
    model = FactorizedTabMSetRanker(
        n_spec=len(spec_cols),
        n_prior=len(prior_cols),
        n_engines=len(core_engine_cols),
        cfg=cfg_v5,
        spec_preprocessor=spec_prep,
        prior_preprocessor=prior_prep,
    )
    cfg_dict = asdict(cfg_v5)
    for v6_key in ("use_substructure_consensus", "use_prior_set_context", "use_bayesian_fusion", "spec_asinh_clip"):
        cfg_dict.pop(v6_key)

    ckpt_path = tmp_path / "fold0.pt"
    torch.save(
        {
            "fold": 0,
            "temperature": 1.25,
            "cfg": cfg_dict,
            "spec_cols": spec_cols,
            "prior_cols": prior_cols,
            "core_engine_cols": core_engine_cols,
            "monotone_prior_idx": [],
            "spec_preprocessor": spec_prep.state_dict(),
            "prior_preprocessor": prior_prep.state_dict(),
            "cat_categories": {},
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    loaded = load_setrank_fold(ckpt_path, torch.device("cpu"))
    assert loaded.fold == 0
    assert loaded.temperature == 1.25
    assert loaded.cfg.use_bayesian_fusion is False
    assert loaded.cfg.use_substructure_consensus is False
    assert loaded.cfg.use_prior_set_context is False
    assert loaded.cfg.spec_asinh_clip == 6.0
    assert loaded.cfg.use_peaks is False
    assert not loaded.model.training

    oof_sorted, zp_sorted, nl_sorted = score_panel_with_model(
        loaded.model,
        df_sorted,
        schema,
        loaded.spec_cols,
        loaded.prior_cols,
        loaded.core_engine_cols,
        loaded.cat_categories,
        "cpu",
        batch_size=2,
    )
    rng = np.random.default_rng(777)
    perm = rng.permutation(df_sorted.height)
    df_shuf = df_sorted[perm.tolist()]
    oof_shuf, zp_shuf, nl_shuf = score_panel_with_model(
        loaded.model,
        df_shuf,
        schema,
        loaded.spec_cols,
        loaded.prior_cols,
        loaded.core_engine_cols,
        loaded.cat_categories,
        "cpu",
        batch_size=2,
    )
    assert np.allclose(oof_shuf, oof_sorted[perm], atol=1e-6)
    assert np.allclose(zp_shuf, zp_sorted[perm], atol=1e-6)
    assert np.allclose(nl_shuf, nl_sorted, atol=1e-6)


def test_rank_top_k_predictions_dedup_tiebreak_invalid_and_fallback(tmp_path: Path) -> None:
    k_cco = metric_key("CCO")
    k_ccc = metric_key("CCC")
    k_ben = metric_key("c1ccccc1")
    assert k_cco is not None and k_ccc is not None and k_ben is not None

    rows: list[dict] = [
        {"bag": "q_small", "smiles": "NOT_A_SMILES", "metric_key": "BAD_KEY", "score": 100.0},
        {"bag": "q_small", "smiles": "CC;O", "metric_key": "SEMI_KEY", "score": 90.0},
        {"bag": "q_small", "smiles": "OCC", "metric_key": k_cco, "score": 5.0},
        {"bag": "q_small", "smiles": "CCO", "metric_key": k_cco, "score": 1.0},
        {"bag": "q_small", "smiles": "c1ccccc1", "metric_key": k_ben, "score": 3.0},
        {"bag": "q_small", "smiles": "CCC", "metric_key": k_ccc, "score": 3.0},
        {"bag": "q_small", "smiles": "CCCC", "metric_key": metric_key("CCCC"), "score": float("nan")},
    ]
    for idx, smi in enumerate(_VALID_SMILES[:26]):
        rows.append(
            {
                "bag": "q_full",
                "smiles": smi,
                "metric_key": metric_key(smi),
                "score": float(50 - idx),
            }
        )

    df = pl.DataFrame(rows)
    scores = df["score"].to_numpy()
    top_smiles, top_keys = rank_top_k_predictions(df, scores, max_rank=25)

    assert len(top_smiles["q_small"]) == 25
    assert len(top_keys["q_small"]) == 25
    assert len(set(top_keys["q_small"])) == 25
    assert top_smiles["q_small"][0] == "OCC"
    assert top_keys["q_small"][0] == k_cco
    expected_tie_order = sorted([(k_ben, "c1ccccc1"), (k_ccc, "CCC")], key=lambda x: x[0])
    assert top_keys["q_small"][1] == expected_tie_order[0][0]
    assert top_keys["q_small"][2] == expected_tie_order[1][0]

    assert len(top_smiles["q_full"]) == 25
    assert top_smiles["q_full"] == list(_VALID_SMILES[:25])

    out_csv = tmp_path / "served.csv"
    out_json = tmp_path / "offline.json"
    write_serve_csv(top_smiles, out_csv, max_rank=25)
    write_offline_keys(top_keys, out_json)
    offline = json.loads(out_json.read_text(encoding="utf-8"))
    parity = rankeval.verify_serve_parity(offline, out_csv, max_rank=25)
    assert parity["pass"] is True
    assert parity["top1_match_rate"] == 1.0
    assert parity["top25_exact_rate"] == 1.0
    assert parity["duplicate_id_rows"] == 0
    assert parity["duplicate_key_rows"] == 0
    assert parity["invalid_smiles_rows"] == 0


def test_serve_setrank_v7_query_bits_parity_and_fail_closed(tmp_path: Path, monkeypatch, capsys) -> None:
    train_mod = _load_script("_train_setrank_mod", "scripts/crossfit/train_setrank.py")
    serve_mod = _load_script("_serve_setrank_mod", "scripts/crossfit/serve_setrank.py")

    n_bags = 12
    bag_ids = [400 + i for i in range(n_bags)]
    mol_ids = list(range(n_bags))
    folds_df = pl.DataFrame(
        {
            "mol_id": pl.Series(mol_ids, dtype=pl.Int64),
            "fold": pl.Series([i % 2 for i in range(n_bags)], dtype=pl.Int64),
            "buffer": pl.Series([0] * n_bags, dtype=pl.UInt8),
        }
    )
    monkeypatch.setattr(folds, "load", lambda: folds_df)

    panel_dir = tmp_path / "panel_v7"
    panel_path, schema_path = _write_synthetic_panel(
        panel_dir,
        bag_ids=bag_ids,
        mol_ids=mol_ids,
        seed=601,
        n_peaks=6,
        with_ref_peaks=True,
    )
    df = pl.read_parquet(panel_path)
    rng = np.random.default_rng(602)
    fp_u8, fp_pop = _make_fps(rng, df.height, n_bytes=256)
    np.save(panel_dir / "fp_u8.npy", fp_u8)
    np.save(panel_dir / "fp_pop.npy", fp_pop)

    uniq_bags = np.array(sorted(set(bag_ids)), dtype=np.int64)
    qzr = rng.normal(0.0, 1.5, size=(len(uniq_bags), 2048)).astype(np.float32)
    qzv = np.ones(len(uniq_bags), dtype=np.bool_)
    qzv[0] = False
    np.save(panel_dir / "query_z_rank.npy", qzr)
    np.save(panel_dir / "query_z_rank_bag_ids.npy", uniq_bags)
    np.save(panel_dir / "query_z_rank_valid.npy", qzv)

    alt_panel_path = panel_dir / "eval_1012_zeroshot.parquet"
    df.write_parquet(alt_panel_path)
    with pytest.raises(FileNotFoundError):
        load_query_bits(alt_panel_path, None, uniq_bags, True)
    assert load_query_bits(alt_panel_path, None, uniq_bags, True, required=False) is None
    assert load_query_bits(panel_path, None, uniq_bags, False) is None

    run_dir = tmp_path / "run_v7"
    rc = train_mod.main(
        [
            "--panel",
            str(panel_path),
            "--schema",
            str(schema_path),
            "--out-dir",
            str(run_dir),
            "--device",
            "cpu",
            "--no-compile",
            "--use-peaks",
            "--use-query-bits",
            "--d-qbit",
            "12",
            "--use-bayesian-fusion",
            "--use-substructure-consensus",
            "--use-prior-set-context",
            "--residual-prior",
            "--epochs",
            "2",
            "--patience",
            "0",
            "--batch-size",
            "6",
            "--d-model",
            "16",
            "--d-prior",
            "16",
            "--d-peak",
            "8",
            "--n-peak-heads",
            "2",
            "--k-ens",
            "2",
            "--top-k",
            "8",
            "--seed",
            "607",
        ]
    )
    assert rc == 0

    f0_loaded = load_setrank_fold(run_dir / "fold0.pt", torch.device("cpu"))
    assert f0_loaded.cfg.use_query_bits is True
    assert f0_loaded.cfg.d_qbit == 12

    ckpt_stripped = torch.load(run_dir / "fold0.pt", map_location="cpu", weights_only=False)
    for key in ("use_query_bits", "d_qbit", "spec_att_lo", "spec_att_hi", "spec_noise_std"):
        ckpt_stripped["cfg"].pop(key, None)
    stripped_path = tmp_path / "fold0_stripped.pt"
    torch.save(ckpt_stripped, stripped_path)
    loaded_stripped = load_setrank_fold(stripped_path, torch.device("cpu"))
    assert loaded_stripped.cfg.use_query_bits is True
    assert loaded_stripped.cfg.d_qbit == 12

    work_df, oof_scores, zp_scores = score_panel_oof(
        run_dir,
        panel_path,
        schema_path,
        device="cpu",
        batch_size=64,
    )
    train_oof_bags = pl.read_parquet(run_dir / "oof.parquet").sort("bag")
    train_zp_bags = pl.read_parquet(run_dir / "zp.parquet").sort("bag")
    serve_oof_bags = rankeval.reduce_candidates(
        work_df.select("bag", "metric_key", "formula", "is_true").with_columns(pl.Series("_score", oof_scores)),
        score_col="_score",
    ).sort("bag")
    serve_zp_bags = rankeval.reduce_candidates(
        work_df.select("bag", "metric_key", "formula", "is_true").with_columns(pl.Series("_score", zp_scores)),
        score_col="_score",
    ).sort("bag")
    assert np.allclose(serve_oof_bags["rr"].to_numpy(), train_oof_bags["rr"].to_numpy(), atol=1e-12)
    assert np.allclose(serve_oof_bags["top1"].to_numpy(), train_oof_bags["top1"].to_numpy(), atol=1e-12)
    assert np.allclose(serve_oof_bags["recall_at_25"].to_numpy(), train_oof_bags["recall_at_25"].to_numpy(), atol=1e-12)
    assert np.allclose(serve_zp_bags["rr"].to_numpy(), train_zp_bags["rr"].to_numpy(), atol=1e-12)

    capsys.readouterr()
    for mode in ("oof", "ensemble"):
        out_csv = tmp_path / f"serve_v7_{mode}.csv"
        out_keys = tmp_path / f"offline_v7_{mode}.json"
        rc_serve = serve_mod.main(
            [
                "--run-dir",
                str(run_dir),
                "--panel",
                str(panel_path),
                "--schema",
                str(schema_path),
                "--out-csv",
                str(out_csv),
                "--out-offline-keys",
                str(out_keys),
                "--mode",
                mode,
                "--id-col",
                "bag",
                "--device",
                "cpu",
                "--batch-size",
                "64",
                "--verify",
            ]
        )
        assert rc_serve == 0
        cli_parity = json.loads(capsys.readouterr().out)
        assert cli_parity["pass"] is True
        assert cli_parity["top1_match_rate"] == 1.0
        assert cli_parity["top25_exact_rate"] == 1.0

    _, schema = load_schema(schema_path)
    qbits = load_query_bits(panel_path, None, uniq_bags, True)
    peaks = load_peaks(panel_path, None, df.height, uniq_bags, True)
    with pytest.raises(ValueError, match="query_bits required"):
        score_panel_with_model(
            f0_loaded.model,
            df,
            schema,
            f0_loaded.spec_cols,
            f0_loaded.prior_cols,
            f0_loaded.core_engine_cols,
            f0_loaded.cat_categories,
            "cpu",
            fp_u8=fp_u8,
            fp_pop=fp_pop,
            peaks=peaks,
            query_bits=None,
            batch_size=4,
        )

    oof_orig, zp_orig, _ = score_panel_with_model(
        f0_loaded.model,
        df,
        schema,
        f0_loaded.spec_cols,
        f0_loaded.prior_cols,
        f0_loaded.core_engine_cols,
        f0_loaded.cat_categories,
        "cpu",
        fp_u8=fp_u8,
        fp_pop=fp_pop,
        peaks=peaks,
        query_bits=qbits,
        batch_size=4,
    )
    perm = rng.permutation(df.height)
    df_shuf = df[perm.tolist()]
    peaks_shuf = load_peaks(panel_path, None, df.height, uniq_bags, True)
    assert peaks_shuf is not None
    peaks_shuf.peak_row_idx = perm.astype(np.int64)
    oof_shuf, zp_shuf, _ = score_panel_with_model(
        f0_loaded.model,
        df_shuf,
        schema,
        f0_loaded.spec_cols,
        f0_loaded.prior_cols,
        f0_loaded.core_engine_cols,
        f0_loaded.cat_categories,
        "cpu",
        fp_u8=fp_u8[perm],
        fp_pop=fp_pop[perm],
        peaks=peaks_shuf,
        query_bits=qbits,
        batch_size=4,
    )
    assert np.allclose(oof_shuf, oof_orig[perm], atol=1e-6)
    assert np.allclose(zp_shuf, zp_orig[perm], atol=1e-6)

    (panel_dir / "query_z_rank.npy").unlink()
    with pytest.raises(FileNotFoundError):
        load_query_bits(panel_path, None, uniq_bags, True)
    with pytest.raises(FileNotFoundError):
        score_panel_oof(run_dir, panel_path, schema_path, device="cpu", batch_size=64)
    with pytest.raises(FileNotFoundError):
        score_panel_ensemble(run_dir, panel_path, schema_path, device="cpu", batch_size=64)


def test_serve_setrank_v8_parity_and_legacy_v6_v7_strict_load(tmp_path: Path, monkeypatch, capsys) -> None:
    train_mod = _load_script("_train_setrank_mod", "scripts/crossfit/train_setrank.py")
    serve_mod = _load_script("_serve_setrank_mod", "scripts/crossfit/serve_setrank.py")

    n_bags = 12
    bag_ids = [800 + i for i in range(n_bags)]
    mol_ids = list(range(n_bags))
    folds_df = pl.DataFrame(
        {
            "mol_id": pl.Series(mol_ids, dtype=pl.Int64),
            "fold": pl.Series([i % 2 for i in range(n_bags)], dtype=pl.Int64),
            "buffer": pl.Series([0] * n_bags, dtype=pl.UInt8),
        }
    )
    monkeypatch.setattr(folds, "load", lambda: folds_df)

    panel_dir = tmp_path / "panel_v8"
    panel_path, schema_path = _write_synthetic_panel(
        panel_dir,
        bag_ids=bag_ids,
        mol_ids=mol_ids,
        seed=801,
        n_peaks=6,
        with_ref_peaks=True,
    )

    run_v8 = tmp_path / "run_v8"
    rc_v8 = train_mod.main(
        [
            "--panel",
            str(panel_path),
            "--schema",
            str(schema_path),
            "--out-dir",
            str(run_v8),
            "--device",
            "cpu",
            "--no-compile",
            "--n-fusion-basis",
            "8",
            "--d-fusion-spec",
            "12",
            "--fusion-dropout",
            "0.20",
            "--epochs",
            "2",
            "--patience",
            "0",
            "--batch-size",
            "6",
            "--d-model",
            "16",
            "--d-prior",
            "16",
            "--d-peak",
            "8",
            "--n-peak-heads",
            "2",
            "--k-ens",
            "2",
            "--top-k",
            "8",
            "--seed",
            "803",
        ]
    )
    assert rc_v8 == 0

    run_v6 = tmp_path / "run_v6"
    rc_v6 = train_mod.main(
        [
            "--panel",
            str(panel_path),
            "--schema",
            str(schema_path),
            "--out-dir",
            str(run_v6),
            "--device",
            "cpu",
            "--no-compile",
            "--n-fusion-basis",
            "0",
            "--folds",
            "0",
            "--epochs",
            "1",
            "--patience",
            "0",
            "--batch-size",
            "6",
            "--d-model",
            "16",
            "--d-prior",
            "16",
            "--d-peak",
            "8",
            "--n-peak-heads",
            "2",
            "--k-ens",
            "2",
            "--top-k",
            "8",
            "--seed",
            "805",
        ]
    )
    assert rc_v6 == 0

    ckpt_v6 = torch.load(run_v6 / "fold0.pt", map_location="cpu", weights_only=False)
    for key in ("n_fusion_basis", "d_fusion_spec", "fusion_dropout"):
        ckpt_v6["cfg"].pop(key, None)
    v6_stripped = tmp_path / "fold0_v6_stripped.pt"
    torch.save(ckpt_v6, v6_stripped)
    loaded_v6 = load_setrank_fold(v6_stripped, torch.device("cpu"))
    assert loaded_v6.cfg.n_fusion_basis == 0
    assert loaded_v6.model.prior_tower.basis_head is None

    ckpt_v8 = torch.load(run_v8 / "fold0.pt", map_location="cpu", weights_only=False)
    for key in ("n_fusion_basis", "d_fusion_spec", "fusion_dropout"):
        ckpt_v8["cfg"].pop(key, None)
    v8_stripped = tmp_path / "fold0_v8_stripped.pt"
    torch.save(ckpt_v8, v8_stripped)
    loaded_v8 = load_setrank_fold(v8_stripped, torch.device("cpu"))
    assert loaded_v8.cfg.n_fusion_basis == 8
    assert loaded_v8.cfg.d_fusion_spec == 12
    assert loaded_v8.model.prior_tower.basis_head is not None
    assert loaded_v8.model.fusion_head is not None
    assert loaded_v8.model.fusion_head.cand_spec_proj is not None

    work_df, oof_scores, zp_scores = score_panel_oof(
        run_v8,
        panel_path,
        schema_path,
        device="cpu",
        batch_size=64,
    )
    train_oof_bags = pl.read_parquet(run_v8 / "oof.parquet").sort("bag")
    train_zp_bags = pl.read_parquet(run_v8 / "zp.parquet").sort("bag")
    serve_oof_bags = rankeval.reduce_candidates(
        work_df.select("bag", "metric_key", "formula", "is_true").with_columns(pl.Series("_score", oof_scores)),
        score_col="_score",
    ).sort("bag")
    serve_zp_bags = rankeval.reduce_candidates(
        work_df.select("bag", "metric_key", "formula", "is_true").with_columns(pl.Series("_score", zp_scores)),
        score_col="_score",
    ).sort("bag")
    assert np.allclose(serve_oof_bags["rr"].to_numpy(), train_oof_bags["rr"].to_numpy(), atol=1e-12)
    assert np.allclose(serve_oof_bags["top1"].to_numpy(), train_oof_bags["top1"].to_numpy(), atol=1e-12)
    assert np.allclose(serve_oof_bags["recall_at_25"].to_numpy(), train_oof_bags["recall_at_25"].to_numpy(), atol=1e-12)
    assert np.allclose(serve_zp_bags["rr"].to_numpy(), train_zp_bags["rr"].to_numpy(), atol=1e-12)

    capsys.readouterr()
    for mode in ("oof", "ensemble"):
        out_csv = tmp_path / f"serve_v8_{mode}.csv"
        out_keys = tmp_path / f"offline_v8_{mode}.json"
        rc_serve = serve_mod.main(
            [
                "--run-dir",
                str(run_v8),
                "--panel",
                str(panel_path),
                "--schema",
                str(schema_path),
                "--out-csv",
                str(out_csv),
                "--out-offline-keys",
                str(out_keys),
                "--mode",
                mode,
                "--id-col",
                "bag",
                "--device",
                "cpu",
                "--batch-size",
                "64",
                "--verify",
            ]
        )
        assert rc_serve == 0
        cli_parity = json.loads(capsys.readouterr().out)
        assert cli_parity["pass"] is True
        assert cli_parity["top1_match_rate"] == 1.0
        assert cli_parity["top25_exact_rate"] == 1.0
