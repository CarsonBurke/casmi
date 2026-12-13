from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from torch import nn

from casmi.pipeline.crossfit import folds, lgb_baseline
from casmi.pipeline.crossfit.setrank import FactorizedTabMSetRanker, FeaturePreprocessor, SetRankConfig


def _load_train_setrank():
    name = "_train_setrank_mod"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[2] / "scripts" / "crossfit" / "train_setrank.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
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
    stem: str = "panel",
    bag_ids: list[int],
    mol_ids: list[int],
    seed: int = 77,
    n_peaks: int = 8,
    with_ref_peaks: bool = True,
    extra_spec_col: bool = False,
    extra_prior_col: bool = False,
    unsorted: bool = False,
) -> tuple[Path, Path, dict]:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for bi, (bag_id, mol_id) in enumerate(zip(bag_ids, mol_ids, strict=True)):
        n_cands = int(rng.integers(8, 17))
        t_pos = bi % n_cands
        for ci in range(n_cands):
            is_t = ci == t_pos
            bonus = 2.0 if is_t else 0.0
            row = {
                "bag": int(bag_id),
                "mol_id": int(mol_id),
                "formula": f"F{ci % 3}",
                "metric_key": f"b{bag_id}_k{ci}",
                "is_true": bool(is_t),
                "log_p_ppm": float(rng.normal(0.0, 0.5)),
                "ll_fwd_sum": float(rng.normal(0.0, 1.0) + bonus),
                "fwd_ll_obs": float(rng.normal(0.0, 1.0) + 0.5 * bonus),
                "s_c1": float(rng.normal(0.0, 1.0) + 0.7 * bonus),
                "log_p_iso": float(rng.normal(0.0, 0.5)),
                "in_coconut": float(1.0 if (ci % 2 == 0) else 0.0),
                "is_c3": float(1.0 if (ci % 4 == 0) else 0.0),
                "in_brics": float(1.0 if (ci % 3 == 0) else 0.0),
                "custom_bin": float(1.0 if (ci % 5 == 0) else 0.0),
                "log1p_pc_literature": float(max(0.0, rng.normal(1.5, 0.8) + 0.5 * bonus)),
                "log1p_patents": float(max(0.0, rng.normal(0.8, 0.6))),
                "np_likeness": float(rng.normal(0.0, 1.0)),
                "log1p_n_cands": float(np.log1p(n_cands)),
                "log1p_n_formulas": float(np.log1p(min(3, n_cands))),
                "log1p_formula_isomers": float(np.log1p(max(1, n_cands // 3))),
                "formula_share": float(1.0 / min(3, n_cands)),
            }
            if extra_spec_col:
                row["s_ret"] = float(rng.normal(0.0, 1.0) + 0.4 * bonus)
            if extra_prior_col:
                row["c3_gen_score"] = float(rng.normal(0.0, 1.0))
            rows.append(row)

    df = pl.DataFrame(rows)
    if unsorted:
        perm = rng.permutation(df.height)
        df = df[perm.tolist()]

    out_dir.mkdir(parents=True, exist_ok=True)
    panel_path = out_dir / f"{stem}.parquet"
    df.write_parquet(panel_path)

    n_rows = df.height
    fp_u8, fp_pop = _make_fps(rng, n_rows)
    pfx = "" if stem == "panel" else f"{stem}_"
    np.save(out_dir / f"{pfx}fp_u8.npy", fp_u8)
    np.save(out_dir / f"{pfx}fp_pop.npy", fp_pop)

    peak_cand = rng.normal(0.0, 1.5, size=(n_rows, n_peaks, 4)).astype(np.float16)
    peak_cand[..., 1] = rng.random((n_rows, n_peaks)).astype(np.float16)
    peak_cand[..., 3] = (rng.random((n_rows, n_peaks)) > 0.4).astype(np.float16)
    peak_cand_valid = rng.random(n_rows) > 0.1
    uniq_bags = np.array(sorted(set(bag_ids)), dtype=np.int64)
    peak_bag_feat = rng.normal(0.0, 1.0, size=(len(uniq_bags), n_peaks, 12)).astype(np.float16)
    peak_bag_feat[..., -2] = rng.random((len(uniq_bags), n_peaks)).astype(np.float16)
    peak_bag_feat[..., -1] = np.float16(1.0)
    peak_bag_feat[:, -2:, -1] = np.float16(0.0)

    np.save(out_dir / f"{pfx}peak_cand.npy", peak_cand)
    np.save(out_dir / f"{pfx}peak_cand_valid.npy", peak_cand_valid)
    np.save(out_dir / f"{pfx}peak_bag_ids.npy", uniq_bags)
    np.save(out_dir / f"{pfx}peak_bag_feat.npy", peak_bag_feat)
    if with_ref_peaks:
        ref_peak_cand = rng.random((n_rows, n_peaks, 4)).astype(np.float16)
        np.save(out_dir / f"{pfx}ref_peak_cand.npy", ref_peak_cand)

    spec_cols = ["ll_fwd_sum", "fwd_ll_obs", "s_c1", "log_p_iso"]
    if extra_spec_col:
        spec_cols.append("s_ret")
    prior_cols = [
        "in_coconut",
        "is_c3",
        "in_brics",
        "custom_bin",
        "log1p_pc_literature",
        "log1p_patents",
        "np_likeness",
    ]
    if extra_prior_col:
        prior_cols.append("c3_gen_score")
    schema_dict = {
        "spectral_cols": spec_cols,
        "prior_cols": prior_cols,
        "shape_cols": ["log1p_n_cands", "log1p_n_formulas", "log1p_formula_isomers", "formula_share"],
        "np_clear_cols": ["in_coconut", "log1p_pc_literature", "log1p_patents"],
        "monotone_prior_cols": ["in_coconut", "log1p_pc_literature", "log1p_patents"],
        "core_engine_cols": ["ll_fwd_sum", "s_c1", "log_p_iso"],
        "ppm_col": "log_p_ppm",
        "lit_col": "log1p_pc_literature",
        "np_flag_cols": ["in_coconut"],
    }
    schema_path = out_dir / f"{stem}_schema.json"
    schema_path.write_text(json.dumps(schema_dict, indent=2) + "\n")
    return panel_path, schema_path, schema_dict


def test_load_fps_fail_closed_zero_pop(tmp_path: Path) -> None:
    mod = _load_train_setrank()
    rng = np.random.default_rng(11)
    n_rows = 12
    panel_path = tmp_path / "panel.parquet"
    pl.DataFrame({"bag": [0] * n_rows}).write_parquet(panel_path)
    u8, pop = _make_fps(rng, n_rows)
    np.save(tmp_path / "fp_u8.npy", u8)
    np.save(tmp_path / "fp_pop.npy", pop)

    got_u8, got_pop = mod._load_fps(panel_path, None, n_rows, use_tanimoto=True)
    assert got_u8 is not None and got_pop is not None
    assert got_u8.shape == (n_rows, 32)
    assert int((got_pop > 0).sum()) == n_rows

    bad_pop = pop.copy()
    bad_pop[3] = 0
    bad_pop[9] = 0
    np.save(tmp_path / "fp_pop.npy", bad_pop)
    with pytest.raises(ValueError, match="2/12"):
        mod._load_fps(panel_path, None, n_rows, use_tanimoto=True)

    none_u8, none_pop = mod._load_fps(panel_path, None, n_rows, use_tanimoto=False)
    assert none_u8 is None and none_pop is None


def test_binary_prior_derived_pruning_and_gpu_recompute_parity(tmp_path: Path) -> None:
    mod = _load_train_setrank()
    panel_path, schema_path, schema_dict = _write_synthetic_panel(
        tmp_path, bag_ids=[10, 20, 30], mol_ids=[0, 1, 2], seed=23
    )
    _, schema = mod._load_schema(schema_path)
    df = pl.read_parquet(panel_path)

    bin_cols = mod._detect_binary_prior_cols(df, schema)
    assert {"in_coconut", "is_c3", "in_brics", "custom_bin"} <= bin_cols
    assert "log1p_pc_literature" not in bin_cols
    assert "log1p_patents" not in bin_cols
    assert "np_likeness" not in bin_cols

    _, feature_names, group_map = lgb_baseline.build_features(df.head(0), schema)
    spec_cols, prior_cols = mod._select_feature_cols(
        feature_names,
        group_map,
        prune_binary_prior_derived=True,
        binary_prior_cols=bin_cols,
    )
    for b in ("in_coconut", "in_brics", "custom_bin"):
        assert b in prior_cols
        for sfx in ("_gap", "_pct", "_fgap", "_fmax_gap"):
            assert f"{b}{sfx}" not in prior_cols
    assert "is_c3" in prior_cols
    assert "is_c3_fgap" in prior_cols
    for sfx in ("_gap", "_pct", "_fmax_gap"):
        assert f"is_c3{sfx}" not in prior_cols
    for c in ("log1p_pc_literature", "log1p_patents", "np_likeness"):
        assert c in prior_cols
        for sfx in ("_gap", "_pct", "_fgap", "_fmax_gap"):
            assert f"{c}{sfx}" in prior_cols

    mono_raw, mono_all = mod._select_monotone_indices(prior_cols, schema_dict["monotone_prior_cols"])
    mono_raw_names = [prior_cols[i] for i in mono_raw]
    mono_all_names = [prior_cols[i] for i in mono_all]
    assert "log1p_patents" not in mono_raw_names
    assert not any(c.startswith("log1p_patents") for c in mono_all_names)
    assert set(mono_raw_names) == {"in_coconut", "log1p_pc_literature"}

    _, prior_unpruned = mod._select_feature_cols(
        feature_names,
        group_map,
        prune_binary_prior_derived=False,
        binary_prior_cols=bin_cols,
    )
    assert "in_coconut_gap" in prior_unpruned and "is_c3_gap" in prior_unpruned

    spec_idx = [feature_names.index(c) for c in spec_cols]
    prior_idx = [feature_names.index(c) for c in prior_cols]
    dspec = mod._DeviceDerivedSpec(mod._build_derived_spec(spec_cols, prior_cols, schema), torch.device("cpu"))
    assert prior_cols.index("is_c3_fgap") in dspec.spec.prior_extra_fgap

    bags = df["bag"].to_numpy()
    starts = np.flatnonzero(np.r_[True, bags[1:] != bags[:-1]])
    ends = np.r_[starts[1:], df.height]
    xs_all, xp_all = mod._extract_split_features(df, schema, starts, ends, spec_idx, prior_idx, {})
    fid_all, _ = mod._compute_bag_ids(df, schema)

    rng = np.random.default_rng(29)
    keep_mask = np.ones(df.height, dtype=bool)
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        drop_pos = rng.choice(np.arange(s + 1, e), size=max(1, (e - s) // 3), replace=False)
        keep_mask[drop_pos] = False

    b = len(starts)
    pad_n = int((ends - starts).max())
    xs_t = torch.full((b, pad_n, len(spec_cols)), float("nan"))
    xp_t = torch.full((b, pad_n, len(prior_cols)), float("nan"))
    val_t = torch.zeros((b, pad_n), dtype=torch.bool)
    fid_t = torch.zeros((b, pad_n), dtype=torch.long)
    for bi in range(b):
        s, e = int(starts[bi]), int(ends[bi])
        ln = e - s
        xs_t[bi, :ln] = torch.from_numpy(xs_all[s:e])
        xp_t[bi, :ln] = torch.from_numpy(xp_all[s:e])
        val_t[bi, :ln] = torch.from_numpy(keep_mask[s:e])
        fid_t[bi, :ln] = torch.from_numpy(fid_all[s:e].astype(np.int64))

    xs_rec, xp_rec = mod._recompute_derived_gpu(xs_t, xp_t, val_t, fid_t, None, dspec)
    bag_len_e = pl.len().over("bag").cast(pl.Float64)
    form_len_e = pl.len().over("bag", "formula").cast(pl.Float64)
    sub_df = df.filter(pl.Series(keep_mask)).with_columns(
        bag_len_e.log1p().alias("log1p_n_cands"),
        pl.col("formula").n_unique().over("bag").cast(pl.Float64).log1p().alias("log1p_n_formulas"),
        form_len_e.log1p().alias("log1p_formula_isomers"),
        (form_len_e / bag_len_e).alias("formula_share"),
    )
    sub_mat = lgb_baseline.build_features(sub_df, schema)[0].to_numpy()
    assert np.allclose(xs_rec[val_t].numpy(), sub_mat[:, spec_idx], atol=1e-5, equal_nan=True)
    assert np.allclose(xp_rec[val_t].numpy(), sub_mat[:, prior_idx], atol=1e-5, equal_nan=True)


def test_swapguard_permutes_peaks_with_same_derangement_and_keeps_fp_unpermuted(tmp_path: Path) -> None:
    mod = _load_train_setrank()
    panel_path, schema_path, schema_dict = _write_synthetic_panel(
        tmp_path,
        bag_ids=[100, 200, 300, 400],
        mol_ids=[0, 1, 2, 3],
        seed=41,
        n_peaks=6,
        with_ref_peaks=True,
        unsorted=True,
    )
    _, schema = mod._load_schema(schema_path)
    work, orig_row, starts, ends, ubags, _, fp_u8, fp_pop = mod._prepare_panel(panel_path, None, schema, True)
    assert fp_u8 is not None and fp_pop is not None
    peaks = mod._load_peaks(panel_path, None, work.height, ubags, True)
    assert peaks is not None and peaks.ref_peak_cand is not None

    eval_bags = np.array([1, 3], dtype=np.int64)
    eval_df, eval_rows, eval_starts, eval_ends = lgb_baseline._gather_bag_slice(work, starts, ends, eval_bags)
    eval_orig_row = orig_row[eval_rows]
    eval_bag_peak_idx = peaks.bag_peak_idx[eval_bags]
    eval_fp_u8 = np.ascontiguousarray(fp_u8[eval_rows])
    eval_fp_pop = np.ascontiguousarray(fp_pop[eval_rows])
    eval_fid, eval_kid = mod._compute_bag_ids(eval_df, schema)
    eval_true = lgb_baseline._propagated_truth(eval_df, schema)

    _, feature_names, group_map = lgb_baseline.build_features(eval_df.head(0), schema)
    spec_cols, prior_cols = mod._select_feature_cols(feature_names, group_map)
    spec_idx = [feature_names.index(c) for c in spec_cols]
    prior_idx = [feature_names.index(c) for c in prior_cols]
    core_engine_cols = tuple(schema_dict["core_engine_cols"])

    recorded: list[dict[str, torch.Tensor | None]] = []

    class _SpyModel(nn.Module):
        def forward(
            self,
            x_spec,
            m_spec,
            x_prior,
            m_prior,
            valid,
            formula_id,
            raw_eng=None,
            eng_valid=None,
            key_id=None,
            fp_bits=None,
            fp_pop=None,
            f_max=None,
            peak_cand=None,
            peak_cand_valid=None,
            bag_peak_feat=None,
            ref_peak_cand=None,
        ):
            recorded.append(
                {
                    "valid": valid.detach().cpu(),
                    "raw_eng": None if raw_eng is None else raw_eng.detach().cpu(),
                    "fp_bits": None if fp_bits is None else fp_bits.detach().cpu(),
                    "peak_cand": None if peak_cand is None else peak_cand.detach().cpu(),
                    "peak_cand_valid": None if peak_cand_valid is None else peak_cand_valid.detach().cpu(),
                    "bag_peak_feat": None if bag_peak_feat is None else bag_peak_feat.detach().cpu(),
                    "ref_peak_cand": None if ref_peak_cand is None else ref_peak_cand.detach().cpu(),
                }
            )
            b, n = valid.shape
            z = torch.zeros((b, 1, n), dtype=torch.float32)
            zn = torch.zeros((b, 1), dtype=torch.float32)
            return {
                "logits": z,
                "spec_logits": z,
                "prior_logits": z,
                "null_logit": zn,
                "null_logit_spec": zn,
                "prior_aux_logits": z,
            }

    seed = 909
    mod._score_swap_variant(
        _SpyModel(),
        eval_df,
        schema,
        spec_idx,
        prior_idx,
        core_engine_cols,
        {},
        eval_starts,
        eval_ends,
        eval_fid,
        eval_kid,
        eval_true,
        eval_fp_u8,
        eval_fp_pop,
        batch_size=8,
        device=torch.device("cpu"),
        use_bf16=False,
        seed=seed,
        include_ppm=False,
        eval_peak_cand=peaks.peak_cand,
        eval_peak_cand_valid=peaks.peak_cand_valid,
        eval_peak_bag_feat=peaks.peak_bag_feat,
        eval_bag_peak_idx=eval_bag_peak_idx,
        eval_peak_orig_row=eval_orig_row,
        eval_ref_peak_cand=peaks.ref_peak_cand,
    )

    assert len(recorded) == 1
    cap = recorded[0]
    zp_df = lgb_baseline.clear_all_priors(eval_df, schema)
    src = lgb_baseline.spectral_derangement(zp_df, schema, seed=seed)
    assert not np.any(src == np.arange(len(src)))
    orig_raw_eng = mod._extract_raw_engines(zp_df, core_engine_cols)
    assert orig_raw_eng is not None

    lengths = eval_ends - eval_starts
    bag_order = np.argsort(lengths, kind="stable")
    for batch_pos, eb in enumerate(bag_order.tolist()):
        s, e = int(eval_starts[eb]), int(eval_ends[eb])
        ln = e - s
        src_slice = src[s:e]
        exp_peak_rows = eval_orig_row[src_slice]

        assert cap["valid"] is not None
        assert cap["raw_eng"] is not None
        assert cap["fp_bits"] is not None
        assert cap["peak_cand"] is not None
        assert cap["peak_cand_valid"] is not None
        assert cap["bag_peak_feat"] is not None
        assert cap["ref_peak_cand"] is not None

        assert np.allclose(cap["raw_eng"][batch_pos, :ln].numpy(), orig_raw_eng[src_slice], equal_nan=True)
        assert np.array_equal(cap["fp_bits"][batch_pos, :ln].numpy(), eval_fp_u8[s:e])
        assert not np.array_equal(cap["fp_bits"][batch_pos, :ln].numpy(), eval_fp_u8[src_slice])
        assert np.array_equal(cap["peak_cand"][batch_pos, :ln].numpy(), peaks.peak_cand[exp_peak_rows])
        assert np.array_equal(cap["peak_cand_valid"][batch_pos, :ln].numpy(), peaks.peak_cand_valid[exp_peak_rows])
        assert np.array_equal(cap["ref_peak_cand"][batch_pos, :ln].numpy(), peaks.ref_peak_cand[exp_peak_rows])
        assert np.array_equal(cap["bag_peak_feat"][batch_pos].numpy(), peaks.peak_bag_feat[eval_bag_peak_idx[eb]])
        if cap["peak_cand"].shape[1] > ln:
            assert not bool(cap["peak_cand_valid"][batch_pos, ln:].any().item())
            assert float(cap["peak_cand"][batch_pos, ln:].abs().max().item()) == 0.0
            assert float(cap["ref_peak_cand"][batch_pos, ln:].abs().max().item()) == 0.0


def test_engine_dropout_sync_on_peak_tensors() -> None:
    mod = _load_train_setrank()
    torch.manual_seed(55)
    b, n, p = 64, 6, 4
    spec_cols = ["ll_fwd_sum", "s_c1", "log_p_iso"]
    core_engine_cols = ("ll_fwd_sum", "s_c1", "log_p_iso")
    g_names, g_spec, g_raw = mod._build_engine_groups(spec_cols, spec_cols, core_engine_cols)
    fwd_idx = g_names.index("fwd")
    c1_idx = g_names.index("c1")

    batch = mod.BatchTensors(
        bag_indices=np.arange(b, dtype=np.int64),
        lengths=np.full(b, n, dtype=np.int64),
        x_spec=torch.randn(b, n, 3),
        x_prior=torch.randn(b, n, 2),
        valid=torch.ones(b, n, dtype=torch.bool),
        formula_id=torch.zeros(b, n, dtype=torch.long),
        key_id=torch.arange(n).unsqueeze(0).expand(b, n).clone(),
        is_true=torch.zeros(b, n, dtype=torch.bool),
        raw_eng=torch.randn(b, n, 3),
        fp_u8=None,
        fp_pop=None,
        np_truth_bag=torch.zeros(b, dtype=torch.bool),
        other_np=None,
        f_max=1,
        peak_cand=torch.ones(b, n, p, 4, dtype=torch.float16),
        peak_cand_valid=torch.ones(b, n, dtype=torch.bool),
        bag_peak_feat=torch.ones(b, p, 12, dtype=torch.float16),
        ref_peak_cand=torch.full((b, n, p, 4), 2.0, dtype=torch.float16),
    )
    dspec = mod._DeviceDerivedSpec(
        mod.DerivedSpec(
            spec_raw=(),
            spec_gap=(),
            spec_pct=(),
            spec_fgap=(),
            spec_fmax_gap=(),
            spec_fmean=(),
            prior_raw=(),
            prior_gap=(),
            prior_pct=(),
            prior_fgap=(),
            prior_fmax_gap=(),
            idx_n_cands=-1,
            idx_log1p_n_cands=-1,
            idx_n_formulas=-1,
            idx_log1p_n_formulas=-1,
            idx_formula_isomers=-1,
            idx_log1p_formula_isomers=-1,
            idx_formula_share=-1,
            idx_formula_lit=-1,
            idx_lit_raw=-1,
            idx_formula_np=-1,
            idx_np_in_prior=(),
            idx_np_clear_num=(),
            idx_np_clear_cat=(),
        ),
        torch.device("cpu"),
    )
    cfg = SetRankConfig(
        engine_dropout=0.5,
        rival_keep_min=1.0,
        withhold_prob=0.0,
        non_np_share=0.0,
        use_tanimoto=False,
    )
    _, m_spec, _, _, _, _, _, pk_val, ref_pk = mod._apply_train_augmentations(
        batch,
        cfg,
        dspec,
        torch.from_numpy(g_spec.astype(np.float32)),
        torch.from_numpy(g_raw.astype(np.float32)),
        fwd_group_idx=fwd_idx,
        c1_group_idx=c1_idx,
    )
    assert pk_val is not None and ref_pk is not None
    fwd_dropped = m_spec[:, 0, 0]
    c1_dropped = m_spec[:, 0, 1]
    assert bool(fwd_dropped.any().item()) and bool((~fwd_dropped).any().item())
    assert bool(c1_dropped.any().item()) and bool((~c1_dropped).any().item())
    assert not bool(pk_val[fwd_dropped].any().item())
    assert bool(pk_val[~fwd_dropped].all().item())
    assert float(ref_pk[c1_dropped].abs().max().item()) == 0.0
    assert float(ref_pk[~c1_dropped].min().item()) == 2.0


def test_train_setrank_end_to_end_v5_peaks_hybrid_mrr_and_warm_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_train_setrank()
    n_bags = 20
    bag_ids = [1000 + i for i in range(n_bags)]
    mol_ids = list(range(n_bags))
    folds_df = pl.DataFrame(
        {
            "mol_id": pl.Series(mol_ids, dtype=pl.Int64),
            "fold": pl.Series([i % 2 for i in range(n_bags)], dtype=pl.Int64),
            "buffer": pl.Series([0] * n_bags, dtype=pl.UInt8),
        }
    )
    monkeypatch.setattr(folds, "load", lambda: folds_df)

    panel_dir = tmp_path / "panel_v1"
    panel_path, schema_path, _ = _write_synthetic_panel(
        panel_dir,
        stem="panel",
        bag_ids=bag_ids,
        mol_ids=mol_ids,
        seed=101,
        n_peaks=8,
        with_ref_peaks=True,
    )
    zs_path, _, _ = _write_synthetic_panel(
        panel_dir,
        stem="eval_zs",
        bag_ids=[5000 + i for i in range(4)],
        mol_ids=[0, 1, 2, 3],
        seed=202,
        n_peaks=8,
        with_ref_peaks=True,
    )

    out_dir = tmp_path / "run_v1"
    rc = mod.main(
        [
            "--panel",
            str(panel_path),
            "--schema",
            str(schema_path),
            "--out-dir",
            str(out_dir),
            "--zeroshot-panel",
            str(zs_path),
            "--device",
            "cpu",
            "--no-compile",
            "--use-peaks",
            "--loss-mode",
            "hybrid_mrr",
            "--residual-prior",
            "--epochs",
            "2",
            "--patience",
            "0",
            "--batch-size",
            "8",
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
            "303",
        ]
    )
    assert rc == 0

    for fname in ("oof.parquet", "zp.parquet", "swap.json", "meta.json", "fold0.pt", "fold1.pt", "component_trained.npz"):
        assert (out_dir / fname).is_file(), fname
    for fname in ("oof.parquet", "zp.parquet", "swap.json", "meta.json", "component_trained.npz"):
        assert (out_dir / "zeroshot" / fname).is_file(), fname

    oof_df = pl.read_parquet(out_dir / "oof.parquet")
    zp_df = pl.read_parquet(out_dir / "zp.parquet")
    assert oof_df.height == n_bags and zp_df.height == n_bags
    assert np.isfinite(oof_df["rr"].to_numpy()).all()
    assert np.isfinite(zp_df["rr"].to_numpy()).all()

    meta = json.loads((out_dir / "meta.json").read_text())
    assert meta["use_peaks"] is True
    assert meta["use_tanimoto"] is True
    assert meta["prune_binary_prior_derived"] is True
    assert meta["config"]["loss_mode"] == "hybrid_mrr"
    assert meta["config"]["residual_prior"] is True
    assert meta["config"]["n_peak_channels"] == 4
    assert meta["config"]["n_ref_peak_channels"] == 4
    assert meta["config"]["n_bag_peak_feats"] == 12
    assert "is_c3_fgap" in meta["prior_cols"]
    assert "is_c3_gap" not in meta["prior_cols"]
    assert "in_coconut_gap" not in meta["prior_cols"]
    mono_names = [meta["prior_cols"][i] for i in meta["monotone_prior_idx"]]
    assert "log1p_patents" not in mono_names

    swap = json.loads((out_dir / "swap.json").read_text())
    assert "zp_swap" in swap and "zp_swap_ppm" in swap

    panel2_dir = tmp_path / "panel_v2"
    panel2_path, schema2_path, _ = _write_synthetic_panel(
        panel2_dir,
        stem="panel",
        bag_ids=bag_ids,
        mol_ids=mol_ids,
        seed=404,
        n_peaks=8,
        with_ref_peaks=True,
        extra_spec_col=True,
        extra_prior_col=True,
    )
    out_dir_ws = tmp_path / "run_v2_ws"
    rc_ws = mod.main(
        [
            "--panel",
            str(panel2_path),
            "--schema",
            str(schema2_path),
            "--out-dir",
            str(out_dir_ws),
            "--init-from-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--no-compile",
            "--use-peaks",
            "--epochs",
            "1",
            "--patience",
            "0",
            "--batch-size",
            "8",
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
            "505",
        ]
    )
    assert rc_ws == 0
    assert (out_dir_ws / "fold0.pt").is_file() and (out_dir_ws / "fold1.pt").is_file()

    cfg_ws = SetRankConfig(
        d_model=16,
        d_prior=16,
        d_peak=8,
        n_peak_heads=2,
        k_ens=2,
        top_k=8,
        use_peaks=True,
        n_peak_channels=4,
        n_ref_peak_channels=4,
        n_bag_peak_feats=12,
    )
    rng = np.random.default_rng(606)
    pp_s = FeaturePreprocessor(n_bins=cfg_ws.n_bins).fit(rng.normal(size=(32, 10)))
    pp_p = FeaturePreprocessor(n_bins=cfg_ws.n_bins).fit(rng.normal(size=(32, 9)))
    fresh = FactorizedTabMSetRanker(
        n_spec=10,
        n_prior=9,
        n_engines=3,
        monotone_prior_idx=(0,),
        cfg=cfg_ws,
        spec_preprocessor=pp_s,
        prior_preprocessor=pp_p,
    )
    orig_med = fresh.spec_encoder.med.clone()
    n_loaded, n_skipped = mod._load_warm_start_state(
        fresh,
        out_dir / "fold0.pt",
        spec_cols=[f"s{i}" for i in range(10)],
        prior_cols=[f"p{i}" for i in range(9)],
        core_engine_cols=("ll_fwd_sum", "s_c1", "log_p_iso"),
    )
    assert n_loaded > 0 and n_skipped > 0
    assert torch.equal(fresh.spec_encoder.med, orig_med)
    ckpt0 = torch.load(out_dir / "fold0.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    assert fresh.peak_block is not None
    assert torch.equal(fresh.peak_block.out_proj.weight, ckpt0["peak_block.out_proj.weight"])
    assert torch.equal(fresh.isomer_blocks[0].qkv.weight, ckpt0["isomer_blocks.0.qkv.weight"])

    with pytest.raises(FileNotFoundError):
        mod._load_warm_start_state(fresh, tmp_path / "missing_fold99.pt")


def test_v6_cli_residual_gradient_isolation_warm_start_and_no_refit_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_train_setrank()
    ap = mod.build_parser()
    parsed_def = ap.parse_args(["--panel", "p.parquet", "--schema", "s.json", "--out-dir", "o"])
    assert parsed_def.spec_asinh_clip == 8.0
    assert parsed_def.use_substructure_consensus is True
    assert parsed_def.use_prior_set_context is True
    assert parsed_def.use_bayesian_fusion is True
    assert parsed_def.ce_present_weight == 0.50

    parsed_off = ap.parse_args(
        [
            "--panel",
            "p.parquet",
            "--schema",
            "s.json",
            "--out-dir",
            "o",
            "--spec-asinh-clip",
            "6.5",
            "--no-use-substructure-consensus",
            "--no-use-prior-set-context",
            "--no-use-bayesian-fusion",
        ]
    )
    assert parsed_off.spec_asinh_clip == 6.5
    assert parsed_off.use_substructure_consensus is False
    assert parsed_off.use_prior_set_context is False
    assert parsed_off.use_bayesian_fusion is False

    torch.manual_seed(701)
    rng = np.random.default_rng(701)
    b, n = 4, 10
    n_spec, n_prior, n_eng = 5, 4, 2
    f_max = 3
    cfg = SetRankConfig(
        d_model=16,
        d_embed=4,
        n_bins=8,
        n_heads=2,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=2,
        top_k=8,
        k_ens=2,
        d_prior=16,
        dropout=0.0,
        prior_dropout=0.0,
        prior_col_dropout=0.0,
        use_tanimoto=True,
        use_substructure_consensus=True,
        use_prior_set_context=True,
        use_bayesian_fusion=True,
        c3_prior_col_idx=1,
        spec_asinh_clip=8.0,
        residual_prior=True,
        loss_mode="hybrid_mrr",
        lr=1e-2,
    )
    x_spec = torch.randn(b, n, n_spec)
    m_spec = torch.zeros(b, n, n_spec, dtype=torch.bool)
    x_prior_a = torch.randn(b, n, n_prior)
    x_prior_a[:, :, 1] = (torch.arange(n).unsqueeze(0).expand(b, n) % 3 == 0).float()
    m_prior_a = torch.zeros(b, n, n_prior, dtype=torch.bool)
    x_prior_b = torch.randn(b, n, n_prior) * 4.0 - 2.5
    x_prior_b[:, :, 1] = (torch.arange(n).unsqueeze(0).expand(b, n) % 2 == 1).float()
    m_prior_b = torch.zeros(b, n, n_prior, dtype=torch.bool)
    m_prior_b[0, 2, 0] = True

    valid = torch.ones(b, n, dtype=torch.bool)
    valid[0, 8:] = False
    formula_id = torch.randint(0, f_max, (b, n))
    key_id = torch.arange(n).unsqueeze(0).expand(b, n).clone()
    is_true = torch.zeros(b, n, dtype=torch.bool)
    is_true[0, 1] = True
    is_true[1, 3] = True
    is_true[2, 5] = True
    raw_eng = torch.randn(b, n, n_eng)
    eng_valid = torch.ones(b, n, n_eng, dtype=torch.bool)
    fp_u8_np, fp_pop_np = _make_fps(rng, b * n)
    fp_u8 = torch.from_numpy(fp_u8_np.reshape(b, n, -1))
    fp_pop = torch.from_numpy(fp_pop_np.reshape(b, n))

    spec_pp = FeaturePreprocessor(n_bins=cfg.n_bins).fit(x_spec.reshape(-1, n_spec).numpy())
    prior_pp = FeaturePreprocessor(n_bins=cfg.n_bins).fit(x_prior_a.reshape(-1, n_prior).numpy())
    model = FactorizedTabMSetRanker(
        n_spec=n_spec,
        n_prior=n_prior,
        n_engines=n_eng,
        monotone_prior_idx=(0,),
        monotone_all_idx=(0,),
        cfg=cfg,
        spec_preprocessor=spec_pp,
        prior_preprocessor=prior_pp,
    )
    opt = torch.optim.AdamW(model.parameter_groups(), lr=cfg.lr)

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out_step = model(
            x_spec,
            m_spec,
            x_prior_a,
            m_prior_a,
            valid,
            formula_id,
            raw_eng=raw_eng,
            eng_valid=eng_valid,
            key_id=key_id,
            fp_bits=fp_u8,
            fp_pop=fp_pop,
            f_max=f_max,
        )
        loss_step = mod._compute_step_loss(
            model, out_step, x_prior_a, m_prior_a, valid, formula_id, key_id, is_true, f_max, cfg, n
        )
        assert torch.isfinite(loss_step)
        loss_step.backward()
        opt.step()

    assert model.fusion_head is not None
    model.zero_grad(set_to_none=True)
    out_a = model(
        x_spec,
        m_spec,
        x_prior_a,
        m_prior_a,
        valid,
        formula_id,
        raw_eng=raw_eng,
        eng_valid=eng_valid,
        key_id=key_id,
        fp_bits=fp_u8,
        fp_pop=fp_pop,
        f_max=f_max,
    )
    loss_a = mod._compute_step_loss(
        model, out_a, x_prior_a, m_prior_a, valid, formula_id, key_id, is_true, f_max, cfg, n
    )
    loss_a.backward()
    grads_a = {name: (None if p.grad is None else p.grad.detach().clone()) for name, p in model.named_parameters()}

    for name, _ in model.fusion_head.named_parameters():
        full_name = f"fusion_head.{name}"
        g = grads_a[full_name]
        assert g is not None and torch.isfinite(g).all(), full_name
        assert float(g.abs().max().item()) > 0.0, full_name
    for name, _ in model.null_mlp.named_parameters():
        full_name = f"null_mlp.{name}"
        g = grads_a[full_name]
        assert g is not None and torch.isfinite(g).all(), full_name
        assert float(g.abs().max().item()) > 0.0, full_name
    for name, _ in model.null_mlp_spec.named_parameters():
        full_name = f"null_mlp_spec.{name}"
        g = grads_a[full_name]
        assert g is not None and torch.isfinite(g).all(), full_name
        assert float(g.abs().max().item()) > 0.0, full_name

    model.zero_grad(set_to_none=True)
    out_b = model(
        x_spec,
        m_spec,
        x_prior_b,
        m_prior_b,
        valid,
        formula_id,
        raw_eng=raw_eng,
        eng_valid=eng_valid,
        key_id=key_id,
        fp_bits=fp_u8,
        fp_pop=fp_pop,
        f_max=f_max,
    )
    loss_b = mod._compute_step_loss(
        model, out_b, x_prior_b, m_prior_b, valid, formula_id, key_id, is_true, f_max, cfg, n
    )
    loss_b.backward()
    grads_b = {name: (None if p.grad is None else p.grad.detach().clone()) for name, p in model.named_parameters()}

    prior_side_prefixes = ("prior_tower.", "fusion_head.", "null_mlp.")
    n_spec_checked = 0
    for name, g_a in grads_a.items():
        if name == "log_prior_aux_scale" or name.startswith(prior_side_prefixes):
            continue
        g_b = grads_b[name]
        assert g_a is not None and g_b is not None, name
        assert torch.allclose(g_a, g_b, atol=1e-7), name
        n_spec_checked += 1
    assert n_spec_checked > 0
    assert not torch.allclose(grads_a["fusion_head.gate_mlp.2.weight"], grads_b["fusion_head.gate_mlp.2.weight"])
    assert not torch.allclose(grads_a["prior_tower.out_head.weight"], grads_b["prior_tower.out_head.weight"])
    assert not torch.allclose(grads_a["null_mlp.2.weight"], grads_b["null_mlp.2.weight"])

    n_bags = 36
    bag_ids = [2000 + i for i in range(n_bags)]
    mol_ids = list(range(n_bags))
    folds_df = pl.DataFrame(
        {
            "mol_id": pl.Series(mol_ids, dtype=pl.Int64),
            "fold": pl.Series([i % 3 for i in range(n_bags)], dtype=pl.Int64),
            "buffer": pl.Series([0] * n_bags, dtype=pl.UInt8),
        }
    )
    monkeypatch.setattr(folds, "load", lambda: folds_df)

    panel_dir = tmp_path / "panel_v6"
    panel_path, schema_path, _ = _write_synthetic_panel(
        panel_dir,
        stem="panel",
        bag_ids=bag_ids,
        mol_ids=mol_ids,
        seed=709,
        n_peaks=6,
        with_ref_peaks=True,
    )
    out_dir = tmp_path / "run_v6_no_refit"
    rc = mod.main(
        [
            "--panel",
            str(panel_path),
            "--schema",
            str(schema_path),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--no-compile",
            "--no-refit",
            "--residual-prior",
            "--use-bayesian-fusion",
            "--use-substructure-consensus",
            "--use-prior-set-context",
            "--spec-asinh-clip",
            "8.0",
            "--use-peaks",
            "--loss-mode",
            "hybrid_mrr",
            "--epochs",
            "2",
            "--patience",
            "0",
            "--batch-size",
            "12",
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
            "719",
        ]
    )
    assert rc == 0

    for fname in (
        "oof.parquet",
        "zp.parquet",
        "swap.json",
        "meta.json",
        "fold0.pt",
        "fold1.pt",
        "fold2.pt",
        "component_trained.npz",
    ):
        assert (out_dir / fname).is_file(), fname

    meta = json.loads((out_dir / "meta.json").read_text())
    expected_c3_idx = meta["prior_cols"].index("is_c3")
    assert expected_c3_idx >= 0
    assert meta["config"]["c3_prior_col_idx"] == expected_c3_idx
    assert meta["config"]["use_bayesian_fusion"] is True
    assert meta["config"]["use_substructure_consensus"] is True
    assert meta["config"]["use_prior_set_context"] is True
    assert meta["config"]["spec_asinh_clip"] == 8.0
    assert meta["config"]["ce_present_weight"] == 0.50
    assert meta["config"]["residual_prior"] is True
    for k in ("0", "1", "2"):
        assert len(meta["inner_history"][k]) == 2

    oof_df = pl.read_parquet(out_dir / "oof.parquet")
    zp_df = pl.read_parquet(out_dir / "zp.parquet")
    assert oof_df.height == n_bags and zp_df.height == n_bags
    assert np.isfinite(oof_df["rr"].to_numpy()).all()
    assert np.isfinite(zp_df["rr"].to_numpy()).all()
    swap = json.loads((out_dir / "swap.json").read_text())
    assert np.isfinite(swap["zp_swap"]["perm_rr"])
    assert np.isfinite(swap["zp_swap_ppm"]["perm_rr"])

    ckpt0 = torch.load(out_dir / "fold0.pt", map_location="cpu", weights_only=False)
    assert ckpt0["cfg"]["c3_prior_col_idx"] == expected_c3_idx
    st0 = ckpt0["model_state_dict"]
    assert float(st0["fusion_head.gate_mlp.2.weight"].abs().max().item()) > 0.0
    assert float(st0["fusion_head.c3_mlp.2.weight"].abs().max().item()) > 0.0
    assert float(st0["null_mlp.2.weight"].abs().max().item()) > 0.0

    dst_cfg_mismatch = SetRankConfig(
        d_model=16,
        d_prior=16,
        d_peak=8,
        n_peak_heads=2,
        k_ens=2,
        top_k=8,
        use_peaks=True,
        n_peak_channels=4,
        n_ref_peak_channels=4,
        n_bag_peak_feats=12,
        use_tanimoto=True,
        use_substructure_consensus=True,
        use_prior_set_context=True,
        use_bayesian_fusion=True,
        c3_prior_col_idx=expected_c3_idx + 1,
    )
    dst_model = FactorizedTabMSetRanker(
        n_spec=len(meta["spec_cols"]),
        n_prior=len(meta["prior_cols"]),
        n_engines=len(meta["core_engine_cols"]),
        monotone_prior_idx=meta["monotone_prior_idx"],
        monotone_all_idx=meta["monotone_all_idx"],
        cfg=dst_cfg_mismatch,
    )
    assert dst_model.fusion_head is not None
    orig_fusion_w = dst_model.fusion_head.gate_mlp[0].weight.clone()
    n_loaded, n_skipped = mod._load_warm_start_state(
        dst_model,
        out_dir / "fold0.pt",
        spec_cols=meta["spec_cols"],
        prior_cols=meta["prior_cols"],
        core_engine_cols=meta["core_engine_cols"],
    )
    assert n_loaded > 0 and n_skipped > 0
    assert torch.equal(dst_model.fusion_head.gate_mlp[0].weight, orig_fusion_w)
    assert torch.equal(dst_model.isomer_blocks[0].qkv.weight, st0["isomer_blocks.0.qkv.weight"])

    ckpt_sub_off = copy.deepcopy(ckpt0)
    ckpt_sub_off["cfg"]["use_substructure_consensus"] = False
    ckpt_sub_off["cfg"]["use_prior_set_context"] = False
    ckpt_sub_off_path = tmp_path / "fold0_sub_off.pt"
    torch.save(ckpt_sub_off, ckpt_sub_off_path)

    dst_cfg_v6 = SetRankConfig(
        d_model=16,
        d_prior=16,
        d_peak=8,
        n_peak_heads=2,
        k_ens=2,
        top_k=8,
        use_peaks=True,
        n_peak_channels=4,
        n_ref_peak_channels=4,
        n_bag_peak_feats=12,
        use_tanimoto=True,
        use_substructure_consensus=True,
        use_prior_set_context=True,
        use_bayesian_fusion=True,
        c3_prior_col_idx=expected_c3_idx,
    )
    dst_model_v6 = FactorizedTabMSetRanker(
        n_spec=len(meta["spec_cols"]),
        n_prior=len(meta["prior_cols"]),
        n_engines=len(meta["core_engine_cols"]),
        monotone_prior_idx=meta["monotone_prior_idx"],
        monotone_all_idx=meta["monotone_all_idx"],
        cfg=dst_cfg_v6,
    )
    assert dst_model_v6.substruct_norm is not None
    assert dst_model_v6.substruct_proj is not None
    assert dst_model_v6.prior_tower.ctx_norm is not None
    assert dst_model_v6.prior_tower.ctx_proj is not None
    assert dst_model_v6.fusion_head is not None
    with torch.no_grad():
        dst_model_v6.substruct_norm.weight.fill_(2.5)
        dst_model_v6.substruct_proj.weight.fill_(0.25)
        dst_model_v6.prior_tower.ctx_norm.weight.fill_(3.5)
        dst_model_v6.prior_tower.ctx_proj.weight.fill_(0.35)
    orig_sub_norm = dst_model_v6.substruct_norm.weight.clone()
    orig_sub_proj = dst_model_v6.substruct_proj.weight.clone()
    orig_ctx_norm = dst_model_v6.prior_tower.ctx_norm.weight.clone()
    orig_ctx_proj = dst_model_v6.prior_tower.ctx_proj.weight.clone()
    mod._load_warm_start_state(
        dst_model_v6,
        ckpt_sub_off_path,
        spec_cols=meta["spec_cols"],
        prior_cols=meta["prior_cols"],
        core_engine_cols=meta["core_engine_cols"],
    )
    assert torch.equal(dst_model_v6.substruct_norm.weight, orig_sub_norm)
    assert torch.equal(dst_model_v6.substruct_proj.weight, orig_sub_proj)
    assert torch.equal(dst_model_v6.prior_tower.ctx_norm.weight, orig_ctx_norm)
    assert torch.equal(dst_model_v6.prior_tower.ctx_proj.weight, orig_ctx_proj)
    assert torch.equal(dst_model_v6.fusion_head.gate_mlp[0].weight, st0["fusion_head.gate_mlp.0.weight"])
