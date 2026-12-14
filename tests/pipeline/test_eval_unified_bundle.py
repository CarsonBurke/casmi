from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import bench_f0, panel
from casmi.pipeline.crossfit.inference import PredictionResult, ReferenceMask
from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts/crossfit/eval_unified_bundle.py"
SCOREBOARD_PATH = Path(__file__).resolve().parents[2] / "scripts/crossfit/scoreboard.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_eval_mod():
    return _load_module("eval_unified_bundle_cli", SCRIPT_PATH)


def _load_scoreboard_mod():
    return _load_module("scoreboard_cli_for_eval_test", SCOREBOARD_PATH)


def _build_synthetic_panel_fixture(tmp_path: Path) -> dict[str, Path]:
    panel_dir = tmp_path / "panel_s2"
    queries_dir = tmp_path / "panel_s2_queries"
    runs_dir = tmp_path / "runs_panel_s2"
    c2_dir = runs_dir / "c2_np_bench_f0"
    ext_dir = runs_dir / "ext_bench_f0"
    panel_dir.mkdir(parents=True)
    queries_dir.mkdir(parents=True)
    c2_dir.mkdir(parents=True)
    ext_dir.mkdir(parents=True)

    struct_path = tmp_path / "structures.parquet"
    pl.DataFrame(
        {
            "mol_id": pl.Series([10, 11, 20, 30, 40, 50, 99], dtype=pl.UInt32),
            "key": [
                "KEY_C1_SELF",
                "KEY_C1_PARTNER",
                "KEY_C2_B0",
                "KEY_C3_B1",
                "KEY_C2_F1",
                "KEY_C1_COPY_OTHER",
                "KEY_C2_COPY_OTHER",
            ],
            "train_ik14s": [
                ["KEY_C1_PARTNER"],
                ["KEY_C1_SELF"],
                ["KEY_C2_B0_ALT"],
                [],
                [],
                ["KEY_C1_COPY_OTHER_ALT"],
                ["KEY_C2_COPY_OTHER_ALT"],
            ],
        }
    ).write_parquet(struct_path)

    staged = pl.DataFrame(
        {
            "bag": pl.Series([0, 1, 2, 3], dtype=pl.UInt32),
            "mol_id": pl.Series([10, 20, 30, 40], dtype=pl.UInt32),
            "domain": ["timstof", "orbitrap", "qtof", "timstof"],
            "key": ["KEY_C1_SELF", "KEY_C2_B0", "KEY_C3_B1", "KEY_C2_F1"],
            "cell": ["class1|np", "class2|np", "class3|np", "class2|np"],
            "paired": [True, False, False, False],
            "stratum": ["c1", "c2", "c3", "c2"],
            "design_weight": [1.0, 1.0, 1.0, 1.0],
            "population": ["p", "p", "p", "p"],
            "timstof_bag": pl.Series([0, 0, 0, 0], dtype=pl.UInt32),
            "molecule_id": ["m_f0_b0_c1", "m_f0_b0_c2", "m_f0_b1_c3", "m_f1_b1_c2"],
            "batch": pl.Series([0, 0, 1, 1], dtype=pl.Int64),
            "cluster": pl.Series([100, 101, 102, 103], dtype=pl.UInt32),
            "fold": pl.Series([0, 0, 0, 1], dtype=pl.Int8),
            "buffer": pl.Series([0, 0, 0, 0], dtype=pl.UInt8),
        }
    )
    staged.write_parquet(panel_dir / "staged_bags.parquet")

    removal = pl.DataFrame(
        {
            "bag": pl.Series([0, 1, 2, 3], dtype=pl.UInt32),
            "class": pl.Series([1, 2, 3, 2], dtype=pl.Int8),
            "molecules": pl.Series([[10, 11], [20], [30], [40]], dtype=pl.List(pl.UInt32)),
            "copy_molecules": pl.Series([[10, 50], [99], [], []], dtype=pl.List(pl.UInt32)),
        }
    )
    removal.write_parquet(panel_dir / "removal.parquet")

    rbb = pl.DataFrame(
        {
            "batch": pl.Series([0, 1], dtype=pl.Int64),
            "remove_rows": pl.Series([[101, 102], [201]], dtype=pl.List(pl.UInt32)),
            "remove_rows_all": pl.Series([[101, 102, 103, 104], [201, 202]], dtype=pl.List(pl.UInt32)),
            "remove_molecules": pl.Series([[20, 50], [30, 40]], dtype=pl.List(pl.UInt32)),
            "remove_molecules_all": pl.Series([[10, 11, 20], [30, 40]], dtype=pl.List(pl.UInt32)),
        }
    )
    rbb.write_parquet(panel_dir / "removal_by_batch.parquet")

    for b_id, mids in ((0, ["m_f0_b0_c1", "m_f0_b0_c2"]), (1, ["m_f0_b1_c3", "m_f1_b1_c2"])):
        b_dir = queries_dir / f"batch{b_id:02d}"
        b_dir.mkdir(parents=True)
        pl.DataFrame(
            {
                "molecule_id": mids,
                "spectrum_id": [f"s_{m}" for m in mids],
                "precursor_mz": [300.1] * len(mids),
                "adduct": ["[M+H]+"] * len(mids),
                "ionization_mode": ["positive"] * len(mids),
                "ms2_mzs": [[100.0, 200.0]] * len(mids),
                "ms2_normalized_intensities": [[0.5, 1.0]] * len(mids),
            }
        ).write_parquet(b_dir / "test.parquet")

    pl.DataFrame(
        {
            "bag": pl.Series([1000, 1001, 1002], dtype=pl.UInt32),
            "molecule_id": ["m_c2_0", "m_c2_1", "m_c2_2"],
            "key": ["KC2_0", "KC2_1", "KC2_2"],
            "cluster": pl.Series([1, 2, 3], dtype=pl.UInt32),
            "lit_bin": ["le10", "11_100", "gt1000"],
            "domain": ["orbitrap", "qtof", "orbitrap"],
        }
    ).write_parquet(c2_dir / "bags.parquet")
    pl.DataFrame(
        {
            "molecule_id": ["m_c2_0", "m_c2_1", "m_c2_2"],
            "precursor_mz": [310.1, 320.1, 330.1],
            "adduct": ["[M+H]+", "[M+H]+", "[M-H]-"],
            "ionization_mode": ["positive", "positive", "negative"],
            "ms2_mzs": [[101.0], [102.0], [103.0]],
            "ms2_normalized_intensities": [[1.0], [1.0], [1.0]],
        }
    ).write_parquet(c2_dir / "test.parquet")
    np.save(c2_dir / "remove_rows_all.npy", np.array([501, 502], dtype=np.int64))

    pl.DataFrame(
        {
            "bag": pl.Series([2000, 2001], dtype=pl.UInt32),
            "molecule_id": ["m_ext_0", "m_ext_1"],
            "key": ["KEXT_0", "KEXT_1"],
            "cluster": pl.Series([10, 11], dtype=pl.UInt32),
            "domain": ["timstof", "orbitrap"],
        }
    ).write_parquet(ext_dir / "bags.parquet")
    pl.DataFrame(
        {
            "molecule_id": ["m_ext_0", "m_ext_1"],
            "precursor_mz": [410.1, 420.1],
            "adduct": ["[M+H]+", "[M-H]-"],
            "ionization_mode": ["positive", "negative"],
            "ms2_mzs": [[150.0], [160.0]],
            "ms2_normalized_intensities": [[1.0], [1.0]],
        }
    ).write_parquet(ext_dir / "test.parquet")
    np.save(ext_dir / "remove_rows_all.npy", np.array([601], dtype=np.int64))

    bundle_dir = tmp_path / "bundle"
    art_dir = bundle_dir / "artifacts"
    art_dir.mkdir(parents=True)
    PipelineConfig(stage1_kind="bag", alpha_prior=0.75, ppm=10.0).save(art_dir / PIPELINE_CONFIG_NAME)

    return {
        "panel_dir": panel_dir,
        "queries_dir": queries_dir,
        "runs_dir": runs_dir,
        "c2_dir": c2_dir,
        "ext_dir": ext_dir,
        "struct_path": struct_path,
        "bundle_dir": bundle_dir,
    }


def test_panel_batch_masks_copy_molecules_and_class1_self_subtraction(tmp_path):
    mod = _load_eval_mod()
    fx = _build_synthetic_panel_fixture(tmp_path)

    batches_cls, bags_f0 = mod.load_panel_batches(
        fold=0,
        arm="class",
        panel_dir=fx["panel_dir"],
        queries_dir=fx["queries_dir"],
        struct_path=fx["struct_path"],
    )
    assert bags_f0["molecule_id"].to_list() == ["m_f0_b0_c1", "m_f0_b0_c2", "m_f0_b1_c3"]
    assert [b_id for b_id, _, _ in batches_cls] == [0, 1]

    b0_id, b0_df, b0_mask = batches_cls[0]
    assert b0_id == 0
    assert sorted(b0_df["molecule_id"].to_list()) == ["m_f0_b0_c1", "m_f0_b0_c2"]
    assert isinstance(b0_mask, ReferenceMask)
    assert np.array_equal(b0_mask.removed_rows, np.array([101, 102], dtype=np.int64))
    assert b0_mask.removed_keys is not None
    assert "KEY_C1_SELF" not in b0_mask.removed_keys
    assert "KEY_C1_PARTNER" not in b0_mask.removed_keys
    assert "KEY_C1_COPY_OTHER" in b0_mask.removed_keys
    assert "KEY_C1_COPY_OTHER_ALT" in b0_mask.removed_keys
    assert "KEY_C2_B0" in b0_mask.removed_keys
    assert "KEY_C2_B0_ALT" in b0_mask.removed_keys
    assert "KEY_C2_COPY_OTHER" in b0_mask.removed_keys
    assert "KEY_C2_COPY_OTHER_ALT" in b0_mask.removed_keys

    b1_id, b1_df, b1_mask = batches_cls[1]
    assert b1_id == 1
    assert b1_df["molecule_id"].to_list() == ["m_f0_b1_c3"]
    assert isinstance(b1_mask, ReferenceMask)
    assert np.array_equal(b1_mask.removed_rows, np.array([201], dtype=np.int64))
    assert b1_mask.removed_keys is not None
    assert "KEY_C3_B1" in b1_mask.removed_keys
    assert "KEY_C2_F1" in b1_mask.removed_keys
    assert "KEY_C1_SELF" not in b1_mask.removed_keys

    batches_all, _ = mod.load_panel_batches(
        fold=0,
        arm="all",
        panel_dir=fx["panel_dir"],
        queries_dir=fx["queries_dir"],
        struct_path=fx["struct_path"],
    )
    _, _, b0_all_mask = batches_all[0]
    assert isinstance(b0_all_mask, ReferenceMask)
    assert np.array_equal(b0_all_mask.removed_rows, np.array([101, 102, 103, 104], dtype=np.int64))
    assert b0_all_mask.removed_keys is not None
    assert "KEY_C1_SELF" in b0_all_mask.removed_keys
    assert "KEY_C1_PARTNER" in b0_all_mask.removed_keys
    assert "KEY_C1_COPY_OTHER" in b0_all_mask.removed_keys
    assert "KEY_C2_COPY_OTHER" in b0_all_mask.removed_keys

    batches_f1, bags_f1 = mod.load_panel_batches(
        fold=1,
        arm="class",
        panel_dir=fx["panel_dir"],
        queries_dir=fx["queries_dir"],
        struct_path=fx["struct_path"],
    )
    assert bags_f1["molecule_id"].to_list() == ["m_f1_b1_c2"]
    assert [b_id for b_id, _, _ in batches_f1] == [1]
    assert batches_f1[0][1]["molecule_id"].to_list() == ["m_f1_b1_c2"]


def test_predictions_to_issued_exact_schema_and_truncation():
    mod = _load_eval_mod()
    long_keys = [f"K{i:02d}" for i in range(MAX_RANK + 5)]
    long_smis = ["C" * (i + 1) for i in range(MAX_RANK + 5)]
    df = mod.predictions_to_issued(
        {"m_b": ["KB0", "KB1"], "m_a": long_keys},
        {"m_b": ["CCO"], "m_a": long_smis},
    )
    assert df.columns == ["molecule_id", "rank", "key", "smiles"]
    assert df.schema == {
        "molecule_id": pl.String,
        "rank": pl.Int32,
        "key": pl.String,
        "smiles": pl.String,
    }
    assert df.filter(pl.col("molecule_id") == "m_a").height == MAX_RANK
    assert df["molecule_id"].to_list()[:2] == ["m_a", "m_a"]
    mb = df.filter(pl.col("molecule_id") == "m_b")
    assert mb["rank"].to_list() == [0, 1]
    assert mb["key"].to_list() == ["KB0", "KB1"]
    assert mb["smiles"].to_list() == ["CCO", ""]


def test_override_json_applies_and_validates():
    mod = _load_eval_mod()
    base = PipelineConfig(stage1_kind="bag", alpha_prior=0.75, ppm=10.0, iso_tta_ppm=(0.0,))
    same, parsed_none = mod.apply_config_overrides(base, None)
    assert same == base
    assert parsed_none is None

    updated, parsed = mod.apply_config_overrides(
        base,
        '{"alpha_prior": 0.0, "ppm": 15.0, "iso_tta_ppm": [-2.0, 0.0, 2.0]}',
    )
    assert parsed == {"alpha_prior": 0.0, "ppm": 15.0, "iso_tta_ppm": [-2.0, 0.0, 2.0]}
    assert updated.alpha_prior == 0.0
    assert updated.ppm == 15.0
    assert updated.iso_tta_ppm == (-2.0, 0.0, 2.0)
    assert updated.stage1_kind == "bag"

    with pytest.raises(ValueError, match="unknown PipelineConfig fields"):
        mod.apply_config_overrides(base, '{"nonexistent_field": 1}')
    with pytest.raises(ValueError, match="ppm must be > 0.0"):
        mod.apply_config_overrides(base, '{"ppm": -1.0}')
    with pytest.raises(ValueError, match="JSON object"):
        mod.apply_config_overrides(base, "[1, 2, 3]")


def test_smoke_limit_isolates_outputs_under_smoke_dir(tmp_path, monkeypatch):
    mod = _load_eval_mod()
    fx = _build_synthetic_panel_fixture(tmp_path)
    monkeypatch.setattr(bench_f0, "C2_BENCH_DIR", fx["c2_dir"])
    monkeypatch.setattr(bench_f0, "EXT_BENCH_DIR", fx["ext_dir"])

    def fake_predict(df, assets, cfg, *, mask=None, strict=True):
        mids = sorted(df["molecule_id"].unique().to_list())
        return PredictionResult(
            ranked_smiles={m: ["CCO", "COC"] for m in mids},
            ranked_keys={m: [f"K_{m}_0", f"K_{m}_1"] for m in mids},
            report={
                "n_queries": len(mids),
                "n_fallbacks": 0,
                "elapsed_s": 0.05,
                "cuda_peak_alloc_mb": 128.0,
                "cuda_peak_reserved_mb": 256.0,
                "resolved_electron_shift": False,
                "amp_dtype": "bfloat16",
                "stage1_kind": cfg.stage1_kind,
            },
        )

    summary = mod.evaluate_bundle(
        bundle=fx["bundle_dir"],
        static_root=tmp_path,
        tag="smoke_tag",
        fold=0,
        benches=("panel", "c2", "ext"),
        arms=("class", "all"),
        limit=1,
        runs_dir=fx["runs_dir"],
        panel_dir=fx["panel_dir"],
        queries_dir=fx["queries_dir"],
        struct_path=fx["struct_path"],
        c2_bench_dir=fx["c2_dir"],
        ext_bench_dir=fx["ext_dir"],
        assets=object(),
        predict_fn=fake_predict,
    )

    smoke_root = fx["runs_dir"] / "_smoke" / "smoke_tag"
    assert summary["smoke"] is True
    assert summary["limit"] == 1
    assert (smoke_root / "full__class.parquet").is_file()
    assert (smoke_root / "full__all.parquet").is_file()
    assert (smoke_root / "c2_np_bench_f0.parquet").is_file()
    assert (smoke_root / "ext_bench_f0.parquet").is_file()
    assert (smoke_root / "summary.json").is_file()

    assert not (fx["runs_dir"] / "smoke_tag").exists()
    assert not (fx["c2_dir"] / "issued").exists()
    assert not (fx["ext_dir"] / "issued").exists()

    assert pl.read_parquet(smoke_root / "full__class.parquet")["molecule_id"].n_unique() == 1
    assert pl.read_parquet(smoke_root / "c2_np_bench_f0.parquet")["molecule_id"].n_unique() == 1
    assert pl.read_parquet(smoke_root / "ext_bench_f0.parquet")["molecule_id"].n_unique() == 1

    with pytest.raises(ValueError, match="--limit"):
        mod.evaluate_bundle(
            bundle=fx["bundle_dir"],
            static_root=tmp_path,
            tag="bad_limit",
            limit=0,
            assets=object(),
            predict_fn=fake_predict,
        )


def test_end_to_end_cli_mocked_predict_panel_c2_ext_and_scoreboard_compat(tmp_path, monkeypatch):
    mod = _load_eval_mod()
    sb = _load_scoreboard_mod()
    fx = _build_synthetic_panel_fixture(tmp_path)

    monkeypatch.setattr(panel, "PANEL", fx["panel_dir"])
    monkeypatch.setattr(panel, "QUERIES", fx["queries_dir"])
    monkeypatch.setattr(panel, "RUNS", fx["runs_dir"])
    monkeypatch.setattr(bench_f0, "C2_BENCH_DIR", fx["c2_dir"])
    monkeypatch.setattr(bench_f0, "EXT_BENCH_DIR", fx["ext_dir"])
    monkeypatch.setattr(mod, "_load_panel_bags_table", lambda _p: pl.read_parquet(fx["panel_dir"] / "staged_bags.parquet").join(
        pl.read_parquet(fx["panel_dir"] / "removal.parquet", columns=["bag", "class"]), on="bag", validate="1:1"
    ))
    real_removed_keys = mod.perturb.removed_keys_for_bags
    monkeypatch.setattr(
        mod.perturb,
        "removed_keys_for_bags",
        lambda bags_df, arm="all", *, struct_path=None: real_removed_keys(
            bags_df,
            arm=arm,
            struct_path=fx["struct_path"] if struct_path is None else struct_path,
        ),
    )

    loaded_calls: list[tuple[Path, Path, PipelineConfig, str, bool]] = []

    def fake_load(bundle, static_root, cfg, device_name="auto", strict=False):
        loaded_calls.append((Path(bundle), Path(static_root), cfg, device_name, strict))
        return object()

    monkeypatch.setattr(mod.InferenceAssets, "load", staticmethod(fake_load))

    predict_calls: list[dict] = []
    truth_keys = {
        "m_f0_b0_c1": "KEY_C1_SELF",
        "m_f0_b0_c2": "KEY_C2_B0",
        "m_f0_b1_c3": "KEY_C3_B1",
        "m_c2_0": "KC2_0",
        "m_c2_1": "KC2_1",
        "m_c2_2": "KC2_2",
        "m_ext_0": "KEXT_0",
        "m_ext_1": "KEXT_1",
    }

    def fake_predict(df, assets, cfg, *, mask=None, strict=True):
        mids = sorted(df["molecule_id"].unique().to_list())
        predict_calls.append(
            {
                "mids": mids,
                "mask": mask,
                "cfg": cfg,
                "strict": strict,
            }
        )
        rk: dict[str, list[str]] = {}
        rs: dict[str, list[str]] = {}
        for m in mids:
            tk = truth_keys[m]
            is_masked = mask is not None and mask.removed_keys is not None and tk in mask.removed_keys
            if m == "m_f0_b0_c1" and not is_masked:
                rk[m] = [tk, "ALT_KEY"]
                rs[m] = ["", ""]
            else:
                rk[m] = [f"PRED_{m}", tk]
                rs[m] = ["", ""]
        return PredictionResult(
            ranked_smiles=rs,
            ranked_keys=rk,
            report={
                "schema": cfg.schema,
                "stage1_kind": cfg.stage1_kind,
                "n_queries": len(mids),
                "n_fallbacks": 1 if "m_ext_0" in mids else 0,
                "deadline_degraded_queries": 0,
                "elapsed_s": 0.25,
                "cuda_peak_alloc_mb": 512.5 if "m_c2_0" in mids else 300.0,
                "cuda_peak_reserved_mb": 1024.0 if "m_c2_0" in mids else 640.0,
                "resolved_electron_shift": "m_f0_b1_c3" in mids,
                "amp_dtype": "bfloat16",
                "has_isophys": True,
                "n_bag_models": 2,
                "n_iso_models": 1,
                "errors": [],
            },
        )

    monkeypatch.setattr(mod, "predict_dataframe", fake_predict)

    rc = mod.main(
        [
            "--bundle",
            str(fx["bundle_dir"]),
            "--static-root",
            str(tmp_path),
            "--tag",
            "unified_test_v1",
            "--fold",
            "0",
            "--benches",
            "panel,c2,ext",
            "--arms",
            "class,all",
            "--device",
            "cpu",
            "--no-strict",
            "--override-json",
            '{"alpha_prior": 0.0, "ppm": 15.0}',
        ]
    )
    assert rc == 0

    assert len(loaded_calls) == 1
    b_p, s_p, l_cfg, l_dev, l_strict = loaded_calls[0]
    assert b_p == fx["bundle_dir"]
    assert s_p == tmp_path
    assert l_cfg.alpha_prior == 0.0
    assert l_cfg.ppm == 15.0
    assert l_dev == "cpu"
    assert l_strict is False

    assert len(predict_calls) == 6
    assert all(c["strict"] is False for c in predict_calls)
    assert all(c["cfg"].alpha_prior == 0.0 and c["cfg"].ppm == 15.0 for c in predict_calls)

    out_dir = fx["runs_dir"] / "unified_test_v1"
    p_cls = out_dir / "full__class.parquet"
    p_all = out_dir / "full__all.parquet"
    p_c2 = fx["c2_dir"] / "issued" / "unified_test_v1.parquet"
    p_ext = fx["ext_dir"] / "issued" / "unified_test_v1.parquet"
    p_sum = out_dir / "summary.json"
    for p in (p_cls, p_all, p_c2, p_ext, p_sum):
        assert p.is_file(), f"missing {p}"

    for p in (p_cls, p_all, p_c2, p_ext):
        df_i = pl.read_parquet(p)
        assert df_i.columns == ["molecule_id", "rank", "key", "smiles"]
        assert df_i.schema == {
            "molecule_id": pl.String,
            "rank": pl.Int32,
            "key": pl.String,
            "smiles": pl.String,
        }

    flags = sb.audit_issued_files(
        {"panel_issued": {"class": str(p_cls), "all": str(p_all)}},
        {"m_f0_b0_c1", "m_f0_b0_c2", "m_f0_b1_c3"},
    )
    assert flags == []

    c2_map, ext_map, _ = sb._discover_bench_files([], [], [], auto_discover=True)
    assert c2_map == {"unified_test_v1": p_c2}
    assert ext_map == {"unified_test_v1": p_ext}
    c2_judged = bench_f0.judge_c2_np_bench(p_c2, bench_dir=fx["c2_dir"], draws=20)
    ext_judged = bench_f0.judge_ext_bench(p_ext, bench_dir=fx["ext_dir"], draws=20)
    assert c2_judged["flags"] == []
    assert ext_judged["flags"] == []
    assert c2_judged["overall"]["rr"] == pytest.approx(0.5)
    assert ext_judged["overall"]["rr"] == pytest.approx(0.5)

    summary = json.loads(p_sum.read_text(encoding="utf-8"))
    assert summary["tag"] == "unified_test_v1"
    assert summary["fold"] == 0
    assert summary["smoke"] is False
    assert summary["strict"] is False
    assert summary["override_json"] == {"alpha_prior": 0.0, "ppm": 15.0}
    assert summary["n_queries"] == 11
    assert summary["n_fallbacks"] == 1
    assert summary["cuda_peak_alloc_mb"] == 512.5
    assert summary["cuda_peak_reserved_mb"] == 1024.0
    assert summary["ms_per_query"] is not None
    assert summary["elapsed_s"] >= 0.0
    assert summary["report"]["has_isophys"] is True
    assert summary["report"]["n_bag_models"] == 2
    assert summary["report"]["resolved_electron_shift"] is True
    assert sorted(summary["runs"].keys()) == [
        "c2_np_bench_f0",
        "ext_bench_f0",
        "panel__all",
        "panel__class",
    ]


def test_cli_arg_parsing_and_bundle_resolution(tmp_path):
    mod = _load_eval_mod()
    parser = mod.build_parser()
    a_default = parser.parse_args(["--bundle", str(tmp_path), "--tag", "t0"])
    assert a_default.strict is True
    assert a_default.fold == 0
    assert a_default.benches is None
    assert mod.resolve_default_benches(a_default.benches, a_default.fold) == ("panel", "c2", "ext")
    assert mod.resolve_default_benches(None, 1) == ("panel",)
    assert a_default.arms == "class,all"
    assert a_default.device == "auto"
    assert a_default.static_root == Path("data")
    assert a_default.limit is None
    assert a_default.out_dir is None
    assert a_default.override_json is None

    a_nostrict = parser.parse_args(["--bundle", str(tmp_path), "--tag", "t0", "--no-strict"])
    assert a_nostrict.strict is False

    assert mod.parse_csv_subset("panel, c2, panel", mod.VALID_BENCHES, "--benches") == ("panel", "c2")
    with pytest.raises(ValueError, match="unknown --benches"):
        mod.parse_csv_subset("panel,bogus", mod.VALID_BENCHES, "--benches")
    with pytest.raises(ValueError, match="invalid --tag"):
        mod._validate_tag("../bad")

    art = tmp_path / "rel" / "artifacts"
    art.mkdir(parents=True)
    cfg_p = art / PIPELINE_CONFIG_NAME
    PipelineConfig().save(cfg_p)
    assert mod.resolve_bundle_paths(tmp_path / "rel") == (tmp_path / "rel", cfg_p)
    assert mod.resolve_bundle_paths(art) == (tmp_path / "rel", cfg_p)
    custom_cfg = tmp_path / "custom.json"
    assert mod.resolve_bundle_paths(tmp_path / "rel", config_path=custom_cfg) == (tmp_path / "rel", custom_cfg)


def test_fold_nonzero_defaults_to_panel_and_rejects_f0_benches(tmp_path, monkeypatch):
    mod = _load_eval_mod()
    fx = _build_synthetic_panel_fixture(tmp_path)

    load_called = False

    def fail_if_loaded(*args, **kwargs):
        nonlocal load_called
        load_called = True
        raise AssertionError("InferenceAssets.load should not be called for invalid fold/bench combination")

    monkeypatch.setattr(mod.InferenceAssets, "load", staticmethod(fail_if_loaded))

    with pytest.raises(ValueError, match="Fold-0 only"):
        mod.evaluate_bundle(
            bundle=fx["bundle_dir"],
            static_root=tmp_path,
            tag="f1_bad_c2",
            fold=1,
            benches=("panel", "c2"),
        )
    assert load_called is False

    with pytest.raises(ValueError, match="Fold-0 only"):
        mod.evaluate_bundle(
            bundle=fx["bundle_dir"],
            static_root=tmp_path,
            tag="f1_bad_ext",
            fold=1,
            benches=("ext",),
        )
    assert load_called is False

    with pytest.raises(ValueError, match="Fold-0 only"):
        mod.main(
            [
                "--bundle",
                str(fx["bundle_dir"]),
                "--static-root",
                str(tmp_path),
                "--tag",
                "f1_cli_bad",
                "--fold",
                "1",
                "--benches",
                "c2",
            ]
        )

    def fake_predict(df, assets, cfg, *, mask=None, strict=True):
        mids = sorted(df["molecule_id"].unique().to_list())
        return PredictionResult(
            ranked_smiles={m: ["CCO"] for m in mids},
            ranked_keys={m: [f"K_{m}"] for m in mids},
            report={"n_queries": len(mids), "n_fallbacks": 0, "elapsed_s": 0.02},
        )

    summary = mod.evaluate_bundle(
        bundle=fx["bundle_dir"],
        static_root=tmp_path,
        tag="f1_default_panel_only",
        fold=1,
        benches=None,
        runs_dir=fx["runs_dir"],
        panel_dir=fx["panel_dir"],
        queries_dir=fx["queries_dir"],
        struct_path=fx["struct_path"],
        assets=object(),
        predict_fn=fake_predict,
    )
    assert summary["fold"] == 1
    assert summary["benches"] == ["panel"]
    assert sorted(summary["runs"].keys()) == ["panel__all", "panel__class"]
    out_f1 = fx["runs_dir"] / "f1_default_panel_only"
    assert pl.read_parquet(out_f1 / "full__class.parquet")["molecule_id"].to_list() == ["m_f1_b1_c2"]
    assert not (fx["c2_dir"] / "issued").exists()
    assert not (fx["ext_dir"] / "issued").exists()


def test_out_dir_isolates_c2_and_ext_from_global_issued(tmp_path):
    mod = _load_eval_mod()
    fx = _build_synthetic_panel_fixture(tmp_path)
    custom_out = tmp_path / "isolated_ablation_out"

    resolved = mod.resolve_output_paths(
        tag="ablation_tag",
        benches=("panel", "c2", "ext"),
        arms=("class", "all"),
        limit=None,
        out_dir=custom_out,
        runs_dir=fx["runs_dir"],
        c2_bench_dir=fx["c2_dir"],
        ext_bench_dir=fx["ext_dir"],
    )
    assert resolved["panel_dir"] == custom_out
    assert resolved["summary"] == custom_out / "summary.json"
    assert resolved["panel__class"] == custom_out / "full__class.parquet"
    assert resolved["panel__all"] == custom_out / "full__all.parquet"
    assert resolved["c2_np_bench_f0"] == custom_out / "c2_np_bench_f0.parquet"
    assert resolved["ext_bench_f0"] == custom_out / "ext_bench_f0.parquet"

    def fake_predict(df, assets, cfg, *, mask=None, strict=True):
        mids = sorted(df["molecule_id"].unique().to_list())
        return PredictionResult(
            ranked_smiles={m: ["CCO"] for m in mids},
            ranked_keys={m: [f"K_{m}"] for m in mids},
            report={"n_queries": len(mids), "n_fallbacks": 0, "elapsed_s": 0.01},
        )

    summary = mod.evaluate_bundle(
        bundle=fx["bundle_dir"],
        static_root=tmp_path,
        tag="ablation_tag",
        fold=0,
        benches=("panel", "c2", "ext"),
        arms=("class", "all"),
        out_dir=custom_out,
        runs_dir=fx["runs_dir"],
        panel_dir=fx["panel_dir"],
        queries_dir=fx["queries_dir"],
        struct_path=fx["struct_path"],
        c2_bench_dir=fx["c2_dir"],
        ext_bench_dir=fx["ext_dir"],
        assets=object(),
        predict_fn=fake_predict,
    )
    assert summary["smoke"] is False
    assert (custom_out / "full__class.parquet").is_file()
    assert (custom_out / "full__all.parquet").is_file()
    assert (custom_out / "c2_np_bench_f0.parquet").is_file()
    assert (custom_out / "ext_bench_f0.parquet").is_file()
    assert (custom_out / "summary.json").is_file()
    assert not (fx["runs_dir"] / "ablation_tag").exists()
    assert not (fx["c2_dir"] / "issued").exists()
    assert not (fx["ext_dir"] / "issued").exists()


def test_c2_and_ext_honor_custom_bench_dirs_and_eff_struct_aliases(tmp_path, monkeypatch):
    mod = _load_eval_mod()
    fx = _build_synthetic_panel_fixture(tmp_path)

    custom_static = tmp_path / "alt_static"
    corpus_dir = custom_static / "corpus"
    corpus_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "mol_id": pl.Series([500, 501, 600], dtype=pl.UInt32),
            "key": ["KC2_0", "KC2_0_PARTNER", "KEXT_1"],
            "train_ik14s": [
                ["KC2_0_ALIAS", "KC2_0_PARTNER"],
                ["KC2_0"],
                ["KEXT_1_ALIAS"],
            ],
        }
    ).write_parquet(corpus_dir / "structures.parquet")

    monkeypatch.setattr(mod, "ROOT", tmp_path / "empty_worktree_root")
    monkeypatch.setattr(bench_f0, "C2_BENCH_DIR", tmp_path / "nonexistent_c2")
    monkeypatch.setattr(bench_f0, "EXT_BENCH_DIR", tmp_path / "nonexistent_ext")

    seen_masks: dict[str, set[str]] = {}

    def fake_predict(df, assets, cfg, *, mask=None, strict=True):
        mids = sorted(df["molecule_id"].unique().to_list())
        tag_k = "c2" if mids[0].startswith("m_c2_") else "ext"
        seen_masks[tag_k] = set(mask.removed_keys or ()) if mask is not None else set()
        return PredictionResult(
            ranked_smiles={m: ["CCO"] for m in mids},
            ranked_keys={m: [f"K_{m}"] for m in mids},
            report={"n_queries": len(mids), "n_fallbacks": 0, "elapsed_s": 0.01},
        )

    mod.evaluate_bundle(
        bundle=fx["bundle_dir"],
        static_root=custom_static,
        tag="alias_check",
        fold=0,
        benches=("c2", "ext"),
        limit=1,
        runs_dir=fx["runs_dir"],
        c2_bench_dir=fx["c2_dir"],
        ext_bench_dir=fx["ext_dir"],
        assets=object(),
        predict_fn=fake_predict,
    )

    assert "KC2_0" in seen_masks["c2"]
    assert "KC2_0_ALIAS" in seen_masks["c2"]
    assert "KC2_0_PARTNER" in seen_masks["c2"]
    assert "KEXT_0" in seen_masks["ext"]
    assert "KEXT_1" in seen_masks["ext"]
    assert "KEXT_1_ALIAS" in seen_masks["ext"]


def test_load_panel_batches_reads_structures_once_per_call(tmp_path: Path, monkeypatch) -> None:
    mod = _load_eval_mod()
    fx = _build_synthetic_panel_fixture(tmp_path)
    mod._STRUCT_KEY_MAPS_CACHE.clear()
    struct_reads = 0
    real_read = pl.read_parquet

    def _spy_read(source, *args, **kwargs):
        nonlocal struct_reads
        if Path(source) == fx["struct_path"]:
            struct_reads += 1
        return real_read(source, *args, **kwargs)

    monkeypatch.setattr(mod.pl, "read_parquet", _spy_read)
    batches_1, _ = mod.load_panel_batches(
        fold=0,
        arm="class",
        panel_dir=fx["panel_dir"],
        queries_dir=fx["queries_dir"],
        struct_path=fx["struct_path"],
    )
    assert struct_reads == 1
    batches_2, _ = mod.load_panel_batches(
        fold=0,
        arm="all",
        panel_dir=fx["panel_dir"],
        queries_dir=fx["queries_dir"],
        struct_path=fx["struct_path"],
    )
    assert struct_reads == 1
    assert len(batches_1) == 2 and len(batches_2) == 2
