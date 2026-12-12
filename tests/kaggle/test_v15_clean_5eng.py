"""Unit & contract tests for `v15-clean-5eng` (Clean 5-Engine Flagship Kaggle serving)."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from casmi.chem import metric_keys as chem_metric_keys  # noqa: E402
from casmi.v15_clean.serve import (  # noqa: E402
    CLEAN_DB_PRIOR_COLS,
    FALLBACK_SMILES_POOL,
    FORBIDDEN_V15_COLS,
    _batch_tanimoto_u64,
    _decode_ik14,
    _pack_morgan_u64_from_smiles,
    assert_no_forbidden_v15_cols,
    load_h2_embargo_alias_closure_keys,
    prepare_v15_stagea_slate,
    sha256_file,
)
from scripts.v15_clean.build_kaggle_release import verify_zero_missing_transitive_imports  # noqa: E402
from scripts.v15_clean.run_stage_a import build_parser as build_stage_a_parser  # noqa: E402
from scripts.v15_clean.run_v15_stage import build_parser  # noqa: E402

KERNEL_PATH = REPO_ROOT / "kaggle/v15_clean_5eng/casmi_arm_v15_clean_5eng.py"


def _load_kernel_module():
    spec = importlib.util.spec_from_file_location("casmi_arm_v15_clean_5eng", KERNEL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_forbidden_v15_cols_guard() -> None:
    assert_no_forbidden_v15_cols(["qid", "ik14", "smiles", "su33_score", "sdelta_score"])
    for bad in sorted(FORBIDDEN_V15_COLS):
        with pytest.raises(ValueError, match="FAIL-CLOSED"):
            assert_no_forbidden_v15_cols(["qid", bad])


def test_prepare_stagea_slate_strips_forbidden_and_caps() -> None:
    rows = []
    # Distinct valid SMILES (linear alkanols/ethers) so each has a unique canonical metric_key
    for i in range(80):
        rows.append(
            {
                "qid": 1,
                "ik14": f"DBKEY{i:09d}",
                "smiles": "C" * (i + 1) + "O",
                "written": False,
                "member": True,
                "generated": False,
                "release": float(80 - i),
                "s2": float(i),  # must be stripped!
                "pc_sids": 999,  # must be stripped!
                "in_library": True,  # must be stripped!
            }
        )
    for i in range(25):
        rows.append(
            {
                "qid": 1,
                "ik14": f"EDKEY{i:09d}",
                "smiles": "C" * (i + 1) + "N",
                "written": False,
                "member": False,
                "generated": False,
                "release": float(25 - i),
                "s2": 1.0,
                "pc_sids": 1,
                "in_library": False,
            }
        )
    for i in range(25):
        rows.append(
            {
                "qid": 1,
                "ik14": f"WRKEY{i:09d}",
                "smiles": "C" * (i + 1) + "S",
                "written": True,
                "member": False,
                "generated": True,
                "release": float(25 - i),
                "s2": 1.0,
                "pc_sids": 1,
                "in_library": False,
            }
        )
    slots = pl.DataFrame(rows)
    slate = prepare_v15_stagea_slate(slots, k_db=64, k_edit=16, k_wri=16, workers=1)
    assert slate.height == 64 + 16 + 16
    assert_no_forbidden_v15_cols(slate.columns)
    assert int(slate["is_db"].sum()) == 64
    assert int(slate["is_edit_stagea"].sum()) == 16
    assert int(slate["is_wri_stagea"].sum()) == 16
    assert "metric_key" in slate.columns
    assert "in_coconut" in slate.columns


def test_prepare_stagea_dedups_before_route_caps() -> None:
    """Upstream duplicates (same canonical metric_key) must NOT displace unique candidates."""
    rows = [
        # 4 duplicate drawings of ethanol (same canonical metric_key!) at top upstream f0 ranks
        {"qid": 1, "ik14": "ETH_A", "smiles": "CCO", "written": False, "member": True, "generated": False, "f0": 100.0},
        {"qid": 1, "ik14": "ETH_B", "smiles": "OCC", "written": False, "member": True, "generated": False, "f0": 99.0},
        {"qid": 1, "ik14": "ETH_C", "smiles": "C(C)O", "written": False, "member": True, "generated": False, "f0": 98.0},
        {"qid": 1, "ik14": "ETH_D", "smiles": "[CH3][CH2]O", "written": False, "member": True, "generated": False, "f0": 97.0},
        # 2 unique candidates ranked below the duplicates; with k_db=3, ALL 3 unique keys must survive!
        {"qid": 1, "ik14": "PROP_1", "smiles": "CCCO", "written": False, "member": True, "generated": False, "f0": 50.0},
        {"qid": 1, "ik14": "BUT_1", "smiles": "CCCCO", "written": False, "member": True, "generated": False, "f0": 40.0},
        {"qid": 1, "ik14": "PENT_1", "smiles": "CCCCCO", "written": False, "member": True, "generated": False, "f0": 10.0},
    ]
    slate = prepare_v15_stagea_slate(pl.DataFrame(rows), k_db=3, k_edit=2, k_wri=2, workers=1)
    assert slate.height == 3
    iks = set(slate["ik14"].to_list())
    # Best upstream drawing of ethanol ("ETH_A", f0=100) + PROP_1 + BUT_1 survive (duplicates did not displace BUT_1!)
    assert iks == {"ETH_A", "PROP_1", "BUT_1"}


def test_prepare_stagea_invariant_to_release_s2_in_library() -> None:
    """Mutating forbidden legacy `release` / `s2` / `in_library` must cause 0.0 change in selected roster."""
    base_rows = [
        {
            "qid": 1,
            "ik14": f"DB{i:012d}",
            "smiles": "C" * (i + 2) + "O",
            "written": False,
            "member": True,
            "generated": False,
            "f0": float(20 - i),
            "release": float(20 - i),
            "s2": float(20 - i),
            "in_library": i % 2 == 0,
        }
        for i in range(15)
    ]
    mut_rows = [
        dict(r, release=-float(r["release"]), s2=-float(r["s2"]), in_library=not r["in_library"])
        for r in base_rows
    ]
    s_base = prepare_v15_stagea_slate(pl.DataFrame(base_rows), k_db=5, k_edit=2, k_wri=2, workers=1)
    s_mut = prepare_v15_stagea_slate(pl.DataFrame(mut_rows), k_db=5, k_edit=2, k_wri=2, workers=1)
    assert s_base.equals(s_mut)
    assert_no_forbidden_v15_cols(s_base.columns)


def test_kernel_default_commit_stub_and_rerun_flag_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    km = _load_kernel_module()
    assert km.DEFAULT_COMMIT_STUB_ONLY is True

    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    assert km._parse_rerun_flag() is False
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "")
    assert km._parse_rerun_flag() is False
    for truthy in ("1", "true", "True", "YES", " yes "):
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", truthy)
        assert km._parse_rerun_flag() is True
    for ambig in ("0", "false", "no", "maybe"):
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", ambig)
        with pytest.raises(ValueError, match="ambiguous"):
            km._parse_rerun_flag()


def test_kernel_commit_stub_preflight_and_cli_compat(tmp_path: Path) -> None:
    km = _load_kernel_module()
    inp = tmp_path / "input"
    work = tmp_path / "work"
    v15 = inp / "casmi-v15-clean-5eng"
    v7 = inp / "casmi-package-v7"
    comp = inp / "comp"
    v15.mkdir(parents=True)
    v7.mkdir(parents=True)
    comp.mkdir(parents=True)

    # Copy real run_stage_a.py & run_v15_stage.py into synthetic v15 bundle
    stage_a_dst = v15 / "scripts/v15_clean/run_stage_a.py"
    stage_a_dst.parent.mkdir(parents=True)
    stage_a_dst.write_text((REPO_ROOT / "scripts/v15_clean/run_stage_a.py").read_text())
    stage_dst = v15 / "scripts/v15_clean/run_v15_stage.py"
    stage_dst.write_text((REPO_ROOT / "scripts/v15_clean/run_v15_stage.py").read_text())

    # Create dummy checkpoint/dir files
    for rel in (
        "fwd6b_v2/ema_best.pt",
        "specuni_v33/ema_stage2a.pt",
        "specdelta_v2/best.pt",
        "e2e_v2/best.pt",
        "c1_v6/best.pt",
        "s1u_v5/ema_final.pt",
        "s1u_v5/adducts.txt",
        "se3/best.pt",
        "se3_cache/meta.json",
        "c1_corpus/structures.parquet",
        "c1_corpus/spectra_store/adducts.txt",
        "db/curated_flags.parquet",
        "issuer_v32/exact_key_meta.json",
    ):
        p = v15 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ok")

    header = {
        "schema_version": "casmi_v15_clean_5eng_v1",
        "release_name": "v15-clean-5eng",
        "git_head": "testhead",
        "run_stage_a_relpath": "scripts/v15_clean/run_stage_a.py",
        "run_stage_relpath": "scripts/v15_clean/run_v15_stage.py",
        "issuer_model_relpath": "issuer_v32",
        "fwd6b_v2_relpath": "fwd6b_v2/ema_best.pt",
        "specuni_v33_relpath": "specuni_v33/ema_stage2a.pt",
        "specdelta_v2_relpath": "specdelta_v2/best.pt",
        "e2e_v2_relpath": "e2e_v2/best.pt",
        "c1_v6_relpath": "c1_v6/best.pt",
        "s1u_v5_relpath": "s1u_v5/ema_final.pt",
        "s1u_adducts_relpath": "s1u_v5/adducts.txt",
        "se3_relpath": "se3/best.pt",
        "se3_cache_relpath": "se3_cache",
        "c1_corpus_relpath": "c1_corpus",
        "curated_flags_relpath": "db/curated_flags.parquet",
        "pass2_enabled": False,
    }
    (v15 / "casmi-v15-release.json").write_text(json.dumps(header, indent=2) + "\n")

    files_manifest = {}
    for f in sorted(v15.rglob("*")):
        if f.is_file() and f.name != "casmi-release.json":
            files_manifest[f.relative_to(v15).as_posix()] = {
                "sha256": sha256_file(f),
                "bytes": int(f.stat().st_size),
            }
    (v15 / "casmi-release.json").write_text(json.dumps({"files": files_manifest}, indent=2) + "\n")

    # Synthetic casmi-package-v7
    (v7 / "casmi-c3-v7.json").write_text("{}\n")
    for rel in km.V7_REQUIRED_FILES:
        p = v7 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"v7ok")

    # Synthetic sample_submission.csv (real Kaggle competition 2-column format: molecule_id,smiles)
    sample = comp / "sample_submission.csv"
    with sample.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["mol_1", ";".join(["CCO"] * 25)])

    rep = km.run_commit_stub_preflight(input_root=inp, work_root=work, allow_custom_sample=True)
    assert rep["status"] == "ok"
    assert rep["mode"] == "commit_stub"
    assert rep["pass2_enabled"] is False
    assert (work / "submission.csv").is_file()
    assert (work / "commit_stub_receipt.json").is_file()

    # Empty c1_corpus_relpath MUST fail closed unless allow_missing_corpus=True!
    bad_header = dict(header, c1_corpus_relpath="")
    with pytest.raises(ValueError, match="c1_corpus_relpath"):
        km.validate_v15_release_bundle(v15, bad_header, v7_root=v7, full_hash=False)
    km.validate_v15_release_bundle(v15, bad_header, v7_root=v7, full_hash=False, allow_missing_corpus=True)


def test_validate_and_publish_stage_b_fail_closed(tmp_path: Path) -> None:
    km = _load_kernel_module()
    sample = tmp_path / "sample.csv"
    cand = tmp_path / "cand.csv"
    out = tmp_path / "out.csv"
    rec_p = tmp_path / "receipt.json"

    # Real Kaggle 2-column competition format: molecule_id,smiles (25 semicolon-delimited unique SMILES)
    with sample.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["m1", ";".join(["CCO"] * 25)])
    with cand.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["m1", ";".join(FALLBACK_SMILES_POOL)])

    rec = {
        "nan_scores": 0,
        "duplicate_metric_keys": 0,
        "duplicate_smiles_post_padding": 0,
        "n_fallback_rows": 0,
        "submission_sha256": sha256_file(cand),
        "submission_bytes": int(cand.stat().st_size),
    }
    rec_p.write_text(json.dumps(rec))

    # Good case succeeds atomically
    km.validate_and_publish_stage_b(stage_b_csv=cand, receipt_path=rec_p, sample_path=sample, out_csv=out)
    assert out.is_file()
    assert sha256_file(out) == rec["submission_sha256"]

    # Non-zero nan_scores fails closed
    rec_p.write_text(json.dumps(dict(rec, nan_scores=1)))
    with pytest.raises(RuntimeError, match="nan_scores"):
        km.validate_and_publish_stage_b(stage_b_csv=cand, receipt_path=rec_p, sample_path=sample, out_csv=out)

    # Small allowed fallback (e.g. 1 dropped 0-peak/unknown-adduct molecule <= max(5, 2%)) succeeds!
    rec_p.write_text(json.dumps(dict(rec, n_fallback_rows=1)))
    km.validate_and_publish_stage_b(stage_b_csv=cand, receipt_path=rec_p, sample_path=sample, out_csv=out)

    # Wholesale fallback (> max(5, 2%)) or negative n_fallback_rows fails closed!
    rec_p.write_text(json.dumps(dict(rec, n_fallback_rows=6)))
    with pytest.raises(RuntimeError, match="n_fallback_rows"):
        km.validate_and_publish_stage_b(stage_b_csv=cand, receipt_path=rec_p, sample_path=sample, out_csv=out)
    rec_p.write_text(json.dumps(dict(rec, n_fallback_rows=-1)))
    with pytest.raises(RuntimeError, match="n_fallback_rows"):
        km.validate_and_publish_stage_b(stage_b_csv=cand, receipt_path=rec_p, sample_path=sample, out_csv=out)

    # Duplicate post-padding SMILES in candidate CSV fails closed
    dup_cand = tmp_path / "dup.csv"
    with dup_cand.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["m1", ";".join(["CCO"] * 25)])
    rec_p.write_text(
        json.dumps(dict(rec, submission_sha256=sha256_file(dup_cand), submission_bytes=int(dup_cand.stat().st_size)))
    )
    with pytest.raises(RuntimeError, match="unique non-empty semicolon-delimited"):
        km.validate_and_publish_stage_b(stage_b_csv=dup_cand, receipt_path=rec_p, sample_path=sample, out_csv=out)


def test_decode_ik14_handles_real_metric_keys_bytes() -> None:
    raw = chem_metric_keys(["CCO", "CCCO"], workers=1)
    decoded = [_decode_ik14(k) for k in raw]
    assert decoded[0] == "LFQSCWFLJHTTHZ"
    for k in decoded:
        assert len(k) == 14
        assert not k.startswith("b'")
        assert k.isalpha() and k.isupper()


def test_two_shard_split_and_merge_parity() -> None:
    rows = [
        {
            "qid": q,
            "ik14": f"KEY{q:02d}{i:09d}",
            "smiles": "C" * (i + 2) + "O",
            "written": False,
            "member": True,
            "generated": False,
            "release": float(10 - i),
        }
        for q in range(1, 9)
        for i in range(4)
    ]
    slate = prepare_v15_stagea_slate(pl.DataFrame(rows), k_db=64, k_edit=16, k_wri=16, workers=1)
    uniq_q = sorted(int(q) for q in slate["qid"].unique().to_list())
    sh0 = slate.filter(pl.col("qid").is_in(uniq_q[0::2]))
    sh1 = slate.filter(pl.col("qid").is_in(uniq_q[1::2]))
    assert set(sh0["qid"].unique().to_list()).isdisjoint(set(sh1["qid"].unique().to_list()))
    merged = pl.concat([sh0, sh1], how="vertical_relaxed").sort(["qid", "ik14"])
    assert merged.equals(slate.sort(["qid", "ik14"]))


def test_zero_missing_transitive_imports_on_repo() -> None:
    missing = verify_zero_missing_transitive_imports(REPO_ROOT)
    assert missing == [], f"Missing transitive casmi imports: {missing}"


def test_h2_embargo_mask_fails_closed_on_wrong_sha256(tmp_path: Path) -> None:
    bad_mask = tmp_path / "bad_mask.npy"
    np.save(bad_mask, np.array([True, False], dtype=np.bool_))
    with pytest.raises(ValueError, match="H2 embargo mask SHA-256 mismatch"):
        load_h2_embargo_alias_closure_keys(bad_mask, tmp_path, workers=1)

    # Real pinned mask + wrong structures.parquet SHA-256 must also fail closed!
    real_mask = REPO_ROOT / "../../data/splits/h2_embargo_mask_library_open_v2.npy"
    if not real_mask.is_file():
        real_mask = REPO_ROOT / "data/splits/h2_embargo_mask_library_open_v2.npy"
    if real_mask.is_file():
        pl.DataFrame({"mol_id": [0], "key": ["AAAAAAAAAAAAAA"], "smiles": ["CCO"]}).write_parquet(
            tmp_path / "structures.parquet"
        )
        with pytest.raises(ValueError, match="structures.parquet SHA-256 mismatch"):
            load_h2_embargo_alias_closure_keys(real_mask, tmp_path, workers=1)


def test_h2_embargo_fixed_point_alias_closure_chain(tmp_path: Path) -> None:
    """Fixed-point closure blocks multi-hop alias chains (masked -> alias X -> owner2 -> alias Y -> owner3)."""
    mask_p = tmp_path / "mask.npy"
    np.save(mask_p, np.array([True, False, False, False], dtype=np.bool_))
    pl.DataFrame(
        {
            "mol_id": [0, 1, 2, 3],
            "key": ["MASKEDKEY00001", "OWNER2KEY00002", "OWNER3KEY00003", "UNRELATEDKEY04"],
            # Row 0 (masked) & Row 1 share ethanol canonical metric_key; Row 1 & Row 2 share alias Y ("SHAREDALIASY00")
            "smiles": ["CCO", "OCC", "CCCO", "CCCCCO"],
            "train_ik14s": [
                ["MASKEDKEY00001"],
                ["OWNER2KEY00002", "SHAREDALIASY00"],
                ["OWNER3KEY00003", "SHAREDALIASY00"],
                ["UNRELATEDKEY04"],
            ],
        }
    ).write_parquet(tmp_path / "structures.parquet")
    keys, _ = load_h2_embargo_alias_closure_keys(mask_p, tmp_path, workers=1, verify_pinned_sha256=False)
    assert "MASKEDKEY00001" in keys
    assert "OWNER2KEY00002" in keys
    assert "SHAREDALIASY00" in keys
    assert "OWNER3KEY00003" in keys
    assert "UNRELATEDKEY04" not in keys


def test_run_v15_stage_parser_exists() -> None:
    ap_a = build_stage_a_parser()
    ap_b = build_parser()
    assert ap_a is not None and ap_b is not None
    assert os.fspath(KERNEL_PATH).endswith("casmi_arm_v15_clean_5eng.py")
    assert np.isfinite(0.0)


@pytest.mark.slow(reason="spawns fresh Python subprocess importing run_v15_stage and casmi.cache")
def test_p0_1_casmi_cache_root_set_before_import_under_readonly_tree(tmp_path: Path) -> None:
    """P0 #1: `run_v15_stage.py` must set `CASMI_CACHE_ROOT` to `work_dir/casmi_cache` BEFORE `casmi.cache` imports."""
    work_dir = tmp_path / "writable_work"
    work_dir.mkdir()
    script_path = REPO_ROOT / "scripts/v15_clean/run_v15_stage.py"
    code = (
        "import importlib.util, os, sys; "
        f"sys.argv = ['run_v15_stage.py', '--work-dir', {str(work_dir)!r}]; "
        f"spec = importlib.util.spec_from_file_location('run_v15_stage', {str(script_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "import casmi.cache as cc; "
        "print(os.environ.get('CASMI_CACHE_ROOT', '')); "
        "print(str(cc.CACHE))"
    )
    env = {k: v for k, v in os.environ.items() if k != "CASMI_CACHE_ROOT"}
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip().splitlines()
    expected_root = str(work_dir / "casmi_cache")
    assert out[0] == expected_root
    assert out[1].startswith(expected_root)
    Path(out[1]).mkdir(parents=True, exist_ok=True)
    probe = Path(out[1]) / "probe.txt"
    probe.write_text("ok")
    assert probe.read_text() == "ok"


def test_p0_2_stage1_unified_adducts_loader_with_empty_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P0 #2: `_load_adducts_vocab` must never crash when `ROOT / data/corpus/spectra_store/adducts.txt` is absent."""
    import casmi.stage1_unified.eval as s1u_eval

    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()
    monkeypatch.setattr(s1u_eval, "ROOT", empty_root)

    staged_adds = tmp_path / "s1u_v5/adducts.txt"
    staged_adds.parent.mkdir(parents=True)
    staged_adds.write_text("[M+H]+\n[M-H]-\n[M+Na]+\n")
    assert s1u_eval._load_adducts_vocab(staged_adds) == ["[M+H]+", "[M-H]-", "[M+Na]+"]

    store_dir = tmp_path / "store_fallback"
    store_dir.mkdir()
    (store_dir / "adducts.txt").write_text("[M+H]+\n[M+NH4]+\n")
    assert s1u_eval._load_adducts_vocab(None, store_dir=store_dir) == ["[M+H]+", "[M+NH4]+"]


def test_p0_3_stage1_unified_t4_safe_amp_dtype_and_fp16_bf16_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """P0 #3: `_amp_dtype` falls back to FP16 when BF16 is unsupported (Tesla T4 sm_75) and matches BF16 numerically."""
    import casmi.stage1_unified.eval as s1u_eval

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert s1u_eval._amp_dtype(torch.device("cuda:0")) == torch.float16
    assert s1u_eval._amp_dtype(torch.device("cpu")) == torch.float16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert s1u_eval._amp_dtype(torch.device("cuda:0")) == torch.bfloat16

    # Numerical parity check of a small transformer/linear projection in FP16 vs BF16 on CPU
    torch.manual_seed(0)
    lin = torch.nn.Linear(32, 16)
    x = torch.randn(8, 32)
    with torch.no_grad():
        y_fp16 = lin.to(torch.float16)(x.to(torch.float16)).float()
        y_bf16 = lin.to(torch.bfloat16)(x.to(torch.bfloat16)).float()
    assert torch.allclose(y_fp16, y_bf16, atol=5e-2, rtol=5e-2)


def test_feature_parity_pmi_and_all_13_db_prior_cols(tmp_path: Path) -> None:
    """Verify `pmi = q - prior` and all 13 DB prior columns (`structures.parquet` + `curated_flags.parquet`)."""
    assert len(CLEAN_DB_PRIOR_COLS) == 13
    for req in ("pc_n_cids", "coconut_organisms", "lotus_organisms", "in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas"):
        assert req in CLEAN_DB_PRIOR_COLS

    db_p = tmp_path / "structures.parquet"
    pl.DataFrame(
        {
            "ik14": ["LFQSCWFLJHTTHZ"],
            "in_coconut": [True],
            "in_lotus": [True],
            "np_likeness": [1.25],
            "pc_literature": [42.0],
            "pc_synonyms": [10],
            "pc_patents": [5.0],
            "pc_n_cids": [7],
            "coconut_organisms": [3],
            "lotus_organisms": [4],
        }
    ).write_parquet(db_p)

    cf_p = tmp_path / "curated_flags.parquet"
    pl.DataFrame(
        {
            "ik14": ["LFQSCWFLJHTTHZ"],
            "in_hmdb": [True],
            "in_chebi": [True],
            "in_lipidmaps": [False],
            "in_npatlas": [True],
        }
    ).write_parquet(cf_p)

    slots = pl.DataFrame(
        [
            {"qid": 1, "ik14": "LFQSCWFLJHTTHZ", "smiles": "CCO", "written": False, "member": True, "generated": False, "q": -2.0, "prior": -5.5},
            {"qid": 1, "ik14": "WRKEY000000001", "smiles": "CCCO", "written": True, "member": False, "generated": True, "q": -3.0, "prior": -4.0},
        ]
    )
    slate = prepare_v15_stagea_slate(slots, db_structures_path=db_p, curated_flags_path=cf_p, workers=1)
    db_row = slate.filter(pl.col("is_db")).row(0, named=True)
    wri_row = slate.filter(pl.col("is_wri_stagea")).row(0, named=True)
    assert db_row["pmi"] == pytest.approx(3.5)
    assert wri_row["pmi"] == pytest.approx(1.0)
    assert db_row["pc_n_cids"] == pytest.approx(7.0)
    assert db_row["coconut_organisms"] == pytest.approx(3.0)
    assert db_row["lotus_organisms"] == pytest.approx(4.0)
    assert db_row["in_hmdb"] is True
    assert db_row["in_chebi"] is True
    assert db_row["in_lipidmaps"] is False
    assert db_row["in_npatlas"] is True
    assert wri_row["pc_n_cids"] == 0.0
    assert wri_row["in_hmdb"] is False


def test_specdelta_self_masking_before_tanimoto_max() -> None:
    """Self-match analog must be masked BEFORE taking Tanimoto max so it never leaks 1.0."""
    fps = _pack_morgan_u64_from_smiles(["CCO", "CCCCO"])
    cfps = np.stack([fps["CCO"]], axis=0)
    rfps = np.stack([fps["CCO"], fps["CCCCO"]], axis=0)
    ref_cos = np.array([0.99, 0.50], dtype=np.float32)

    unmasked_max, _ = _batch_tanimoto_u64(cfps, rfps, ref_cos)
    assert float(unmasked_max[0]) == pytest.approx(1.0)

    valid_mask = np.array([[False, True]], dtype=np.bool_)
    masked_max, masked_cw = _batch_tanimoto_u64(cfps, rfps, ref_cos, valid_mask=valid_mask)
    assert float(masked_max[0]) < 1.0
    assert float(masked_cw[0]) == pytest.approx(float(masked_max[0]) * 0.50, rel=1e-5)


def test_run_stage_a_skips_assets_models_and_mounts_isomers(tmp_path: Path) -> None:
    """`run_stage_a.py` must skip stale `assets/data/models/*` when overlay has its own models, and mount isomers."""
    import scripts.v15_clean.run_stage_a as rsa

    assets = tmp_path / "assets"
    overlay = tmp_path / "overlay"
    writer = tmp_path / "writer"
    tree = tmp_path / "tree"
    (assets / "data/models").mkdir(parents=True)
    (assets / "data/models/stale_model.pt").write_bytes(b"stale")
    (assets / "data/db").mkdir(parents=True)
    (assets / "data/db/structures.parquet").write_bytes(b"db")
    (overlay / "src").mkdir(parents=True)
    (overlay / "data/models").mkdir(parents=True)
    (overlay / "data/models/fresh_model.pt").write_bytes(b"fresh")
    (writer / "src").mkdir(parents=True)

    rsa._stage_rerun_payloads(assets, overlay, writer, tree)
    assert (tree / "data/models/fresh_model.pt").is_symlink()
    assert not (tree / "data/models/stale_model.pt").exists()
    assert (tree / "data/db/structures.parquet").is_symlink()

    iso_root = tmp_path / "isomers_ds"
    iso_root.mkdir()
    (iso_root / "meta.json").write_text('{"ok": true}\n')
    (iso_root / "fp.npy").write_bytes(b"fp")
    marker = iso_root / "casmi-isomers.json"
    marker.write_text(json.dumps({"files": ["meta.json", "fp.npy"]}))
    rsa._mount_isomers(marker, tree)
    assert (tree / "data/e2s/isomers/meta.json").is_symlink()
    assert (tree / "data/e2s/isomers/fp.npy").is_symlink()


def test_run_stage_a_harden_test_parquet_drops_bad_adducts(tmp_path: Path) -> None:
    """`_harden_test_parquet` must drop null/unparseable adducts before `test_set.py` runs."""
    import scripts.v15_clean.run_stage_a as rsa

    raw_p = tmp_path / "test.parquet"
    out_p = tmp_path / "hardened.parquet"
    pl.DataFrame(
        {
            "molecule_id": ["m1", "m2", "m3", "m4"],
            "spectrum_id": ["s1", "s2", "s3", "s4"],
            "ms2_mzs": [[100.0], [100.0], [100.0], [100.0]],
            "ms2_normalized_intensities": [[1.0], [1.0], [1.0], [1.0]],
            "base_peak_intensity": [1000.0, 1000.0, 1000.0, 1000.0],
            "adduct": ["[M+H]+", None, "NOT_AN_ADDUCT", "[M-H]-"],
            "ionization_mode": ["positive", "positive", "positive", "negative"],
            "instrument_type": ["Orbitrap", "Orbitrap", "Orbitrap", "Orbitrap"],
            "precursor_mz": [200.1, 200.1, 200.1, 198.1],
            "collision_energy_orig": ["30", "30", "30", "30"],
            "collision_energy_ev": [[30.0], [30.0], [30.0], [30.0]],
            "collision_energy_orig_units": ["eV", "eV", "eV", "eV"],
        }
    ).write_parquet(raw_p)

    rsa._harden_test_parquet(raw_p, out_p, src_root=REPO_ROOT / "src")
    hardened = pl.read_parquet(out_p)
    assert hardened["molecule_id"].to_list() == ["m1", "m4"]
    assert hardened["adduct"].to_list() == ["[M+H]+", "[M-H]-"]


def test_prepare_stagea_18_raw_aliases_do_not_displace_next_key() -> None:
    """18 distinct raw ik14 aliases of 1 canonical key must NOT displace the next distinct key."""
    rows = [
        {
            "qid": 1,
            "ik14": f"RAWALIAS{i:06d}",
            "smiles": "CCO",
            "written": False,
            "member": True,
            "generated": False,
            "f0": float(100 - i),
        }
        for i in range(18)
    ]
    rows.append(
        {
            "qid": 1,
            "ik14": "DISTINCTKEY001",
            "smiles": "CCCO",
            "written": False,
            "member": True,
            "generated": False,
            "f0": 1.0,
        }
    )
    slate = prepare_v15_stagea_slate(pl.DataFrame(rows), k_db=2, k_edit=2, k_wri=2, workers=1)
    assert slate.height == 2
    assert set(slate["ik14"].to_list()) == {"RAWALIAS000000", "DISTINCTKEY001"}


def test_run_stage_a_harden_test_parquet_full_v13_edge_cases(tmp_path: Path) -> None:
    """P0 #2 regression: `_harden_test_parquet` handles missing columns, scalar CE -> list, null mol_id/bad pmz, broken peak lists, and null/dup spectrum_ids."""
    import scripts.v15_clean.run_stage_a as rsa

    raw_p = tmp_path / "fuzzy_test.parquet"
    out_p = tmp_path / "hardened_fuzzy.parquet"
    # Deliberately omit `base_peak_intensity`, `ionization_mode`, `instrument_type`, `collision_energy_orig`, `collision_energy_orig_units`
    # and pass scalar float `collision_energy_ev` + broken peaks + null/dup spectrum_ids + bad rows
    pl.DataFrame(
        {
            "molecule_id": ["m_ok1", "m_ok2", "m_ok3", None, "m_bad_pmz", "m_bad_add"],
            "spectrum_id": ["dup_id", "dup_id", None, "s_drop1", "s_drop2", "s_drop3"],
            "ms2_mzs": [
                [50.0, float("nan"), 100.0],  # non-finite mz -> dropped pair
                [60.0, 80.0, 90.0],  # unequal len vs inten (len 2) -> truncated to 2
                None,  # null peaks -> []
                [100.0],
                [100.0],
                [100.0],
            ],
            "ms2_normalized_intensities": [
                [0.5, 0.2, 1.0],
                [0.4, float("inf")],  # inf intensity -> dropped pair
                None,
                [1.0],
                [1.0],
                [1.0],
            ],
            "adduct": ["[M+H]+", "[M+H]+", "[M-H]-", "[M+H]+", "[M+H]+", "INVALID_ADDUCT"],
            "precursor_mz": [200.1, 200.2, 198.1, 200.0, -5.0, 200.0],
            "collision_energy_ev": [30.0, None, 40.0, 20.0, 20.0, 20.0],  # scalar float!
        }
    ).write_parquet(raw_p)

    got_p = rsa._harden_test_parquet(raw_p, out_p, src_root=REPO_ROOT / "src")
    assert got_p == out_p
    h = pl.read_parquet(out_p)
    assert list(h.columns[: len(rsa.SCHEMA)]) == list(rsa.SCHEMA.keys())
    assert h.schema["collision_energy_ev"] == pl.List(pl.Float64)
    assert h["molecule_id"].to_list() == ["m_ok1", "m_ok2", "m_ok3"]
    assert h["collision_energy_ev"].to_list() == [[30.0], None, [40.0]]
    assert h["ms2_mzs"].to_list() == [[50.0, 100.0], [60.0], []]
    assert h["ms2_normalized_intensities"].to_list() == [[0.5, 1.0], [0.4], []]
    # spectrum_id must have zero nulls and zero duplicates
    assert h["spectrum_id"].null_count() == 0
    assert not h["spectrum_id"].is_duplicated().any()


def test_run_stage_a_unpack_confined_tar_single_pass_and_fail_closed(tmp_path: Path) -> None:
    """P1 #5 regression: single-pass streaming `_unpack_confined_tar` verifies SHA-256 and cleans up on mismatch."""
    import hashlib
    import io
    import tarfile

    import scripts.v15_clean.run_stage_a as rsa

    tar_p = tmp_path / "site.tar.gz"
    with tarfile.open(tar_p, "w:gz") as tf:
        payload = b"hello-casmi-runtime"
        info = tarfile.TarInfo(name="pkg/mod.py")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    good_sha = hashlib.sha256(tar_p.read_bytes()).hexdigest()

    out_ok = tmp_path / "out_ok"
    rsa._unpack_confined_tar(tar_p, good_sha, out_ok, allow_root=tmp_path)
    assert (out_ok / "pkg/mod.py").read_bytes() == b"hello-casmi-runtime"

    out_bad = tmp_path / "out_bad"
    with pytest.raises(ValueError, match="Archive SHA-256 mismatch"):
        rsa._unpack_confined_tar(tar_p, "0" * 64, out_bad, allow_root=tmp_path)
    assert not out_bad.exists()


def test_validate_and_publish_stage_b_5pct_fallback_cap(tmp_path: Path) -> None:
    """P1 #1 regression: `validate_and_publish_stage_b` allows up to max(5, 5% * n_test) fallback rows."""
    km = _load_kernel_module()
    n_test = 200
    sample_p = tmp_path / "sample.csv"
    stage_b_p = tmp_path / "stage_b.csv"
    with sample_p.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        for i in range(n_test):
            w.writerow([f"M{i:04d}", "C"])
    with stage_b_p.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        preds = ";".join(FALLBACK_SMILES_POOL[:25])
        for i in range(n_test):
            w.writerow([f"M{i:04d}", preds])

    rec_p = tmp_path / "receipt.json"
    base_rec = {
        "nan_scores": 0,
        "duplicate_metric_keys": 0,
        "duplicate_smiles_post_padding": 0,
        "submission_sha256": sha256_file(stage_b_p),
        "submission_bytes": stage_b_p.stat().st_size,
    }
    # 9/200 = 4.5% <= 5% (10) -> PASS
    rec_p.write_text(json.dumps(base_rec | {"n_fallback_rows": 9}))
    km.validate_and_publish_stage_b(
        stage_b_csv=stage_b_p,
        receipt_path=rec_p,
        sample_path=sample_p,
        out_csv=tmp_path / "pub.csv",
    )
    # 11/200 = 5.5% > 5% (10) -> FAIL-CLOSED
    rec_p.write_text(json.dumps(base_rec | {"n_fallback_rows": 11}))
    with pytest.raises(RuntimeError, match="n_fallback_rows=11"):
        km.validate_and_publish_stage_b(
            stage_b_csv=stage_b_p,
            receipt_path=rec_p,
            sample_path=sample_p,
            out_csv=tmp_path / "pub2.csv",
        )


def test_stage_a_and_b_runtime_env_and_stage_wide_fallback_fail_closed(tmp_path: Path) -> None:
    """Retainer 40e30aed P1s: Stage-A/B share hardened runtime env vars, and stage-wide Stage-A fallbacks fail closed while bounded per-query fallbacks pass."""
    import scripts.v15_clean.run_stage_a as rsa

    km = _load_kernel_module()

    # 1. `_build_runtime_env` exports all required hardening env vars for both Stage-A and Stage-B
    cache_dir = tmp_path / "cache"
    numba_a = tmp_path / "writer/numba"
    env_a = km._build_runtime_env(cache_dir, numba_a, base_env={})
    assert env_a["CASMI_CACHE_ROOT"] == str(cache_dir)
    assert env_a["CASMI_RECOMPILE_FAIL"] == "0"
    assert env_a["TORCHINDUCTOR_COMPILE_THREADS"] == "2"
    assert env_a["NUMBA_CACHE_DIR"] == str(numba_a)
    assert env_a["CASMI_NUMBA_CACHE"] == str(numba_a)
    assert env_a["PYTHONDONTWRITEBYTECODE"] == "1"
    assert numba_a.is_dir()

    numba_b = tmp_path / "work/v15/numba"
    src_p = tmp_path / "v15/src"
    env_b = km._build_runtime_env(cache_dir, numba_b, extra_pythonpath=src_p, base_env={"PYTHONPATH": "/orig"})
    assert env_b["CASMI_RECOMPILE_FAIL"] == "0"
    assert env_b["PYTHONPATH"] == f"{src_p}:/orig"

    # 2. Stage-wide fallback (no explicit per-query count / qid) MUST fail closed in both run_stage_a and launcher!
    stage_wide_ev = [{"event": "fell_back", "stage": "writer_v5"}]
    with pytest.raises(RuntimeError, match="stage-wide fallback"):
        rsa._validate_stage_a_fallback_events(stage_wide_ev, n_test=200)
    with pytest.raises(RuntimeError, match="stage-wide fallback"):
        km.validate_stage_a_receipt({"status": "ok", "stage_a_fallbacks": stage_wide_ev}, n_test=200)
    with pytest.raises(RuntimeError, match="stage-wide fallback"):
        km.validate_stage_a_receipt({"status": "ok", "stage_a_fallbacks": ["writer_v5"]}, n_test=200)

    # 3. Explicit per-query fallbacks <= max(5, 5% * 200 = 10) PASS, > 10 FAIL CLOSED
    ok_evs = [
        {"event": "fell_back", "stage": "writer_v5", "n_affected_queries": 4},
        {"event": "raised", "stage": "analog", "qid": 42},
    ]
    fbs, n_aff = rsa._validate_stage_a_fallback_events(ok_evs, n_test=200)
    assert len(fbs) == 2 and n_aff == 5
    assert km.validate_stage_a_receipt(
        {"status": "ok", "stage_a_fallbacks": fbs, "stage_a_fallback_queries": n_aff}, n_test=200
    ) == 5

    too_many_evs = [{"event": "fell_back", "stage": "writer_v5", "n_affected_queries": 11}]
    with pytest.raises(RuntimeError, match="11 affected fallback queries"):
        rsa._validate_stage_a_fallback_events(too_many_evs, n_test=200)
    with pytest.raises(RuntimeError, match="affected fallback queries=11"):
        km.validate_stage_a_receipt(
            {"status": "ok", "stage_a_fallbacks": too_many_evs, "stage_a_fallback_queries": 11}, n_test=200
        )


def test_v17_arm9a_pinned_sha256_and_cli_forwarding(tmp_path: Path) -> None:
    """v17 Arm 9A: pinned SHA-256s for specuni_v35p1/c1_v7, prefix resolution, release validation, and full CLI forwarding."""
    import scripts.v15_clean.run_v15_stage as rvs
    from casmi.v15_clean.serve import PINNED_V15_CHECKPOINT_SHA256, _resolve_specuni_col_prefix

    assert (
        PINNED_V15_CHECKPOINT_SHA256["specuni_v35p1"]
        == "384269cab1c8538d7d4b1ef6348d8e5acefbc1922691c48520bcd54f4dab35d6"
    )
    assert (
        PINNED_V15_CHECKPOINT_SHA256["c1_v7"]
        == "b185bb751aa44747bb54721b1b9842cea183335ebb68ee4b18e01e8639dd9d74"
    )
    assert "specuni_v33" in PINNED_V15_CHECKPOINT_SHA256
    assert "specuni_v34" in PINNED_V15_CHECKPOINT_SHA256
    assert "c1_v6" in PINNED_V15_CHECKPOINT_SHA256

    assert _resolve_specuni_col_prefix(Path("runs/specuni/v35p1_frozen_xattn_s2a/ema_stage2a.pt")) == "su35p1_"
    assert _resolve_specuni_col_prefix(Path("runs/specuni/v34_zeroce/ema_stage2a.pt")) == "su34_"
    assert _resolve_specuni_col_prefix(Path("runs/specuni/v33_alias/ema_stage2a.pt")) == "su33_"

    km = _load_kernel_module()
    v15_root = tmp_path / "v15"
    v7_root = tmp_path / "v7"
    rel_files = [
        "scripts/v15_clean/run_stage_a.py",
        "scripts/v15_clean/run_v15_stage.py",
        "fwd6b_v2/ema_best.pt",
        "specuni_v34/ema_stage2a.pt",
        "specuni_v35p1/ema_stage2a.pt",
        "specdelta_v2/best.pt",
        "e2e_v2/best.pt",
        "c1_v6/best.pt",
        "c1_v7/best.pt",
        "s1u_v5/ema_final.pt",
        "s1u_v5/adducts.txt",
        "se3/best.pt",
        "db/curated_flags.parquet",
        "issuer_v32/exact_key_meta.json",
        "issuer_secondary/exact_key_meta.json",
        "se3_cache/meta.json",
        "c1_corpus/structures.parquet",
        "c1_corpus/spectra_store/adducts.txt",
    ]
    manifest_files: dict[str, dict[str, object]] = {}
    for rel in rel_files:
        p = v15_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ok")
        manifest_files[rel] = {"sha256": km._sha256_file(p), "bytes": 2}
    (v15_root / "casmi-release.json").write_text(json.dumps({"files": manifest_files}))
    for v7_rel in km.V7_REQUIRED_FILES:
        p = v7_root / v7_rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ok")

    header = {
        "schema_version": "casmi_v15_clean_5eng_v1",
        "run_stage_a_relpath": "scripts/v15_clean/run_stage_a.py",
        "run_stage_relpath": "scripts/v15_clean/run_v15_stage.py",
        "fwd6b_v2_relpath": "fwd6b_v2/ema_best.pt",
        "specuni_v33_relpath": "specuni_v34/ema_stage2a.pt",
        "specuni_relpath": "specuni_v34/ema_stage2a.pt",
        "specuni_v35p1_relpath": "specuni_v35p1/ema_stage2a.pt",
        "specdelta_v2_relpath": "specdelta_v2/best.pt",
        "e2e_v2_relpath": "e2e_v2/best.pt",
        "c1_v6_relpath": "c1_v6/best.pt",
        "c1_v7_relpath": "c1_v7/best.pt",
        "s1u_v5_relpath": "s1u_v5/ema_final.pt",
        "s1u_adducts_relpath": "s1u_v5/adducts.txt",
        "se3_relpath": "se3/best.pt",
        "se3_cache_relpath": "se3_cache",
        "c1_corpus_relpath": "c1_corpus",
        "curated_flags_relpath": "db/curated_flags.parquet",
        "issuer_model_relpath": "issuer_v32",
        "secondary_issuer_model_relpath": "issuer_secondary",
        "secondary_issuer_weight": 0.5,
    }

    # 1. Manifest + confinement validation succeeds cleanly for Arm 9A bundle
    km.validate_v15_release_bundle(v15_root, header, v7_root=v7_root, full_hash=False)

    # 2. Full CLI forwarding: kernel -> parse-only check -> run_v15_stage._make_cfg -> V15ServingConfig
    cmd = km._build_v15_stage_cmd(
        v15_root=v15_root,
        v15_header=header,
        v7_root=v7_root,
        writer_work=tmp_path / "ww",
        ranked=tmp_path / "ranked.parquet",
        queries=tmp_path / "queries.parquet",
        spectra_store=tmp_path / "spectra",
        sample=tmp_path / "sample.csv",
        out_csv=tmp_path / "sub.csv",
        out_receipt=tmp_path / "receipt.json",
        work_dir=tmp_path / "work",
        db_structures=None,
        devices="0,1",
        workers=4,
    )
    stage_src = Path(rvs.__file__).read_text()
    argv = km._verify_stage_cli_compat(cmd, stage_src)
    parsed = rvs.build_parser().parse_args(argv)
    cfg = rvs._make_cfg(parsed)
    assert cfg.specuni_v35p1_ckpt == v15_root / "specuni_v35p1/ema_stage2a.pt"
    assert cfg.c1_v7_ckpt == v15_root / "c1_v7/best.pt"
    assert cfg.secondary_issuer_model_dir == v15_root / "issuer_secondary"
    assert cfg.secondary_issuer_weight == 0.5

    # 3. Missing optional v17 file from casmi-release.json fails closed
    bad_manifest = {"files": {k: v for k, v in manifest_files.items() if k != "c1_v7/best.pt"}}
    (v15_root / "casmi-release.json").write_text(json.dumps(bad_manifest))
    with pytest.raises(ValueError, match="c1_v7_relpath"):
        km.validate_v15_release_bundle(v15_root, header, v7_root=v7_root, full_hash=False)


def test_v17_arm9a_live_vs_offline_zero_ulp_parity(tmp_path: Path) -> None:
    """v17 Arm 9A: 0.0 ULP parity for ALL C1JointModel cols, fail-closed c1_blend_* guard, and offset-invariant simplex."""
    from casmi.specworld.clean_slim_issuer import CleanSlimIssuerConfig, extract_clean_slim_features
    from casmi.specworld.exact_key_issuer import (
        ExactKeyIssuerConfig,
        UnifiedExactKeyIssuer,
        train_exact_key_fold,
    )
    from casmi.v15_clean.serve import (
        RICH_C1_SUFFIXES,
        _attach_c1_scores_to_slate,
        _blend_optional_c1_float,
        blend_c1_calibrated_logits,
        blend_late_issuer_log_posteriors,
        issue_v15_top25_and_submission,
    )
    from tests.kaggle.test_exact_key_issuer import _make_synthetic_slate

    # 1. Exact 0.0 ULP calibrated logit blend check (including unscored 0.0 preservation)
    p6 = np.array([0.0, 0.80, 0.25, 0.90], dtype=np.float64)
    p7 = np.array([0.0, 0.40, 0.75, 0.90], dtype=np.float64)
    pb = blend_c1_calibrated_logits(p6, p7, weight_secondary=0.5)
    assert pb[0] == 0.0
    exp_l = 0.5 * (np.log(p6[1:] / (1.0 - p6[1:])) + np.log(p7[1:] / (1.0 - p7[1:])))
    np.testing.assert_array_equal(pb[1:], 1.0 / (1.0 + np.exp(-exp_l)))

    # 2. P1 #3: Per-query normalized 50/50 simplex MUST be invariant to arbitrary per-query additive offsets & duplicate keys!
    q_s = np.array([1, 1, 1, 2, 2], dtype=np.int64)
    k_s = ["K1", "K1", "K2", "KA", "KB"]  # K1 duplicated in qid=1
    lp1_base = np.array([-0.3, -0.8, -1.2, -0.5, -1.5], dtype=np.float64)
    lp2_base = np.array([-1.1, -1.4, -0.4, -1.2, -0.3], dtype=np.float64)
    ens_base = blend_late_issuer_log_posteriors(lp1_base, lp2_base, qids=q_s, metric_keys=k_s, weight_secondary=0.5)
    # Shift member 1 by +100.0 on qid=1 and -25.0 on qid=2, and member 2 by -50.0 on qid=1 and +40.0 on qid=2
    lp1_shifted = lp1_base + np.array([100.0, 100.0, 100.0, -25.0, -25.0])
    lp2_shifted = lp2_base + np.array([-50.0, -50.0, -50.0, 40.0, 40.0])
    ens_shifted = blend_late_issuer_log_posteriors(lp1_shifted, lp2_shifted, qids=q_s, metric_keys=k_s, weight_secondary=0.5)
    np.testing.assert_allclose(ens_shifted, ens_base, rtol=0.0, atol=1e-12)
    # Verify exact simplex sum == 1.0 over deduplicated canonical metric_keys per query
    assert abs(np.exp(ens_base[0]) + np.exp(ens_base[2]) - 1.0) < 1e-12
    assert ens_base[0] == ens_base[1]  # duplicate K1 rows receive identical canonical ensemble log-prob
    assert abs(np.exp(ens_base[3]) + np.exp(ens_base[4]) - 1.0) < 1e-12

    # 3. P1 #1: Verify _attach_c1_scores_to_slate emits ALL 9 C1JointModel columns
    mini_slate = pl.DataFrame({"qid": [1, 1], "ik14": ["IK1", "IK2"], "metric_key": ["MK1", "MK2"]})
    mini_c1 = pl.DataFrame(
        {
            "qid": [1],
            "__c1_key": ["MK1"],
            "c1_prob": [0.82],
            "c1_max_n_matched": [14],
            "c1_marg_logit": [2.1],
            "c1_max_pair_logit": [3.4],
            "c1_match_frac": [0.75],
            "c1_compat_pol_match_frac": [1.0],
            "c1_compat_add_match_frac": [0.8],
            "c1_compat_ce_match_frac": [0.6],
        }
    )
    att = _attach_c1_scores_to_slate(mini_slate, mini_c1, col_prefix="c1_")
    for s in RICH_C1_SUFFIXES:
        assert f"c1_{s}" in att.columns
    assert att["c1_marg_logit"][0] == pytest.approx(2.1)
    assert np.isnan(att["c1_marg_logit"][1])
    assert att["c1_compat_add_match_frac"][0] == pytest.approx(0.8)
    assert att["c1_compat_add_match_frac"][1] == 0.0

    # 4. Train primary (su34_* + c1_v6) and secondary (su35p1_* + c1_v6v7 ALL 9 cols) synthetic issuers
    df_base, own, folds = _make_synthetic_slate(n_queries=20, seed=171)
    rng = np.random.default_rng(171)
    n = df_base.height
    c1_p6 = np.where(rng.random(n) < 0.15, rng.uniform(0.1, 0.9, size=n), 0.0)
    c1_p7 = np.where(c1_p6 > 0.0, rng.uniform(0.1, 0.9, size=n), 0.0)
    c1_pb = blend_c1_calibrated_logits(c1_p6, c1_p7, weight_secondary=0.5)
    c1_pk = np.where(c1_p6 > 0.0, 12, 0).astype(np.int32)
    c1_m6 = np.where(c1_p6 > 0.0, rng.normal(1.0, 0.5, size=n), np.nan)
    c1_m7 = np.where(c1_p6 > 0.0, rng.normal(1.2, 0.5, size=n), np.nan)
    c1_mp6 = np.where(c1_p6 > 0.0, rng.normal(2.0, 0.8, size=n), np.nan)
    c1_mp7 = np.where(c1_p6 > 0.0, rng.normal(2.2, 0.8, size=n), np.nan)
    c1_mf = np.where(c1_p6 > 0.0, rng.uniform(0.2, 1.0, size=n), 0.0)
    c1_cp = np.where(c1_p6 > 0.0, rng.uniform(0.5, 1.0, size=n), 0.0)
    c1_ca = np.where(c1_p6 > 0.0, rng.uniform(0.3, 1.0, size=n), 0.0)
    c1_cc = np.where(c1_p6 > 0.0, rng.uniform(0.2, 1.0, size=n), 0.0)

    df_live = df_base.with_columns(
        pl.Series("su34_score", rng.normal(0.0, 1.0, size=n)),
        pl.Series("su34_ll_fwd", rng.normal(-2.0, 1.0, size=n)),
        pl.Series("su34_r_cross", rng.normal(1.0, 0.5, size=n)),
        pl.Series("su34_s_duel", rng.normal(0.0, 0.3, size=n)),
        pl.Series("su35p1_score", rng.normal(0.0, 1.0, size=n)),
        pl.Series("su35p1_ll_fwd", rng.normal(-2.0, 1.0, size=n)),
        pl.Series("su35p1_r_cross", rng.normal(0.9, 0.5, size=n)),
        pl.Series("su35p1_s_duel", rng.normal(0.1, 0.3, size=n)),
        pl.Series("c1_prob", c1_p6, dtype=pl.Float64),
        pl.Series("c1_max_n_matched", c1_pk, dtype=pl.Int32),
        pl.Series("c1_verified", (c1_p6 >= 0.65) & (c1_pk >= 2), dtype=pl.Boolean),
        pl.Series("c1_marg_logit", c1_m6, dtype=pl.Float64),
        pl.Series("c1_max_pair_logit", c1_mp6, dtype=pl.Float64),
        pl.Series("c1_match_frac", c1_mf, dtype=pl.Float64),
        pl.Series("c1_compat_pol_match_frac", c1_cp, dtype=pl.Float64),
        pl.Series("c1_compat_add_match_frac", c1_ca, dtype=pl.Float64),
        pl.Series("c1_compat_ce_match_frac", c1_cc, dtype=pl.Float64),
        pl.Series("c1_blend_prob", c1_pb, dtype=pl.Float64),
        pl.Series("c1_blend_max_n_matched", c1_pk, dtype=pl.Int32),
        pl.Series("c1_blend_verified", (c1_pb >= 0.65) & (c1_pk >= 2), dtype=pl.Boolean),
        pl.Series("c1_blend_marg_logit", _blend_optional_c1_float(c1_m6, c1_m7), dtype=pl.Float64),
        pl.Series("c1_blend_max_pair_logit", _blend_optional_c1_float(c1_mp6, c1_mp7), dtype=pl.Float64),
        pl.Series("c1_blend_match_frac", c1_mf, dtype=pl.Float64),
        pl.Series("c1_blend_compat_pol_match_frac", c1_cp, dtype=pl.Float64),
        pl.Series("c1_blend_compat_add_match_frac", c1_ca, dtype=pl.Float64),
        pl.Series("c1_blend_compat_ce_match_frac", c1_cc, dtype=pl.Float64),
    )

    cols_1 = ("su34_score", "su34_ll_fwd", "su34_r_cross", "su34_s_duel")
    cols_2 = ("su35p1_score", "su35p1_ll_fwd", "su35p1_r_cross", "su35p1_s_duel")

    cfg1 = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=cols_1, c1_in_u_full=False),
        mlp_hidden=8,
    )
    feats1 = extract_clean_slim_features(df_live, slim_engines=True, extra_physics_cols=cols_1, c1_in_u_full=False)
    fm1, _, _ = train_exact_key_fold(feats1, own, folds, val_fold=0, cfg=cfg1, workers=1, seed=171)
    iss1 = UnifiedExactKeyIssuer(cfg1, [fm1])
    dir1 = tmp_path / "iss1"
    iss1.save(dir1)

    df_sec_off = df_live.with_columns([pl.col(f"c1_blend_{s}").alias(f"c1_{s}") for s in RICH_C1_SUFFIXES])
    cfg2 = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=cols_2, c1_in_u_full=False),
        mlp_hidden=8,
    )
    feats2 = extract_clean_slim_features(df_sec_off, slim_engines=True, extra_physics_cols=cols_2, c1_in_u_full=False)
    fm2, _, _ = train_exact_key_fold(feats2, own, folds, val_fold=0, cfg=cfg2, workers=1, seed=172)
    iss2 = UnifiedExactKeyIssuer(cfg2, [fm2])
    dir2 = tmp_path / "iss2"
    iss2.save(dir2)

    # Offline reference 50/50 normalized late posterior ensemble
    _, _, lp1_off, _ = iss1.issue_top25(df_live, k=25)
    _, _, lp2_off, _ = iss2.issue_top25(df_sec_off, k=25)
    lp_ens_off = blend_late_issuer_log_posteriors(
        lp1_off,
        lp2_off,
        qids=df_live["qid"].to_numpy(),
        metric_keys=df_live["metric_key"].to_list(),
        weight_secondary=0.5,
    )
    ref_top25 = (
        df_live.select("qid", "metric_key", "smiles")
        .with_columns(pl.Series("score", lp_ens_off, dtype=pl.Float64))
        .sort(["qid", "score", "metric_key", "smiles"], descending=[False, True, False, False])
        .unique(subset=["qid", "metric_key"], keep="first", maintain_order=True)
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Int32).alias("rank"))
        .filter(pl.col("rank") <= 25)
    )

    qids = sorted(int(q) for q in df_live["qid"].unique().to_list())
    qid_to_mid = {q: f"MOL_{q}" for q in qids}
    sample_csv = tmp_path / "sample_submission.csv"
    sample_csv.write_text("molecule_id,smiles\n" + "".join(f"MOL_{q},CCO\n" for q in qids))

    # 5. Fail-closed check: missing c1_blend_* MUST raise ValueError when require_c1_blend=True or partial blend cols!
    with pytest.raises(ValueError, match="missing:"):
        issue_v15_top25_and_submission(
            df_live.drop("c1_blend_marg_logit"),
            issuer_model_dir=dir1,
            secondary_issuer_model_dir=dir2,
            secondary_issuer_weight=0.5,
            require_c1_blend=True,
            sample_submission_path=sample_csv,
            out_csv=tmp_path / "sub_bad.csv",
            qid_to_molecule_id=qid_to_mid,
            provenance={"test": True},
            shard_telemetry={},
        )

    out_csv = tmp_path / "sub_arm9a.csv"
    rec = issue_v15_top25_and_submission(
        df_live,
        issuer_model_dir=dir1,
        secondary_issuer_model_dir=dir2,
        secondary_issuer_weight=0.5,
        require_c1_blend=True,
        sample_submission_path=sample_csv,
        out_csv=out_csv,
        qid_to_molecule_id=qid_to_mid,
        provenance={"test": True},
        shard_telemetry={},
        out_receipt=tmp_path / "receipt.json",
    )
    assert rec["ensemble_mode"] == "late_linear_posterior"
    assert rec["secondary_issuer_weight"] == 0.5
    assert rec["secondary_issuer_diag"] is not None
    assert rec["nan_scores"] == 0
    assert rec["duplicate_metric_keys"] == 0
    assert rec["duplicate_smiles_post_padding"] == 0

    # Verify exact Top-1..Top-K SMILES match offline reference for every query!
    lines = out_csv.read_text().strip().splitlines()[1:]
    live_map = {line.split(",", 1)[0]: line.split(",", 1)[1].split(";") for line in lines}
    for (qv,), grp in ref_top25.sort(["qid", "rank"]).group_by("qid", maintain_order=True):
        ref_smis = [str(s) for s in grp["smiles"].to_list() if s]
        mid = qid_to_mid[int(qv)]
        assert live_map[mid][: len(ref_smis)] == ref_smis


def test_v17_c1_verified_matches_replay_and_w1_blend_sidecar() -> None:
    """P1 #1: c1_verified == (max_n_matched >= 2) regardless of c1_prob, matching replay & archived W1 blend sidecar."""
    from casmi.v15_clean.serve import (
        _attach_c1_scores_to_slate,
        _blend_optional_c1_float,
        blend_c1_calibrated_logits,
    )

    slate = pl.DataFrame({"qid": [1, 1, 1], "ik14": ["A", "B", "C"], "metric_key": ["A", "B", "C"]})
    c1_df = pl.DataFrame(
        {
            "qid": [1, 1, 1],
            "__c1_key": ["A", "B", "C"],
            "c1_prob": [0.20, 0.92, 0.0],
            "c1_max_n_matched": [3, 1, 0],
        }
    )
    att = _attach_c1_scores_to_slate(slate, c1_df, col_prefix="c1_")
    # Replay rule (train_eval_clean_slim_issuer.py:579): max_n_matched >= 2 (NOT c1_prob >= 0.65!)
    assert att["c1_verified"].to_list() == [True, False, False]

    # If archived W1 v6/v7/blend sidecars are present locally, verify exact live blend formula parity
    repo_root = Path(__file__).resolve().parents[2]
    data_root = repo_root / "data" if (repo_root / "data/tmp").is_dir() else repo_root.parents[1] / "data"
    p_v6 = data_root / "tmp/c1_v6_final_20261206/scores_v6_full/w1_c1_scores.parquet"
    p_v7 = data_root / "tmp/c1_v7_gems_ssl_20261207/scores_v7_full/w1_c1_scores.parquet"
    p_bl = data_root / "tmp/c1_v6v7_blend_20261207/w1_c1_scores.parquet"
    if p_v6.is_file() and p_v7.is_file() and p_bl.is_file():
        d6 = pl.read_parquet(p_v6).sort(["bag_id", "row", "key"]).head(200)
        d7 = pl.read_parquet(p_v7).sort(["bag_id", "row", "key"]).head(200)
        db = pl.read_parquet(p_bl).sort(["bag_id", "row", "key"]).head(200)
        live_p = blend_c1_calibrated_logits(d6["c1_prob"].to_numpy(), d7["c1_prob"].to_numpy(), weight_secondary=0.5)
        np.testing.assert_allclose(live_p.astype(np.float32), db["c1_prob"].to_numpy(), rtol=0.0, atol=1e-6)
        live_ml = _blend_optional_c1_float(d6["c1_marg_logit"].to_numpy(), d7["c1_marg_logit"].to_numpy())
        np.testing.assert_allclose(live_ml.astype(np.float32), db["c1_marg_logit"].to_numpy(), rtol=0.0, atol=1e-6)


def test_v17_late_posterior_rejected_keys_and_empty_member_renorm() -> None:
    """P1 #2: issuer-rejected keys (<= -5e5) stay rejected (-1e6) and empty-support members renormalize to full mass."""
    from casmi.v15_clean.serve import blend_late_issuer_log_posteriors

    # (a) Query 1: K1/K2 both rejected (<= -5e5) by both members -> stay strictly -1e6; K3/K4 eligible
    # (b) Query 2: Member 2 has empty eligible support (all <= -5e5) -> Member 1 renormalizes to full mass (sum P == 1.0)
    qids = np.array([1, 1, 1, 1, 2, 2], dtype=np.int64)
    mkeys = ["K1", "K2", "K3", "K4", "M1", "M2"]
    lp1 = np.array([-1e6, -6e5, -0.5, -1.5, -0.2, -1.2], dtype=np.float64)
    lp2 = np.array([-1e6, -8e5, -1.0, -0.4, -1e6, -1e6], dtype=np.float64)

    ens = blend_late_issuer_log_posteriors(lp1, lp2, qids=qids, metric_keys=mkeys, weight_secondary=0.5)
    # (a) Rejected keys stay strictly at -1e6 (<= -5e5) and eligible keys form exact simplex sum == 1.0
    assert ens[0] == -1e6
    assert ens[1] == -1e6
    assert abs(np.exp(ens[2]) + np.exp(ens[3]) - 1.0) < 1e-12

    # (b) Empty member 2 on query 2 -> member 1 gets weight 1.0 (exact log_softmax of [-0.2, -1.2])
    m1_vals = np.array([-0.2, -1.2], dtype=np.float64)
    expected_q2 = m1_vals - (np.max(m1_vals) + np.log(np.sum(np.exp(m1_vals - np.max(m1_vals)))))
    np.testing.assert_allclose(ens[4:6], expected_q2, rtol=0.0, atol=1e-12)
    assert abs(np.exp(ens[4]) + np.exp(ens[5]) - 1.0) < 1e-12


def test_v17_swapguard_excludes_rejected_truth_and_rho() -> None:
    """P1: DB-roster & u_phys SwapGuard exclude <= -5e5 rejected rows so rejected truths get RR == 0.0."""
    from scripts.specworld.train_eval_clean_slim_issuer import _eval_swapguard_excluding_rejected

    q = pl.DataFrame({"qid": [1, 2], "truth_key": ["T1", "T2"]})
    rows = pl.DataFrame(
        {
            "qid": [1, 1, 2, 2],
            "ik14": ["T1", "D1", "T2", "D2"],
            "key": ["T1", "D1", "T2", "D2"],
            "is_true": [True, False, True, False],
        }
    )
    # T1 is rejected (-1e6) on both right & perm -> MUST get RR == 0.0 and be excluded from Spearman rho!
    ev = _eval_swapguard_excluding_rejected(
        rows, rows, q, np.array([-1e6, -0.5, -0.2, -1.0]), np.array([-1e6, -0.5, -1.0, -0.2])
    )
    assert ev["right_mrr"] == pytest.approx(0.5)
    assert ev["perm_mrr"] == pytest.approx(0.25)
    assert ev["median_rho"] == pytest.approx(-1.0)


def test_v18_arm_c2_specuni_v36_pin_regime_beta_duel_and_live_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v18 Arm C2: specuni_v36 SHA-256 pin, su36_ prefix, per-regime beta_duel subtraction in serve.py, and 0.0 ULP live-vs-offline parity."""
    from types import SimpleNamespace

    import torch

    from casmi.specuni.model import RegimeScoreScales
    from casmi.specworld.clean_slim_issuer import CleanSlimIssuerConfig, extract_clean_slim_features
    from casmi.specworld.exact_key_issuer import (
        ExactKeyIssuerConfig,
        UnifiedExactKeyIssuer,
        train_exact_key_fold,
    )
    from casmi.v15_clean import serve as serve_mod
    from casmi.v15_clean.serve import (
        PINNED_V15_CHECKPOINT_SHA256,
        RICH_C1_SUFFIXES,
        _apply_intact_top32_duel,
        _blend_optional_c1_float,
        _compute_heavy_qid_beta_duel,
        _resolve_specuni_col_prefix,
        blend_c1_calibrated_logits,
        blend_late_issuer_log_posteriors,
        issue_v15_top25_and_submission,
    )
    from tests.kaggle.test_exact_key_issuer import _make_synthetic_slate

    # 1. Pinned SHA-256 + prefix resolution + backwards compatibility
    assert (
        PINNED_V15_CHECKPOINT_SHA256["specuni_v36"]
        == "b8aba7d0083df6ea3cf681c9f70f2aabebab73e3b7ac59ce96294d43f07628ce"
    )
    assert _resolve_specuni_col_prefix(Path("runs/specuni/v36_regime_aware_s2a/ema_stage2a.pt")) == "su36_"
    assert _resolve_specuni_col_prefix(Path("runs/specuni/v35p1_frozen_xattn_s2a/ema_stage2a.pt")) == "su35p1_"
    assert _resolve_specuni_col_prefix(Path("runs/specuni/v34_zeroce_peakdiff/ema_stage2a.pt")) == "su34_"
    assert _resolve_specuni_col_prefix(Path("runs/specuni/v33_alias_clean_stage1/ema_stage2a.pt")) == "su33_"

    # 2. Per-regime beta_duel[regime_id] * s_duel subtraction in live serve.py across all 4 regimes
    beta_regime = RegimeScoreScales()
    with torch.no_grad():
        # Distinct per-regime beta_duel values across regimes 0..3:
        # 0=(has_ce=T, multi=T), 1=(has_ce=T, multi=F), 2=(has_ce=F, multi=T), 3=(has_ce=F, multi=F)
        beta_regime.beta_duel_raw.copy_(torch.tensor([0.2, 0.8, 1.4, 2.1], dtype=torch.float32))
    expected_bd = torch.nn.functional.softplus(beta_regime.beta_duel_raw).detach().cpu().numpy().astype(np.float64)
    fake_model = SimpleNamespace(beta_duel=torch.tensor(0.5), beta_regime=beta_regime)
    fake_ce = np.array([20.0, 40.0, 0.0, float("nan")], dtype=np.float32)
    fake_sp = SimpleNamespace(ce=fake_ce, kept=np.ones(4, dtype=bool), adduct_id=None, off=None)
    monkeypatch.setattr(serve_mod.PackedSpectra, "load", staticmethod(lambda _d: fake_sp))
    import casmi.specuni.denoise as _den_mod

    monkeypatch.setattr(_den_mod, "denoise_packed_spectra", lambda sp, _cfg: (sp, None, {}))

    qdf_reg = pl.DataFrame(
        {
            "qid": [10, 11, 12, 13],
            "spectra": [[0, 1], [0], [2, 3], [2]],  # regimes 0, 1, 2, 3
        }
    )
    default_bd, by_qid = _compute_heavy_qid_beta_duel(fake_model, qdf_reg, tmp_path, {10, 11, 12, 13})  # type: ignore[arg-type]
    assert default_bd == pytest.approx(0.5)
    assert by_qid is not None
    for qid_v, rid in [(10, 0), (11, 1), (12, 2), (13, 3)]:
        assert by_qid[qid_v] == pytest.approx(float(expected_bd[rid]), abs=1e-12)

    # Verify _apply_intact_top32_duel uses exact per-regime beta_duel[rid] for non-finalist score_no_duel (top_k=1)
    scored_reg = pl.DataFrame(
        {
            "qid": [10, 10, 13, 13],
            "ik14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"],
            "specuni_score": [5.0, 3.0, 5.0, 3.0],
            "specuni_s_duel": [0.5, 1.0, 0.5, 1.0],
        }
    )
    cdf_reg = scored_reg.select("qid", "ik14")
    monkeypatch.setattr(
        serve_mod,
        "score_specuni_panel",
        lambda _m, _q, fin_cdf, *_a, **_kw: fin_cdf.with_columns(
            pl.lit(9.0).alias("specuni_score"), pl.lit(0.25).alias("specuni_s_duel")
        ),
    )
    out_reg = _apply_intact_top32_duel(
        fake_model,  # type: ignore[arg-type]
        scored_reg,
        cdf_reg,
        qdf_reg,
        tmp_path,
        None,  # type: ignore[arg-type]
        torch.device("cpu"),
        heavy_qids=[10, 13],
        dmode="none",
        top_k=1,
        overflow_stats={},
    )
    nf = {
        (int(r["qid"]), str(r["ik14"])): (float(r["specuni_score"]), float(r["specuni_s_duel"]))
        for r in out_reg.filter(pl.col("specuni_s_duel").is_nan()).iter_rows(named=True)
    }
    assert nf[(10, "BBBBBBBBBBBBBB")][0] == pytest.approx(3.0 - float(expected_bd[0]) * 1.0, abs=1e-12)
    assert nf[(13, "DDDDDDDDDDDDDD")][0] == pytest.approx(3.0 - float(expected_bd[3]) * 1.0, abs=1e-12)

    # 3. v18 Arm C2 live-vs-offline 0.0 ULP parity:
    #    Primary = SU36 + C1 v6, Secondary = SU35.1 + C1 v6+v7 blend -> 50/50 normalized simplex
    df_syn, own, folds = _make_synthetic_slate(n_queries=15, seed=182)
    rng = np.random.default_rng(182)
    n = df_syn.height
    c1_p6 = rng.uniform(0.01, 0.90, size=n)
    c1_p7 = rng.uniform(0.01, 0.90, size=n)
    c1_k6 = rng.integers(0, 5, size=n, dtype=np.int32)
    c1_k7 = rng.integers(0, 5, size=n, dtype=np.int32)
    c1_m6 = rng.normal(0.0, 2.0, size=n)
    c1_m7 = rng.normal(0.0, 2.0, size=n)
    c1_mp6 = rng.normal(0.0, 2.0, size=n)
    c1_mp7 = rng.normal(0.0, 2.0, size=n)
    c1_mf = rng.uniform(0.0, 1.0, size=n)
    c1_cp = rng.uniform(0.0, 1.0, size=n)
    c1_ca = rng.uniform(0.0, 1.0, size=n)
    c1_cc = rng.uniform(0.0, 1.0, size=n)
    p_blend = blend_c1_calibrated_logits(c1_p6, c1_p7, weight_secondary=0.5)
    pk_blend = np.maximum(c1_k6, c1_k7)
    df_live = df_syn.with_columns(
        pl.Series("su36_score", rng.normal(0.15, 1.0, size=n), dtype=pl.Float64),
        pl.Series("su36_ll_fwd", rng.normal(-2.0, 1.0, size=n), dtype=pl.Float64),
        pl.Series("su36_r_cross", rng.normal(0.95, 0.5, size=n), dtype=pl.Float64),
        pl.Series("su36_s_duel", rng.normal(0.2, 0.4, size=n), dtype=pl.Float64),
        pl.Series("su35p1_score", rng.normal(0.1, 1.0, size=n), dtype=pl.Float64),
        pl.Series("su35p1_ll_fwd", rng.normal(-2.0, 1.0, size=n), dtype=pl.Float64),
        pl.Series("su35p1_r_cross", rng.normal(0.9, 0.5, size=n), dtype=pl.Float64),
        pl.Series("su35p1_s_duel", rng.normal(0.1, 0.4, size=n), dtype=pl.Float64),
        pl.Series("c1_prob", c1_p6, dtype=pl.Float64),
        pl.Series("c1_max_n_matched", c1_k6, dtype=pl.Int32),
        pl.Series("c1_verified", (c1_k6 >= 2), dtype=pl.Boolean),
        pl.Series("c1_marg_logit", c1_m6, dtype=pl.Float64),
        pl.Series("c1_max_pair_logit", c1_mp6, dtype=pl.Float64),
        pl.Series("c1_match_frac", c1_mf, dtype=pl.Float64),
        pl.Series("c1_compat_pol_match_frac", c1_cp, dtype=pl.Float64),
        pl.Series("c1_compat_add_match_frac", c1_ca, dtype=pl.Float64),
        pl.Series("c1_compat_ce_match_frac", c1_cc, dtype=pl.Float64),
        pl.Series("c1_blend_prob", p_blend, dtype=pl.Float64),
        pl.Series("c1_blend_max_n_matched", pk_blend, dtype=pl.Int32),
        pl.Series("c1_blend_verified", (pk_blend >= 2), dtype=pl.Boolean),
        pl.Series("c1_blend_marg_logit", _blend_optional_c1_float(c1_m6, c1_m7), dtype=pl.Float64),
        pl.Series("c1_blend_max_pair_logit", _blend_optional_c1_float(c1_mp6, c1_mp7), dtype=pl.Float64),
        pl.Series("c1_blend_match_frac", c1_mf, dtype=pl.Float64),
        pl.Series("c1_blend_compat_pol_match_frac", c1_cp, dtype=pl.Float64),
        pl.Series("c1_blend_compat_add_match_frac", c1_ca, dtype=pl.Float64),
        pl.Series("c1_blend_compat_ce_match_frac", c1_cc, dtype=pl.Float64),
    )

    cols_su36 = ("su36_score", "su36_ll_fwd", "su36_r_cross", "su36_s_duel")
    cols_su35 = ("su35p1_score", "su35p1_ll_fwd", "su35p1_r_cross", "su35p1_s_duel")

    cfg_pri = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=cols_su36, c1_in_u_full=False),
        mlp_hidden=8,
    )
    feats_pri = extract_clean_slim_features(df_live, slim_engines=True, extra_physics_cols=cols_su36, c1_in_u_full=False)
    fm_pri, _, _ = train_exact_key_fold(feats_pri, own, folds, val_fold=0, cfg=cfg_pri, workers=1, seed=181)
    iss_pri = UnifiedExactKeyIssuer(cfg_pri, [fm_pri])
    dir_pri = tmp_path / "iss_v18_armA"
    iss_pri.save(dir_pri)

    df_sec_off = df_live.with_columns([pl.col(f"c1_blend_{s}").alias(f"c1_{s}") for s in RICH_C1_SUFFIXES])
    cfg_sec = ExactKeyIssuerConfig(
        base_cfg=CleanSlimIssuerConfig(slim_engines=True, extra_physics_cols=cols_su35, c1_in_u_full=False),
        mlp_hidden=8,
    )
    feats_sec = extract_clean_slim_features(df_sec_off, slim_engines=True, extra_physics_cols=cols_su35, c1_in_u_full=False)
    fm_sec, _, _ = train_exact_key_fold(feats_sec, own, folds, val_fold=0, cfg=cfg_sec, workers=1, seed=182)
    iss_sec = UnifiedExactKeyIssuer(cfg_sec, [fm_sec])
    dir_sec = tmp_path / "iss_v17_arm4"
    iss_sec.save(dir_sec)

    # Offline reference 50/50 normalized late posterior ensemble
    _, _, lp1_off, _ = iss_pri.issue_top25(df_live, k=25)
    _, _, lp2_off, _ = iss_sec.issue_top25(df_sec_off, k=25)
    lp_ens_off = blend_late_issuer_log_posteriors(
        lp1_off,
        lp2_off,
        qids=df_live["qid"].to_numpy(),
        metric_keys=df_live["metric_key"].to_list(),
        weight_secondary=0.5,
    )
    ref_top25 = (
        df_live.select("qid", "metric_key", "smiles")
        .with_columns(pl.Series("score", lp_ens_off, dtype=pl.Float64))
        .filter(pl.col("score") > -5e5)
        .sort(["qid", "score", "metric_key", "smiles"], descending=[False, True, False, False])
        .unique(subset=["qid", "metric_key"], keep="first", maintain_order=True)
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Int32).alias("rank"))
        .filter(pl.col("rank") <= 25)
    )

    # Capture live blended row_scores via wrapper to assert 0.0 ULP exact match
    live_blended: list[np.ndarray] = []
    orig_blend = serve_mod.blend_late_issuer_log_posteriors

    def _spy_blend(*a: object, **kw: object) -> np.ndarray:
        res = orig_blend(*a, **kw)
        live_blended.append(res.copy())
        return res

    monkeypatch.setattr(serve_mod, "blend_late_issuer_log_posteriors", _spy_blend)

    qids = sorted(int(q) for q in df_live["qid"].unique().to_list())
    qid_to_mid = {q: f"MOL_{q}" for q in qids}
    sample_csv = tmp_path / "sample_submission.csv"
    sample_csv.write_text("molecule_id,smiles\n" + "".join(f"MOL_{q},CCO\n" for q in qids))

    out_csv = tmp_path / "sub_v18_armc2.csv"
    rec = issue_v15_top25_and_submission(
        df_live,
        issuer_model_dir=dir_pri,
        secondary_issuer_model_dir=dir_sec,
        secondary_issuer_weight=0.5,
        require_c1_blend=True,
        sample_submission_path=sample_csv,
        out_csv=out_csv,
        qid_to_molecule_id=qid_to_mid,
        provenance={"test": True},
        shard_telemetry={},
        out_receipt=tmp_path / "receipt_v18_armc2.json",
    )
    assert rec["ensemble_mode"] == "late_linear_posterior"
    assert rec["nan_scores"] == 0
    assert rec["duplicate_metric_keys"] == 0
    assert len(live_blended) == 1
    np.testing.assert_array_equal(live_blended[0], lp_ens_off)  # 0.0 ULP exact bit-for-bit parity!

    lines = out_csv.read_text().strip().splitlines()[1:]
    live_map = {line.split(",", 1)[0]: line.split(",", 1)[1].split(";") for line in lines}
    for (qv,), grp in ref_top25.sort(["qid", "rank"]).group_by("qid", maintain_order=True):
        ref_smis = [str(s) for s in grp["smiles"].to_list() if s]
        mid = qid_to_mid[int(qv)]
        assert live_map[mid][: len(ref_smis)] == ref_smis


def test_v18_p1_rejected_scan_regime_id_uses_kept_scans_in_live_and_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1: bag with 1 kept zero-CE scan + 1 rejected positive-CE scan MUST use regime 3 (not 0) in BOTH live & offline."""
    from types import SimpleNamespace

    import torch

    import casmi.specuni.denoise as den_mod
    from casmi.specuni.model import RegimeScoreScales, compute_bag_regime_id
    from casmi.v15_clean import serve as serve_mod
    from scripts.specworld import score_equal_stagea_physics as off_mod

    beta_regime = RegimeScoreScales()
    with torch.no_grad():
        beta_regime.beta_duel_raw.copy_(torch.tensor([0.15, 0.75, 1.35, 2.25], dtype=torch.float32))
    bd_vec = torch.nn.functional.softplus(beta_regime.beta_duel_raw).detach().cpu().numpy().astype(np.float64)
    fake_model = SimpleNamespace(
        beta_duel=torch.tensor(0.5),
        beta_regime=beta_regime,
        cfg=SimpleNamespace(s_max=12),
    )

    # Scan 0: zero-CE (0.0), KEPT=True; Scan 1: positive-CE (35.0), KEPT=False (rejected by denoise)
    # Raw scans would wrongly see [0, 1] -> has_ce=True, multi=True -> regime 0!
    # Post-denoise kept scans see [0] -> has_ce=False, multi=False -> regime 3!
    fake_sp = SimpleNamespace(
        ce=np.array([0.0, 35.0], dtype=np.float32),
        kept=np.array([True, False], dtype=bool),
        adduct_id=None,
        off=None,
    )
    monkeypatch.setattr(serve_mod.PackedSpectra, "load", staticmethod(lambda _d: fake_sp))
    monkeypatch.setattr(off_mod.PackedSpectra, "load", staticmethod(lambda _d: fake_sp))
    monkeypatch.setattr(den_mod, "denoise_packed_spectra", lambda sp, _cfg: (sp, None, {}))

    qdf = pl.DataFrame({"qid": [77], "spectra": [[0, 1]]})

    # Verify model's own compute_bag_regime_id on the kept scan [0] emits regime 3
    rid_model = int(
        compute_bag_regime_id(
            torch.tensor([[0.0, 35.0]], dtype=torch.float32),
            torch.tensor([[True, False]], dtype=torch.bool),
        ).item()
    )
    assert rid_model == 3

    # (a) Direct consumption of emitted `specuni_regime_id == 3` in BOTH live & offline
    scored_with_rid = pl.DataFrame(
        {
            "qid": [77, 77],
            "ik14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
            "specuni_score": [5.0, 3.0],
            "specuni_s_duel": [0.5, 1.0],
            "specuni_regime_id": [rid_model, rid_model],
        }
    )
    _, by_qid_live = serve_mod._compute_heavy_qid_beta_duel(
        fake_model, qdf, tmp_path, {77}, scored_df=scored_with_rid, dmode="ABC"  # type: ignore[arg-type]
    )
    _, by_qid_off = off_mod._compute_heavy_qid_beta_duel(
        fake_model, qdf, tmp_path, {77}, scored_df=scored_with_rid, dmode="ABC"  # type: ignore[arg-type]
    )
    assert by_qid_live is not None and by_qid_off is not None
    assert by_qid_live[77] == pytest.approx(float(bd_vec[3]), abs=1e-12)
    assert by_qid_off[77] == pytest.approx(float(bd_vec[3]), abs=1e-12)

    # (b) Fallback path (without `specuni_regime_id` col) ALSO uses kept scans -> regime 3 (NOT 0!)
    _, by_qid_live_fb = serve_mod._compute_heavy_qid_beta_duel(
        fake_model, qdf, tmp_path, {77}, scored_df=scored_with_rid.drop("specuni_regime_id"), dmode="ABC"  # type: ignore[arg-type]
    )
    _, by_qid_off_fb = off_mod._compute_heavy_qid_beta_duel(
        fake_model, qdf, tmp_path, {77}, scored_df=scored_with_rid.drop("specuni_regime_id"), dmode="ABC"  # type: ignore[arg-type]
    )
    assert by_qid_live_fb is not None and by_qid_off_fb is not None
    assert by_qid_live_fb[77] == pytest.approx(float(bd_vec[3]), abs=1e-12)
    assert by_qid_off_fb[77] == pytest.approx(float(bd_vec[3]), abs=1e-12)
    assert by_qid_live_fb[77] != pytest.approx(float(bd_vec[0]), abs=1e-3)


def test_v15p3_score_e2e_equal_live_unpackable_salt_and_empty_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exact Kaggle v15.1/v15.2 crash repro: >128-atom unpackable SMILES, disconnected salt, and empty-spectra query."""
    from casmi.isoformer.serve import select_slate
    from casmi.omni import evaluate as omni_eval
    from casmi.spectra import SpectrumStore
    from casmi.v15_clean import serve as serve_mod

    # 1. Build a minimal real SpectrumStore (spectrum 0 has 3 valid peaks; spectrum 1 has 0 peaks).
    store_dir = tmp_path / "spectra_store"
    store_dir.mkdir(parents=True)
    np.save(store_dir / "mz.npy", np.array([45.0335, 47.0491, 61.0284], dtype=np.float64))
    np.save(store_dir / "intensity.npy", np.array([100.0, 50.0, 25.0], dtype=np.float32))
    np.save(store_dir / "peak_off.npy", np.array([0, 3, 3], dtype=np.int64))
    np.save(store_dir / "ce.npy", np.array([20.0, 20.0], dtype=np.float32))
    (store_dir / "adducts.txt").write_text("[M+H]+")
    pl.DataFrame(
        {
            "mol_id": pl.Series([0, 1], dtype=pl.Int64),
            "precursor_mz": pl.Series([47.0491, 61.0648], dtype=pl.Float64),
            "adduct_id": pl.Series([0, 0], dtype=pl.Int32),
            "lib_id": pl.Series([0, 0], dtype=pl.Int32),
            "domain_id": pl.Series([0, 0], dtype=pl.Int32),
            "high_res": pl.Series([True, True], dtype=pl.Boolean),
            "adduct": pl.Series(["[M+H]+", "[M+H]+"], dtype=pl.String),
            "mode": pl.Series(["pos", "pos"], dtype=pl.String),
            "n_peaks": pl.Series([3, 0], dtype=pl.Int32),
            "lib": pl.Series(["synth", "synth"], dtype=pl.String),
            "domain": pl.Series(["synth", "synth"], dtype=pl.String),
        }
    ).write_parquet(store_dir / "meta.parquet")
    spectra_store = SpectrumStore(store_dir)

    # 2. Synthetic slate containing:
    #    - qid=1 (measured): valid ethanol ("CCO"), >128-atom unpackable ("C"*140 -> ok=False, row=-1),
    #      and disconnected salt ("CCO.[Na+]")
    #    - qid=2 (empty spectra): valid propanol ("CCCO"), must be excluded from slate_ok.parquet!
    slate = pl.DataFrame(
        {
            "qid": pl.Series([1, 1, 1, 1, 2], dtype=pl.Int64),
            "ik14": ["VALID_ETHANOL1", "UNPACKABLE_140", "INVALID_SMILES", "DISCONN_SALT01", "EMPTY_Q_PROP01"],
            "smiles": ["CCO", "C" * 140, "NOT_A_SMILES", "CCO.[Na+]", "CCCO"],
            "formula": ["C2H6O", "C140H282", "C", "C2H6NaO", "C3H8O"],
            "is_db": [True, True, True, True, True],
            "is_edit_stagea": [False, False, False, False, False],
        }
    )
    queries_df = pl.DataFrame(
        {
            "qid": pl.Series([1, 2], dtype=pl.Int64),
            "spectra": pl.Series([[0], []], dtype=pl.List(pl.Int64)),
        }
    )

    bb_ckpt = tmp_path / "bb.pt"
    torch.save({"omni": {"adducts": ("[M+H]+",)}}, bb_ckpt)
    v10_ckpt = tmp_path / "e2e_v10.pt"
    v2_ckpt = tmp_path / "e2e_v2.pt"
    v10_ckpt.write_bytes(b"v10")
    v2_ckpt.write_bytes(b"v2")

    monkeypatch.setattr(omni_eval, "network_config", lambda _p, _d: {})
    monkeypatch.setattr(omni_eval, "count", lambda *_args, **_kwargs: None)

    seen_slates: list[Path | None] = []
    seen_rows_counts: list[int] = []

    def _fake_score_packed(
        ckpt: Path,
        table: Path,
        output: Path,
        *,
        slate: Path | None = None,
        max_candidates: int = 128,
        fp_sidecar: Path | None = None,
        **_kwargs,
    ) -> dict:
        seen_slates.append(slate)
        assert slate is not None and slate.is_file(), "score_packed MUST receive slate_ok.parquet"
        t = pl.read_parquet(table / "table.parquet", columns=["qid", "ik14", "formula", "row", "ok"])
        q = pl.read_parquet(table / "queries.parquet", columns=["qid", "spectra"])
        # Run the REAL select_slate from casmi.isoformer.serve to prove 0 crashes!
        rows, _cells, _cands = select_slate(t, q, pl.read_parquet(slate), False, max_candidates=max_candidates)
        assert rows["ok"].all()
        assert (rows["row"] >= 0).all()
        assert fp_sidecar is not None and (fp_sidecar / "row_to_local.npy").is_file()
        r2l = np.load(fp_sidecar / "row_to_local.npy")
        assert (r2l[rows["row"].to_numpy()] >= 0).all()
        seen_rows_counts.append(rows.height)
        val = 1.25 if ckpt == v10_ckpt else 2.5
        rows.select("qid", "ik14").with_columns(pl.lit(val, dtype=pl.Float64).alias("score")).write_parquet(output)
        return {}

    monkeypatch.setattr(serve_mod, "score_packed", _fake_score_packed)

    out_df, tel = serve_mod._score_e2e_equal_live(
        v10_ckpt,
        v2_ckpt,
        bb_ckpt,
        slate,
        queries_df,
        spectra_store,
        tmp_path / "work",
        torch.device("cpu"),
        max_scans=16,
        workers=1,
        use_fp16=False,
    )

    assert len(seen_slates) == 2
    slate_ok_p = tmp_path / "work/e2e_pack/slate_ok.parquet"
    assert seen_slates == [slate_ok_p, slate_ok_p]
    assert slate_ok_p.is_file()

    # Verify table.parquet actually had ok=False for >128-atom & invalid SMILES, and slate_ok excluded them + qid=2!
    packed_tbl = pl.read_parquet(tmp_path / "work/e2e_pack/packed/table.parquet")
    row_140 = packed_tbl.filter(pl.col("ik14") == "UNPACKABLE_140")
    assert row_140.height == 1
    assert not bool(row_140["ok"][0])
    row_bad = packed_tbl.filter(pl.col("ik14") == "INVALID_SMILES")
    assert row_bad.height == 1
    assert not bool(row_bad["ok"][0])

    slate_ok = pl.read_parquet(slate_ok_p)
    assert slate_ok.schema["qid"] == packed_tbl.schema["qid"]
    assert "UNPACKABLE_140" not in set(slate_ok["ik14"].to_list())
    assert "INVALID_SMILES" not in set(slate_ok["ik14"].to_list())
    assert 2 not in set(slate_ok["qid"].to_list())
    assert "VALID_ETHANOL1" in set(slate_ok["ik14"].to_list())
    assert seen_rows_counts == [slate_ok.height, slate_ok.height]

    # Output frame preserves all 5 slate rows: valid rows get scores, excluded rows get null.
    assert out_df.height == 5
    by_ik = {r["ik14"]: r for r in out_df.iter_rows(named=True)}
    assert by_ik["VALID_ETHANOL1"]["e2e_v10_eq_score"] == pytest.approx(1.25)
    assert by_ik["VALID_ETHANOL1"]["e2e_v2_eq_score"] == pytest.approx(2.5)
    assert by_ik["UNPACKABLE_140"]["e2e_v10_eq_score"] is None
    assert by_ik["INVALID_SMILES"]["e2e_v10_eq_score"] is None
    assert by_ik["EMPTY_Q_PROP01"]["e2e_v10_eq_score"] is None
    assert tel["n_rows"] == 5


def test_v15p3_defensive_hardening_guards() -> None:
    """Verify P1/P2 fixes: empty q_arr guard, float64 high-res kernel, T4 batch_queries=4, max_frags threading."""
    import inspect

    from casmi.specuni.eval import score_specuni_panel
    from casmi.stage1_unified.eval import _score_df_per_scan
    from casmi.v8_unify.serve_c1_matcher import _infer_physical_high_res_kernel

    # 1. Empty q_arr guard in stage1_unified._score_df_per_scan
    empty_df = pl.DataFrame(schema={"qid": pl.Int64, "row": pl.Int64})
    res = _score_df_per_scan(empty_df, "qid", "row", {}, torch.zeros((0, 4)), None, {}, 0.07)
    assert res.shape == (0,) and res.dtype == np.float32

    # 2. _infer_physical_high_res_kernel accepts float64 directly without float32 copy
    mz64 = np.array([100.1234, 150.5678, 100.0, 150.0], dtype=np.float64)
    off = np.array([0, 2, 4], dtype=np.int64)
    hr = _infer_physical_high_res_kernel(np.array([0, 1], dtype=np.int64), mz64, off)
    assert hr.tolist() == [True, False]

    # 3. score_specuni_panel accepts max_frags & run_v15_stage defaults --specuni-batch-queries to 4
    sig = inspect.signature(score_specuni_panel)
    assert "max_frags" in sig.parameters
    args = build_parser().parse_args(
        [
            "--writer-work", "/tmp/w",
            "--queries", "/tmp/q",
            "--spectra-store", "/tmp/s",
            "--sample-submission", "/tmp/ss",
            "--out-csv", "/tmp/o.csv",
            "--out-receipt", "/tmp/r.json",
            "--work-dir", "/tmp/wd",
            "--fwd6b-v2-ckpt", "/tmp/1",
            "--specuni-v33-ckpt", "/tmp/2",
            "--specdelta-v2-ckpt", "/tmp/3",
            "--e2e-v10-ckpt", "/tmp/4",
            "--e2e-v2-ckpt", "/tmp/5",
            "--e2e-backbone-ckpt", "/tmp/6",
            "--c1-v6-ckpt", "/tmp/7",
            "--s1u-v5-ckpt", "/tmp/8",
            "--se3-ckpt", "/tmp/9",
            "--se3-cache-dir", "/tmp/10",
            "--c1-corpus-dir", "/tmp/11",
            "--fh-writer-ckpt", "/tmp/12",
            "--fh-index-dir", "/tmp/13",
            "--issuer-model-dir", "/tmp/14",
        ]
    )
    assert args.specuni_batch_queries == 4

