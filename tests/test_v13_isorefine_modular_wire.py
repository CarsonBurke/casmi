"""Unit tests for v13 Live Pass-2 `IsoRefine v2` + `Modular NP v2` C3 Writer Wiring.

Covers:
  1. `IsoRefine v2` + `Modular NP v2` Pass-2 candidate union & tautomer deduplication
     (`0` dup `metric_key`s including keto-enol tautomers, `0` seed repeats, `0` V4 leaks).
  2. Pass-1 same-formula DB seed extraction (`extract_isorefine_pass1_seeds`) & C3 gating with `pi_slate`.
  3. `0.0 ULP` bit-identical preservation of Pass-1 non-written DB members and edits after
     `merge_c3_pass2_scores(..., anchor_pass1_nonwritten=True)`.
  4. `run_v10_stage.py` CLI validation (default OFF backward-compatible; fail-closed on missing FH/bank).
  5. `build_kaggle_v10.py` + `release_gate.py` + `--commit-stub` manifest & hash validation for
     staged `IsoRefine v2` & `Modular NP v2` (and `DEFAULT_COMMIT_STUB_ONLY` / `_parse_rerun_flag`).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl
import pytest

from casmi.v8_unify.replay import resolve_metric_keys
from casmi.v10_native.release_gate import check_staged_dataset
from casmi.v10_native.specgen_serve import (
    MODULAR_NP_DONOR_BANK_FILES,
    BlindFormulaTarget,
    C3GateConfig,
    extract_isorefine_pass1_seeds,
    formula_to_counts_array,
    inject_c3_gated_written,
    merge_c3_pass2_scores,
    select_c3_gate_queries,
    union_pass2_written_candidates,
)

REPO = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def run_stage_mod():
    return _load_module("run_v10_stage_v13_test", REPO / "scripts/v10_release/run_v10_stage.py")


@pytest.fixture(scope="module")
def build_v10_mod():
    return _load_module("build_kaggle_v10_v13_test", REPO / "scripts/v10_release/build_kaggle_v10.py")


@pytest.fixture(scope="module")
def release_kernel():
    return _load_module("casmi_arm_v10_release_v13_test", REPO / "kaggle/v10_release/casmi_arm_v10_release.py")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_manifest(root: Path) -> None:
    files: dict[str, dict[str, object]] = {}
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(root).as_posix()
        if rel in {"casmi-release.json", "dataset-metadata.json"}:
            continue
        raw = f.read_bytes()
        files[rel] = {"bytes": len(raw), "sha256": _sha256_bytes(raw)}
    (root / "casmi-release.json").write_text(
        json.dumps({"format": "casmi-release-v1", "files": files}, indent=2, sort_keys=True) + "\n"
    )


def test_union_pass2_tautomer_dedup_zero_seed_repeats_zero_v4_leaks() -> None:
    """IsoRefine v2 + Modular NP v2 union collapses keto-enol tautomers, drops seed repeats & V4 leaks."""
    # 2-pyridone vs 2-hydroxypyridine are canonical tautomers (identical metric_key!)
    taut_keto = "O=c1cccc[nH]1"
    taut_enol = "Oc1ccccn1"
    seed_smi = "CC(=O)O"  # acetic acid (Pass-1 seed -> MUST be dropped!)
    v4_leak_smi = "c1ccccc1O"  # phenol (V4 embargoed -> MUST be dropped!)
    unique_ir = "CC(=O)OC"  # methyl acetate
    unique_mn = "CCOC(=O)C"  # ethyl acetate

    mk_map = resolve_metric_keys([taut_keto, taut_enol, seed_smi, v4_leak_smi, unique_ir, unique_mn], workers=1)
    assert mk_map[taut_keto] == mk_map[taut_enol], "2-pyridone / 2-hydroxypyridine must share canonical metric_key"

    ir_df = pl.DataFrame(
        {
            "qid": [101, 101, 101, 101],
            "smiles": [taut_keto, seed_smi, v4_leak_smi, unique_ir],
            "ik14": ["RAW_KETO_KEY00", "RAW_SEED_KEY00", "RAW_LEAK_KEY00", "RAW_UNIQ_IR000"],
            "metric_key": ["RAW_KETO_KEY00", "RAW_SEED_KEY00", "RAW_LEAK_KEY00", "RAW_UNIQ_IR000"],
            "formula": ["C5H5NO", "C2H4O2", "C6H6O", "C3H6O2"],
            "w_score": [-1.2, -0.5, -0.1, -1.8],
            "w_rank": [1, 2, 3, 4],
            "source": ["isorefine_v2"] * 4,
        }
    )
    mn_df = pl.DataFrame(
        {
            "qid": [101, 101, 101],
            "smiles": [taut_enol, unique_mn, v4_leak_smi],
            "ik14": ["RAW_ENOL_KEY00", "RAW_UNIQ_MN000", "RAW_LEAK_KEY00"],
            "metric_key": ["RAW_ENOL_KEY00", "RAW_UNIQ_MN000", "RAW_LEAK_KEY00"],
            "formula": ["C5H5NO", "C4H8O2", "C6H6O"],
            "w_score": [5.0, 4.2, 9.9],
            "w_rank": [1, 2, 3],
            "source": ["modular_np_v2"] * 3,
        }
    )

    unioned, stats = union_pass2_written_candidates(
        [ir_df, mn_df],
        max_per_qid=48,
        seed_exclude_by_qid={101: {mk_map[seed_smi]}},
        exclude_keys={mk_map[v4_leak_smi]},
        workers=1,
    )

    out_mks = unioned["metric_key"].to_list()
    assert len(out_mks) == len(set(out_mks)), "0 duplicate metric_keys allowed"
    assert mk_map[seed_smi] not in out_mks, "0 seed repeats allowed"
    assert mk_map[v4_leak_smi] not in out_mks, "0 V4 leaks allowed"
    assert set(out_mks) == {mk_map[taut_keto], mk_map[unique_ir], mk_map[unique_mn]}
    assert stats["dup_metric_keys_dropped"] == 1
    assert stats["seed_repeats_dropped"] == 1
    assert stats["v4_leaks_dropped"] == 2
    assert unioned["w_rank"].to_list() == [1, 2, 3]
    # Priority: IsoRefine v2 rank-1 keto tautomer wins over Modular NP v2 rank-1 enol tautomer
    taut_row = unioned.filter(pl.col("metric_key") == mk_map[taut_keto])
    assert taut_row["source"].to_list() == ["isorefine_v2"]


def test_extract_isorefine_pass1_seeds_and_c3_gate_pi_slate() -> None:
    """Pass-1 same-formula DB seeding ranks by score, excludes V4 keys, and C3 gate respects pi_slate + empty-DB."""
    pass1 = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2],
            "smiles": ["CC(=O)O", "COC=O", "CCO", "c1ccccc1", "c1ccncc1"],
            "ik14": ["K_ACETIC000001", "K_MFORM0000002", "K_ETOH00000003", "K_BENZ00000004", "K_PYR000000005"],
            "formula": ["C2H4O2", "C2H4O2", "C2H6O", "C6H6", "C5H5N"],
            "member": [True, True, True, True, True],
            "hyp": [False, False, False, False, False],
            "written": [False, False, False, False, False],
            "specuni_rag": [0.2, 1.5, 3.0, 2.5, 2.0],
            "specuni_p_absent": [0.20, 0.20, 0.20, 0.10, 0.10],
            "pi_slate": [0.82, 0.82, 0.82, 0.05, 0.05],
        }
    )
    # Query 3 is empty-DB -> ALWAYS gated; Query 1 has high pi_slate=0.82 -> gated; Query 2 confident DB -> ungated
    gated, gate_df, stats = select_c3_gate_queries(
        pass1,
        C3GateConfig(enabled=True, max_frac=0.70, high_p_absent=0.65),
        all_qids=[1, 2, 3],
        pi_col="pi_slate",
    )
    assert gated == [1, 3]
    assert stats["n_empty_db"] == 1
    assert gate_df.filter(pl.col("qid") == 1)["p_absent"].item() == pytest.approx(0.82)

    cnts = formula_to_counts_array("C2H4O2")
    assert cnts is not None
    targets = [BlindFormulaTarget(qid=1, formula="C2H4O2", counts=cnts, fh_rank=1, fh_prob=0.9, fh_logp=-0.1, draws_per_temp=32, is_split=False)]
    # Exclude acetic acid as a V4-blocked key -> only methyl formate (COC=O) should be seeded!
    mk_acetic = resolve_metric_keys(["CC(=O)O"], workers=1)["CC(=O)O"]
    seeds, comps, seed_excl = extract_isorefine_pass1_seeds(
        pass1, targets, exclude_keys={mk_acetic}, k_seeds=4, workers=1
    )
    assert len(seeds) == 1
    assert len(seeds[0]) == 1
    assert seeds[0][0] == "COC=O"
    assert len(comps[0]) == 1 and 0.05 <= comps[0][0] <= 0.99
    mk_mform = resolve_metric_keys(["COC=O"], workers=1)["COC=O"]
    assert mk_mform in seed_excl[1]


def test_pass1_nonwritten_zero_ulp_preservation_after_pass2_merge() -> None:
    """Merging Pass-2 IsoRefine v2 + Modular NP v2 rows preserves Pass-1 non-written rows to exact 0.0 ULP."""
    pass1 = pl.DataFrame(
        {
            "qid": [10, 10, 10, 20, 20],
            "ik14": ["M10A", "M10B", "E10C", "M20A", "M20B"],
            "metric_key": ["M10A", "M10B", "E10C", "M20A", "M20B"],
            "smiles": ["CCO", "CCC", "CCCO", "CCCC", "CCCCC"],
            "formula": ["C2H6O", "C3H8", "C3H8O", "C4H10", "C5H12"],
            "member": [True, True, False, True, True],
            "hyp": [False, False, True, False, False],
            "written": [False, False, False, False, False],
            "specuni_rag": [1.1234567890123457, -0.3456789012345678, 0.25, 2.718281828459045, 1.4142135623730951],
            "specuni_norag": [0.9876543210987654, -0.5, 0.1, 2.5, 1.2],
            "specuni_fwd": [-2.3333333333333335, -3.141592653589793, -2.9, -1.1, -1.9],
            "phys_e2e_tta": [0.5555555555555556, -0.2222222222222222, 0.111, 1.23456789, 0.87654321],
            "specuni_p_absent": [0.77, 0.77, 0.77, 0.08, 0.08],
            "specuni_trunk_norag_0": [0.91, -0.42, 0.08, 2.41, 1.15],
        }
    )

    # Pass 2 re-scores gated qid=10 with shifted member means/stds + new IsoRefine v2 & Modular NP v2 written rows
    pass2_gated = pl.DataFrame(
        {
            "qid": [10, 10, 10, 10],
            "ik14": ["M10A", "M10B", "W_IR_1", "W_MN_1"],
            "metric_key": ["M10A", "M10B", "W_IR_1", "W_MN_1"],
            "smiles": ["CCO", "CCC", "CC(=O)OC", "CCOC(=O)C"],
            "formula": ["C2H6O", "C3H8", "C3H6O2", "C4H8O2"],
            "member": [True, True, False, False],
            "hyp": [False, False, True, True],
            "written": [False, False, True, True],
            "specuni_rag": [2.5, 0.5, 3.1, 2.8],
            "specuni_norag": [2.0, 0.0, 2.4, 2.1],
            "specuni_fwd": [-1.5, -2.5, -1.2, -1.4],
            "phys_e2e_tta": [1.0, 0.0, 1.4, 1.1],
            "specuni_p_absent": [0.95, 0.95, 0.95, 0.95],
            "specuni_trunk_norag_0": [1.8, -0.2, 2.2, 1.9],
        }
    )

    merged = merge_c3_pass2_scores(
        pass1,
        pass2_gated,
        gated_qids=[10],
        drop_legacy_written_ungated=True,
        anchor_pass1_nonwritten=True,
    )

    # Every single Pass-1 non-written row (both gated qid=10 and ungated qid=20) must be 0.0 ULP bit-identical!
    merged_nonw = merged.filter(~pl.col("written")).sort(["qid", "ik14"])
    p1_sorted = pass1.sort(["qid", "ik14"])
    assert merged_nonw.height == p1_sorted.height
    for col in ("specuni_rag", "specuni_norag", "specuni_fwd", "phys_e2e_tta", "specuni_p_absent", "specuni_trunk_norag_0"):
        a = p1_sorted[col].to_numpy().view(np.uint64)
        b = merged_nonw[col].to_numpy().view(np.uint64)
        assert np.array_equal(a, b), f"Pass-1 non-written column {col} drifted from 0.0 ULP!"

    # Newly written Pass-2 rows entered for qid=10 with Pass-1 calibrated p_absent=0.77 and affine-aligned scores
    merged_w = merged.filter(pl.col("written"))
    assert set(merged_w["ik14"].to_list()) == {"W_IR_1", "W_MN_1"}
    assert np.allclose(merged_w["specuni_p_absent"].to_numpy(), 0.77)

    # Also verify inject_c3_gated_written never duplicates an existing Pass-1 member key
    inj, inj_stats = inject_c3_gated_written(
        pass1.select("qid", "ik14", "metric_key", "smiles", "formula", "member", "hyp", "written"),
        pass2_gated.filter(pl.col("written")).with_columns(pl.Series("w_rank", [1, 2], dtype=pl.Int32)),
        gated_qids=[10],
        k_written_with_db=48,
        k_written_empty_db=48,
        workers=1,
    )
    assert inj_stats["written_injected"] == 2
    assert inj.filter(pl.col("qid") == 10)["metric_key"].n_unique() == inj.filter(pl.col("qid") == 10).height


def test_run_v10_stage_cli_validation_fail_closed(run_stage_mod, tmp_path: Path) -> None:
    """CLI validation keeps default OFF untouched and fails closed on missing FH / donor bank."""
    fh_ckpt = tmp_path / "writer_v5.pt"
    fh_ckpt.write_bytes(b"fh")
    fh_idx = tmp_path / "fh_idx"
    fh_idx.mkdir()
    ir_ckpt = tmp_path / "ir_best.pt"
    ir_ckpt.write_bytes(b"ir")
    mn_ckpt = tmp_path / "mn_best.pt"
    mn_ckpt.write_bytes(b"mn")
    mn_bank = tmp_path / "mn_bank"
    mn_bank.mkdir()

    def _ns(**kw):
        base = dict(
            specgen_v4_ckpt=None,
            specgen_v4_donor_store=None,
            isorefine_v2_ckpt=None,
            modular_np_retriever_ckpt=None,
            modular_np_donor_bank=None,
            fh_writer_ckpt=None,
            fh_index_dir=None,
        )
        base.update(kw)
        return argparse.Namespace(**base)

    # Default OFF -> passes with no FormulaHead
    run_stage_mod._validate_specgen_v4_cli_args(_ns())

    # IsoRefine v2 without FormulaHead -> fails fast
    with pytest.raises(ValueError, match="FormulaHead"):
        run_stage_mod._validate_specgen_v4_cli_args(_ns(isorefine_v2_ckpt=ir_ckpt))

    # Modular NP v2 without donor bank -> fails fast
    with pytest.raises(ValueError, match="modular-np-donor-bank"):
        run_stage_mod._validate_specgen_v4_cli_args(
            _ns(modular_np_retriever_ckpt=mn_ckpt, fh_writer_ckpt=fh_ckpt, fh_index_dir=fh_idx)
        )

    # Both IsoRefine v2 + Modular NP v2 with valid FormulaHead & bank -> passes
    run_stage_mod._validate_specgen_v4_cli_args(
        _ns(
            isorefine_v2_ckpt=ir_ckpt,
            modular_np_retriever_ckpt=mn_ckpt,
            modular_np_donor_bank=mn_bank,
            fh_writer_ckpt=fh_ckpt,
            fh_index_dir=fh_idx,
        )
    )


def test_build_release_gate_and_commit_stub_for_isorefine_and_modular_np(
    build_v10_mod, release_kernel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Staged IsoRefine v2 + Modular NP v2 pass build + release_gate + commit_stub and fail closed on tampering."""
    # Confirm Kaggle quota guard & rerun flag parser remain 100% intact
    assert release_kernel.DEFAULT_COMMIT_STUB_ONLY is True
    for truthy in ("1", "true", "True", "TRUE", "yes"):
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", truthy)
        assert release_kernel._parse_rerun_flag() is True
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    assert release_kernel._parse_rerun_flag() is False
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "")
    assert release_kernel._parse_rerun_flag() is False
    for ambiguous in ("0", "false", "False"):
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", ambiguous)
        with pytest.raises(ValueError, match="ambiguous"):
            release_kernel._parse_rerun_flag()
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)

    # Build minimal synthetic repo + input artifacts for stage_v10_dataset
    src_in = tmp_path / "inputs"
    su_ckpt = src_in / "specuni/m0/ema_stage2b.pt"
    su_ckpt.parent.mkdir(parents=True)
    su_ckpt.write_bytes(b"specuni-payload")
    c1_ckpt = src_in / "c1/best.pt"
    c1_ckpt.parent.mkdir(parents=True)
    c1_ckpt.write_bytes(b"c1-payload")
    lib_dir = src_in / "library_open_v2"
    (lib_dir / "spectra_store").mkdir(parents=True)
    pl.DataFrame({"key": ["K1"], "smiles": ["CCO"], "formula": ["C2H6O"]}).write_parquet(lib_dir / "structures.parquet")
    for fn in build_v10_mod.LIBRARY_STORE_FILES:
        if fn.endswith(".parquet"):
            pl.DataFrame({"mol_id": [0], "precursor_mz": [47.049]}).write_parquet(lib_dir / "spectra_store" / fn)
        else:
            (lib_dir / "spectra_store" / fn).write_bytes(b"lib-store-" + fn.encode())

    ir_ckpt = src_in / "isorefine/v2_cotrain_ls0/best.pt"
    ir_ckpt.parent.mkdir(parents=True)
    ir_ckpt.write_bytes(b"isorefine-v2-weights-payload")

    mn_ckpt = src_in / "modular_np/donor_retriever_v1/best.pt"
    mn_ckpt.parent.mkdir(parents=True)
    mn_ckpt.write_bytes(b"modular-np-retriever-v1-payload")
    mn_bank = src_in / "modular_np/donor_bank_masked"
    mn_bank.mkdir(parents=True)
    for fn in MODULAR_NP_DONOR_BANK_FILES:
        (mn_bank / fn).write_bytes(b"bank-" + fn.encode())

    # Patch only _copy_src_tree and audit_transitive_casmi_imports so staging runs in milliseconds
    def _fake_copy_src(_src: Path, dst: Path) -> int:
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "__init__.py").write_text("")
        return 60

    monkeypatch.setattr(build_v10_mod, "_copy_src_tree", _fake_copy_src)
    monkeypatch.setattr(build_v10_mod, "audit_transitive_casmi_imports", lambda *_a, **_kw: [])

    out_ds = tmp_path / "staged_v10"
    build_v10_mod.stage_v10_dataset(
        repo_root=REPO,
        arm_name="test_v13_ir_mn",
        specuni_ckpts=[("m0_c1rag", su_ckpt)],
        c1_ckpt=c1_ckpt,
        c1_min_prob=0.80,
        quarantine=False,
        specembed_ckpt=None,
        specembed_index_dir=None,
        library_gnps_dir=lib_dir,
        out_dir=out_ds,
        dataset_slug="marvintmb/casmi-v10-release",
        formula_head={"enabled": True, "writer_relpath": "engines/writer_v5/best_bf16.pt", "index_relpath": "formula/index"},
        isorefine_v2_ckpt=ir_ckpt,
        isorefine_v2_k_written=32,
        modular_np_retriever_ckpt=mn_ckpt,
        modular_np_donor_bank=mn_bank,
        modular_np_k_written=16,
        commit_stub=True,
    )
    hdr = json.loads((out_ds / "casmi-v10-release.json").read_text())

    assert hdr["isorefine_v2"]["enabled"] is True
    assert hdr["isorefine_v2"]["k_written"] == 32
    assert hdr["isorefine_v2"]["trunk_relpath"] == hdr["specuni_relpaths"][0]
    assert hdr["modular_np_v2"]["enabled"] is True
    assert hdr["modular_np_v2"]["k_written"] == 16

    # 1. Release gate PASSES on intact staged dataset (patch AST check since src was mocked)
    with mock.patch("casmi.v10_native.release_gate.audit_transitive_casmi_imports", return_value=[]):
        rep_ok = check_staged_dataset(out_ds)
    assert rep_ok.passed, f"Expected PASS, got fails: {[c.code for c in rep_ok.hard_fails]}"

    # 2. Release gate FAILS CLOSED when IsoRefine v2 SHA-256 is tampered
    hdr_path = out_ds / "casmi-v10-release.json"
    orig_hdr_txt = hdr_path.read_text()
    bad_hdr = json.loads(orig_hdr_txt)
    bad_hdr["isorefine_v2"]["ckpt_sha256"] = "0" * 64
    hdr_path.write_text(json.dumps(bad_hdr, indent=2, sort_keys=True) + "\n")
    _write_manifest(out_ds)
    with mock.patch("casmi.v10_native.release_gate.audit_transitive_casmi_imports", return_value=[]):
        rep_bad_ir = check_staged_dataset(out_ds)
    assert "ISOREFINE_CKPT_HASH_MISMATCH" in {c.code for c in rep_bad_ir.hard_fails}

    # Restore header & manifest, then test Modular NP v2 missing bank file fails closed
    hdr_path.write_text(orig_hdr_txt)
    bank_role = out_ds / hdr["modular_np_v2"]["donor_bank_relpath"] / "role_masks.npy"
    role_bytes = bank_role.read_bytes()
    bank_role.unlink()
    _write_manifest(out_ds)
    with mock.patch("casmi.v10_native.release_gate.audit_transitive_casmi_imports", return_value=[]):
        rep_bad_mn = check_staged_dataset(out_ds)
    assert not rep_bad_mn.passed
    bank_role.write_bytes(role_bytes)
    _write_manifest(out_ds)

    # 3. Commit-stub preflight PASSES on staged IsoRefine v2 + Modular NP v2 dataset, and FAILS if bank file missing
    comp = tmp_path / "comp"
    comp.mkdir()
    raw_test = comp / "test.parquet"
    raw_test.write_bytes(b"visible-test-bytes")
    raw_sample = comp / "sample_submission.csv"
    raw_sample.write_text("molecule_id,smiles\nMOL_1,CCO\nMOL_2,CCO\n")
    raw_assets = tmp_path / "assets"
    (raw_assets / "data/db").mkdir(parents=True)
    (raw_assets / "wheels").mkdir(parents=True)
    (raw_assets / "wheels/dummy-0.1-py3-none-any.whl").write_bytes(b"whl")
    (raw_assets / "data/db/structures.parquet").write_bytes(b"db")
    (raw_assets / "casmi-assets.json").write_text("{}")
    _write_manifest(raw_assets)
    raw_overlay = tmp_path / "overlay"
    (raw_overlay / "src/casmi").mkdir(parents=True)
    (raw_overlay / "src/casmi/__init__.py").write_text("")
    (raw_overlay / "casmi-overlay.json").write_text(json.dumps({"mode": "full"}))
    raw_writer = tmp_path / "writer"
    (raw_writer / "src/casmi").mkdir(parents=True)
    (raw_writer / "src/casmi/__init__.py").write_text("")
    (raw_writer / "casmi-writer.json").write_text(json.dumps({"arguments": {}}))
    (raw_writer / "w.bin").write_bytes(b"w")
    _write_manifest(raw_writer)
    raw_v7 = tmp_path / "pkg_v7"
    v7_files_m: dict[str, dict[str, object]] = {}
    for rel_f in release_kernel.V7_FORMULA_HEAD_NEEDED:
        fp = raw_v7 / rel_f
        fp.parent.mkdir(parents=True, exist_ok=True)
        payload = b"fh-asset-" + rel_f.encode()
        fp.write_bytes(payload)
        v7_files_m[rel_f] = {"bytes": len(payload), "sha256": _sha256_bytes(payload)}
    v7_marker = raw_v7 / "casmi-c3-v7.json"
    v7_marker.write_text(json.dumps({"files": v7_files_m}))
    raw_rt = tmp_path / "runtime"
    raw_rt.mkdir()
    (raw_rt / "site.tar.zst").write_bytes(b"rt")
    rt_marker = raw_rt / release_kernel.RUNTIME
    rt_marker.write_text(json.dumps({"site": "site.tar.zst"}))
    _write_manifest(raw_rt)

    t_sha = _sha256_bytes(raw_test.read_bytes())
    s_sha = _sha256_bytes(raw_sample.read_bytes())
    monkeypatch.setattr(release_kernel, "VISIBLE_TEST_SHA256", t_sha)
    monkeypatch.setattr(release_kernel, "VISIBLE_TEST_BYTES", raw_test.stat().st_size)
    monkeypatch.setattr(release_kernel, "VISIBLE_SAMPLE_SHA256", s_sha)
    monkeypatch.setattr(release_kernel, "VISIBLE_SAMPLE_BYTES", raw_sample.stat().st_size)
    monkeypatch.setattr(release_kernel, "_probe_cuda_preflight", lambda: {"available": False, "device_count": 0, "devices": []})

    hdr_pin = json.loads(orig_hdr_txt)
    hdr_pin["commit_stub"] = {"enabled": True, "test_sha256": t_sha, "sample_sha256": s_sha}
    hdr_path.write_text(json.dumps(hdr_pin, indent=2, sort_keys=True) + "\n")
    _write_manifest(out_ds)

    sub_out = tmp_path / "stub_out"
    res = release_kernel.run_commit_stub_preflight(
        raw_test=raw_test,
        raw_sample=raw_sample,
        raw_assets=raw_assets,
        raw_overlay=raw_overlay,
        raw_writer=raw_writer,
        raw_v10=out_ds,
        v10_header=hdr_pin,
        v7_marker=v7_marker,
        runtime_marker=rt_marker,
        catalogue_attached=False,
        out_dir=sub_out,
    )
    assert res is not None and res["stub_active"] is True
    assert (sub_out / "submission.csv").is_file()

    # Removing a Modular NP donor bank file causes commit-stub preflight to fail closed!
    bank_role.unlink()
    with pytest.raises(FileNotFoundError, match="modular_np_v2.donor_bank"):
        release_kernel.run_commit_stub_preflight(
            raw_test=raw_test,
            raw_sample=raw_sample,
            raw_assets=raw_assets,
            raw_overlay=raw_overlay,
            raw_writer=raw_writer,
            raw_v10=out_ds,
            v10_header=hdr_pin,
            v7_marker=v7_marker,
            runtime_marker=rt_marker,
            catalogue_attached=False,
            out_dir=tmp_path / "stub_out_fail",
        )


def test_v13_writer_trunk_resolution_and_union_specgen_score_preservation(run_stage_mod) -> None:
    """Trunk resolver picks data10x_v1 over v26_physics[0], and union preserves SpecGen v4 score & source."""
    ckpts = [
        Path("runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt"),
        Path("runs/specuni/data10x_v1_sev2_pf3/ema_stage2b.pt"),
        Path("runs/specuni/v25_freshtrunk_sev2_pf3/ema_stage2b.pt"),
    ]
    resolved = run_stage_mod._resolve_writer_trunk_ckpt(ckpts, None)
    assert "data10x_v1_sev2_pf3" in str(resolved)
    explicit = Path("runs/specuni/custom/ema_stage2b.pt")
    assert run_stage_mod._resolve_writer_trunk_ckpt(ckpts, explicit) == explicit

    # SpecGen v4 emits `a`/`specgen_score` + `specgen_source` (not `w_score`/`source`); union must preserve both!
    sg_df = pl.DataFrame(
        {
            "qid": [7],
            "smiles": ["CCO"],
            "ik14": ["LFQSCWFLJHTTHZ"],
            "metric_key": ["LFQSCWFLJHTTHZ"],
            "formula": ["C2H6O"],
            "a": [-1.25],
            "specgen_score": [-1.25],
            "specgen_source": ["specgen_v4"],
            "w_rank": [1],
            "fh_rank": [1],
            "fh_prob": [0.9],
            "fh_logp": [-0.1],
        }
    )
    ir_df = pl.DataFrame(
        {
            "qid": [7],
            "smiles": ["CCC"],
            "ik14": ["ATUOYWHBWRKTHZ"],
            "metric_key": ["ATUOYWHBWRKTHZ"],
            "formula": ["C3H8"],
            "w_score": [-0.75],
            "w_rank": [1],
            "fh_rank": [1],
            "fh_prob": [0.9],
            "fh_logp": [-0.1],
            "source": ["isorefine_v2"],
        }
    )
    unioned, _ = union_pass2_written_candidates([ir_df, sg_df], max_per_qid=16, workers=1)
    by_src = {r["source"]: r["w_score"] for r in unioned.iter_rows(named=True)}
    assert by_src["isorefine_v2"] == pytest.approx(-0.75)
    assert by_src["specgen_v4"] == pytest.approx(-1.25)


def test_select_v10_native_slate_member_rank_s2_and_strips_s2() -> None:
    """member_rank_col='s2' ranks DB members by s2 and edits/written by release, stripping s2 when keep_s2=False."""
    from casmi.v10_native.serve import select_v10_native_slate

    slots = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 1],
            "ik14": ["M_LOWS2_HIREL0", "M_HIS2_LOREL00", "E_HIREL0000000", "E_LOREL0000000", "W_ONLY00000000"],
            "smiles": ["C", "CC", "CCC", "CCCC", "CCCCC"],
            "member": [True, True, False, False, False],
            "written": [False, False, False, False, True],
            "generated": [False, False, True, True, True],
            "release": [10.0, 1.0, 9.0, 2.0, 5.0],
            "s2": [0.1, 9.9, 1.0, 9.9, None],
        }
    )
    sel_s2, _ = select_v10_native_slate(
        slots, k=3, k_member=1, k_edit=1, k_written=1, member_rank_col="s2", keep_s2=False, workers=1
    )
    assert "s2" not in sel_s2.columns
    chosen = set(sel_s2["ik14"].to_list())
    assert chosen == {"M_HIS2_LOREL00", "E_HIREL0000000", "W_ONLY00000000"}

    sel_rel, _ = select_v10_native_slate(
        slots, k=3, k_member=1, k_edit=1, k_written=1, member_rank_col="release", keep_s2=False, workers=1
    )
    assert set(sel_rel["ik14"].to_list()) == {"M_LOWS2_HIREL0", "E_HIREL0000000", "W_ONLY00000000"}


def test_decode_isorefine_v2_forwards_autocast_dtype() -> None:
    """Verify decode_isorefine_v2_blind passes explicit fp32 & autocast_dtype into GuidedDecodeWorkspace."""
    import inspect

    from casmi.v10_native.specgen_serve import decode_isorefine_v2_blind

    src = inspect.getsource(decode_isorefine_v2_blind)
    assert "autocast_dtype=amp_dt" in src
    assert "fp32=(amp_dt is None)" in src
    assert "peak_vram_gib" in src


def test_run_v10_stage_pack_used_scans_only_and_pass2_guards(run_stage_mod, tmp_path: Path) -> None:
    """Verify _pack_query_spectra_for_v10 packs only referenced scans and Pass-2 guards stay intact."""
    import inspect

    # Build a synthetic SpectrumStore with 5 scans, but queries only reference scan 2!
    store_dir = tmp_path / "spectra_store"
    store_dir.mkdir()
    (store_dir / "adducts.txt").write_text("[M+H]+")
    np.save(store_dir / "mz.npy", np.array([100.0, 200.0, 150.0, 250.0, 300.0], dtype=np.float64))
    np.save(store_dir / "intensity.npy", np.array([1.0, 0.5, 1.0, 0.8, 1.0], dtype=np.float32))
    np.save(store_dir / "peak_off.npy", np.array([0, 1, 2, 3, 4, 5], dtype=np.int64))
    np.save(store_dir / "ce.npy", np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32))
    pl.DataFrame(
        {
            "mol_id": [0, 1, 2, 3, 4],
            "adduct_id": [0, 0, 0, 0, 0],
            "precursor_mz": [101.0, 201.0, 151.0, 251.0, 301.0],
            "lib_id": [0, 0, 0, 0, 0],
            "domain_id": [0, 0, 0, 0, 0],
            "high_res": [1, 1, 1, 1, 1],
        }
    ).write_parquet(store_dir / "meta.parquet")

    q_path = tmp_path / "queries.parquet"
    pl.DataFrame(
        {
            "qid": [42],
            "spectra": [[2]],
            "precursor_mz": [151.0],
            "adduct": ["[M+H]+"],
        }
    ).write_parquet(q_path)
    out_pack = tmp_path / "packed"
    packed_q = run_stage_mod._pack_query_spectra_for_v10(q_path, store_dir, out_pack, max_scans=16)
    assert packed_q["spectra"].to_list() == [[2]]
    from casmi.e2s.kpack import PackedSpectra

    ps = PackedSpectra.load(out_pack)
    assert int(ps.kept.sum()) == 1 and bool(ps.kept[2]), f"Expected only referenced scan 2 packed, got kept={ps.kept.tolist()}"

    # Verify Pass-2 guards in _run_specgen_v4_c3_pass2 source
    p2_src = inspect.getsource(run_stage_mod._run_specgen_v4_c3_pass2)
    assert "promote_matched_full_slots=True" in p2_src
    assert "global_exclude_keys=" in p2_src
    assert "v4_embargo_keys=" in p2_src
    assert "mn_data_dir" in p2_src
    assert "--c1-se-inject" not in p2_src
    assert p2_src.count("--rag-c1-exclude-keys-json") == 1
    # Verify Pass-1 multi-GPU shard launcher DOES forward --c1-se-inject
    main_src = inspect.getsource(run_stage_mod.main)
    assert '"--c1-se-inject"' in main_src


def test_build_query_scans_from_real_spectrum_store_and_retriever_pack(tmp_path: Path) -> None:
    """build_query_scans_from_store works on a real SpectrumStore (pos/neg adducts, no .polarity/.ce_ev attr)."""
    from casmi.generate.donor_retriever import pack_query_scans_for_retriever
    from casmi.spectra import SpectrumStore
    from casmi.v10_native.specgen_serve import build_query_scans_from_store

    store_dir = tmp_path / "store"
    store_dir.mkdir()
    (store_dir / "adducts.txt").write_text("[M+H]+\n[M-H]-")
    np.save(store_dir / "mz.npy", np.array([100.0, 150.0, 120.0, 180.0], dtype=np.float64))
    np.save(store_dir / "intensity.npy", np.array([1.0, 0.4, 0.9, 0.3], dtype=np.float32))
    np.save(store_dir / "peak_off.npy", np.array([0, 2, 4], dtype=np.int64))
    np.save(store_dir / "ce.npy", np.array([20.0, 40.0], dtype=np.float32))
    pl.DataFrame(
        {
            "mol_id": [0, 1],
            "adduct_id": [0, 1],
            "precursor_mz": [201.1, 199.1],
            "lib_id": [0, 0],
            "domain_id": [0, 0],
            "high_res": [1, 1],
        }
    ).write_parquet(store_dir / "meta.parquet")

    st = SpectrumStore(store_dir)
    scans = build_query_scans_from_store(st, [0, 1])
    assert len(scans) == 2
    assert scans[0].polarity == 1 and scans[0].adduct == "[M+H]+"
    assert scans[1].polarity == -1 and scans[1].adduct == "[M-H]-"
    packed = pack_query_scans_for_retriever(scans, 200.1, max_peaks=16)
    assert int(packed["p_mask"].sum()) == 4
    assert set(packed["p_pol"][packed["p_mask"]].tolist()) == {1, 2}


def test_pass2_writer_prep_reuse_and_overlap_preserves_exact_order_and_provenance(
    run_stage_mod, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Pass-2 shared trunk/donor_store/acquired reuse + overlapped Modular NP prep keeps 0.0 ULP order & provenance."""
    import argparse
    import types

    import torch

    import casmi.analogs_embed as ae_mod
    import casmi.generate.donor_retriever as dr_mod
    import casmi.generate.modular_np as mnp_mod
    import casmi.v10_native.specgen_serve as sgs
    import casmi.writer.specgen_v4 as sg4_mod
    from casmi.v10_native.serve import V10NativeConfig

    # 1. can_reuse_specgen_acquired exact check
    cfg_a = types.SimpleNamespace(spectra=8, peaks=128)
    cfg_b = types.SimpleNamespace(spectra=8, peaks=128)
    cfg_c = types.SimpleNamespace(spectra=8, peaks=64)
    v1 = types.SimpleNamespace(tokens=("C", "O", "N"))
    v2 = types.SimpleNamespace(tokens=("C", "O", "N"))
    v3 = types.SimpleNamespace(tokens=("C", "O", "S"))
    assert sgs.can_reuse_specgen_acquired(types.SimpleNamespace(config=cfg_a, vocab=v1), types.SimpleNamespace(config=cfg_b, vocab=v2))
    assert not sgs.can_reuse_specgen_acquired(types.SimpleNamespace(config=cfg_a, vocab=v1), types.SimpleNamespace(config=cfg_c, vocab=v2))
    assert not sgs.can_reuse_specgen_acquired(types.SimpleNamespace(config=cfg_a, vocab=v1), types.SimpleNamespace(config=cfg_b, vocab=v3))

    # 2. End-to-end Pass-2 writer prep wiring with lightweight fakes:
    #    - 1 trunk load, 1 donor_store load, 1 build_specgen_acquired_from_store call across IsoRefine + SpecGen
    #    - Overlapped Modular NP CPU prep
    #    - Exact [IsoRefine v2, Modular NP v2, SpecGen v4] priority order & 0.0 ULP union output!
    store_dir = tmp_path / "q_store"
    store_dir.mkdir()
    (store_dir / "adducts.txt").write_text("[M+H]+")
    np.save(store_dir / "mz.npy", np.array([100.0, 150.0], dtype=np.float64))
    np.save(store_dir / "intensity.npy", np.array([1.0, 0.5], dtype=np.float32))
    np.save(store_dir / "peak_off.npy", np.array([0, 2], dtype=np.int64))
    np.save(store_dir / "ce.npy", np.array([20.0], dtype=np.float32))
    pl.DataFrame(
        {"mol_id": [0], "adduct_id": [0], "precursor_mz": [181.07], "lib_id": [0], "domain_id": [0], "high_res": [1]}
    ).write_parquet(store_dir / "meta.parquet")

    donor_dir = tmp_path / "donor_store"
    donor_dir.mkdir()
    (donor_dir / "meta.json").write_text(json.dumps({"specembed_ckpt_sha256": "a" * 64}))
    lib_dir = tmp_path / "lib_gnps"
    lib_dir.mkdir()
    (lib_dir / "structures.parquet").write_bytes(b"")
    bank_dir = tmp_path / "mn_bank"
    bank_dir.mkdir()
    ir_ckpt = tmp_path / "ir.pt"
    sg_ckpt = tmp_path / "sg.pt"
    mn_ckpt = tmp_path / "mn.pt"
    se_ckpt = tmp_path / "se.pt"
    su_ckpt = tmp_path / "su.pt"
    for p in (ir_ckpt, sg_ckpt, mn_ckpt, se_ckpt, su_ckpt):
        p.write_bytes(b"ckpt")

    counters = {"trunk_loads": 0, "donor_loads": 0, "acq_builds": 0, "mn_loads": 0}
    sentinel_trunk = object()
    sentinel_donor = types.SimpleNamespace(n_donors=10)
    fake_model = types.SimpleNamespace(config=cfg_a, vocab=v1)

    def _fake_load_ir(*_a, **_kw):
        counters["trunk_loads"] += 1
        return fake_model, sentinel_trunk, {"ckpt": str(ir_ckpt)}

    def _fake_load_sg(*_a, preloaded_trunk=None, preloaded_donor_store=None, **_kw):
        if preloaded_trunk is None:
            counters["trunk_loads"] += 1
        if preloaded_donor_store is None:
            counters["donor_loads"] += 1
        return (
            fake_model,
            preloaded_trunk if preloaded_trunk is not None else sentinel_trunk,
            preloaded_donor_store if preloaded_donor_store is not None else sentinel_donor,
            {"ckpt": str(sg_ckpt), "reused_trunk": preloaded_trunk is not None, "reused_donor_store": preloaded_donor_store is not None},
        )

    class _FakeDonorStore:
        def __init__(self, _p):
            counters["donor_loads"] += 1
            self.n_donors = 10

    def _fake_acq(_store, raw_scans, _vocab, *, peaks):
        counters["acq_builds"] += 1
        return {"peaks": peaks}, [np.asarray(s, dtype=np.int64) for s in raw_scans]

    ir_out = pl.DataFrame(
        {
            "qid": [1, 1],
            "smiles": ["CCO", "CCC"],
            "ik14": ["IRKEY000000001", "SHAREDKEY00001"],
            "metric_key": ["IRKEY000000001", "SHAREDKEY00001"],
            "formula": ["C2H6O", "C3H8"],
            "w_score": [-0.5, -0.8],
            "w_rank": pl.Series([1, 2], dtype=pl.Int32),
            "fh_rank": pl.Series([1, 1], dtype=pl.Int32),
            "fh_prob": [0.9, 0.9],
            "fh_logp": [-0.1, -0.1],
            "source": ["isorefine_v2", "isorefine_v2"],
            "member": [False, False],
            "hyp": [True, True],
            "written": [True, True],
            "generated": [True, True],
            "in_library": [False, False],
        }
    )
    mn_out = pl.DataFrame(
        {
            "qid": [1, 1],
            "smiles": ["CCCC", "CCC"],
            "ik14": ["MNKEY000000001", "SHAREDKEY00001"],
            "metric_key": ["MNKEY000000001", "SHAREDKEY00001"],
            "formula": ["C4H10", "C3H8"],
            "w_score": [0.95, 0.99],
            "w_rank": pl.Series([1, 2], dtype=pl.Int32),
            "fh_rank": pl.Series([1, 1], dtype=pl.Int32),
            "fh_prob": [0.9, 0.9],
            "fh_logp": [-0.1, -0.1],
            "source": ["modular_np_v2", "modular_np_v2"],
            "member": [False, False],
            "hyp": [True, True],
            "written": [True, True],
            "generated": [True, True],
            "in_library": [False, False],
        }
    )
    sg_out = pl.DataFrame(
        {
            "qid": [1],
            "smiles": ["CCCCC"],
            "ik14": ["SGKEY000000001"],
            "metric_key": ["SGKEY000000001"],
            "formula": ["C5H12"],
            "w_score": [-0.3],
            "w_rank": pl.Series([1], dtype=pl.Int32),
            "fh_rank": pl.Series([1], dtype=pl.Int32),
            "fh_prob": [0.9],
            "fh_logp": [-0.1],
            "source": ["specgen_v4"],
            "member": [False],
            "hyp": [True],
            "written": [True],
            "generated": [True],
            "in_library": [False],
        }
    )

    monkeypatch.setattr(sgs, "validate_specgen_specembed_compatibility", lambda *_a, **_kw: None)
    monkeypatch.setattr(ae_mod, "load_specembed_checkpoint", lambda *_a, **_kw: (object(), {"d_model": 4}))
    monkeypatch.setattr(
        ae_mod,
        "encode_query_bags_specembed",
        lambda *_a, **_kw: (torch.ones((1, 4), dtype=torch.float32), np.array([1], dtype=np.int64), np.array([False])),
    )
    monkeypatch.setattr(sgs, "load_isorefine_v2_bundle", _fake_load_ir)
    monkeypatch.setattr(sgs, "load_specgen_v4_bundle", _fake_load_sg)
    monkeypatch.setattr(sg4_mod, "SpecEmbedDonorStore", _FakeDonorStore)
    monkeypatch.setattr(sgs, "build_specgen_acquired_from_store", _fake_acq)
    monkeypatch.setattr(sgs, "extract_isorefine_pass1_seeds", lambda *_a, **_kw: ([["CC"]], [[0.5]], {1: {"SEEDKEY0000001"}}))
    monkeypatch.setattr(sgs, "decode_isorefine_v2_blind", lambda *_a, **_kw: (ir_out, {"rows_out": 2}))
    monkeypatch.setattr(sgs, "decode_specgen_v4_blind", lambda *_a, **_kw: (sg_out, {"rows_out": 1}))
    monkeypatch.setattr(dr_mod.DonorEmbeddingBank, "load", classmethod(lambda cls, _p: object()))
    monkeypatch.setattr(dr_mod, "load_donor_retriever", lambda *_a, **_kw: object())

    def _fake_mn_load_default(*_a, **_kw):
        counters["mn_loads"] += 1
        return types.SimpleNamespace(donor_bank=None)

    monkeypatch.setattr(mnp_mod.ModularNPIndex, "load_default", classmethod(lambda cls, *_a, **_kw: _fake_mn_load_default()))
    seen_mn_seed_excl: list[dict] = []

    def _fake_mn_assemble(*_a, per_qid_exclude_keys=None, **_kw):
        seen_mn_seed_excl.append(dict(per_qid_exclude_keys or {}))
        return mn_out, {"rows_out": 2}

    monkeypatch.setattr(sgs, "assemble_modular_np_v2_blind", _fake_mn_assemble)

    captured_p2_slate: list[pl.DataFrame] = []

    def _fake_single_shard(*, preselected_slate, work_dir, skip_post_allocation=False, pass2_anchored_new_only=False, **_kw):
        assert skip_post_allocation is True
        assert pass2_anchored_new_only is True
        captured_p2_slate.append(preselected_slate)
        work_dir.mkdir(parents=True, exist_ok=True)
        preselected_slate.with_columns(
            pl.lit(1.0, dtype=pl.Float64).alias("specuni_rag"),
            pl.lit(1.0, dtype=pl.Float64).alias("specuni_norag"),
            pl.lit(1.0, dtype=pl.Float64).alias("specuni_fwd"),
            pl.lit(0.5, dtype=pl.Float64).alias("specuni_p_absent"),
        ).write_parquet(work_dir / "scored_slate.parquet")
        return {"wall_s": 0.01}

    monkeypatch.setattr(run_stage_mod, "_run_single_shard", _fake_single_shard)

    pass1_scored = pl.DataFrame(
        {
            "qid": [1],
            "ik14": ["DBMEM000000001"],
            "metric_key": ["DBMEM000000001"],
            "smiles": ["CC"],
            "formula": ["C2H6"],
            "member": [True],
            "hyp": [False],
            "written": [False],
            "generated": [False],
            "in_library": [False],
            "specuni_rag": [2.0],
            "specuni_norag": [2.0],
            "specuni_fwd": [2.0],
            "specuni_p_absent": [0.9],
        }
    )
    pre_slate = pass1_scored.drop(["specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent"])
    fh_preds = pl.DataFrame(
        {"qid": [1], "formula": ["C2H6O"], "fh_rank": pl.Series([1], dtype=pl.Int32), "fh_prob": [0.9], "fh_logp": [-0.1]}
    )
    pack_q = pl.DataFrame({"qid": [1], "spectra": [[0]]})
    args = argparse.Namespace(
        work=tmp_path / "work",
        writer_work=tmp_path / "ww",
        test_dir=tmp_path / "td",
        library_gnps=lib_dir,
        c1_ckpt=tmp_path / "c1.pt",
        specembed_ckpt=se_ckpt,
        specembed_index=None,
        flash_corpus_dir=None,
        sample=tmp_path / "s.csv",
        native_bf16=False,
        v11_unify_bundle=None,
        slot_fill_weights=None,
        specgen_v4_ckpt=sg_ckpt,
        specgen_v4_donor_store=donor_dir,
        specgen_v4_trunk_ckpt=None,
        specgen_v4_specembed_ckpt=se_ckpt,
        specgen_v4_c3_gate_frac=1.0,
        specgen_v4_k_written=16,
        specgen_v4_k_written_empty_db=48,
        specgen_v4_split_mode="top1_only",
        specgen_v4_keep_legacy_ungated=False,
        isorefine_v2_ckpt=ir_ckpt,
        isorefine_v2_trunk_ckpt=None,
        isorefine_v2_c3_gate_frac=1.0,
        isorefine_v2_k_written=32,
        isorefine_v2_split_mode="top1_only",
        modular_np_retriever_ckpt=mn_ckpt,
        modular_np_donor_bank=bank_dir,
        modular_np_db_structures=None,
        modular_np_hydrolysis_dir=None,
        modular_np_k_written=16,
        modular_np_v4_clean=False,
        fh_db_structures=None,
        ortho_package_v7=None,
        ortho_e2e_ckpt=None,
        ortho_tc_ckpt=None,
        ortho_tcv2_ckpt=None,
        ortho_fwd5_ckpt=None,
        ortho_fwd45_ckpt=None,
        v11_pl_config=None,
    )
    km = {
        "CC": "DBMEM000000001",
        "CCO": "IRKEY000000001",
        "CCC": "SHAREDKEY00001",
        "CCCC": "MNKEY000000001",
        "CCCCC": "SGKEY000000001",
    }
    _merged, _slots, _km, tel = run_stage_mod._run_specgen_v4_c3_pass2(
        pass1_scored=pass1_scored,
        pre_slate=pre_slate,
        slots_df=pre_slate,
        fh_preds=fh_preds,
        pack_queries=pack_q,
        query_store_dir=store_dir,
        spectra_dir=tmp_path / "spec_pack",
        pack_q_path=tmp_path / "pq.parquet",
        devs=["cpu"],
        args=args,
        ckpt_paths=[su_ckpt],
        cfg=V10NativeConfig(),
        ortho_enabled_any=False,
        km=dict(km),
        workers=1,
    )

    # Zero redundant loads/builds!
    assert counters == {"trunk_loads": 1, "donor_loads": 1, "acq_builds": 1, "mn_loads": 1}
    assert tel["shared_writer_trunk"] is True
    assert tel["shared_donor_store"] is True
    assert tel["shared_acquired"] is True
    assert tel["overlapped_modular_np_prep"] is True
    assert seen_mn_seed_excl == [{1: {"SEEDKEY0000001"}}]

    # Exact canonical [IsoRefine v2, Modular NP v2, SpecGen v4] union order & provenance (0.0 ULP vs direct union)!
    ref_union, _ = sgs.union_pass2_written_candidates(
        [ir_out, mn_out, sg_out],
        max_per_qid=48,
        seed_exclude_by_qid={1: {"SEEDKEY0000001"}},
        key_map=dict(km),
        workers=1,
    )
    got_w = captured_p2_slate[0].filter(pl.col("written"))
    assert got_w["metric_key"].to_list() == ref_union["metric_key"].to_list()
    assert got_w["smiles"].to_list() == ref_union["smiles"].to_list()
    # Shared key `SHAREDKEY00001` at rank 2 in both IR and MN MUST keep IsoRefine v2 provenance (priority 0 < 1)!
    shared_row = ref_union.filter(pl.col("metric_key") == "SHAREDKEY00001")
    assert shared_row["source"].to_list() == ["isorefine_v2"]


def test_pass2_rescoring_union_rag_merge_and_skip_post_alloc_0ulp(run_stage_mod, tmp_path: Path) -> None:
    """Verify shard union_rag_hits merge, skip_post_allocation=True, and anchored Pass-2 merge are 0.0 ULP exact."""
    from casmi.v10_native.serve import V10NativeConfig
    from casmi.v10_native.specgen_serve import merge_c3_pass2_scores

    s0 = tmp_path / "sh0"
    s1 = tmp_path / "sh1"
    s0.mkdir()
    s1.mkdir()

    def _mk_shard(d: Path, qid: int, rag0: list[float], nr0: list[float]) -> None:
        pl.DataFrame(
            {
                "qid": [qid, qid],
                "ik14": [f"M{qid:013d}", f"W{qid:013d}"],
                "metric_key": [f"M{qid:013d}", f"W{qid:013d}"],
                "smiles": ["CCO", "CCC"],
                "formula": ["C2H6O", "C3H8"],
                "member": [True, False],
                "written": [False, True],
                "hyp": [False, True],
                "ana_tan": [0.0, 0.77],
                "ana_s1": [0.0, 0.42],
                "__m0_rag": rag0,
                "__m0_norag": nr0,
                "__m0_fwd": nr0,
                "__m0_pabs": [0.2, 0.2],
            }
        ).write_parquet(d / "shard_scores.parquet")
        pl.DataFrame(
            {"qid": [qid], "mol_id": [10 + qid], "lib_row": [100 + qid], "sim": [0.85]}
        ).write_parquet(d / "union_rag_hits.parquet")
        (d / "union_rag_qids.json").write_text(json.dumps([qid]))

    _mk_shard(s0, 10, [1.5, 2.2], [1.2, 1.9])
    _mk_shard(s1, 20, [0.8, 1.4], [0.7, 1.1])

    cfg = V10NativeConfig()
    km = {"CCO": "M0000000000010", "CCC": "W0000000000010"}

    # Full merge (Pass 1 style): merges union_rag_hits.parquet + union_rag_qids.json & allocates top25
    out_full = tmp_path / "serve_full"
    run_stage_mod._merge_shards_and_allocate(
        [s0, s1], 1, cfg=cfg, key_map=km, out_serve_dir=out_full, workers=1, skip_post_allocation=False
    )
    assert (out_full / "union_rag_hits.parquet").is_file()
    assert json.loads((out_full / "union_rag_qids.json").read_text()) == [10, 20]
    assert (out_full / "top25.parquet").is_file()

    # Pass-2 merge (skip_post_allocation=True): skips consensus/allocation/top25 while scored_slate is 0.0 ULP identical!
    out_fast = tmp_path / "serve_fast"
    run_stage_mod._merge_shards_and_allocate(
        [s0, s1], 1, cfg=cfg, key_map=km, out_serve_dir=out_fast, workers=1, skip_post_allocation=True
    )
    assert (out_fast / "scored_slate.parquet").is_file()
    assert not (out_fast / "top25.parquet").exists()

    df_full = pl.read_parquet(out_full / "scored_slate.parquet")
    df_fast = pl.read_parquet(out_fast / "scored_slate.parquet")
    for col in ("specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent", "ana_tan", "ana_s1"):
        np.testing.assert_array_equal(df_full[col].to_numpy(), df_fast[col].to_numpy())

    # Anchored merge preserves Pass-1 non-written ana_tan/ana_s1 (0.91/0.55) at 0.0 ULP while keeping Pass-2 written (0.77/0.42)!
    pass1 = df_full.filter(~pl.col("written")).with_columns(
        pl.lit(0.91, dtype=pl.Float64).alias("ana_tan"),
        pl.lit(0.55, dtype=pl.Float64).alias("ana_s1"),
    )
    merged_full = merge_c3_pass2_scores(pass1, df_full, [10, 20], anchor_pass1_nonwritten=True)
    merged_fast = merge_c3_pass2_scores(pass1, df_fast, [10, 20], anchor_pass1_nonwritten=True)
    for col in ("specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent", "ana_tan", "ana_s1"):
        np.testing.assert_array_equal(merged_full[col].to_numpy(), merged_fast[col].to_numpy())
    assert merged_fast.filter(~pl.col("written"))["ana_tan"].to_list() == [0.91, 0.91]
    assert merged_fast.filter(pl.col("written"))["ana_tan"].to_list() == [0.77, 0.77]
