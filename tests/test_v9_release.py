"""Focused unit tests for `v9-release` Kaggle serving prep, FormulaHead rescue, and constrained grammar wiring."""

from __future__ import annotations

import inspect
import json
import py_compile
import sys
from pathlib import Path

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from casmi.v8_unify.formula_recall import select_window_rescue_formulas  # noqa: E402
from scripts.v9_release.build_kaggle_release import stage_v9_dataset  # noqa: E402


def test_formula_rescue_selects_only_missing_high_prob_formulas() -> None:
    fh_df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2],
            "formula": ["C10H12O2", "C10H14O3", "C11H10O", "C8H10N4O2", "C9H12O2"],
            "fh_rank": [1, 2, 3, 1, 2],
            "fh_prob": [0.70, 0.20, 0.03, 0.85, 0.10],
        }
    )
    existing = pl.DataFrame({"qid": [1, 2], "formula": ["C10H12O2", "C8H10N4O2"]})
    resc = select_window_rescue_formulas(fh_df, existing, top_k=3, min_prob=0.05)
    assert resc.select("qid", "formula").to_dicts() == [
        {"qid": 1, "formula": "C10H14O3"},
        {"qid": 2, "formula": "C9H12O2"},
    ]


def test_constrained_grammar_wired_in_c3_decode() -> None:
    from kaggle.writer.c3_v7_infer import infer_v7
    from scripts.aligned.w1_c3_rescue import _decode_slices

    sig_dec = inspect.signature(_decode_slices)
    assert "strict_smiles" in sig_dec.parameters
    assert "temperature" in sig_dec.parameters
    assert sig_dec.parameters["strict_smiles"].default is False
    assert sig_dec.parameters["temperature"].default == 1.0

    sig_inf = inspect.signature(infer_v7)
    assert sig_inf.parameters["strict_smiles"].default == "none"
    assert sig_inf.parameters["temperature"].default == 1.0


def test_stage_v9_dataset_rejects_pc_sid_and_stages_clean_and_hybrid(tmp_path: Path) -> None:
    # Build tiny synthetic checkpoints and bundles
    su2 = tmp_path / "su2.pt"
    su3 = tmp_path / "su3.pt"
    su4 = tmp_path / "su4.pt"
    f45 = tmp_path / "fwd45.pt"
    f5 = tmp_path / "fwd5.pt"
    for p in (su2, su3, su4, f45, f5):
        p.write_bytes(b"tiny-ckpt-fixture")

    bad_bundle = tmp_path / "bad/model_bundle.json"
    bad_bundle.parent.mkdir(parents=True, exist_ok=True)
    bad_bundle.write_text(json.dumps({"version": "v8-unify-v1", "bad": "pc_sids"}))
    with pytest.raises(ValueError, match="pc_sid"):
        stage_v9_dataset(
            repo_root=REPO_ROOT,
            serve_mode="clean_su234",
            bundle_json=bad_bundle,
            specuni_ckpts=[("v2", su2)],
            out_dir=tmp_path / "out_bad",
        )

    good_bundle = tmp_path / "v9_clean_su234_s2anchor/model_bundle.json"
    good_bundle.parent.mkdir(parents=True, exist_ok=True)
    good_bundle.write_text(json.dumps({"version": "v8-unify-v1", "arm1": {"w_phys": 0.24}}))

    out_clean = tmp_path / "ds_clean"
    rep_clean = stage_v9_dataset(
        repo_root=REPO_ROOT,
        serve_mode="clean_su234",
        bundle_json=good_bundle,
        specuni_ckpts=[("v2", su2), ("v3", su3), ("v4", su4)],
        out_dir=out_clean,
    )
    assert rep_clean["serve_mode"] == "clean_su234"
    hdr = json.loads((out_clean / "casmi-v9-release.json").read_text())
    assert hdr["serve_mode"] == "clean_su234"
    assert hdr["specuni_relpaths"] == [
        "specuni/v2/ema_stage2b.pt",
        "specuni/v3/ema_stage2b.pt",
        "specuni/v4/ema_stage2b.pt",
    ]
    assert hdr["formula_rescue"] == {"enabled": True, "tol_ppm": 20.0, "top_k": 3, "min_prob": 0.05}
    assert hdr["constrained_grammar"] == {"strict_smiles": "constrained", "temperature": 1.15}
    meta = json.loads((out_clean / "dataset-metadata.json").read_text())
    assert meta["isPrivate"] is True
    manifest = json.loads((out_clean / "casmi-release.json").read_text())
    assert "model_bundle.json" in manifest["files"]
    assert "scripts/v9_release/run_v9_stage.py" in manifest["files"]

    out_hyb = tmp_path / "ds_hybrid"
    rep_hyb = stage_v9_dataset(
        repo_root=REPO_ROOT,
        serve_mode="hybrid_e0_fwd5_su23",
        bundle_json=good_bundle,
        specuni_ckpts=[("v2", su2), ("v3", su3)],
        fwd45_ckpt=f45,
        fwd5_ckpt=f5,
        out_dir=out_hyb,
    )
    assert rep_hyb["serve_mode"] == "hybrid_e0_fwd5_su23"
    hdr_h = json.loads((out_hyb / "casmi-v9-release.json").read_text())
    assert hdr_h["fwd45_relpath"] == "fwd45/ema_fixed.pt"
    assert hdr_h["fwd5_relpath"] == "fwd5/ema_fixed.pt"
    assert (out_hyb / "fwd5/ema_fixed.pt").is_file()


def test_v9_kaggle_kernel_and_metadata_valid() -> None:
    k_py = REPO_ROOT / "kaggle/v9_release/casmi_arm_v9_release.py"
    k_meta = REPO_ROOT / "kaggle/v9_release/kernel-metadata.json"
    assert k_py.is_file()
    assert k_meta.is_file()
    py_compile.compile(str(k_py), doraise=True)
    py_compile.compile(str(REPO_ROOT / "scripts/v9_release/run_v9_stage.py"), doraise=True)
    meta = json.loads(k_meta.read_text())
    assert meta["is_private"] is True
    assert meta["enable_internet"] is False
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert "marvintmb/casmi-v9-release" in meta["dataset_sources"]


def test_stage_v91_su3467_with_c1_matcher(tmp_path: Path) -> None:
    ckpts = {}
    for name in ("su3", "su4", "su6", "su7", "c1"):
        p = tmp_path / f"{name}.pt"
        p.write_bytes(b"tiny-ckpt-v91")
        ckpts[name] = p
    bundle = tmp_path / "v91_clean_su3467_s2anchor/model_bundle.json"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    bundle.write_text(json.dumps({"version": "v8-unify-v1", "arm1": {"w_phys": 0.25}}))

    out_dir = tmp_path / "ds_v91"
    rep = stage_v9_dataset(
        repo_root=REPO_ROOT,
        serve_mode="clean_su3467",
        bundle_json=bundle,
        specuni_ckpts=[("v3", ckpts["su3"]), ("v4", ckpts["su4"]), ("v6", ckpts["su6"]), ("v7_arch", ckpts["su7"])],
        c1_ckpt=ckpts["c1"],
        c1_prob_thresh=0.80,
        c1_weight=35.0,
        c1_min_peaks=2,
        out_dir=out_dir,
    )
    assert rep["serve_mode"] == "clean_su3467"
    hdr = json.loads((out_dir / "casmi-v9-release.json").read_text())
    assert hdr["specuni_relpaths"] == [
        "specuni/v3/ema_stage2b.pt",
        "specuni/v4/ema_stage2b.pt",
        "specuni/v6/ema_stage2b.pt",
        "specuni/v7_arch/ema_stage2b.pt",
    ]
    assert hdr["c1_matcher"] == {
        "relpath": "c1_matcher/v2/best.pt",
        "prob_thresh": 0.80,
        "weight": 35.0,
        "min_peaks": 2,
    }
    manifest = json.loads((out_dir / "casmi-release.json").read_text())
    assert "c1_matcher/v2/best.pt" in manifest["files"]
    assert "src/casmi/v8_unify/serve_c1_matcher.py" in manifest["files"]
    assert (out_dir / "stage_a_fast/manifest.json").is_file()
