"""Red-team edge-case & release-integrity tests for Kaggle `v10-release` (Pure `v10-Native`).

Verifies:
  1. SpecEmbed-ANN edge cases: unknown adducts, empty spectra (`0` peaks), huge `>300`-peak
     scans, `>20`-scan bags, and `0`-scan queries -> `0` NaNs, valid embeddings.
  2. Union RAG (`build_union_rag_hits`): RRF merge of `SpecEmbed-ANN` + `FlashHybrid`,
     polarity-matched `lib_row` selection, and strict V4 embargo (`v4_leak_check == 0`).
  3. FP16 extreme magnitudes & missing/NaN auxiliary columns in `allocate_v10_native_slots` ->
     `0` NaNs, `0` duplicate `metric_key`s, exact top-25 unique `metric_key`s.
  4. `0`-candidate / unreadable query fallback in `write_submission_from_top25` and strict
     `verify_submission_csv` enforcement (exact sample IDs/order, 1..25 valid SMILES, 0 dup mkeys).
  5. Transitive AST import completeness of `scripts/v10_release/run_v10_stage.py` against `src/`.
  6. Fail-fast mount guard (`unlocalized`) and zero legacy engine (`package-v7`, `e2e`, `fwd`,
     `treecross`, `pc_sids`) references in `kaggle/v10_release/`.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from casmi.analogs_embed import (  # noqa: E402
    SpecEmbedConfig,
    SpecEmbedEncoder,
    build_union_rag_hits,
    encode_query_bags_specembed,
)
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.v10_native.serve import (  # noqa: E402
    V10NativeDecisionParams,
    _ensure_nonnull_formulas,
    allocate_v10_native_slots,
    select_v10_native_slate,
)
from scripts.v10_release.build_kaggle_v10 import audit_transitive_casmi_imports  # noqa: E402
from scripts.v10_release.run_v10_stage import verify_submission_csv, write_submission_from_top25  # noqa: E402


def _make_mini_store(
    store_dir: Path,
    *,
    spectra: list[tuple[np.ndarray, np.ndarray, float, str, str, int]],
    adducts: list[str] | None = None,
) -> SpectrumStore:
    """Create a tiny valid `SpectrumStore` on disk for CPU unit tests."""
    store_dir.mkdir(parents=True, exist_ok=True)
    add_names = adducts if adducts is not None else ["[M+H]+", "[M-H]-", "[M+Na]+"]
    add_to_id = {name: i for i, name in enumerate(add_names)}
    (store_dir / "adducts.txt").write_text("\n".join(add_names))

    mz_parts: list[np.ndarray] = []
    int_parts: list[np.ndarray] = []
    offsets = [0]
    rows_meta: list[dict] = []
    for idx, (mz, inten, pmz, adduct, mode, mol_id) in enumerate(spectra):
        mz_a = np.asarray(mz, dtype=np.float32)
        in_a = np.asarray(inten, dtype=np.float32)
        mz_parts.append(mz_a)
        int_parts.append(in_a)
        offsets.append(offsets[-1] + len(mz_a))
        rows_meta.append(
            {
                "spec_id": idx,
                "mol_id": mol_id,
                "lib": "test_lib",
                "domain": "test",
                "high_res": True,
                "adduct": adduct,
                "mode": mode,
                "precursor_mz": float(pmz),
                "ppm": 5.0,
                "n_peaks": int(len(mz_a)),
                "adduct_id": int(add_to_id.get(adduct, -1)),
                "lib_id": 0,
                "domain_id": 0,
            }
        )

    np.save(store_dir / "mz.npy", np.concatenate(mz_parts) if mz_parts else np.zeros(0, dtype=np.float32))
    np.save(store_dir / "intensity.npy", np.concatenate(int_parts) if int_parts else np.zeros(0, dtype=np.float32))
    np.save(store_dir / "peak_off.npy", np.asarray(offsets, dtype=np.int64))
    np.save(store_dir / "ce.npy", np.full((len(spectra), 3), 20.0, dtype=np.float32))
    pl.DataFrame(rows_meta).write_parquet(store_dir / "meta.parquet")
    return SpectrumStore(store_dir)


def test_specembed_redteam_edge_cases_zero_nans(tmp_path: Path) -> None:
    """Unknown adducts, 0-peak spectra, >300-peak scans, >20-scan bags, and 0-scan bags -> 0 NaNs."""
    rng = np.random.default_rng(42)
    huge_mz = np.sort(rng.uniform(50.0, 600.0, size=380)).astype(np.float32)
    huge_int = rng.uniform(0.01, 1.0, size=380).astype(np.float32)

    specs: list[tuple[np.ndarray, np.ndarray, float, str, str, int]] = [
        # Scan 0: 0-peak empty spectrum
        (np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), 250.1, "[M+H]+", "positive", 1),
        # Scan 1: unknown adduct + negative mode
        (np.array([100.1, 150.2, 220.0], dtype=np.float32), np.array([0.2, 0.5, 1.0], dtype=np.float32), 250.1, "[M+WEIRD_ADDUCT]-", "negative", 2),
        # Scan 2: NaN precursor + extreme intensities
        (np.array([80.0, 120.0], dtype=np.float32), np.array([1e6, 1e-6], dtype=np.float32), float("nan"), "[M+H]+", "positive", 3),
    ]
    # Scans 3..26: 24 huge >300-peak scans for a >20-scan bag
    for i in range(24):
        specs.append((huge_mz, huge_int, 610.3 + i * 0.01, "[M+H]+", "positive", 10))

    store = _make_mini_store(tmp_path / "q_store", spectra=specs)
    cfg = SpecEmbedConfig(d_model=32, n_layers=1, n_heads=4, n_freq=8, max_peaks=96)
    model = SpecEmbedEncoder(cfg).eval()

    pack_queries = pl.DataFrame(
        {
            "qid": [1, 2, 3, 4, 5],
            "spectra": [
                [0],                 # 0-peak spectrum
                [1],                 # unknown adduct negative
                [2],                 # NaN precursor
                list(range(3, 27)),  # 24 scans x 380 peaks
                [],                  # 0-scan bag
            ],
        }
    )
    z_q, qids, is_neg = encode_query_bags_specembed(
        model, pack_queries, store, torch.device("cpu"), use_fp16=False
    )
    assert z_q.shape == (5, 32)
    assert qids.tolist() == [1, 2, 3, 4, 5]
    assert bool(is_neg[1]) is True
    assert bool(is_neg[3]) is False
    assert torch.isfinite(z_q).all(), "SpecEmbed produced NaN/Inf on edge-case spectra!"


def test_union_rag_v4_embargo_and_polarity_matching(tmp_path: Path) -> None:
    """Union RAG enforces exclude_keys (v4_leak_check=0) and selects polarity-matched lib_rows."""
    q_store = _make_mini_store(
        tmp_path / "q_store",
        spectra=[
            (np.array([100.1, 150.2], dtype=np.float32), np.array([0.4, 1.0], dtype=np.float32), 200.1, "[M+H]+", "positive", 1),
            (np.array([110.1, 160.2], dtype=np.float32), np.array([0.5, 1.0], dtype=np.float32), 210.1, "[M-H]-", "negative", 2),
        ],
    )
    cfg = SpecEmbedConfig(d_model=16, n_layers=1, n_heads=4, n_freq=4, max_peaks=32)
    model = SpecEmbedEncoder(cfg).eval()
    ckpt_p = tmp_path / "specembed.pt"
    torch.save({"cfg": cfg.to_dict(), "state_dict": model.state_dict()}, ckpt_p)

    # Mini library_gnps cache with 4 keys (key_0 is embargoed!)
    idx_dir = tmp_path / "se_cache"
    idx_dir.mkdir()
    lib_keys = ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"]
    emb = np.eye(4, 16, dtype=np.float16)
    np.save(idx_dir / "embeddings.npy", emb)
    pl.DataFrame(
        {
            "key": lib_keys,
            "mol_id": [10, 20, 30, 40],
            "rep_lib_row": [0, 1, 2, 3],
            "pos_lib_row": [100, 101, 102, 103],
            "neg_lib_row": [200, 201, -1, 203],
        }
    ).write_parquet(idx_dir / "keys.parquet")

    ref_root = tmp_path / "ref_lib"
    ref_root.mkdir()
    pl.DataFrame({"mol_id": [10, 20, 30, 40], "key": lib_keys}).write_parquet(ref_root / "structures.parquet")

    # Flash hits include the embargoed key_0 and valid key_3
    fl_hits = tmp_path / "flash_hits.parquet"
    pl.DataFrame(
        {
            "qid": [1, 1, 2, 2],
            "mol_id": [10, 40, 10, 20],
            "lib_row": [0, 3, 0, 1],
            "sim": [0.99, 0.85, 0.98, 0.90],
        }
    ).write_parquet(fl_hits)

    pack_q = pl.DataFrame({"qid": [1, 2], "spectra": [[0], [1]]})
    out_p, stats = build_union_rag_hits(
        pack_q,
        q_store,
        ckpt_p,
        idx_dir,
        ref_root,
        tmp_path / "union_hits.parquet",
        torch.device("cpu"),
        flash_hits=fl_hits,
        flash_reference_root=ref_root,
        exclude_keys={"AAAAAAAAAAAAAA"},
        se_top=3,
        fl_top=2,
        out_top=3,
        use_fp16=False,
    )
    assert stats["v4_leak_check"] == 0
    df = pl.read_parquet(out_p)
    assert 10 not in df["mol_id"].to_list(), "Embargoed mol_id leaked into Union RAG hits!"
    assert (df["sim"] > 0.0).all() and df["sim"].is_finite().all()
    # qid=1 is positive -> should use pos_lib_row (101, 102, 103)
    q1_rows = set(df.filter(pl.col("qid") == 1)["lib_row"].to_list())
    assert q1_rows <= {101, 102, 103}
    # qid=2 is negative -> mol_id 20/40 use neg_lib_row (201, 203), mol_id 30 falls back to rep_lib_row (2)
    q2_rows = set(df.filter(pl.col("qid") == 2)["lib_row"].to_list())
    assert q2_rows <= {201, 203, 2}


def test_fp16_extreme_magnitudes_and_zero_dup_metric_keys() -> None:
    """Extreme magnitudes & NaN auxiliary cols -> 0 NaNs, 0 dup metric_keys, exact top-25."""
    smiles_pool = [f"C{'C' * i}O" for i in range(1, 35)]
    # Add duplicate stereoisomer / tautomer drawings sharing metric_key
    smiles_dup = ["CCO", "OCC", "CC(=O)O", "O=C(O)C"] + smiles_pool
    n = len(smiles_dup)
    df = pl.DataFrame(
        {
            "qid": [1] * n,
            "ik14": [f"KEY{i:011d}" for i in range(n)],
            "smiles": smiles_dup,
            "member": [i < n - 4 for i in range(n)],
            "written": [i >= n - 4 for i in range(n)],
            "q": [float("nan") if i % 5 == 0 else (1e4 if i == 0 else -1e4 + i) for i in range(n)],
            "prior": [float("inf") if i == 1 else -5.0 for i in range(n)],
            "f0": [float("-inf") if i == 2 else -1.0 * i for i in range(n)],
            "specuni_rag": [float(1e4 - i * 100.0) for i in range(n)],
            "specuni_p_absent": [0.9999] * n,
        }
    )
    slate, km = select_v10_native_slate(df, k=30, k_member=26, k_written=4, k_edit=0, workers=1)
    # Re-attach finite specuni_rag/p_absent for allocator
    scores, top25, _, diag = allocate_v10_native_slots(
        slate, params=V10NativeDecisionParams(), top_slots=25, key_map=km, workers=1
    )
    assert np.isfinite(scores).all()
    assert diag["dup_metric_key_qids"] == 0
    assert top25.height == 1
    assert len(top25["smiles"][0]) == 25


def test_zero_candidate_query_fallback_and_csv_verification(tmp_path: Path) -> None:
    """0-candidate queries fall back cleanly to Stage-A CSV or CCO; verify_submission_csv passes."""
    sample_p = tmp_path / "sample_submission.csv"
    with sample_p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["M1", "CCO"])
        w.writerow(["M2", "CCO"])
        w.writerow(["M3", "CCO"])

    queries_p = tmp_path / "queries.parquet"
    pl.DataFrame({"qid": [10, 20, 30], "molecule_id": ["M1", "M2", "M3"]}).write_parquet(queries_p)

    # Only M1 has v10 predictions (25 unique compounds); M2 falls back to Stage-A; M3 falls back to CCO
    top25 = pl.DataFrame(
        {
            "qid": [10],
            "smiles": [[f"C{'C' * i}O" for i in range(1, 26)]],
        }
    )
    fb_p = tmp_path / "stage_a.csv"
    with fb_p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["M1", "CCO"])
        w.writerow(["M2", "CCC;CCCC"])

    out_csv = tmp_path / "submission.csv"
    wstats = write_submission_from_top25(top25, queries_p, sample_p, out_csv, fallback_csv=fb_p)
    assert wstats == {"total_rows": 3, "v10_rows": 1, "stage_a_fallback_rows": 1, "const_fallback_rows": 1}

    ver = verify_submission_csv(out_csv, sample_p, workers=1)
    assert ver["rows"] == 3
    assert ver["duplicate_metric_keys"] == 0
    assert ver["max_answers"] == 25

    # Red-team: duplicate metric_key in CSV MUST fail verify_submission_csv
    bad_csv = tmp_path / "bad_dup.csv"
    with bad_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["M1", "CCO;OCC"])
        w.writerow(["M2", "CCC"])
        w.writerow(["M3", "CCCC"])
    with pytest.raises(ValueError, match="duplicate metric_keys"):
        verify_submission_csv(bad_csv, sample_p, workers=1)


def test_ensure_nonnull_formulas_backfills_written_hypotheses() -> None:
    """Written/edit hypotheses with null formulas get exact consistent RDKit formulas per packed row."""
    df = pl.DataFrame(
        {
            "qid": [1, 1, 2, 2],
            "ik14": ["K1", "K2", "K1", "K3"],
            "row": [0, 1, 0, 2],
            "smiles": ["CCO", "CC(=O)O", "CCO", "c1ccccc1"],
            "formula": ["C2H6O", None, None, ""],
        }
    )
    out = _ensure_nonnull_formulas(df)
    assert out["formula"].null_count() == 0
    fmap = dict(out.select("row", "formula").unique().iter_rows())
    assert fmap[0] == "C2H6O"
    assert fmap[1] == "C2H4O2"
    assert fmap[2] == "C6H6"
    # Every packed row maps to exactly one formula (required by library_pack._live_drawings)
    assert not out.select("row", "formula").unique()["row"].is_duplicated().any()


def test_transitive_ast_imports_and_kaggle_kernel_guards(tmp_path: Path) -> None:
    """Verify AST transitive import completeness (v10_release + stage_a_fast), zero legacy engines, and mount guard."""
    import ast

    run_stage = REPO_ROOT / "scripts/v10_release/run_v10_stage.py"
    missing = audit_transitive_casmi_imports([run_stage], REPO_ROOT / "src")
    assert missing == [], f"Unresolved transitive casmi.* imports in v10_release: {missing}"

    # Verify all stage_a_fast overlay & writer files parse cleanly and newly-introduced modules exist
    stage_a_overlay_map = {
        "casmi/cache.py": REPO_ROOT / "kaggle/frozen_w1_updates/src/casmi/cache.py",
        "casmi/generate/morgan_rows.py": REPO_ROOT / "kaggle/frozen_w1_updates/src/casmi/generate/morgan_rows.py",
        "casmi/inverse/catalogue.py": REPO_ROOT / "kaggle/frozen_w1_updates/src/casmi/inverse/catalogue.py",
        "casmi/molgraph.py": REPO_ROOT / "kaggle/frozen_w1_updates/src/casmi/molgraph.py",
        "casmi/chem.py": REPO_ROOT / "kaggle/overlay_s2o/src/casmi/chem.py",
        "casmi/spectral_tail.py": REPO_ROOT / "kaggle/overlay_s2o/src/casmi/spectral_tail.py",
        "casmi/submit.py": REPO_ROOT / "kaggle/overlay_s2o/src/casmi/submit.py",
        "casmi/forward/score.py": REPO_ROOT / "kaggle/overlay_s2o/src/casmi/forward/score.py",
    }
    present_overlay = {rel: p for rel, p in stage_a_overlay_map.items() if p.is_file()}
    assert "casmi/generate/morgan_rows.py" in present_overlay
    assert "casmi/spectral_tail.py" in present_overlay
    for rel, p in present_overlay.items():
        ast.parse(p.read_text(encoding="utf-8"), filename=rel)
    w1_p = REPO_ROOT / "kaggle/writer/w1.py"
    assert w1_p.is_file()
    ast.parse(w1_p.read_text(encoding="utf-8"), filename=str(w1_p))

    kernel_p = REPO_ROOT / "kaggle/v10_release/casmi_arm_v10_release.py"
    meta_p = REPO_ROOT / "kaggle/v10_release/kernel-metadata.json"
    kernel_txt = kernel_p.read_text(encoding="utf-8")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))

    # Zero legacy Stage-B engines or package-v7 in kernel & metadata
    for forbidden in ("casmi-package-v7", "casmi-c3-v7.json", "e2e_tta", "fwd45", "fwd5", "treecross", "pc_sid"):
        assert forbidden not in kernel_txt.lower(), f"Forbidden legacy token {forbidden!r} in v10 kernel"
    assert "marvintmb/casmi-package-v7" not in meta["dataset_sources"]
    assert "marvintmb/casmi-v10-release" in meta["dataset_sources"]

    # Import kernel module and test fail-fast mount guard `unlocalized`
    spec = importlib.util.spec_from_file_location("casmi_arm_v10_release_mod", kernel_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    fake_input = tmp_path / "fake_kaggle_input"
    fake_input.mkdir()
    (fake_input / "secret.bin").write_bytes(b"x")
    fake_tree = tmp_path / "fake_tree"
    fake_tree.mkdir()
    (fake_tree / "stray_link").symlink_to(fake_input / "secret.bin")

    old_root = mod.LANE.root
    try:
        mod.LANE.root = str(fake_input).rstrip("/") + "/"
        hits = mod.unlocalized(fake_tree, [str(fake_input / "secret.bin")])
        assert len(hits) == 2
        clean_tree = tmp_path / "clean_tree"
        clean_tree.mkdir()
        (clean_tree / "local.bin").write_bytes(b"y")
        assert mod.unlocalized(clean_tree, [str(clean_tree)]) == []
    finally:
        mod.LANE.root = old_root
