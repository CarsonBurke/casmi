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
    ce_arr = np.full((len(spectra), 6), np.nan, dtype=np.float32)
    ce_arr[:, 0] = 20.0
    np.save(store_dir / "ce.npy", ce_arr)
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
    import hashlib as _hl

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
    (idx_dir / "meta.json").write_text(
        json.dumps(
            {
                "model": {"arch": "specembed_ann_v1", "d_model": 16},
                "dim": 16,
                "ckpt_digest": {"sha256": _hl.file_digest(ckpt_p.open("rb"), "sha256").hexdigest()},
            }
        )
    )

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

    # v10/v11-Unify strictly forbids legacy v7 LightGBM stage2/placement/model_bundle and pc_sid tokens
    # (Forward-v5 ZeroCE, Forward-v4.5 [M+Na]+, and the `zero_pc_sids` compliance check are intentional).
    kernel_chk = kernel_txt.lower().replace("zero_pc_sids", "")
    for forbidden in ("stage2_v5", "placement-v7", "v7_stage2_infer", "model_bundle", "pc_sid"):
        assert forbidden not in kernel_chk, f"Forbidden legacy token {forbidden!r} in v10 kernel"
    assert "marvintmb/casmi-package-v7" in meta["dataset_sources"]
    assert "marvintmb/casmi-v10-release" in meta["dataset_sources"]

    # Import kernel module and test fail-fast mount guard `unlocalized` + minimal V7_ORTHO_NEEDED list
    spec = importlib.util.spec_from_file_location("casmi_arm_v10_release_mod", kernel_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert set(mod.V7_ORTHO_NEEDED) == {
        "engines.json",
        "engines/e2e/ema_fixed.pt",
        "engines/e2e_backbone/ema_5176.pt",
        "engines/forward/ema_fixed.pt",
        "engines/treecross/ema_fixed.pt",
    }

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


def test_audit_transitive_casmi_imports_verifies_symbols(tmp_path: Path) -> None:
    """P2-4: `audit_transitive_casmi_imports` AST-verifies imported symbols (catches missing `pack_spectra`)."""
    bad_script = tmp_path / "bad_imports.py"
    bad_script.write_text(
        "from casmi.e2s.kpack import pack_spectra\n"
        "from casmi.v10_native.serve import nonexistent_symbol_xyz\n",
        encoding="utf-8",
    )
    missing = audit_transitive_casmi_imports([bad_script], REPO_ROOT / "src")
    assert any("pack_spectra" in m for m in missing), f"Expected missing pack_spectra, got {missing}"
    assert any("nonexistent_symbol_xyz" in m for m in missing), f"Expected missing symbol, got {missing}"

    good_script = tmp_path / "good_imports.py"
    good_script.write_text(
        "from casmi.queries import read_queries\n"
        "from casmi.receipt import write\n",
        encoding="utf-8",
    )
    assert audit_transitive_casmi_imports([good_script], REPO_ROOT / "src") == []


def test_write_submission_without_qid_and_sanitizes_malformed_fallback(tmp_path: Path) -> None:
    """P0-2 + P0-8: `queries.parquet` without `qid` works; malformed `fallback_csv` is deduped, validated, and capped."""
    sample_p = tmp_path / "sample_submission.csv"
    with sample_p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        for mid in ("M0", "M1", "M2"):
            w.writerow([mid, "CCO"])

    # Exact Kaggle test_set.py schema: NO `qid` column!
    queries_p = tmp_path / "queries.parquet"
    pl.DataFrame(
        {
            "mol_id": [100, 101, 102],
            "spectra": [[0], [1], [2]],
            "molecule_id": ["M0", "M1", "M2"],
        }
    ).write_parquet(queries_p)

    # M0 (row index qid=0) has v10 predictions; M1 falls back to dirty Stage-A row (>25, dupes, invalid);
    # M2 has only invalid Stage-A SMILES -> falls back cleanly to FALLBACK_SMILES ("CCO").
    top25 = pl.DataFrame({"qid": [0], "smiles": [["CCO", "CCC"]]})
    dirty_fb = ["NOT_A_SMILES", "CCO", "OCC"] + [f"C{'C' * i}O" for i in range(2, 32)]
    fb_p = tmp_path / "stage_a.csv"
    with fb_p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["M0", "CCO"])
        w.writerow(["M1", ";".join(dirty_fb)])
        w.writerow(["M2", "BAD_SMI_1;BAD_SMI_2"])

    out_csv = tmp_path / "submission.csv"
    stats = write_submission_from_top25(top25, queries_p, sample_p, out_csv, fallback_csv=fb_p, workers=1)
    assert stats == {"total_rows": 3, "v10_rows": 1, "stage_a_fallback_rows": 1, "const_fallback_rows": 1}

    ver = verify_submission_csv(out_csv, sample_p, workers=1)
    assert ver["rows"] == 3
    assert ver["duplicate_metric_keys"] == 0
    assert ver["max_answers"] == 25


def _tiny_specuni_cfg(
    *,
    denoise_mode: str = "raw",
    use_library_rag: bool = False,
    use_c1_readout: bool = False,
):
    from casmi.specuni.config import SpecUniConfig

    return SpecUniConfig(
        d_mol=16,
        mol_layers=1,
        mol_heads=2,
        frag_layers=1,
        frag_heads=2,
        noise_layers=1,
        d_spec=16,
        spec_layers=1,
        spec_heads=2,
        d_cross=16,
        cross_layers=1,
        cross_heads=2,
        d_duel=16,
        duel_axial_layers=1,
        duel_heads=2,
        p_max=16,
        s_max=4,
        denoise_mode=denoise_mode,
        use_library_rag=use_library_rag,
        use_c1_readout=use_c1_readout,
        use_absent_head=True,
        adducts=("[M+H]+", "[M-H]-"),
    )


@pytest.mark.slow(reason="runs 3-model SpecUni ensemble on CPU for pack_sig grouping, RAM cap, and bq=2 parity")
def test_p0_6_prepacked_cache_grouping_ram_cap_and_p1_3_bq2_parity(tmp_path: Path) -> None:
    """P0-6 + P1-3: `score_v10_native_specuni` groups by `pack_sig`, enforces RAM cap, and preserves `bq=2` parity."""
    from dataclasses import asdict

    from casmi.e2s.kpack import PackedSpectra
    from casmi.specuni.model import SpecUni
    from casmi.v10_native.serve import pack_v10_native_candidates, score_v10_native_specuni

    smiles_list = ["CCO", "CCCO", "CCCCO", "CC(=O)O"]
    q_specs = [
        (np.array([45.03, 60.05], dtype=np.float32), np.array([0.4, 1.0], dtype=np.float32), 100.05, "[M+H]+", "positive", i)
        for i in range(3)
    ]
    q_store = _make_mini_store(tmp_path / "q_store", spectra=q_specs, adducts=["[M+H]+", "[M-H]-"])
    spec_dir = tmp_path / "packed_spectra"
    PackedSpectra.build(q_store, ids=np.arange(3, dtype=np.int64), max_peaks=128, power=0.5).save(spec_dir)

    rows = []
    for qid in range(3):
        n_c = 2 + (qid % 2)  # varying candidate counts to exercise sort_by_cands=True with batch_queries=2
        for j in range(n_c):
            smi = smiles_list[(qid + j) % len(smiles_list)]
            rows.append({"qid": qid, "ik14": f"IK{qid:02d}{j:010d}", "smiles": smi, "formula": "C2H6O"})
    slate_df = pl.DataFrame(rows)
    packed_dir = tmp_path / "packed_cands"
    mat_df, _ = pack_v10_native_candidates(slate_df, packed_dir, workers=1)
    qdf = pl.DataFrame({"qid": [0, 1, 2], "spectra": [[0], [1], [2]]})

    # Three checkpoints: m0 ("abc"), m1 ("raw" singleton), m2 ("abc" shared with m0, out-of-order!)
    ckpts: list[Path] = []
    for idx, (seed, dmode) in enumerate(((1, "abc"), (2, "raw"), (3, "abc"))):
        torch.manual_seed(seed)
        cfg = _tiny_specuni_cfg(denoise_mode=dmode)
        m = SpecUni(cfg).eval()
        p = tmp_path / f"specuni_{idx}_{dmode}.pt"
        torch.save({"config": asdict(cfg), "step": 10, "model": m.state_dict()}, p)
        ckpts.append(p)

    dev = torch.device("cpu")
    pm_full: dict[str, dict[str, np.ndarray]] = {}
    r_full, nr_full, fw_full, pa_full, tel_full = score_v10_native_specuni(
        ckpts, packed_dir, spec_dir, mat_df, qdf, None, dev,
        batch_queries=2, share_packed_inputs=True, max_prepack_bytes=900 * 1024 * 1024, per_model_out=pm_full,
    )
    pm_cap: dict[str, dict[str, np.ndarray]] = {}
    r_cap, nr_cap, fw_cap, pa_cap, tel_cap = score_v10_native_specuni(
        ckpts, packed_dir, spec_dir, mat_df, qdf, None, dev,
        batch_queries=2, share_packed_inputs=True, max_prepack_bytes=1, per_model_out=pm_cap,
    )
    r_no, nr_no, fw_no, pa_no, _ = score_v10_native_specuni(
        ckpts, packed_dir, spec_dir, mat_df, qdf, None, dev,
        batch_queries=2, share_packed_inputs=False,
    )
    r_bq1, _, _, pa_bq1, _ = score_v10_native_specuni(
        ckpts, packed_dir, spec_dir, mat_df, qdf, None, dev,
        batch_queries=1, share_packed_inputs=False,
    )

    # Caller model order strictly preserved despite pack_sig grouping
    assert list(pm_full.keys()) == [str(p) for p in ckpts]
    assert [m["denoise_mode"] for m in tel_full["models"]] == ["abc", "raw", "abc"]
    # Hard byte cap strictly enforced
    assert tel_cap["prepacked_cache_peak_mib"] == 0.0
    assert tel_full["prepacked_cache_peak_mib"] < 10.0
    # Shared caching (full & capped) is 0.0 ULP bit-identical to uncached scoring
    for a, b, c in ((r_full, r_cap, r_no), (nr_full, nr_cap, nr_no), (fw_full, fw_cap, fw_no), (pa_full, pa_cap, pa_no)):
        np.testing.assert_allclose(a, c, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(b, c, atol=0.0, rtol=0.0)
    # batch_queries=2 matches batch_queries=1 closely
    np.testing.assert_allclose(r_full, r_bq1, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(pa_full, pa_bq1, atol=1e-4, rtol=1e-4)


def test_p1_2_score_specuni_panel_no_gpu_item_sync_in_run_chunk() -> None:
    """P1-2: `score_specuni_panel._run_one_chunk` has ZERO `.item()` GPU sync stalls (moved to `_flush_pending`)."""
    import ast
    import inspect

    from casmi.specuni.eval import score_specuni_panel

    src = inspect.getsource(score_specuni_panel)
    tree = ast.parse(src)
    run_fn = None
    flush_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_run_one_chunk":
            run_fn = node
        elif isinstance(node, ast.FunctionDef) and node.name == "_flush_pending":
            flush_fn = node
    assert run_fn is not None and flush_fn is not None
    run_calls = [
        n.func.attr
        for n in ast.walk(run_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    ]
    assert "item" not in run_calls, f"GPU sync `.item()` found inside _run_one_chunk: {run_calls}"
    flush_calls = [
        n.func.attr
        for n in ast.walk(flush_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    ]
    assert "isfinite" in flush_calls, "Expected off-GPU numpy `isfinite` check inside _flush_pending"


def test_p0_5_empty_slate_and_all_unfeaturizable_early_return(tmp_path: Path) -> None:
    """P0-5: Empty slate or all-unfeaturizable (`status==2`) candidates return clean empty outputs (no FileNotFoundError)."""
    from dataclasses import asdict

    from casmi.e2s.kpack import PackedSpectra
    from casmi.specuni.model import SpecUni
    from casmi.v10_native.serve import V10NativeConfig, serve_v10_native

    q_store = _make_mini_store(
        tmp_path / "q_store",
        spectra=[(np.array([50.0, 80.0], dtype=np.float32), np.array([0.5, 1.0], dtype=np.float32), 100.0, "[M+H]+", "positive", 1)],
        adducts=["[M+H]+", "[M-H]-"],
    )
    spec_dir = tmp_path / "packed_spectra"
    PackedSpectra.build(q_store, ids=np.array([0], dtype=np.int64), max_peaks=128, power=0.5).save(spec_dir)
    qdf = pl.DataFrame({"qid": [0], "spectra": [[0]]})

    cfg = _tiny_specuni_cfg()
    m = SpecUni(cfg).eval()
    ckpt_p = tmp_path / "su.pt"
    torch.save({"config": asdict(cfg), "step": 1, "model": m.state_dict()}, ckpt_p)

    # Case 1: completely empty slots
    empty_slots = pl.DataFrame(schema={"qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "member": pl.Boolean, "written": pl.Boolean})
    s1 = serve_v10_native(
        slots=empty_slots, pack_queries=qdf, spectra_dir=spec_dir, ckpt_paths=[ckpt_p],
        device=torch.device("cpu"), out_dir=tmp_path / "out_empty", config=V10NativeConfig(), workers=1,
        skip_allocation=True,
    )
    assert s1["empty_slate"] is True
    assert pl.read_parquet(tmp_path / "out_empty/top25.parquet").is_empty()
    assert pl.read_parquet(tmp_path / "out_empty/shard_scores.parquet").is_empty()

    # Case 2: only organometallic / unfeaturizable SMILES (status == 2) -> zero crash on packed.json
    bad_slots = pl.DataFrame(
        {
            "qid": [0, 0],
            "ik14": ["BADPT000000001", "BADFE000000002"],
            "smiles": ["[Pt](Cl)(Cl)", "[Fe+2]"],
            "member": [True, True],
            "written": [False, False],
        }
    )
    s2 = serve_v10_native(
        slots=bad_slots, pack_queries=qdf, spectra_dir=spec_dir, ckpt_paths=[ckpt_p],
        device=torch.device("cpu"), out_dir=tmp_path / "out_bad", config=V10NativeConfig(), workers=1,
    )
    assert s2["empty_slate"] is True
    assert pl.read_parquet(tmp_path / "out_bad/top25.parquet").is_empty()


@pytest.mark.slow(reason="runs full end-to-end v10_release pipeline in 1-shard and 2-shard modes across all 9 hidden-set traps")
def test_end_to_end_synthetic_hidden_set_all_9_traps(tmp_path: Path) -> None:
    """P2-4: End-to-end hidden-set stress test covering ALL 9 red-team traps + 1-shard vs 2-shard exact parity."""
    import os
    import subprocess
    from dataclasses import asdict

    from casmi.analogs_embed import SpecEmbedEncoderV2, SpecEmbedV2Config
    from casmi.isoformer.c1_peakformer import C1PeakFormer, C1PeakFormerConfig
    from casmi.specuni.model import SpecUni

    # 1. Build synthetic query SpectrumStore covering traps (b), (c), (d), (e):
    #   - M0 (qid=0): 20 valid high-res positive scans (>16 -> capped to 16) [trap b]
    #   - M1 (qid=1): 1 negative-mode [M-H]- scan with CE=0.0 [trap c]
    #   - M2 (qid=2): mixed unreadable (low-res, 0-peak, unknown adduct) + 1 valid scan [trap d]
    #   - M3 (qid=3): 0 readable scans (only low-res + 0-peak) -> dropped before live_library, Stage-A fallback [trap e]
    #   - M4 (qid=4), M5 (qid=5): valid positive queries (ensures balanced 2-shard vs 1-shard parity)
    q_store_dir = tmp_path / "test_dir/spectra_store"
    q_store_dir.mkdir(parents=True, exist_ok=True)
    adducts = ["[M+H]+", "[M-H]-"]
    (q_store_dir / "adducts.txt").write_text("\n".join(adducts))

    q_mz_parts: list[np.ndarray] = []
    q_in_parts: list[np.ndarray] = []
    q_offs = [0]
    q_ce_rows: list[list[float]] = []
    q_meta_rows: list[dict] = []

    def _add_q_scan(mz, inten, pmz, adduct, mode, mol_id, *, high_res=True, adduct_id=None, ce_vals=None):
        idx = len(q_meta_rows)
        mza = np.asarray(mz, dtype=np.float32)
        ina = np.asarray(inten, dtype=np.float32)
        q_mz_parts.append(mza)
        q_in_parts.append(ina)
        q_offs.append(q_offs[-1] + len(mza))
        q_ce_rows.append(
            ce_vals if ce_vals is not None else [20.0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan")]
        )
        aid = (adducts.index(adduct) if adduct in adducts else -1) if adduct_id is None else adduct_id
        q_meta_rows.append(
            {
                "spec_id": f"Q{idx}",
                "mol_id": mol_id,
                "lib": "kaggle_test",
                "domain": "test",
                "high_res": high_res,
                "adduct": adduct,
                "mode": mode,
                "precursor_mz": float(pmz),
                "ppm": 5.0,
                "n_peaks": int(len(mza)),
                "adduct_id": int(aid),
                "lib_id": 0,
                "domain_id": 0,
            }
        )
        return idx

    m0_scans = [
        _add_q_scan(
            [60.04, 90.05, 120.08],
            [0.3, 0.7, 1.0],
            180.06,
            "[M+H]+",
            "positive",
            10,
            ce_vals=[10.0 + i, float("nan"), float("nan"), float("nan"), float("nan"), float("nan")],
        )
        for i in range(20)
    ]
    m1_scans = [
        _add_q_scan(
            [55.02, 85.04, 115.06],
            [0.5, 0.8, 1.0],
            178.05,
            "[M-H]-",
            "negative",
            11,
            ce_vals=[0.0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan")],
        )
    ]
    m2_scans = [
        _add_q_scan([70.0, 90.0], [0.5, 1.0], 180.06, "[M+H]+", "positive", 12, high_res=False),  # low-res unreadable
        _add_q_scan([], [], 180.06, "[M+H]+", "positive", 12, high_res=True),                     # 0-peak unreadable
        _add_q_scan([70.0, 90.0], [0.5, 1.0], 180.06, "[M+WEIRD]+", "positive", 12, adduct_id=-1),  # unknown adduct
        _add_q_scan([65.03, 95.06, 130.09], [0.4, 0.9, 1.0], 180.06, "[M+H]+", "positive", 12),   # valid!
    ]
    m3_scans = [
        _add_q_scan([70.0, 90.0], [0.5, 1.0], 180.06, "[M+H]+", "positive", 13, high_res=False),  # low-res only
        _add_q_scan([], [], 180.06, "[M+H]+", "positive", 13, high_res=True),                     # 0-peak only
    ]
    m4_scans = [_add_q_scan([58.04, 88.05, 118.08], [0.3, 0.6, 1.0], 180.06, "[M+H]+", "positive", 14)]
    m5_scans = [_add_q_scan([62.04, 92.05, 122.08], [0.4, 0.8, 1.0], 180.06, "[M+H]+", "positive", 15)]

    np.save(q_store_dir / "mz.npy", np.concatenate(q_mz_parts))
    np.save(q_store_dir / "intensity.npy", np.concatenate(q_in_parts))
    np.save(q_store_dir / "peak_off.npy", np.asarray(q_offs, dtype=np.int64))
    np.save(q_store_dir / "ce.npy", np.asarray(q_ce_rows, dtype=np.float32))
    pl.DataFrame(q_meta_rows).write_parquet(q_store_dir / "meta.parquet")

    # Trap (a): queries.parquet WITHOUT `qid` column! (exact Kaggle test_set.py schema)
    test_dir = tmp_path / "test_dir"
    pl.DataFrame(
        {
            "mol_id": [10, 11, 12, 13, 14, 15],
            "spectra": [m0_scans, m1_scans, m2_scans, m3_scans, m4_scans, m5_scans],
            "molecule_id": ["M0", "M1", "M2", "M3", "M4", "M5"],
        }
    ).write_parquet(test_dir / "queries.parquet")

    # 2. Build tiny separate open reference library (`library_open_v2` layout) + SpecEmbed v2 cache + C1PeakFormer v3
    ref_root = tmp_path / "library_open_v2"
    ref_store_dir = ref_root / "spectra_store"
    ref_store_dir.mkdir(parents=True, exist_ok=True)
    (ref_store_dir / "adducts.txt").write_text("\n".join(adducts))
    ref_specs = [
        ([60.04, 90.05, 120.08, 150.10], [0.4, 0.6, 0.9, 1.0], 180.06, "[M+H]+", "positive", 1001),
        ([55.02, 85.04, 115.06, 145.08], [0.5, 0.7, 0.8, 1.0], 178.05, "[M-H]-", "negative", 1002),
        ([65.03, 95.06, 130.09, 160.11], [0.3, 0.6, 0.9, 1.0], 180.06, "[M+H]+", "positive", 1003),
    ]
    r_mz = np.concatenate([np.asarray(s[0], dtype=np.float32) for s in ref_specs])
    r_in = np.concatenate([np.asarray(s[1], dtype=np.float32) for s in ref_specs])
    r_off = np.array([0, 4, 8, 12], dtype=np.int64)
    np.save(ref_store_dir / "mz.npy", r_mz)
    np.save(ref_store_dir / "intensity.npy", r_in)
    np.save(ref_store_dir / "peak_off.npy", r_off)
    r_ce = np.full((3, 6), np.nan, dtype=np.float32)
    r_ce[:, 0] = 25.0
    np.save(ref_store_dir / "ce.npy", r_ce)
    pl.DataFrame(
        {
            "spec_id": ["R0", "R1", "R2"],
            "mol_id": [1001, 1002, 1003],
            "lib": ["open_ref", "open_ref", "open_ref"],
            "domain": ["ref", "ref", "ref"],
            "high_res": [True, True, True],
            "adduct": ["[M+H]+", "[M-H]-", "[M+H]+"],
            "mode": ["positive", "negative", "positive"],
            "precursor_mz": [180.06, 178.05, 180.06],
            "ppm": [5.0, 5.0, 5.0],
            "n_peaks": [4, 4, 4],
            "adduct_id": [0, 1, 0],
            "lib_id": [1, 1, 1],
            "domain_id": [1, 1, 1],
        }
    ).write_parquet(ref_store_dir / "meta.parquet")
    # Note key "SHAREDIK14COLL" matches the stereoisomer collision in qid=0 so C1PeakFormer scores BOTH rows!
    pl.DataFrame(
        {
            "mol_id": [1001, 1002, 1003],
            "smiles": ["CCO", "CC(=O)O", "c1ccccc1"],
            "formula": ["C2H6O", "C2H4O2", "C6H6"],
            "key": ["SHAREDIK14COLL", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
        }
    ).write_parquet(ref_root / "structures.parquet")

    # SpecEmbed-ANN v2 checkpoint + cache (also tests P0-8 v2 seamless support!)
    import hashlib as _hl

    torch.manual_seed(101)
    se_cfg = SpecEmbedV2Config(d_model=16, n_layers=1, n_heads=2, n_freq=4, max_peaks=32)
    se_model = SpecEmbedEncoderV2(se_cfg).eval()
    se_ckpt = tmp_path / "specembed_v2.pt"
    torch.save({"arch": "specembed_ann_v2", "cfg": se_cfg.to_dict(), "state_dict": se_model.state_dict()}, se_ckpt)
    se_idx = tmp_path / "se_cache"
    se_idx.mkdir()
    np.save(se_idx / "embeddings.npy", np.eye(3, 16, dtype=np.float16))
    pl.DataFrame(
        {
            "key": ["SHAREDIK14COLL", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
            "mol_id": [1001, 1002, 1003],
            "rep_lib_row": [0, 1, 2],
            "pos_lib_row": [0, -1, 2],
            "neg_lib_row": [-1, 1, -1],
        }
    ).write_parquet(se_idx / "keys.parquet")
    (se_idx / "meta.json").write_text(
        json.dumps(
            {
                "model": {"arch": "specembed_ann_v2", "d_model": 16},
                "dim": 16,
                "ckpt_digest": {"sha256": _hl.file_digest(se_ckpt.open("rb"), "sha256").hexdigest()},
            }
        )
    )

    # C1PeakFormer checkpoint
    torch.manual_seed(102)
    c1_cfg = C1PeakFormerConfig(d_model=16, n_self_layers=1, n_cross_layers=1, n_heads=2, p_max=16, m_max=4)
    c1_model = C1PeakFormer(c1_cfg).eval()
    c1_ckpt = tmp_path / "c1_pf3.pt"
    torch.save({"cfg": asdict(c1_cfg), "state_dict": c1_model.state_dict()}, c1_ckpt)

    # 2 tiny All-C1 RAG SpecUni checkpoints (one "abc", one "raw")
    su_ckpts: list[Path] = []
    for idx, (seed, dmode) in enumerate(((201, "abc"), (202, "raw"))):
        torch.manual_seed(seed)
        cfg = _tiny_specuni_cfg(denoise_mode=dmode, use_library_rag=True, use_c1_readout=True)
        m = SpecUni(cfg).eval()
        p = tmp_path / f"specuni_m{idx}.pt"
        torch.save({"config": asdict(cfg), "step": 5, "model": m.state_dict()}, p)
        su_ckpts.append(p)

    # 3. Build slot_fill.parquet covering traps (f), (g), (h):
    #   - (f) >1000 Da molecule: "C" * 76 (~1066 Da)
    #   - (g) formula=None, q=NaN, unsupported elements ([Pt](Cl)(Cl), [Fe+2], and valid SMILES with bogus "C2H6OPt" formula)
    #   - (h) stereoisomer/tautomer (qid, ik14) collision: TWO distinct rows with qid=0, ik14="SHAREDIK14COLL"
    big_1000da = "C" * 76  # MW ~1066 Da
    slot_rows = [
        # qid=0: stereoisomer (qid, ik14) collision + >1000 Da + formula=None/q=NaN + Pt/Fe + bogus formula
        {"qid": 0, "ik14": "SHAREDIK14COLL", "smiles": "CCO", "member": True, "written": False, "release": 5.0, "q": -2.0, "prior": -5.0, "f0": -1.0, "formula": "C2H6O"},
        {"qid": 0, "ik14": "SHAREDIK14COLL", "smiles": "CCCO", "member": True, "written": False, "release": 4.5, "q": -2.5, "prior": -5.0, "f0": -1.0, "formula": "C3H8O"},
        {"qid": 0, "ik14": "BIGMOL00000001", "smiles": big_1000da, "member": True, "written": False, "release": 4.0, "q": -3.0, "prior": -5.0, "f0": -1.5, "formula": None},
        {"qid": 0, "ik14": "NULLFORM000001", "smiles": "CC(=O)O", "member": False, "written": True, "release": 3.5, "q": float("nan"), "prior": -6.0, "f0": -2.0, "formula": None},
        {"qid": 0, "ik14": "BADPT000000001", "smiles": "[Pt](Cl)(Cl)", "member": True, "written": False, "release": 3.0, "q": -4.0, "prior": -5.0, "f0": -2.0, "formula": "Cl2Pt"},
        {"qid": 0, "ik14": "BADFE000000001", "smiles": "[Fe+2]", "member": True, "written": False, "release": 2.9, "q": -4.1, "prior": -5.0, "f0": -2.0, "formula": "Fe"},
        {"qid": 0, "ik14": "BOGUSFORM00001", "smiles": "CCCCO", "member": True, "written": False, "release": 2.8, "q": -4.2, "prior": -5.0, "f0": -2.0, "formula": "C4H10OPt"},
        # qid=1 (negative mode CE=0.0)
        {"qid": 1, "ik14": "BBBBBBBBBBBBBB", "smiles": "CC(=O)O", "member": True, "written": False, "release": 5.0, "q": -2.0, "prior": -5.0, "f0": -1.0, "formula": "C2H4O2"},
        {"qid": 1, "ik14": "Q1CAND00000002", "smiles": "CCC(=O)O", "member": True, "written": False, "release": 4.0, "q": -3.0, "prior": -5.0, "f0": -1.2, "formula": None},
        # qid=2 (mixed unreadable + valid scan)
        {"qid": 2, "ik14": "CCCCCCCCCCCCCC", "smiles": "c1ccccc1", "member": True, "written": False, "release": 5.0, "q": -1.5, "prior": -5.0, "f0": -1.0, "formula": "C6H6"},
        {"qid": 2, "ik14": "Q2CAND00000002", "smiles": "Cc1ccccc1", "member": True, "written": False, "release": 4.0, "q": -2.5, "prior": -5.0, "f0": -1.5, "formula": "C7H8"},
        # qid=3 (0 readable scans -> must be dropped before live_library and fall back to Stage-A!)
        {"qid": 3, "ik14": "Q3CAND00000001", "smiles": "CCO", "member": True, "written": False, "release": 5.0, "q": -2.0, "prior": -5.0, "f0": -1.0, "formula": "C2H6O"},
        # qid=4 & qid=5 (normal queries for 2-shard vs 1-shard global_sd parity)
        {"qid": 4, "ik14": "Q4CAND00000001", "smiles": "CCCC", "member": True, "written": False, "release": 5.0, "q": -2.0, "prior": -5.0, "f0": -1.0, "formula": "C4H10"},
        {"qid": 4, "ik14": "Q4CAND00000002", "smiles": "CCCCC", "member": True, "written": False, "release": 4.0, "q": -3.0, "prior": -5.0, "f0": -1.5, "formula": "C5H12"},
        {"qid": 5, "ik14": "Q5CAND00000001", "smiles": "CCN", "member": True, "written": False, "release": 5.0, "q": -1.8, "prior": -5.0, "f0": -1.0, "formula": "C2H7N"},
        {"qid": 5, "ik14": "Q5CAND00000002", "smiles": "CCCN", "member": True, "written": False, "release": 4.0, "q": -2.8, "prior": -5.0, "f0": -1.4, "formula": "C3H9N"},
    ]
    writer_work = tmp_path / "writer_work"
    writer_work.mkdir()
    pl.DataFrame(slot_rows).write_parquet(writer_work / "slot_fill.parquet")

    sample_p = tmp_path / "sample_submission.csv"
    with sample_p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        for mid in ("M0", "M1", "M2", "M3", "M4", "M5"):
            w.writerow([mid, "CCO"])

    fb_csv = tmp_path / "stage_a_fallback.csv"
    with fb_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        # Give M3 a dirty Stage-A fallback with dupes + invalid SMILES to test end-to-end sanitization
        w.writerow(["M3", "INVALID_SMI;CCC;CCC;CCCC"])

    # 4. Run run_v10_stage.py in BOTH 1-shard (`--devices cpu`) and 2-shard (`--devices cpu,cpu`) modes
    #    with a NON-EXISTENT NUMBA_CACHE_DIR [trap i]!
    script_p = REPO_ROOT / "scripts/v10_release/run_v10_stage.py"
    outputs: dict[str, Path] = {}
    for label, devs_arg in (("1shard", "cpu"), ("2shard", "cpu,cpu")):
        work_d = tmp_path / f"work_{label}"
        numba_nonexistent = tmp_path / f"nonexistent_numba_{label}/nested/cache"
        assert not numba_nonexistent.exists()
        cmd = [
            sys.executable,
            "-B",
            str(script_p),
            "--writer-work", str(writer_work),
            "--test-dir", str(test_dir),
            "--library-gnps", str(ref_root),
            "--specuni-ckpt", ",".join(str(p) for p in su_ckpts),
            "--c1-ckpt", str(c1_ckpt),
            "--specembed-ckpt", str(se_ckpt),
            "--specembed-index", str(se_idx),
            "--sample", str(sample_p),
            "--fallback-csv", str(fb_csv),
            "--work", str(work_d),
            "--workers", "2",
            "--batch-queries", "2",
            "--max-scans", "16",
            "--devices", devs_arg,
        ]
        env = {
            **os.environ,
            "CASMI_CACHE_ROOT": str(tmp_path / f"cache_{label}"),
            "NUMBA_CACHE_DIR": str(numba_nonexistent),
            "CUDA_VISIBLE_DEVICES": "",
        }
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{label} failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert numba_nonexistent.is_dir(), f"{label} failed to mkdir non-existent NUMBA_CACHE_DIR"
        outputs[label] = work_d

    # Verify trap (b): M0's 20 scans capped to 16
    pq_1 = pl.read_parquet(outputs["1shard"] / "packed_queries.parquet")
    m0_len = len(pq_1.filter(pl.col("qid") == 0)["spectra"][0])
    assert m0_len == 16, f"Expected 20-scan query capped to 16, got {m0_len}"
    # Verify trap (d): M2 kept only the 1 readable scan
    m2_len = len(pq_1.filter(pl.col("qid") == 2)["spectra"][0])
    assert m2_len == 1, f"Expected mixed unreadable+valid query to keep 1 scan, got {m2_len}"
    # Verify trap (e): M3 has 0 readable scans and fell back cleanly to sanitized Stage-A CSV
    rec_1 = json.loads((outputs["1shard"] / "v10_stage_receipt.json").read_text())
    rec_2 = json.loads((outputs["2shard"] / "v10_stage_receipt.json").read_text())
    assert rec_1["write_stats"] == {"total_rows": 6, "v10_rows": 5, "stage_a_fallback_rows": 1, "const_fallback_rows": 0}
    assert rec_2["write_stats"] == rec_1["write_stats"]

    # Verify trap (h) & (f) & (g): BOTH stereoisomers sharing (qid=0, ik14="SHAREDIK14COLL") survived into scored_slate
    # AND were both mapped in C1CandidateStore (zero dropped row in serve_c1_matcher.py:513)!
    sc_1 = pl.read_parquet(outputs["1shard"] / "serve/scored_slate.parquet").sort(["qid", "ik14", "metric_key"])
    sc_2 = pl.read_parquet(outputs["2shard"] / "serve/scored_slate.parquet").sort(["qid", "ik14", "metric_key"])
    q0_coll = sc_1.filter((pl.col("qid") == 0) & (pl.col("ik14") == "SHAREDIK14COLL"))
    assert q0_coll.height == 2, f"Expected both stereoisomers sharing (qid, ik14) to survive, got {q0_coll.height}"
    assert set(q0_coll["smiles"].to_list()) == {"CCO", "CCCO"}
    c1_info_1 = rec_1["shards"][0]["c1_live"]
    assert c1_info_1 is not None and c1_info_1["n_mapped_rows"] >= 4  # 2 stereoisomers for qid=0 + qid=1 + qid=2
    # Bogus Pt formula and Pt/Fe SMILES were filtered cleanly; >1000 Da molecule survived!
    q0_smiles = set(sc_1.filter(pl.col("qid") == 0)["smiles"].to_list())
    assert big_1000da in q0_smiles
    assert "CCCCO" not in q0_smiles  # bogus C4H10OPt formula dropped cleanly
    assert "[Pt](Cl)(Cl)" not in q0_smiles and "[Fe+2]" not in q0_smiles

    # Verify trap (i): 2-shard vs 1-shard EXACT BIT-FOR-BIT PARITY (scores + submission CSV SHA-256)!
    assert sc_1.select("qid", "ik14", "metric_key", "smiles").equals(
        sc_2.select("qid", "ik14", "metric_key", "smiles")
    )
    for col in ("specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent", "v10_score"):
        np.testing.assert_allclose(sc_1[col].to_numpy(), sc_2[col].to_numpy(), atol=0.0, rtol=0.0)
    assert rec_1["submission"]["sha256"] == rec_2["submission"]["sha256"]
    assert rec_1["submission"]["duplicate_metric_keys"] == 0
    assert rec_2["submission"]["duplicate_metric_keys"] == 0


def test_v105_merge_shards_bit_exact_parity_and_v7_ortho_localize(tmp_path: Path) -> None:
    """`v10.5` parent merge gives 0.0 ULP 2-shard vs 1-shard parity, and `localize_v7_ortho_engines` verifies SHA-256."""
    import hashlib

    import pytest

    from casmi.v10_native.serve import (
        OrthogonalPhysicsConfig,
        V10NativeConfig,
        allocate_v10_native_slots,
        combine_specuni_ensemble,
        fuse_orthogonal_physics_consensus,
    )
    from scripts.v10_release.run_v10_stage import _merge_shards_and_allocate

    rng = np.random.default_rng(105)
    smiles_pool = ["CCO", "CCCO", "CCCCO", "CC(C)O", "CC(=O)O", "CCOC"]
    rows = []
    for qid in (0, 1, 2, 3):
        for i, smi in enumerate(smiles_pool):
            is_hyp = i >= 4
            rows.append(
                {
                    "qid": qid,
                    "ik14": f"IK{qid}_{i}",
                    "metric_key": f"MK{qid}_{i}",
                    "smiles": smi,
                    "member": not is_hyp,
                    "written": i == 5,
                    "hyp": is_hyp,
                    "q": float(rng.normal(-4.0, 1.0)),
                    "prior": -8.0,
                    "f0": -1.5,
                    "__m0_rag": float(rng.normal(0.0, 2.0)),
                    "__m0_norag": float(rng.normal(0.0, 2.0)),
                    "__m0_fwd": float(rng.normal(0.0, 1.0)),
                    "__m0_pabs": 0.2,
                    "__m1_rag": float(rng.normal(0.5, 1.5)),
                    "__m1_norag": float(rng.normal(0.5, 1.5)),
                    "__m1_fwd": float(rng.normal(0.0, 1.0)),
                    "__m1_pabs": 0.3,
                    "phys_e2e_tta": float(rng.normal(0.0, 2.0)),
                    "phys_tc_tta_norag": float(rng.normal(0.0, 1.5)),
                    "phys_fwd40_bilat": float(rng.normal(-40.0, 5.0)),
                }
            )
    full_df = pl.DataFrame(rows).sort(["qid", "ik14", "metric_key"])
    km = dict(full_df.select("smiles", "metric_key").unique().iter_rows())
    ortho_cfg = OrthogonalPhysicsConfig(enabled=True, w_e2e=0.30, w_tc=0.15, w_fwd40=0.30)
    cfg = V10NativeConfig(orthogonal_physics=ortho_cfg)

    # 1-shard direct reference
    grp = full_df["qid"].to_numpy()
    rag, norag, fwd, pabs = combine_specuni_ensemble(
        [full_df["__m0_rag"].to_numpy(), full_df["__m1_rag"].to_numpy()],
        [full_df["__m0_norag"].to_numpy(), full_df["__m1_norag"].to_numpy()],
        [full_df["__m0_fwd"].to_numpy(), full_df["__m1_fwd"].to_numpy()],
        [full_df["__m0_pabs"].to_numpy(), full_df["__m1_pabs"].to_numpy()],
        grp,
        mode="global_sd",
    )
    pm_cols = [c for c in full_df.columns if c.startswith("__m")]
    sc_1 = full_df.drop(pm_cols).with_columns(
        pl.Series("specuni_rag", rag),
        pl.Series("specuni_norag", norag),
        pl.Series("specuni_fwd", fwd),
        pl.Series("specuni_p_absent", pabs),
    )
    sc_1, _ = fuse_orthogonal_physics_consensus(sc_1, ortho_cfg)
    v10_1, top25_1, _, _ = allocate_v10_native_slots(
        sc_1, params=cfg.decision, top_slots=cfg.top_slots, key_map=km, workers=1
    )

    # 2-shard merge path
    sh0 = tmp_path / "sh0"
    sh1 = tmp_path / "sh1"
    sh0.mkdir()
    sh1.mkdir()
    full_df.filter(pl.col("qid").is_in([0, 2])).write_parquet(sh0 / "shard_scores.parquet")
    full_df.filter(pl.col("qid").is_in([1, 3])).write_parquet(sh1 / "shard_scores.parquet")
    out_srv = tmp_path / "serve"
    top25_2, dec2 = _merge_shards_and_allocate([sh0, sh1], 2, cfg=cfg, key_map=km, out_serve_dir=out_srv, workers=1)
    sc_2 = pl.read_parquet(out_srv / "scored_slate.parquet")

    assert dec2["used_phys_consensus"] is True
    assert dec2["consensus"]["coverage"] == 1.0
    np.testing.assert_allclose(v10_1, sc_2["v10_score"].to_numpy(), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(sc_1["phys_consensus"].to_numpy(), sc_2["phys_consensus"].to_numpy(), atol=0.0, rtol=0.0)
    assert top25_1.sort("qid").equals(top25_2.sort("qid"))

    # Verify localize_v7_ortho_engines SHA-256 verification (passes valid, rejects tampered)
    kernel_p = REPO_ROOT / "kaggle/v10_release/casmi_arm_v10_release.py"
    spec = importlib.util.spec_from_file_location("casmi_arm_v105_test_mod", kernel_p)
    assert spec is not None and spec.loader is not None
    kmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kmod)

    fake_v7 = tmp_path / "fake_v7"
    manifest_files: dict[str, dict[str, object]] = {}
    for rel in kmod.V7_ORTHO_NEEDED:
        fp = fake_v7 / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        payload = f"payload:{rel}".encode()
        fp.write_bytes(payload)
        manifest_files[rel] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    (fake_v7 / kmod.V7_PACKAGE).write_text(json.dumps({"files": manifest_files}))

    old_tree = kmod.TREE
    try:
        kmod.TREE = tmp_path / "tree"
        local_p = kmod.localize_v7_ortho_engines(fake_v7)
        for rel in kmod.V7_ORTHO_NEEDED:
            assert (local_p / rel).is_file()
        # Tamper with one file -> must raise ValueError
        (fake_v7 / "engines/e2e/ema_fixed.pt").write_bytes(b"corrupted")
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            kmod.localize_v7_ortho_engines(fake_v7)
    finally:
        kmod.TREE = old_tree


def test_v105_flash_only_staging_and_compile_cache_restore_without_release_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flash-only RAG staging omits SpecEmbed bloat; restore_compile_caches works without casmi-release.json."""
    import hashlib
    import tarfile

    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)

    from scripts.v10_release.build_kaggle_v10 import LIBRARY_STORE_FILES, stage_v10_dataset

    # 1. Stage a tiny Flash-only v10.5-PureOrtho bundle (no SpecEmbed!)
    fake_ckpt = tmp_path / "su_m0.pt"
    fake_ckpt.write_bytes(b"specuni-weights")
    fake_c1_dir = tmp_path / "peakformer_v3"
    fake_c1_dir.mkdir()
    fake_c1 = fake_c1_dir / "best.pt"
    fake_c1.write_bytes(b"c1-weights")
    fake_lib = tmp_path / "library_open_v2"
    (fake_lib / "spectra_store").mkdir(parents=True)
    (fake_lib / "structures.parquet").write_bytes(b"struct")
    for fname in LIBRARY_STORE_FILES:
        (fake_lib / "spectra_store" / fname).write_bytes(b"store")

    out_bundle = tmp_path / "staged_v10"
    stage_v10_dataset(
        repo_root=REPO_ROOT,
        arm_name="v105-pure-ortho",
        specuni_ckpts=[("m0", fake_ckpt)],
        c1_ckpt=fake_c1,
        library_gnps_dir=fake_lib,
        out_dir=out_bundle,
        specembed_ckpt=None,
        specembed_index_dir=None,
        c1_min_prob=0.70,
        orthogonal_physics={"enabled": True, "w_e2e": 0.0, "w_tc": 0.20, "w_fwd40": 0.25, "alpha_bilat": 1.0},
    )
    assert not (out_bundle / "specembed").exists(), "Flash-only bundle must NOT stage specembed/ files"
    hdr = json.loads((out_bundle / "casmi-v10-release.json").read_text())
    assert hdr["rag_mode"] == "flash_only"
    assert hdr["specembed_relpath"] is None
    assert hdr["specembed_index_relpath"] is None
    assert hdr["c1_min_prob"] == 0.70
    assert hdr["orthogonal_physics"]["w_e2e"] == 0.0
    assert hdr["orthogonal_physics"]["w_tc"] == 0.20
    assert hdr["orthogonal_physics"]["w_fwd40"] == 0.25

    # 2. Verify kernel `verify()` + `restore_compile_caches` without `casmi-release.json`
    kernel_p = REPO_ROOT / "kaggle/v10_release/casmi_arm_v10_release.py"
    spec = importlib.util.spec_from_file_location("casmi_arm_v105_flash_mod", kernel_p)
    assert spec is not None and spec.loader is not None
    kmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kmod)
    kmod.verify(out_bundle, "v10-release bundle")

    cc_input = tmp_path / "cc_input"
    cc_ds = cc_input / "casmi-compile-cache-t4x2"
    cc_ds.mkdir(parents=True)
    payload_src = tmp_path / "payload_src"
    payload_src.mkdir()
    (payload_src / "cached_kernel.bin").write_bytes(b"triton-cubin")
    arc_p = cc_ds / "0.bin"
    with tarfile.open(arc_p, "w") as tf:
        tf.add(payload_src / "cached_kernel.bin", arcname="cached_kernel.bin")
    arc_sha = hashlib.sha256(arc_p.read_bytes()).hexdigest()

    dst_inductor = tmp_path / "dst_inductor"
    dst_triton = tmp_path / "dst_triton"
    fake_report = {
        "torch": "2.14.1+cu130",
        "torch_git": "abc",
        "cuda": "13.0",
        "packages": {"triton": "3.8.0"},
        "python": "cpython-312",
        "machine": "x86_64",
        "devices": [{"name": "Tesla T4", "capability": [7, 5]}],
        "caches": {"inductor": str(dst_inductor), "triton": str(dst_triton)},
    }
    (cc_ds / kmod.COMPILE_CACHE).write_text(
        json.dumps(
            {
                "binding": kmod.compile_binding(fake_report),
                "roots": {"inductor": {"archive": "0.bin", "path": str(dst_inductor), "bytes": arc_p.stat().st_size, "sha256": arc_sha}},
            }
        )
    )
    assert not (cc_ds / "casmi-release.json").exists()

    old_input = kmod.INPUT
    try:
        kmod.INPUT = cc_input
        kmod.restore_compile_caches(fake_report, tmp_path / "tree")
        assert (dst_inductor / "cached_kernel.bin").read_bytes() == b"triton-cubin"
    finally:
        kmod.INPUT = old_input


def test_v106_clean_fusion_staging_and_2shard_parity_with_w_s2(tmp_path: Path) -> None:
    """`v10.6` stages `w_s2=1.0` + 3-eng ortho into `casmi-v10-release.json` and preserves 0.0 ULP 2-shard parity."""
    from casmi.v10_native.serve import (
        OrthogonalPhysicsConfig,
        V10NativeConfig,
        V10NativeDecisionParams,
        allocate_v10_native_slots,
        combine_specuni_ensemble,
        fuse_orthogonal_physics_consensus,
    )
    from scripts.v10_release.build_kaggle_v10 import LIBRARY_STORE_FILES, stage_v10_dataset
    from scripts.v10_release.run_v10_stage import _merge_shards_and_allocate

    # 1. Stage v10.6 bundle and verify header fields
    fake_ckpt = tmp_path / "su_m0.pt"
    fake_ckpt.write_bytes(b"specuni-weights")
    fake_c1_dir = tmp_path / "peakformer_v3"
    fake_c1_dir.mkdir()
    fake_c1 = fake_c1_dir / "best.pt"
    fake_c1.write_bytes(b"c1-weights")
    fake_lib = tmp_path / "library_open_v2"
    (fake_lib / "spectra_store").mkdir(parents=True)
    (fake_lib / "structures.parquet").write_bytes(b"struct")
    for fname in LIBRARY_STORE_FILES:
        (fake_lib / "spectra_store" / fname).write_bytes(b"store")

    out_bundle = tmp_path / "staged_v106"
    stage_v10_dataset(
        repo_root=REPO_ROOT,
        arm_name="v106-clean-fusion",
        specuni_ckpts=[("m0", fake_ckpt)],
        c1_ckpt=fake_c1,
        library_gnps_dir=fake_lib,
        out_dir=out_bundle,
        specembed_ckpt=None,
        specembed_index_dir=None,
        c1_min_prob=0.70,
        w_s2=1.0,
        orthogonal_physics={
            "enabled": True,
            "w_e2e": 0.20,
            "w_tc": 0.15,
            "w_fwd40": 0.20,
            "alpha_bilat": 1.0,
            "e2e_tta_mode": "fast_v1",
            "e2e_max_candidates": 64,
        },
    )
    hdr = json.loads((out_bundle / "casmi-v10-release.json").read_text())
    assert hdr["w_s2"] == 1.0
    assert hdr["zero_lgbm"] is False
    assert hdr["zero_pc_sids"] is True
    assert hdr["zero_nist"] is True
    assert hdr["orthogonal_physics"]["w_e2e"] == 0.20
    assert hdr["orthogonal_physics"]["e2e_max_candidates"] == 64

    # 2. Verify exact 0.0 ULP 2-shard vs 1-shard parity with w_s2=1.0 + 3-eng ortho
    rng = np.random.default_rng(106)
    smiles_pool = ["CCO", "CCCO", "CCCCO", "CC(C)O", "CC(=O)O", "c1ccccc1", "Cc1ccccc1", "CCN"]
    rows = []
    for qid in range(4):
        for i, smi in enumerate(smiles_pool):
            is_hyp = i >= 6
            rows.append(
                {
                    "qid": qid,
                    "ik14": f"IK{qid:02d}{i:010d}",
                    "metric_key": f"MK{qid:02d}{i:010d}",
                    "smiles": smi,
                    "member": not is_hyp,
                    "written": i == 7,
                    "generated": is_hyp,
                    "hyp": is_hyp,
                    "q": float(rng.normal(-10.0, 2.0)),
                    "prior": -15.0,
                    "f0": float(rng.normal(-1.0, 0.5)),
                    "s2": float(rng.normal(5.0, 2.0)) if not is_hyp else float("nan"),
                    "phys_e2e_tta": float(rng.normal()),
                    "phys_tc_tta_norag": float(rng.normal()),
                    "phys_fwd40_bilat": float(rng.normal()),
                    "__m0_rag": float(rng.normal()),
                    "__m0_norag": float(rng.normal()),
                    "__m0_fwd": float(rng.normal()),
                    "__m0_pabs": 0.2,
                    "__m1_rag": float(rng.normal()),
                    "__m1_norag": float(rng.normal()),
                    "__m1_fwd": float(rng.normal()),
                    "__m1_pabs": 0.3,
                }
            )
    full_df = pl.DataFrame(rows).sort(["qid", "ik14", "metric_key"])
    km = {r["smiles"]: r["metric_key"] for r in rows}

    cfg = V10NativeConfig(
        decision=V10NativeDecisionParams(w_s2=1.0),
        orthogonal_physics=OrthogonalPhysicsConfig(enabled=True, w_e2e=0.20, w_tc=0.15, w_fwd40=0.20),
    )

    sh0 = tmp_path / "sh0"
    sh1 = tmp_path / "sh1"
    sh0.mkdir()
    sh1.mkdir()
    full_df.filter(pl.col("qid") < 2).write_parquet(sh0 / "shard_scores.parquet")
    full_df.filter(pl.col("qid") >= 2).write_parquet(sh1 / "shard_scores.parquet")
    top25_2sh, diag_2sh = _merge_shards_and_allocate(
        [sh0, sh1], 2, cfg=cfg, key_map=km, out_serve_dir=tmp_path / "serve_2sh", workers=1
    )
    sc_2sh = pl.read_parquet(tmp_path / "serve_2sh/scored_slate.parquet")["v10_score"].to_numpy()

    # Single-shard reference
    out_rag, out_nr, out_fwd, out_pa = combine_specuni_ensemble(
        [full_df["__m0_rag"].to_numpy(), full_df["__m1_rag"].to_numpy()],
        [full_df["__m0_norag"].to_numpy(), full_df["__m1_norag"].to_numpy()],
        [full_df["__m0_fwd"].to_numpy(), full_df["__m1_fwd"].to_numpy()],
        [full_df["__m0_pabs"].to_numpy(), full_df["__m1_pabs"].to_numpy()],
        full_df["qid"].to_numpy(),
        mode="global_sd",
    )
    pm_drop = [f"__m{i}_{s}" for i in range(2) for s in ("rag", "norag", "fwd", "pabs")]
    ref_df = full_df.drop(pm_drop).with_columns(
        pl.Series("specuni_rag", out_rag),
        pl.Series("specuni_norag", out_nr),
        pl.Series("specuni_fwd", out_fwd),
        pl.Series("specuni_p_absent", out_pa),
    )
    ref_df, _ = fuse_orthogonal_physics_consensus(ref_df, cfg.orthogonal_physics)
    sc_1sh, top25_1sh, _, _ = allocate_v10_native_slots(ref_df, params=cfg.decision, key_map=km, workers=1)

    np.testing.assert_allclose(sc_2sh, sc_1sh, atol=0.0, rtol=0.0)
    assert top25_2sh.sort("qid").equals(top25_1sh.sort("qid"))
    assert diag_2sh["w_s2"] == 1.0
    assert diag_2sh["member_s2_coverage"] == 1.0


@pytest.mark.slow(reason="runs Flash-only 2-shard run_v10_stage.py with full-panel analogs.parquet and w_s2=1.0")
def test_v106_flash_only_2shard_filters_full_panel_analogs_parquet(tmp_path: Path) -> None:
    """Regression: 2-shard Flash-only `run_v10_stage.py` must filter full-panel `work/analogs.parquet` to each shard's qids."""
    import os
    import subprocess
    from dataclasses import asdict

    from casmi.isoformer.c1_peakformer import C1PeakFormer, C1PeakFormerConfig
    from casmi.specuni.model import SpecUni

    adducts = ["[M+H]+", "[M-H]-"]
    test_dir = tmp_path / "test_dir"
    q_store_dir = test_dir / "spectra_store"
    q_store_dir.mkdir(parents=True, exist_ok=True)
    q_specs = [
        (np.array([60.04, 90.05, 120.08], dtype=np.float32), np.array([0.3, 0.7, 1.0], dtype=np.float32), 180.06, "[M+H]+", "positive", 10 + i)
        for i in range(4)
    ]
    _make_mini_store(q_store_dir, spectra=q_specs, adducts=adducts)
    pl.DataFrame(
        {
            "mol_id": [10, 11, 12, 13],
            "spectra": [[0], [1], [2], [3]],
            "molecule_id": ["M0", "M1", "M2", "M3"],
        }
    ).write_parquet(test_dir / "queries.parquet")

    # Separate open reference corpus (used as both flash_corpus_dir & library_gnps)
    ref_root = tmp_path / "corpus"
    ref_store_dir = ref_root / "spectra_store"
    ref_store_dir.mkdir(parents=True, exist_ok=True)
    ref_specs = [
        (np.array([58.02, 88.04, 118.06, 148.08], dtype=np.float32), np.array([0.4, 0.6, 0.9, 1.0], dtype=np.float32), 180.06, "[M+H]+", "positive", 1001),
        (np.array([62.03, 92.05, 122.07, 152.09], dtype=np.float32), np.array([0.5, 0.7, 0.8, 1.0], dtype=np.float32), 180.06, "[M+H]+", "positive", 1002),
    ]
    _make_mini_store(ref_store_dir, spectra=ref_specs, adducts=adducts)
    pl.DataFrame(
        {
            "mol_id": [1001, 1002],
            "smiles": ["CCO", "CC(=O)O"],
            "formula": ["C2H6O", "C2H4O2"],
            "key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
        }
    ).write_parquet(ref_root / "structures.parquet")

    # Full-panel Stage-A analogs.parquet containing ALL 4 qids (plus a duplicate (qid, mol_id) row)
    (test_dir / "work").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "qid": [0, 0, 1, 2, 3],
            "mol_id": [1001, 1001, 1002, 1001, 1002],
            "lib_row": [0, 0, 1, 0, 1],
            "sim": [0.85, 0.60, 0.80, 0.75, 0.90],
        }
    ).write_parquet(test_dir / "work/analogs.parquet")

    # Tiny C1PeakFormer + 2 tiny SpecUni checkpoints
    torch.manual_seed(301)
    c1_cfg = C1PeakFormerConfig(d_model=16, n_self_layers=1, n_cross_layers=1, n_heads=2, p_max=16, m_max=4)
    c1_ckpt = tmp_path / "c1.pt"
    torch.save({"cfg": asdict(c1_cfg), "state_dict": C1PeakFormer(c1_cfg).eval().state_dict()}, c1_ckpt)

    su_ckpts: list[Path] = []
    for idx, seed in enumerate((401, 402)):
        torch.manual_seed(seed)
        cfg = _tiny_specuni_cfg(denoise_mode="raw", use_library_rag=True, use_c1_readout=True)
        p = tmp_path / f"su_{idx}.pt"
        torch.save({"config": asdict(cfg), "step": 5, "model": SpecUni(cfg).eval().state_dict()}, p)
        su_ckpts.append(p)

    # Writer work with slot_fill.parquet + ranked.parquet (pre-writer s2)
    writer_work = tmp_path / "writer_work"
    writer_work.mkdir()
    cands_sm = ["CCO", "CCCO", "CCCCO"]
    slot_rows = []
    ranked_rows = []
    for qid in range(4):
        for j, smi in enumerate(cands_sm):
            ik = f"IK{qid:02d}{j:010d}"
            slot_rows.append(
                {
                    "qid": qid,
                    "ik14": ik,
                    "smiles": smi,
                    "member": True,
                    "written": False,
                    "release": float(5 - j),
                    "q": -2.0 - j,
                    "prior": -5.0,
                    "f0": -1.0,
                }
            )
            ranked_rows.append(
                {
                    "qid": qid,
                    "ik14": ik,
                    "formula": ["C2H6O", "C3H8O", "C4H10O"][j],
                    "score": float(10.0 - 1.5 * j + 0.1 * qid),
                }
            )
    pl.DataFrame(slot_rows).write_parquet(writer_work / "slot_fill.parquet")
    pl.DataFrame(ranked_rows).write_parquet(writer_work / "ranked.parquet")

    sample_p = tmp_path / "sample.csv"
    with sample_p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        for mid in ("M0", "M1", "M2", "M3"):
            w.writerow([mid, "CCO"])

    script_p = REPO_ROOT / "scripts/v10_release/run_v10_stage.py"
    subs: dict[str, str] = {}
    for label, devs in (("1sh", "cpu"), ("2sh", "cpu,cpu")):
        work_d = tmp_path / f"work_{label}"
        cmd = [
            sys.executable,
            "-B",
            str(script_p),
            "--writer-work", str(writer_work),
            "--test-dir", str(test_dir),
            "--flash-corpus-dir", str(ref_root),
            "--library-gnps", str(ref_root),
            "--specuni-ckpt", ",".join(str(p) for p in su_ckpts),
            "--c1-ckpt", str(c1_ckpt),
            "--c1-min-prob", "0.70",
            "--w-s2", "1.0",
            "--sample", str(sample_p),
            "--work", str(work_d),
            "--workers", "1",
            "--devices", devs,
        ]
        env = {**os.environ, "CASMI_SRC": str(REPO_ROOT / "src"), "PYTHONPATH": str(REPO_ROOT / "src")}
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{label} failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        rec = json.loads((work_d / "v10_stage_receipt.json").read_text())
        assert rec["w_s2"] == 1.0
        assert rec["write_stats"]["v10_rows"] == 4
        assert rec["submission"]["duplicate_metric_keys"] == 0
        subs[label] = (work_d / "out/submission.csv").read_text()
    assert subs["1sh"] == subs["2sh"], "Flash-only 2-shard submission must match 1-shard bit-for-bit!"


def test_v11_clean_fusion_staging_localize_and_2shard_hybrid50_parity(tmp_path: Path) -> None:
    """`v11.0 Clean-Fusion`: verifies dataset staging, package-v7 FormulaHead localize, and 0.0 ULP 2-shard Hybrid50 parity."""
    import hashlib

    from casmi.v10_native.meta_v11 import V11_DEFAULT_PL_META_6M_CONFIG
    from casmi.v10_native.serve import (
        OrthogonalPhysicsConfig,
        V10NativeConfig,
        V10NativeDecisionParams,
        allocate_v10_native_slots,
        combine_specuni_ensemble,
        fuse_v10_or_v11_consensus,
    )
    from kaggle.v10_release import casmi_arm_v10_release as kmod
    from scripts.v10_release.build_kaggle_v10 import LIBRARY_STORE_FILES, stage_v10_dataset
    from scripts.v10_release.run_v10_stage import _merge_shards_and_allocate

    # 1. Stage v11.0 bundle (6m SpecUni + SpecEmbed-ANN v2 + TreeCross-v2 + Hybrid50 PL config + FormulaHead)
    su_ckpts: list[tuple[str, Path]] = []
    for i in range(6):
        p = tmp_path / f"su_m{i}.pt"
        p.write_bytes(f"specuni-sev2-m{i}".encode())
        su_ckpts.append((f"m{i}", p))
    fake_c1_dir = tmp_path / "peakformer_v3"
    fake_c1_dir.mkdir()
    fake_c1 = fake_c1_dir / "best.pt"
    fake_c1.write_bytes(b"c1-pf3-weights")
    fake_se_dir = tmp_path / "specembed_ann_v2"
    fake_se_dir.mkdir()
    fake_se = fake_se_dir / "best.pt"
    fake_se.write_bytes(b"se-v2-weights")
    import hashlib as _hl

    fake_se_idx = tmp_path / "specembed_ann_v2_library_open_v2"
    fake_se_idx.mkdir()
    (fake_se_idx / "embeddings.npy").write_bytes(b"emb")
    (fake_se_idx / "keys.parquet").write_bytes(b"keys")
    (fake_se_idx / "meta.json").write_text(
        json.dumps({"ckpt_digest": {"sha256": _hl.file_digest(fake_se.open("rb"), "sha256").hexdigest()}})
    )
    fake_tcv2_dir = tmp_path / "v2-10x-zeroce"
    fake_tcv2_dir.mkdir()
    fake_tcv2 = fake_tcv2_dir / "ema_fixed.pt"
    fake_tcv2.write_bytes(b"tcv2-weights")
    fake_lib = tmp_path / "library_open_v2"
    (fake_lib / "spectra_store").mkdir(parents=True)
    (fake_lib / "structures.parquet").write_bytes(b"struct")
    for fname in LIBRARY_STORE_FILES:
        (fake_lib / "spectra_store" / fname).write_bytes(b"store")

    pl_cfg_p = REPO_ROOT / V11_DEFAULT_PL_META_6M_CONFIG
    assert pl_cfg_p.is_file()
    out_bundle = tmp_path / "staged_v110"
    summary = stage_v10_dataset(
        repo_root=REPO_ROOT,
        arm_name="v110-clean-fusion",
        specuni_ckpts=su_ckpts,
        c1_ckpt=fake_c1,
        library_gnps_dir=fake_lib,
        out_dir=out_bundle,
        specembed_ckpt=fake_se,
        specembed_index_dir=fake_se_idx,
        c1_min_prob=0.70,
        tcv2_ckpt=fake_tcv2,
        v11_pl_config=pl_cfg_p,
        w_s2=1.0,
        orthogonal_physics={
            "enabled": True,
            "source_dataset": "marvintmb/casmi-package-v7",
            "w_e2e": 0.20,
            "w_tc": 0.15,
            "w_tcv2": 0.25,
            "w_fwd40": 0.20,
            "alpha_bilat": 1.0,
            "e2e_tta_mode": "fast_v1",
            "e2e_max_candidates": 64,
            "consensus_mode": "v11_hybrid50",
            "v11_pl_weight": 0.50,
        },
        formula_head={
            "enabled": True,
            "source_dataset": "marvintmb/casmi-package-v7",
            "writer_relpath": "engines/writer_v5/best_bf16.pt",
            "index_relpath": "formula/index",
            "enable_db_rescue": True,
            "rescue_top_k": 3,
            "rescue_min_prob": 0.05,
            "w_fh": 0.35,
            "w_fh_hm": 0.20,
        },
    )
    assert summary["missing_imports"] == []
    hdr = json.loads((out_bundle / "casmi-v10-release.json").read_text())
    assert hdr["rag_mode"] == "union_specembed"
    assert hdr["w_s2"] == 1.0
    assert hdr["zero_pc_sids"] is True
    assert hdr["zero_nist"] is True
    assert len(hdr["specuni_relpaths"]) == 6
    assert hdr["orthogonal_physics"]["consensus_mode"] == "v11_hybrid50"
    assert hdr["orthogonal_physics"]["tcv2_relpath"] == "treecross/v2-10x-zeroce/ema_fixed.pt"
    assert hdr["orthogonal_physics"]["v11_pl_relpath"] == f"configs/{pl_cfg_p.name}"
    assert hdr["formula_head"]["enabled"] is True
    assert (out_bundle / hdr["orthogonal_physics"]["tcv2_relpath"]).is_file()
    assert (out_bundle / hdr["orthogonal_physics"]["v11_pl_relpath"]).is_file()

    # 2. Verify localize_v7_ortho_engines(..., include_formula_head=True) checks SHA-256 of all 9 files
    fake_v7 = tmp_path / "pkg_v7"
    v7_files: dict[str, dict[str, object]] = {}
    for rel in kmod.V7_ORTHO_NEEDED + kmod.V7_FORMULA_HEAD_NEEDED:
        p = fake_v7 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = f"v7-payload:{rel}".encode()
        p.write_bytes(payload)
        v7_files[rel] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    (fake_v7 / kmod.V7_PACKAGE).write_text(json.dumps({"files": v7_files}))
    old_tree = kmod.TREE
    try:
        kmod.TREE = tmp_path / "tree_v11"
        loc_v7 = kmod.localize_v7_ortho_engines(fake_v7, include_formula_head=True)
        for rel in kmod.V7_ORTHO_NEEDED + kmod.V7_FORMULA_HEAD_NEEDED:
            assert (loc_v7 / rel).is_file()
        # Tamper FormulaHead index and verify SHA-256 rejection
        (fake_v7 / "formula/index/group_mass.npy").write_bytes(b"corrupted")
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            kmod.localize_v7_ortho_engines(fake_v7, include_formula_head=True)
    finally:
        kmod.TREE = old_tree

    # 3. Verify 0.0 ULP 2-shard vs 1-shard parity for full 6-model Hybrid50 + Dual-TC + FormulaHead + w_s2=1.0
    rng = np.random.default_rng(110)
    smiles_pool = ["CCO", "CCCO", "CCCCO", "CC(C)O", "CC(=O)O", "c1ccccc1", "Cc1ccccc1", "CCN"]
    forms_pool = ["C2H6O", "C2H6O", "C4H10O", "C4H10O", "C2H4O2", "C6H6", "C7H8", "C2H7N"]
    rows = []
    for qid in range(4):
        for i, (smi, fm) in enumerate(zip(smiles_pool, forms_pool, strict=True)):
            is_hyp = i >= 6
            row: dict[str, object] = {
                "qid": qid,
                "ik14": f"IK{qid:02d}{i:010d}",
                "metric_key": f"MK{qid:02d}{i:010d}",
                "smiles": smi,
                "formula": fm,
                "member": not is_hyp,
                "written": i == 7,
                "generated": is_hyp,
                "hyp": is_hyp,
                "q": float(rng.normal(-8.0, 2.0)) if i != 0 else None,  # also exercises rescued null q!
                "prior": -12.0,
                "f0": float(rng.normal(-1.0, 0.5)) if i != 0 else None,
                "fh_logp": float(rng.normal(-1.2, 0.7)),
                "s2": float(rng.normal(4.0, 1.5)) if (not is_hyp and i != 0) else None,
                "c1_prob": 0.85 if (qid == 0 and i == 1) else 0.0,
                "ana_s1": 0.72 if qid < 2 else 0.30,
                "ana_tan": float(rng.uniform(0.0, 0.9)),
                "phys_e2e_tta": float(rng.normal()),
                "phys_tc_tta_norag": float(rng.normal()),
                "phys_tcv2_norag": float(rng.normal()) + (5.0 if fm == "C4H10O" else 0.0),
                "phys_fwd40_bilat": float(rng.normal()),
            }
            for m_i in range(6):
                nr = float(rng.normal())
                row[f"__m{m_i}_rag"] = nr + float(rng.normal(0.2, 0.4))
                row[f"__m{m_i}_norag"] = nr
                row[f"__m{m_i}_fwd"] = 0.7 * nr + float(rng.normal(0.0, 0.3))
                row[f"__m{m_i}_pabs"] = 0.25
            rows.append(row)
    full_df = pl.DataFrame(rows).sort(["qid", "ik14", "metric_key"])
    km = {r["smiles"]: r["metric_key"] for r in rows}

    cfg = V10NativeConfig(
        decision=V10NativeDecisionParams(w_f0=0.45, w_fh=0.35, w_fh_hm=0.20, w_s2=1.0),
        orthogonal_physics=OrthogonalPhysicsConfig(
            enabled=True,
            w_e2e=0.20,
            w_tc=0.15,
            w_tcv2=0.25,
            w_fwd40=0.20,
            consensus_mode="v11_hybrid50",
            v11_pl_weight=0.50,
        ),
    )

    sh0 = tmp_path / "sh0"
    sh1 = tmp_path / "sh1"
    sh0.mkdir()
    sh1.mkdir()
    full_df.filter(pl.col("qid") < 2).write_parquet(sh0 / "shard_scores.parquet")
    full_df.filter(pl.col("qid") >= 2).write_parquet(sh1 / "shard_scores.parquet")
    top25_2sh, diag_2sh = _merge_shards_and_allocate(
        [sh0, sh1],
        6,
        cfg=cfg,
        key_map=km,
        out_serve_dir=tmp_path / "serve_2sh",
        workers=1,
        v11_pl_config=pl_cfg_p,
    )
    sc_2sh = pl.read_parquet(tmp_path / "serve_2sh/scored_slate.parquet")["v10_score"].to_numpy()

    # Single-shard reference with exact same per_trunk_norag
    per_rag = [full_df[f"__m{i}_rag"].to_numpy() for i in range(6)]
    per_nr = [full_df[f"__m{i}_norag"].to_numpy() for i in range(6)]
    per_fwd = [full_df[f"__m{i}_fwd"].to_numpy() for i in range(6)]
    per_pa = [full_df[f"__m{i}_pabs"].to_numpy() for i in range(6)]
    out_rag, out_nr, out_fwd, out_pa = combine_specuni_ensemble(
        per_rag, per_nr, per_fwd, per_pa, full_df["qid"].to_numpy(), mode="global_sd"
    )
    pm_drop = [f"__m{i}_{s}" for i in range(6) for s in ("rag", "norag", "fwd", "pabs")]
    ref_df = full_df.drop(pm_drop).with_columns(
        pl.Series("specuni_rag", out_rag),
        pl.Series("specuni_norag", out_nr),
        pl.Series("specuni_fwd", out_fwd),
        pl.Series("specuni_p_absent", out_pa),
    )
    ref_df, ref_cons = fuse_v10_or_v11_consensus(
        ref_df, cfg.orthogonal_physics, v11_pl_config=pl_cfg_p, per_trunk_norag=per_nr
    )
    sc_1sh, top25_1sh, _, _ = allocate_v10_native_slots(ref_df, params=cfg.decision, key_map=km, workers=1)

    assert ref_cons["mode"] == "v11_hybrid_b4_pl"
    assert diag_2sh["consensus"]["mode"] == "v11_hybrid_b4_pl"
    assert diag_2sh["fh_scored_rows"] == full_df.height
    assert diag_2sh["dup_metric_key_qids"] == 0
    np.testing.assert_allclose(sc_2sh, sc_1sh, atol=0.0, rtol=0.0)
    assert top25_2sh.sort("qid").equals(top25_1sh.sort("qid"))

    # Empty shard robustness: shard_1 has 0 rows
    sh_empty = tmp_path / "sh_empty"
    sh_empty.mkdir()
    full_df.head(0).write_parquet(sh_empty / "shard_scores.parquet")
    top25_em, diag_em = _merge_shards_and_allocate(
        [sh0, sh_empty],
        6,
        cfg=cfg,
        key_map=km,
        out_serve_dir=tmp_path / "serve_em",
        workers=1,
        v11_pl_config=pl_cfg_p,
    )
    assert top25_em.height == 2
    assert diag_em["dup_metric_key_qids"] == 0


@pytest.mark.slow(reason="runs SpecEmbed-ANN v2 Union RAG 2-shard run_v10_stage.py with 0-scan & >16-scan edge queries")
def test_v11_union_rag_specembed_v2_2shard_parity_and_edge_cases(tmp_path: Path) -> None:
    """End-to-end 1-shard vs 2-shard parity with SpecEmbed-ANN v2 Union RAG + full-panel analogs + 0-scan & 20-scan queries."""
    import os
    import subprocess
    from dataclasses import asdict

    from casmi.analogs_embed import SpecEmbedEncoderV2, SpecEmbedV2Config
    from casmi.isoformer.c1_peakformer import C1PeakFormer, C1PeakFormerConfig
    from casmi.specuni.model import SpecUni

    adducts = ["[M+H]+", "[M-H]-"]
    test_dir = tmp_path / "test_dir"
    q_store_dir = test_dir / "spectra_store"
    q_store_dir.mkdir(parents=True, exist_ok=True)
    # 23 spectra: 0,1,2 normal queries; 3..22 = 20 scans (>16!) for query 3; query 4 has 0 peaks (unreadable)
    q_specs = [
        (np.array([60.04, 90.05, 120.08], dtype=np.float32), np.array([0.3, 0.7, 1.0], dtype=np.float32), 180.06, "[M+H]+", "positive", 10 + i)
        for i in range(3)
    ] + [
        (np.array([55.0 + k, 85.0 + k, 115.0 + k], dtype=np.float32), np.array([0.2, 0.6, 1.0], dtype=np.float32), 180.06, "[M+H]+", "positive", 20)
        for k in range(20)
    ] + [
        (np.array([], dtype=np.float32), np.array([], dtype=np.float32), 180.06, "[M+H]+", "positive", 30)
    ]
    _make_mini_store(q_store_dir, spectra=q_specs, adducts=adducts)
    pl.DataFrame(
        {
            "mol_id": [10, 11, 12, 20, 30],
            "spectra": [[0], [1], [2], list(range(3, 23)), [23]],
            "molecule_id": ["M0", "M1", "M2", "M3_HEAVY", "M4_EMPTY"],
        }
    ).write_parquet(test_dir / "queries.parquet")

    ref_root = tmp_path / "library_open_v2"
    ref_store_dir = ref_root / "spectra_store"
    ref_store_dir.mkdir(parents=True, exist_ok=True)
    ref_specs = [
        (np.array([58.02, 88.04, 118.06, 148.08], dtype=np.float32), np.array([0.4, 0.6, 0.9, 1.0], dtype=np.float32), 180.06, "[M+H]+", "positive", 1001),
        (np.array([62.03, 92.05, 122.07, 152.09], dtype=np.float32), np.array([0.5, 0.7, 0.8, 1.0], dtype=np.float32), 180.06, "[M+H]+", "positive", 1002),
    ]
    _make_mini_store(ref_store_dir, spectra=ref_specs, adducts=adducts)
    pl.DataFrame(
        {
            "mol_id": [1001, 1002],
            "smiles": ["CCO", "CC(=O)O"],
            "formula": ["C2H6O", "C2H4O2"],
            "key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
        }
    ).write_parquet(ref_root / "structures.parquet")

    # Full-panel Flash analogs.parquet with all 5 qids
    (test_dir / "work").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "qid": [0, 1, 2, 3, 4],
            "mol_id": [1001, 1002, 1001, 1002, 1001],
            "lib_row": [0, 1, 0, 1, 0],
            "sim": [0.85, 0.80, 0.75, 0.90, 0.70],
        }
    ).write_parquet(test_dir / "work/analogs.parquet")

    # Tiny SpecEmbed-ANN v2 checkpoint + precomputed 2-key index
    import hashlib as _hl

    torch.manual_seed(501)
    se_cfg = SpecEmbedV2Config(d_model=16, n_layers=1, n_heads=2, ffn_mult=2, n_pma_slots=2, max_peaks=16, n_freq=8)
    se_ckpt = tmp_path / "se_v2.pt"
    torch.save({"arch": "specembed_ann_v2", "cfg": asdict(se_cfg), "state_dict": SpecEmbedEncoderV2(se_cfg).eval().state_dict()}, se_ckpt)
    se_idx_dir = tmp_path / "se_v2_idx"
    se_idx_dir.mkdir()
    emb = np.array([[1.0] + [0.0] * 15, [0.0, 1.0] + [0.0] * 14], dtype=np.float16)
    np.save(se_idx_dir / "embeddings.npy", emb)
    pl.DataFrame(
        {
            "key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
            "mol_id": [1001, 1002],
            "rep_lib_row": [0, 1],
            "pos_lib_row": [0, 1],
            "neg_lib_row": [-1, -1],
        }
    ).write_parquet(se_idx_dir / "keys.parquet")
    (se_idx_dir / "meta.json").write_text(
        json.dumps(
            {
                "model": {"arch": "specembed_ann_v2", "d_model": 16},
                "dim": 16,
                "ckpt_digest": {"sha256": _hl.file_digest(se_ckpt.open("rb"), "sha256").hexdigest()},
            }
        )
    )

    torch.manual_seed(301)
    c1_cfg = C1PeakFormerConfig(d_model=16, n_self_layers=1, n_cross_layers=1, n_heads=2, p_max=16, m_max=4)
    c1_ckpt = tmp_path / "c1.pt"
    torch.save({"cfg": asdict(c1_cfg), "state_dict": C1PeakFormer(c1_cfg).eval().state_dict()}, c1_ckpt)

    su_ckpts: list[Path] = []
    for idx, seed in enumerate((601, 602)):
        torch.manual_seed(seed)
        cfg = _tiny_specuni_cfg(denoise_mode="raw", use_library_rag=True, use_c1_readout=True)
        p = tmp_path / f"su_{idx}.pt"
        torch.save({"config": asdict(cfg), "step": 5, "model": SpecUni(cfg).eval().state_dict()}, p)
        su_ckpts.append(p)

    writer_work = tmp_path / "writer_work"
    writer_work.mkdir()
    cands_sm = ["CCO", "CCCO", "CCCCO"]
    slot_rows, ranked_rows = [], []
    for qid in range(5):
        for j, smi in enumerate(cands_sm):
            ik = f"IK{qid:02d}{j:010d}"
            slot_rows.append(
                {
                    "qid": qid,
                    "ik14": ik,
                    "smiles": smi,
                    "member": True,
                    "written": False,
                    "release": float(5 - j),
                    "q": -2.0 - j,
                    "prior": -5.0,
                    "f0": -1.0,
                }
            )
            ranked_rows.append(
                {
                    "qid": qid,
                    "ik14": ik,
                    "formula": ["C2H6O", "C3H8O", "C4H10O"][j],
                    "score": float(10.0 - 1.5 * j + 0.1 * qid),
                }
            )
    pl.DataFrame(slot_rows).write_parquet(writer_work / "slot_fill.parquet")
    pl.DataFrame(ranked_rows).write_parquet(writer_work / "ranked.parquet")

    sample_p = tmp_path / "sample.csv"
    fb_p = tmp_path / "fallback.csv"
    with sample_p.open("w", newline="") as f, fb_p.open("w", newline="") as ff:
        w, wf = csv.writer(f), csv.writer(ff)
        w.writerow(["molecule_id", "smiles"])
        wf.writerow(["molecule_id", "smiles"])
        for mid in ("M0", "M1", "M2", "M3_HEAVY", "M4_EMPTY"):
            w.writerow([mid, "CCO"])
            wf.writerow([mid, "CCCO;CCO"])

    script_p = REPO_ROOT / "scripts/v10_release/run_v10_stage.py"
    subs: dict[str, str] = {}
    for label, devs in (("1sh", "cpu"), ("2sh", "cpu,cpu")):
        work_d = tmp_path / f"work_{label}"
        cmd = [
            sys.executable,
            "-B",
            str(script_p),
            "--writer-work", str(writer_work),
            "--test-dir", str(test_dir),
            "--flash-corpus-dir", str(ref_root),
            "--library-gnps", str(ref_root),
            "--specuni-ckpt", ",".join(str(p) for p in su_ckpts),
            "--c1-ckpt", str(c1_ckpt),
            "--c1-min-prob", "0.70",
            "--specembed-ckpt", str(se_ckpt),
            "--specembed-index", str(se_idx_dir),
            "--w-s2", "1.0",
            "--sample", str(sample_p),
            "--fallback-csv", str(fb_p),
            "--work", str(work_d),
            "--workers", "1",
            "--devices", devs,
        ]
        env = {**os.environ, "CASMI_SRC": str(REPO_ROOT / "src"), "PYTHONPATH": str(REPO_ROOT / "src")}
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{label} failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        rec = json.loads((work_d / "v10_stage_receipt.json").read_text())
        assert rec["write_stats"]["v10_rows"] == 4
        assert rec["write_stats"]["stage_a_fallback_rows"] == 1  # M4_EMPTY falls back cleanly
        assert rec["submission"]["duplicate_metric_keys"] == 0
        subs[label] = (work_d / "out/submission.csv").read_text()
    assert subs["1sh"] == subs["2sh"], "SpecEmbed-ANN v2 Union RAG 2-shard submission must match 1-shard bit-for-bit!"






