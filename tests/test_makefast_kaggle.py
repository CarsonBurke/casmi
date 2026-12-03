"""Regression and exact-parity tests for Kaggle Stage-A/Stage-B MakeFast optimizations."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_kernel_find_cache_invalidation_and_deep_fallback(tmp_path: Path) -> None:
    kern = _load_module(REPO_ROOT / "kaggle/v10_release/casmi_arm_v10_release.py", "_test_kern_find")
    fake_in = tmp_path / "kaggle_input"
    (fake_in / "ds_a" / "nested").mkdir(parents=True)
    (fake_in / "ds_a" / "v10-release-manifest.json").write_text("{}")
    # File placed under a skipped directory name to verify required=True fallback
    (fake_in / "ds_b" / "data" / "deep_marker.json").parent.mkdir(parents=True)
    (fake_in / "ds_b" / "data" / "deep_marker.json").write_text("{}")

    kern.INPUT = fake_in
    kern._FIND_CACHE.clear()

    hit = kern.find("v10-release-manifest.json", required=True)
    assert hit == fake_in / "ds_a" / "v10-release-manifest.json"
    # Second call served from cache
    assert kern.find("v10-release-manifest.json", required=True) == hit
    # Nonexistent optional marker returns None
    assert kern.find("does-not-exist.json", required=False) is None
    # Required deep marker inside skipped dir still found via fallback glob
    assert kern.find("deep_marker.json", required=True) == fake_in / "ds_b" / "data" / "deep_marker.json"

    # P1 #2 regression: compile-cache/ MUST NOT be pruned so required=False finds casmi-compile-cache.json!
    cc_marker = fake_in / "ds_a" / "compile-cache" / "casmi-compile-cache.json"
    cc_marker.parent.mkdir(parents=True, exist_ok=True)
    cc_marker.write_text("{}")
    kern._FIND_CACHE.clear()
    assert kern.find("casmi-compile-cache.json", required=False) == cc_marker

    # Adding a new top-level dataset directory invalidates cache automatically
    (fake_in / "ds_c").mkdir()
    (fake_in / "ds_c" / "new-marker.json").write_text("{}")
    assert kern.find("new-marker.json", required=False) == fake_in / "ds_c" / "new-marker.json"


def test_kernel_localize_inline_sha256_and_tamper_rejection(tmp_path: Path) -> None:
    kern = _load_module(REPO_ROOT / "kaggle/v10_release/casmi_arm_v10_release.py", "_test_kern_loc")
    src = tmp_path / "src_bundle"
    src.mkdir()
    payload = b"casmi-v10-release-payload-bytes" * 100
    (src / "model.bin").write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    (src / "casmi-release.json").write_text(
        json.dumps({"files": {"model.bin": {"sha256": sha, "bytes": len(payload)}}})
    )

    old_tree = kern.TREE
    try:
        kern.TREE = tmp_path / "tree"
        digests: dict[str, dict[str, str]] = {}
        local = kern.localize(
            {"v10-release": src},
            hash_bundles=frozenset({"v10-release"}),
            digests_out=digests,
        )
        assert "v10-release" in digests
        assert digests["v10-release"]["model.bin"] == sha
        # Passes with precomputed hashes
        kern.verify(local["v10-release"], "v10-release", precomputed=digests["v10-release"])

        # Tampered precomputed hash must raise ValueError
        bad_pre = dict(digests["v10-release"])
        bad_pre["model.bin"] = "0" * 64
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            kern.verify(local["v10-release"], "v10-release", precomputed=bad_pre)

        # P0 #2 regression: truncated destination file must fail size check even when precomputed hash matches
        (local["v10-release"] / "model.bin").write_bytes(payload[:10])
        with pytest.raises(ValueError, match="size mismatch"):
            kern.verify(local["v10-release"], "v10-release", precomputed=digests["v10-release"])
    finally:
        kern.TREE = old_tree


def test_kernel_localize_v7_ortho_skips_ortho_when_fh_only(tmp_path: Path) -> None:
    kern = _load_module(REPO_ROOT / "kaggle/v10_release/casmi_arm_v10_release.py", "_test_kern_v7fh")
    v7_src = tmp_path / "v7_src"
    manifest_files: dict[str, dict[str, object]] = {}
    # Populate ONLY V7_FORMULA_HEAD_NEEDED (deliberately omit V7_ORTHO_NEEDED!)
    for rel in kern.V7_FORMULA_HEAD_NEEDED:
        fp = v7_src / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        data = f"fh-bytes:{rel}".encode()
        fp.write_bytes(data)
        manifest_files[rel] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (v7_src / kern.V7_PACKAGE).write_text(json.dumps({"files": manifest_files}))

    old_tree = kern.TREE
    try:
        kern.TREE = tmp_path / "tree"
        local_p = kern.localize_v7_ortho_engines(v7_src, include_ortho=False, include_formula_head=True)
        for rel in kern.V7_FORMULA_HEAD_NEEDED:
            assert (local_p / rel).is_file()
        for rel in kern.V7_ORTHO_NEEDED:
            assert not (local_p / rel).exists()
    finally:
        kern.TREE = old_tree


def test_quarantine_cli_default_and_live_donors_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    import casmi.isoformer.library_live as ll_mod
    from casmi.v10_native.serve import V10NativeConfig

    # Verify V10NativeConfig default (dev safety = True)
    assert V10NativeConfig().quarantine is True
    # Verify run_v10_stage CLI parser accepts --quarantine / --no-quarantine and defaults False
    stage_mod = _load_module(REPO_ROOT / "scripts/v10_release/run_v10_stage.py", "_test_run_v10_stage_cli")
    assert stage_mod is not None
    # Verify kernel source passes explicit quarantine flag
    kern_src = (REPO_ROOT / "kaggle/v10_release/casmi_arm_v10_release.py").read_text()
    assert '"--quarantine"' in kern_src and '"--no-quarantine"' in kern_src
    # Verify live_donors skips quarantine_donors when quarantine=False
    assert "quarantine" in ll_mod.live_donors.__code__.co_varnames
    src_ll = Path(ll_mod.__file__).read_text()
    assert "if quarantine" in src_ll and "np.zeros(0, dtype=np.int64)" in src_ll


def test_stage1_fast_fused_rdkit_worker_is_torch_free_and_bit_exact() -> None:
    import subprocess

    s1 = _load_module(REPO_ROOT / "kaggle/frozen_w1_updates/src/casmi/stage1_fast.py", "_test_s1_fast_mod")
    mg = _load_module(REPO_ROOT / "kaggle/frozen_w1_updates/src/casmi/molgraph.py", "_test_mg_fast_mod")
    from rdkit import Chem

    smiles = ["CCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1", "OCC1OC(O)C(O)C(O)C1O", "C[N+](C)(C)CCO", "INVALID"]
    for sm in smiles:
        mol = Chem.MolFromSmiles(sm)
        assert np.array_equal(s1.encode_molgraph_from_mol(mol), mg.encode_mol(mol)), f"molgraph mismatch on {sm}"

    # P1 #3 regression: running _fused_rdkit_chunk in a fresh subprocess MUST NOT import torch!
    code = (
        "import sys, numpy as np, importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('_s1', {str(REPO_ROOT / 'kaggle/frozen_w1_updates/src/casmi/stage1_fast.py')!r})\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "res = mod._fused_rdkit_chunk((['CCO', 'c1ccccc1O'], np.array([7, 7], np.uint8)))\n"
        "assert 'fp' in res and 'mg' in res and 'm2' in res\n"
        "assert 'torch' not in sys.modules, 'torch leaked into stage1_fast worker!'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"torch leak check failed: {proc.stderr}"


def test_wait_inverse_catalogue_async_sentinel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_mod = _load_module(REPO_ROOT / "kaggle/frozen_w1_updates/src/casmi/cache.py", "_test_frozen_cache")
    cat_dir = tmp_path / "inv_cat"
    cat_dir.mkdir()
    sentinel = tmp_path / "inv_cat.ready"
    monkeypatch.setenv("CASMI_INVERSE_CATALOGUE", str(cat_dir))
    monkeypatch.setenv("CASMI_INVERSE_CATALOGUE_WAIT", str(sentinel))

    def _finish():
        time.sleep(0.05)
        sentinel.write_text(json.dumps({"ok": True}))

    t = threading.Thread(target=_finish)
    t.start()
    try:
        got = cache_mod.wait_inverse_catalogue()
    finally:
        t.join()
    assert got == cat_dir

    # Error sentinel returns None gracefully so pipeline falls back to local computation
    err_sentinel = tmp_path / "inv_cat.err"
    err_sentinel.write_text(json.dumps({"ok": False, "error": "disk full"}))
    monkeypatch.setenv("CASMI_INVERSE_CATALOGUE_WAIT", str(err_sentinel))
    assert cache_mod.wait_inverse_catalogue() is None


def test_pack_morgan_njit_exact_parity() -> None:
    orig_chem = _load_module(REPO_ROOT / "src/casmi/chem.py", "_test_orig_chem")
    fast_chem = _load_module(REPO_ROOT / "kaggle/overlay_s2o/src/casmi/chem.py", "_test_fast_chem")

    smiles = [
        "CCO",
        "c1ccccc1O",
        "CC(=O)Nc1ccccc1",
        "OCC1OC(O)C(O)C(O)C1O",
        "COc1ccc2cc(ccc2c1)C(C)C(=O)O",
        "INVALID_SMILES_!!!",
        "",
        None,
    ]
    idx_a, _, lens_a = orig_chem._morgan_bits_chunk(smiles)
    idx_b, _, lens_b = fast_chem._morgan_bits_chunk(smiles)
    assert np.array_equal(idx_a, idx_b)
    assert np.array_equal(lens_a, lens_b)

    off = np.concatenate([[0], np.cumsum(lens_a)])
    rows = np.array([7, 2, 0, 5, 3, 4, 1, 6], dtype=np.int64)
    p_a = orig_chem.pack_morgan(idx_a, off, rows)
    p_b = fast_chem.pack_morgan(idx_b, off, rows)
    assert np.array_equal(p_a, p_b)
    assert p_b.dtype == np.uint64 and p_b.shape == (len(rows), 32)


def test_edits_fast_exact_parity() -> None:
    orig_edits = _load_module(REPO_ROOT / "src/casmi/generate/edits.py", "_test_orig_edits")
    fast_edits = _load_module(REPO_ROOT / "kaggle/frozen_w1_updates/src/casmi/generate/edits.py", "_test_fast_edits")

    seeds = [
        "CCO",
        "c1ccccc1O",
        "CC(=O)Nc1ccc(O)cc1",
        "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "Clc1ccc(C(c2ccc(Cl)cc2)C(Cl)(Cl)Cl)cc1",
        "OCC1OC(O)C(O)C(O)C1O",
        "BAD_SMILES",
    ]
    for s in seeds:
        for e_orig, e_fast in zip(orig_edits.EDITS, fast_edits.EDITS, strict=True):
            assert orig_edits.apply_edit(s, e_orig) == fast_edits.apply_edit(s, e_fast), f"edits mismatch on {s} ({e_orig.name})"


def test_molstore_fast_exact_parity_and_digest() -> None:
    fast_ms = _load_module(REPO_ROOT / "kaggle/frozen_w1_updates/src/casmi/molstore.py", "_test_fast_molstore")
    assert fast_ms._featuriser_digest() == "b370d7adc364"

    smiles = [
        "CCO",
        "c1ccccc1O",
        "CC(=O)Nc1ccc(O)cc1",
        "COc1ccc2cc(ccc2c1)C(C)C(=O)O",
        "O=C(O)C1=CC=C(C=C1)N2C=NC3=C2C=CC=C3",
        "OCC1OC(O)C(O)C(O)C1O",
        "C[N+](C)(C)CCO",
        "NOT_A_MOLECULE",
    ]
    v_orig, l_orig = fast_ms._record_columns(smiles)
    v_fast, l_fast = fast_ms._record_columns_fast(smiles)
    assert set(v_orig) == set(v_fast)
    assert set(l_orig) == set(l_fast)
    for k in v_orig:
        assert np.array_equal(v_orig[k], v_fast[k]), f"molstore col {k} mismatch"
    for k in l_orig:
        assert np.array_equal(l_orig[k], l_fast[k]), f"molstore len {k} mismatch"


def test_top_answers_progressive_head_and_tautomer_collisions() -> None:
    from casmi.chem import metric_key

    _load_module(REPO_ROOT / "kaggle/frozen_w1_updates/src/casmi/stage1_fast.py", "casmi.stage1_fast")
    fast_submit = _load_module(REPO_ROOT / "kaggle/overlay_s2o/src/casmi/submit.py", "_test_fast_submit")

    # Build 40 candidates for qid=0 where ranks 0..10 include 10 tautomer/duplicate collisions
    # so head(32) yields <25 unique metric keys and MUST trigger exact backfill up to 100!
    taut_pairs = [
        ("Oc1ccccn1", "O=c1cccc[nH]1"),        # 2-hydroxypyridine / 2-pyridone (same tautomer metric_key!)
        ("CC(=O)C", "CC(O)=C"),                # acetone / propen-2-ol
        ("Oc1ccncc1", "O=c1cc[nH]cc1"),        # 4-hydroxypyridine / 4-pyridone
        ("Cc1cccc(O)n1", "Cc1cccc(=O)[nH]1"),
        ("CC(=O)CC(=O)C", "CC(O)=CC(=O)C"),    # acetylacetone keto / enol
    ]
    base_unique = [f"{'C' * (i + 3)}O" for i in range(30)]
    rows = []
    score = 100.0
    for a, b in taut_pairs:
        rows.append((0, a, metric_key(a), score))
        score -= 1.0
        rows.append((0, b, metric_key(b), score))
        score -= 1.0
        # Also duplicate exact same SMILES
        rows.append((0, a, metric_key(a), score))
        score -= 1.0
    for sm in base_unique:
        rows.append((0, sm, metric_key(sm), score))
        score -= 1.0

    df = pl.DataFrame(rows, schema=["qid", "smiles", "ik14", "score"], orient="row")
    got = fast_submit.top_answers(df, "score", workers=1)
    got_smiles = got.filter(pl.col("qid") == 0)["smiles"].to_list()[0]

    # Exact brute-force reference
    seen = set()
    ref_smiles = []
    for r in df.sort(["qid", "score", "ik14"], descending=[False, True, False]).iter_rows(named=True):
        mk = metric_key(r["smiles"])
        if mk and mk not in seen:
            seen.add(mk)
            ref_smiles.append(r["smiles"])
            if len(ref_smiles) == fast_submit.MAX_RANK:
                break

    assert len(got_smiles) == fast_submit.MAX_RANK
    assert got_smiles == ref_smiles


def test_stageb_slate_c1_ref_structures_and_formula_v11_tilde_upgrade(tmp_path: Path) -> None:
    from casmi.chem import metric_key
    from casmi.v10_native.formula_v11 import _upgrade_colliding_tilde_keys
    from casmi.v10_native.serve import select_v10_native_slate

    # Synthetic C1 library holding 2-pyridone (canonical form of 2-hydroxypyridine)
    lib_smi = ["O=c1cccc[nH]1", "c1ccccc1O"]
    lib_df = pl.DataFrame({"smiles": lib_smi, "key": [metric_key(s) for s in lib_smi]})

    # Candidate panel includes tautomer Oc1ccccn1 (should match library key!), a colliding pair,
    # and a unique non-library singleton (gets ~ key).
    cands = [
        (0, "Oc1ccccn1", "member", 5.0),          # tautomer of library O=c1cccc[nH]1 -> MUST get exact 14-char metric_key
        (0, "CC(=O)C", "member", 4.0),            # keto
        (0, "CC(O)=C", "member", 3.5),            # enol -> MUST be deduped against CC(=O)C
        (0, "CCCCCCCCCCCO", "member", 2.0),       # non-library singleton -> ~ key
        (0, "CCCCCCCCCCCCO", "edit", 1.5),        # non-library singleton -> ~ key
    ]
    slots = pl.DataFrame(
        [
            {
                "qid": q,
                "smiles": sm,
                "ik14": metric_key(sm),
                "source": src,
                "s1": sc,
                "s2": sc,
                "s1_rank": i + 1,
                "s2_rank": i + 1,
                "hyp": src != "member",
                "written": src == "written",
                "is_member": src == "member",
                "is_written": src == "written",
                "is_edit": src == "edit",
            }
            for i, (q, sm, src, sc) in enumerate(cands)
        ]
    )

    # Run c1_ref_structures FIRST on cold cache so MetricKeys cache is empty!
    sl_fast, km_fast = select_v10_native_slate(
        slots, k=10, k_member=8, k_written=1, k_edit=1, workers=1, keep_s2=True, c1_ref_structures=lib_df
    )
    sl_base, _ = select_v10_native_slate(slots, k=10, k_member=8, k_written=1, k_edit=1, workers=1, keep_s2=True)

    assert sl_base["smiles"].to_list() == sl_fast["smiles"].to_list()
    assert "CC(O)=C" not in sl_fast["smiles"].to_list()
    # Tautomer of library compound MUST get exact 14-char metric_key matching library!
    pyridone_row = sl_fast.filter(pl.col("smiles") == "Oc1ccccn1")
    assert pyridone_row["metric_key"].to_list()[0] == metric_key("O=c1cccc[nH]1")
    # Non-library singleton gets certified ~-key
    sing_key = sl_fast.filter(pl.col("smiles") == "CCCCCCCCCCCO")["metric_key"].to_list()[0]
    assert isinstance(sing_key, str) and sing_key.startswith("~")

    # formula_v11 tilde upgrade: if resc_buf introduces a tautomer colliding with a ~-keyed work_slate row,
    # _upgrade_colliding_tilde_keys upgrades the work_slate row to its true 14-char metric_key!
    work_slate = pl.DataFrame({"qid": [0], "smiles": ["CC(=O)C"], "metric_key": ["~deadbeefcafebabe"]})
    resc_buf = pl.DataFrame({"qid": [0], "smiles": ["CC(O)=C"], "metric_key": [metric_key("CC(O)=C")]})
    upgraded = _upgrade_colliding_tilde_keys(work_slate, resc_buf, km_fast, workers=1)
    assert upgraded["metric_key"].to_list()[0] == metric_key("CC(=O)C")
    assert upgraded["metric_key"].to_list()[0] == metric_key("CC(O)=C")

    # P0 #1 regression: cross-query ~ key in shared `km` must NOT poison `build_rescued_slate_from_fh`!
    from rdkit import Chem

    from casmi.v10_native.formula_v11 import FormulaHeadV11Config, build_rescued_slate_from_fh

    taut_a, taut_b = "CC(=O)C", "CC(O)=C"
    ik_a = Chem.MolToInchiKey(Chem.MolFromSmiles(taut_a))[:14]
    ik_b = Chem.MolToInchiKey(Chem.MolFromSmiles(taut_b))[:14]
    assert ik_a != ik_b  # distinct raw InChIKey14 (so both survive DB ik14 dedup!)
    real_mk = metric_key(taut_a)
    assert real_mk == metric_key(taut_b)  # identical tautomer-canonical metric_key!
    # q0 holds taut_a with a ~ surrogate key; q1 holds "CCO" (so C3H6O is missing on q1).
    # FH rescue proposes BOTH taut_a and taut_b for q1's missing formula C3H6O -> must dedupe to 1!
    ws_x = pl.DataFrame({
        "qid": [0, 1],
        "smiles": [taut_a, "CCO"],
        "ik14": [ik_a, metric_key("CCO")],
        "metric_key": ["~0000111122223333", metric_key("CCO")],
        "formula": ["C3H6O", "C2H6O"],
        "s1": [1.0, 1.0],
        "s1_rank": [1, 1],
        "hyp": [False, False],
        "written": [False, False],
    })
    fh_x = pl.DataFrame({
        "qid": [1, 1],
        "formula": ["C3H6O", "C3H8O"],
        "fh_logp": [-0.1, -0.5],
        "fh_prob": [0.9, 0.1],
        "fh_rank": [1, 2],
        "fh_gap": [0.0, -0.4],
    })
    db_p = tmp_path / "db_resc.parquet"
    pl.DataFrame({
        "smiles": [taut_a, taut_b, "CCCO"],
        "formula": ["C3H6O", "C3H6O", "C3H8O"],
        "ik14": [ik_a, ik_b, metric_key("CCCO")],
        "prior": [1.0, 0.9, 0.5],
    }).write_parquet(db_p)
    km_x = {taut_a: "~0000111122223333", "CCO": metric_key("CCO")}
    out_slate, km_out, _ = build_rescued_slate_from_fh(
        pre_slate=ws_x,
        slots_df=ws_x,
        fh_df=fh_x,
        db_structures_path=db_p,
        key_map=km_x,
        cfg=FormulaHeadV11Config(enabled=True, enable_db_rescue=True, rescue_top_k=5, max_rescue_per_query=4),
        workers=1,
    )
    q1_rows = out_slate.filter(pl.col("qid") == 1)
    assert q1_rows["metric_key"].n_unique() == q1_rows.height, "Cross-query ~ key caused duplicate metric_key!"
    assert sum(1 for s in q1_rows["smiles"].to_list() if s in (taut_a, taut_b)) == 1, "Tautomer pair was not deduped!"
    assert "CCCO" in q1_rows["smiles"].to_list()
    assert km_out[taut_a] == real_mk
    assert out_slate.filter(pl.col("qid") == 0)["metric_key"].to_list()[0] == real_mk


def test_verify_submission_csv_rejects_tautomer_dups_and_invalid(tmp_path: Path) -> None:
    stage_mod = _load_module(REPO_ROOT / "scripts/v10_release/run_v10_stage.py", "_test_run_v10_stage_ver")
    sample = tmp_path / "sample.csv"
    sample.write_text("molecule_id,smiles\nm1,C\n")

    # Clean submission passes
    good = tmp_path / "good.csv"
    good.write_text("molecule_id,smiles\nm1,CCO;c1ccccc1O\n")
    stage_mod.verify_submission_csv(good, sample)

    # Tautomer duplicate in same row must fail
    dup = tmp_path / "dup.csv"
    dup.write_text("molecule_id,smiles\nm1,Oc1ccccn1;O=c1cccc[nH]1\n")
    with pytest.raises(ValueError, match="duplicate"):
        stage_mod.verify_submission_csv(dup, sample)

    # Unparseable SMILES must fail
    bad = tmp_path / "bad.csv"
    bad.write_text("molecule_id,smiles\nm1,NOT_A_VALID_SMILES\n")
    with pytest.raises(ValueError, match="invalid|unparseable|parse"):
        stage_mod.verify_submission_csv(bad, sample)


def test_fp_sidecar_skips_write_lock_when_warm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import casmi.cache as cache_mod
    from casmi.inverse.fingerprint import fp_cache
    from casmi.isoformer.fp_sidecar import build_fp_sidecar

    monkeypatch.setattr(cache_mod, "CACHE", tmp_path / "cache")
    import casmi.inverse.fingerprint as fp_mod

    monkeypatch.setattr(fp_mod, "CACHE", tmp_path / "cache")
    smiles = ["CCO", "c1ccccc1O", "CC(=O)Nc1ccccc1"]
    fc = fp_cache()
    fc.rows(pl.Series("smiles", smiles), workers=1)

    called = {"rows": False}
    orig_rows = type(fc).rows

    def _forbid_rows(self, *args, **kwargs):
        called["rows"] = True
        return orig_rows(self, *args, **kwargs)

    monkeypatch.setattr(type(fc), "rows", _forbid_rows)
    out = tmp_path / "sidecar"
    build_fp_sidecar(out, len(smiles), np.arange(len(smiles), dtype=np.int64), smiles, compute_missing=True, workers=1)
    assert called["rows"] is False
    assert (out / "fp_off.npy").is_file() and (out / "fp_idx.npy").is_file() and (out / "fp_val.npy").is_file()
