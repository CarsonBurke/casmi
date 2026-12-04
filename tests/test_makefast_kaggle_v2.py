"""Unit tests for Kaggle 2xT4 Make-Fast v2 exact-parity speedups & safe fast-commit mode."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def release_kernel():
    return _load_module("casmi_arm_v10_release_mod", REPO / "kaggle/v10_release/casmi_arm_v10_release.py")


@pytest.fixture(scope="module")
def run_v10_stage_mod():
    return _load_module("run_v10_stage_mod", REPO / "scripts/v10_release/run_v10_stage.py")


@pytest.fixture(scope="module")
def build_v10_mod():
    return _load_module("build_kaggle_v10_mod", REPO / "scripts/v10_release/build_kaggle_v10.py")


def _make_synthetic_test_parquet(path: Path, n_mols: int = 80) -> tuple[Path, str]:
    adducts = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+CH2O2-H]-", "[M+K]+", "[M+Cl]-"]
    rows = []
    for i in range(n_mols):
        mid = f"MOL_{i:04d}"
        add = adducts[i % len(adducts)]
        if i % 3 == 0:
            ce = [20.0]
        elif i % 3 == 1:
            ce = [10.0, 20.0, 40.0]
        else:
            ce = []
        rows.append({"molecule_id": mid, "adduct": add, "collision_energy_ev": ce, "precursor_mz": 250.0 + i})
        if i % 2 == 0:
            rows.append({"molecule_id": mid, "adduct": add, "collision_energy_ev": [40.0], "precursor_mz": 250.0 + i})
    pl.DataFrame(rows).write_parquet(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, sha


# ---------------------------------------------------------------------------
# Workstream 4: Safe Fast-Commit Mode & Release Gate
# ---------------------------------------------------------------------------


def test_commit_subset_rerun_always_ignored(tmp_path: Path, release_kernel) -> None:
    test_p, sha = _make_synthetic_test_parquet(tmp_path / "test.parquet", n_mols=60)
    v10_hdr = {"commit_queries": {"molecules": 16, "stratified": True, "test_sha256": sha}}
    info: dict = {}
    out = release_kernel.commit_subset({}, test_p, rerun=True, check=None, v10_header=v10_hdr, info_out=info)
    assert out == test_p
    assert not info.get("active", False)


def test_commit_subset_sha256_mismatch_refused(tmp_path: Path, release_kernel) -> None:
    test_p, _ = _make_synthetic_test_parquet(tmp_path / "test.parquet", n_mols=60)
    v10_hdr = {"commit_queries": {"molecules": 16, "stratified": True, "test_sha256": "0" * 64}}
    info: dict = {}
    out = release_kernel.commit_subset({}, test_p, rerun=False, check=None, v10_header=v10_hdr, info_out=info)
    assert out == test_p
    assert not info.get("active", False)


def test_commit_subset_stratified_selection(tmp_path: Path, release_kernel) -> None:
    test_p, sha = _make_synthetic_test_parquet(tmp_path / "test.parquet", n_mols=70)
    v10_hdr = {"commit_queries": {"molecules": 21, "stratified": True, "test_sha256": sha}}
    info: dict = {}
    with mock.patch.object(release_kernel, "TREE", tmp_path / "tree"):
        out = release_kernel.commit_subset({}, test_p, rerun=False, check=None, v10_header=v10_hdr, info_out=info)
    assert out != test_p and out.is_file()
    assert info["active"] is True
    assert info["live_queries"] == 21
    assert info["total_molecules"] == 70
    sub_df = pl.read_parquet(out)
    assert sub_df["molecule_id"].n_unique() == 21
    # All 7 distinct adducts AND all 3 CE buckets (zero/single/stepped) must be covered in the 21-mol sample
    assert set(sub_df["adduct"].unique().to_list()) == {
        "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+CH2O2-H]-", "[M+K]+", "[M+Cl]-"
    }
    ce_lens = {len(v) for v in sub_df["collision_energy_ev"].to_list()}
    assert {0, 1, 3}.issubset(ce_lens)


def test_write_submission_and_release_gate_commit_subset(tmp_path: Path, run_v10_stage_mod) -> None:
    from casmi.v10_native.release_gate import check_stage_receipt, check_staged_dataset

    # 10 total sample rows; 4 live commit-subset queries
    sample_p = tmp_path / "sample_submission.csv"
    with sample_p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        for i in range(10):
            w.writerow([f"M{i}", "CCO"])

    q_p = tmp_path / "queries.parquet"
    pl.DataFrame({"qid": [0, 1, 2, 3], "molecule_id": ["M0", "M2", "M5", "M8"]}).write_parquet(q_p)
    top25 = pl.DataFrame(
        {
            "qid": [0, 1, 2, 3],
            "smiles": [["CCO", "CCC"], ["c1ccccc1"], ["CC(=O)O"], ["CCN"]],
        }
    )
    out_csv = tmp_path / "submission.csv"
    ws = run_v10_stage_mod.write_submission_from_top25(
        top25, q_p, sample_p, out_csv, workers=1, commit_subset_queries=4
    )
    assert ws["total_rows"] == 10
    assert ws["v10_rows"] == 4
    assert ws["live_queries"] == 4
    assert ws["live_v10_rows"] == 4
    assert ws["live_stage_a_fallback_rows"] == 0
    assert ws["live_const_fallback_rows"] == 0
    assert ws["commit_subset_pad_rows"] == 6

    sub_info = run_v10_stage_mod.verify_submission_csv(out_csv, sample_p, workers=1)
    assert sub_info["rows"] == 10 and sub_info["duplicate_metric_keys"] == 0

    receipt = {
        "commit_subset": {"active": True, "requested_molecules": 4, "live_queries": 4, "pad_rows": 6},
        "write_stats": ws,
        "submission": sub_info,
        "shards": [{"config": {"quarantine": False}, "c1_live": {"n_quarantined": 0}, "specuni": {"coverage": 1.0}}],
    }
    rep = check_stage_receipt(receipt, production_mode=True, expected_rows=10)
    assert rep.passed, rep.format_report()
    assert any(w.code == "COMMIT_SUBSET_ACTIVE" for w in rep.warnings)

    # Now drop 1 live query (simulate real live fallback): MUST HARD_FAIL!
    ws_bad = run_v10_stage_mod.write_submission_from_top25(
        top25.head(3), q_p, sample_p, tmp_path / "sub_bad.csv", workers=1, commit_subset_queries=4
    )
    assert ws_bad["live_const_fallback_rows"] == 1
    rep_bad = check_stage_receipt({**receipt, "write_stats": ws_bad}, production_mode=True, expected_rows=10)
    assert not rep_bad.passed
    codes = {f.code for f in rep_bad.hard_fails}
    assert "FALLBACK_ROWS_PRESENT" in codes and "ROW_COVERAGE_MISMATCH" in codes

    # Dropping a molecule in test_set (live_queries < requested_molecules): MUST HARD_FAIL!
    rep_drop = check_stage_receipt(
        {**receipt, "commit_subset": {**receipt["commit_subset"], "requested_molecules": 5}},
        production_mode=True,
        expected_rows=10,
    )
    assert not rep_drop.passed
    assert any(f.code == "COMMIT_SUBSET_DROPPED_QUERIES" for f in rep_drop.hard_fails)

    # Staged dataset commit_queries header validation: unpinned test_sha256 MUST HARD_FAIL!
    ds = tmp_path / "staged_ds"
    ds.mkdir()
    (ds / "casmi-v10-release.json").write_text(
        json.dumps(
            {
                "zero_nist": True,
                "zero_pc_sids": True,
                "quarantine": False,
                "commit_queries": {"molecules": 32, "stratified": True, "test_sha256": "short"},
            }
        )
    )
    (ds / "casmi-release.json").write_text(
        json.dumps(
            {
                "format": "casmi-release-v1",
                "files": {
                    "casmi-v10-release.json": {
                        "bytes": (ds / "casmi-v10-release.json").stat().st_size,
                        "sha256": hashlib.sha256((ds / "casmi-v10-release.json").read_bytes()).hexdigest(),
                    }
                },
            }
        )
    )
    ds_rep = check_staged_dataset(ds, verify_sha256=True, production_mode=True)
    assert not ds_rep.passed
    assert any(f.code == "HEADER_COMMIT_QUERIES_UNPINNED" for f in ds_rep.hard_fails)


# ---------------------------------------------------------------------------
# Workstream 1: Double-Buffered Copies, Deferred Staging, Ready Markers
# ---------------------------------------------------------------------------


def test_double_buffered_copy_and_verify_subset(tmp_path: Path, release_kernel) -> None:
    bundle = tmp_path / "raw_bundle"
    (bundle / "keep").mkdir(parents=True)
    (bundle / "defer").mkdir(parents=True)
    p1 = bundle / "keep/a.bin"
    p2 = bundle / "defer/b.bin"
    p1.write_bytes(os.urandom(200_000))
    p2.write_bytes(os.urandom(300_000))
    manifest = {
        "format": "casmi-release-v1",
        "files": {
            "keep/a.bin": {"bytes": p1.stat().st_size, "sha256": hashlib.sha256(p1.read_bytes()).hexdigest()},
            "defer/b.bin": {"bytes": p2.stat().st_size, "sha256": hashlib.sha256(p2.read_bytes()).hexdigest()},
        },
    }
    (bundle / "casmi-release.json").write_text(json.dumps(manifest))

    dst = tmp_path / "local_bundle"
    digs: dict[str, str] = {}
    with mock.patch.object(release_kernel, "COPY_BLOCK", 64 * 1024):
        n1 = release_kernel._copy_bundle_missing(
            bundle, dst, only_prefixes=("keep/", "casmi-release.json"), compute_sha256=True, digests_out=digs
        )
        assert n1 >= p1.stat().st_size
        assert (dst / "keep/a.bin").is_file() and not (dst / "defer/b.bin").exists()
        release_kernel.verify_subset(dst, "test startup", precomputed=digs)

        # Now background-copy the deferred file and verify the full manifest
        n2 = release_kernel._copy_bundle_missing(bundle, dst, compute_sha256=True, digests_out=digs)
        assert n2 == p2.stat().st_size
        release_kernel.verify(dst, "test full", precomputed=digs)
        assert (dst / "keep/a.bin").read_bytes() == p1.read_bytes()
        assert (dst / "defer/b.bin").read_bytes() == p2.read_bytes()

        # Verify _copy_streamed with drop_cache=True also hashes accurately
        out_dc = tmp_path / "dc.bin"
        sz, h_dc = release_kernel._copy_streamed(p2, out_dc, compute_sha256=True, drop_cache=True)
        assert sz == p2.stat().st_size
        assert h_dc == manifest["files"]["defer/b.bin"]["sha256"]


def test_wait_ready_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_ov = _load_module("frozen_cache_mod", REPO / "kaggle/frozen_w1_updates/src/casmi/cache.py")
    monkeypatch.delenv("CASMI_TEST_WAIT", raising=False)
    assert cache_ov.wait_ready_marker("CASMI_TEST_WAIT", "test") is True

    ok_p = tmp_path / "ok.json"
    ok_p.write_text(json.dumps({"ok": True}))
    monkeypatch.setenv("CASMI_TEST_WAIT", str(ok_p))
    assert cache_ov.wait_ready_marker("CASMI_TEST_WAIT", "test", timeout_s=2.0) is True

    err_p = tmp_path / "err.json"
    err_p.write_text(json.dumps({"ok": False, "error": "boom"}))
    monkeypatch.setenv("CASMI_TEST_WAIT", str(err_p))
    assert cache_ov.wait_ready_marker("CASMI_TEST_WAIT", "test", timeout_s=2.0) is False


# ---------------------------------------------------------------------------
# Workstream 2: Stage-A Fused Identities+Featurise, Fast Guided Seeds, Overlap
# ---------------------------------------------------------------------------


def test_identities_and_featurise_parity(tmp_path: Path) -> None:
    import subprocess

    # Build a tiny symlinked overlay (exact Kaggle stage_a_fast layout) so stage1_fast sees frozen cache/molgraph
    ov_src = tmp_path / "ov/src"
    for root in (REPO / "src", REPO / "kaggle/frozen_w1_updates/src"):
        for f in root.rglob("*"):
            if not f.is_file() or "__pycache__" in f.parts or f.suffix in {".pyc", ".pyo"}:
                continue
            dst = ov_src / f.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)
            dst.symlink_to(f)

    code = f"""
import polars as pl
from pathlib import Path
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from casmi.cache import CACHE
from casmi.chem import morgan_cache
from casmi.molgraph import graph_cache
from casmi.stage1_fast import (
    FP_MORGAN, FP_MORGAN_RADIUS, FP_PAIR, FP_TORSION, FingerprintCache, identities_and_featurise
)

smiles = [
    "CCO", "c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O", "C[C@H](O)C(=O)O",
    "C[C@@H](O)C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "INVALID_SMILES_XYZ",
]
ident = identities_and_featurise(smiles, workers=1, identity_cache=Path("{tmp_path}/identities"))
got = {{r["smiles"]: (r["ik14"], r["formula"], r["mono"]) for r in ident.to_dicts()}}
for s in smiles:
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        assert got[s] == (None, None, None)
    else:
        assert got[s][0] == Chem.MolToInchiKey(mol)[:14]
        assert got[s][1] == CalcMolFormula(mol)
        assert abs(got[s][2] - ExactMolWt(mol)) < 1e-9
valid_s = pl.Series("smiles", [s for s in smiles if s != "INVALID_SMILES_XYZ"])
fc = FingerprintCache(CACHE / f"fp_morgan{{FP_MORGAN_RADIUS}}-{{FP_MORGAN}}_ap{{FP_PAIR}}_tt{{FP_TORSION}}", None)
assert fc.found(valid_s).height == len(valid_s)
assert graph_cache().found(valid_s).height == len(valid_s)
assert morgan_cache().found(valid_s).height == len(valid_s)
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(ov_src),
        "CASMI_SRC": str(ov_src),
        "CASMI_CACHE_ROOT": str(tmp_path / "cache"),
        "CASMI_INVERSE_CATALOGUE": "",
    }
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_guided_sorted_isomers_exact_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    # Load Kaggle frozen morgan_rows overlay so guided_ov finds STORE/MorganRows/open_bound
    mr_ov = _load_module("casmi.generate.morgan_rows", REPO / "kaggle/frozen_w1_updates/src/casmi/generate/morgan_rows.py")
    monkeypatch.setitem(sys.modules, "casmi.generate.morgan_rows", mr_ov)
    guided_ov = _load_module("guided_ov_mod", REPO / "kaggle/frozen_w1_updates/src/casmi/generate/guided.py")
    from casmi.chem import MORGAN_BITS, MORGAN_RADIUS, morgan_cache, pack_morgan
    from casmi.generate import pipeline

    # Build a synthetic 3-row-group mono-sorted structures.parquet with exact ties & distinct isomers
    base_smiles = [
        "CCO", "CCCO", "CCCCO", "CCCCCO", "CC(C)O", "CCC(C)O",
        "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "Oc1ccccc1", "COc1ccccc1", "CC(=O)O",
        "CCC(=O)O", "CCCC(=O)O", "CCN", "CCCN", "CCCCN", "c1ccncc1",
        "Cc1ccncc1", "Oc1ccccn1", "CC(=O)N", "CCC(=O)N", "c1ccccc1N", "Cc1ccccc1O",
    ]
    rows = []
    for idx, sm in enumerate(base_smiles):
        mol = Chem.MolFromSmiles(sm)
        assert mol is not None
        ik = Chem.MolToInchiKey(mol)[:14]
        rows.append(
            {
                "ik14": f"{ik[:10]}{idx:04d}",  # distinct ik14 per row
                "smiles": sm,
                "mono": float(ExactMolWt(mol)),
                "pc_literature": int((idx % 3) * 10),
            }
        )
    df = pl.DataFrame(rows).sort("mono")
    db_path = tmp_path / "structures.parquet"
    df.write_parquet(db_path, row_group_size=8)  # 3 row groups
    db_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()

    # Build matching isomers store (fp.npy, db_to_row.npy, meta.json) with permuted row_map
    mc = morgan_cache()
    m_rows = mc.rows(df["smiles"], workers=1)
    idx_a, _, off_a = mc.arrays()
    fp_packed = pack_morgan(idx_a, off_a, m_rows)
    perm = np.arange(df.height - 1, -1, -1, dtype=np.int32)
    fp_perm = fp_packed[perm]
    db_to_row = np.empty(df.height, dtype=np.int32)
    db_to_row[perm] = np.arange(df.height, dtype=np.int32)
    iso_dir = tmp_path / "isomers"
    iso_dir.mkdir()
    np.save(iso_dir / "fp.npy", fp_perm)
    np.save(iso_dir / "db_to_row.npy", db_to_row)
    (iso_dir / "meta.json").write_text(
        json.dumps(
            {
                "fingerprint": f"morgan{MORGAN_RADIUS}-{MORGAN_BITS} bits",
                "rows": int(df.height),
                "database": {"sha256": db_sha, "rows": int(df.height)},
            }
        )
    )

    monkeypatch.setattr(pipeline, "DB", db_path)
    # Query masses hitting across row groups + 1 query with 0 refs (degenerate fallback)
    masses = pl.DataFrame(
        {
            "qid": [0, 1, 2],
            "query_mass": [float(df["mono"][5]) + 14.01565, float(df["mono"][15]), float(df["mono"][10])],
        }
    )
    refs = pl.DataFrame({"qid": [0, 0, 1], "smiles": ["CCCO", "Cc1ccccc1", "c1ccncc1"]})

    fast_res = guided_ov.select_seeds(masses, refs, k=3, ppm=50000.0, workers=1, isomers=iso_dir).sort(
        ["qid", "edit", "seed_sim", "seed_literature", "seed_ik14"], descending=[False, False, True, True, False]
    )
    # Compare against stock src/casmi/generate/guided.py select_seeds (1-thread baseline without row-group pushdown)
    from casmi.generate import guided as stock_guided

    base_res = stock_guided.select_seeds(masses, refs, k=3, ppm=50000.0, workers=1, isomers=iso_dir).sort(
        ["qid", "edit", "seed_sim", "seed_literature", "seed_ik14"], descending=[False, False, True, True, False]
    )

    assert fast_res.height == base_res.height and fast_res.height > 0
    cols = ["qid", "edit", "seed_ik14", "seed_smiles", "seed_literature"]
    assert fast_res.select(cols).equals(base_res.select(cols))
    assert float((fast_res["seed_sim"] - base_res["seed_sim"]).abs().max() or 0.0) == 0.0


def test_scored_on_devices_while_running_propagates_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    submit_ov = _load_module("submit_ov_mod", REPO / "kaggle/overlay_s2o/src/casmi/submit.py")
    cands = pl.DataFrame(
        {
            "qid": [0, 0, 1, 1],
            "ik14": ["A", "B", "C", "D"],
            "smiles": ["CCO", "CCC", "CCN", "CC(=O)O"],
            "formula": ["C2H6O", "C3H8", "C2H7N", "C2H4O2"],
        }
    )
    queries = pl.DataFrame({"qid": [0, 1], "spectra": [[0], [1]]})

    class _FakeProc:
        def __init__(self, *args, **kwargs):
            self.pid = 999999
            self.returncode = None

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    class _FakeStore:
        path = tmp_path / "qstore"

    cb_called = []

    def _boom():
        cb_called.append(True)
        raise ValueError("cpu callback failed")

    fake_inv_score = types.ModuleType("casmi.inverse.score")
    fake_inv_score.load_inverse = mock.MagicMock(side_effect=AssertionError("must not fall back to unsplit!"))
    fake_inv_score.score_candidates = mock.MagicMock()
    monkeypatch.setitem(sys.modules, "casmi.inverse.score", fake_inv_score)
    fake_inv_data = types.ModuleType("casmi.inverse.data")
    fake_inv_data.fp_cache = mock.MagicMock()
    monkeypatch.setitem(sys.modules, "casmi.inverse.data", fake_inv_data)

    with (
        mock.patch.object(submit_ov, "SPLIT_ROWS", 1),
        mock.patch.object(submit_ov, "visible_gpus", return_value=["0", "1"]),
        mock.patch("subprocess.Popen", side_effect=_FakeProc),
        mock.patch("os.killpg"),
        mock.patch("casmi.molgraph.graph_cache") as m_mg,
    ):
        m_mg.return_value.rows.return_value = None
        with pytest.raises(ValueError, match="cpu callback failed"):
            submit_ov.scored_on_devices(
                tmp_path / "inv.pt", "unknown", cands, queries, _FakeStore(), tmp_path / "work", 4, while_running=_boom
            )
    assert cb_called == [True]


# ---------------------------------------------------------------------------
# Workstream 3: Stage-B Exact-Parity Fixes
# ---------------------------------------------------------------------------


def test_select_v10_native_slate_loose_smiles_skips_ref_skeleton_scan() -> None:
    from casmi.structure.composition import composition_rings
    from casmi.v10_native import serve as v10_serve

    # Verify NOT_A_SMILES genuinely triggers c == 0 (the exact loose-composition branch!)
    c_chk, _ = composition_rings(pl.Series("s", ["NOT_A_SMILES"], dtype=pl.String))
    assert int(c_chk[0]) == 0

    selected = pl.DataFrame(
        {
            "qid": [0, 0, 1],
            "ik14": ["LFQSCWFLJHTTHZ", "UHOVQNZJYSORNB", "ZZZZZZZZZZZZZZ"],
            "smiles": ["CCO", "c1ccccc1", "NOT_A_SMILES"],
            "metric_key": ["~aaa", "~bbb", "~ccc"],
        }
    )
    # 50 distinct-composition library rows that would ALL be parsed if has_loose triggered full ref skeletons()
    ref_df = pl.DataFrame(
        {
            "smiles": [f"{'C' * (i + 4)}O" for i in range(50)],
            "key": [f"KEY{i:011d}" for i in range(50)],
        }
    )
    orig_skeletons = __import__("casmi.chem", fromlist=["skeletons"]).skeletons
    max_skel_batch = [0]

    def _spy_skeletons(sm_list, workers):
        max_skel_batch[0] = max(max_skel_batch[0], len(sm_list))
        return orig_skeletons(sm_list, workers)

    with mock.patch("casmi.chem.skeletons", side_effect=_spy_skeletons):
        out_df, _km = v10_serve._resolve_selected_keys_for_c1(selected, {}, ref_df, workers=1)
    assert out_df.height == 3
    assert max_skel_batch[0] <= 3  # NEVER ran skeletons() over the 50 ref_df rows!


def test_v11_unify_skeleton_gate_preserves_tautomer_dedup() -> None:
    from casmi.chem import skeletons
    from casmi.v10_native.serve import resolve_metric_keys

    # 2-pyridone vs 2-hydroxypyridine: DIFFERENT SMILES, SAME skeleton & SAME metric_key (tautomers!)
    s_en = "Oc1ccccn1"
    s_ke = "O=c1cccc[nH]1"
    # Unique-skeleton molecules (different formulas -> 0 collisions)
    unique_mols = ["CCO", "c1ccccc1", "CC(=O)O", "CCCCN"]
    all_s = [s_en, s_ke, *unique_mols]
    sk = skeletons(all_s, workers=1)
    assert int(sk[0]) == int(sk[1]) and int(sk[0]) != 0
    assert len({int(sk[i]) for i in range(2, len(all_s))}) == len(unique_mols)
    # Tautomers collide on skeleton -> resolved via resolve_metric_keys to IDENTICAL metric_key!
    km = resolve_metric_keys([s_en, s_ke], workers=1)
    assert km[s_en] == km[s_ke] and len(km[s_en]) == 14


def test_max_resident_specuni_models_allows_5_abc_on_t4() -> None:
    from casmi.v10_native.serve import _max_resident_specuni_models

    class _Props:
        total_memory = int(14.6 * (2**30))  # exact Kaggle T4 VRAM

    with (
        mock.patch("torch.cuda.get_device_properties", return_value=_Props()),
        mock.patch.dict(os.environ, {}, clear=False),
    ):
        os.environ.pop("CASMI_SPECUNI_MAX_RESIDENT", None)
        assert _max_resident_specuni_models(mock.MagicMock(type="cuda")) == 6


def test_presorted_pair_chunks_alignment_and_oversized_row() -> None:
    import torch

    from casmi.specuni.model import _presorted_pair_chunks

    # Empty
    assert _presorted_pair_chunks(torch.empty(0, dtype=torch.long), 0, 8) == []
    # Single chunk
    pr1 = torch.tensor([0, 0, 1, 2, 2], dtype=torch.long)
    assert _presorted_pair_chunks(pr1, 5, 8) == [(0, 5, 0, 2)]
    # Multi chunk + oversized row (row 1 has 12 entries > pair_chunk=4!)
    pr2 = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4], dtype=torch.long)
    chunks = _presorted_pair_chunks(pr2, len(pr2), 4)
    assert chunks[0][0] == 0 and chunks[-1][1] == len(pr2)
    seen_rows: set[int] = set()
    for p0, p1, r_lo, r_hi in chunks:
        seg = pr2[p0:p1]
        assert int(seg[0]) == r_lo and int(seg[-1]) == r_hi
        seg_rows = set(seg.tolist())
        # Strict invariant: NO row straddles two chunks!
        assert not (seen_rows & seg_rows)
        seen_rows |= seg_rows
    assert seen_rows == {0, 1, 2, 3, 4}
    # Unsorted must raise ValueError
    with pytest.raises(ValueError, match="non-decreasing"):
        _presorted_pair_chunks(torch.tensor([2, 1, 0, 3, 4, 5], dtype=torch.long), 6, 2)


def test_v5_grid_energy_step_cpu_parity() -> None:
    import torch

    from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
    from casmi.v8_unify.serve_engines import _V5GridEnergyStep

    torch.manual_seed(7)
    for ebh in (False, True):
        cfg = PhysicsV5Config(n_energies=3, d_model=32, d_pair=32, energy_before_hidden=ebh)
        fwd = ForwardPhysicsV5(cfg).eval()
        step = _V5GridEnergyStep(fwd).eval()
        n_p = 64
        h_in = torch.randn(n_p, 32)
        ce_grid = torch.tensor([[35.0]], dtype=torch.float32)
        has_grid = torch.tensor([1.0], dtype=torch.float32)
        with torch.no_grad():
            ge, be = fwd.energy_cond(ce_grid, has_grid)
            fast = step(h_in, ge[:, 0], be[:, 0])
            ref = fwd._energy_capped(h_in, ge[:, 0], be[:, 0], torch.zeros(n_p, dtype=torch.long))
        assert float((fast - ref).abs().max().item()) < 1e-6


def test_p1_fused_energy_triton_sm75_smem_guard_and_blocks() -> None:
    import torch

    from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config

    class _T4Props:
        major = 7
        minor = 5
        shared_memory_per_block = 49152
        shared_memory_per_block_optin = 65536

    class _SM120Props:
        major = 12
        minor = 0
        shared_memory_per_block = 49152
        shared_memory_per_block_optin = 101376

    for dp, exp_t4, exp_sm120 in ((128, True, True), (256, True, True), (512, False, True)):
        cfg = PhysicsV5Config(n_energies=3, d_model=dp, d_pair=dp, energy_before_hidden=True)
        fwd = ForwardPhysicsV5(cfg).eval()
        fake_proj = mock.MagicMock(is_cuda=True, shape=(64, dp), device=torch.device("cuda", 0))
        with torch.no_grad():
            with mock.patch("torch.cuda.get_device_properties", return_value=_T4Props()):
                assert fwd._can_use_fused_energy_triton(fake_proj) is exp_t4
                _, bln, bj, req = fwd._fused_energy_triton_blocks(dp, fake_proj.device)
                if exp_t4:
                    assert req <= _T4Props.shared_memory_per_block
                    assert bj == 16 and bln in (16, 32)
            with mock.patch("torch.cuda.get_device_properties", return_value=_SM120Props()):
                assert fwd._can_use_fused_energy_triton(fake_proj) is exp_sm120


def test_p1_v5_live_unindexed_cuda_device_resolves_index() -> None:
    import inspect

    import torch

    from casmi.v8_unify import serve_engines

    src = inspect.getsource(serve_engines._run_forward_v5_live_core)
    assert "device.index if device.index is not None else torch.cuda.current_device()" in src
    assert "torch.cuda.set_device(cuda_idx)" in src
    assert "ev.record(torch.cuda.current_stream(dev_indexed))" in src
    # Verify bare torch.device("cuda") would have raised ValueError if passed to set_device directly
    assert torch.device("cuda").index is None


def test_p1_stage1_late_assets_atomic_symlink_preserves_adducts(tmp_path: Path, release_kernel) -> None:
    raw_assets = tmp_path / "raw_assets"
    raw_overlay = tmp_path / "raw_overlay"
    assets = tmp_path / "assets"
    overlay = tmp_path / "overlay"
    tree = tmp_path / "tree"
    (raw_assets / "data/corpus/spectra_store").mkdir(parents=True)
    (raw_overlay / "data/analog_reference").mkdir(parents=True)
    (raw_assets / "data/corpus/spectra_store/adducts.txt").write_text("[M+H]+\n")
    (raw_assets / "data/corpus/spectra_store/extra.bin").write_bytes(b"1234")
    (assets / "data/corpus/spectra_store").mkdir(parents=True)
    local_adducts = assets / "data/corpus/spectra_store/adducts.txt"
    local_adducts.write_text("[M+H]+\n")
    tree_adducts = tree / "data/corpus/spectra_store/adducts.txt"
    tree_adducts.parent.mkdir(parents=True)
    tree_adducts.symlink_to(local_adducts)
    (tree / "data").mkdir(parents=True, exist_ok=True)

    # Intercept os.replace / unlink to ensure adducts.txt is NEVER unlinked while already pointing to local_adducts
    unlinked: list[Path] = []
    orig_unlink = Path.unlink

    def _spy_unlink(self: Path, *args, **kwargs):
        unlinked.append(self)
        return orig_unlink(self, *args, **kwargs)

    with (
        mock.patch.object(Path, "unlink", _spy_unlink),
        mock.patch.object(release_kernel, "mount_entropy_reference", lambda *a, **kw: None),
    ):
        th, env = release_kernel.start_stage1_late_assets(
            raw_assets, raw_overlay, assets, overlay, {}, tree
        )
        th.join(timeout=10.0)
    assert not th.is_alive()
    assert tree_adducts not in unlinked
    assert tree_adducts.read_text() == "[M+H]+\n"
    assert (tree / "data/corpus/spectra_store/extra.bin").read_bytes() == b"1234"
    marker = json.loads(Path(env["CASMI_CORPUS_WAIT"]).read_text())
    assert marker["ok"] is True


def test_p1_can_stage_bg_requires_versioned_header_flag(release_kernel) -> None:
    import inspect

    src = inspect.getsource(release_kernel.main)
    assert 'raw_v10_header.get("stage_bg_ready_v2", False)' in src


def test_p1_build_v10_keeps_package_v7_when_e2e_enabled_with_override(build_v10_mod) -> None:
    import inspect

    src = inspect.getsource(build_v10_mod.stage_v10_dataset)
    assert 'not ortho_out.get("e2e_backbone_relpath")' in src
    assert '"stage_bg_ready_v2":' in src
    assert "fast_v2_step_e3_nan" in inspect.getsource(build_v10_mod.main)
