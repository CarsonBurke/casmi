"""Unit tests for Stage-A Kaggle MakeFast optimizations and `v9_release` kernel upgrades."""

from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path

import numpy as np
from rdkit import Chem

REPO = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fast_molgraph_encode_bit_equal() -> None:
    """Fast single-pass `molgraph.encode` is byte-identical to `atom_features` + `bond_features`."""
    from casmi.chem import ELEMENT_INDEX
    from casmi.molstore import atom_features, bond_features

    mg = _load_module("frozen_molgraph_test", REPO / "kaggle/frozen_w1_updates/src/casmi/molgraph.py")

    def ref_encode(smiles: str) -> np.ndarray:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not 0 < mol.GetNumAtoms() <= mg.MAX_ATOMS or any(a.GetSymbol() not in ELEMENT_INDEX for a in mol.GetAtoms()):
            return mg.EMPTY
        bonds, bfeat = bond_features(mol)
        n, m = mol.GetNumAtoms(), len(bonds)
        return np.concatenate([
            np.array([n, m & 0xFF, m >> 8], np.uint8),
            atom_features(mol).astype(np.uint8).ravel(),
            bonds.astype(np.uint8).ravel(),
            bfeat.astype(np.uint8).ravel(),
        ])

    samples = [
        "CCO",
        "c1ccccc1",
        "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # caffeine
        "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",  # testosterone (fused rings)
        "[NH4+].[Cl-]",  # formal charges
        "C12C3C4C1C5C2C3C45",  # cubane (many overlapping rings)
        "C" * 130,  # > MAX_ATOMS -> EMPTY
        "[Pt](Cl)(Cl)(N)N",  # element outside ELEMENT_INDEX -> EMPTY
        "not_a_smiles",  # invalid -> EMPTY
        "",  # empty -> EMPTY
    ]
    for sm in samples:
        got = mg.encode(sm)
        exp = ref_encode(sm)
        assert np.array_equal(got, exp), f"Mismatch for SMILES={sm!r}: got={got}, exp={exp}"


def test_numba_tanimoto_bit_equal() -> None:
    """Numba popcount `tanimoto` matches NumPy `bitwise_count` reference to 0.00e+00."""
    from casmi.chem import tanimoto

    def ref_tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        inter = np.bitwise_count(a[:, None, :] & b[None]).sum(-1, dtype=np.int32)
        union = np.bitwise_count(a).sum(1, dtype=np.int32)[:, None] + np.bitwise_count(b).sum(1, dtype=np.int32)[None] - inter
        return inter / np.maximum(union, 1)

    rng = np.random.default_rng(42)
    a = rng.integers(0, 1 << 63, size=(64, 32), dtype=np.uint64)
    b = rng.integers(0, 1 << 63, size=(12, 32), dtype=np.uint64)
    a[0] = 0  # empty fingerprint row
    b[0] = 0  # empty fingerprint col
    a[1] = b[1]  # exact match -> 1.0

    got = tanimoto(a, b)
    exp = ref_tanimoto(a, b)
    assert got.dtype == np.float64
    assert np.array_equal(got, exp)
    assert got[0, 0] == 0.0
    assert got[1, 1] == 1.0


def test_v9_kernel_mount_lane_localize_and_stage_a_fast_patches(tmp_path: Path) -> None:
    """`casmi_arm_v9_release.py` serializes mount reads, skips train.parquet, and applies `stage_a_fast` cleanly."""
    kern = _load_module("casmi_arm_v9_release_test", REPO / "kaggle/v9_release/casmi_arm_v9_release.py")

    # 1. MountLane serializes concurrent readers
    lane = kern.MountLane(tmp_path / "input")
    order: list[str] = []

    def worker(tag: str, delay: float) -> None:
        with lane.held(tag):
            order.append(f"enter-{tag}")
            time.sleep(delay)
            order.append(f"exit-{tag}")

    t1 = threading.Thread(target=worker, args=("a", 0.03))
    t2 = threading.Thread(target=worker, args=("b", 0.01))
    t1.start()
    time.sleep(0.005)
    t2.start()
    t1.join()
    t2.join()
    assert order == ["enter-a", "exit-a", "enter-b", "exit-b"]

    # 2. localize honors `only` (skips competition train.parquet)
    comp = tmp_path / "input/comp"
    comp.mkdir(parents=True)
    (comp / "test.parquet").write_bytes(b"test")
    (comp / "sample_submission.csv").write_bytes(b"molecule_id,smiles\n")
    (comp / "train.parquet").write_bytes(b"HUGE_TRAIN")
    old_tree = kern.TREE
    kern.TREE = tmp_path / "tree"
    try:
        loc = kern.localize({"competition": comp}, only={"competition": ("test.parquet", "sample_submission.csv")})
        assert (loc["competition"] / "test.parquet").is_file()
        assert (loc["competition"] / "sample_submission.csv").is_file()
        assert not (loc["competition"] / "train.parquet").exists()
    finally:
        kern.TREE = old_tree

    # 3. apply_stage_a_fast_patches overlays files, switches w1.py, and pins catalogue only when attached
    v9_local = tmp_path / "v9_local"
    (v9_local / "stage_a_fast/overlay/src/casmi").mkdir(parents=True)
    (v9_local / "stage_a_fast/overlay/src/casmi/submit.py").write_text("# fast submit\n")
    (v9_local / "stage_a_fast/writer/src/casmi/aligned").mkdir(parents=True)
    (v9_local / "stage_a_fast/writer/src/casmi/aligned/serve.py").write_text("# seeded serve\n")
    (v9_local / "stage_a_fast/writer/w1.py").write_text("# 2-gpu w1\n")
    (v9_local / "stage_a_fast/manifest.json").write_text(json.dumps({"inverse_catalogue_sha256": "abc123"}))

    tree_src = tmp_path / "tree_src"
    writer_src = tmp_path / "writer_src"
    writer_dir = tmp_path / "writer_dir"
    (tree_src / "casmi").mkdir(parents=True)
    (tree_src / "casmi/submit.py").write_text("# old submit\n")
    (writer_src / "casmi/aligned").mkdir(parents=True)
    (writer_src / "casmi/aligned/serve.py").write_text("# old serve\n")
    writer_dir.mkdir(parents=True)
    (writer_dir / "w1.py").write_text("# old w1\n")

    w1_header: dict = {"mode": "ranker"}
    w1_script = kern.apply_stage_a_fast_patches(
        v9_local, tree_src, writer_src, w1_header, writer_dir, catalogue_attached=True
    )
    assert w1_script == v9_local / "stage_a_fast/writer/w1.py"
    assert (tree_src / "casmi/submit.py").read_text() == "# fast submit\n"
    assert (writer_src / "casmi/aligned/serve.py").read_text() == "# seeded serve\n"
    assert w1_header["inverse_catalogue_sha256"] == "abc123"

    # Without catalogue attached, pin stays unset
    w1_header2: dict = {"mode": "ranker"}
    kern.apply_stage_a_fast_patches(v9_local, tree_src, writer_src, w1_header2, writer_dir, catalogue_attached=False)
    assert "inverse_catalogue_sha256" not in w1_header2

    # 4. MIRROR script calls single-threaded mirror(Path(source), Path(dest), pin, spans) (no `threads=` arg)
    assert "threads=" not in kern.MIRROR
    assert "mirror(Path(source), Path(dest), pin, spans)" in kern.MIRROR


def test_v9_kernel_metadata_attaches_inverse_catalogue() -> None:
    """`kaggle/v9_release/kernel-metadata.json` attaches `casmi-inverse-catalogue-v1` with zero forbidden tokens."""
    raw = (REPO / "kaggle/v9_release/kernel-metadata.json").read_text()
    assert "nist" not in raw.lower()
    assert "pc_sid" not in raw.lower()
    meta = json.loads(raw)
    assert "marvintmb/casmi-inverse-catalogue-v1" in meta["dataset_sources"]
    assert "marvintmb/casmi-isomers-morgan2" in meta["dataset_sources"]
    assert "marvintmb/casmi-v9-release" in meta["dataset_sources"]


def test_build_kaggle_release_stages_stage_a_fast(tmp_path: Path) -> None:
    """`stage_v9_dataset` stages `stage_a_fast/` files and hashes them in `casmi-release.json`."""
    mod = _load_module("build_kaggle_release_test", REPO / "scripts/v9_release/build_kaggle_release.py")
    bundle = tmp_path / "model_bundle.json"
    bundle.write_text(json.dumps({"version": "v9-test"}))
    su2 = tmp_path / "su2.pt"
    su2.write_bytes(b"fake-ckpt")
    out_dir = tmp_path / "staged"

    mod.stage_v9_dataset(
        repo_root=REPO,
        serve_mode="clean_su234",
        bundle_json=bundle,
        specuni_ckpts=[("v2", su2)],
        out_dir=out_dir,
    )
    rel_manifest = json.loads((out_dir / "casmi-release.json").read_text())["files"]
    assert "stage_a_fast/manifest.json" in rel_manifest
    assert "stage_a_fast/overlay/src/casmi/cache.py" in rel_manifest
    assert "stage_a_fast/overlay/src/casmi/inverse/catalogue.py" in rel_manifest
    assert "stage_a_fast/overlay/src/casmi/molgraph.py" in rel_manifest
    assert "stage_a_fast/overlay/src/casmi/chem.py" in rel_manifest
    assert "stage_a_fast/overlay/src/casmi/submit.py" in rel_manifest
    assert "stage_a_fast/overlay/src/casmi/forward/score.py" in rel_manifest
    assert "stage_a_fast/writer/w1.py" in rel_manifest
