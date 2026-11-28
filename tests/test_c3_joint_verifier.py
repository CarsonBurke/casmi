"""Unit tests for the Joint `{Novel C3 U DB Top-5}` Comparative Verifier."""

from __future__ import annotations

import numpy as np
import polars as pl
import torch

from casmi.aligned.c3_joint_verifier import (
    _matched_15ppm_torch,
    compute_joint_verifier_features,
    differential_absent_disproof,
    extend_sidecar_for_candidates,
    pack_joint_molecules,
)
from casmi.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES
from casmi.isoformer.library_data import LibrarySidecar


def test_differential_absent_disproof_cancels_common_mode() -> None:
    """Common-mode unmatched ions shared by rivals cancel to 0; candidate-unique absent ions survive."""
    # Query 1, scan 10, formula C10H12O2:
    # - Cand 0 (DB1): predicts common-mode unmatched 150.05 (p=0.30) AND unique absent 180.10 (p=0.20)
    # - Cand 1 (Novel Truth): predicts ONLY common-mode 150.05 (p=0.30) -> avoids 180.10!
    # - Cand 2 (Novel Decoy): predicts common-mode 150.05 (p=0.30) AND unique absent 195.12 (p=0.25)
    recs = [
        (0, 1, 10, "C10H12O2", True, True, np.array([150.05, 180.10]), np.array([0.30, 0.20])),
        (1, 1, 10, "C10H12O2", False, False, np.array([150.0501]), np.array([0.30])),  # within 15 ppm of 150.05
        (2, 1, 10, "C10H12O2", False, False, np.array([150.05, 195.12]), np.array([0.30, 0.25])),
    ]
    out = differential_absent_disproof(3, recs, ppm=15e-6)
    # Cand 1 has ZERO unique absent mass and avoids all 0.20 of DB1's unique absent peak!
    assert np.isclose(out["diff_unm_sum"][1], 0.0, atol=1e-9)
    assert np.isclose(out["diff_unm_vs_db"][1], 0.0, atol=1e-9)
    assert np.isclose(out["db1_avoided_unm"][1], 0.20, atol=1e-9)
    # Cand 2 is penalized for its unique 195.12 cleavage (0.25), while common-mode 150.05 cancels!
    assert np.isclose(out["diff_unm_sum"][2], 0.25, atol=1e-9)
    assert np.isclose(out["diff_unm_max"][2], 0.25, atol=1e-9)
    assert np.isclose(out["diff_unm_vs_db"][2], 0.25, atol=1e-9)
    # Cand 0 (DB1) has 0.20 unique absent mass vs rivals
    assert np.isclose(out["diff_unm_sum"][0], 0.20, atol=1e-9)


def test_matched_15ppm_torch_exact_boundaries() -> None:
    """Verify 15 ppm boundary matching on multi-scan ragged centroids."""
    raw_off = torch.tensor([0, 2, 2, 3], dtype=torch.int32)  # scan 0: 2 peaks, scan 1: empty, scan 2: 1 peak
    raw_obs = torch.tensor([100.0, 200.0, 150.0], dtype=torch.float64)
    ion_mz = torch.tensor(
        [
            [100.0010, 100.0020],  # 10 ppm (matched) vs 20 ppm (missed)
            [150.0, 200.0],        # empty scan 1 -> both missed
            [150.0020, 100.0],     # 13.3 ppm (matched) vs not in scan 2 (missed)
        ],
        dtype=torch.float64,
    )
    ion_valid = torch.ones_like(ion_mz, dtype=torch.bool)
    row_spec = torch.tensor([0, 1, 2], dtype=torch.long)
    inst_scan = torch.tensor([0, 1, 2], dtype=torch.long)
    miss = _matched_15ppm_torch(ion_mz, ion_valid, row_spec, inst_scan, raw_off, raw_obs, ppm=15e-6)
    expected = torch.tensor([[False, True], [True, True], [False, True]])
    assert torch.equal(miss, expected)


def test_extend_sidecar_for_candidates_parity() -> None:
    """Verify Morgan Tanimoto, formula delta, and exact_eligible gating in sidecar extension."""

    class _DummyRefStore:
        mol_id = np.array([10, 20], dtype=np.int64)

    base = LibrarySidecar(
        bag_ids=np.array([7], dtype=np.int64),
        donor=np.zeros((1, 5, DONOR_FEATURES), dtype=np.float32),
        candidate_keys=np.zeros((0, 2), dtype=np.int64),
        pair=np.zeros((0, 5, PAIR_FEATURES), dtype=np.float32),
        same_key=np.zeros((0, 5), dtype=bool),
        scan_keys=np.zeros((0, 2), dtype=np.int64),
        scan_sizes=np.zeros((0,), dtype=np.int32),
        peak_keys=np.zeros((0, 3), dtype=np.int64),
        peak=np.zeros((0, 2, PEAK_FEATURES), dtype=np.float16),
        peak_valid=np.zeros((0, 2), dtype=bool),
        direct=np.zeros((0, 2), dtype=bool),
        donor_present=np.array([[True, True, False, False, False]], dtype=bool),
        flash_entropy=np.array([[0.9, 0.5, 0.0, 0.0, 0.0]], dtype=np.float32),
        same_metric_key=np.zeros((0, 5), dtype=bool),
    )
    donors = pl.DataFrame({
        "bag_id": [7, 7],
        "lib_row": [0, 1],
        "key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
        "formula": ["C2H6O", "C3H8O"],
        "rank": [0, 1],
        "exact_eligible": [True, False],
    })
    refs = pl.DataFrame({
        "mol_id": [10, 20],
        "smiles": ["CCO", "CCCO"],
        "metric_key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
    })
    cands = pl.DataFrame({
        "bag_id": [7, 7],
        "row": [1, 0],  # intentionally unsorted to check lexicographic sort!
        "smiles": ["CCCO", "CCO"],
        "formula": ["C3H8O", "C2H6O"],
        "key": ["BBBBBBBBBBBBBB", "AAAAAAAAAAAAAA"],
    })
    ext = extend_sidecar_for_candidates(base, donors, refs, cands, workers=1)
    assert np.array_equal(ext.candidate_keys, np.array([[7, 0], [7, 1]], dtype=np.int64))
    # Row 0 (CCO) matches donor 0 (CCO) with Tanimoto 1.0, formula diff 0, exact_eligible=True
    assert np.isclose(ext.pair[0, 0, 0], 1.0, atol=1e-6)
    assert np.all(ext.pair[0, 0, 1:] == 0.0)
    assert bool(ext.same_key[0, 0]) is True
    assert bool(ext.same_metric_key[0, 0]) is True  # type: ignore[index]
    # Row 1 (CCCO) matches donor 1 (CCCO) literally, but exact_eligible=False -> same_key=False, same_metric_key=True!
    assert np.isclose(ext.pair[1, 1, 0], 1.0, atol=1e-6)
    assert bool(ext.same_key[1, 1]) is False
    assert bool(ext.same_metric_key[1, 1]) is True  # type: ignore[index]
    # Base sidecar untouched
    assert ext.donor is base.donor and len(base.candidate_keys) == 0


def test_compute_joint_verifier_features_conservation() -> None:
    """Verify DB-anchored margins and joint `{Novel U DB5}` softmax probability conservation."""
    joint = pl.DataFrame({
        "qid": [1, 1, 1, 1],
        "key": ["DB1", "DB2", "NOV1", "NOV2"],
        "kind": ["db", "db", "novel", "novel"],
        "db_rank": [1, 2, 0, 0],
        "formula": ["C10H12O2", "C10H12O2", "C10H12O2", "C10H10O2"],
        "tc_rag_score": [1.0, 0.5, 2.5, 0.0],
        "tc_score": [0.8, 0.4, 2.0, -0.5],
        "fwd_ll": [-2.0, -2.5, -1.5, -3.0],
        "unmatched_sum": [0.40, 0.50, 0.15, 0.45],
        "diff_unm_sum": [0.25, 0.30, 0.05, 0.35],
        "diff_unm_vs_db": [0.0, 0.0, 0.05, 0.30],
        "db1_avoided_unm": [0.0, 0.0, 0.20, 0.10],
    })
    nov = compute_joint_verifier_features(joint).sort("key")
    assert nov.height == 2
    n1 = nov.filter(pl.col("key") == "NOV1").row(0, named=True)
    assert np.isclose(n1["tc_rag_gap_db1"], 1.5)
    assert np.isclose(n1["tc_rag_gap_dbmax"], 1.5)
    assert np.isclose(n1["unm_gap_db1"], 0.25)
    assert np.isclose(n1["diff_unm_net"], 0.15)
    assert n1["same_formula_db1"] == 1.0
    # Softmax probabilities across {NOV1, NOV2} sum to novel_mass_tc_rag_joint_p
    assert np.isclose(nov["tc_rag_joint_p"].sum(), n1["novel_mass_tc_rag_joint_p"], atol=1e-6)
    assert 0.0 < n1["novel_mass_tc_rag_joint_p"] < 1.0


def test_pack_joint_molecules_roundtrip(tmp_path) -> None:
    """Verify `pack_joint_molecules` writes a valid `packed/` + `fp_sidecar/` readable by `PackedEvalMols`."""
    from casmi.treecross.eval import PackedEvalMols

    packed_dir, fp_dir, s2r = pack_joint_molecules(["CCO", "c1ccccc1", "CCO"], tmp_path / "pack", workers=1)
    assert len(s2r) == 2
    mols = PackedEvalMols(packed_dir, fp_dir)
    out = mols.gather_molecules(np.array([0, 1], dtype=np.int64), a_max=32, max_cuts=2)
    assert out["n_mols"] == 2
    assert len(out["fp_idx"]) > 0


def test_frag_tree_pair_bias_avoids_hardcoded_bf16() -> None:
    """Guard against SM75 T4 crash: `FragTreePairBias` must not hardcode `torch.bfloat16`."""
    import inspect

    from casmi.treecross.model import FragTreePairBias

    src = inspect.getsource(FragTreePairBias.forward)
    assert "bfloat16" not in src
    mod = FragTreePairBias(n_heads=4)
    mask = torch.randint(0, 2, (2, 8, 16), dtype=torch.bool)
    n_atoms = torch.tensor([12, 16])
    out = mod(mask, n_atoms)
    assert out.shape == (2, 4, 8, 8) and torch.isfinite(out).all()

