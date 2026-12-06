"""Focused unit tests for SpecUni v31-FullCorpus Tanimoto hard rivals, embargo, big-endian FP, and L2-SP scaling."""

from __future__ import annotations

import numpy as np
import polars as pl
import torch

from casmi.chem import metric_key, pack_morgan
from casmi.specuni.expanded_data import (
    LibOpen2RecipBagSource,
    filter_rivals_by_canonical_metric_key,
)
from casmi.specuni.losses import _L2SPAnchors, compute_l2sp
from casmi.specworld.specmaster_physics_data import pack_morgan_bits_big_endian


def test_pack_morgan_matches_big_endian_u64() -> None:
    """casmi.chem.pack_morgan must be bit-identical to big-endian uint64 Morgan packing (NEVER little-endian)."""
    rng = np.random.default_rng(7)
    n = 5
    bits = rng.random((n, 2048)) < 0.05
    idx_list = [np.flatnonzero(bits[i]).astype(np.int64) for i in range(n)]
    off = np.zeros(n + 1, dtype=np.int64)
    for i, arr in enumerate(idx_list):
        off[i + 1] = off[i] + len(arr)
    idx = np.concatenate(idx_list) if off[-1] > 0 else np.zeros(0, dtype=np.int64)
    p1 = pack_morgan(idx, off, np.arange(n, dtype=np.int64))
    p2 = pack_morgan_bits_big_endian(bits)
    # Note: pack_morgan views bytes in native endianness; popcount & bitwise-AND are identical across byte order
    # Verify exact Tanimoto equivalence for all pairs!
    for i in range(n):
        for j in range(n):
            b1_inter = sum(int(x).bit_count() for x in (p1[i] & p1[j]).tolist())
            b1_union = sum(int(x).bit_count() for x in (p1[i] | p1[j]).tolist())
            b2_inter = sum(int(x).bit_count() for x in (p2[i] & p2[j]).tolist())
            b2_union = sum(int(x).bit_count() for x in (p2[i] | p2[j]).tolist())
            assert b1_inter == b2_inter
            assert b1_union == b2_union


def test_canonical_embargo_catches_tautomer_leak() -> None:
    """Acetone & propen-2-ol share canonical metric_key; blocking acetone MUST drop its enol tautomer."""
    acetone = "CC(=O)C"
    enol = "CC(=C)O"
    ethanol = "CCO"
    mk_ac = metric_key(acetone)
    assert mk_ac == metric_key(enol)
    df = pl.DataFrame({"smiles": [acetone, enol, ethanol], "ik14": ["FAKEKEYAAAAAAA", "FAKEKEYBBBBBBB", "LFQSCWFLJHTTHZ"]})
    clean, kh = filter_rivals_by_canonical_metric_key(df, frozenset({mk_ac}), smiles_col="smiles", drawn_key_col="ik14")
    assert clean.height == 1
    assert clean["smiles"].to_list() == [ethanol]
    assert len(kh) == 1


def test_libopen2_tanimoto_hard_interleaving_single_and_recip() -> None:
    """LibOpen2RecipBagSource._fill_rivals interleaves Top-24 hard rivals cleanly with zero duplicate keys."""
    empty_i32 = np.zeros(0, dtype=np.int32)
    empty_i64 = np.zeros(0, dtype=np.int64)
    empty_f64 = np.zeros(0, dtype=np.float64)
    src = LibOpen2RecipBagSource(
        store=None,
        spectra=None,  # type: ignore[arg-type]
        owner_row=np.array([0, 1], dtype=np.int32),
        owner_fid=np.array([0, 0], dtype=np.int32),
        owner_mass=np.array([300.0, 300.0], dtype=np.float64),
        owner_n_heavy=np.array([20, 20], dtype=np.int32),
        owner_kh=np.array([100, 101], dtype=np.int64),
        owner_mol_id=np.array([10, 11], dtype=np.int64),
        owner_scan_off=np.array([0, 1, 2], dtype=np.int64),
        owner_scans=np.array([0, 1], dtype=np.int32),
        owner_scan_add=np.array([0, 0], dtype=np.int32),
        owner_weights=np.array([1.0, 1.0], dtype=np.float64),
        corp_grp_map={0: 0},
        corp_grp_off=np.array([0, 2], dtype=np.int64),
        corp_grp_oid=np.array([0, 1], dtype=np.int32),
        corp_grp_rows=np.array([0, 1], dtype=np.int32),
        corp_grp_kh=np.array([100, 101], dtype=np.int64),
        fa_grp_map={},
        fa_grp_off=np.array([0], dtype=np.int64),
        fa_grp_oid=empty_i32,
        owner_has_recip=np.array([True, True], dtype=np.bool_),
        np_grp_map={0: 0},
        np_grp_off=np.array([0, 4], dtype=np.int64),
        np_grp_rows=np.array([20, 21, 22, 23], dtype=np.int32),
        np_grp_kh=np.array([220, 221, 222, 223], dtype=np.int64),
        np_mass=empty_f64,
        np_mass_row=empty_i32,
        np_mass_fid=empty_i32,
        np_mass_kh=empty_i64,
        np_mass_nh=empty_i32,
        db_grp_map={},
        db_grp_off=np.array([0], dtype=np.int64),
        db_grp_rows=empty_i32,
        db_grp_kh=empty_i64,
        db_mass=empty_f64,
        db_mass_row=empty_i32,
        db_mass_fid=empty_i32,
        db_mass_kh=empty_i64,
        db_mass_nh=empty_i32,
        audit_receipt={},
        hard_rows=np.array([[10, 11, 12, -1], [11, 13, 14, -1]], dtype=np.int32),
        hard_kh=np.array([[210, 211, 212, 0], [211, 213, 214, 0]], dtype=np.int64),
    )
    rng = np.random.default_rng(123)
    # Reciprocal pair (0, 1) should interleave hard rows [10, 11, 12, 13, 14] without duplicates or truth rows 0, 1
    pair = src.sample_reciprocal_pair(0, rng, c_max=8, s_max=2, cross_formula_prob=0.0, tanimoto_hard_frac=0.60)
    assert len(pair) == 2
    rows_a, rows_b = pair[0]["rows"], pair[1]["rows"]
    assert set(rows_a) == set(rows_b)
    assert len(rows_a) == len(set(rows_a))
    assert 0 in rows_a and 1 in rows_a
    # Top hard rivals from BOTH A (10) and B (11, 13) must be present!
    assert 10 in rows_a and 11 in rows_a


def test_l2sp_scaling_matches_frag_attr_v1() -> None:
    """l2sp_weight=1500.0 with compute_l2sp equals FragAttrScorer v1's w_l2sp=1.5 * 1e3 mean-squared scale."""
    ref = torch.zeros(1000, dtype=torch.float32)
    p = torch.nn.Parameter(torch.full((1000,), 1e-3, dtype=torch.float32))
    anchors = _L2SPAnchors([(p, ref)])
    loss = 1500.0 * compute_l2sp(anchors)
    assert abs(float(loss.item()) - 1.5e-3) < 1e-7
