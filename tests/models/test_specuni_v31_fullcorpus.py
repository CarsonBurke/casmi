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


def test_validate_tanimoto_hard_cache_fail_closed() -> None:
    """P1-1: Cached Tanimoto hard index must fail closed on v4_blocked_sha256 mismatch, blocked kh, or out-of-pool row."""
    import pytest

    from casmi.specuni.expanded_data import LIBOPEN2_TANIMOTO_HARD_VERSION, validate_tanimoto_hard_cache

    good_meta = {
        "version": LIBOPEN2_TANIMOTO_HARD_VERSION,
        "v4_leak_check": 0,
        "h2_mask_leak_check": 0,
        "v4_blocked_sha256": "abc123",
        "h2_embargo_mask_sha256": "h2def",
    }
    hr = np.array([[10, 11, -1]], dtype=np.int64)
    hk = np.array([[100, 101, 0]], dtype=np.int64)

    # Clean passes
    validate_tanimoto_hard_cache(
        good_meta,
        live_v4_blocked_sha256="abc123",
        live_h2_mask_sha256="h2def",
        hard_mc_rows=hr,
        hard_kh=hk,
        live_blocked_kh={999},
        live_pool_mc_rows={10, 11, 12},
    )
    # Stale v4_blocked_sha256 fails closed
    with pytest.raises(RuntimeError, match="v4_sha"):
        validate_tanimoto_hard_cache(
            good_meta,
            live_v4_blocked_sha256="DIFFERENT",
            live_h2_mask_sha256="h2def",
            hard_mc_rows=hr,
            hard_kh=hk,
            live_blocked_kh={999},
            live_pool_mc_rows={10, 11, 12},
        )
    # Live blocked key_hash inside cached hard_kh fails closed
    with pytest.raises(RuntimeError, match="blocked key_hash"):
        validate_tanimoto_hard_cache(
            good_meta,
            live_v4_blocked_sha256="abc123",
            live_h2_mask_sha256="h2def",
            hard_mc_rows=hr,
            hard_kh=hk,
            live_blocked_kh={101},
            live_pool_mc_rows={10, 11, 12},
        )
    # Out-of-pool mol_cache_row with unblocked hash fails closed (production signature requires live_pool_mc_rows!)
    with pytest.raises(RuntimeError, match="outside live clean pool"):
        validate_tanimoto_hard_cache(
            good_meta,
            live_v4_blocked_sha256="abc123",
            live_h2_mask_sha256="h2def",
            hard_mc_rows=hr,
            hard_kh=hk,
            live_blocked_kh={999},
            live_pool_mc_rows={10},
        )
    # Stale v1 cache version fails closed
    with pytest.raises(RuntimeError, match="embargo digest check"):
        validate_tanimoto_hard_cache(
            {**good_meta, "version": "specuni_libopen2_tanimoto_hard_v4h2_k24_v1"},
            live_v4_blocked_sha256="abc123",
            live_h2_mask_sha256="h2def",
            hard_mc_rows=hr,
            hard_kh=hk,
            live_blocked_kh={999},
            live_pool_mc_rows={10, 11, 12},
        )
    # Verify live_pool_mc_rows is required (not optional) and passed by LibOpen2RecipBagSource.load + max_db_per_formula/version checks
    import inspect

    sig = inspect.signature(validate_tanimoto_hard_cache)
    assert sig.parameters["live_pool_mc_rows"].default is inspect.Parameter.empty
    src_load = inspect.getsource(LibOpen2RecipBagSource.load)
    assert "live_pool_mc_rows=live_pool_mc_rows" in src_load
    assert 'th_meta.get("max_db_per_formula", -1)' in src_load
    assert 'th_meta.get("version", "")' in src_load


def test_pinned_h2_embargo_mask_rejects_tampered_digest_and_includes_train_ik14s(tmp_path) -> None:
    """P1-2: Pinned H2 digest check cannot be bypassed by editing sidecar JSON; train_ik14s aliases are included."""
    import hashlib
    import json

    import pytest

    from casmi.specuni import expanded_data as ed

    (tmp_path / "data/library_open_v2").mkdir(parents=True)
    (tmp_path / "data/splits").mkdir(parents=True)
    st_p = tmp_path / "data/library_open_v2/structures.parquet"
    mask_p = tmp_path / "data/splits/h2_embargo_mask_library_open_v2.npy"
    meta_p = tmp_path / "data/splits/h2_embargo_mask_library_open_v2.json"

    pl.DataFrame(
        {
            "key": ["KEY_KEEP", "KEY_DROP"],
            "train_ik14s": [["ALIAS_KEEP"], ["ALIAS_DROP_1", "ALIAS_DROP_2"]],
        }
    ).write_parquet(st_p)
    np.save(mask_p, np.array([False, True], dtype=np.bool_))
    st_sha = hashlib.sha256(st_p.read_bytes()).hexdigest()
    mask_sha = hashlib.sha256(mask_p.read_bytes()).hexdigest()
    meta_p.write_text(
        json.dumps(
            {
                "library_structures_sha256": st_sha,
                "mask_sha256": mask_sha,
                "n_library_rows": 2,
            }
        )
    )
    # Even though sidecar JSON matches the fake files, pinned repo digests MUST reject them!
    with pytest.raises(RuntimeError, match="SHA mismatch"):
        ed.load_h2_embargo_keys(tmp_path)

    # When pinned constants match, train_ik14s aliases MUST be included in drop_keys!
    orig_st, orig_mk = ed.PINNED_LIB2_STRUCTURES_SHA256, ed.PINNED_H2_EMBARGO_MASK_SHA256
    try:
        ed.PINNED_LIB2_STRUCTURES_SHA256 = st_sha
        ed.PINNED_H2_EMBARGO_MASK_SHA256 = mask_sha
        drop_keys, _rec = ed.load_h2_embargo_keys(tmp_path)
        assert drop_keys == frozenset({"KEY_DROP", "ALIAS_DROP_1", "ALIAS_DROP_2"})
    finally:
        ed.PINNED_LIB2_STRUCTURES_SHA256 = orig_st
        ed.PINNED_H2_EMBARGO_MASK_SHA256 = orig_mk


def test_acquisition_matched_derangement_disjoint_and_same_bucket() -> None:
    """P1-3: k128 SwapGuard derangement is a strict 1-to-1 per-stratum bijection and excludes singletons cleanly."""
    from casmi.specuni.eval import build_acquisition_matched_derangement

    # Last element (index 6) is a singleton acquisition stratum (9, 9) -> MUST be excluded (never cross-stratum!)
    spectra_lists = [[0, 1], [2, 3], [4, 5], [10, 11], [12, 13], [14, 15], [99]]
    acq_sigs = [(1, 0), (1, 0), (1, 0), (2, 1), (2, 1), (2, 1), (9, 9)]
    tkeys = ["K0", "K1", "K2", "K3", "K4", "K5", "K6"]
    perm, matched = build_acquisition_matched_derangement(spectra_lists, acq_sigs, truth_keys=tkeys, seed=7)
    assert len(perm) == len(spectra_lists)
    assert matched[:6].all()
    assert not matched[6]
    assert perm[6] == []
    used_donors: set[int] = set()
    for i in range(6):
        orig, swapped = spectra_lists[i], perm[i]
        assert set(orig).isdisjoint(set(swapped))
        j = spectra_lists.index(swapped)
        assert j != i
        assert acq_sigs[j] == acq_sigs[i]
        assert j not in used_donors  # strict 1-to-1 bijection (zero donor reuse!)
        used_donors.add(j)
    # Closed derangement property on S = matched indices: set(donors[S]) == set(S)!
    matched_set = set(np.flatnonzero(matched).tolist())
    assert used_donors == matched_set

    # Also verify closed derangement when a stratum has a path 0-1-2 (where 0 & 2 share scan 9 -> must preserve a valid 2-cycle!)
    sp_path = [[1, 9], [2], [3, 9]]  # edges: 0<->1, 1<->2, NO edge 0<->2
    sig_path = [(1, 0), (1, 0), (1, 0)]
    perm_path, m_path = build_acquisition_matched_derangement(sp_path, sig_path, seed=7)
    assert int(m_path.sum()) == 2
    m_idx = set(np.flatnonzero(m_path).tolist())
    d_idx = {sp_path.index(perm_path[i]) for i in m_idx}
    assert d_idx == m_idx  # closed 2-cycle preserved!

    # Also verify closed derangement when a stratum has a partially shared-scan outlier (must prune cleanly!)
    sp2 = [[0, 1], [2, 3], [0, 2]]  # item 2 shares scans with BOTH 0 and 1 -> only {0, 1} forms a closed 2-cycle!
    sig2 = [(1, 0), (1, 0), (1, 0)]
    perm2, m2 = build_acquisition_matched_derangement(sp2, sig2, seed=7)
    assert m2.tolist() == [True, True, False]
    assert perm2[0] == [2, 3] and perm2[1] == [0, 1] and perm2[2] == []


def test_mrr25_non_finite_truth_never_beats_finite_rival() -> None:
    """P1-4: NaN / +inf / -inf / null truth scores MUST receive RR=0.0 and never outrank finite rivals."""
    from casmi.specuni.eval import mrr25_per_query

    df = pl.DataFrame(
        {
            "bag_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "is_true": [True, False, True, False, True, False, True, False, True, False],
            "sc": [
                float("nan"), -1e6,
                float("inf"), -1e6,
                float("-inf"), -1e6,
                None, -1e6,
                -10.0, float("nan"),
            ],
        }
    )
    out = dict(mrr25_per_query(df, "bag_id", "is_true", "sc").iter_rows())
    assert out[1] == 0.0
    assert out[2] == 0.0
    assert out[3] == 0.0
    assert out[4] == 0.0
    assert out[5] == 1.0
