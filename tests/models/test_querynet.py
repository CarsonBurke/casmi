"""Unit tests for QueryNet v1 pure-physics molecular networking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from casmi.isoformer.c1_matcher import C1MatcherConfig, C1NeuralMatcher
from casmi.isoformer.querynet import (
    CHEMICAL_TRANSFORMS,
    TRANSFORM_MASSES,
    TRANSFORM_NAMES,
    QueryNetConfig,
    QueryNetwork,
    _eval_type_b_scan_pairs_kernel,
    _extract_shifted_pair_features_kernel,
    _tanimoto_u64,
    build_query_network,
    propagate_querynet_scores,
)


def _make_fp(bits: list[int]) -> tuple[np.ndarray, int]:
    fp = np.zeros(32, dtype=np.uint64)
    for b in set(bits):
        fp[b // 64] |= np.uint64(1) << np.uint64(b % 64)
    return fp, len(set(bits))


@dataclass
class _DummyAdducts:
    names: list[str]


class _DummyStore:
    """Minimal SpectrumStore-compatible object for fast unit testing."""

    def __init__(
        self,
        spectra: list[tuple[float, str, float, list[tuple[float, float]]]],
    ) -> None:
        adduct_names = sorted({s[1] for s in spectra})
        ad_map = {a: i for i, a in enumerate(adduct_names)}
        self.adducts = _DummyAdducts(names=adduct_names)
        self.precursor_mz = np.array([s[0] for s in spectra], dtype=np.float64)
        self.adduct_id = np.array([ad_map[s[1]] for s in spectra], dtype=np.int16)
        self.ce = np.array([s[2] for s in spectra], dtype=np.float32)

        mzs, ints, offs = [], [], [0]
        for _, _, _, pks in spectra:
            for m, v in sorted(pks):
                mzs.append(m)
                ints.append(v)
            offs.append(len(mzs))
        self.mz = np.array(mzs, dtype=np.float32)
        self.intensity = np.array(ints, dtype=np.float32)
        self.peak_off = np.array(offs, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.precursor_mz)


def test_transform_table_exact_and_non_overlapping() -> None:
    assert len(CHEMICAL_TRANSFORMS) == 12
    assert len(TRANSFORM_NAMES) == 12
    masses = np.sort(TRANSFORM_MASSES)
    # Every transform pair must be separated by > 2 * 0.015 Da = 0.030 Da
    diffs = np.diff(masses)
    assert float(diffs.min()) > 0.031, f"Overlapping transforms: min diff {diffs.min():.5f} Da"
    # Verify canonical CH2 and hexose masses
    ch2_idx = TRANSFORM_NAMES.index("CH2")
    hex_idx = TRANSFORM_NAMES.index("hexose")
    assert abs(TRANSFORM_MASSES[ch2_idx] - 14.01565) < 1e-4
    assert abs(TRANSFORM_MASSES[hex_idx] - 162.05282) < 1e-4


def test_bp_zero_sum_and_k_zero_identity() -> None:
    """Verify exact zero-sum update and exact 0.0 identity when K == 0 (wrong formula or Tan <= 0.50)."""
    # Two queries (bag 10, bag 20) linked by +CH2 Type B edge with weight 1.0
    cands = pl.DataFrame(
        {
            "bag_id": [10, 10, 10, 20, 20],
            "ik14": ["A1", "A2", "A3", "B1", "B2"],
            "formula": ["C9H12O2", "C9H12O2", "C9H10O3", "C10H14O2", "C10H14O2"],
            "score": [-14.0, -13.5, -14.2, -10.0, -15.0],
        }
    )
    # All candidates have disjoint fingerprints (Tan == 0.0 <= 0.50 -> K == 0)
    fps = np.zeros((5, 32), dtype=np.uint64)
    pops = np.zeros(5, dtype=np.int32)
    for i in range(5):
        fps[i], pops[i] = _make_fp(list(range(i * 40, i * 40 + 30)))

    ch2_tid = TRANSFORM_NAMES.index("CH2")
    edges_b = pl.DataFrame(
        {
            "src_idx": [0, 1],
            "dst_idx": [1, 0],
            "src_bag": [10, 20],
            "dst_bag": [20, 10],
            "transform_id": [ch2_tid, ch2_tid],
            "transform": ["CH2", "CH2"],
            "sign": np.array([1, -1], dtype=np.int8),
            "weight": np.array([1.0, 1.0], dtype=np.float32),
            "p_c1_shift": np.array([1.0, 1.0], dtype=np.float32),
            "mod_cos": np.array([0.9, 0.9], dtype=np.float32),
            "max_n_matched": np.array([10, 10], dtype=np.int32),
            "max_n_high_mz": np.array([5, 5], dtype=np.int32),
            "max_n_shifted": np.array([4, 4], dtype=np.int32),
        }
    )
    net = QueryNetwork(
        bag_ids=np.array([10, 20], dtype=np.int64),
        edges_a=pl.DataFrame(schema={"src_idx": pl.Int64, "dst_idx": pl.Int64, "weight": pl.Float32}),
        edges_b=edges_b,
    )

    new_s, diag = propagate_querynet_scores(cands, net, score_col="score", fp_u64=fps, fp_pop=pops)
    np.testing.assert_allclose(new_s, cands["score"].to_numpy(), atol=1e-12)
    assert diag["n_queries_modified"] == 0

    # Now make A1 (C9H12O2) and B1 (C10H14O2) share 85% Tanimoto -> K > 0!
    # Also make A3 (wrong formula C9H10O3) share 95% Tanimoto with B1 -> MUST still get K == 0!
    fps[0], pops[0] = _make_fp(list(range(0, 100)))
    fps[3], pops[3] = _make_fp(list(range(0, 92)) + list(range(200, 208)))  # Tan = 92/108 = 0.852
    fps[2], pops[2] = _make_fp(list(range(0, 96)) + list(range(200, 204)))  # High Tan but WRONG formula!
    assert _tanimoto_u64(fps[0], int(pops[0]), fps[3], int(pops[3])) > 0.80

    new_s2, diag2 = propagate_querynet_scores(cands, net, score_col="score", fp_u64=fps, fp_pop=pops)
    delta2 = new_s2 - cands["score"].to_numpy()
    # Strict zero-sum per query
    assert abs(float(delta2[:3].sum())) < 1e-11
    assert abs(float(delta2[3:].sum())) < 1e-11
    # A1 (true transform match) is strictly boosted above A2 and A3 (wrong formula)
    assert delta2[0] > 0.0
    assert delta2[0] > delta2[1]
    assert abs(delta2[1] - delta2[2]) < 1e-12  # A3 got identical K==0 treatment as A2
    assert diag2["n_queries_modified_type_b"] == 2


def test_type_a_replicate_pooling_offset_invariant_and_zero_sum() -> None:
    """Type A pools shared ik14 without penalizing negative score offsets, and is 0.0 on disjoint keys."""
    cands = pl.DataFrame(
        {
            "bag_id": [1, 1, 1, 2, 2, 2],
            "ik14": ["K_TRUE", "K_DEC1", "K_ONLY1", "K_TRUE", "K_DEC1", "K_ONLY2"],
            "formula": ["C10H12O2"] * 6,
            # Note large negative mean (-14.0); bag 2 strongly prefers K_TRUE
            "score": [-14.2, -14.0, -14.1, -10.0, -16.0, -16.0],
        }
    )
    fps = np.zeros((6, 32), dtype=np.uint64)
    pops = np.zeros(6, dtype=np.int32)
    edges_a = pl.DataFrame(
        {
            "src_idx": [0, 1],
            "dst_idx": [1, 0],
            "src_bag": [1, 2],
            "dst_bag": [2, 1],
            "weight": np.array([0.95, 0.95], dtype=np.float32),
            "p_c1": np.array([0.95, 0.95], dtype=np.float32),
            "max_n_matched": np.array([12, 12], dtype=np.int32),
        }
    )
    net = QueryNetwork(
        bag_ids=np.array([1, 2], dtype=np.int64),
        edges_a=edges_a,
        edges_b=pl.DataFrame(schema={"src_idx": pl.Int64, "dst_idx": pl.Int64, "weight": pl.Float32}),
    )
    new_s, diag = propagate_querynet_scores(cands, net, score_col="score", fp_u64=fps, fp_pop=pops)
    delta = new_s - cands["score"].to_numpy()
    assert abs(float(delta[:3].sum())) < 1e-11
    assert abs(float(delta[3:].sum())) < 1e-11
    # Bag 1 should now rank K_TRUE #1 (boosted above K_DEC1 and K_ONLY1)
    assert new_s[0] > new_s[1] and new_s[0] > new_s[2]
    assert diag["n_queries_modified_type_a"] == 2

    # Disjoint keys -> exact 0.0 change
    cands_disj = cands.with_columns(pl.Series("ik14", ["X1", "X2", "X3", "Y1", "Y2", "Y3"]))
    new_sd, diag_d = propagate_querynet_scores(cands_disj, net, score_col="score", fp_u64=fps, fp_pop=pops)
    np.testing.assert_allclose(new_sd, cands_disj["score"].to_numpy(), atol=1e-12)
    assert diag_d["n_queries_modified"] == 0


def test_type_b_physics_gates_high_mz_and_shifted() -> None:
    """Verify Type B gate accepts true homologue and rejects low-m/z-only and unshifted decoys."""
    ch2 = float(TRANSFORM_MASSES[TRANSFORM_NAMES.index("CH2")])
    # Scan 0: base molecule pmz=300.100
    base_peaks = [
        (85.05, 0.4),
        (105.07, 0.5),
        (135.08, 0.9),
        (163.10, 1.0),
        (191.12, 0.8),
        (225.14, 0.7),
        (255.15, 0.6),
    ]
    # Scan 1: true +CH2 homologue pmz=300.100 + CH2 (4 direct conserved + 3 shifted high-m/z)
    hom_peaks = [
        (85.05, 0.4),
        (105.07, 0.5),
        (135.08, 0.9),
        (163.10, 1.0),
        (191.12 + ch2, 0.8),
        (225.14 + ch2, 0.7),
        (255.15 + ch2, 0.6),
    ]
    # Scan 2: decoy with ONLY direct peaks (0 shifted peaks!)
    unshifted_peaks = list(base_peaks)
    # Scan 3: decoy with ONLY low-m/z peaks (< 120 Da, fails high-m/z >= 3 gate)
    low_mz_base = [(55.0 + 8.0 * k, 0.8) for k in range(7)]
    low_mz_shift = [(55.0 + 8.0 * k + (ch2 if k >= 4 else 0.0), 0.8) for k in range(7)]

    store = _DummyStore(
        [
            (300.100, "[M+H]+", 20.0, base_peaks),
            (300.100 + ch2, "[M+H]+", 20.0, hom_peaks),
            (300.100 + ch2, "[M+H]+", 20.0, unshifted_peaks),
            (300.100, "[M+H]+", 20.0, low_mz_base),
            (300.100 + ch2, "[M+H]+", 20.0, low_mz_shift),
        ]
    )

    sa = np.array([0, 0, 3], dtype=np.int64)
    sb = np.array([1, 2, 4], dtype=np.int64)
    cos, nm, nhigh, nshift = _eval_type_b_scan_pairs_kernel(
        sa, sb, store.mz, store.intensity, store.peak_off, store.precursor_mz,
        64, 0.002, 0.015, 15.0, 0.010, 120.0,
    )
    # Pair (0, 1): true homologue passes all 4 gates
    assert cos[0] >= 0.95 and nm[0] >= 6 and nhigh[0] >= 3 and nshift[0] >= 2
    # Pair (0, 2): unshifted decoy has 0 shifted peaks -> fails nshift >= 2
    assert nshift[1] == 0
    # Pair (3, 4): low-m/z decoy has 0 high-m/z peaks -> fails nhigh >= 3
    assert nhigh[2] < 3

    # Verify shifted feature extraction produces finite features with high direct cosine after shifting
    car = np.array([1.007276], dtype=np.float64)
    pol = np.array([1], dtype=np.int8)
    pf, pm, pc, nm_f = _extract_shifted_pair_features_kernel(
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int64),
        store.mz, store.intensity, store.peak_off, store.precursor_mz,
        store.ce, store.adduct_id, car, pol,
    )
    assert np.isfinite(pf).all() and np.isfinite(pc).all()
    assert int(nm_f[0]) == 7
    assert float(pc[0, 2]) > 0.95  # shifted spectrum aligns nearly perfectly


def test_swapguard_zero_fp_end_to_end() -> None:
    """Permuting spectra across queries yields 0 modified queries under QueryNet v1."""
    ch2 = float(TRANSFORM_MASSES[TRANSFORM_NAMES.index("CH2")])
    base_peaks = [(85.05, 0.4), (105.07, 0.5), (135.08, 0.9), (163.10, 1.0), (191.12, 0.8), (225.14, 0.7), (255.15, 0.6)]
    hom_peaks = [(85.05, 0.4), (105.07, 0.5), (135.08, 0.9), (163.10, 1.0), (191.12 + ch2, 0.8), (225.14 + ch2, 0.7), (255.15 + ch2, 0.6)]
    # 4 queries: spectra 0 & 1 are a +CH2 pair, spectra 2 & 3 are unrelated higher masses
    store = _DummyStore(
        [
            (300.100, "[M+H]+", 20.0, base_peaks),
            (300.100 + ch2, "[M+H]+", 20.0, hom_peaks),
            (510.200, "[M+H]+", 20.0, [(140.1, 1.0), (210.2, 0.8), (310.3, 0.7), (410.4, 0.6)]),
            (615.300, "[M+H]+", 20.0, [(155.1, 1.0), (265.2, 0.8), (375.3, 0.7), (485.4, 0.6)]),
        ]
    )
    # Use a deterministic C1NeuralMatcher with high bias so edges pass easily if gates pass
    torch.manual_seed(0)
    model = C1NeuralMatcher(C1MatcherConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, dropout=0.0))
    with torch.no_grad():
        model.cal_bias.fill_(5.0)
    model.eval()

    # Permute spectra: bag 0 gets scan 2, bag 1 gets scan 3, bag 2 gets scan 0, bag 3 gets scan 1
    # Now bags 2 and 3 have a +CH2 spectral edge, while their candidates have formulas for 510 Da and 615 Da (Δ != CH2)!
    net = build_query_network(
        bag_ids=np.array([0, 1, 2, 3], dtype=np.int64),
        bag_spectra=[np.array([2]), np.array([3]), np.array([0]), np.array([1])],
        store=store,
        model=model,
        device=torch.device("cpu"),
        cfg=QueryNetConfig(type_b_c1_floor=0.0, type_b_c1_scale=1.0),
    )
    assert net.edges_b.height == 2  # directed (2->3) and (3->2)

    cands = pl.DataFrame(
        {
            "bag_id": [0, 0, 1, 1, 2, 2, 3, 3],
            "ik14": ["K0A", "K0B", "K1A", "K1B", "K2A", "K2B", "K3A", "K3B"],
            "formula": ["C18H22O4", "C18H22O4", "C19H24O4", "C19H24O4", "C30H38O7", "C30H38O7", "C36H46O9", "C36H46O9"],
            "score": [-10.0, -12.0, -10.0, -12.0, -10.0, -12.0, -10.0, -12.0],
        }
    )
    # Even with identical fingerprints across all candidates, formula mismatch K == 0 gives 0 FP!
    fps = np.zeros((8, 32), dtype=np.uint64)
    pops = np.zeros(8, dtype=np.int32)
    for i in range(8):
        fps[i], pops[i] = _make_fp(list(range(0, 100)))

    new_s, diag = propagate_querynet_scores(cands, net, score_col="score", fp_u64=fps, fp_pop=pops)
    np.testing.assert_allclose(new_s, cands["score"].to_numpy(), atol=1e-12)
    assert diag["n_queries_modified"] == 0
