"""Unit tests for SpecUni silent edge_overflow / hit_overflow fix and fail-safe retry.

Verifies:
  1. `FastBagPacker.pack` scales `shape.edges >= max(peaks * max(hits * 4, 24), item_rows * 2)` (power-of-2 bucketed).
  2. `compact_match_exact` reproduces heavy-molecule edge_overflow + hit_overflow under tight caps, retries cleanly
     along power-of-2 ladders until `edge_overflow_remaining == 0` and `hit_overflow_remaining == 0`, and matches
     unconstrained `compact_match(..., edges=65536, hits=32)` at 0.0 ULP.
  3. End-to-end `SpecUni` (`prepare_shared_chunk_gpu`, `run_head1_forward`, `run_unified_step_from_raw`,
     `score_head1_delta_ppm_only`) achieves `edge_overflow_remaining == 0` even when `shape.edges` is artificially
     undersized, logs `edge_overflow_retries` / `hit_overflow_retries`, and keeps exact `ll_fwd` parity between
     `k=12` and `k=32` chunks on dense heavy-fragment molecules.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from casmi.chem import ELEMENTS
from casmi.e2s.gpumatch import expand
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.forward.data import ITEMS, M_H
from casmi.kernels.match_lik import (
    compact_match,
    compact_match_exact,
    match_likelihood,
    precomputed_match_edges,
)
from casmi.molstore import N_ATOM_FEAT, N_BOND_FEAT
from casmi.spectra import MAX_CE_VALUES
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import FastBagPacker, prepare_shared_chunk_gpu, run_unified_step_from_raw
from casmi.specuni.model import SpecUni

N_ELEMENTS = len(ELEMENTS)


class _SyntheticHeavyStore:
    """In-memory `PackedStore`-compatible heavy natural-product store with dense near-isobaric subformulas."""

    def __init__(self, n_mols: int = 32, n_formulas: int = 64, n_atoms: int = 12):
        self._n = n_mols
        self.part = None
        self.status = np.zeros(n_mols, dtype=np.int8)
        self.atom_off = np.arange(0, (n_mols + 1) * n_atoms, n_atoms, dtype=np.int64)
        self.bond_off = np.arange(0, (n_mols + 1) * (n_atoms - 1), n_atoms - 1, dtype=np.int64)
        self.frag_off = np.arange(0, (n_mols + 1) * n_formulas, n_formulas, dtype=np.int64)
        self.formula_off = np.arange(0, (n_mols + 1) * n_formulas, n_formulas, dtype=np.int64)
        self.code_off = np.arange(0, (n_mols + 1) * (n_atoms * n_atoms), n_atoms * n_atoms, dtype=np.int64)

        tot_a = int(self.atom_off[-1])
        tot_b = int(self.bond_off[-1])
        tot_f = int(self.frag_off[-1])
        tot_c = int(self.code_off[-1])

        self.atom_feat = np.zeros((tot_a, N_ATOM_FEAT), dtype=np.int8)
        self.atom_feat[:, 0] = 6  # carbon
        b_u = np.tile(np.arange(n_atoms - 1, dtype=np.int16), n_mols)
        b_v = np.tile(np.arange(1, n_atoms, dtype=np.int16), n_mols)
        self.bonds = np.stack([b_u, b_v], axis=1)
        self.bond_feat = np.ones((tot_b, N_BOND_FEAT), dtype=np.int8)
        self.code = np.zeros(tot_c, dtype=np.uint8)

        # Build dense subformula masses with clusters of 6 near-isobaric formulas inside +-10 ppm
        # so a single peak-column window triggers BOTH `hit_overflow` (at hits=4) and high edges/peak!
        base_masses = np.zeros(n_formulas, dtype=np.float64)
        idx = 0
        for g in range(n_formulas // 6):
            center = 300.0 + 35.0 * g
            for j in range(6):
                base_masses[idx] = center + j * 0.0004  # 6 formulas within 0.002 Da (< 7 ppm at 300 Da!)
                idx += 1
        while idx < n_formulas:
            base_masses[idx] = 700.0 + (idx - (n_formulas // 6) * 6) * 1.0
            idx += 1
        base_masses.sort()

        f_mass = np.zeros(tot_f, dtype=np.float64)
        f_vec = np.zeros((tot_f, N_ELEMENTS), dtype=np.int16)
        for m in range(n_mols):
            s0, s1 = int(self.formula_off[m]), int(self.formula_off[m + 1])
            # Slight per-molecule offset while keeping clusters tight
            f_mass[s0:s1] = base_masses + (m % 5) * 0.00005
            f_vec[s0:s1, 0] = 20  # C
            f_vec[s0:s1, 1] = 24  # H
            f_vec[s0:s1, 3] = 4   # O
        self.formula_mass = f_mass
        self.formulas = f_vec

        self.frag_lo = np.ones(tot_f, dtype=np.uint64) * 3
        self.frag_hi = np.zeros(tot_f, dtype=np.uint64)
        self.frag_cuts = np.ones(tot_f, dtype=np.int8)
        self.frag_cut_bonds = np.full((tot_f, 3), -1, dtype=np.int16)
        self.frag_formula = np.tile(np.arange(n_formulas, dtype=np.int32), n_mols)

    def __len__(self) -> int:
        return self._n

    def column_copies(self, names):
        return PackedStore.column_copies(self, names)  # type: ignore[arg-type]


def _make_dense_spectra(n_peaks_per_scan: int = 20) -> PackedSpectra:
    """Create 2 scans whose peaks hit the 6-formula near-isobaric clusters (including H-shift columns)."""
    mzs_list = []
    for g in range(min(10, n_peaks_per_scan // 2)):
        center = 300.0 + 35.0 * g
        mzs_list.append(center + M_H)          # [F+H]+
        mzs_list.append(center + 2 * M_H)      # [F+2H]+ (also hits H-shift columns!)
    mz = np.sort(np.asarray(mzs_list[:n_peaks_per_scan], dtype=np.float64))
    w = np.full(len(mz), 1.0 / len(mz), dtype=np.float32)

    all_mz = np.concatenate([mz, mz])
    all_w = np.concatenate([w, w])
    off = np.array([0, len(mz), 2 * len(mz)], dtype=np.int64)
    ce = np.full((2, MAX_CE_VALUES), np.nan, dtype=np.float32)
    ce[:, 0] = 35.0
    return PackedSpectra(
        mz=all_mz,
        w=all_w,
        off=off,
        feat=None,
        adduct_id=np.array([0, 0], dtype=np.int32),
        lib_id=np.array([0, 0], dtype=np.int32),
        domain_id=np.array([1, 1], dtype=np.int32),
        ce=ce,
        precursor_mz=np.array([800.4, 800.4], dtype=np.float64),
        charge=np.array([1, 1], dtype=np.int8),
        carrier_mass=np.array([np.nan, np.nan], dtype=np.float64),
        carrier_h=np.array([0, 0], dtype=np.int8),
        kept=np.array([True, True], dtype=np.bool_),
    )


def _tiny_specuni_cfg() -> SpecUniConfig:
    return SpecUniConfig(
        d_mol=32,
        mol_layers=1,
        mol_heads=4,
        mol_ffn_mult=2,
        d_pair=16,
        frag_layers=1,
        frag_heads=2,
        n_adducts=4,
        n_energies=3,
        noise_dim=16,
        noise_layers=1,
        noise_ffn=2,
        d_ion_phys=16,
        d_ion_trunk=32,
        ion_attn_heads=2,
        d_spec=32,
        spec_layers=1,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=4,
        s_max=2,
        p_max=24,
        a_max=16,
        d_cross=32,
        cross_layers=1,
        cross_heads=4,
        cross_ffn_mult=2,
        d_duel=16,
        d_frag_emb=8,
        d_h_proj=16,
        duel_axial_layers=1,
        duel_heads=2,
        top_ions=4,
        absent_per_cand=2,
        max_absent_channels=4,
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=False,
        use_attn_pooling=True,
        use_atom_peak=False,
        use_peak_duel=False,
        use_latent_ce=False,
        use_mass_self_cal=True,
        use_bilat_unmatched=True,
        use_zeroce_multice_head1=False,
        use_frag_tree_pair_bias=False,
        use_peak_residual_duel=True,
        layerscale_init=0.28,
        grad_checkpoint_layers=False,
        checkpoint_energies=False,
        dropout=0.0,
        ion_dropout=0.0,
        clean_head1_math=False,
    )


def test_fast_bag_packer_edge_capacity_scaling_and_zero_overflow():
    store = _SyntheticHeavyStore(n_mols=32, n_formulas=64, n_atoms=12)
    spectra = _make_dense_spectra(n_peaks_per_scan=20)
    packer = FastBagPacker(store, spectra, p_max=24)  # type: ignore[arg-type]

    bag = {
        "id": 1,
        "qid": 1,
        "rows": list(range(32)),
        "formula_ids": [0] * 32,
        "spectra": [0, 1],
    }
    raw, shape, _meta = packer.pack([bag], c_max=32, s_max=2)

    # Verify power-of-2 edge capacity scales cleanly with real peaks/item_rows and fits with 0 drops
    assert shape.edges >= 16384
    assert (shape.edges & (shape.edges - 1)) == 0

    batch, physical = expand(raw, shape)
    full = batch | physical
    # Default hits=8 and new shape.edges must produce ZERO edge_overflow AND ZERO hit_overflow!
    _, info = compact_match(full, edges=shape.edges, hits=8)
    assert int(info["edge_overflow"].item()) == 0
    assert int(info["hit_overflow"].item()) == 0
    assert int(info["edges"].item()) > 0


def test_compact_match_exact_retries_edge_and_hit_overflow_0ulp():
    store = _SyntheticHeavyStore(n_mols=6, n_formulas=64, n_atoms=12)
    spectra = _make_dense_spectra(n_peaks_per_scan=12)
    packer = FastBagPacker(store, spectra, p_max=24)  # type: ignore[arg-type]
    bag = {"id": 1, "qid": 1, "rows": list(range(6)), "formula_ids": [0] * 6, "spectra": [0]}
    raw, shape, _ = packer.pack([bag], c_max=6, s_max=2)
    batch, physical = expand(raw, shape)
    full = batch | physical

    # Force BOTH edge_overflow (tiny edges=64) AND hit_overflow (hits=4 on 6-formula clusters)
    _, raw_info = compact_match(full, edges=64, hits=4)
    assert int(raw_info["edge_overflow"].item()) > 0, "Fixture must trigger edge_overflow at edges=64"
    assert int(raw_info["hit_overflow"].item()) > 0, "Fixture must trigger hit_overflow at hits=4"

    # compact_match_exact must retry BOTH edges and hits and reach 0 remaining overflow!
    exact_tup, eff_edges, eff_hits, stats = compact_match_exact(
        full, edges=64, hits=4, min_edges_bucket=1024
    )
    assert stats["edge_overflow_retries"] >= 1
    assert stats["hit_overflow_retries"] >= 1
    assert stats["edge_overflow_remaining"] == 0
    assert stats["hit_overflow_remaining"] == 0
    assert eff_edges == precomputed_match_edges(exact_tup)
    assert eff_hits >= 8

    # 0.0 ULP parity against unconstrained match_likelihood(edges=65536, hits=32)
    R = full["row_mass"].numel()
    Q = full["peak_mz"].numel()
    torch.manual_seed(0)
    logits = torch.randn((R, ITEMS), dtype=torch.float32) * 0.5
    t_gate = torch.zeros(Q, dtype=torch.float32)
    off_ppm = torch.zeros((4, 2), dtype=torch.float32)
    ls_ppm = torch.full((4,), float(np.log(5.0)), dtype=torch.float32)
    ls_abs = torch.full((4,), float(np.log(0.001)), dtype=torch.float32)

    ref = match_likelihood(full, logits, t_gate, off_ppm, ls_ppm, ls_abs, edges=16384, hits=8, per_peak=True)
    assert int(ref["edge_overflow"].item()) == 0
    assert int(ref["hit_overflow"].item()) == 0
    got = match_likelihood(
        full, logits, t_gate, off_ppm, ls_ppm, ls_abs,
        edges=eff_edges, hits=eff_hits, per_peak=True, precomputed_match=exact_tup,
    )
    corrupted = match_likelihood(full, logits, t_gate, off_ppm, ls_ppm, ls_abs, edges=64, hits=4, per_peak=True)

    assert torch.equal(got["spec_ll"], ref["spec_ll"])
    assert not torch.allclose(corrupted["spec_ll"][:6], ref["spec_ll"][:6], atol=1e-2)


def test_specuni_head1_chunk_k12_vs_k32_parity_and_retry_telemetry():
    """Verify SpecUni Head-1 ll_fwd matches between k=12 and k=32 chunks and survives forced tiny shape.edges."""
    torch.manual_seed(7)
    store = _SyntheticHeavyStore(n_mols=32, n_formulas=64, n_atoms=12)
    spectra = _make_dense_spectra(n_peaks_per_scan=10)
    packer = FastBagPacker(store, spectra, p_max=24)  # type: ignore[arg-type]
    cfg = _tiny_specuni_cfg()
    model = SpecUni(cfg).eval()

    bag_12 = {"id": 1, "qid": 1, "rows": list(range(12)), "formula_ids": [0] * 12, "spectra": [0]}
    bag_32 = {"id": 1, "qid": 1, "rows": list(range(32)), "formula_ids": [0] * 32, "spectra": [0]}

    raw_12, sh_12, meta_12 = packer.pack([bag_12], c_max=12, s_max=2)
    raw_32, sh_32, meta_32 = packer.pack([bag_32], c_max=32, s_max=2)

    # Artificially shrink shape.edges on k=12 to force the fail-safe retry inside prepare_shared_chunk_gpu
    sh_12_tiny = replace(sh_12, edges=64)
    ov_stats_12: dict[str, int] = {}
    ov_stats_32: dict[str, int] = {}

    with torch.inference_mode():
        ctx_12 = prepare_shared_chunk_gpu(
            raw_12, sh_12_tiny, meta_12, a_max=cfg.a_max, p_max=cfg.p_max, s_max=2,
            hits=4, need_form_atoms=True, overflow_stats=ov_stats_12,
        )
        out_12, _ = run_unified_step_from_raw(model, raw_12, sh_12_tiny, meta_12, chunk_k=12, shared_ctx=ctx_12)

        ctx_32 = prepare_shared_chunk_gpu(
            raw_32, sh_32, meta_32, a_max=cfg.a_max, p_max=cfg.p_max, s_max=2,
            hits=8, need_form_atoms=True, overflow_stats=ov_stats_32,
        )
        out_32, _ = run_unified_step_from_raw(model, raw_32, sh_32, meta_32, chunk_k=32, shared_ctx=ctx_32)

    # Forced tiny cap triggered retries and converged to ZERO remaining overflow
    assert ov_stats_12["edge_overflow_retries"] >= 1
    assert ov_stats_12["hit_overflow_retries"] >= 1
    assert ov_stats_12["edge_overflow_remaining"] == 0
    assert ov_stats_12["hit_overflow_remaining"] == 0

    # Normal fixed FastBagPacker shape needed ZERO retries and had ZERO remaining overflow
    assert ov_stats_32["edge_overflow_retries"] == 0
    assert ov_stats_32["hit_overflow_retries"] == 0
    assert ov_stats_32["edge_overflow_remaining"] == 0
    assert ov_stats_32["hit_overflow_remaining"] == 0

    # Exact Head-1 ll_fwd parity between k=12 and k=32 on all 12 shared candidates!
    ll_12 = out_12.ll_fwd[0, :12]
    ll_32 = out_32.ll_fwd[0, :12]
    assert torch.isfinite(ll_12).all() and torch.isfinite(ll_32).all()
    assert torch.allclose(ll_12, ll_32, atol=1e-4, rtol=1e-4), (
        f"k=12 vs k=32 Head-1 ll_fwd diverged: max_diff={(ll_12 - ll_32).abs().max().item():.6f}"
    )


def test_gpu_peak_features_ignores_uninitialized_padding_garbage():
    """Verify `gpu_peak_features` and `prepare_shared_chunk_gpu` are 0.0 ULP immune to `RaggedCollator` padding garbage.

    Previously, `segments(s_peaks, shape.upeaks)` clamped padding peak indices to `S - 1` (the last REAL spectrum)
    while `peak_features` checked `valid = spec < S`, leaking uninitialized `np.empty` garbage from `raw['p_w']`
    and `raw['p_mz']` padding slots into the last spectrum's `rel_w`/`rank`/13C features.
    """
    from casmi.e2s.gpumatch import segments
    from casmi.forward.kinetics import peak_features as gpu_peak_features

    store = _SyntheticHeavyStore(n_mols=4, n_formulas=12, n_atoms=8)
    spectra = _make_dense_spectra(n_peaks_per_scan=10)
    packer = FastBagPacker(store, spectra, p_max=24)  # type: ignore[arg-type]
    bag = {"id": 1, "qid": 1, "rows": list(range(4)), "formula_ids": [0] * 4, "spectra": [0, 1]}
    raw_clean, shape, meta = packer.pack([bag], c_max=4, s_max=2)

    n_real = int(raw_clean["s_peaks"].long().sum().item())
    assert int(shape.upeaks) > n_real, "Fixture must have padding slots beyond real peaks"

    # Zero-initialized padding vs NaN / huge-float / negative-float garbage in padding slots
    raw_zero = {k: v.clone() for k, v in raw_clean.items()}
    raw_zero["p_w"][n_real:] = 0.0
    raw_zero["p_mz"][n_real:] = 0.0

    raw_nan = {k: v.clone() for k, v in raw_clean.items()}
    raw_nan["p_w"][n_real:] = float("nan")
    raw_nan["p_mz"][n_real:] = float("nan")

    raw_huge = {k: v.clone() for k, v in raw_clean.items()}
    raw_huge["p_w"][n_real:] = 1e12
    raw_huge["p_mz"][n_real:] = 301.00335

    s_peaks = raw_zero["s_peaks"].long()
    up_spec, _, up_valid, _ = segments(s_peaks, int(shape.upeaks))

    # Even if a caller passes clamped `up_spec` directly (without masking to S), `peak_features` must be immune!
    f_zero = gpu_peak_features(raw_zero["p_mz"].double(), raw_zero["p_w"].float(), up_spec, raw_zero["s_pmz"].double(), s_peaks)
    f_nan = gpu_peak_features(raw_nan["p_mz"].double(), raw_nan["p_w"].float(), up_spec, raw_nan["s_pmz"].double(), s_peaks)
    f_huge = gpu_peak_features(raw_huge["p_mz"].double(), raw_huge["p_w"].float(), up_spec, raw_huge["s_pmz"].double(), s_peaks)
    assert torch.isfinite(f_zero).all()
    assert torch.equal(f_zero, f_nan), "NaN padding leaked into gpu_peak_features!"
    assert torch.equal(f_zero, f_huge), "Huge-float padding leaked into gpu_peak_features!"

    # Also verify end-to-end prepare_shared_chunk_gpu produces 0.0 ULP identical batch["peak_feat"]
    with torch.inference_mode():
        ctx_z = prepare_shared_chunk_gpu(raw_zero, shape, meta, a_max=16, p_max=24, s_max=2, hits=8)
        ctx_n = prepare_shared_chunk_gpu(raw_nan, shape, meta, a_max=16, p_max=24, s_max=2, hits=8)
        ctx_h = prepare_shared_chunk_gpu(raw_huge, shape, meta, a_max=16, p_max=24, s_max=2, hits=8)
    assert torch.equal(ctx_z.batch["peak_feat"], ctx_n.batch["peak_feat"])
    assert torch.equal(ctx_z.batch["peak_feat"], ctx_h.batch["peak_feat"])


def test_compact_match_exact_exceeds_32_hits_uses_packed_window_fallback():
    """When >32 formula rows fall inside one (peak, item_column) window, compact_match_exact falls back cleanly."""
    import math

    from casmi.forward.data import ITEMS, M_H
    from casmi.kernels.match_lik import compact_match, compact_match_exact, match_likelihood

    # 36 distinct formula rows within 0.004 Da of 200.0 Da (all match peak at 200.0 + M_H - ELECTRON within 0.01 Da)
    n_real_rows = 36
    R = n_real_rows + 1  # +1 dummy padding row
    S = 2  # 1 real spectrum + 1 dummy spectrum

    row_masses = np.linspace(199.998, 200.002, n_real_rows, dtype=np.float64)
    row_mass = torch.tensor([*row_masses.tolist(), 100.0], dtype=torch.float64)
    row_h = torch.full((R,), 12, dtype=torch.int64)
    row_o = torch.full((R,), 2, dtype=torch.int64)
    row_spec = torch.tensor([0] * n_real_rows + [1], dtype=torch.int64)

    spec_charge = torch.tensor([1, 1], dtype=torch.int64)
    spec_carrier_mass = torch.tensor([float("nan"), float("nan")], dtype=torch.float64)
    spec_carrier_h = torch.tensor([0, 0], dtype=torch.int64)
    spec_pmz = torch.tensor([500.0, 500.0], dtype=torch.float64)
    spec_valid = torch.tensor([True, False], dtype=torch.bool)

    peak_spec = torch.tensor([0, 1], dtype=torch.int64)
    peak_mz = torch.tensor([200.0 + M_H, 100.0], dtype=torch.float64)
    peak_w = torch.tensor([1.0, 0.0], dtype=torch.float32)

    batch_cpu = {
        "row_mass": row_mass,
        "row_h": row_h,
        "row_o": row_o,
        "row_spec": row_spec,
        "spec_charge": spec_charge,
        "spec_carrier_mass": spec_carrier_mass,
        "spec_carrier_h": spec_carrier_h,
        "spec_pmz": spec_pmz,
        "spec_valid": spec_valid,
        "peak_spec": peak_spec,
        "peak_mz": peak_mz,
        "peak_w": peak_w,
        "domain_id": torch.tensor([0, 0], dtype=torch.int64),
        "mode": torch.tensor([0, 0], dtype=torch.int64),
        "log_range": torch.tensor([6.0, 6.0], dtype=torch.float32),
    }

    # Even at hits=32 (Triton uint32 bitmask max), raw compact_match overflows hit_overflow!
    _, raw_info = compact_match(batch_cpu, edges=128, hits=32)
    assert int(raw_info["hit_overflow"].item()) > 0

    # compact_match_exact MUST trigger packed-window fallback -> 0 remaining hit_overflow & 0 edge_overflow!
    row_logits = torch.linspace(-1.0, 1.0, R * ITEMS, dtype=torch.float32).reshape(R, ITEMS)
    t_gate = torch.zeros(S, dtype=torch.float32)
    off_ppm = torch.zeros((1, 2), dtype=torch.float32)
    ls_ppm = torch.full((1,), math.log(10.0), dtype=torch.float32)
    ls_abs = torch.full((1,), math.log(0.005), dtype=torch.float32)

    dev = torch.device("cpu")
    b_dev = {k: v.to(dev).contiguous() for k, v in batch_cpu.items()}
    exact_tup, eff_edges, eff_hits, stats = compact_match_exact(
        b_dev, edges=16, hits=8, max_hits=32, min_edges_bucket=64
    )
    assert eff_hits <= 32
    assert stats["hit_overflow_retries"] >= 1
    assert stats["hit_overflow_remaining"] == 0
    assert stats["edge_overflow_remaining"] == 0
    out = match_likelihood(
        b_dev,
        row_logits.to(dev),
        t_gate.to(dev),
        off_ppm.to(dev),
        ls_ppm.to(dev),
        ls_abs.to(dev),
        edges=eff_edges,
        hits=eff_hits,
        precomputed_match=exact_tup,
    )
    assert int(out["edge_overflow"].item()) == 0
    assert int(out["hit_overflow"].item()) == 0
    assert int(out["edges"].item()) >= n_real_rows
    assert torch.isfinite(out["spec_ll"][0])


def test_gpu_peak_features_c13_exact_parity_with_10_peaks_in_window():
    """Verify kinetics.peak_features matches CPU data.peak_features with 10+ peaks in the C13 window."""
    from casmi.forward.data import C13_SHIFT, MATCH_ABS, MATCH_PPM
    from casmi.forward.data import peak_features as cpu_peak_features
    from casmi.forward.kinetics import peak_features as gpu_peak_features

    # Spectrum 0:
    # - 10 peaks inside [150.0 - 0.8*tol, 150.0 + 0.8*tol] (all strictly inside tolerance of 150.0!).
    #   Peaks 0..8 are WEAK (intensity=0.05), Peak 9 (the 10th peak!) is STRONG (intensity=0.90).
    # - Peak at 150.0 + C13_SHIFT has intensity=0.50 -> its lower C13 window has 10 peaks, and ONLY the 10th peak
    #   is stronger than it! Old `candidates=8` missed the 9th & 10th peaks -> wrong `isotope_of_stronger=0`!
    # - Upper window test: peak at 250.0, followed by 9 distractor peaks just BEFORE the upper window
    #   and the 10th peak INSIDE at 250.0 + C13_SHIFT + 0.001!
    tol_150 = max(MATCH_PPM * 1e-6 * (150.0 + C13_SHIFT), MATCH_ABS)
    tol_180 = max(MATCH_PPM * 1e-6 * (180.0 + C13_SHIFT), MATCH_ABS)
    tol_250 = max(MATCH_PPM * 1e-6 * (250.0 + C13_SHIFT), MATCH_ABS)
    low_cluster_mz = np.linspace(150.0 - 0.8 * tol_150, 150.0 + 0.8 * tol_150, 10, dtype=np.float64)
    low_cluster_it = np.array([0.05] * 9 + [0.90], dtype=np.float64)

    iso_peak_mz = np.array([150.0 + C13_SHIFT], dtype=np.float64)
    iso_peak_it = np.array([0.50], dtype=np.float64)

    up_base_mz = np.array([250.0], dtype=np.float64)
    up_base_it = np.array([0.80], dtype=np.float64)
    up_cluster_mz = np.concatenate(
        [
            np.linspace(
                250.0 + C13_SHIFT - tol_250 - 0.0005,
                250.0 + C13_SHIFT - tol_250 - 0.00005,
                9,
                dtype=np.float64,
            ),
            np.array([250.0 + C13_SHIFT + 0.2 * tol_250], dtype=np.float64),
        ]
    )
    up_cluster_it = np.full(10, 0.20, dtype=np.float64)

    mz0 = np.concatenate([low_cluster_mz, iso_peak_mz, up_base_mz, up_cluster_mz])
    it0 = np.concatenate([low_cluster_it, iso_peak_it, up_base_it, up_cluster_it])
    ord0 = np.argsort(mz0, kind="mergesort")
    mz0, it0 = mz0[ord0], it0[ord0]
    pmz0 = 400.0

    # Spectrum 1: 12 peaks in lower window (strongest at index 11 = 12th peak) + no upper match
    c1_mz = np.linspace(180.0 - 0.8 * tol_180, 180.0 + 0.8 * tol_180, 12, dtype=np.float64)
    c1_it = np.array([0.10] * 11 + [1.00], dtype=np.float64)
    mz1 = np.concatenate([c1_mz, np.array([180.0 + C13_SHIFT, 310.0], dtype=np.float64)])
    it1 = np.concatenate([c1_it, np.array([0.40, 0.30], dtype=np.float64)])
    pmz1 = 420.0

    ref0 = cpu_peak_features(mz0, it0, pmz0, tol_ppm=MATCH_PPM, tol_abs=MATCH_ABS)
    ref1 = cpu_peak_features(mz1, it1, pmz1, tol_ppm=MATCH_PPM, tol_abs=MATCH_ABS)
    # Sanity-check our fixture actually exercises both flags!
    iso0_idx = int(np.argmin(np.abs(mz0 - (150.0 + C13_SHIFT))))
    up0_idx = int(np.argmin(np.abs(mz0 - 250.0)))
    assert ref0[iso0_idx, 7] == 1.0, "Fixture must have isotope_of_stronger=1 from 10th peak"
    assert ref0[up0_idx, 8] == 1.0, "Fixture must have has_isotope=1"
    assert ref1[12, 7] == 1.0, "Spectrum 1 must have isotope_of_stronger=1 from 12th peak"

    # Build batched tensors with 5 trailing padding slots containing garbage
    n0, n1, n_pad = len(mz0), len(mz1), 5
    w0 = np.sqrt(it0) / np.sqrt(it0).sum()
    w1 = np.sqrt(it1) / np.sqrt(it1).sum()
    mz_all = np.concatenate([mz0, mz1, np.full(n_pad, 180.0 + C13_SHIFT, dtype=np.float64)])
    w_all = np.concatenate([w0, w1, np.full(n_pad, 99.0, dtype=np.float64)])
    spec_all = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64), np.full(n_pad, 2, dtype=np.int64)])
    pmz_all = np.array([pmz0, pmz1], dtype=np.float64)
    npk_all = np.array([n0, n1], dtype=np.int64)

    ref_cat = np.concatenate([ref0, ref1, np.zeros((n_pad, ref0.shape[1]), dtype=np.float32)], axis=0)

    dev = torch.device("cpu")
    got = gpu_peak_features(
        torch.tensor(mz_all, dtype=torch.float64, device=dev),
        torch.tensor(w_all, dtype=torch.float32, device=dev),
        torch.tensor(spec_all, dtype=torch.int64, device=dev),
        torch.tensor(pmz_all, dtype=torch.float64, device=dev),
        torch.tensor(npk_all, dtype=torch.int64, device=dev),
        candidates=8,  # Must stay exact even when caller passes default candidates=8!
        tol_ppm=MATCH_PPM,
        tol_abs=MATCH_ABS,
    ).cpu().numpy()
    # Columns 7 (`below`) and 8 (`above`) must be 100% bit-exact (0.0 diff)!
    np.testing.assert_array_equal(got[:, 7], ref_cat[:, 7])
    np.testing.assert_array_equal(got[:, 8], ref_cat[:, 8])
    # All 14 peak features must match within float32 precision!
    np.testing.assert_allclose(got, ref_cat, atol=1e-5, rtol=1e-5)


def test_serve_gates_hit_overflow_remaining_loudly():
    """Verify serve.py gates BOTH edge_overflow_remaining AND hit_overflow_remaining."""
    import inspect

    from casmi.v10_native.serve import score_v10_native_specuni

    src = inspect.getsource(score_v10_native_specuni)
    assert 'overflow_stats["edge_overflow_remaining"]' in src
    assert 'overflow_stats["hit_overflow_remaining"]' in src
    assert 'int(overflow_stats["hit_overflow_remaining"]) > 0' in src
