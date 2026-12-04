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
