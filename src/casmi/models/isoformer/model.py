"""IsoFormer: Unified Multi-Scan Dual-Grounded Axial Comparative Cross-Encoder.

Architecture (incorporating Stage 1 red-team fixes):
  1. Trainable O(M) Graph Adapter (1 TransformerBlock reusing `pair_code` bias) over frozen `omni-kin2`
     Graphormer token states `[glob, atom_1..atom_A]`, unpacked into compact `(M, A_batch, d_mol)` tensors
     handling up to max atoms (98+ on W1) dynamically with zero truncation.
  2. Multi-Scan Peak Trunk `Q_bag` (candidate-independent, physics-only: NO library, NO domain token):
     - Packs up to `P_max=256` peaks stratified across up to `S_max=12` diverse scans per query + explicit
       per-scan summary tokens.
     - Float64 phase-table Mass-Difference RoPE (`casmi.omni.query`) + `NaN`-safe pairwise scan-relation bias
       `(same_scan, same_adduct, same_polarity, delta_CE, |delta_CE|, both_ce_known, is_stepped_i, is_stepped_j)`
       so peaks align across CEs for breakdown curves and neutral losses.
     - Outputs: `q_peak (B_q, P, d)`, per-scan weights `rho_scan` (softmax-normalised over ALL scans of the
       query, multiplied by saturating `eff_n(S) = S / (1 + S / scan_sat)` so 19..106-scan `np500` queries
       cannot drown `r_iso`), and bounded `w_ll(q) = 2 * sigmoid(raw)` (init 1.0).
  3. Dual-Grounded `(B_q, K, P, d)` Cell Binding:
     - Stream A: Exact fragment-kinetics edge reduction (`responsibilities` + edge MLP + `segment_pool`) +
       peak scalars (`explained, L_p, log1p(n_edges), gate, logsigmoid(+-gate), log_w`). No raw `spec_ll`
       inside `r_iso` (preserves exact donor-centring gauge invariance).
     - Stream B: Peak->Atom cross-attention from `q_peak` to candidate `[glob, atom_1..atom_A]` using
       `flex_attention(..., return_lse=True)` on CUDA (zero `(B_q, K, H, P, A)` materialisation) +
       size-normalised `atom_lse - log(n_atoms + 1)` as unnormalised full-graph substructure match energy.
  4. Axial Comparative Stack (`L_ax` layers over `(B_q, K, P, d)`):
     - Arm 1A (`comparative=False`): Peak-axis self-attention (Mass-Diff RoPE + scan-pair bias) + FFN (`O(K)`).
     - Arm 1B (`comparative=True`): Same + Candidate-axis comparative self-attention at every peak `p`, with
       K/V masked to the unit-shared hard rival context `ctx_mask` (`K_ctx <= 32` by frozen `omni-kin2`
       per-scan `ll`), plus hard-context peak competition features (`reach_ctx`, `L_p - max_ctx L_p`) and 1
       post-pool candidate-axis comparative block. Strictly permutation-equivariant in `K` and 100% immune
       to adding random tail decoys.
  5. Scan-Aware + Peak-Aware Readout (fp32):
     - Multi-head peak attention pool + per-scan soft-min/mean/max summary over Stream A+B embeddings
       (veto-scan detector) -> zero-initialised `r_iso(q, k)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import flex_attention
from torch.utils.checkpoint import checkpoint

from casmi.forward.data import ITEMS, MAX_SPD, N_BOND_CODES, N_SPD_CODES, SPD_MASKED, SPD_SELF
from casmi.forward.model import NOISE_GATE_BOUND
from casmi.inverse.annotate import A_ERR, A_KIND, A_MATCHED, A_MATCHES, N_ANN, N_ELEMENTS
from casmi.inverse.model import Fourier
from casmi.isoformer.backbone import BackboneOut
from casmi.isoformer.carrier_product import CarrierProduct
from casmi.isoformer.contrastive import MolContrastiveHead
from casmi.isoformer.frag_mask import compute_peak_atom_membership
from casmi.isoformer.intensity import (
    IntensityPhysics,
    compute_conserved_peak_mass,
    compute_inst_peak_arrays,
    generative_bilateral_loss,
)
from casmi.isoformer.library import (
    LibraryAnalogFusion,
    LibraryDonorReadout,
    LibraryEvidence,
    LibraryReadoutOut,
)
from casmi.isoformer.library_route_plan import NativeRoutePlan, assert_route_layout, staged_site_features
from casmi.isoformer.library_topology import JointSiteContext, LibraryTopologyReadout
from casmi.kernels.frag_pool import fragment_pool
from casmi.kernels.gather import gather, segment_pool
from casmi.kernels.mass_rope import axial_rotate
from casmi.omni.query import PHASE_MASSES, phase_table, rotary_freqs, rotary_tables
from casmi.omni.readout import (
    DMZ_MAX,
    EDGE_SCALARS,
    ISO_ORDERS,
    LOG_SHARE_MIN,
    PEAK_SCALARS,
    pool_edge_messages,
    responsibilities,
)
from casmi.spectra import MAX_CE_VALUES
from casmi.transformer import ReLU2, TransformerBlock

N_FOURIER = 16
PEAK_RAW_IN = 4 * N_FOURIER + 6  # Fourier(mz), Fourier(loss), log_w, w, rank_frac, log_rank, mz/pmz, log1p(raw_peaks)
SCAN_PAIR_IN = 8  # same_scan, same_adduct, same_pol, dce, |dce|, both_ce, stepped_i, stepped_j
COMP_SCALARS = 3  # reach_ctx, (L_p - max_ctx L_p)/10, explained * (1 - reach_ctx)
ANN_FEAT_DIM = 4 * N_ELEMENTS + 8  # log1p(f), f>0, log1p(F-f), (F-f)>0, matched, log1p(m), kind[3], err, prec_m, prec_err


@dataclass
class IsoFormerConfig:
    d_model: int = 192
    n_heads: int = 6
    q_layers: int = 3
    ax_layers: int = 3
    ffn_mult: int = 2
    d_mol: int = 256  # frozen omni-kin2 MoleculeEncoder width
    d_row: int = 128  # frozen omni-kin2 RowHead state width
    n_adducts: int = 64
    graph_adapter_layers: int = 1
    graph_adapter_heads: int = 8
    graph_adapter_ffn_mult: int = 2  # set 4 in Stage 2 to match omni-kin2 MoleculeEncoder for pretrained init
    cross_heads: int = 6  # Peak->Atom heads (must divide d_model)
    comparative: bool = False  # False = Arm 1A (independent); True = Arm 1B (axial comparative)
    ctx_k: int = 32  # unit-shared hard-context size for comparative K/V masking
    p_max: int = 256  # max peaks per query bag
    s_max: int = 12  # max scans represented in Q_bag peak/scan tokens
    scan_sat: float = 8.0  # saturating effective-scan scale: S / (1 + S / scan_sat)
    dropout: float = 0.1
    grad_checkpoint: bool = False
    # Stage 2 upgrades (all default False for 100% Stage 1 checkpoint parity)
    frag_atom_bind: bool = False  # bind adapted atom states to formula rows via fused fragment_pool (in/out)
    row_context: bool = False  # per-molecule ISAB cross-fragment competition self-attention over formula rows
    anchor_bb_log_rho: bool = False  # anchor Q_bag rho_all logits to omni-kin2 pretrained q.log_rho
    use_subformula_ann: bool = False  # per-candidate subformula + neutral-loss + precursor error at Cell Binding
    library_analog: bool = False
    library_dropout: float = 0.45
    library_separate_alignments: bool = False
    library_donor_readout: bool = False
    library_flash_analog: bool = False
    library_direct_logit: bool = False
    library_direct_gate_scale: float = 1.0  # multiplier on zero-init direct_gate (5.0 breaks <=15m AdamW gate stall)
    library_topology: bool = False
    library_route_events: str = "none"
    cand_struct_bias: bool = False  # pairwise adapted-structure similarity bias in CandComparativeBlock for close isomers
    # Stage 3 unified upgrades (all default False for 100% Stage 1/2 checkpoint parity & zero-init warm-start)
    use_absent_head: bool = False  # calibrated z_absent(q) null-candidate logit for C3 detection
    use_cand_ev: bool = False  # provenance-free external chemistry evidence (ana_wmean, lib_sim_max, writer_pmi, s1p_xe)
    n_ev_channels: int = 4  # number of external chemistry evidence channels
    ev_dropout: float = 0.25  # training modality dropout on cand_ev (all-channel + per-channel)
    use_fit_summary: bool = False  # per-candidate spectral-fit summary + same_formula pairwise bias
    axial_peak_atom: bool = False  # candidate- & rival-aware Peak->Atom refresh inside each AxialLayer
    use_carrier_product: bool = False  # conditional product-ion and carrier branching over exact edges
    intensity_physics: bool = False  # exact continuous MS2 intensity residuals, distribution matching & competitor readout
    conserved_peak_mass: bool = False  # exact isotope-item conserved JSD & missing mass (`casmi.forward.peak_mass`)
    frag_atom_mask: bool = False  # exact fragment-ion vs neutral-loss atom membership bias in Stream B Peak->Atom attention
    frag_atom_mask_soft: bool = False  # softer head bank: half free global (0/0), 1/4 ion (+1.5/-1.5), 1/4 loss (-1/+1.5)
    mol_contrastive: bool = False  # donor-centred contrastive Spectrum<->Graph dual-encoder head (zero MAX_K=3 cliff)
    mol_contrastive_fp: bool = False  # fuse 7,168-dim CountFP CSR tower into MolContrastiveHead z_mol
    detach_ll_in_ce: bool = False  # detach bb.spec_ll inside ll_weighted during training (blocks S2/S3 CE corruption of V4 ll)
    spec_energy_physics: bool = False  # spectrum-inferred effective CE (f_prec, mean/std rel_mz, entropy) for missing-CE H1/NP500
    ce_dropout: float = 0.0  # training query-level CE->NaN dropout probability (bridges 92%-CE train to 0%-CE H1 / 36%-CE NP500)
    # Stage 4 / E2E v6 upgrades (all default to exact v1-v5 legacy values for 100% checkpoint parity)
    d_q: int = 0  # >0: wider Q_bag trunk width (e.g. 384) projected to d_model; 0 = legacy d_model
    q_heads: int = 0  # >0: Q_bag head count (must divide d_q); 0 = legacy n_heads
    q_ffn_mult: int = 0  # >0: Q_bag FFN multiplier (e.g. 4); 0 = legacy ffn_mult
    n_fourier: int = 16  # Fourier frequency count for mz & neutral loss (16 legacy; 64 matches S1-P mDa precision)
    q_peak_mlp: bool = False  # True: 2-layer GELU peak_in MLP (matching S1-P); False = legacy single Linear
    q_strip_density: bool = False  # True: strip raw_peaks, rank_frac, log_rank from peak_in (blocks e180 density shortcut!)
    d_con: int = 256  # MolContrastiveHead embedding dim (256 legacy; 512 matches S1-P)
    fp_hidden: int = 0  # >0: dense bf16 GEMM 2-layer CountFP MLP hidden dim (e.g. 1536); 0 = legacy embedding_bag
    fp_mlp_dropout: float = 0.0  # >0: hidden dropout inside fp_mlp (matches S1-P MoleculeEncoder regularization)
    con_zero_init_mol: bool = False  # True: zero-init mol_proj[-1] so pretrained FP contrastive is bit-exact at step 0
    con_init_scale: float = 0.0  # initial scalar value of MolContrastiveHead.direct_con_scale
    use_omni_readout: bool = False  # True: fuse frozen pretrained Omni v4 Readout R_cell as gated anchor + ctx gaps
    omni_r_dropout: float = 0.0  # training query-level dropout on omni_r_cell (blocks crutch collapse of axial trunk!)
    # Stage 5 / E2E v11 physics-native upgrades (default False/0.0 for 100% v10 checkpoint parity)
    dead_scan_safe_smin: bool = False  # candidate-permutation-invariant dead/ringing scan veto before scan_smin
    grass_tau: float = 0.0  # >0: soft <1% grass peak reweighting on PeakBag.w (matches Omni-v6-Physics / Forward-v5-v3)
    # Stage 6 / E2E-v2-10xData-ZeroCE (default "raw" for 100% backward compatibility with v10.2 checkpoints)
    denoise_mode: str = "raw"  # Pure-physics SpecDenoise filter mode ("raw", "ABC", etc.) applied before Omni+IsoFormer


class PeakBag(NamedTuple):
    """Dense multi-scan peak bag for `B_q` active queries (`(U, K_mem)` flattened to active or full `U * K_mem`)."""

    # Shape conventions: B_q = U * K_mem (inactive queries have all masks False), K_cand = C, P = bag peaks, S_bag <= s_max
    mz: torch.Tensor  # (B_q, P) float64
    pmz: torch.Tensor  # (B_q, P) float32
    w: torch.Tensor  # (B_q, P) float32
    rank_frac: torch.Tensor  # (B_q, P) float32
    log_rank: torch.Tensor  # (B_q, P) float32
    raw_peaks: torch.Tensor  # (B_q, P) float32
    valid: torch.Tensor  # (B_q, P) bool
    scan_idx: torch.Tensor  # (B_q, P) int64 in [0, S_bag)
    adduct: torch.Tensor  # (B_q, P) int64
    polarity: torch.Tensor  # (B_q, P) int64 (0 or 1)
    ce: torch.Tensor  # (B_q, P, MAX_CE_VALUES) float32 (may hold NaN)
    gate: torch.Tensor  # (B_q, P) float32 from backbone Q
    # Per-scan metadata for the S_bag scans represented in the bag:
    scan_valid: torch.Tensor  # (B_q, S_bag) bool
    scan_adduct: torch.Tensor  # (B_q, S_bag) int64
    scan_polarity: torch.Tensor  # (B_q, S_bag) int64
    scan_ce: torch.Tensor  # (B_q, S_bag, MAX_CE_VALUES) float32
    scan_pmz: torch.Tensor  # (B_q, S_bag) float32
    scan_raw_peaks: torch.Tensor  # (B_q, S_bag) float32
    scan_n_peaks: torch.Tensor  # (B_q, S_bag) float32
    # Mapping from (B_q, K_cand, P) -> flat instance-peak index in [0, P_inst), -1 where invalid/absent
    inst_peak: torch.Tensor  # (B_q, K_cand, P) int64
    # ALL scans of each query (for exact kinetic spec_ll aggregation, even when S_all > S_bag on np500!):
    all_scan_valid: torch.Tensor  # (B_q, S_all) bool
    all_scan_adduct: torch.Tensor  # (B_q, S_all) int64
    all_scan_polarity: torch.Tensor  # (B_q, S_all) int64
    all_scan_ce: torch.Tensor  # (B_q, S_all, MAX_CE_VALUES) float32
    all_scan_pmz: torch.Tensor  # (B_q, S_all) float32
    all_scan_raw_peaks: torch.Tensor  # (B_q, S_all) float32
    all_scan_n_peaks: torch.Tensor  # (B_q, S_all) float32
    all_scan_ll: torch.Tensor  # (B_q, K_cand, S_all) float32 exact kinetic spec_ll
    cand_mol: torch.Tensor  # (B_q, K_cand) int64 batch molecule index
    cand_valid: torch.Tensor  # (B_q, K_cand) bool
    # Unit-shared hard-context mask for Arm 1B comparative K/V attention: (B_q, K_cand) bool
    ctx_mask: torch.Tensor
    n_scans_total: torch.Tensor  # (B_q,) float32
    # Stage 2 optional fields (default None for Stage 1 compatibility)
    all_scan_bb_log_rho: torch.Tensor | None = None  # (B_q, S_all) float32 from omni-kin2 Q
    ann_table: torch.Tensor | None = None  # (N_ann, N_ANN + 2) int16 shared lookup table (NOT B_q-indexed!)
    cand_ann_idx: torch.Tensor | None = None  # (B_q, K_cand, P) int64 index into ann_table (0 = empty/pad)
    hard_cols: torch.Tensor | None = None  # (B_q, K_cand) bool unit-shared top-8 hardest rivals for aux loss
    max_atoms: int | None = None  # precomputed CPU scalar max(mol_atoms) to avoid GPU->CPU .item() sync
    # Stage 3 optional fields (default None for Stage 1/2 compatibility)
    cand_ev: torch.Tensor | None = None  # (B_q, K_cand, E_ev) float32 provenance-free external chemistry channels
    cand_ev_valid: torch.Tensor | None = None  # (B_q, K_cand, E_ev) bool valid mask per channel
    cand_formula_id: torch.Tensor | None = None  # (B_q, K_cand) int64 per-query formula group id (-1 = unknown/pad)
    inst_for_all: torch.Tensor | None = None  # (B_q, K_cand, S_all) int64 instance index per (query, cand, scan)
    peak_evidence_offset: torch.Tensor | None = None  # (B_q, P) float32 Bayes signal-vs-noise offset per bag peak
    # Molecule-indexed CountFP CSR arrays (NOT B_q-indexed!; M = shape.mols)
    fp_idx: torch.Tensor | None = None  # (nnz,) int32/int64 CountFP feature indices in [0, 7168)
    fp_val: torch.Tensor | None = None  # (nnz,) uint8/float32 saturated counts
    fp_off: torch.Tensor | None = None  # (M + 1,) int64 CSR offsets
    # Spectrum-inferred effective collision energy (B_q-indexed): [f_prec, mean_rel_mz, std_rel_mz, w_entropy]
    scan_energy: torch.Tensor | None = None  # (B_q, S_bag, 4) float32
    all_scan_energy: torch.Tensor | None = None  # (B_q, S_all, 4) float32
    # True when query-level CE->NaN dropout was already applied to `v["s_ce"]` before `extract_backbone`
    # (couples unfrozen Omni Query/Emission + IsoFormer Q_bag to the exact same draw without double-dropping).
    ce_dropped: bool = False


class IsoFormerOut(NamedTuple):
    score: torch.Tensor  # (B_q, K_cand) float32 total score = ll_weighted + r_iso
    ll_weighted: torch.Tensor  # (B_q, K_cand) float32 w_eff * sum_s rho_s * spec_ll
    w_eff: torch.Tensor  # (B_q, K_cand) float32 exact weight for Scores.w
    r_iso: torch.Tensor  # (B_q, K_cand) float32 residual IsoFormer logit
    w_ll: torch.Tensor  # (B_q,) float32 query-only ll gate
    peak_grounding: torch.Tensor | None = None  # optional (B_q, K_cand, P) float32 mean peak attention weights
    z_absent: torch.Tensor | None = None  # optional (B_q,) float32 calibrated null-candidate logit for C3 detection
    lib_out: LibraryReadoutOut | None = None  # optional direct library readout tensors (for lib_aux_ce)
    s_int: torch.Tensor | None = None  # optional (B_q, K_cand) float32 pure-spectral intensity logit (for int_aux_ce)
    gen_loss: torch.Tensor | None = None  # optional () float32 bilateral generative MS2 anchor loss on truth scans
    s_con: torch.Tensor | None = None  # optional (B_q, K_cand) float32 contrastive Spectrum<->Graph cosine (for con_aux)
    s_con_perm: torch.Tensor | None = None  # optional (B_q, K_cand) training-only cross-bag permuted-spectrum cosine
    r_iso_perm: torch.Tensor | None = None  # optional (B_q, K_p) training-only wrong-spectrum S3 r_iso anti-prior probe
    perm_cols: torch.Tensor | None = None  # optional (B_q, K_p) int64 candidate column indices for r_iso_perm


def _soft_grass_bag_w(
    w: torch.Tensor, scan_idx: torch.Tensor, valid: torch.Tensor, s_bag: int, tau: float
) -> torch.Tensor:
    """Soft `<1%` grass reweighting on `PeakBag.w` `(B_q, P)` normalized per `(bag, scan)` (matches Forward-v5-v3)."""
    if tau <= 0.0:
        return w
    wf = torch.where(valid, w.float().clamp(min=0.0), torch.zeros_like(w, dtype=torch.float32))
    s_oh = F.one_hot(scan_idx.clamp(0, s_bag - 1), s_bag).float() * valid[..., None].float()  # (B_q, P, S_bag)
    # Max peak weight per (bag, scan)
    w_per_s = wf[..., None] * s_oh  # (B_q, P, S_bag)
    max_w_s = w_per_s.amax(dim=1).clamp(min=1e-12)  # (B_q, S_bag)
    max_w_p = (s_oh * max_w_s[:, None, :]).sum(dim=-1).clamp(min=1e-12)  # (B_q, P)
    rel = (wf / max_w_p).square()  # linear relative intensity (since w ~ sqrt(I))
    raw = torch.where(valid, wf * (rel / (rel + float(tau))), torch.zeros_like(wf))
    tot_s = (raw[..., None] * s_oh).sum(dim=1).clamp(min=1e-12)  # (B_q, S_bag)
    tot_p = (s_oh * tot_s[:, None, :]).sum(dim=-1).clamp(min=1e-12)  # (B_q, P)
    return torch.where(valid, raw / tot_p, torch.zeros_like(wf)).to(w.dtype)


def _dead_scan_veto_mask(
    s_has: torch.Tensor,
    s_onehot: torch.Tensor,
    has_grid: torch.Tensor,
    w_bag: torch.Tensor,
    *,
    min_expl: float = 0.10,
    good_thresh: float = 0.25,
) -> torch.Tensor:
    """Candidate-permutation-invariant dead/ringing scan mask `(B_q, K, S_bag)` protecting `scan_smin`.

    A scan `s` is marked dead if the MAXIMUM explained peak weight across ALL valid candidates is `< min_expl`
    while the bag has at least one clean scan with max explained weight `>= good_thresh`.
    Strictly symmetric in candidate order (`amax(dim=1)`), with safe fallback to `s_has` if all scans are dead.
    """
    with torch.no_grad():
        w_p = w_bag.float()[:, None, :, None]  # (B_q, 1, P, 1)
        scan_w_tot = (s_onehot * w_p).sum(dim=2)  # (B_q, K, S_bag)
        scan_w_exp = (s_onehot * w_p * has_grid[..., None].float()).sum(dim=2)  # (B_q, K, S_bag)
        scan_expl = scan_w_exp / scan_w_tot.clamp(min=1e-8)  # (B_q, K, S_bag)
        scan_expl_v = torch.where(s_has, scan_expl, torch.full_like(scan_expl, -1.0))
        scan_expl_max = scan_expl_v.amax(dim=1)  # (B_q, S_bag) symmetric over K!
        bag_max_expl = scan_expl_max.amax(dim=1, keepdim=True)  # (B_q, 1)
        is_dead = (scan_expl_max >= 0.0) & (scan_expl_max < min_expl) & (bag_max_expl >= good_thresh)
        s_clean = s_has & (~is_dead[:, None, :])
        use_clean = s_clean.any(dim=2, keepdim=True)
        return torch.where(use_clean, s_clean, s_has)


def p_absent_from_scores(
    score: torch.Tensor, z_absent: torch.Tensor, cand_valid: torch.Tensor
) -> torch.Tensor:
    """Compute calibrated `P(truth absent from shortlist | S_q)` from `(B_q, K)` scores and `(B_q,)` `z_absent`."""
    s_mask = score.float().masked_fill(~cand_valid, -1e9)
    lse_c = torch.logsumexp(s_mask, dim=-1)
    has_any = cand_valid.any(dim=-1)
    logit = torch.where(has_any, z_absent.float() - lse_c, torch.full_like(lse_c, 20.0))
    return torch.sigmoid(logit)


def _ce_features(ce: torch.Tensor, pmz: torch.Tensor) -> torch.Tensor:
    """NaN-safe CE + precursor m/z physics features, matching `ConditionEncoder` without library/domain."""
    known = torch.isfinite(ce) & (ce > 0.0)
    n = known.sum(-1, keepdim=True).clamp(min=1)
    vals = torch.where(known, ce, torch.zeros_like(ce))
    has = (known.sum(-1, keepdim=True) > 0).float()
    mean = vals.sum(-1, keepdim=True) / n
    lo = torch.where(known, ce, torch.full_like(ce, 1e4)).amin(-1, keepdim=True) * has
    hi = torch.where(known, ce, torch.full_like(ce, -1e4)).amax(-1, keepdim=True) * has
    stepped = (known.sum(-1, keepdim=True) > 1).float()
    freqs = torch.exp(torch.linspace(0, math.log(100.0), 8, device=ce.device, dtype=torch.float32))
    ang = (mean / 100.0) * freqs * math.pi
    return torch.cat(
        [
            has,
            mean / 100.0,
            lo / 100.0,
            hi / 100.0,
            n.float() / MAX_CE_VALUES,
            stepped,
            pmz[..., None].float() / 1000.0,
            torch.sin(ang) * has,
            torch.cos(ang) * has,
        ],
        dim=-1,
    )


def _scan_pair_features(
    adduct: torch.Tensor, polarity: torch.Tensor, ce: torch.Tensor
) -> torch.Tensor:
    """NaN-safe pairwise scan features `(B_q, S, S, SCAN_PAIR_IN)` for breakdown-curve & cross-adduct bias."""
    known = torch.isfinite(ce) & (ce > 0.0)
    has = known.any(-1)  # (B_q, S)
    n = known.sum(-1).clamp(min=1)
    mean_ce = torch.where(known, ce, torch.zeros_like(ce)).sum(-1) / n  # (B_q, S)
    stepped = (known.sum(-1) > 1).float()  # (B_q, S)

    S = adduct.shape[1]
    eye = torch.eye(S, device=adduct.device, dtype=torch.float32)[None, :, :]
    same_add = (adduct[:, :, None] == adduct[:, None, :]).float()
    same_pol = (polarity[:, :, None] == polarity[:, None, :]).float()
    both_ce = (has[:, :, None] & has[:, None, :]).float()
    dce = torch.where(both_ce > 0, (mean_ce[:, :, None] - mean_ce[:, None, :]) / 100.0, 0.0).clamp(-3.0, 3.0)
    adce = dce.abs()
    st_i = stepped[:, :, None].expand(-1, S, S)
    st_j = stepped[:, None, :].expand(-1, S, S)
    return torch.stack([eye.expand_as(same_add), same_add, same_pol, dce, adce, both_ce, st_i, st_j], dim=-1)


class GraphAdapter(nn.Module):
    """Lightweight O(M) trainable Transformer adapter on top of frozen Graphormer token states `(rows, L, d_mol)`."""

    def __init__(self, d_mol: int, heads: int, layers: int = 1, ffn_mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.spd_bias = nn.Embedding(MAX_SPD + 2, heads)
        self.bond_bias = nn.Embedding(5, heads)
        self.virtual_bias = nn.Parameter(torch.zeros(2, heads))
        self.layers = nn.ModuleList(
            TransformerBlock(d_mol, heads, ffn_mult, dropout, qk_norm=True, zero_init=True, relu2=True)
            for _ in range(layers)
        )
        self.ln = nn.LayerNorm(d_mol)
        self._init_anchors: dict[str, torch.Tensor] = {}

    def load_from_omni(self, backbone) -> None:
        """Initialise adapter weights from the top layers of `omni-kin2`'s `MoleculeEncoder` and snapshot L2-SP anchors."""
        mol = backbone.structure.encoder.mol
        n_l = len(self.layers)
        if n_l > len(mol.layers):
            raise ValueError(f"GraphAdapter has {n_l} layers but backbone MoleculeEncoder has {len(mol.layers)}")
        with torch.no_grad():
            self.spd_bias.weight.copy_(mol.spd_bias.weight)
            self.bond_bias.weight.copy_(mol.bond_bias.weight)
            self.virtual_bias.copy_(mol.virtual_bias)
            for dst, src in zip(self.layers, mol.layers[-n_l:], strict=True):
                dst.load_state_dict(src.state_dict())
            self.ln.load_state_dict(mol.ln.state_dict())
        # Snapshot initial weights as non-persistent buffers for L2-SP regularisation against overfitting
        self._init_anchors = {}
        for name, p in self.named_parameters():
            buf_name = f"_l2sp_{name.replace('.', '_')}"
            self.register_buffer(buf_name, p.detach().clone(), persistent=False)
            self._init_anchors[name] = buf_name

    def l2_sp_loss(self) -> torch.Tensor:
        """Mean squared deviation from pretrained anchor weights (0 if not anchored)."""
        if not self._init_anchors:
            return self.virtual_bias.new_zeros(())
        tot = self.virtual_bias.new_zeros((), dtype=torch.float32)
        n_el = 0
        for name, p in self.named_parameters():
            buf_name = self._init_anchors.get(name)
            if buf_name is not None:
                p0 = getattr(self, buf_name)
                tot = tot + (p.float() - p0.float()).pow(2).sum()
                n_el += p.numel()
        return tot / max(n_el, 1)

    def _attention_bias(self, pair_code: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # Uses `bmm` (cuBLAS GEMM backward ~0.2ms) instead of `table[idx]` (3M-thread atomicAdd backward ~30ms!).
        rows, L, _ = pair_code.shape
        spd, bond = pair_code // N_BOND_CODES, pair_code % N_BOND_CODES
        zero = self.virtual_bias.new_zeros(1, self.heads)
        table = torch.cat([self.spd_bias.weight, self.virtual_bias, zero, self.bond_bias.weight, zero])
        codes = torch.arange(N_SPD_CODES + N_BOND_CODES, device=pair_code.device)[:, None, None]
        masked = spd == SPD_MASKED
        spd = torch.where(masked, SPD_SELF, spd)
        onehot = ((spd[:, None] == codes) | (bond[:, None] + N_SPD_CODES == codes)).to(dtype)
        bias = torch.bmm(table.T.to(dtype).expand(rows, -1, -1), onehot.flatten(2)).view(rows, self.heads, L, L)
        return bias.masked_fill(masked[:, None], -torch.inf)

    def forward(self, tok_h: torch.Tensor, pair_code: torch.Tensor) -> torch.Tensor:
        rows, L, _ = pair_code.shape
        x = tok_h.view(rows, L, -1)
        bias = self._attention_bias(pair_code, x.dtype)
        for layer in self.layers:
            x = layer(x, bias)
        return self.ln(x).view(rows * L, -1)


class FragAtomRowBinder(nn.Module):
    """Explicit Fragment-Subgraph-to-Atom Binding: projects adapted atom states to compact `d_bind=64`, pools inside
    & outside every fragment via fused `fragment_pool` (4x lower VRAM & 4x faster on 500k slots), aggregates to
    formula rows via `segment_pool`, and fuses into `row_state` (zero-init residual)."""

    def __init__(self, d_mol: int, d_row: int, pool_heads: int = 4, d_bind: int = 64):
        super().__init__()
        self.d_mol = d_mol
        self.d_bind = d_bind
        self.pool_heads = pool_heads
        self.in_proj = nn.Linear(d_mol, d_bind)
        self.atom_q = nn.Linear(d_bind, pool_heads)
        self.atom_v = nn.Linear(d_bind, d_bind)
        self.ln_in = nn.LayerNorm(d_bind)
        self.ln_out = nn.LayerNorm(d_bind)
        self.fuse = nn.Sequential(
            nn.Linear(2 * d_bind + N_ELEMENTS + 1, d_row),
            nn.GELU(),
            nn.Linear(d_row, d_row),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)
        self.output_layers: tuple[nn.Linear, ...] = (self.fuse[-1],)

    def forward(self, tok_h: torch.Tensor, bb: BackboneOut) -> torch.Tensor:
        """Return `(F_rows, d_row)` residual delta to add to `bb.row_state`."""
        dev = tok_h.device
        rows, L, _ = bb.pair_code.shape
        T = tok_h.shape[0]
        db = self.d_bind
        F_rows = bb.row_state.shape[0]
        assert bb.frag_lo is not None and bb.slot_formula is not None and bb.tok_kind is not None

        atom_mask = bb.tok_kind == 2
        act = tok_h.dtype
        h_atom = self.in_proj(tok_h) * atom_mask[:, None].to(act)
        sf = bb.slot_formula

        if tok_h.is_cuda:
            with torch.autocast(dev.type, enabled=False):
                hf = h_atom.float()
                base = 10.0 * torch.tanh(self.atom_q(hf) / 10.0)
                w = torch.exp(base) * atom_mask[:, None].float()
                val = self.atom_v(hf).view(T, self.pool_heads, db // self.pool_heads)
                wv = (w[..., None] * val).view(T, db)
                pooled = fragment_pool(
                    hf.view(rows, L, db),
                    w.view(rows, L, self.pool_heads),
                    wv.view(rows, L, db),
                    bb.frag_lo,
                    bb.frag_hi,
                    bb.frag_base,
                    bb.chunk_row,
                    bb.frag_mol,
                    bb.tok_mol,
                    bb.mol_atoms,
                    output_dtype=torch.float32,
                )  # (SL, 3*db): [mean_in, attn_in, mean_out]
            mean_in = pooled[:, :db]
            mean_out = pooled[:, 2 * db :]
        else:
            hf = h_atom.float()
            SL = bb.frag_lo.shape[0]
            C_chk = bb.chunk_row.shape[0]
            cl = SL // max(C_chk, 1)
            row_h = hf.view(rows, L, db)
            mol_sum = hf.new_zeros(bb.glob.shape[0], db).index_add_(0, bb.tok_mol.clamp(0, bb.glob.shape[0] - 1), hf)
            pos = torch.arange(L, device=dev)
            lo = bb.frag_lo.view(C_chk, cl, 1)
            hi = bb.frag_hi.view(C_chk, cl, 1)
            fb = bb.frag_base.view(C_chk, cl, 1)
            rel = pos[None, None, :] - fb
            in_lo = (rel >= 0) & (rel < 64) & (((lo >> rel.clamp(0, 63)) & 1) == 1)
            in_hi = (rel >= 64) & (rel < 128) & (((hi >> (rel - 64).clamp(0, 63)) & 1) == 1)
            member = (in_lo | in_hi) & atom_mask.view(rows, L)[bb.chunk_row][:, None, :]
            dense = member.float()
            sum_in = torch.bmm(dense, row_h[bb.chunk_row]).view(SL, db)
            n_in = dense.sum(-1).view(SL, 1)
            fm = bb.frag_mol.clamp(0, bb.glob.shape[0] - 1)
            n_out = (bb.mol_atoms[fm, None].float() - n_in).clamp(min=1.0)
            mean_in = sum_in / n_in.clamp(min=1.0)
            mean_out = (mol_sum[fm] - sum_in) / n_out

        # Pool slot-level (mean_in, mean_out) -> formula-row level via deterministic fp32 segment_pool
        with torch.autocast(dev.type, enabled=False):
            live_s = (sf >= 0) & (sf < F_rows)
            sf_safe = torch.where(live_s, sf, F_rows)
            pack = torch.cat([mean_in, mean_out, live_s[:, None].float()], dim=-1) * live_s[:, None].float()
            sums = segment_pool(pack, sf_safe, F_rows)  # (F_rows, 2*db + 1)
            cnt = sums[:, -1:].clamp(min=1.0)
            r_in = sums[:, :db] / cnt
            r_out = sums[:, db : 2 * db] / cnt
            fv = bb.formula_vec if bb.formula_vec is not None else torch.zeros((F_rows, N_ELEMENTS), device=dev)
            feat = torch.cat(
                [self.ln_in(r_in), self.ln_out(r_out), torch.log1p(fv.float().clamp(min=0.0)), torch.log1p(sums[:, -1:])],
                dim=-1,
            )
        return self.fuse(feat.to(act))


class RowContextBlock(nn.Module):
    """O(F_rows) Induced-Set Attention Block (ISAB) across each molecule's formula rows so competing cleavage
    pathways interact before Stream A edge reduction.

    Pools formula rows into `K_c=8` competition slots per molecule (`segment_pool`), runs multi-head slot
    self-attention per molecule `(M, K_c, d_row)`, and broadcasts a gated FiLM competition summary back to every
    formula row `(F, d_row)` in O(F * d_row) memory (~16 MB vs 1.5 GB for explicit `(F, K_c, H, hd)` cross-attn).
    """

    def __init__(self, d_row: int, heads: int = 4, n_slots: int = 8, dropout: float = 0.1):
        super().__init__()
        self.d_row = d_row
        self.heads = heads
        self.hd = d_row // heads
        self.n_slots = n_slots
        self.ln_in = nn.LayerNorm(d_row)
        self.to_slot_score = nn.Linear(d_row, n_slots)
        self.to_slot_val = nn.Linear(d_row, d_row)
        # Slot-to-slot self-attention per molecule (M, K_c, d_row)
        self.slot_ln = nn.LayerNorm(d_row)
        self.slot_qkv = nn.Linear(d_row, 3 * d_row)
        self.slot_out = nn.Linear(d_row, d_row)
        # Collapse refined K_c slots per molecule into (mol_add, mol_gate) and modulate per formula row
        self.slot_collapse = nn.Linear(n_slots * d_row, 2 * d_row)
        self.row_gate = nn.Linear(d_row, d_row)
        self.out_proj = nn.Linear(d_row, d_row)
        self.ln_f = nn.LayerNorm(d_row)
        self.ffn = nn.Sequential(nn.Linear(d_row, 2 * d_row), ReLU2(), nn.Dropout(dropout), nn.Linear(2 * d_row, d_row))
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)
        self.output_layers: tuple[nn.Linear, ...] = (self.out_proj, self.ffn[-1])

    def forward(
        self,
        row_h: torch.Tensor,
        formula_mol: torch.Tensor,
        n_mols: int,
        formula_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`row_h`: `(F, d_row)`, `formula_mol`: `(F,)` int64 in `[0, n_mols)`.

        CRITICAL: `gpumatch._rows` sets `formula_mol = 0` on all padding formula rows. `formula_valid` MUST mask
        out padding rows so they never pool into molecule 0 (which would break molecule-order permutation equivariance!).
        """
        dev = row_h.device
        F_rows, d = row_h.shape
        K_c, H, hd = self.n_slots, self.heads, self.hd
        valid = (formula_mol >= 0) & (formula_mol < n_mols)
        if formula_valid is not None:
            valid = valid & formula_valid.bool()
        fm_safe = torch.where(valid, formula_mol, n_mols)

        h_norm = self.ln_in(row_h)
        # 1. Pool formula rows into K_c molecule-level competition slots via deterministic fp32 segment_pool
        with torch.autocast(dev.type, enabled=False):
            hf = h_norm.float()
            s = 8.0 * torch.tanh(self.to_slot_score(hf) / 8.0)  # (F, K_c)
            w = torch.exp(s) * valid[:, None].float()  # (F, K_c)
            v = self.to_slot_val(hf)  # (F, d)
            wv = (w[:, :, None] * v[:, None, :]).reshape(F_rows, K_c * d)
            sums = segment_pool(torch.cat([wv, w], dim=-1), fm_safe, n_mols)  # (M, K_c*d + K_c)
            s_val = sums[:, : K_c * d].view(n_mols, K_c, d)
            s_den = sums[:, K_c * d :].clamp(min=1e-12).view(n_mols, K_c, 1)
            slots = (s_val / s_den).to(row_h.dtype)  # (M, K_c, d)

        # 2. Self-attention among the K_c competition slots per molecule (O(M * K_c^2), ~0.05 ms!)
        sn = self.slot_ln(slots)
        sq, sk, sv = self.slot_qkv(sn).view(n_mols, K_c, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
        sq, sk = F.rms_norm(sq, (hd,)), F.rms_norm(sk, (hd,))
        sa = F.scaled_dot_product_attention(sq, sk, sv).transpose(1, 2).reshape(n_mols, K_c, d)
        slots = slots + self.slot_out(sa)

        # 3. O(F * d) FiLM competition broadcast via F.embedding (radix-sorted backward, zero atomic contention!)
        mol_add, mol_scale = self.slot_collapse(slots.reshape(n_mols, K_c * d)).chunk(2, dim=-1)  # (M, d) each
        fm_idx = torch.where(valid, formula_mol, 0)
        ctx = F.embedding(fm_idx, mol_add) + torch.sigmoid(self.row_gate(h_norm)) * F.embedding(fm_idx, mol_scale)

        out = row_h + self.drop(self.out_proj(ctx)) * valid[:, None].to(row_h.dtype)
        out = out + self.drop(self.ffn(self.ln_f(out))) * valid[:, None].to(row_h.dtype)
        return out


def _ann_table_to_features(ann_table: torch.Tensor) -> torch.Tensor:
    """Convert compact `(N_ann, N_ANN + 2)` int16 annotation table into normalised float32 features `(N_ann, ANN_FEAT_DIM)`.

    Layout of `ann_table`:
      `0..E-1`: subformula `f`, `E..2E-1`: neutral loss `F - f`,
      `A_MATCHED`: peak matched (0/1), `A_MATCHES`: ambiguity count, `A_KIND`: 0 proton / 1 carrier / 2 precursor,
      `A_ERR`: peak mass error in 0.1 ppm,
      `N_ANN`: precursor matched (0/1), `N_ANN + 1`: precursor mass error in 0.1 ppm.
    """
    t = ann_table.float()
    f = t[:, :N_ELEMENTS].clamp(min=0.0)
    loss = t[:, N_ELEMENTS : 2 * N_ELEMENTS].clamp(min=0.0)
    matched = (t[:, A_MATCHED : A_MATCHED + 1] > 0).float()
    log_m = torch.log1p(t[:, A_MATCHES : A_MATCHES + 1].clamp(min=0.0)) / 4.0
    kind_idx = ann_table[:, A_KIND].long().clamp(0, 2)
    kind_oh = F.one_hot(kind_idx, 3).float() * matched
    err = (t[:, A_ERR : A_ERR + 1] / 200.0).clamp(-3.0, 3.0) * matched
    prec_m = (t[:, N_ANN : N_ANN + 1] > 0).float()
    prec_err = (t[:, N_ANN + 1 : N_ANN + 2] / 200.0).clamp(-3.0, 3.0) * prec_m
    return torch.cat(
        [
            torch.log1p(f) * matched,
            (f > 0).float() * matched,
            torch.log1p(loss) * matched,
            (loss > 0).float() * matched,
            matched,
            log_m,
            kind_oh,
            err,
            prec_m,
            prec_err,
        ],
        dim=-1,
    )


class MassRoPE(nn.Module):
    """Exact float64-phase-table Mass-Difference RoPE (reusing `casmi.omni.query`'s precision construction)."""

    def __init__(self, heads: int, hd: int):
        super().__init__()
        if hd % 4 != 0:
            raise ValueError(f"head dim {hd} must be divisible by 4 for MassRoPE")
        freqs = rotary_freqs(heads, hd // 4)
        self.register_buffer("cycles", (freqs.reshape(-1).double() / (2 * math.pi)).float(), persistent=False)
        self.register_buffer("phase", phase_table(freqs), persistent=False)
        for k, t in rotary_tables(heads, hd).items():
            self.register_buffer(f"rot_{k}", t, persistent=False)
        self.heads = heads
        self.hd = hd

    def angles(self, mz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(cos, sin)` of shape `(B, H, P, hd)` for `mz` `(B, P)` float64/float32."""
        B, P = mz.shape
        H, hd = self.heads, self.hd
        m = mz.clamp(min=0.0, max=float(PHASE_MASSES - 1))
        k = m.floor().long().clamp(0, PHASE_MASSES - 1)
        frac = (m - k.to(m.dtype)).float()
        # (B, P, H * pairs)
        ph = self.phase[k] + frac[..., None] * self.cycles[None, None, :]
        ang = (2.0 * math.pi) * torch.remainder(ph, 1.0)
        ang = ang.view(B, P, H, hd // 4).permute(0, 2, 1, 3)  # (B, H, P, pairs)
        c = torch.cos(ang)[..., self.rot_pair]
        s = torch.sin(ang)[..., self.rot_pair]
        cos = torch.where(self.rot_rotated, c, 1.0)
        sin = torch.where(self.rot_rotated, s * self.rot_sign, 0.0)
        return cos, sin

    def apply(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply pairwise rotation to `x` `(B, H, P, hd)`."""
        xf = x.float()
        swapped = xf.index_select(-1, self.rot_swap)
        return (xf * cos + swapped * sin).to(x.dtype)


def _can_flex(x: torch.Tensor) -> bool:
    """FlexAttention requires CUDA SM80+ (Ampere/Hopper/Blackwell); SM75 (Kaggle T4) uses exact SDPA fallback."""
    if not x.is_cuda:
        return False
    return torch.cuda.get_device_capability(x.device)[0] >= 8


def _neg_mask(dtype: torch.dtype) -> float:
    """Safe large negative mask value that never overflows fp16 (max 65504) while remaining exact in fp32/bf16."""
    return -1e4 if dtype == torch.float16 else -1e9


@torch.compile(dynamic=True)
def _compiled_flex_peak(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    scan_idx: torch.Tensor,
    scan_bias: torch.Tensor,
    q_of_b: torch.Tensor,
) -> torch.Tensor:
    sb = scan_bias.to(torch.float32)
    si = scan_idx.to(torch.int32)
    qb_map = q_of_b.to(torch.int32)

    def score_mod(score, b, h, q_idx, kv_idx):
        qb = qb_map[b]
        sq = si[qb, q_idx]
        sk = si[qb, kv_idx]
        ok = valid[qb, kv_idx]
        keep = ok | (q_idx == kv_idx)
        return torch.where(keep, score + sb[qb, h, sq, sk], float("-inf"))

    return flex_attention(q, k, v, score_mod=score_mod)


@torch.compile(dynamic=True)
def _compiled_flex_atom(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    av_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    def score_mod(score, b, h, q_idx, kv_idx):
        ok = av_c[b, kv_idx] | (kv_idx == 0)
        # FlexAttention can lower the modifier in the autocast dtype, which
        # need not match the Q tensor's dtype when the closure is made.
        return torch.where(ok, score, float("-inf"))

    return flex_attention(q, k, v, score_mod=score_mod, return_lse=True)


@torch.compile(dynamic=True)
def _compiled_flex_atom_masked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    av_c: torch.Tensor,
    frag_prob: torch.Tensor,  # (N, P, A) fp16/fp32 in [0, 1]
    peak_has: torch.Tensor,  # (N, P) bool
    a_in: torch.Tensor,  # (H,) float32
    a_loss: torch.Tensor,  # (H,) float32
) -> tuple[torch.Tensor, torch.Tensor]:
    ai = a_in.to(torch.float32)
    al = a_loss.to(torch.float32)
    shard_bias = torch.is_grad_enabled() and (a_in.requires_grad or a_loss.requires_grad)
    if shard_bias:
        # FlexAttention scatters each score modifier VJP into its captured
        # buffers. Shard by candidate and peak so each destination receives
        # one atom sequence of contributions. ExpandBackward reduces the
        # shards to the original learned head parameters in FP32.
        bias_shape = (q.shape[0], q.shape[1], q.shape[2])
        ai = ai[None, :, None].expand(bias_shape).contiguous()
        al = al[None, :, None].expand(bias_shape).contiguous()

    def score_mod(score, b, h, q_idx, kv_idx):
        ok = av_c[b, kv_idx] | (kv_idx == 0)
        p_in = frag_prob[b, q_idx, kv_idx].to(score.dtype)
        expl = peak_has[b, q_idx] & (kv_idx > 0)
        if shard_bias:
            add_in, add_loss = ai[b, h, q_idx], al[b, h, q_idx]
        else:
            add_in, add_loss = ai[h], al[h]
        fb = torch.where(expl, add_in.to(score.dtype) * p_in + add_loss.to(score.dtype) * (1.0 - p_in), 0.0)
        return torch.where(ok, score + fb, float("-inf"))

    return flex_attention(q, k, v, score_mod=score_mod, return_lse=True)


@torch.compile(dynamic=True)
def _compiled_flex_cand(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_ok: torch.Tensor,
    struct_bias: torch.Tensor,
    q_of_b: torch.Tensor,
) -> torch.Tensor:
    sb = struct_bias.to(torch.float32)
    qb_map = q_of_b.to(torch.int32)

    def score_mod(score, b, h, q_idx, kv_idx):
        qb = qb_map[b]
        ok = kv_ok[qb, q_idx, kv_idx]
        return torch.where(ok, score + sb[qb, h, q_idx, kv_idx], float("-inf"))

    return flex_attention(q, k, v, score_mod=score_mod)


def _peak_attention_with_scan_bias(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    scan_idx: torch.Tensor,
    scan_bias: torch.Tensor,
    *,
    repeat_k: int = 1,
) -> torch.Tensor:
    """Multi-head peak attention `(N, H, P, hd)` with pairwise scan bias `(B_q, H, S, S)` and valid mask `(B_q, P)`.

    - For `Q_bag` (`repeat_k == 1`, small `B_q <= 16`, differentiable `scan_bias`): uses exact masked SDPA directly
      (only ~4 MB, zero Dynamo compiles, zero `requires_grad` guard clashes with `AxialLayer`).
    - For `AxialLayer` (`repeat_k > 1`, large `B_q * K`, detached `scan_bias`): uses compiled fused `flex_attention`
      on CUDA when `P >= 16` (zero `(B_q*K, H, P, P)` materialisation).
    """
    N, H, P, hd = q.shape
    B_q = valid.shape[0]
    if _can_flex(q) and P >= 16 and repeat_k > 1:
        q_of_b = torch.arange(N, device=q.device, dtype=torch.int32) // repeat_k
        out = _compiled_flex_peak(q, k, v, valid, scan_idx, scan_bias.detach(), q_of_b)
        v_mask = valid.repeat_interleave(repeat_k, dim=0)
        return out * v_mask[:, None, :, None].to(out.dtype)

    # Exact dense SDPA (Q_bag with repeat_k == 1, CPU unit tests, SM75 T4 fallback, or P < 16)
    idx_i = scan_idx[:, None, :, None].expand(B_q, H, P, P)
    idx_j = scan_idx[:, None, None, :].expand(B_q, H, P, P)
    flat_sb = scan_bias.reshape(B_q * H, -1)
    S = scan_bias.shape[-1]
    pair_idx = (idx_i * S + idx_j).reshape(B_q * H, P * P)
    bias = flat_sb.gather(1, pair_idx).view(B_q, H, P, P).to(q.dtype)
    eye = torch.eye(P, device=q.device, dtype=torch.bool)[None, None, :, :]
    allowed = valid[:, None, None, :] | eye
    bias = bias.masked_fill(~allowed, _neg_mask(q.dtype))
    if B_q == 1 and repeat_k > 128:
        # A wide serving unit shares one query bias across all candidates.
        bias = bias.expand(repeat_k, -1, -1, -1)
    elif repeat_k > 1:
        bias = bias.repeat_interleave(repeat_k, dim=0)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    v_mask = valid.repeat_interleave(repeat_k, dim=0) if repeat_k > 1 else valid
    return out * v_mask[:, None, :, None].to(out.dtype)


class PeakAttnBlock(nn.Module):
    """Pre-norm peak self-attention block with Mass-Diff RoPE + scan-relation bias + ReLU^2 FFN."""

    def __init__(self, d: int, heads: int, ffn_mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), ReLU2(), nn.Dropout(dropout), nn.Linear(ffn_mult * d, d))
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        rope: MassRoPE,
        cos: torch.Tensor,
        sin: torch.Tensor,
        valid: torch.Tensor,
        scan_idx: torch.Tensor,
        scan_bias: torch.Tensor,
        *,
        repeat_k: int = 1,
        precomputed_attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N, P, d = x.shape
        H, hd = self.heads, self.hd
        q, k, v = self.qkv(self.ln1(x)).view(N, P, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))
        if repeat_k > 1:
            cos_r = cos.repeat_interleave(repeat_k, dim=0)
            sin_r = sin.repeat_interleave(repeat_k, dim=0)
        else:
            cos_r, sin_r = cos, sin
        q = rope.apply(q, cos_r, sin_r)
        k = rope.apply(k, cos_r, sin_r)
        if precomputed_attn_bias is not None and repeat_k == 1:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=precomputed_attn_bias.to(q.dtype))
            a = a * valid[:, None, :, None].to(a.dtype)
        else:
            a = _peak_attention_with_scan_bias(q, k, v, valid, scan_idx, scan_bias, repeat_k=repeat_k)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(N, P, d)))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


def _compact_candidate_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, context: torch.Tensor, context_size: int,
    struct_bias: torch.Tensor | None,
) -> torch.Tensor:
    """Exact per-peak attention over the shared hard context and one distinct self key."""
    bags, width = context.shape
    _, heads, _, hd = q.shape
    mask_dtype = q.dtype
    device_type = q.device.type
    if torch.is_autocast_enabled(device_type) and q.dtype != torch.float64:
        # Native SDPA casts its inputs even when autocast keeps RMSNorm in fp32.
        amp = torch.get_autocast_dtype(device_type)
        q, k, v = q.to(amp), k.to(amp), v.to(amp)
    q, k, v = (x.reshape(bags, -1, heads, width, hd) for x in (q, k, v))
    cols = torch.arange(width, device=q.device)
    # Stable column order follows the original softmax. Missing context slots are masked.
    indices = torch.where(context, cols, width).topk(context_size, largest=False).values
    safe = indices.clamp_max(width - 1)
    gather = safe[:, None, None, :, None].expand(bags, q.size(1), heads, context_size, hd)
    dtype = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    scale = hd ** -0.5
    with torch.autocast(device_type, enabled=False):
        q_scaled = q.to(dtype) * scale
        scores = q_scaled @ k.gather(-2, gather).to(dtype).transpose(-2, -1)
        own = (q_scaled * k.to(dtype)).sum(-1, keepdim=True)
        if struct_bias is not None:
            bias = struct_bias.to(mask_dtype).to(q.dtype)
            selected = bias.gather(-1, safe[:, None, None, :].expand(bags, heads, width, context_size))
            scores += selected[:, None]
            own += bias.diagonal(dim1=-2, dim2=-1)[:, None, :, :, None]
        scores.masked_fill_(indices[:, None, None, None, :] == width, -torch.inf)
        own.masked_fill_(context[:, None, None, :, None], -torch.inf)
        weights = torch.cat((scores, own), dim=-1).softmax(-1)
        out = weights[..., :-1] @ v.gather(-2, gather).to(dtype)
        out += weights[..., -1:] * v.to(dtype)
    return out.reshape(-1, heads, width, hd).to(v.dtype)


class CandComparativeBlock(nn.Module):
    """Permutation-equivariant candidate-axis comparative self-attention block at every peak `p` (or post-pool).

    Keys and values are masked to `ctx_mask` (the unit-shared hard rival context, `K_ctx <= 32`) PLUS self,
    so easy uniform tail decoys NEVER pollute the comparative attention reference distribution!
    When `struct_bias` `(B_q, H, K, K)` is passed:
      - At peak level (`has_p=True`) on CUDA: uses fused O(1)-memory `_compiled_flex_cand` with detached `struct_bias`
        (avoids 5D math-SDPA fallback & 160-way atomic-add backward storm!).
      - At post-pool (`has_p=False`, `P=1`): uses exact differentiable SDPA so `struct_bias_mlp` & `cand_struct_proj`
        train cleanly with zero contention (exact same pattern as `scan_pair_mlp` in `Q_bag` vs `AxialLayer`).
    """

    def __init__(self, d: int, heads: int, dropout: float = 0.0, *, context_size: int | None = None):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.context_size = context_size
        self.ln = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        x: torch.Tensor,  # (B_q, K, ..., d) where ... is P or empty
        cand_valid: torch.Tensor,  # (B_q, K) bool
        ctx_mask: torch.Tensor,  # (B_q, K) bool
        struct_bias: torch.Tensor | None = None,  # optional (B_q, H, K, K) pairwise structure similarity bias
    ) -> torch.Tensor:
        has_p = x.dim() == 4
        H, hd = self.heads, self.hd
        if has_p:
            B_q, K, P, d = x.shape
            h = self.ln(x).permute(0, 2, 1, 3).reshape(B_q * P, K, d)
        else:
            B_q, K, d = x.shape
            P = 1
            h = self.ln(x)

        q, k, v = self.qkv(h).view(B_q * P, K, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)  # (B_q*P, H, K, hd)
        q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))

        context = ctx_mask & cand_valid
        use_flex = has_p and struct_bias is not None and K >= 16 and _can_flex(x)
        if (has_p and K > 128 and not self.training and not use_flex
                and self.context_size is not None and 0 < self.context_size < K):
            a = _compact_candidate_attention(q, k, v, context, self.context_size, struct_bias)
        else:
            eye = torch.eye(K, device=x.device, dtype=torch.bool)[None, :, :]
            kv_ok = context[:, None, :] | eye  # (B_q, K, K)
            if use_flex:
                q_of_b = torch.arange(B_q * P, device=x.device, dtype=torch.int32) // P
                a = _compiled_flex_cand(q, k, v, kv_ok, struct_bias.detach(), q_of_b)
            else:
                attn_mask = kv_ok[:, None]
                if struct_bias is not None:
                    attn_mask = struct_bias.to(q.dtype).masked_fill(~attn_mask, _neg_mask(q.dtype))
                if has_p:
                    attn_mask = attn_mask.repeat_interleave(P, dim=0)
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        out = self.drop(self.out(a.transpose(1, 2).reshape(B_q * P, K, d)))
        if has_p:
            out = out.view(B_q, P, K, d).permute(0, 2, 1, 3)
            return x + out * cand_valid[:, :, None, None].to(x.dtype)
        return x + out * cand_valid[:, :, None].to(x.dtype)


class AxialLayer(nn.Module):
    """One IsoFormer axial layer: Peak-axis self-attention -> [Candidate-axis comparative] -> [Peak->Atom refresh] -> FFN."""

    def __init__(
        self,
        d: int,
        heads: int,
        ffn_mult: int,
        comparative: bool,
        dropout: float,
        *,
        d_mol: int = 0,
        cross_heads: int = 0,
        axial_peak_atom: bool = False,
    ):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.ln_p = nn.LayerNorm(d)
        self.qkv_p = nn.Linear(d, 3 * d)
        self.out_p = nn.Linear(d, d)
        self.cand = CandComparativeBlock(d, heads, dropout) if comparative else None
        self.atom_cross = (
            PeakAtomCross(d, d_mol, cross_heads or heads, zero_init_lse=True)
            if axial_peak_atom
            else None
        )
        self.ln_f = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), ReLU2(), nn.Dropout(dropout), nn.Linear(ffn_mult * d, d))
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.out_p.weight)
        nn.init.zeros_(self.out_p.bias)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(
        self,
        h: torch.Tensor,  # (B_q, K, P, d)
        rope: MassRoPE,
        cos_r: torch.Tensor,  # (B_q, H, P, hd) for fused training, otherwise (B_q * K, H, P, hd)
        sin_r: torch.Tensor,  # (B_q * K, H, P, hd)
        peak_valid: torch.Tensor,  # (B_q, P)
        scan_idx: torch.Tensor,  # (B_q, P)
        scan_bias: torch.Tensor,  # (B_q, H, S, S)
        cand_valid: torch.Tensor,  # (B_q, K)
        ctx_mask: torch.Tensor,  # (B_q, K)
        struct_bias: torch.Tensor | None = None,  # optional (B_q, H, K, K)
        mol_tokens: torch.Tensor | None = None,
        mol_valid: torch.Tensor | None = None,
        mol_n_tok: torch.Tensor | None = None,
        cand_mol: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B_q, K, P, d = h.shape
        H, hd = self.heads, self.hd
        x = h.reshape(B_q * K, P, d)
        q, k, v = self.qkv_p(self.ln_p(x)).view(B_q * K, P, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))
        if cos_r.shape[0] != q.shape[0]:
            q = axial_rotate(q, cos_r, sin_r, K)
            k = axial_rotate(k, cos_r, sin_r, K)
        else:
            q = rope.apply(q, cos_r, sin_r)
            k = rope.apply(k, cos_r, sin_r)
        a = _peak_attention_with_scan_bias(q, k, v, peak_valid, scan_idx, scan_bias, repeat_k=K)
        h = h + self.drop(self.out_p(a.transpose(1, 2).reshape(B_q, K, P, d)))
        if self.cand is not None:
            h = self.cand(h, cand_valid, ctx_mask, struct_bias=struct_bias)
        if self.atom_cross is not None and mol_tokens is not None:
            h = h + self.drop(self.atom_cross(h, mol_tokens, mol_valid, mol_n_tok, cand_mol, cand_valid))
        h = h + self.drop(self.ffn(self.ln_f(h)))
        return h * (cand_valid[:, :, None, None] & peak_valid[:, None, :, None]).to(h.dtype)


class PeakAtomCross(nn.Module):
    """Stream B: Peak->Atom cross-attention over `[glob, atom_1..atom_A]` with exact size-normalised `atom_lse`.

    Projects K, V ONCE per distinct batch molecule (`O(M)`), then attends from either shared `(B_q, P, d)`
    or candidate-conditioned `(B_q, K, P, d)` peak queries to each candidate's molecule `[glob, atoms]`
    using fused `flex_attention(..., return_lse=True)` on CUDA.
    """

    def __init__(
        self, d_model: int, d_mol: int, heads: int, *, zero_init_lse: bool = False,
        frag_atom_mask: bool = False, frag_atom_mask_soft: bool = False,
    ):
        super().__init__()
        if d_model % heads != 0:
            raise ValueError(f"d_model {d_model} not divisible by cross_heads {heads}")
        self.d_model = d_model
        self.heads = heads
        self.hd = d_model // heads
        self.q_ln = nn.LayerNorm(d_model)
        self.kv_ln = nn.LayerNorm(d_mol)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_mol, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.lse_proj = nn.Linear(heads, d_model)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        if zero_init_lse:
            nn.init.zeros_(self.lse_proj.weight)
            nn.init.zeros_(self.lse_proj.bias)
        if frag_atom_mask:
            in_init = torch.zeros(heads)
            loss_init = torch.zeros(heads)
            q1 = max(1, heads // 4)
            q2 = max(q1, heads // 2)
            q3 = max(q2, (3 * heads) // 4)
            if frag_atom_mask_soft:
                # Soft head bank: 1/4 soft ion, 1/4 soft neutral-loss, 1/2 free global (protects heavy NPs)
                in_init[:q1], loss_init[:q1] = 1.5, -1.5
                in_init[q1:q2], loss_init[q1:q2] = -1.0, 1.5
            else:
                # Multi-head physics head bank init: [strict ion, soft ion, strict neutral-loss, free global]
                in_init[:q1], loss_init[:q1] = 3.0, -3.0
                in_init[q1:q2], loss_init[q1:q2] = 1.5, -0.5
                in_init[q2:q3], loss_init[q2:q3] = -2.0, 3.0
            self.frag_in_bias = nn.Parameter(in_init)
            self.frag_loss_bias = nn.Parameter(loss_init)
        else:
            self.frag_in_bias = None
            self.frag_loss_bias = None

    def forward(
        self,
        q_peak: torch.Tensor,  # (B_q, P, d) or (B_q, K, P, d)
        mol_tokens: torch.Tensor,  # (M, A_batch, d_mol)
        mol_valid: torch.Tensor,  # (M, A_batch) bool
        mol_n_tokens: torch.Tensor,  # (M,) float32 = n_atoms + 1
        cand_mol: torch.Tensor,  # (B_q, K) int64
        cand_valid: torch.Tensor,  # (B_q, K) bool
        *,
        frag_prob: torch.Tensor | None = None,  # optional (B_q, K, P, A_batch) in [0, 1]
        peak_has: torch.Tensor | None = None,  # optional (B_q, K, P) bool
    ) -> torch.Tensor:
        K = cand_mol.shape[1]
        M, A, _ = mol_tokens.shape
        H, hd = self.heads, self.hd

        # O(M) projection for molecules
        kv = self.kv_proj(self.kv_ln(mol_tokens)).view(M, A, 2, H, hd).permute(2, 0, 3, 1, 4)
        k_mol, v_mol = kv[0], kv[1]  # (M, H, A, hd)
        k_mol = F.rms_norm(k_mol, (hd,))

        if q_peak.dim() == 3:
            B_q, P, d = q_peak.shape
            q = self.q_proj(self.q_ln(q_peak)).view(B_q, P, H, hd).permute(0, 2, 1, 3)  # (B_q, H, P, hd)
            q = F.rms_norm(q, (hd,))
            q_c = q.repeat_interleave(K, dim=0)  # (B_q * K, H, P, hd)
        else:
            B_q, _, P, d = q_peak.shape
            q_c = self.q_proj(self.q_ln(q_peak)).view(B_q * K, P, H, hd).permute(0, 2, 1, 3)  # (B_q*K, H, P, hd)
            q_c = F.rms_norm(q_c, (hd,))

        cm = cand_mol.clamp(0, M - 1).reshape(-1)  # (B_q * K,)
        k_c = k_mol.index_select(0, cm)  # (B_q * K, H, A, hd)
        v_c = v_mol.index_select(0, cm)
        av_c = mol_valid.index_select(0, cm)  # (B_q * K, A)
        n_tok_c = mol_n_tokens.index_select(0, cm).clamp(min=1.0)  # (B_q * K,)

        use_fmask = (
            self.frag_in_bias is not None
            and self.frag_loss_bias is not None
            and frag_prob is not None
            and peak_has is not None
        )
        if _can_flex(q_c) and P >= 16 and A >= 16:
            # Compiled FlexAttention gives fused O(1)-memory cross-attn AND exact per-head LSE!
            if use_fmask:
                out, lse = _compiled_flex_atom_masked(
                    q_c, k_c, v_c, av_c,
                    frag_prob.reshape(B_q * K, P, A), peak_has.reshape(B_q * K, P),
                    self.frag_in_bias, self.frag_loss_bias,
                )
            else:
                out, lse = _compiled_flex_atom(q_c, k_c, v_c, av_c)
            # lse: (B_q * K, H, P) float32 -> size-normalise by log(n_atoms + 1)
            lse_norm = (lse.float() - torch.log(n_tok_c)[:, None, None]).clamp(-10.0, 10.0)
            lse_feat = lse_norm.permute(0, 2, 1).view(B_q, K, P, H)
            h_atom = out.transpose(1, 2).reshape(B_q, K, P, d)
        else:
            # Exact dense path (SM75 T4 fallback, CPU unit tests, or tiny P/A); keep logits/LSE in fp32 under fp16 autocast
            with torch.autocast(q_c.device.type, enabled=False):
                scale = 1.0 / math.sqrt(hd)
                logits = torch.matmul(q_c.float(), k_c.float().transpose(-1, -2)) * scale  # (N, H, P, A)
                if use_fmask:
                    fp_flat = frag_prob.reshape(B_q * K, 1, P, A).float()
                    expl = peak_has.reshape(B_q * K, 1, P, 1) & (torch.arange(A, device=q_c.device)[None, None, None, :] > 0)
                    ai = self.frag_in_bias.float()[None, :, None, None]
                    al = self.frag_loss_bias.float()[None, :, None, None]
                    logits = logits + torch.where(expl, ai * fp_flat + al * (1.0 - fp_flat), 0.0)
                keep = av_c[:, None, None, :] | (torch.arange(A, device=q_c.device)[None, None, None, :] == 0)
                logits = logits.masked_fill(~keep, -1e9)
                lse = torch.logsumexp(logits, dim=-1)  # (N, H, P)
                attn = torch.softmax(logits, dim=-1)
                out = torch.matmul(attn, v_c.float()).to(q_c.dtype)
                lse_norm = (lse - torch.log(n_tok_c)[:, None, None]).clamp(-10.0, 10.0)
                lse_feat = lse_norm.permute(0, 2, 1).view(B_q, K, P, H)
                h_atom = out.transpose(1, 2).reshape(B_q, K, P, d)

        combined = self.out_proj(h_atom) + self.lse_proj(lse_feat.to(h_atom.dtype))
        return combined * cand_valid[:, :, None, None].to(h_atom.dtype)


class IsoFormer(nn.Module):
    """Unified Multi-Scan Dual-Grounded Axial Comparative Cross-Encoder."""

    def __init__(self, cfg: IsoFormerConfig):
        super().__init__()
        self.cfg = cfg
        d, H = cfg.d_model, cfg.n_heads
        if d % H != 0:
            raise ValueError(f"d_model {d} must be divisible by n_heads {H}")
        if cfg.library_separate_alignments and not cfg.library_analog:
            raise ValueError("separate library alignments require the library evidence head")
        if cfg.library_donor_readout and not cfg.library_analog:
            raise ValueError("library donor readout requires the library evidence head")
        if cfg.library_flash_analog and not cfg.library_donor_readout:
            raise ValueError("Flash analog evidence requires library donor readout")
        if cfg.library_direct_logit and not cfg.library_donor_readout:
            raise ValueError("direct library logit readout requires library donor readout")
        if cfg.library_topology and not cfg.library_flash_analog:
            raise ValueError("library topology requires Flash analog evidence")
        if cfg.library_route_events not in ("none", "detach", "live"):
            raise ValueError("library route events require one of none, detach, or live")
        if cfg.library_route_events != "none" and not cfg.library_topology:
            raise ValueError("library route events require native library topology")

        # 1. O(M) Graph Adapter on frozen omni-kin2 Graphormer states
        self.graph_adapter = (
            GraphAdapter(
                cfg.d_mol,
                cfg.graph_adapter_heads,
                cfg.graph_adapter_layers,
                ffn_mult=cfg.graph_adapter_ffn_mult,
                dropout=cfg.dropout,
            )
            if cfg.graph_adapter_layers > 0
            else None
        )
        # Stage 2 O(M)/O(F) fragment-atom binding and per-molecule cross-fragment competition
        self.frag_row_binder = FragAtomRowBinder(cfg.d_mol, cfg.d_row, pool_heads=4, d_bind=64) if cfg.frag_atom_bind else None
        self.row_context = RowContextBlock(cfg.d_row, heads=4, n_slots=8, dropout=cfg.dropout) if cfg.row_context else None

        # 2. Candidate-independent Multi-Scan Peak Trunk Q_bag (physics-only: NO library, NO domain!)
        dq = cfg.d_q if cfg.d_q > 0 else d
        Hq = cfg.q_heads if cfg.q_heads > 0 else H
        q_ffn = cfg.q_ffn_mult if cfg.q_ffn_mult > 0 else cfg.ffn_mult
        if dq % Hq != 0:
            raise ValueError(f"d_q {dq} must be divisible by q_heads {Hq}")
        self.d_q = dq
        self.q_heads = Hq
        nf = cfg.n_fourier
        peak_in_dim = (4 * nf + 3) if cfg.q_strip_density else (4 * nf + 6)
        self.mz_fourier = Fourier(nf, lo=1e-3, hi=2000.0)
        self.loss_fourier = Fourier(nf, lo=1e-3, hi=2000.0)
        self.adduct_emb = nn.Embedding(cfg.n_adducts + 1, dq)
        self.pol_emb = nn.Embedding(2, dq)
        self.ce_mlp = nn.Sequential(nn.Linear(7 + 16, dq), nn.GELU(), nn.Linear(dq, dq))
        if cfg.q_peak_mlp:
            self.peak_in: nn.Module = nn.Sequential(nn.Linear(peak_in_dim, dq), nn.GELU(), nn.Linear(dq, dq))
        else:
            self.peak_in = nn.Linear(peak_in_dim, dq)
        self.scan_pair_mlp = nn.Sequential(
            nn.Linear(SCAN_PAIR_IN, 24), nn.GELU(), nn.Linear(24, Hq)
        )
        if cfg.spec_energy_physics:
            self.peak_energy_proj = nn.Sequential(nn.Linear(4, dq // 2), nn.GELU(), nn.Linear(dq // 2, dq))
            self.scan_pair_energy_mlp = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, Hq))
            self.scan_tok_energy_proj = nn.Sequential(nn.Linear(4, d // 2), nn.GELU(), nn.Linear(d // 2, d // 2))
            for mod in (self.peak_energy_proj, self.scan_pair_energy_mlp, self.scan_tok_energy_proj):
                nn.init.zeros_(mod[-1].weight)
                nn.init.zeros_(mod[-1].bias)
        else:
            self.peak_energy_proj = None
            self.scan_pair_energy_mlp = None
            self.scan_tok_energy_proj = None
        self.rope = MassRoPE(H, d // H)
        self.q_rope = self.rope if (dq == d and Hq == H) else MassRoPE(Hq, dq // Hq)
        self.q_blocks = nn.ModuleList(
            PeakAttnBlock(dq, Hq, q_ffn, cfg.dropout) for _ in range(cfg.q_layers)
        )
        self.q_ln = nn.LayerNorm(dq)
        if dq != d:
            self.q_to_model: nn.Linear | None = nn.Linear(dq, d)
            self.q_cond_to_model: nn.Linear | None = nn.Linear(dq, d)
        else:
            self.q_to_model = None
            self.q_cond_to_model = None
        if Hq != H:
            self.ax_scan_pair_proj: nn.Linear | None = nn.Linear(Hq, H, bias=False)
        else:
            self.ax_scan_pair_proj = None

        # Candidate-independent scan weighting (rho_scan over ALL scans) and query-only ll gate w_ll(q)
        self.scan_tok_mlp = nn.Sequential(
            nn.Linear(d + 2, d // 2), nn.GELU(), nn.Linear(d // 2, d // 2)
        )
        self.rho_head = nn.Linear(d // 2 + d, 1)
        self.w_ll_head = nn.Sequential(nn.Linear(d + 2, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        nn.init.zeros_(self.rho_head.weight)
        nn.init.zeros_(self.rho_head.bias)
        nn.init.zeros_(self.w_ll_head[-1].weight)
        nn.init.zeros_(self.w_ll_head[-1].bias)

        # 3. Stream A: exact fragment-kinetics edge reduction (compact d_edge=64 on real edges only -> 25x less VRAM!)
        d_edge = 64
        self.d_edge = d_edge
        self.edge_row = nn.Linear(cfg.d_row, d_edge)
        self.edge_in = nn.Linear(EDGE_SCALARS + ISO_ORDERS * ITEMS, d_edge, bias=False)
        self.edge_mix = nn.Linear(d_edge, d_edge)
        self.edge_to_d = nn.Linear(d_edge, d, bias=False)
        self.edge_q = nn.Linear(d, d, bias=False)
        self.peak_psi = nn.Linear(PEAK_SCALARS, d, bias=False)
        self.comp_proj = nn.Linear(COMP_SCALARS, d, bias=False) if cfg.comparative else None

        # 4. Stream B: Peak->Atom cross-attention with size-normalised atom_lse + optional fragment-atom mask & subformula ann
        self.peak_atom = PeakAtomCross(
            d, cfg.d_mol, cfg.cross_heads,
            frag_atom_mask=cfg.frag_atom_mask, frag_atom_mask_soft=cfg.frag_atom_mask_soft,
        )
        self.ann_proj = (
            nn.Sequential(nn.Linear(ANN_FEAT_DIM, d), nn.GELU(), nn.Linear(d, d))
            if cfg.use_subformula_ann
            else None
        )
        if self.ann_proj is not None:
            nn.init.zeros_(self.ann_proj[-1].weight)
            nn.init.zeros_(self.ann_proj[-1].bias)
        self.cell_q = nn.Linear(d, d)
        self.cell_ln = nn.LayerNorm(d)

        # 5. Axial Comparative Stack
        use_sb = cfg.comparative and cfg.cand_struct_bias
        self.cand_struct_proj = nn.Linear(cfg.d_mol, 64, bias=False) if use_sb else None
        self.struct_bias_mlp = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, H)) if use_sb else None
        if self.struct_bias_mlp is not None:
            nn.init.zeros_(self.struct_bias_mlp[-1].weight)
            nn.init.zeros_(self.struct_bias_mlp[-1].bias)
        self.same_formula_bias = nn.Linear(1, H, bias=False) if (use_sb and cfg.use_fit_summary) else None
        if self.same_formula_bias is not None:
            nn.init.zeros_(self.same_formula_bias.weight)
        self.ax_layers = nn.ModuleList(
            AxialLayer(
                d,
                H,
                cfg.ffn_mult,
                cfg.comparative,
                cfg.dropout,
                d_mol=cfg.d_mol,
                cross_heads=cfg.cross_heads,
                axial_peak_atom=cfg.axial_peak_atom,
            )
            for _ in range(cfg.ax_layers)
        )
        self.ax_ln = nn.LayerNorm(d)

        # 6. Scan-aware + Peak-aware Readout (fp32)
        self.pool_attn = nn.Linear(d, H, bias=False)
        self.pool_attn_w = nn.Parameter(torch.zeros(H))
        self.pool_val = nn.Linear(d, d)
        self.scan_score = nn.Linear(d, d // 2)
        self.post_pool_proj = nn.Linear(d + 3 * (d // 2), d)
        # Stage 3 additive zero-init heads (100% Stage 2 warm-start parity at step 0!)
        self.fit_summary_proj = (
            nn.Sequential(nn.Linear(6, d // 2), nn.GELU(), nn.Linear(d // 2, d)) if cfg.use_fit_summary else None
        )
        if self.fit_summary_proj is not None:
            nn.init.zeros_(self.fit_summary_proj[-1].weight)
            nn.init.zeros_(self.fit_summary_proj[-1].bias)
        self.ev_proj = (
            nn.Sequential(nn.Linear(3 * cfg.n_ev_channels, d // 2), nn.GELU(), nn.Linear(d // 2, d))
            if cfg.use_cand_ev
            else None
        )
        if self.ev_proj is not None:
            nn.init.zeros_(self.ev_proj[-1].weight)
            nn.init.zeros_(self.ev_proj[-1].bias)
        self.post_cand = CandComparativeBlock(d, H, cfg.dropout) if cfg.comparative else None
        self.readout_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.readout_head[-1].weight)
        nn.init.zeros_(self.readout_head[-1].bias)
        self.absent_head = (
            nn.Sequential(nn.LayerNorm(2 * d + 16), nn.Linear(2 * d + 16, d), nn.GELU(), nn.Linear(d, 1))
            if cfg.use_absent_head
            else None
        )
        if self.absent_head is not None:
            nn.init.zeros_(self.absent_head[-1].weight)
            nn.init.zeros_(self.absent_head[-1].bias)
        self.library = LibraryAnalogFusion(
            d, dropout=cfg.library_dropout, separate_alignments=cfg.library_separate_alignments,
        ) if cfg.library_analog else None
        self.library_donor = (
            LibraryDonorReadout(
                d, dropout=cfg.library_dropout, flash_analog=cfg.library_flash_analog,
                direct_logit=cfg.library_direct_logit, direct_gate_scale=cfg.library_direct_gate_scale,
            )
            if cfg.library_donor_readout else None
        )

        self.library_topology = None
        if cfg.library_topology:
            with torch.random.fork_rng(devices=[]):
                self.library_topology = LibraryTopologyReadout()

        self.carrier_product = None
        if cfg.use_carrier_product:
            with torch.random.fork_rng(devices=[]):
                self.carrier_product = CarrierProduct(cfg.d_row, d, cfg.n_adducts)

        self.intensity_physics = None
        if cfg.intensity_physics:
            with torch.random.fork_rng(devices=[]):
                self.intensity_physics = IntensityPhysics(d, use_absent=cfg.use_absent_head)

        self.mol_contrastive = None
        if cfg.mol_contrastive:
            with torch.random.fork_rng(devices=[]):
                self.mol_contrastive = MolContrastiveHead(
                    d,
                    cfg.d_mol,
                    d_con=cfg.d_con,
                    d_spec=dq,
                    use_absent=cfg.use_absent_head,
                    use_count_fp=cfg.mol_contrastive_fp,
                    fp_hidden=cfg.fp_hidden,
                    fp_mlp_dropout=cfg.fp_mlp_dropout,
                    con_zero_init_mol=cfg.con_zero_init_mol,
                    con_init_scale=cfg.con_init_scale,
                )

        self.omni_r_scale: nn.Parameter | None = None
        self.omni_r_proj: nn.Sequential | None = None
        if cfg.use_omni_readout:
            with torch.random.fork_rng(devices=[]):
                self.omni_r_scale = nn.Parameter(torch.zeros(()))
                self.omni_r_scale.scalar = True
                self.omni_r_proj = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, d, bias=False))
                nn.init.zeros_(self.omni_r_proj[-1].weight)

        self._qbag_anchors: dict[str, str] = {}
        self._qbag_loaded_names: set[str] = set()

        self._stage3_new_prefixes: tuple[str, ...] = (
            "same_formula_bias",
            "fit_summary_proj",
            "ev_proj",
            "absent_head",
            "library.",
            "carrier_product.",
            "library_donor.",
            "library_topology.",
            "intensity_physics.",
            "mol_contrastive.",
            *(f"ax_layers.{i}.atom_cross." for i in range(cfg.ax_layers)),
        )
        self._trunk_anchors: dict[str, str] = {}
        self._inherited_carrier = False

        out_layers: list[nn.Linear] = [self.rho_head, self.w_ll_head[-1], self.readout_head[-1]]
        if self.frag_row_binder is not None:
            out_layers.extend(self.frag_row_binder.output_layers)
        if self.row_context is not None:
            out_layers.extend(self.row_context.output_layers)
        if self.ann_proj is not None:
            out_layers.append(self.ann_proj[-1])
        if self.struct_bias_mlp is not None:
            out_layers.append(self.struct_bias_mlp[-1])
        if self.same_formula_bias is not None:
            out_layers.append(self.same_formula_bias)
        if self.fit_summary_proj is not None:
            out_layers.append(self.fit_summary_proj[-1])
        if self.ev_proj is not None:
            out_layers.append(self.ev_proj[-1])
        if self.absent_head is not None:
            out_layers.append(self.absent_head[-1])
        if self.library is not None:
            out_layers.append(self.library.out)
        if self.carrier_product is not None:
            out_layers.extend((self.carrier_product.cut, self.carrier_product.retention, self.carrier_product.out))
        if self.library_donor is not None:
            out_layers.extend(self.library_donor.output_layers)
        if self.library_topology is not None:
            out_layers.extend((self.library_topology.sites, self.library_topology.exact))
        if self.intensity_physics is not None:
            out_layers.extend(self.intensity_physics.output_layers)
        if self.mol_contrastive is not None:
            out_layers.extend(self.mol_contrastive.output_layers)
        if self.omni_r_proj is not None:
            out_layers.append(self.omni_r_proj[-1])
        for layer in self.ax_layers:
            if layer.atom_cross is not None:
                out_layers.extend((layer.atom_cross.out_proj, layer.atom_cross.lse_proj))
        self.output_layers: tuple[nn.Linear, ...] = tuple(out_layers)

    def load_stage2_weights(self, state_dict: dict[str, torch.Tensor], *, anchor_trunk: bool = False) -> tuple[list[str], list[str]]:
        """Warm-start a Stage 3 model from a Stage 2 checkpoint (`ema_best.pt`) with bit-exact step-0 parity.

        Strictly checks that only Stage 3 additive zero-init heads are missing from `state_dict` and zero keys
        are unexpected. Optionally snapshots all loaded Stage 2 trunk weights as L2-SP anchors (`trunk_l2_sp_loss`).
        """
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        bad_missing = [k for k in missing if not k.startswith(self._stage3_new_prefixes)]
        if bad_missing or unexpected:
            raise RuntimeError(f"Stage 2 -> Stage 3 warm-start mismatch: missing={bad_missing}, unexpected={unexpected}")
        carrier_names = {f"carrier_product.{name}" for name, _ in self.carrier_product.named_parameters()} \
            if self.carrier_product is not None else set()
        missing_carrier = carrier_names.intersection(missing)
        if missing_carrier and missing_carrier != carrier_names:
            raise RuntimeError("Stage 2 -> Stage 3 checkpoint has incomplete carrier product weights")
        self._inherited_carrier = bool(carrier_names and not missing_carrier)
        if anchor_trunk:
            self._trunk_anchors = {}
            for name, p in self.named_parameters():
                if not self._is_stage3_head(name):
                    buf = f"_s2anc_{name.replace('.', '_')}"
                    self.register_buffer(buf, p.detach().clone(), persistent=False)
                    self._trunk_anchors[name] = buf
        return missing, unexpected

    def load_pretrained_qbag(
        self, state_dict: dict[str, torch.Tensor], *, anchor: bool = True, zero_init_mol: bool = True
    ) -> tuple[list[str], list[str]]:
        """Load pretrained `Q_bag` + `MolContrastiveHead` (spectrum + CountFP towers) with exact step-0 cosine parity."""
        qbag_prefixes = (
            "adduct_emb.",
            "pol_emb.",
            "ce_mlp.",
            "peak_in.",
            "scan_pair_mlp.",
            "peak_energy_proj.",
            "scan_pair_energy_mlp.",
            "q_blocks.",
            "q_ln.",
            "mol_contrastive.spec_pool_q.",
            "mol_contrastive.spec_pool_v.",
            "mol_contrastive.spec_proj.",
            "mol_contrastive.fp_mlp.",
            "mol_contrastive.fp_emb.",
            "mol_contrastive.fp_proj.",
            "mol_contrastive.log_tau_con",
        )
        filtered = {k: v for k, v in state_dict.items() if k.startswith(qbag_prefixes)}
        if not filtered:
            raise RuntimeError("Pretrained Q_bag checkpoint contains no matching Q_bag/MolContrastive keys")
        own = dict(self.named_parameters())
        loaded_keys: list[str] = []
        unexpected: list[str] = []
        with torch.no_grad():
            for k, v in filtered.items():
                if k not in own:
                    unexpected.append(k)
                    continue
                if own[k].shape != v.shape:
                    raise RuntimeError(f"Pretrained Q_bag shape mismatch on {k}: ckpt={tuple(v.shape)} vs model={tuple(own[k].shape)}")
                own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))
                loaded_keys.append(k)
            if zero_init_mol and self.mol_contrastive is not None:
                nn.init.zeros_(self.mol_contrastive.mol_proj[-1].weight)
        if unexpected:
            raise RuntimeError(f"Unexpected pretrained Q_bag keys: {unexpected[:8]}")
        self._qbag_loaded_names = set(loaded_keys)
        self._qbag_anchors = {}
        if anchor:
            for k in loaded_keys:
                p = own[k]
                buf = f"_qbanc_{k.replace('.', '_')}"
                self.register_buffer(buf, p.detach().clone(), persistent=False)
                self._qbag_anchors[k] = buf
        missing = [k for k in own if k.startswith(qbag_prefixes) and k not in self._qbag_loaded_names]
        return loaded_keys, missing

    def pretrained_qbag_parameters(self) -> list[nn.Parameter]:
        """Parameters loaded from a pretrained `Q_bag + MolContrastiveHead` checkpoint (for differential LR)."""
        if not self._qbag_loaded_names:
            return []
        return [p for name, p in self.named_parameters() if name in self._qbag_loaded_names]

    def qbag_l2_sp_loss(self) -> torch.Tensor:
        """Mean squared drift of pretrained `Q_bag + MolContrastiveHead` parameters from their anchor."""
        if not self._qbag_anchors:
            return self.readout_head[-1].bias.new_zeros(())
        tot = self.readout_head[-1].bias.new_zeros((), dtype=torch.float32)
        n_el = 0
        for name, p in self.named_parameters():
            buf = self._qbag_anchors.get(name)
            if buf is not None:
                p0 = getattr(self, buf)
                tot = tot + (p.float() - p0.float()).pow(2).sum()
                n_el += p.numel()
        return tot / max(n_el, 1)

    def trunk_l2_sp_loss(self) -> torch.Tensor:
        """Mean squared drift of Stage 2 trunk parameters from warm-start anchor (0 if not anchored)."""
        if not self._trunk_anchors:
            return self.readout_head[-1].bias.new_zeros(())
        tot = self.readout_head[-1].bias.new_zeros((), dtype=torch.float32)
        n_el = 0
        for name, p in self.named_parameters():
            buf = self._trunk_anchors.get(name)
            if buf is not None:
                p0 = getattr(self, buf)
                tot = tot + (p.float() - p0.float()).pow(2).sum()
                n_el += p.numel()
        return tot / max(n_el, 1)

    def _is_stage3_head(self, name: str) -> bool:
        return name.startswith(self._stage3_new_prefixes) and (
            not self._inherited_carrier or not name.startswith("carrier_product.")
        )

    def stage3_head_parameters(self) -> list[nn.Parameter]:
        """Return parameters belonging strictly to new Stage 3 heads (for differential LR during Stage 3 warm-start)."""
        return [p for name, p in self.named_parameters() if self._is_stage3_head(name)]

    def compile_hot_blocks(self) -> None:
        """Compile hot eager tensor blocks (`GraphAdapter`, `AxialLayer.ffn`, `RowContextBlock`, `post_cand`)
        with `dynamic=True` while keeping `_compiled_flex_peak` / `_compiled_flex_atom` / `_compiled_flex_cand` unnested."""
        if self.graph_adapter is not None:
            self.graph_adapter.compile(dynamic=True)
        if self.row_context is not None:
            self.row_context.compile(dynamic=True)
        for layer in self.ax_layers:
            if layer.cand is not None and not self.cfg.cand_struct_bias:
                layer.cand.compile(dynamic=True)
            layer.ffn.compile(dynamic=True)
        if self.post_cand is not None:
            self.post_cand.compile(dynamic=True)
        if self.cfg.library_separate_alignments:
            self.library.compile(dynamic=True)
        if self.carrier_product is not None:
            self.carrier_product.compile(dynamic=True)

    def _compute_struct_bias(
        self,
        mol_tokens: torch.Tensor,
        cand_mol: torch.Tensor,
        cand_formula_id: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Compute O(M) pairwise adapted-structure similarity (+ optional `same_formula`) bias `(B_q, H, K, K)`."""
        if self.cand_struct_proj is None or self.struct_bias_mlp is None:
            return None
        M = mol_tokens.shape[0]
        g_emb = F.normalize(self.cand_struct_proj(mol_tokens[:, 0, :]).float(), dim=-1)  # (M, 64)
        c_emb = F.embedding(cand_mol.clamp(0, M - 1), g_emb)  # (B_q, K, 64)
        sim = torch.bmm(c_emb, c_emb.transpose(-1, -2)).clamp(-1.0, 1.0)  # (B_q, K, K)
        K = sim.shape[1]
        eye = torch.eye(K, device=sim.device, dtype=torch.float32)[None, :, :].expand_as(sim)
        feat = torch.stack([sim, sim * sim, (sim > 0.7).float(), eye], dim=-1)  # (B_q, K, K, 4)
        sb = self.struct_bias_mlp(feat).permute(0, 3, 1, 2)  # (B_q, H, K, K) fp32
        if self.same_formula_bias is not None and cand_formula_id is not None:
            vf = cand_formula_id >= 0
            sf = ((cand_formula_id[:, :, None] == cand_formula_id[:, None, :]) & vf[:, :, None] & vf[:, None, :]).float()
            sb = sb + self.same_formula_bias(sf[..., None]).permute(0, 3, 1, 2)
        return sb.contiguous()

    def l2_sp_loss(self) -> torch.Tensor:
        if self.graph_adapter is None:
            return self.readout_head[-1].bias.new_zeros(())
        return self.graph_adapter.l2_sp_loss()

    def _cond_embed(self, adduct: torch.Tensor, polarity: torch.Tensor, ce: torch.Tensor, pmz: torch.Tensor) -> torch.Tensor:
        add = adduct.clamp(min=-1, max=self.cfg.n_adducts - 1)
        add = torch.where(add >= 0, add, self.cfg.n_adducts)
        return self.adduct_emb(add) + self.pol_emb(polarity.clamp(0, 1)) + self.ce_mlp(_ce_features(ce, pmz))

    def _unpack_molecules(
        self, bb: BackboneOut, max_atoms_hint: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Adapt frozen token states `O(M)` and gather `[glob, atom_1..atom_A]` padded to bucketed `A_batch`."""
        tok_h = bb.tok_h
        if self.graph_adapter is not None:
            tok_h = self.graph_adapter(tok_h, bb.pair_code)
        T, d_mol = tok_h.shape
        # Coarse A_batch bucketing (48 / 80 / 128+) avoids flex_attention Dynamo recompiles while never truncating 98-atom W1 mols!
        max_tok = (max_atoms_hint if max_atoms_hint is not None else int(bb.mol_atoms.max().item())) + 1
        if max_tok <= 48:
            A_batch = 48
        elif max_tok <= 80:
            A_batch = 80
        else:
            A_batch = max(128, ((max_tok + 15) // 16) * 16)
        offs = torch.arange(A_batch, device=tok_h.device)[None, :]  # (1, A_batch)
        n_tok = (bb.mol_atoms + 1).clamp(min=1)  # (M,)
        valid = offs < n_tok[:, None]  # (M, A_batch)
        idx = (bb.mol_tok[:, None] + offs).clamp(0, T - 1)
        mol_tokens = F.embedding(idx, tok_h) * valid[:, :, None].to(tok_h.dtype)
        return tok_h, mol_tokens, valid, n_tok.float()

    def _build_row_states(self, bb: BackboneOut, tok_adapt: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Enrich formula-row states with explicit fragment-atom in/out binding and per-molecule cross-fragment context."""
        row_h = bb.row_state.to(dtype)
        if self.frag_row_binder is not None and bb.frag_lo is not None:
            row_h = row_h + self.frag_row_binder(tok_adapt.to(dtype), bb).to(dtype)
        if self.row_context is not None and bb.formula_mol is not None:
            fvalid = (
                bb.formula_valid
                if bb.formula_valid is not None
                else ((bb.formula_vec > 0).any(dim=-1) if bb.formula_vec is not None else None)
            )
            row_h = self.row_context(row_h, bb.formula_mol, bb.glob.shape[0], formula_valid=fvalid)
        return row_h

    def encode_qbag_peaks(
        self,
        mz: torch.Tensor,
        pmz: torch.Tensor,
        w: torch.Tensor,
        valid: torch.Tensor,
        scan_idx: torch.Tensor,
        adduct: torch.Tensor,
        polarity: torch.Tensor,
        ce: torch.Tensor,
        scan_valid: torch.Tensor,
        scan_adduct: torch.Tensor,
        scan_polarity: torch.Tensor,
        scan_ce: torch.Tensor,
        *,
        rank_frac: torch.Tensor | None = None,
        log_rank: torch.Tensor | None = None,
        raw_peaks: torch.Tensor | None = None,
        scan_energy: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run standalone `Q_bag` peak transformer -> `(q_peak_q, q_sum_q, scan_bias_q, q_cos, q_sin)`."""
        B_q, P = mz.shape
        mz32 = mz.float()
        loss32 = (pmz - mz32).clamp(min=-50.0)
        log_w = torch.log(w.clamp(min=1e-8))
        if self.cfg.q_strip_density:
            raw_feat = torch.cat(
                [
                    self.mz_fourier(mz32),
                    self.loss_fourier(loss32),
                    log_w[..., None] / 5.0,
                    w[..., None],
                    (mz32 / pmz.clamp(min=1.0))[..., None],
                ],
                dim=-1,
            )
        else:
            assert rank_frac is not None and log_rank is not None and raw_peaks is not None
            raw_feat = torch.cat(
                [
                    self.mz_fourier(mz32),
                    self.loss_fourier(loss32),
                    log_w[..., None] / 5.0,
                    w[..., None],
                    rank_frac[..., None],
                    log_rank[..., None] / 5.0,
                    (mz32 / pmz.clamp(min=1.0))[..., None],
                    torch.log1p(raw_peaks.clamp(min=0.0))[..., None] / 5.0,
                ],
                dim=-1,
            )

        h = self.peak_in(raw_feat) + self._cond_embed(adduct, polarity, ce, pmz)
        if self.peak_energy_proj is not None and scan_energy is not None:
            pk_e = scan_energy.gather(1, scan_idx[..., None].expand(B_q, P, 4))
            h = h + self.peak_energy_proj(pk_e.to(h.dtype))
        h = h * valid[:, :, None].to(h.dtype)

        pair_feat = _scan_pair_features(scan_adduct, scan_polarity, scan_ce)
        scan_bias = self.scan_pair_mlp(pair_feat).permute(0, 3, 1, 2).contiguous()  # (B_q, Hq, S_bag, S_bag)
        if self.scan_pair_energy_mlp is not None and scan_energy is not None:
            se = scan_energy.float()
            d_rmz = se[:, :, None, 1] - se[:, None, :, 1]
            d_fprec = se[:, :, None, 0] - se[:, None, :, 0]
            d_ent = se[:, :, None, 3] - se[:, None, :, 3]
            both_v = (scan_valid[:, :, None] & scan_valid[:, None, :]).float()
            ep_feat = torch.stack([d_rmz, d_rmz.abs(), d_fprec, d_ent], dim=-1) * both_v[..., None]
            scan_bias = scan_bias + self.scan_pair_energy_mlp(ep_feat.to(h.dtype)).permute(0, 3, 1, 2).contiguous()
        q_cos, q_sin = self.q_rope.angles(mz)

        # Precompute `(B_q, Hq, P, P)` Q_bag attention bias ONCE before the q_blocks loop
        H_q = self.q_heads
        S_b = scan_bias.shape[-1]
        idx_i = scan_idx[:, None, :, None].expand(B_q, H_q, P, P)
        idx_j = scan_idx[:, None, None, :].expand(B_q, H_q, P, P)
        pair_idx = (idx_i * S_b + idx_j).reshape(B_q * H_q, P * P)
        q_attn_bias = scan_bias.reshape(B_q * H_q, -1).gather(1, pair_idx).view(B_q, H_q, P, P).to(h.dtype)
        eye_p = torch.eye(P, device=mz.device, dtype=torch.bool)[None, None, :, :]
        q_attn_bias = q_attn_bias.masked_fill(~(valid[:, None, None, :] | eye_p), _neg_mask(h.dtype))

        for blk in self.q_blocks:
            h = blk(
                h, self.q_rope, q_cos, q_sin, valid, scan_idx, scan_bias,
                repeat_k=1, precomputed_attn_bias=q_attn_bias,
            )
        q_peak_q = self.q_ln(h) * valid[:, :, None].to(h.dtype)
        n_val = valid.sum(dim=1, keepdim=True).clamp(min=1).float()
        q_sum_q = (q_peak_q.float() * valid[:, :, None].float()).sum(dim=1) / n_val  # (B_q, d_q)
        return q_peak_q, q_sum_q, scan_bias, q_cos, q_sin

    def _encode_query_bag(
        self, bag: PeakBag
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Run candidate-independent multi-scan `Q_bag` -> `(q_peak, q_summary, q_peak_q, q_sum_q, cos, sin, scan_bias, rho_all, w_ll)`."""
        B_q = bag.mz.shape[0]
        ce_pk = bag.ce
        ce_sc = bag.scan_ce
        ce_all = bag.all_scan_ce
        if self.training and self.cfg.ce_dropout > 0.0 and not bag.ce_dropped:
            drop_ce = torch.rand((B_q, 1, 1), device=bag.ce.device) < self.cfg.ce_dropout
            ce_pk = torch.where(drop_ce, float("nan"), ce_pk)
            ce_sc = torch.where(drop_ce, float("nan"), ce_sc)
            ce_all = torch.where(drop_ce, float("nan"), ce_all)

        q_peak_q, q_sum_q, scan_bias_q, q_cos, q_sin = self.encode_qbag_peaks(
            bag.mz,
            bag.pmz,
            bag.w,
            bag.valid,
            bag.scan_idx,
            bag.adduct,
            bag.polarity,
            ce_pk,
            bag.scan_valid,
            bag.scan_adduct,
            bag.scan_polarity,
            ce_sc,
            rank_frac=bag.rank_frac,
            log_rank=bag.log_rank,
            raw_peaks=bag.raw_peaks,
            scan_energy=bag.scan_energy,
        )
        if self.q_to_model is not None:
            q_peak = self.q_to_model(q_peak_q) * bag.valid[:, :, None].to(q_peak_q.dtype)
            n_val = bag.valid.sum(dim=1, keepdim=True).clamp(min=1).float()
            q_summary = (q_peak.float() * bag.valid[:, :, None].float()).sum(dim=1) / n_val
        else:
            q_peak = q_peak_q
            q_summary = q_sum_q

        if self.q_rope is self.rope:
            cos, sin = q_cos, q_sin
        else:
            cos, sin = self.rope.angles(bag.mz)

        if self.ax_scan_pair_proj is not None:
            scan_bias = self.ax_scan_pair_proj(scan_bias_q.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        else:
            scan_bias = scan_bias_q

        # Candidate-independent scan weights & ll gate in exact fp32 (prevent bf16 quantisation & dtype mismatches)
        with torch.autocast(bag.mz.device.type, enabled=False):
            all_cond_q = self._cond_embed(bag.all_scan_adduct, bag.all_scan_polarity, ce_all, bag.all_scan_pmz)
            all_cond = self.q_cond_to_model(all_cond_q) if self.q_cond_to_model is not None else all_cond_q
            all_meta = torch.stack(
                [
                    torch.log1p(bag.all_scan_raw_peaks.clamp(min=0.0)) / 5.0,
                    torch.log1p(bag.all_scan_n_peaks.clamp(min=0.0)) / 5.0,
                ],
                dim=-1,
            )
            scan_tok = self.scan_tok_mlp(torch.cat([all_cond.float(), all_meta.float()], dim=-1))  # (B_q, S_all, d//2)
            if self.scan_tok_energy_proj is not None and bag.all_scan_energy is not None:
                scan_tok = scan_tok + self.scan_tok_energy_proj(bag.all_scan_energy.float())
            q_exp = q_summary[:, None, :].expand(-1, scan_tok.shape[1], -1)
            rho_logits = self.rho_head(torch.cat([scan_tok, q_exp], dim=-1)).squeeze(-1)  # (B_q, S_all)
            if self.cfg.anchor_bb_log_rho and bag.all_scan_bb_log_rho is not None:
                rho_logits = rho_logits + bag.all_scan_bb_log_rho.float()
            rho_logits = rho_logits.masked_fill(~bag.all_scan_valid, -1e9)
            rho_all = torch.softmax(rho_logits, dim=-1) * bag.all_scan_valid.float()
            # Renormalise safely if all_scan_valid is all-False (padding query)
            rho_all = rho_all / rho_all.sum(dim=-1, keepdim=True).clamp(min=1e-12)

            # Query-only scalar gate on ll: bounded in (0, 2), init 1.0 at zero weights
            pmz_q = (bag.all_scan_pmz * bag.all_scan_valid.float()).sum(1) / bag.all_scan_valid.sum(1).clamp(min=1).float()
            w_in = torch.cat([q_summary, (pmz_q / 1000.0)[:, None], torch.log1p(bag.n_scans_total)[:, None] / 4.0], dim=-1)
            w_ll = (2.0 * torch.sigmoid(self.w_ll_head(w_in).squeeze(-1))).float()  # (B_q,)
        return q_peak, q_summary, q_peak_q, q_sum_q, cos, sin, scan_bias, rho_all, w_ll

    def _stream_a_edges(
        self, bb: BackboneOut, bag: PeakBag, q_peak: torch.Tensor, row_h: torch.Tensor,
        edge_limit: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Reduce exact kinetic `EdgeTable` messages into `(B_q, K, P, d)` + `(explained, log_mass)` `(B_q, K, P)`.

        Slices `EdgeTable` to exact live edges `E_real = int(t.n)` and runs the edge MLP at compact width
        `d_edge = 64` (projecting to `d_model` only AFTER pooling onto the `(B_q, K, P_bag)` grid), avoiding
        evaluating MLPs on 85-90% padding edges (~25-30x lower VRAM and ~10x faster than full-capacity `d_model`).
        """
        t = bb.table
        P_inst = bb.peak_w.shape[0]
        T_rows = row_h.shape[0]
        B_q, K, P_bag = bag.inst_peak.shape

        # A counted serving batch supplies a checked upper bound from the host.
        # The emitted count still masks unused rows inside the selected prefix.
        E_real = max(1, min(int(t.n.item()) if edge_limit is None else edge_limit, t.peak.shape[0]))
        t_live = t._replace(
            peak=t.peak[:E_real],
            table_row=t.table_row[:E_real],
            iso=t.iso[:E_real],
            col=t.col[:E_real],
            log_share=t.log_share[:E_real],
            dmz=t.dmz[:E_real],
            ppm=t.ppm[:E_real],
            gate=t.gate[:E_real],
        )
        rp = responsibilities(t_live, P_inst, T_rows)
        a_row = self.edge_row(row_h.to(q_peak.dtype))

        def messages(rows):
            real = rp.real[rows]
            mask = lambda x: torch.where(real, x[rows].float(), 0.0)  # noqa: E731
            ls = mask(t_live.log_share).clamp(min=LOG_SHARE_MIN)
            dmz = mask(t_live.dmz).clamp(-DMZ_MAX, DMZ_MAX)
            scal = torch.stack([ls / 10.0, dmz / 3.0, dmz**2 / 9.0,
                                (mask(t_live.ppm) / 10.0).clamp(-5.0, 5.0),
                                mask(t_live.gate) / NOISE_GATE_BOUND,
                                (rp.lam[rows] / 10.0).clamp(min=-10.0)], dim=-1)
            kind = F.one_hot(torch.where(real, t_live.iso[rows].clamp(0, ISO_ORDERS - 1) * ITEMS
                                         + t_live.col[rows].clamp(0, ITEMS - 1), 0), ISO_ORDERS * ITEMS)
            edge_feat = self.edge_in(torch.cat([scal, kind.to(scal.dtype)], dim=-1).to(q_peak.dtype))
            pre = gather(a_row, torch.where(real, t_live.table_row[rows], 0)) + edge_feat
            return F.gelu(self.edge_mix(F.gelu(pre))).float()

        m_inst = pool_edge_messages(rp, P_inst, self.d_edge, messages, serve=edge_limit is not None)

        # Gather compact `d_edge` into dense (B_q, K, P_bag) grid, then project once to `d_model`
        ip = bag.inst_peak
        ok = (ip >= 0) & (ip < P_inst) & bag.cand_valid[:, :, None] & bag.valid[:, None, :]
        ip_safe = torch.where(ok, ip, 0)
        m_grid = self.edge_to_d(F.embedding(ip_safe, m_inst.to(q_peak.dtype))) * ok[..., None].to(q_peak.dtype)
        has_grid = (rp.n_edges[ip_safe] > 0) & ok
        if edge_limit is not None:
            # Counted packed peaks often share the padding address. Reduce
            # repeated mass adjoints without atomic contention and keep the
            # discrete count outside autograd.
            log_mass = gather(rp.log_mass, ip_safe.flatten()).view_as(ip_safe)
            n_edges = rp.n_edges.detach()
        else:
            log_mass = rp.log_mass[ip_safe]
            n_edges = rp.n_edges
        lm_grid = torch.where(has_grid, log_mass, 0.0)
        ne_grid = torch.where(has_grid, n_edges[ip_safe], 0.0)

        gate = bag.gate[:, None, :].expand(B_q, K, P_bag)
        log_w = torch.log(bag.w.clamp(min=1e-8))[:, None, :].expand(B_q, K, P_bag)
        hf = has_grid.float()
        psi = torch.stack(
            [
                hf,
                (lm_grid / 10.0).clamp(min=-10.0),
                hf * torch.log1p(ne_grid) / 2.0,
                gate / NOISE_GATE_BOUND,
                F.logsigmoid(gate) / NOISE_GATE_BOUND,
                F.logsigmoid(-gate) / NOISE_GATE_BOUND,
                log_w / 5.0,
            ],
            dim=-1,
        )
        stream_a = m_grid + self.peak_psi(psi.to(q_peak.dtype))
        stream_a = stream_a + self.edge_q(q_peak)[:, None, :, :] * hf[..., None].to(q_peak.dtype)
        carrier_delta = None
        if self.carrier_product is not None:
            cell_delta, carrier_delta = self.carrier_product(bb, bag, row_h, t_live, rp, ip_safe, ok)
            stream_a = stream_a + cell_delta.to(stream_a.dtype)
        phys_ctx = None
        if self.intensity_physics is not None:
            stream_phys, peak_readout_vec, inst_arrays = self.intensity_physics.stream_features(
                bb, t_live, rp, bag.inst_peak, bag.w, bag.scan_idx, bag.scan_valid.shape[1],
                has_grid, ok, bag.ctx_mask,
            )
            stream_a = stream_a + stream_phys.to(stream_a.dtype)
            phys_ctx = (peak_readout_vec, inst_arrays)
        return stream_a * ok[..., None].to(q_peak.dtype), has_grid, lm_grid, ok, carrier_delta, phys_ctx, t_live, rp

    def _hard_ctx_competition(
        self, has_grid: torch.Tensor, lm_grid: torch.Tensor, ctx_mask: torch.Tensor, ok: torch.Tensor
    ) -> torch.Tensor:
        """Scale/tail-invariant `R_list`-style peak competition scalars over the unit-shared hard context `ctx_mask`."""
        in_ctx = (ctx_mask[:, :, None] & ok).float()  # (B_q, K, P)
        n_ctx = in_ctx.sum(dim=1, keepdim=True).clamp(min=1.0)
        reach = (has_grid.float() * in_ctx).sum(dim=1, keepdim=True) / n_ctx  # (B_q, 1, P)
        lm_ctx = torch.where(has_grid & (in_ctx > 0), lm_grid, torch.full_like(lm_grid, -1e9))
        best_lm = lm_ctx.amax(dim=1, keepdim=True)
        has_any = (has_grid & (in_ctx > 0)).any(dim=1, keepdim=True)
        rel = torch.where(has_grid & has_any, (lm_grid - best_lm).clamp(-100.0, 20.0) / 10.0, 0.0)
        uniq_hit = has_grid.float() * (1.0 - reach)
        feats = torch.stack([reach.expand_as(lm_grid), rel, uniq_hit], dim=-1)
        return feats * ok[..., None].float()

    def _compute_fit_summary(
        self, bag: PeakBag, has_grid: torch.Tensor, ok: torch.Tensor
    ) -> torch.Tensor:
        """Compute 6-dim per-candidate spectral-fit summary `(B_q, K, 6)` fp32 (100% K-equivariant & independent)."""
        w_ok = bag.w[:, None, :].float() * ok.float()  # (B_q, K, P)
        w_tot = w_ok.sum(dim=-1).clamp(min=1e-8)
        w_max = w_ok.amax(dim=-1).clamp(min=1e-8)
        expl_w = (w_ok * has_grid.float()).sum(dim=-1) / w_tot
        unexpl = w_ok * (~has_grid).float()
        unexpl_max = unexpl.amax(dim=-1) / w_max
        k_top = min(3, unexpl.shape[-1])
        unexpl_top3 = unexpl.topk(k_top, dim=-1).values.sum(dim=-1) / w_tot
        if bag.ann_table is not None and bag.cand_ann_idx is not None:
            ann_idx = bag.cand_ann_idx.clamp(0, bag.ann_table.shape[0] - 1)
            ann_m_tbl = (bag.ann_table[:, A_MATCHED : A_MATCHED + 1] > 0).float()
            ann_m = F.embedding(ann_idx, ann_m_tbl).squeeze(-1) * ok.float()
            ann_w_frac = (w_ok * ann_m).sum(dim=-1) / w_tot
            prec_m_tbl = (bag.ann_table[:, N_ANN : N_ANN + 1] > 0).float()
            prec_e_tbl = (bag.ann_table[:, N_ANN + 1 : N_ANN + 2].float().abs() / 200.0).clamp(0.0, 3.0) * prec_m_tbl
            n_ok = ok.float().sum(dim=-1).clamp(min=1.0)
            prec_m = (F.embedding(ann_idx, prec_m_tbl).squeeze(-1) * ok.float()).sum(dim=-1) / n_ok
            prec_err = (F.embedding(ann_idx, prec_e_tbl).squeeze(-1) * ok.float()).sum(dim=-1) / n_ok
        else:
            z = torch.zeros_like(expl_w)
            ann_w_frac, prec_m, prec_err = z, z, z
        fit = torch.stack([expl_w, unexpl_max, unexpl_top3, ann_w_frac, prec_m, prec_err], dim=-1)
        return fit * bag.cand_valid[..., None].float()

    def _compute_ev_embed(self, bag: PeakBag) -> torch.Tensor | None:
        """Encode provenance-free external chemistry channels `(B_q, K, E_ev)` with modality dropout & ctx-only norm."""
        if self.ev_proj is None or bag.cand_ev is None or bag.cand_ev_valid is None:
            return None
        ev = bag.cand_ev.float()
        ev_v = bag.cand_ev_valid.bool() & bag.cand_valid[..., None]
        B_q, K, E_ev = ev.shape
        if self.training and self.cfg.ev_dropout > 0.0:
            p_half = self.cfg.ev_dropout * 0.5
            keep_all = torch.rand((B_q, 1, 1), device=ev.device) >= p_half
            keep_ch = torch.rand((B_q, 1, E_ev), device=ev.device) >= p_half
            ev_v = ev_v & keep_all & keep_ch
        ctx_ev = bag.ctx_mask[..., None] & ev_v
        ev_for_max = torch.where(ctx_ev, ev, torch.full_like(ev, -1e9))
        ctx_max = ev_for_max.amax(dim=1, keepdim=True)
        has_ctx = ctx_ev.any(dim=1, keepdim=True)
        ev_clean = torch.where(ev_v, ev.clamp(-10.0, 10.0), 0.0)
        ev_rel = torch.where(ev_v & has_ctx, (ev - ctx_max).clamp(-10.0, 10.0), 0.0)
        feat = torch.cat([ev_clean, ev_v.float(), ev_rel], dim=-1)
        return self.ev_proj(feat) * bag.cand_valid[..., None].float()

    def _compute_absent_logit(
        self,
        q_summary: torch.Tensor,
        pooled: torch.Tensor,
        fit_summary: torch.Tensor,
        score: torch.Tensor,
        r_iso: torch.Tensor,
        ll_avg: torch.Tensor,
        w_eff_q: torch.Tensor,
        bag: PeakBag,
        core_for_absent: torch.Tensor | None = None,
        lib_out: LibraryReadoutOut | None = None,
    ) -> torch.Tensor | None:
        """Calibrated null-candidate logit `z_absent = lse_ctx.detach() + delta_absent` (tail-decoy immune & scan-scale invariant)."""
        if self.absent_head is None:
            return None
        ctx_ok = bag.ctx_mask & bag.cand_valid
        has_ctx = ctx_ok.any(dim=1, keepdim=True)
        ref = torch.where(has_ctx, ctx_ok, bag.cand_valid)  # (B_q, K)
        s_ctx = score.masked_fill(~ref, -1e9)
        lse_ctx = torch.logsumexp(s_ctx, dim=-1)
        p_ctx = torch.softmax(s_ctx, dim=-1) * ref.float()
        top_repr = (p_ctx[..., None] * pooled).sum(dim=1)  # (B_q, d)
        top_fit = (p_ctx[..., None] * fit_summary).sum(dim=1)  # (B_q, 6)
        best_expl = (fit_summary[..., 0] * ref.float()).amax(dim=1)
        min_unexpl = torch.where(ref, fit_summary[..., 1], torch.ones_like(fit_summary[..., 1])).amin(dim=1)
        best_ann = (fit_summary[..., 3] * ref.float()).amax(dim=1)
        if score.shape[1] >= 2:
            top2 = s_ctx.topk(2, dim=-1).values
            has_2 = ref.sum(dim=1) >= 2
            margin_12 = torch.where(has_2, (top2[:, 0] - top2[:, 1]).clamp(0.0, 50.0), 0.0)
        else:
            margin_12 = torch.zeros_like(lse_ctx)
        top_r_iso = (p_ctx * r_iso).sum(dim=1)
        top_ll_avg = (p_ctx * ll_avg).sum(dim=1)
        ctx_ent = -(p_ctx * torch.log(p_ctx.clamp(min=1e-12))).sum(dim=1)
        n_ctx = ref.float().sum(dim=1)
        scalars = torch.stack(
            [
                best_expl,
                min_unexpl,
                best_ann,
                top_r_iso.clamp(-20.0, 20.0) / 5.0,
                top_ll_avg.clamp(-200.0, 20.0) / 50.0,
                margin_12 / 5.0,
                ctx_ent / 4.0,
                w_eff_q.clamp(0.0, 30.0) / 10.0,
                torch.log1p(n_ctx) / 4.0,
                torch.log1p(bag.n_scans_total.clamp(min=0.0)) / 4.0,
            ],
            dim=-1,
        )  # (B_q, 10)
        abs_in = torch.cat([q_summary.float(), top_repr, top_fit, scalars], dim=-1)  # (B_q, 2*d + 16)
        delta_abs = self.absent_head(abs_in).squeeze(-1)
        if self.intensity_physics is not None and core_for_absent is not None:
            d_phys = self.intensity_physics.absent_delta(core_for_absent, p_ctx, ref)
            if d_phys is not None:
                delta_abs = delta_abs + d_phys
        if self.library_donor is not None and lib_out is not None:
            d_lib = self.library_donor.absent_delta(lib_out, p_ctx, ref)
            if d_lib is not None:
                delta_abs = delta_abs + d_lib
        has_any = ref.any(dim=1)
        return torch.where(has_any, lse_ctx.detach() + delta_abs, torch.zeros_like(delta_abs))

    def forward(
        self, bb: BackboneOut, bag: PeakBag, *, return_grounding: bool = False,
        library_features: LibraryEvidence | None = None,
        route_plan: NativeRoutePlan | None = None,
        active_rows: torch.Tensor | None = None, edge_limit: int | None = None,
        truth_inst_mask: torch.Tensor | None = None,
        gen_lin_weight: float = 0.5,
        gen_miss_weight: float = 0.5,
        compute_s3_perm: bool = False,
        perm_truth_idx: torch.Tensor | None = None,
    ) -> IsoFormerOut:
        B_q, K, P = bag.inst_peak.shape
        dev = bag.mz.device
        if library_features is not None:
            if self.library is None:
                raise ValueError("library evidence requires a library-enabled IsoFormer")
            if self.library_donor is None and library_features.donor.shape[1] != library_features.peak.shape[2]:
                raise ValueError("wide library evidence requires a model with library_donor_readout")
            if self.cfg.library_flash_analog and (
                library_features.flash_entropy is None or library_features.same_metric_key is None
            ):
                raise ValueError("Flash analog evidence requires flash_entropy and same_metric_key")

        if route_plan is not None and route_plan.active_count:
            assert_route_layout(route_plan, bag.inst_peak, bag.cand_mol, bag.valid, bag.cand_valid)

        # Bit-exact active-query compaction: skip dead padding queries (`~u.member`) through Q_bag, Stream A/B,
        # Axial stack and Readout (~1.5x faster and ~1.5x lower VRAM with zero approximation!).
        if active_rows is None:
            active_q = bag.cand_valid.any(dim=1) & bag.valid.any(dim=1)
            if not active_q.all():
                active_rows = torch.nonzero(active_q, as_tuple=False).squeeze(-1)
        if active_rows is not None and active_rows.numel() != B_q:
            idx = active_rows
            if idx.numel() == 0:
                z = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
                w1 = torch.ones((B_q,), dtype=torch.float32, device=dev)
                gr = torch.zeros((B_q, K, P), dtype=torch.float32, device=dev) if return_grounding else None
                za = torch.zeros((B_q,), dtype=torch.float32, device=dev) if self.absent_head is not None else None
                return IsoFormerOut(z, z, z, z, w1, gr, za)
            # Slice ONLY B_q-indexed tensors; keep shared lookup table `ann_table`, scalars (`max_atoms`, `ce_dropped`), and `None` fields intact!
            sub_fields = []
            for fname, t in zip(PeakBag._fields, bag, strict=True):
                if t is None or not isinstance(t, torch.Tensor) or fname in ("ann_table", "max_atoms", "fp_idx", "fp_val", "fp_off", "ce_dropped"):
                    sub_fields.append(t)
                else:
                    sub_fields.append(t.index_select(0, idx))
            sub_bag = PeakBag(*sub_fields)
            sub_library = None if library_features is None else LibraryEvidence(
                *(None if field is None else field.index_select(0, idx) for field in library_features)
            )
            sub_perm_truth = None if perm_truth_idx is None else perm_truth_idx.index_select(0, idx)
            sub_out = self._forward_active(bb, sub_bag, return_grounding=return_grounding,
                                           library_features=sub_library, edge_limit=edge_limit,
                                           route_plan=route_plan, route_rows=idx, route_bags=B_q,
                                           truth_inst_mask=truth_inst_mask,
                                           gen_lin_weight=gen_lin_weight, gen_miss_weight=gen_miss_weight,
                                           compute_s3_perm=compute_s3_perm, perm_truth_idx=sub_perm_truth)
            score = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
            ll_w = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
            w_eff = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
            r_iso = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
            w_ll = torch.ones((B_q,), dtype=torch.float32, device=dev)
            score[idx] = sub_out.score.float()
            ll_w[idx] = sub_out.ll_weighted.float()
            w_eff[idx] = sub_out.w_eff.float()
            r_iso[idx] = sub_out.r_iso.float()
            w_ll[idx] = sub_out.w_ll.float()
            gr = None
            if return_grounding and sub_out.peak_grounding is not None:
                gr = torch.zeros((B_q, K, P), dtype=torch.float32, device=dev)
                gr[idx] = sub_out.peak_grounding.float()
            za = None
            if sub_out.z_absent is not None:
                za = torch.zeros((B_q,), dtype=torch.float32, device=dev)
                za[idx] = sub_out.z_absent.float()
            lib_full = None
            if sub_out.lib_out is not None and sub_out.lib_out.s_analog is not None:
                so = sub_out.lib_out
                sa = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
                se = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
                ha = torch.zeros((B_q,), dtype=torch.bool, device=dev)
                he = torch.zeros((B_q,), dtype=torch.bool, device=dev)
                sa[idx] = so.s_analog.float()
                se[idx] = so.s_exact.float()
                ha[idx] = so.has_analog.bool()
                he[idx] = so.has_exact.bool()
                lib_full = LibraryReadoutOut(pooled=score.new_zeros((B_q, K, self.cfg.d_model)), s_analog=sa, s_exact=se,
                                             has_analog=ha, has_exact=he)
            si_full = None
            if sub_out.s_int is not None:
                si_full = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
                si_full[idx] = sub_out.s_int.float()
            sc_full = None
            if sub_out.s_con is not None:
                sc_full = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
                sc_full[idx] = sub_out.s_con.float()
            scp_full = None
            if sub_out.s_con_perm is not None:
                scp_full = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
                scp_full[idx] = sub_out.s_con_perm.float()
            rp_full = pc_full = None
            if sub_out.r_iso_perm is not None and sub_out.perm_cols is not None:
                K_p = sub_out.r_iso_perm.shape[1]
                rp_full = torch.zeros((B_q, K_p), dtype=torch.float32, device=dev)
                pc_full = torch.zeros((B_q, K_p), dtype=torch.long, device=dev)
                rp_full[idx] = sub_out.r_iso_perm.float()
                pc_full[idx] = sub_out.perm_cols
            return IsoFormerOut(
                score, ll_w, w_eff, r_iso, w_ll, gr, za, lib_full, si_full, sub_out.gen_loss,
                sc_full, scp_full, rp_full, pc_full,
            )

        return self._forward_active(bb, bag, return_grounding=return_grounding,
                                    library_features=library_features, edge_limit=edge_limit,
                                    route_plan=route_plan,
                                    truth_inst_mask=truth_inst_mask,
                                    gen_lin_weight=gen_lin_weight, gen_miss_weight=gen_miss_weight,
                                    compute_s3_perm=compute_s3_perm, perm_truth_idx=perm_truth_idx)

    def _forward_active(
        self, bb: BackboneOut, bag: PeakBag, *, return_grounding: bool = False,
        library_features: LibraryEvidence | None = None,
        route_plan: NativeRoutePlan | None = None,
        route_rows: torch.Tensor | None = None, route_bags: int | None = None,
        edge_limit: int | None = None,
        truth_inst_mask: torch.Tensor | None = None,
        gen_lin_weight: float = 0.5,
        gen_miss_weight: float = 0.5,
        compute_s3_perm: bool = False,
        perm_truth_idx: torch.Tensor | None = None,
    ) -> IsoFormerOut:
        B_q, K, P = bag.inst_peak.shape
        d, H = self.cfg.d_model, self.cfg.n_heads
        dev = bag.mz.device
        if self.cfg.grass_tau > 0.0:
            w_grass = _soft_grass_bag_w(
                bag.w, bag.scan_idx, bag.valid, bag.scan_valid.shape[1], self.cfg.grass_tau
            )
            bag = bag._replace(w=w_grass)

        # 1. O(M) Graph Adapter + dynamic molecule token unpacking + O(F) fragment-atom binding & row context
        tok_adapt, mol_tokens, mol_valid, mol_n_tok = self._unpack_molecules(bb, max_atoms_hint=bag.max_atoms)

        # 2. Candidate-independent multi-scan Q_bag (100% formula-free!)
        q_peak, q_sum, q_peak_q, q_sum_q, cos, sin, scan_bias, rho_all, w_ll = self._encode_query_bag(bag)

        # 3. Dual-grounded (B_q, K, P, d) cell binding
        row_h = self._build_row_states(bb, tok_adapt, q_peak.dtype)
        stream_a, has_grid, lm_grid, ok, carrier_delta, phys_ctx, t_live, rp = self._stream_a_edges(
            bb, bag, q_peak, row_h, edge_limit
        )
        use_topology = self.library_topology is not None and library_features is not None
        use_joint_routes = use_topology and self.cfg.library_route_events != "none"
        frag_prob = (
            compute_peak_atom_membership(bb, t_live, rp, bag.inst_peak, has_grid, ok, mol_tokens.shape[1])
            if self.cfg.frag_atom_mask or (use_topology and not use_joint_routes)
            else None
        )
        stream_b = self.peak_atom(
            q_peak, mol_tokens, mol_valid, mol_n_tok, bag.cand_mol, bag.cand_valid,
            frag_prob=frag_prob, peak_has=has_grid,
        )
        conserved_pm = compute_conserved_peak_mass(bb, t_live) if (self.cfg.conserved_peak_mass and truth_inst_mask is not None) else None
        gen_loss = None
        if truth_inst_mask is not None:
            if phys_ctx is not None:
                log_p_hat_inst, p_hat_raw_inst, p_expl_inst = phys_ctx[1]
            else:
                log_p_hat_inst, p_hat_raw_inst, _d_odds, p_expl_inst = compute_inst_peak_arrays(bb, t_live, rp)
            gen_loss = generative_bilateral_loss(
                bb, log_p_hat_inst, p_hat_raw_inst, p_expl_inst, truth_inst_mask,
                lin_int_weight=gen_lin_weight, missing_mass_weight=gen_miss_weight,
                conserved_pm=conserved_pm,
            )

        cell = self.cell_q(q_peak)[:, None, :, :] + stream_a + stream_b
        if self.ann_proj is not None and bag.ann_table is not None and bag.cand_ann_idx is not None:
            ann_emb = self.ann_proj(_ann_table_to_features(bag.ann_table).to(cell.dtype))
            ann_idx = bag.cand_ann_idx.clamp(0, ann_emb.shape[0] - 1)
            cell = cell + F.embedding(ann_idx, ann_emb) * ok[..., None].to(cell.dtype)
        if self.comp_proj is not None:
            comp = self._hard_ctx_competition(has_grid, lm_grid, bag.ctx_mask, ok)
            cell = cell + self.comp_proj(comp.to(cell.dtype))
        h = F.gelu(self.cell_ln(cell)) * ok[..., None].to(cell.dtype)
        if library_features is not None:
            residual = self.library(h, library_features, bag.valid, bag.cand_valid)
            h = h + residual.to(h.dtype) * ok[..., None]

        # 4. Axial Comparative Stack (Arm 1A: Peak-axis only; Arm 1B: Peak-axis + Hard-Ctx Candidate-axis)
        # Detach `scan_bias` inside the K-replicated Axial stack so `flex_attention` backward performs ZERO
        # 38,400-way atomic adds into `(B_q, H, S, S)` (`scan_pair_mlp` trains cleanly via `Q_bag`'s 3 layers!).
        ax_scan_bias = scan_bias.detach()
        if self.training and cos.is_cuda and K > 1 and not (cos.requires_grad or sin.requires_grad):
            cos_r, sin_r = cos, sin
        else:
            cos_r = cos.repeat_interleave(K, dim=0)
            sin_r = sin.repeat_interleave(K, dim=0)
        struct_bias = self._compute_struct_bias(mol_tokens, bag.cand_mol, bag.cand_formula_id)
        ax_struct_bias = struct_bias.detach() if struct_bias is not None else None
        for layer in self.ax_layers:
            if self.cfg.grad_checkpoint and self.training:
                h = checkpoint(
                    layer,
                    h,
                    self.rope,
                    cos_r,
                    sin_r,
                    bag.valid,
                    bag.scan_idx,
                    ax_scan_bias,
                    bag.cand_valid,
                    bag.ctx_mask,
                    ax_struct_bias,
                    mol_tokens if layer.atom_cross is not None else None,
                    mol_valid if layer.atom_cross is not None else None,
                    mol_n_tok if layer.atom_cross is not None else None,
                    bag.cand_mol if layer.atom_cross is not None else None,
                    use_reentrant=False,
                )
            else:
                h = layer(
                    h,
                    self.rope,
                    cos_r,
                    sin_r,
                    bag.valid,
                    bag.scan_idx,
                    ax_scan_bias,
                    bag.cand_valid,
                    bag.ctx_mask,
                    ax_struct_bias,
                    mol_tokens=mol_tokens if layer.atom_cross is not None else None,
                    mol_valid=mol_valid if layer.atom_cross is not None else None,
                    mol_n_tok=mol_n_tok if layer.atom_cross is not None else None,
                    cand_mol=bag.cand_mol if layer.atom_cross is not None else None,
                )
        h = self.ax_ln(h)

        # 5. Scan-Aware + Peak-Aware Readout (fp32 for logit precision)
        with torch.autocast(dev.type, enabled=False):
            hf = h.float()
            log_w = torch.log(bag.w.clamp(min=1e-8))[:, None, :]  # (B_q, 1, P)
            # Multi-head peak attention pool
            a_logits = self.pool_attn(hf) + self.pool_attn_w[None, None, None, :] * log_w[..., None]  # (B_q, K, P, H)
            a_logits = a_logits.masked_fill(~ok[..., None], -1e9)
            a_w = torch.softmax(a_logits, dim=2) * ok[..., None].float()  # (B_q, K, P, H)
            val = self.pool_val(hf).view(B_q, K, P, H, d // H)
            peak_pool = (a_w[..., None] * val).sum(dim=2).reshape(B_q, K, d)

            # Per-scan soft-min / mean / max summary (veto-scan detector over Stream A+B embeddings, zero spec_ll leak)
            S_bag = bag.scan_valid.shape[1]
            s_emb = self.scan_score(hf)  # (B_q, K, P, d//2)
            # Average peaks within each scan slot s in 0..S_bag-1
            s_idx = bag.scan_idx[:, None, :, None].expand(B_q, K, P, 1)  # (B_q, K, P, 1)
            s_onehot = F.one_hot(s_idx.squeeze(-1).clamp(0, S_bag - 1), S_bag).float() * ok[..., None].float()
            # (B_q, K, S_bag, P) @ (B_q, K, P, d//2) -> (B_q, K, S_bag, d//2)
            s_cnt = s_onehot.sum(dim=2).clamp(min=1.0)  # (B_q, K, S_bag)
            s_has = (s_onehot.sum(dim=2) > 0) & bag.cand_valid[:, :, None]  # (B_q, K, S_bag)
            s_mean_emb = torch.matmul(s_onehot.transpose(-1, -2), s_emb) / s_cnt[..., None]

            s_pool_mask = (
                _dead_scan_veto_mask(s_has, s_onehot, has_grid, bag.w)
                if self.cfg.dead_scan_safe_smin
                else s_has
            )
            n_s = s_pool_mask.sum(dim=2, keepdim=True).clamp(min=1).float()
            scan_mean = (s_mean_emb * s_pool_mask[..., None].float()).sum(dim=2) / n_s
            s_for_min = torch.where(s_pool_mask[..., None], s_mean_emb, torch.full_like(s_mean_emb, 1e4))
            s_for_max = torch.where(s_has[..., None], s_mean_emb, torch.full_like(s_mean_emb, -1e4))
            has_any_s = s_pool_mask.any(dim=2, keepdim=True).float()
            # Smooth soft-min / soft-max across scans (temperature 1.0) for differentiable veto gradients
            scan_smin = -torch.logsumexp(-s_for_min, dim=2) * has_any_s
            scan_smax = torch.logsumexp(s_for_max, dim=2) * has_any_s

            pooled = self.post_pool_proj(torch.cat([peak_pool, scan_mean, scan_smin, scan_smax], dim=-1))
            fit_summary = (
                self._compute_fit_summary(bag, has_grid, ok)
                if (self.fit_summary_proj is not None or self.absent_head is not None)
                else None
            )
            if self.fit_summary_proj is not None and fit_summary is not None:
                pooled = pooled + self.fit_summary_proj(fit_summary) * bag.cand_valid[..., None].float()
            core_for_absent = None
            s_int = None
            r_int = None
            if self.intensity_physics is not None and phys_ctx is not None:
                peak_readout_core, inst_arrays = phys_ctx
                pooled_phys, core_for_absent, s_int, r_int = self.intensity_physics.readout_features(
                    bb, inst_arrays, peak_readout_core, bag.inst_for_all, bag.all_scan_valid,
                    bag.all_scan_ll, rho_all, bag.cand_valid, bag.ctx_mask,
                )
                pooled = pooled + pooled_phys
            con_out = None
            if self.mol_contrastive is not None:
                con_out = self.mol_contrastive(
                    q_peak_q, q_sum_q, bag.valid, mol_tokens, mol_valid,
                    bag.cand_mol, bag.cand_valid, bag.ctx_mask, bag.cand_formula_id,
                    fp_idx=bag.fp_idx, fp_val=bag.fp_val, fp_off=bag.fp_off,
                )
                pooled = pooled + con_out.pooled_delta
            r_omni = None
            if self.omni_r_scale is not None and self.omni_r_proj is not None and bb.omni_r_cell is not None:
                n_full_q = route_bags if route_bags is not None else B_q
                ro_full = bb.omni_r_cell.float().reshape(n_full_q, K)
                ro = ro_full.index_select(0, route_rows) if route_rows is not None else ro_full
                cv_f = bag.cand_valid.float()
                ro = ro * cv_f
                ctx_ok = bag.ctx_mask & bag.cand_valid
                has_ctx = ctx_ok.any(dim=1, keepdim=True)
                ro_best = torch.where(ctx_ok, ro, torch.full_like(ro, -1e9)).amax(dim=1, keepdim=True)
                ro_gap = torch.where(bag.cand_valid & has_ctx, ro - ro_best, 0.0)
                if bag.cand_formula_id is not None:
                    vf = bag.cand_formula_id >= 0
                    same_f = (bag.cand_formula_id[:, :, None] == bag.cand_formula_id[:, None, :]) & vf[:, :, None] & vf[:, None, :]
                    sf_ctx = same_f & ctx_ok[:, None, :]
                    has_sf = sf_ctx.any(dim=2)
                    sf_best = torch.where(sf_ctx, ro[:, None, :], torch.full((1, 1, 1), -1e9, device=dev)).amax(dim=2)
                    ro_fgap = torch.where(bag.cand_valid & has_sf, ro - sf_best, 0.0)
                else:
                    ro_fgap = ro_gap
                ro_feat = torch.stack(
                    [ro.clamp(-25.0, 25.0) / 5.0, ro_gap.clamp(-25.0, 25.0) / 5.0, ro_fgap.clamp(-25.0, 25.0) / 5.0],
                    dim=-1,
                ) * cv_f[..., None]
                r_omni = (self.omni_r_scale.float() * ro) * cv_f
                if self.training and self.cfg.omni_r_dropout > 0.0:
                    keep_ro = (torch.rand((B_q, 1), device=dev) >= self.cfg.omni_r_dropout).float()
                    ro_feat = ro_feat * keep_ro[..., None]
                    r_omni = r_omni * keep_ro
                    pooled = pooled + self.omni_r_proj(ro_feat) * (cv_f * keep_ro)[..., None]
                else:
                    pooled = pooled + self.omni_r_proj(ro_feat) * cv_f[..., None]
            ev_emb = self._compute_ev_embed(bag)
            if ev_emb is not None:
                pooled = pooled + ev_emb
            lib_out = None
            if self.library_donor is not None and library_features is not None:
                lib_out = self.library_donor.forward_detailed(
                    library_features, bag.valid, bag.cand_valid, bag.ctx_mask, bag.w, bag.cand_formula_id,
                )
                pooled = pooled + lib_out.pooled
            if self.post_cand is not None:
                pooled = self.post_cand(pooled, bag.cand_valid, bag.ctx_mask, struct_bias=struct_bias)
            r_iso = self.readout_head(pooled).squeeze(-1)
            if carrier_delta is not None:
                r_iso = r_iso + carrier_delta
            if r_int is not None:
                r_iso = r_iso + r_int
            if con_out is not None:
                r_iso = r_iso + con_out.r_con
            if r_omni is not None:
                r_iso = r_iso + r_omni
            if lib_out is not None and lib_out.r_lib is not None:
                r_iso = r_iso + lib_out.r_lib
            r_iso = r_iso * bag.cand_valid.float()  # (B_q, K)

            # 6. Exact kinetic likelihood aggregation with saturating multi-scan weight
            # eff_n(S) = S / (1 + S / scan_sat): ~S for S=1..4, saturates smoothly at scan_sat for S=19..106!
            s_tot = bag.n_scans_total.clamp(min=0.0)
            eff_n = s_tot / (1.0 + s_tot / self.cfg.scan_sat)
            w_eff_q = w_ll * eff_n  # (B_q,)
            # Weighted average spec_ll across ALL scans of the query (sum_s rho_all[q, s] = 1).
            # When detach_ll_in_ce=True during training, w_ll and rho_all still train cleanly while
            # discriminative S2/S3 CE cannot corrupt backbone Emission/RowHead generative spec_ll!
            ll_src = bag.all_scan_ll.detach() if (self.cfg.detach_ll_in_ce and self.training) else bag.all_scan_ll
            ll_avg = (ll_src * rho_all[:, None, :]).sum(dim=-1)  # (B_q, K)
            ll_weighted = (w_eff_q[:, None] * ll_avg) * bag.cand_valid.float()
            w_eff = w_eff_q[:, None].expand(B_q, K) * bag.cand_valid.float()
            score = ll_weighted + r_iso
            z_absent = (
                self._compute_absent_logit(
                    q_sum, pooled, fit_summary, score, r_iso, ll_avg, w_eff_q, bag,
                    core_for_absent=core_for_absent, lib_out=lib_out,
                )
                if (self.absent_head is not None and fit_summary is not None)
                else None
            )
            if z_absent is not None and con_out is not None and con_out.absent_delta is not None:
                z_absent = z_absent + con_out.absent_delta

            if use_topology:
                routes = staged = None
                if use_joint_routes and route_plan is not None:
                    live = self.cfg.library_route_events == "live"
                    if route_plan.active_count:
                        staged = staged_site_features(
                            rp.dead, t_live.table_row, rp.pi, route_plan,
                            bags=route_bags or B_q, candidates=K, peaks=P, live_pi=live,
                        )
                        if route_rows is not None:
                            staged = staged.index_select(0, route_rows)
                    else:
                        staged = r_iso.new_zeros((B_q, K, 4))
                elif use_joint_routes:
                    if any(x is None for x in (bb.fragment_routes, bb.frag_lo, bb.frag_hi, bb.formula_vec)):
                        raise ValueError("joint library topology requires native drawn fragment routes")
                    routes = JointSiteContext(
                        bb.fragment_routes, bb.frag_lo, bb.frag_hi, bb.peak_spec, t_live, rp,
                        bag.inst_peak, has_grid & ok, bb.formula_vec.shape[0],
                    )
                r_iso = r_iso + self.library_topology(
                    frag_prob, library_features, bag.valid, bag.cand_valid, routes=routes,
                    live_pi=self.cfg.library_route_events == "live", staged_features=staged,
                )
                score = ll_weighted + r_iso

        r_iso_perm = perm_cols = None
        if compute_s3_perm and self.training and B_q >= 2:
            r_iso_perm, perm_cols = self._forward_perm_r_iso(
                bag, mol_tokens.detach(), mol_valid, mol_n_tok,
                q_peak, q_peak_q, q_sum_q, cos, sin, ax_scan_bias,
                stream_a.detach(), has_grid, lm_grid, perm_truth_idx,
            )

        grounding = a_w.mean(dim=-1) if return_grounding else None
        return IsoFormerOut(
            score=score,
            ll_weighted=ll_weighted,
            w_eff=w_eff,
            r_iso=r_iso,
            w_ll=w_ll,
            peak_grounding=grounding,
            z_absent=z_absent,
            lib_out=lib_out if (lib_out is not None and lib_out.s_analog is not None) else None,
            s_int=s_int,
            gen_loss=gen_loss,
            s_con=con_out.s_con if con_out is not None else None,
            s_con_perm=con_out.s_con_perm if con_out is not None else None,
            r_iso_perm=r_iso_perm,
            perm_cols=perm_cols,
        )

    def _forward_perm_r_iso(
        self,
        bag: PeakBag,
        mol_tokens_det: torch.Tensor,
        mol_valid: torch.Tensor,
        mol_n_tok: torch.Tensor,
        q_peak: torch.Tensor,
        q_peak_q: torch.Tensor,
        q_sum_q: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ax_scan_bias: torch.Tensor,
        stream_a_det: torch.Tensor,
        has_grid: torch.Tensor,
        lm_grid: torch.Tensor,
        perm_truth_idx: torch.Tensor | None,
        max_k_perm: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Wrong-spectrum `r_iso` probe over up to `max_k_perm` candidates per active S3 bag (always including truth).

        Pairs bag `b`'s candidate molecules with rolled bag `(b - 1) % B_q`'s spectrum (reusing Q_bag & detached
        backbone mol_tokens: zero backbone re-run). Half the bags receive zero peak matches and half receive
        randomly permuted decoy peak-match grids from bag `(b - 1) % B_q` (defeating any `has_grid==0` dead-switch
        cheat while staying 100% independent of bag `b`'s truth vs decoys).
        """
        B_q, K, P = bag.inst_peak.shape
        d, H = self.cfg.d_model, self.cfg.n_heads
        dev = q_peak.device
        K_p = min(K, max_k_perm)

        # Select K_p columns per bag: always include truth_idx (if present), then ctx_mask rivals, then other valid.
        prio = bag.cand_valid.float() * (1.0 + bag.ctx_mask.float())
        if perm_truth_idx is not None:
            has_t = (perm_truth_idx >= 0) & (perm_truth_idx < K)
            b_ar = torch.arange(B_q, device=dev)
            t_pos = perm_truth_idx.clamp(0, K - 1)
            prio = prio.clone()
            prio[b_ar[has_t], t_pos[has_t]] = 4.0
        perm_cols = prio.topk(K_p, dim=1).indices  # (B_q, K_p)

        cand_mol_p = bag.cand_mol.gather(1, perm_cols)
        cand_valid_p = bag.cand_valid.gather(1, perm_cols)
        ctx_mask_p = bag.ctx_mask.gather(1, perm_cols)
        cand_fid_p = bag.cand_formula_id.gather(1, perm_cols) if bag.cand_formula_id is not None else None

        # Rolled spectrum tensors from bag (b - 1) % B_q
        q_peak_p = q_peak.roll(1, dims=0)
        q_peak_qp = q_peak_q.roll(1, dims=0)
        q_sum_qp = q_sum_q.roll(1, dims=0)
        valid_p = bag.valid.roll(1, dims=0)
        w_p = bag.w.roll(1, dims=0)
        scan_idx_p = bag.scan_idx.roll(1, dims=0)
        scan_valid_p = bag.scan_valid.roll(1, dims=0)
        cos_p = cos.roll(1, dims=0)
        sin_p = sin.roll(1, dims=0)
        ax_scan_bias_p = ax_scan_bias.roll(1, dims=0)
        ok_p = cand_valid_p[:, :, None] & valid_p[:, None, :]  # (B_q, K_p, P)

        # 50% realistic sparse decoy peak-match grids from rolled bag's non-truth columns / 50% zero-match
        decoy_ok = bag.cand_valid.clone()
        if perm_truth_idx is not None:
            has_t = (perm_truth_idx >= 0) & (perm_truth_idx < K)
            decoy_ok[torch.arange(B_q, device=dev)[has_t], perm_truth_idx.clamp(0, K - 1)[has_t]] = False
        decoy_prio = torch.where(decoy_ok, 1.0 + torch.rand((B_q, K), device=dev), torch.full((B_q, K), -1.0, device=dev))
        donor_cols = decoy_prio.topk(K_p, dim=1).indices.roll(1, dims=0)  # (B_q, K_p) in rolled bag's frame
        sa_src = stream_a_det.roll(1, dims=0)
        hg_src = has_grid.roll(1, dims=0)
        lm_src = lm_grid.roll(1, dims=0)
        sa_donor = sa_src.gather(1, donor_cols[:, :, None, None].expand(B_q, K_p, P, d))
        hg_donor = hg_src.gather(1, donor_cols[:, :, None].expand(B_q, K_p, P))
        lm_donor = lm_src.gather(1, donor_cols[:, :, None].expand(B_q, K_p, P))
        use_sparse = torch.rand((B_q, 1, 1), device=dev) < 0.5
        has_grid_p = use_sparse & ok_p & hg_donor
        stream_a_p = torch.where((use_sparse & ok_p)[..., None], sa_donor, torch.zeros_like(sa_donor))
        lm_grid_p = torch.where(has_grid_p, lm_donor, torch.zeros_like(lm_donor))

        stream_b_p = self.peak_atom(
            q_peak_p, mol_tokens_det, mol_valid, mol_n_tok, cand_mol_p, cand_valid_p,
            frag_prob=None, peak_has=has_grid_p,
        )
        cell_p = self.cell_q(q_peak_p)[:, None, :, :] + stream_a_p + stream_b_p
        if self.comp_proj is not None:
            comp_p = self._hard_ctx_competition(has_grid_p, lm_grid_p, ctx_mask_p, ok_p)
            cell_p = cell_p + self.comp_proj(comp_p.to(cell_p.dtype))
        h_p = F.gelu(self.cell_ln(cell_p)) * ok_p[..., None].to(cell_p.dtype)

        if self.training and cos_p.is_cuda and K_p > 1 and not (cos_p.requires_grad or sin_p.requires_grad):
            cos_rp, sin_rp = cos_p, sin_p
        else:
            cos_rp = cos_p.repeat_interleave(K_p, dim=0)
            sin_rp = sin_p.repeat_interleave(K_p, dim=0)
        struct_bias_p = self._compute_struct_bias(mol_tokens_det, cand_mol_p, cand_fid_p)
        ax_sb_p = struct_bias_p.detach() if struct_bias_p is not None else None
        for layer in self.ax_layers:
            if self.cfg.grad_checkpoint and self.training:
                h_p = checkpoint(
                    layer, h_p, self.rope, cos_rp, sin_rp, valid_p, scan_idx_p, ax_scan_bias_p,
                    cand_valid_p, ctx_mask_p, ax_sb_p,
                    mol_tokens_det if layer.atom_cross is not None else None,
                    mol_valid if layer.atom_cross is not None else None,
                    mol_n_tok if layer.atom_cross is not None else None,
                    cand_mol_p if layer.atom_cross is not None else None,
                    use_reentrant=False,
                )
            else:
                h_p = layer(
                    h_p, self.rope, cos_rp, sin_rp, valid_p, scan_idx_p, ax_scan_bias_p,
                    cand_valid_p, ctx_mask_p, ax_sb_p,
                    mol_tokens=mol_tokens_det if layer.atom_cross is not None else None,
                    mol_valid=mol_valid if layer.atom_cross is not None else None,
                    mol_n_tok=mol_n_tok if layer.atom_cross is not None else None,
                    cand_mol=cand_mol_p if layer.atom_cross is not None else None,
                )
        h_p = self.ax_ln(h_p)

        with torch.autocast(dev.type, enabled=False):
            hf = h_p.float()
            log_w = torch.log(w_p.clamp(min=1e-8))[:, None, :]
            a_logits = self.pool_attn(hf) + self.pool_attn_w[None, None, None, :] * log_w[..., None]
            a_logits = a_logits.masked_fill(~ok_p[..., None], -1e9)
            a_w = torch.softmax(a_logits, dim=2) * ok_p[..., None].float()
            val = self.pool_val(hf).view(B_q, K_p, P, H, d // H)
            peak_pool = (a_w[..., None] * val).sum(dim=2).reshape(B_q, K_p, d)

            S_bag = scan_valid_p.shape[1]
            s_emb = self.scan_score(hf)
            s_idx = scan_idx_p[:, None, :, None].expand(B_q, K_p, P, 1)
            s_onehot = F.one_hot(s_idx.squeeze(-1).clamp(0, S_bag - 1), S_bag).float() * ok_p[..., None].float()
            s_cnt = s_onehot.sum(dim=2).clamp(min=1.0)
            s_has = (s_onehot.sum(dim=2) > 0) & cand_valid_p[:, :, None]
            s_mean_emb = torch.matmul(s_onehot.transpose(-1, -2), s_emb) / s_cnt[..., None]
            s_pool_mask = (
                _dead_scan_veto_mask(s_has, s_onehot, has_grid_p, w_p)
                if self.cfg.dead_scan_safe_smin
                else s_has
            )
            n_s = s_pool_mask.sum(dim=2, keepdim=True).clamp(min=1).float()
            scan_mean = (s_mean_emb * s_pool_mask[..., None].float()).sum(dim=2) / n_s
            s_for_min = torch.where(s_pool_mask[..., None], s_mean_emb, torch.full_like(s_mean_emb, 1e4))
            s_for_max = torch.where(s_has[..., None], s_mean_emb, torch.full_like(s_mean_emb, -1e4))
            has_any_s = s_pool_mask.any(dim=2, keepdim=True).float()
            scan_smin = -torch.logsumexp(-s_for_min, dim=2) * has_any_s
            scan_smax = torch.logsumexp(s_for_max, dim=2) * has_any_s

            pooled_p = self.post_pool_proj(torch.cat([peak_pool, scan_mean, scan_smin, scan_smax], dim=-1))
            if self.fit_summary_proj is not None:
                bag_p_fit = bag._replace(w=w_p, cand_valid=cand_valid_p, ann_table=None, cand_ann_idx=None)
                fit_p = self._compute_fit_summary(bag_p_fit, has_grid_p, ok_p)
                pooled_p = pooled_p + self.fit_summary_proj(fit_p) * cand_valid_p[..., None].float()
            con_p = None
            if self.mol_contrastive is not None:
                con_p = self.mol_contrastive(
                    q_peak_qp, q_sum_qp, valid_p, mol_tokens_det, mol_valid,
                    cand_mol_p, cand_valid_p, ctx_mask_p, cand_fid_p,
                    fp_idx=bag.fp_idx, fp_val=bag.fp_val, fp_off=bag.fp_off,
                )
                pooled_p = pooled_p + con_p.pooled_delta
            if self.post_cand is not None:
                pooled_p = self.post_cand(pooled_p, cand_valid_p, ctx_mask_p, struct_bias=struct_bias_p)
            r_p = self.readout_head(pooled_p).squeeze(-1)
            if con_p is not None:
                r_p = r_p + con_p.r_con
            r_p = r_p * cand_valid_p.float()
        return r_p, perm_cols
