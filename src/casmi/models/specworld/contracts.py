"""Frozen tensor contracts connecting SpecWorld's four mutually reinforcing modules.

All four SpecWorld modules share one `MolTrunk` and one `SpecAnalogTrunk` and communicate
strictly through these typed dataclasses:
  - Module 1 (`trunk.py`, `retrieve.py`): `MolBatch -> MolState`, `SpecAnalogBatch -> SpecAnalogState`,
    whole-formula-slice retrieval `Psi(M) · Phi(Q) -> Top-K_DB`.
  - Module 2 (`physics.py`): `(MolState, SpecAnalogState) -> PhysicsOut` (exact 2-cut + isotope cascade
    plus continuous unexplained-TIC residual channel + per-peak residual & per-atom error maps).
  - Module 3 (`judge.py`): `(MolState, SpecAnalogState, PhysicsOut) -> JudgeOut` (unified `{C_DB U C_Gen}`
    peak-atom complex + same-formula peak competition + top-16 antisymmetric subgraph-diff `IsoDiff` +
    truth-deleted unified softmax & calibrated `p_absent`).
  - Module 4 (`generator.py`): whole-structure proposals from shared spectral states and target formulas.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from casmi.molstore import MAX_K
from casmi.specworld.fragment_geometry import CUT_EDGE_WIDTH, PARENT_WIDTH


def _tensor(value: torch.Tensor, shape: tuple[int, ...], name: str, dtype: torch.dtype | None = None) -> None:
    if value.shape != shape:
        raise ValueError(f"{name} shape {tuple(value.shape)} != {shape}")
    if not (value.is_floating_point() if dtype is None else value.dtype == dtype):
        raise ValueError(f"{name} must have dtype {dtype or 'floating point'}")


@dataclass(frozen=True)
class SpecWorldConfig:
    """Shared dimensions and serving budgets for one unified SpecWorld model."""

    d_model: int = 256
    n_heads: int = 8
    mol_layers: int = 4
    spec_layers: int = 4
    judge_layers: int = 3
    k_slots: int = 8
    d_slot: int = 64
    max_analogs: int = 8
    top_k_db: int = 48
    top_k_gen: int = 24
    top_k_diff: int = 16
    wl_radii: int = 3
    dropout: float = 0.05

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.k_slots <= 0 or self.d_slot <= 0:
            raise ValueError("k_slots and d_slot must be positive")
        if self.top_k_diff <= 1:
            raise ValueError("top_k_diff must be >= 2 for pairwise antisymmetric comparison")


@dataclass(frozen=True)
class MolBatch:
    """Batched candidate molecular graphs (DB or generated, identical representation).

    Shapes:
      atom_feat:  (B, K, A, F_a) float32/bf16 cached atom features (zero RDKit in hot path)
      atom_mask:  (B, K, A)      bool valid atom mask
      bond_type:  (B, K, A, A)   int64 bond/distance code matrix (0 = no bond)
      wl_hash:    (B, K, A, R)   int64 canonical WL radius-0..R-1 local environment hashes
      frag_mask:  (B, K, F, A)   bool atom membership for up to F packed subgraphs (optional)
      frag_mass:  (B, K, F)      float64/float32 exact monoisotopic fragment mass (optional)
      frag_valid: (B, K, F)      bool valid fragment mask (optional)
      frag_cuts:  (B, K, F)      int8 native cut count (-1 for pad)
      frag_formula: (B, K, F)    int32 molecule-local subformula group (-1 for pad)
      frag_cut_edges: (B, K, F, MAX_K, 5) int16 (endpoints, order, conjugation, ring) per cut
      frag_parent: (B, K, F, 4)  int16 closest strict supersets using no more cuts (-1 if absent)
      frag_complement: (B,K,F)   int16 exact complement slot (-1 if absent)
      cand_valid: (B, K)         bool valid candidate mask
      formula_id: (B, K)         int64 per-query same-formula group id (-1 for pad)
      source_feat:(B, K, 3)      float32 strictly separated source indicators [is_db, is_np_db, log1p_curated_dbs]
    """

    atom_feat: torch.Tensor
    atom_mask: torch.Tensor
    bond_type: torch.Tensor
    wl_hash: torch.Tensor
    cand_valid: torch.Tensor
    formula_id: torch.Tensor
    frag_mask: torch.Tensor | None = None
    frag_mass: torch.Tensor | None = None
    frag_valid: torch.Tensor | None = None
    source_feat: torch.Tensor | None = None
    frag_cuts: torch.Tensor | None = None
    frag_formula: torch.Tensor | None = None
    frag_cut_edges: torch.Tensor | None = None
    frag_parent: torch.Tensor | None = None
    frag_complement: torch.Tensor | None = None

    def validate(self) -> None:
        b, k, a = self.atom_mask.shape
        _tensor(self.atom_feat, (b, k, a, self.atom_feat.size(-1)), "atom_feat")
        _tensor(self.atom_mask, (b, k, a), "atom_mask", torch.bool)
        _tensor(self.bond_type, (b, k, a, a), "bond_type", torch.int64)
        _tensor(self.wl_hash, (b, k, a, self.wl_hash.size(-1)), "wl_hash", torch.int64)
        _tensor(self.cand_valid, (b, k), "cand_valid", torch.bool)
        _tensor(self.formula_id, (b, k), "formula_id", torch.int64)
        if self.source_feat is not None:
            _tensor(self.source_feat, (b, k, 3), "source_feat")
        geometry = (self.frag_cuts, self.frag_formula, self.frag_cut_edges, self.frag_parent, self.frag_complement)
        if self.frag_mask is None:
            if self.frag_mass is not None or self.frag_valid is not None or any(x is not None for x in geometry):
                raise ValueError("fragment metadata requires frag_mask")
            return
        f = self.frag_mask.size(-2)
        _tensor(self.frag_mask, (b, k, f, a), "frag_mask", torch.bool)
        if self.frag_mass is not None:
            _tensor(self.frag_mass, (b, k, f), "frag_mass")
        if self.frag_valid is not None:
            _tensor(self.frag_valid, (b, k, f), "frag_valid", torch.bool)
        if any(x is not None for x in geometry):
            if any(x is None for x in geometry):
                raise ValueError("cut and cascade geometry must be supplied together")
            _tensor(self.frag_cuts, (b, k, f), "frag_cuts", torch.int8)
            _tensor(self.frag_formula, (b, k, f), "frag_formula", torch.int32)
            _tensor(self.frag_cut_edges, (b, k, f, MAX_K, CUT_EDGE_WIDTH), "frag_cut_edges", torch.int16)
            _tensor(self.frag_parent, (b, k, f, PARENT_WIDTH), "frag_parent", torch.int16)
            _tensor(self.frag_complement, (b, k, f), "frag_complement", torch.int16)


@dataclass(frozen=True)
class MolState:
    """Shared spectrum-independent molecular representation from Module 1 (`MolTrunk`).

    Shapes:
      h_atom:     (B, K, A, D)   per-atom latent states
      h_mol:      (B, K, D)      pooled molecular latent state
      psi_slots:  (B, K, S, D_s) compact factorized retrieval slots (cacheable in fp16)
      atom_mask:  (B, K, A)      bool valid atom mask
      cand_valid: (B, K)         bool valid candidate mask
      formula_id: (B, K)         int64 same-formula group id
      wl_hash:    (B, K, A, R)   int64 carried forward for exact antisymmetric subgraph-diff in Module 3
      h_frag:     (B, K, F, D)   optional per-2-cut-fragment latent states for Module 2
      frag_valid: (B, K, F)      optional valid fragment mask
    """

    h_atom: torch.Tensor
    h_mol: torch.Tensor
    psi_slots: torch.Tensor
    atom_mask: torch.Tensor
    cand_valid: torch.Tensor
    formula_id: torch.Tensor
    wl_hash: torch.Tensor
    h_frag: torch.Tensor | None = None
    frag_valid: torch.Tensor | None = None

    def validate(self, cfg: SpecWorldConfig) -> None:
        B, K, A, D = self.h_atom.shape
        if cfg.d_model != D:
            raise ValueError(f"h_atom dim {D} != cfg.d_model {cfg.d_model}")
        if self.h_mol.shape != (B, K, D):
            raise ValueError(f"h_mol shape {self.h_mol.shape} != {(B, K, D)}")
        if self.psi_slots.shape != (B, K, cfg.k_slots, cfg.d_slot):
            raise ValueError(
                f"psi_slots shape {self.psi_slots.shape} != {(B, K, cfg.k_slots, cfg.d_slot)}"
            )
        if self.atom_mask.shape != (B, K, A) or self.cand_valid.shape != (B, K):
            raise ValueError("mask shapes mismatch h_atom")


@dataclass(frozen=True)
class SpecAnalogBatch:
    """Multi-scan query spectrum + retrieved in-context library analogs.

    Shapes:
      peak_mz:        (B, P)       float64/float32 m/z across all scans of query Q
      peak_intensity: (B, P)       float32 sqrt-normalized intensity
      peak_scan_id:   (B, P)       int64 scan ordinal (0..S_max-1)
      peak_valid:     (B, P)       bool valid peak mask
      scan_adduct:    (B, S_max)   int64 adduct id per scan
      scan_ce:        (B, S_max, 3)float32 CE triplet (supports single, ramped [20,40,60], or NaN missing)
      scan_pmz:       (B, S_max)   float64/float32 precursor m/z per scan
      scan_polarity:  (B, S_max)   int64 (+1 / -1 / 0 pad)
      analog_peak_mz: (B, L, P_a)  float32 peak m/z of top-L library analogs (optional)
      analog_peak_int:(B, L, P_a)  float32 intensity of analog peaks (optional)
      analog_pmz:     (B, L)       float32 analog precursor m/z (for exact Delta_M shift alignment)
      analog_valid:   (B, L)       bool valid analog mask (supports radius dropout during training)
      analog_h_atom:  (B, L, A_a, D) optional cached MolTrunk atom states of the L analogs
      analog_atom_mask:(B, L, A_a) optional valid atom mask for analogs
      analog_adduct:   (B, L)     optional same-vocabulary adduct ID (-1 for pad)
      scan_domain:    (B, S_max)   optional int64 acquisition domain for mass calibration
    """

    peak_mz: torch.Tensor
    peak_intensity: torch.Tensor
    peak_scan_id: torch.Tensor
    peak_valid: torch.Tensor
    scan_adduct: torch.Tensor
    scan_ce: torch.Tensor
    scan_pmz: torch.Tensor
    scan_polarity: torch.Tensor
    analog_peak_mz: torch.Tensor | None = None
    analog_peak_int: torch.Tensor | None = None
    analog_pmz: torch.Tensor | None = None
    analog_valid: torch.Tensor | None = None
    analog_h_atom: torch.Tensor | None = None
    analog_atom_mask: torch.Tensor | None = None
    analog_adduct: torch.Tensor | None = None
    scan_domain: torch.Tensor | None = None

    def validate(self) -> None:
        b, p = self.peak_mz.shape
        s = self.scan_adduct.size(-1)
        _tensor(self.peak_mz, (b, p), "peak_mz")
        _tensor(self.peak_intensity, (b, p), "peak_intensity")
        _tensor(self.peak_scan_id, (b, p), "peak_scan_id", torch.int64)
        _tensor(self.peak_valid, (b, p), "peak_valid", torch.bool)
        _tensor(self.scan_adduct, (b, s), "scan_adduct", torch.int64)
        _tensor(self.scan_ce, (b, s, 3), "scan_ce")
        _tensor(self.scan_pmz, (b, s), "scan_pmz")
        _tensor(self.scan_polarity, (b, s), "scan_polarity", torch.int64)
        if self.scan_domain is not None:
            _tensor(self.scan_domain, (b, s), "scan_domain", torch.int64)
        if p and not s:
            raise ValueError("peaks require at least one scan")
        required = (self.analog_peak_int, self.analog_pmz, self.analog_valid)
        atoms = (self.analog_h_atom, self.analog_atom_mask)
        if self.analog_peak_mz is None:
            if any(x is not None for x in (*required, *atoms, self.analog_adduct)):
                raise ValueError("analog metadata requires analog_peak_mz")
            return
        if any(x is None for x in required):
            raise ValueError("analog peaks require intensities, precursor m/z and a validity mask")
        _, n_analogs, pa = self.analog_peak_mz.shape
        _tensor(self.analog_peak_mz, (b, n_analogs, pa), "analog_peak_mz")
        _tensor(self.analog_peak_int, (b, n_analogs, pa), "analog_peak_int")
        _tensor(self.analog_pmz, (b, n_analogs), "analog_pmz")
        _tensor(self.analog_valid, (b, n_analogs), "analog_valid", torch.bool)
        if self.analog_adduct is not None:
            _tensor(self.analog_adduct, (b, n_analogs), "analog_adduct", torch.int64)
        if (self.analog_h_atom is None) != (self.analog_atom_mask is None):
            raise ValueError("analog atom states and masks must be supplied together")
        if self.analog_h_atom is not None:
            _, _, a, d = self.analog_h_atom.shape
            _tensor(self.analog_h_atom, (b, n_analogs, a, d), "analog_h_atom")
            _tensor(self.analog_atom_mask, (b, n_analogs, a), "analog_atom_mask", torch.bool)


@dataclass(frozen=True)
class SpecAnalogState:
    """Shared spectrum + analog-shift representation from Module 1 (`SpecAnalogTrunk`).

    Shapes:
      h_peak:         (B, P, D)      peak tokens enriched with multi-scan neutral-loss & analog-shift context
      h_query:        (B, D)         pooled query spectrum representation
      phi_query:      (B, P, D_s)    per-peak query slot projections for whole-slice retrieval `Psi(M) · Phi(Q)`
      peak_shift_ev:  (B, P, 4)      explicit analog alignment evidence [max_zero_shift, max_delta_shift,
                                     analog_support_frac, unexplained_by_analogs]
      peak_valid:     (B, P)         bool valid peak mask
      peak_mz:        (B, P)         carried exact m/z for physical matching in Modules 2 & 3
      peak_intensity: (B, P)         carried peak weights
      precursor_mz:   (B,)           primary precursor m/z
      analog_atom_shift: (B, L, A_a) optional per-analog-atom shift score (direct edit-site pointer for Module 4)
      analog_support: (B, L) optional intensity-weighted per-donor peak alignment support
    """

    h_peak: torch.Tensor
    h_query: torch.Tensor
    phi_query: torch.Tensor
    peak_shift_ev: torch.Tensor
    peak_valid: torch.Tensor
    peak_mz: torch.Tensor
    peak_intensity: torch.Tensor
    precursor_mz: torch.Tensor
    analog_atom_shift: torch.Tensor | None = None
    analog_support: torch.Tensor | None = None

    def validate(self, cfg: SpecWorldConfig) -> None:
        B, P, D = self.h_peak.shape
        if cfg.d_model != D:
            raise ValueError(f"h_peak dim {D} != cfg.d_model {cfg.d_model}")
        if self.h_query.shape != (B, D):
            raise ValueError(f"h_query shape {self.h_query.shape} != {(B, D)}")
        if self.phi_query.shape != (B, P, cfg.d_slot):
            raise ValueError(f"phi_query shape {self.phi_query.shape} != {(B, P, cfg.d_slot)}")
        if self.peak_shift_ev.shape != (B, P, 4):
            raise ValueError(f"peak_shift_ev shape {self.peak_shift_ev.shape} != {(B, P, 4)}")


@dataclass(frozen=True)
class PhysicsOut:
    """Dual-channel fragmentation physics + residual error maps from Module 2 (`HybridFragPhysics`).

    Shapes:
      ll_2cut:        (B, K)         exact 2-cut + isotope cascade log-likelihood
      ll_unexplained: (B, K)         continuous unexplained-TIC / neutral-loss compatibility score
      ll_total:       (B, K)         combined physical score (strictly candidate-prior-free)
      peak_hit_prob:  (B, K, P)      predicted 2-cut explanation probability per observed peak
      peak_residual:  (B, K, P)      signed unexplained observed peak residual (feeds Modules 3 & 4!)
      atom_error:     (B, K, A)      per-atom discrepancy map (predicted-missing vs explained; guides Module 4!)
      missing_mass:   (B, K)         total predicted ion probability absent from observed spectrum
    """

    ll_2cut: torch.Tensor
    ll_unexplained: torch.Tensor
    ll_total: torch.Tensor
    peak_hit_prob: torch.Tensor
    peak_residual: torch.Tensor
    atom_error: torch.Tensor
    missing_mass: torch.Tensor

    def validate(self, B: int, K: int, P: int, A: int) -> None:
        if self.ll_2cut.shape != (B, K) or self.ll_unexplained.shape != (B, K) or self.ll_total.shape != (B, K):
            raise ValueError("physics log-likelihood shapes mismatch (B, K)")
        if self.peak_hit_prob.shape != (B, K, P) or self.peak_residual.shape != (B, K, P):
            raise ValueError("peak physics shapes mismatch (B, K, P)")
        if self.atom_error.shape != (B, K, A):
            raise ValueError("atom_error shape mismatch (B, K, A)")
        if self.missing_mass.shape != (B, K):
            raise ValueError("missing_mass shape mismatch (B, K)")


@dataclass(frozen=True)
class JudgeOut:
    """Unified `{C_DB U C_Gen}` comparative verdict from Module 3 (`ComplexJudge`).

    Shapes:
      spec_logits:    (B, K)         pure-spectrum unified logits (strictly SwapGuard-clean: no source prior)
      total_logits:   (B, K)         spec_logits + calibrated 3-param source prior (when source_feat provided)
      absent_logit:   (B,)           calibrated logit for `truth not in C_DB U C_Gen`
      p_absent:       (B,)           probability truth is absent from current bag (triggers Module 4!)
      diff_matrix:    (B, T, T)      strictly antisymmetric pairwise subgraph-diff logits on Top-T (`A = -A^T`)
      diff_indices:   (B, T)         candidate indices in `0..K-1` participating in `diff_matrix`
      pred_tanimoto:  (B, K)         optional reconstructed Morgan similarity in `[0, 1]` for calibration
      pred_exact_match: (B, K)     optional probability of an exact evaluation-key match
      pred_tanimoto_residual: (B, K) optional signed excess Morgan similarity over slate centrality
      diff_valid:     (B, T, T)      optional mask of eligible same-formula rival edges
    """

    spec_logits: torch.Tensor
    total_logits: torch.Tensor
    absent_logit: torch.Tensor
    p_absent: torch.Tensor
    diff_matrix: torch.Tensor
    diff_indices: torch.Tensor
    pred_tanimoto: torch.Tensor | None = None
    pred_exact_match: torch.Tensor | None = None
    pred_tanimoto_residual: torch.Tensor | None = None
    diff_valid: torch.Tensor | None = None

    def validate(self, B: int, K: int, T: int, *, atol: float = 1e-5) -> None:
        if self.spec_logits.shape != (B, K) or self.total_logits.shape != (B, K):
            raise ValueError("judge logit shapes mismatch (B, K)")
        if self.absent_logit.shape != (B,) or self.p_absent.shape != (B,):
            raise ValueError("absent shapes mismatch (B,)")
        if self.diff_matrix.shape != (B, T, T) or self.diff_indices.shape != (B, T):
            raise ValueError(f"diff_matrix/diff_indices must match (B={B}, T={T})")
        skew_err = (self.diff_matrix + self.diff_matrix.transpose(-1, -2)).abs().max().item()
        if skew_err > atol:
            raise ValueError(f"diff_matrix violates antisymmetry A = -A^T (max err {skew_err:.2e} > {atol})")
        if self.diff_valid is not None:
            mask = self.diff_valid
            if mask.shape != (B, T, T) or mask.dtype != torch.bool:
                raise ValueError("diff_valid must be a boolean finalist edge mask")
            if not torch.equal(mask, mask.transpose(-1, -2)) or mask.diagonal(dim1=-2, dim2=-1).any():
                raise ValueError("diff_valid must be symmetric with a clear diagonal")
            if (self.diff_matrix.masked_fill(mask, 0.) != 0.).any():
                raise ValueError("ineligible IsoDiff edges must have zero logits")
        for name, lower in (("pred_tanimoto", 0.), ("pred_exact_match", 0.), ("pred_tanimoto_residual", -1.)):
            value = getattr(self, name)
            if value is None:
                continue
            if value.shape != (B, K):
                raise ValueError(f"{name} shape {value.shape} != {(B, K)}")
            if not ((value >= lower) & (value <= 1.)).all():
                raise ValueError(f"{name} must contain finite values in [{lower:g}, 1]")


@dataclass(frozen=True)
class EditProposal:
    """Exact-formula candidate proposals emitted by Module 4.

    Each proposed candidate enters `MolBatch` with `source_feat = [0, 0, 0]` and is scored
    jointly alongside `C_DB` by Modules 2 & 3 on the exact same physical scale.
    """

    smiles: list[list[str]]
    seed_indices: torch.Tensor  # (B, K_gen) int64 index of analog/DB seed, -1 without a seed
    log_probs: torch.Tensor     # (B, K_gen) finite score on valid proposals, 0 when probability is unavailable
    valid: torch.Tensor         # (B, K_gen) bool formula-valid unique candidate mask
    formula_id: torch.Tensor | None = None  # (B, K_gen) explicit formula-menu index, -1 for pad


@dataclass(frozen=True)
class SpecWorldOut:
    """Full end-to-end SpecWorld forward output uniting all four modules."""

    spec_state: SpecAnalogState
    mol_state: MolState
    physics: PhysicsOut
    judge: JudgeOut
    edits: EditProposal | None = None
