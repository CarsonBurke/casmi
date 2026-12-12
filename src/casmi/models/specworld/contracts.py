from __future__ import annotations

from dataclasses import dataclass

import torch

from casmi.core.molstore import MAX_K
from casmi.models.specworld.fragment_geometry import CUT_EDGE_WIDTH, PARENT_WIDTH


def _tensor(value: torch.Tensor, shape: tuple[int, ...], name: str, dtype: torch.dtype | None = None) -> None:
    if value.shape != shape:
        raise ValueError(f"{name} shape {tuple(value.shape)} != {shape}")
    if not (value.is_floating_point() if dtype is None else value.dtype == dtype):
        raise ValueError(f"{name} must have dtype {dtype or 'floating point'}")


@dataclass(frozen=True)
class SpecWorldConfig:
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
    smiles: list[list[str]]
    seed_indices: torch.Tensor
    log_probs: torch.Tensor
    valid: torch.Tensor
    formula_id: torch.Tensor | None = None


@dataclass(frozen=True)
class SpecWorldOut:
    spec_state: SpecAnalogState
    mol_state: MolState
    physics: PhysicsOut
    judge: JudgeOut
    edits: EditProposal | None = None
