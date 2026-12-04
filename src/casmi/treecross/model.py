"""TreeCrossFormer: factorized bidirectional Peak<->Atom + MIST/Fragmentation-Tree + Cleaved-Bond Cross-Encoder.

Key physical & anti-leakage properties (v3):
  1. Multi-scan bag encoder (`d_spec=384`, `6` layers) with Mass-RoPE, scan-relation bias (CE delta, adduct/polarity),
     and `q_strip_density` invariance across `<=6` train / `<=8` eval scans (`P=96` train / `P=128` eval).
  2. CountFP-seeded 6-layer Graphormer (`1/sqrt(nnz)` scaled, `fp_bit_dropout=0.30`) whose global token enriches atom
     contexts inside the graph encoder, then is **strictly dropped** before CrossHead KV (`LayerNorm`'d heavy atoms only)
     so CrossHead cannot shortcut via a 1-hop CountFP/corpus-prior `f(c)`.
  3. 0.08-ms candidate-specific fragmentation-tree pair bias `B_tree(c, i, j)` via one BF16 GEMM `O = M @ M.T`
     fused with cut-free MIST formula-difference `f_i - f_j` + cross-CE breakdown pair bias `B_mist(i, j)`.
  4. Ambiguity-gated on-the-fly **Cleaved-Bond Chemistry** (`single/multi/arom/hetero` cleaved counts + 1-GEMM
     `in_border`/`out_border` cleaved-endpoint atom pooling, excluding diagonal `5` and full-union corruption)
     + **Observed-Intensity Mass-Accounting Budget** (`0/1/2-cut-clean/2-cut-h2/subform-unexplained/unmatched`,
     `n_frags`-adjusted 2-cut excess, and per-scan `[min, mean, max, std]` coverage).
  5. Algebraic `f(c)` immunity via donor-centered matching/gauge (`0.50*ce_cent + 0.50*ce_adj`, `l_off=0.40, l_t=0.80`),
     upgraded training-only detached PoE prior absorber (`[z_mol, a_mean, log1p(n_atoms), log1p(n_frags)]`, discarded at
     eval), checkpointed wrong-formula swapped-spectrum `L_perm_var` (zeroed `ann`, exact `match_fragments`), and
     symmetric `Q=2048` owner-only FIFO `bi` queue.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from casmi.forward.model import ForwardConfig
from casmi.forward.model import MoleculeEncoder as GraphEncoder
from casmi.inverse.annotate import A_MATCHED, N_ELEMENTS, RDBE_WEIGHT
from casmi.inverse.fingerprint import FP_DIM
from casmi.inverse.fragments import N_FRAGMENT_CODES, N_FRAGMENT_STATS
from casmi.inverse.model import N_ANN_FEATURES, Fourier, annotation_features
from casmi.isoformer.library import LibraryDonorReadout, LibraryEvidence, LibraryReadoutOut
from casmi.isoformer.model import CandComparativeBlock, MassRoPE, PeakAttnBlock, ReLU2, _neg_mask
from casmi.molgraph import graph_pairs
from casmi.treecross.rag import FormulaDonorDiffRefiner

# Indices of key organic/NP elements in `casmi.chem.ELEMENTS`:
# ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", ...)
_KEY_ELEM_IDX = (0, 1, 2, 3, 4, 5)  # C, H, N, O, P, S
_HAL_ELEM_IDX = (6, 7, 8, 9)  # F, Cl, Br, I

N_CLEAVED_FEATURES = 8
N_BUDGET_FEATURES = 13
N_YIELD_BUDGET_FEATURES = 3
N_PREC_ISO_FEATURES = 6


@dataclass
class TreeCrossConfig:
    # Spectrum bag encoder (multi-scan)
    d_spec: int = 384
    spec_layers: int = 6
    spec_heads: int = 8
    spec_ffn_mult: int = 4
    n_fourier: int = 64
    n_adducts: int = 32
    p_max: int = 96
    s_max: int = 6

    # Molecule encoder (CountFP-seeded 6L Graphormer)
    d_mol: int = 256
    mol_layers: int = 6
    mol_heads: int = 8
    mol_ffn_mult: int = 4
    mol_hidden: int = 1024
    d_embed: int = 512
    a_max: int = 80
    use_fp_seed: bool = True
    fp_bit_dropout: float = 0.30

    # Factorized bidirectional TreeCrossAxial head
    d_cross: int = 256
    cross_layers: int = 3
    cross_heads: int = 8
    cross_ffn_mult: int = 4
    use_tree_bias: bool = True
    use_mist_bias: bool = True
    use_atom_update: bool = True
    use_comparative: bool = False
    use_cleaved_bond: bool = True
    use_intensity_budget: bool = True
    use_yield_head: bool = False
    use_view_bridge: bool = False
    use_ssmax: bool = False
    use_p2a_hit_bias: bool = False
    frag_dropout: float = 0.0
    use_library_rag: bool = False
    rag_dropout: float = 0.25
    rag_direct_gate_scale: float = 2.0
    rag_use_exact_flash_feat: bool = False
    rag_use_c1_readout: bool = False
    rag_c1_dropout: float = 0.45
    rag_c1_gate_scale: float = 8.0
    use_regio_donor_refiner: bool = False
    grad_checkpoint_layers: bool = True
    dropout: float = 0.10
    use_peak_comp: bool = False
    comp_same_formula_only: bool = True
    use_stepped_flag: bool = False
    grass_tau: float = 0.0
    use_dead_scan_veto: bool = False
    dead_scan_min_expl: float = 0.10
    dead_scan_good_thresh: float = 0.25
    use_nl_pair_bias: bool = False
    use_nl_triangle: bool = False
    use_prec_iso_obs: bool = False
    use_latent_ce: bool = False
    use_yield_latent_ce: bool = False
    denoise_mode: str = "raw"

    @classmethod
    def from_checkpoint(cls, config: dict) -> TreeCrossConfig:
        config = dict(config)
        config.setdefault("comp_same_formula_only", False)
        return cls(**config)


def load_warm_start(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Load the pretrained scorer while retaining the new residual initializers."""
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing_base = [
        k for k in missing
        if not (
            k.startswith((
                "peak_comp.",
                "post_cand.",
                "spec.stepped_cond.",
                "spec.scan_stepped_bias.",
                "spec.nl_bias.",
                "spec.latent_ce_est.",
                "spec.latent_ce_cond.",
                "spec.scan_latent_dce_bias.",
                "peak_coord_stepped.",
                "peak_coord_latent_ce.",
                "lib_readout.",
                "regio_refiner.",
            ))
            or (k.startswith("layers.") and ".cand." in k)
        )
    ]
    if missing_base or unexpected:
        raise RuntimeError(f"Incompatible warm start: missing base keys={missing_base}, unexpected keys={unexpected}")


def _recompute_scan_energy_dense(
    mz: torch.Tensor,
    pmz: torch.Tensor,
    w: torch.Tensor,
    peak_valid: torch.Tensor,
    scan_idx: torch.Tensor,
    s_valid: torch.Tensor,
) -> torch.Tensor:
    """Compile-friendly FP32 per-scan spectral energy summary `(B, S, 4)` without scatter_reduce."""
    S = s_valid.shape[1]
    dev = mz.device
    with torch.autocast(dev.type, enabled=False):
        si = scan_idx.clamp(0, S - 1)
        ar_s = torch.arange(S, device=dev)
        in_s = peak_valid[:, :, None] & (si[:, :, None] == ar_s[None, None, :])  # (B, P, S)
        wv = torch.where(peak_valid, w.float().clamp(min=0.0), 0.0)
        w_s = torch.where(in_s, wv[:, :, None], 0.0)  # (B, P, S)
        mz32 = mz.float()
        pmz32 = pmz.float().clamp(min=1.0)
        rel_mz = (mz32 / pmz32).clamp(0.0, 1.2)
        is_prec = ((mz32 - pmz32).abs() <= 1.5).float()
        neg_wlw = -wv * torch.log(wv.clamp(min=1e-8))

        w_sum = w_s.sum(dim=1).clamp(min=1e-8)  # (B, S)
        n_pk = in_s.float().sum(dim=1).clamp(min=2.0)
        f_prec = ((w_s * is_prec[:, :, None]).sum(dim=1) / w_sum).clamp(0.0, 1.0)
        mean_rmz = ((w_s * rel_mz[:, :, None]).sum(dim=1) / w_sum).clamp(0.0, 1.2)
        mean_rmz2 = (w_s * rel_mz.square()[:, :, None]).sum(dim=1) / w_sum
        std_rmz = torch.sqrt((mean_rmz2 - mean_rmz.square()).clamp(min=0.0) + 1e-6)
        h_raw = (torch.where(in_s, neg_wlw[:, :, None], 0.0).sum(dim=1) / w_sum + torch.log(w_sum)).clamp(min=0.0)
        w_ent = (h_raw / torch.log(n_pk)).clamp(0.0, 1.0)
        return torch.stack([f_prec, mean_rmz, std_rmz, w_ent], dim=-1) * s_valid[..., None].float()


def _apply_soft_grass_and_energy(
    mz: torch.Tensor,
    pmz: torch.Tensor,
    w: torch.Tensor,
    peak_valid: torch.Tensor,
    scan_idx: torch.Tensor,
    s_valid: torch.Tensor,
    grass_tau: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft `<1%` noise-grass downweighting `w * rel_i / (rel_i + tau)` per scan + exact recomputed `s_energy`."""
    S = s_valid.shape[1]
    dev = w.device
    with torch.autocast(dev.type, enabled=False):
        si = scan_idx.clamp(0, S - 1)
        ar_s = torch.arange(S, device=dev)
        in_s = peak_valid[:, :, None] & (si[:, :, None] == ar_s[None, None, :])
        wv = torch.where(peak_valid, w.float().clamp(min=0.0), 0.0)
        sc_max = torch.where(in_s, wv[:, :, None], 0.0).amax(dim=1)  # (B, S)
        denom = sc_max.gather(1, si).clamp(min=1e-12)
        rel_i = (wv / denom).square()  # exact I / I_max since w ~ sqrt(I)
        w_new = wv * (rel_i / (rel_i + float(grass_tau)))
        sc_sum = torch.where(in_s, w_new[:, :, None], 0.0).sum(dim=1)  # (B, S)
        norm = sc_sum.gather(1, si)
        w_out = torch.where(peak_valid & (norm > 1e-12), w_new / norm.clamp(min=1e-12), wv)
        s_energy_out = _recompute_scan_energy_dense(mz, pmz, w_out, peak_valid, scan_idx, s_valid)
        return w_out.to(w.dtype), s_energy_out


def _apply_dead_scan_veto(
    w: torch.Tensor,
    peak_valid: torch.Tensor,
    scan_idx: torch.Tensor,
    s_valid: torch.Tensor,
    s_energy: torch.Tensor,
    ann: torch.Tensor,
    *,
    min_expl: float = 0.10,
    good_thresh: float = 0.25,
    bag_f_ann: torch.Tensor | None = None,
    cand_formula_id: torch.Tensor | None = None,
    cand_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly candidate- and formula-label-blind dead/ringing scan veto.

    - Single-formula 3D `ann` (when `bag_f_ann` is absent): exact legacy 3D subformula coverage.
    - Mixed-formula compact `bag_f_ann (B, F_max, P, N_ANN)` + `cand_formula_id` or 4D `ann (B, C, P, N_ANN)`:
      symmetric max explained fraction across all active formulas / valid candidates in the slate (ignores `ann`
      when `bag_f_ann` is provided, guaranteeing exact formula-order permutation invariance).
    """
    use_f_ann = bag_f_ann is not None and cand_formula_id is not None
    if not use_f_ann and ann.dim() not in (3, 4):
        return peak_valid, s_valid, s_energy
    S = s_valid.shape[1]
    dev = w.device
    with torch.autocast(dev.type, enabled=False):
        si = scan_idx.clamp(0, S - 1)
        ar_s = torch.arange(S, device=dev)
        in_s = peak_valid[:, :, None] & (si[:, :, None] == ar_s[None, None, :])  # (B, P, S)
        wv = torch.where(peak_valid, w.float().clamp(min=0.0), 0.0)  # (B, P)
        sc_w = torch.where(in_s, wv[:, :, None], 0.0).sum(dim=1)  # (B, S)
        if use_f_ann:
            assert bag_f_ann is not None and cand_formula_id is not None
            F_max = bag_f_ann.shape[1]
            fid_c = cand_formula_id.long().clamp(0, F_max - 1)
            cv_ok = (cand_valid.bool() if cand_valid is not None else torch.ones_like(fid_c, dtype=torch.bool)) & (
                cand_formula_id >= 0
            )
            active_f = (F.one_hot(fid_c, F_max).bool() & cv_ok[..., None]).any(dim=1)  # (B, F_max)
            matched_f = (bag_f_ann[..., A_MATCHED] > 0) & peak_valid[:, None, :]  # (B, F_max, P)
            # (B, F_max, P) @ (B, P, S) -> (B, F_max, S)
            in_s_f = in_s.float()
            sc_m_f = torch.bmm(matched_f.float() * wv[:, None, :], in_s_f)
            expl_f = torch.where(
                s_valid[:, None, :] & active_f[:, :, None] & (sc_w[:, None, :] > 1e-8),
                sc_m_f / sc_w[:, None, :].clamp(min=1e-8),
                torch.full_like(sc_m_f, -1.0),
            )
            expl = expl_f.amax(dim=1)  # (B, S)
        elif ann.dim() == 4:
            matched_c = (ann[..., A_MATCHED] > 0) & peak_valid[:, None, :]  # (B, C, P)
            cv_ok = (
                cand_valid.bool()
                if cand_valid is not None
                else torch.ones((ann.shape[0], ann.shape[1]), dtype=torch.bool, device=dev)
            )
            sc_m_c = torch.bmm(matched_c.float() * wv[:, None, :], in_s.float())  # (B, C, S)
            expl_c = torch.where(
                s_valid[:, None, :] & cv_ok[:, :, None] & (sc_w[:, None, :] > 1e-8),
                sc_m_c / sc_w[:, None, :].clamp(min=1e-8),
                torch.full_like(sc_m_c, -1.0),
            )
            expl = expl_c.amax(dim=1)  # (B, S)
        else:
            matched = (ann[..., A_MATCHED] > 0) & peak_valid
            sc_m = torch.where(in_s & matched[:, :, None], wv[:, :, None], 0.0).sum(dim=1)
            expl = torch.where(s_valid & (sc_w > 1e-8), sc_m / sc_w.clamp(min=1e-8), torch.full_like(sc_w, -1.0))
        best = expl.amax(dim=1, keepdim=True)
        n_sv = s_valid.sum(dim=1, keepdim=True)
        is_dead = s_valid & (n_sv >= 2) & (best >= float(good_thresh)) & (expl < float(min_expl))
        keep_s = s_valid & ~is_dead
        keep_s = torch.where(keep_s.any(dim=1, keepdim=True), keep_s, s_valid)
        keep_p = peak_valid & keep_s.gather(1, si)
        keep_p = torch.where(keep_p.any(dim=1, keepdim=True), keep_p, peak_valid)
        s_energy_out = s_energy * keep_s[..., None].to(s_energy.dtype)
        return keep_p, keep_s, s_energy_out


class TreeCrossOut(NamedTuple):
    score: torch.Tensor  # (B_q, C) pure spectral ranking logit (ZERO PoE term!)
    poe_bias: torch.Tensor  # (B_q, C) training-only detached structure prior absorber (discarded at eval)
    z_spec: torch.Tensor  # (B_q, d_embed) unit spectrum-bag embedding (for cross-formula bi InfoNCE)
    z_mol: torch.Tensor  # (N_mol, d_embed) unit molecule embedding
    log_tau_bi: torch.Tensor  # () learnable InfoNCE temperature
    aux_peak_pred: torch.Tensor | None = None  # (B_q, P, 2) truth-only peak intensity/subformula anchor
    score_perm: torch.Tensor | None = None  # (B_perm, C) wrong-formula swapped-spectrum scores for anti-prior
    yield_logits: torch.Tensor | None = None  # (B_q, C, P) intensity-free per-peak log-yield logits
    frag_dropped: torch.Tensor | None = None  # (B_q,) bool group-level frag_dropout mask
    lib_out: LibraryReadoutOut | None = None  # optional copy-closed spectral-library RAG readout (`v6b`)
    h_base: torch.Tensor | None = None  # optional pre-RAG CrossHead representation `(B_q, C, d_cross)`
    z_bridge_a: torch.Tensor | None = None  # (B_br, d_embed) DualPol-Bridge view A embedding
    z_bridge_b: torch.Tensor | None = None  # (B_br, d_embed) DualPol-Bridge view B embedding
    z_spec_cv: torch.Tensor | None = None  # (B_cv, d_embed) disjoint cross-view embedding
    score_cv: torch.Tensor | None = None  # (B_cv, C) disjoint cross-view CrossHead logits
    log_tau_view: torch.Tensor | None = None  # () learnable DualPol-Bridge InfoNCE temperature
    ce_hat: torch.Tensor | None = None  # (B_q, S) predicted effective CE / 100.0 (when use_latent_ce=True)
    explained_bag: torch.Tensor | None = None  # (B_q, C) observed-intensity fraction explained by 0/1/2-cut fragments


class NormalizedFpEncoder(nn.Module):
    """CountFP MLP with exact `1/sqrt(nnz)` normalization + bit dropout to suppress corpus-vs-DB density priors."""

    def __init__(self, hidden: int, d_out: int, dropout: float = 0.10, fp_bit_dropout: float = 0.30):
        super().__init__()
        self.fp_bit_dropout = float(fp_bit_dropout)
        self.fp_weight = nn.Parameter(torch.randn(FP_DIM, hidden) / math.sqrt(150.0))
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.net = nn.Sequential(
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, d_out),
        )

    def forward(self, fp_idx: torch.Tensor, fp_val: torch.Tensor, fp_row: torch.Tensor, n_mols: int) -> torch.Tensor:
        dev = fp_idx.device
        dtype = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else self.fp_weight.dtype
        x = torch.zeros((n_mols, FP_DIM), dtype=dtype, device=dev)
        if fp_idx.numel() > 0:
            valid_fp = fp_val > 0
            vals = torch.log1p(fp_val.float()) * valid_fp.float()
            if self.training and self.fp_bit_dropout > 0.0:
                vals = F.dropout(vals, p=self.fp_bit_dropout, training=True)
            row_l = fp_row.long().clamp(0, n_mols - 1)
            nnz = torch.zeros(n_mols, dtype=torch.float32, device=dev).scatter_add_(0, row_l, valid_fp.float()).clamp(min=1.0)
            scale = torch.rsqrt(nnz) * math.sqrt(200.0)  # invariant to molecule size / CountFP density
            vals = (vals * scale[row_l]).to(dtype)
            x.index_put_((row_l, fp_idx.long().clamp(0, FP_DIM - 1)), vals, accumulate=True)
        return self.net(x @ self.fp_weight.to(dtype) + self.bias.to(dtype))


class GraphTowerNoLeak(nn.Module):
    """CountFP-seeded 6L Graphormer that enriches atoms with scaffold context, then DROPS `glob` before CrossHead KV."""

    def __init__(self, cfg: TreeCrossConfig):
        super().__init__()
        self.cfg = cfg
        self.fp = (
            NormalizedFpEncoder(cfg.mol_hidden, cfg.d_mol, cfg.dropout, cfg.fp_bit_dropout)
            if cfg.use_fp_seed
            else None
        )
        self.null_glob = nn.Parameter(torch.zeros(1, cfg.d_mol))
        self.graph = GraphEncoder(
            ForwardConfig(
                d_model=cfg.d_mol,
                n_layers=cfg.mol_layers,
                n_heads=cfg.mol_heads,
                ffn_mult=cfg.mol_ffn_mult,
                dropout=cfg.dropout,
                qk_norm=True,
                zero_init=True,
                relu2=True,
            ),
            global_input=True,
        )
        self.embed_out = nn.Linear(cfg.d_mol, cfg.d_embed)
        self.atom_ln = nn.LayerNorm(cfg.d_mol)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        n_mols: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(z_mol, atom_states, atom_valid, bond_adj, is_hetero)`."""
        if self.fp is not None:
            glob = self.fp(batch["fp_idx"], batch["fp_val"], batch["fp_row"], n_mols)
        else:
            glob = self.null_glob.expand(n_mols, -1)
        pair = graph_pairs(batch)
        g_feat = batch["g_feat"].long()
        x_flat, g = self.graph(
            g_feat,
            batch["g_kind"].long(),
            pair.long(),
            batch["g_mol_tok"].long(),
            glob,
            batch["g_mol"].long(),
        )
        # Gather ONLY heavy atoms 1..A (token 0 is `glob` -> strictly excluded from CrossHead KV!)
        A = batch["g_tok"].shape[1] - 1
        g_tok = batch["g_tok"][:n_mols, 1 : 1 + A].long()  # (N, A)
        n_atoms = (batch["g_len"][:n_mols].long() - 1).clamp(min=0, max=A)  # (N,)
        atom_valid = torch.arange(A, device=g.device)[None, :] < n_atoms[:, None]
        atom_states = self.atom_ln(x_flat[g_tok]) * atom_valid[..., None].to(x_flat.dtype)
        # Element index 0 is Carbon ("C") in casmi.chem.ELEMENTS -> heteroatom mask (N, O, P, S, halogens, ...)
        atom_elem = g_feat[g_tok, 0]
        is_hetero = (atom_elem != 0) & atom_valid
        z_mol = F.normalize(self.embed_out(g.float()), dim=-1, eps=1e-6)
        bond_adj = batch["mol_bond_adj"][:n_mols, :A, :A].long()  # (N, A, A) in 0..5
        return z_mol, atom_states, atom_valid, bond_adj, is_hetero


class MultiScanBagEncoder(nn.Module):
    """6-layer multi-scan spectrum bag encoder with Mass-RoPE, scan-pair bias, and `q_strip_density`."""

    def __init__(self, cfg: TreeCrossConfig):
        super().__init__()
        d = cfg.d_spec
        self.cfg = cfg
        self.fourier = Fourier(cfg.n_fourier)
        self.peak_in = nn.Sequential(
            nn.Linear(4 * cfg.n_fourier + 3, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.adduct_emb = nn.Embedding(cfg.n_adducts + 2, d)
        self.pol_emb = nn.Embedding(3, d)
        self.scan_cond = nn.Sequential(nn.Linear(2 * cfg.n_fourier + 8, d), nn.GELU(), nn.Linear(d, d))
        self.stepped_cond = nn.Linear(1, d, bias=False) if cfg.use_stepped_flag else None
        if self.stepped_cond is not None:
            nn.init.zeros_(self.stepped_cond.weight)
        self.prec_iso_cond = nn.Linear(N_PREC_ISO_FEATURES, d, bias=False) if cfg.use_prec_iso_obs else None
        if self.prec_iso_cond is not None:
            nn.init.zeros_(self.prec_iso_cond.weight)
        self.scan_pair_mlp = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, cfg.spec_heads))
        nn.init.zeros_(self.scan_pair_mlp[-1].weight)
        nn.init.zeros_(self.scan_pair_mlp[-1].bias)
        self.scan_stepped_bias = (
            nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, cfg.spec_heads))
            if cfg.use_stepped_flag
            else None
        )
        if self.scan_stepped_bias is not None:
            nn.init.zeros_(self.scan_stepped_bias[-1].weight)
            nn.init.zeros_(self.scan_stepped_bias[-1].bias)
        if cfg.use_latent_ce:
            # Candidate-independent latent CE estimator from (s_energy[4], s_pmz/1000, pol_onehot[3]) -> ce_hat in [0, 1.2]
            self.latent_ce_est = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))
            self.latent_ce_cond = nn.Linear(1, d, bias=False)
            nn.init.zeros_(self.latent_ce_cond.weight)
            self.scan_latent_dce_bias = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, cfg.spec_heads))
            nn.init.zeros_(self.scan_latent_dce_bias[-1].weight)
            nn.init.zeros_(self.scan_latent_dce_bias[-1].bias)
        else:
            self.latent_ce_est = None
            self.latent_ce_cond = None
            self.scan_latent_dce_bias = None
        self.nl_bias = (
            NeutralLossPairBias(cfg.spec_heads, use_triangle=cfg.use_nl_triangle)
            if cfg.use_nl_pair_bias
            else None
        )
        self.rope = MassRoPE(cfg.spec_heads, d // cfg.spec_heads)
        self.blocks = nn.ModuleList(
            PeakAttnBlock(d, cfg.spec_heads, cfg.spec_ffn_mult, cfg.dropout) for _ in range(cfg.spec_layers)
        )
        res_std = 0.02 / math.sqrt(max(2 * cfg.spec_layers, 1))
        for blk in self.blocks:
            nn.init.normal_(blk.out.weight, std=res_std)
            nn.init.normal_(blk.ffn[-1].weight, std=res_std)
        self.ln = nn.LayerNorm(d)
        self.pool_q = nn.Linear(d, 4)
        self.embed_out = nn.Linear(4 * d, cfg.d_embed)

    def estimate_latent_ce(
        self,
        pmz: torch.Tensor,
        valid: torch.Tensor,
        scan_idx: torch.Tensor,
        s_valid: torch.Tensor,
        s_pol: torch.Tensor,
        s_energy: torch.Tensor,
    ) -> torch.Tensor | None:
        """Predict per-scan effective CE / 100.0 from spectrum-only energy features `(B, S)` (zero candidate/CE leak)."""
        if self.latent_ce_est is None:
            return None
        B, S = s_valid.shape
        dev = s_valid.device
        with torch.autocast(dev.type, enabled=False):
            si = scan_idx.clamp(0, S - 1)
            ar_s = torch.arange(S, device=dev)
            in_s = valid[:, :, None] & (si[:, :, None] == ar_s[None, None, :])
            cnt_s = in_s.float().sum(dim=1).clamp(min=1.0)
            pmz_safe = torch.nan_to_num(pmz.float(), nan=0.0, posinf=0.0, neginf=0.0)
            s_pmz = (pmz_safe[:, :, None] * in_s.float()).sum(dim=1) / cnt_s
            se_safe = torch.nan_to_num(s_energy.float(), nan=0.0, posinf=0.0, neginf=0.0)
            pol_oh = F.one_hot(s_pol.long().clamp(0, 2), 3).float()
            feat = torch.cat([se_safe, (s_pmz / 1000.0)[..., None], pol_oh], dim=-1)
        raw = self.latent_ce_est(feat.to(self.latent_ce_est[0].weight.dtype)).squeeze(-1).float()
        return torch.where(s_valid, torch.sigmoid(raw) * 1.2, 0.0)

    def _scan_bias(
        self,
        s_valid: torch.Tensor,
        s_add: torch.Tensor,
        s_pol: torch.Tensor,
        s_ce: torch.Tensor,
        ce_hat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        known = torch.isfinite(s_ce) & (s_ce > 0.0)
        has = known.any(-1)  # (B, S)
        ce_m = torch.where(known, s_ce, 0.0).sum(-1) / known.sum(-1).clamp(min=1).float()
        B, S = s_valid.shape
        eye = torch.eye(S, device=s_valid.device, dtype=torch.bool)[None, :, :]
        same_add = (s_add[:, :, None] == s_add[:, None, :]).float()
        same_pol = (s_pol[:, :, None] == s_pol[:, None, :]).float()
        both_ce = (has[:, :, None] & has[:, None, :]).float()
        dce = torch.where(both_ce > 0.5, (ce_m[:, None, :] - ce_m[:, :, None]) / 50.0, 0.0).clamp(-3.0, 3.0)
        feat = torch.stack([eye.expand(B, S, S).float(), same_add, same_pol, both_ce, dce, dce.abs()], dim=-1)
        h = self.scan_pair_mlp[1](self.scan_pair_mlp[0](feat))  # (B, S, S, 32)
        w2 = self.scan_pair_mlp[2].weight.to(h.dtype).expand(B, -1, -1)  # (B, H, 32)
        b2 = self.scan_pair_mlp[2].bias.to(h.dtype)[None, :, None]
        sb = (torch.bmm(w2, h.flatten(1, 2).transpose(1, 2)) + b2).view(B, self.cfg.spec_heads, S, S)
        if self.scan_stepped_bias is not None:
            is_step = (known.sum(-1) >= 2).float()  # (B, S)
            si_f = is_step[:, :, None].expand(B, S, S)
            sj_f = is_step[:, None, :].expand(B, S, S)
            s_feat = torch.stack([si_f, sj_f, si_f * sj_f], dim=-1)
            hs = self.scan_stepped_bias[1](self.scan_stepped_bias[0](s_feat))
            ws2 = self.scan_stepped_bias[2].weight.to(hs.dtype).expand(B, -1, -1)
            bs2 = self.scan_stepped_bias[2].bias.to(hs.dtype)[None, :, None]
            sb = sb + (torch.bmm(ws2, hs.flatten(1, 2).transpose(1, 2)) + bs2).view(B, self.cfg.spec_heads, S, S)
        if self.scan_latent_dce_bias is not None and ce_hat is not None:
            both_v = (s_valid[:, :, None] & s_valid[:, None, :]).float()
            dce_h = torch.where(
                both_v > 0.5, (ce_hat[:, None, :] - ce_hat[:, :, None]) / 0.50, 0.0
            ).clamp(-3.0, 3.0)
            l_feat = torch.stack([dce_h, dce_h.abs()], dim=-1)
            hl = self.scan_latent_dce_bias[1](self.scan_latent_dce_bias[0](l_feat))
            wl2 = self.scan_latent_dce_bias[2].weight.to(hl.dtype).expand(B, -1, -1)
            bl2 = self.scan_latent_dce_bias[2].bias.to(hl.dtype)[None, :, None]
            sb = sb + (torch.bmm(wl2, hl.flatten(1, 2).transpose(1, 2)) + bl2).view(B, self.cfg.spec_heads, S, S)
        return sb

    def forward(
        self,
        mz: torch.Tensor,
        pmz: torch.Tensor,
        w: torch.Tensor,
        valid: torch.Tensor,
        scan_idx: torch.Tensor,
        adduct: torch.Tensor,
        polarity: torch.Tensor,
        ce: torch.Tensor,
        s_valid: torch.Tensor,
        s_add: torch.Tensor,
        s_pol: torch.Tensor,
        s_ce: torch.Tensor,
        s_energy: torch.Tensor,
        s_prec_iso: torch.Tensor | None = None,
        ce_hat: torch.Tensor | None = None,
        nl_static_feat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, P = mz.shape
        loss = (pmz.double() - mz).clamp(min=-50.0)
        w_pos = w.clamp(min=0.0)
        is_base = (w_pos >= 0.999 * w_pos.amax(dim=-1, keepdim=True).clamp(min=1e-6)).float()
        p_feat = torch.cat(
            [
                self.fourier(mz),
                self.fourier(loss),
                w_pos[..., None].float(),
                (torch.log(w_pos.clamp(min=1e-4)) / 10.0)[..., None].float(),
                is_base[..., None],
            ],
            dim=-1,
        )
        x = self.peak_in(p_feat)

        known = torch.isfinite(ce) & (ce > 0.0)
        has_ce = known.any(-1, keepdim=True).float()
        ce_mean = torch.where(known, ce, 0.0).sum(-1, keepdim=True) / known.sum(-1, keepdim=True).clamp(min=1).float()
        ce_hi = torch.where(known, ce, -1e9).amax(-1, keepdim=True)
        ce_lo = torch.where(known, ce, 1e9).amin(-1, keepdim=True)
        ce_sp = torch.where(has_ce > 0.5, ce_hi - ce_lo, 0.0)
        si = scan_idx.clamp(0, s_energy.shape[1] - 1)
        e_p = s_energy.gather(1, si[..., None].expand(B, P, 4))
        c_feat = torch.cat(
            [self.fourier(pmz.double()), has_ce, ce_mean / 100.0, ce_sp / 100.0, pmz[..., None] / 1000.0, e_p],
            dim=-1,
        )
        add_c = adduct.clamp(0, self.cfg.n_adducts + 1)
        pol_c = polarity.clamp(0, 2)
        x = x + self.scan_cond(c_feat) + self.adduct_emb(add_c) + self.pol_emb(pol_c)
        if self.stepped_cond is not None:
            is_stepped = (known.sum(-1, keepdim=True) >= 2).float().to(x.dtype)
            x = x + self.stepped_cond(is_stepped)
        if self.latent_ce_cond is not None:
            if ce_hat is None:
                ce_hat = self.estimate_latent_ce(pmz, valid, scan_idx, s_valid, s_pol, s_energy)
            if ce_hat is not None:
                ce_hat_p = ce_hat.gather(1, si)[..., None].to(x.dtype)
                x = x + self.latent_ce_cond(ce_hat_p)
        if self.prec_iso_cond is not None and s_prec_iso is not None:
            pi_p = s_prec_iso.gather(1, si[..., None].expand(B, P, N_PREC_ISO_FEATURES))
            x = x + self.prec_iso_cond(pi_p.to(x.dtype))
        x = x * valid[..., None].to(x.dtype)

        cos, sin = self.rope.angles(mz)
        sb = self._scan_bias(s_valid, s_add, s_pol, s_ce, ce_hat=ce_hat)
        S = sb.shape[2]
        # Atomic-free exact bilinear gather: p_bias[b, h, i, j] = sb[b, h, si[b, i], si[b, j]].
        # Replaces gather(1, pair_idx) whose backward caused 45,000-way tl.atomic_add contention (~21.6ms -> ~0.03ms).
        m_si = F.one_hot(si, S).to(sb.dtype)  # (B, P, S)
        p_bias = torch.matmul(torch.matmul(m_si[:, None], sb), m_si[:, None].transpose(-2, -1))
        if self.nl_bias is not None:
            p_bias = p_bias + self.nl_bias(mz, pmz, w, valid, static_feat=nl_static_feat).to(p_bias.dtype)
        eye_p = torch.eye(P, device=x.device, dtype=torch.bool)[None, None, :, :]
        p_bias = p_bias.masked_fill(~(valid[:, None, None, :] | eye_p), _neg_mask(p_bias.dtype))

        for blk in self.blocks:
            x = blk(x, self.rope, cos, sin, valid, si, sb, repeat_k=1, precomputed_attn_bias=p_bias)
        qp = self.ln(x) * valid[..., None].to(x.dtype)

        att = self.pool_q(qp).float().masked_fill(~valid[..., None], -1e9)
        pw = F.softmax(att, dim=1).to(qp.dtype)  # (B, P, 4)
        pooled = torch.einsum("bph,bpd->bhd", pw, qp).reshape(B, -1)
        z_spec = F.normalize(self.embed_out(pooled.float()), dim=-1, eps=1e-6)
        return qp, z_spec, cos, sin, sb


# 32 exact monoisotopic chemical neutral-loss masses (Da):
# 18 universal + 14 NP / glycoside / acyl / conjugate
_NEUTRAL_LOSS_MASSES: tuple[float, ...] = (
    # 18 universal: H2, CH2, CH3, CH4, NH3, H2O, HF, C2H2, HCN, CO, C2H4, CH2O, CH3OH, H2S, HCl, C2H2O, C3H6, CO2
    2.0156500645,
    14.0156500645,
    15.0234750967,
    16.0313001289,
    17.0265491011,
    18.0105646840,
    20.0062281950,
    26.0156500645,
    27.0108990367,
    27.9949146196,
    28.0313001289,
    30.0105646840,
    32.0262147485,
    33.9877212389,
    35.9766777142,
    42.0105646840,
    42.0469501934,
    43.9898292391,
    # 14 NP/glyco/acyl/conjugate: CH2O2, C2H4O2, SO3, HPO3, malonyl(C3H2O3), H3PO4, C7H6O2,
    # pentose(C5H8O4), deoxyhex(C6H10O4), coumaroyl(C9H6O2), hexose(C6H10O5), caffeoyl(C9H6O3),
    # glucuronide(C6H8O6), feruloyl(C10H8O3)
    46.0054793036,
    60.0211293681,
    79.9568150331,
    79.9663308894,
    86.0003939232,
    97.9768955734,
    122.0367794325,
    132.0422587361,
    146.0579088006,
    146.0367794325,
    162.0528234202,
    162.0316940521,
    176.0320879753,
    176.0473441166,
)
_PROTON_MASS = 1.007276466621


class NeutralLossPairBias(nn.Module):
    """Exact FP64 neutral-loss bank + multi-scale Fourier + precursor complementarity + optional Rank-8 Soft Triangle Update.

    Computed O(B_q) ONCE per spectrum bag. Strictly candidate-independent (SwapGuard-safe) and zero-init at step 0.
    """

    N_FEAT = 55  # 3 (dir/log_dmz/same_ion) + 32 (NL RBF) + 16 (Fourier) + 3 (prec comp) + 1 (log_w_ratio)

    def __init__(self, n_heads: int, *, use_triangle: bool = True):
        super().__init__()
        self.n_heads = int(n_heads)
        self.use_triangle = bool(use_triangle)
        self.register_buffer("nl_masses", torch.tensor(_NEUTRAL_LOSS_MASSES, dtype=torch.float64), persistent=False)
        # 8 log-spaced period scales from 0.01 Da to 500 Da -> angular frequencies 2*pi/scale
        scales = torch.logspace(math.log10(0.01), math.log10(500.0), 8, dtype=torch.float64)
        self.register_buffer("fourier_w", (2.0 * math.pi) / scales, persistent=False)

        self.in_proj = nn.Linear(self.N_FEAT, 32)
        if self.use_triangle:
            self.tri_l = nn.Linear(32, 8)
            self.tri_lg = nn.Linear(32, 8)
            self.tri_r = nn.Linear(32, 8)
            self.tri_rg = nn.Linear(32, 8)
            self.tri_ln = nn.LayerNorm(8)
            self.tri_out = nn.Linear(8, 32)
            nn.init.zeros_(self.tri_out.weight)
            nn.init.zeros_(self.tri_out.bias)
        else:
            self.tri_l = self.tri_lg = self.tri_r = self.tri_rg = self.tri_ln = self.tri_out = None

        self.out_proj = nn.Linear(32, self.n_heads)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def compute_static_features(
        mz: torch.Tensor,
        pmz: torch.Tensor,
        valid: torch.Tensor,
        nl_masses: torch.Tensor | None = None,
        fourier_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the 54 weight-independent FP64->FP32 neutral-loss/Fourier/complementarity pair channels `(B, P, P, 54)`."""
        dev = mz.device
        both_v = valid[:, :, None] & valid[:, None, :]  # (B, P, P)
        with torch.autocast(dev.type, enabled=False):
            nm = nl_masses if nl_masses is not None else torch.tensor(_NEUTRAL_LOSS_MASSES, dtype=torch.float64, device=dev)
            if fourier_w is None:
                scales = torch.logspace(math.log10(0.01), math.log10(500.0), 8, dtype=torch.float64)
                fw = ((2.0 * math.pi) / scales).to(dev)
            else:
                fw = fourier_w
            mz64 = mz.double()
            pmz64 = pmz.double()
            dmz_signed = mz64[:, :, None] - mz64[:, None, :]  # (B, P, P)
            abs_dmz = dmz_signed.abs()
            max_mz = torch.maximum(mz64[:, :, None], mz64[:, None, :]).clamp(min=1.0)

            tol_same = torch.clamp(15e-6 * max_mz, min=0.005)
            same_ion = torch.exp(-0.5 * (abs_dmz / tol_same).square())
            dir_sign = torch.tanh(dmz_signed / 0.05)
            log_dmz = torch.log1p(abs_dmz) / 6.0

            sigma_nl = torch.clamp(15e-6 * max_mz, min=0.004)
            nl_diff = (abs_dmz[..., None] - nm[None, None, None, :]) / sigma_nl[..., None]
            nl_rbf = torch.exp(-0.5 * nl_diff.square())

            ang = abs_dmz[..., None] * fw[None, None, None, :]
            fourier_feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

            mz_sum = mz64[:, :, None] + mz64[:, None, :]
            pmz_ref = 0.5 * (pmz64[:, :, None] + pmz64[:, None, :])
            tol_comp = torch.clamp(20e-6 * pmz_ref.clamp(min=1.0), min=0.006)
            comp_pos = torch.exp(-0.5 * ((mz_sum - (pmz_ref + _PROTON_MASS)) / tol_comp).square())
            comp_neg = torch.exp(-0.5 * ((mz_sum - (pmz_ref - _PROTON_MASS)) / tol_comp).square())
            comp_rad = torch.exp(-0.5 * ((mz_sum - pmz_ref) / tol_comp).square())

            static_feat = torch.cat(
                [
                    dir_sign.float()[..., None],
                    log_dmz.float()[..., None],
                    same_ion.float()[..., None],
                    nl_rbf.float(),
                    fourier_feat.float(),
                    comp_pos.float()[..., None],
                    comp_neg.float()[..., None],
                    comp_rad.float()[..., None],
                ],
                dim=-1,
            )
            return static_feat.masked_fill(~both_v[..., None], 0.0)

    def forward(
        self,
        mz: torch.Tensor,  # (B, P) float64
        pmz: torch.Tensor,  # (B, P) float32/float64
        w: torch.Tensor,  # (B, P) float32
        valid: torch.Tensor,  # (B, P) bool
        *,
        static_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dev = mz.device
        both_v = valid[:, :, None] & valid[:, None, :]  # (B, P, P)
        with torch.autocast(dev.type, enabled=False):
            lw = torch.log(w.float().clamp(min=1e-4))
            log_w_ratio = ((lw[:, None, :] - lw[:, :, None]) / 5.0).clamp(-3.0, 3.0)
            sf = (
                static_feat
                if static_feat is not None
                else self.compute_static_features(mz, pmz, valid, self.nl_masses, self.fourier_w)
            )
            feat = torch.cat([sf, log_w_ratio[..., None]], dim=-1)
            feat = feat.masked_fill(~both_v[..., None], 0.0)

        dtype = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else self.in_proj.weight.dtype
        z = F.gelu(self.in_proj(feat.to(dtype)))
        if self.use_triangle and self.tri_l is not None:
            l_t = self.tri_l(z) * torch.sigmoid(self.tri_lg(z))
            r_t = self.tri_r(z) * torch.sigmoid(self.tri_rg(z))
            mask_f = both_v[..., None].to(z.dtype)
            l_t = l_t * mask_f
            r_t = r_t * mask_f
            p_valid_cnt = valid.float().sum(dim=-1).clamp(min=1.0)
            # Compute triangle contraction in FP32 for FP16 safety (B*8 tiny PxP GEMMs)
            l_32 = l_t.float().permute(0, 3, 1, 2)  # (B, 8, P, P)
            r_32 = r_t.float().permute(0, 3, 1, 2)  # (B, 8, P, P)
            tri = torch.matmul(l_32, r_32).permute(0, 2, 3, 1) / torch.sqrt(p_valid_cnt)[:, None, None, None]
            z = z + self.tri_out(self.tri_ln(tri.to(z.dtype)))
            z = z * mask_f
        return self.out_proj(z).permute(0, 3, 1, 2).contiguous()


class MISTPairBias(nn.Module):
    """Cut-free MIST formula-difference `f_i - f_j` + cascade subset + cross-CE breakdown pair bias `(B_q, H, P, P)`."""

    N_FEAT = 14

    def __init__(self, n_heads: int):
        super().__init__()
        self.register_buffer("rdbe_w", torch.as_tensor(RDBE_WEIGHT, dtype=torch.float32), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(self.N_FEAT, 32), nn.GELU(), nn.Linear(32, n_heads))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        ann: torch.Tensor,
        w: torch.Tensor,
        ce: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(ann.device.type, enabled=False):
            f = ann[..., :N_ELEMENTS].float()
            matched = (ann[..., A_MATCHED] > 0) & valid
            both_m = (matched[:, :, None] & matched[:, None, :]).float()

            df = f[:, :, None, :] - f[:, None, :, :]
            is_sub_ji = (df >= -1e-4).all(dim=-1).float() * both_m
            is_sub_ij = (df <= 1e-4).all(dim=-1).float() * both_m
            same_sub = ((df.abs() < 1e-4).all(dim=-1)).float() * both_m

            key_df = df[..., _KEY_ELEM_IDX]
            hal_df = df[..., _HAL_ELEM_IDX].sum(dim=-1, keepdim=True)
            elem_df = torch.cat([key_df, hal_df], dim=-1)
            elem_feat = torch.sign(elem_df) * torch.log1p(elem_df.abs()) * both_m[..., None]

            rdbe = 1.0 + (f * self.rdbe_w).sum(dim=-1)
            d_rdbe = ((rdbe[:, :, None] - rdbe[:, None, :]) / 5.0).clamp(-3.0, 3.0) * both_m

            lw = torch.log(w.float().clamp(min=1e-4))
            log_w_ratio = ((lw[:, None, :] - lw[:, :, None]) / 5.0).clamp(-3.0, 3.0)

            known = torch.isfinite(ce) & (ce > 0.0)
            has_ce = known.any(-1)
            ce_m = torch.where(known, ce, 0.0).sum(-1) / known.sum(-1).clamp(min=1).float()
            both_ce = (has_ce[:, :, None] & has_ce[:, None, :]).float()
            dce = torch.where(both_ce > 0.5, (ce_m[:, None, :] - ce_m[:, :, None]) / 50.0, 0.0).clamp(-3.0, 3.0)

            feat = torch.cat(
                [
                    is_sub_ji[..., None],
                    is_sub_ij[..., None],
                    same_sub[..., None],
                    elem_feat,
                    d_rdbe[..., None],
                    log_w_ratio[..., None],
                    dce[..., None],
                    both_ce[..., None],
                ],
                dim=-1,
            )
            h = self.mlp[1](self.mlp[0](feat))  # (B, P, P, 32)
            B, P = ann.shape[:2]
            w2 = self.mlp[2].weight.to(h.dtype).expand(B, -1, -1)  # (B, H, 32)
            b2 = self.mlp[2].bias.to(h.dtype)[None, :, None]
            return (torch.bmm(w2, h.flatten(1, 2).transpose(1, 2)) + b2).view(B, -1, P, P)


class FragTreePairBias(nn.Module):
    """0.08-ms candidate-specific fragmentation-tree pair bias via ONE BF16 GEMM `O = M @ M.T`."""

    def __init__(self, n_heads: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, n_heads))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, frag_mask: torch.Tensor, n_atoms: torch.Tensor) -> torch.Tensor:
        if frag_mask.device.type == "cuda":
            from casmi.device import amp_dtype

            dt = amp_dtype(frag_mask.device) or torch.float32
            m_bf = frag_mask.to(dt)
        else:
            m_bf = frag_mask.float()
        overlap = torch.bmm(m_bf, m_bf.transpose(1, 2)).float()
        sz = frag_mask.float().sum(dim=-1)
        sz_i = sz[:, :, None]
        sz_j = sz[:, None, :]
        both = ((sz_i > 0.5) & (sz_j > 0.5)).float()
        cont_ji = (overlap / sz_j.clamp(min=1.0)) * both
        cont_ij = (overlap / sz_i.clamp(min=1.0)) * both
        jacc = (overlap / (sz_i + sz_j - overlap).clamp(min=1.0)) * both
        disjoint = (overlap < 0.5).float()
        comp = disjoint * ((sz_i + sz_j) / n_atoms.float().clamp(min=1.0)[:, None, None]).clamp(max=1.5) * both
        feat = torch.stack([cont_ji, cont_ij, jacc, comp, both], dim=-1)
        h = self.mlp[1](self.mlp[0](feat))  # (N, P, P, 16)
        N, P = frag_mask.shape[:2]
        w2 = self.mlp[2].weight.to(h.dtype).expand(N, -1, -1)  # (N, H, 16)
        b2 = self.mlp[2].bias.to(h.dtype)[None, :, None]
        return (torch.bmm(w2, h.flatten(1, 2).transpose(1, 2)) + b2).view(N, -1, P, P)


def _qk_ssmax_scale(
    log_scale: torch.Tensor,
    ssmax_alpha: torch.Tensor,
    valid_kv: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Per-head learnable logit scale + positive-clamped SSMax (`(1 + softplus(a)*log(N/32)).clamp(0.25)`)."""
    n_kv = valid_kv.float().sum(dim=-1).clamp(min=2.0)  # (N,)
    log_ratio = torch.log(n_kv / 32.0)[:, None]  # (N, 1)
    ss = (1.0 + F.softplus(ssmax_alpha.float())[None, :] * log_ratio).clamp(min=0.25)  # (N, H)
    base = torch.exp(log_scale.float().clamp(-1.0, 3.0))[None, :]  # (1, H)
    return (base * ss)[:, :, None, None].to(dtype)


class CrossAttn(nn.Module):
    """Pre-norm multi-head cross-attention with QK RMSNorm, optional learnable SSMax scale, and optional pair bias."""

    def __init__(self, d: int, heads: int, dropout: float = 0.0, *, use_ssmax: bool = False):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.use_ssmax = bool(use_ssmax)
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        if self.use_ssmax:
            self.log_scale = nn.Parameter(torch.zeros(heads))
            self.ssmax_alpha = nn.Parameter(torch.full((heads,), -2.0))
        else:
            self.log_scale = None
            self.ssmax_alpha = None
        nn.init.normal_(self.out.weight, std=0.02)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        x: torch.Tensor,
        kv: torch.Tensor,
        kv_valid: torch.Tensor,
        *,
        attn_bias: torch.Tensor | None = None,
        bias_premasked: bool = False,
    ) -> torch.Tensor:
        N, Lq, d = x.shape
        H, hd = self.heads, self.hd
        q = self.q(self.ln_q(x)).view(N, Lq, H, hd).transpose(1, 2)
        k, v = self.kv(self.ln_kv(kv)).view(N, -1, 2, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = F.rms_norm(q, (hd,)).to(v.dtype), F.rms_norm(k, (hd,)).to(v.dtype)
        if self.log_scale is not None and self.ssmax_alpha is not None:
            q = q * _qk_ssmax_scale(self.log_scale, self.ssmax_alpha, kv_valid, q.dtype)
        any_kv = kv_valid.any(dim=-1, keepdim=True)
        if attn_bias is not None:
            if bias_premasked and attn_bias.dtype == q.dtype and attn_bias.is_contiguous():
                bias = attn_bias
            else:
                safe_kv = kv_valid | (~any_kv & (torch.arange(kv.shape[1], device=kv.device)[None, :] == 0))
                neg = _neg_mask(q.dtype)
                bias = torch.where(safe_kv[:, None, None, :], attn_bias.to(q.dtype).clamp(min=neg), neg).contiguous()
            if q.is_cuda:
                with sdpa_kernel(
                    [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
                    set_priority=True,
                ):
                    a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            else:
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        else:
            safe_kv = kv_valid | (~any_kv & (torch.arange(kv.shape[1], device=kv.device)[None, :] == 0))
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_kv[:, None, None, :])
        out = self.drop(self.out(a.transpose(1, 2).reshape(N, Lq, d)))
        return out * any_kv[:, None, :].to(out.dtype)


class BondNeighborAttn(nn.Module):
    """1-layer bond-biased atom self-attention propagating corroboration/falsification along chemical bonds."""

    def __init__(
        self,
        d: int,
        heads: int,
        dropout: float = 0.0,
        *,
        use_ssmax: bool = False,
        layerscale_init: float = 0.0,
    ):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.use_ssmax = bool(use_ssmax)
        self.ln = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.bond_bias = nn.Embedding(6, heads)  # 0=no bond, 1..4=bond type, 5=self
        nn.init.zeros_(self.bond_bias.weight)
        if self.use_ssmax:
            self.log_scale = nn.Parameter(torch.zeros(heads))
            self.ssmax_alpha = nn.Parameter(torch.full((heads,), -2.0))
        else:
            self.log_scale = None
            self.ssmax_alpha = None
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.out.weight, std=0.02)
        nn.init.zeros_(self.out.bias)
        self.ls = nn.Parameter(torch.full((d,), float(layerscale_init))) if layerscale_init > 0.0 else None

    def forward(
        self,
        a: torch.Tensor,
        atom_valid: torch.Tensor,
        bond_adj: torch.Tensor,
        *,
        precomputed_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N, A, d = a.shape
        H, hd = self.heads, self.hd
        q, k, v = self.qkv(self.ln(a)).view(N, A, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = F.rms_norm(q, (hd,)).to(v.dtype), F.rms_norm(k, (hd,)).to(v.dtype)
        if self.log_scale is not None and self.ssmax_alpha is not None:
            q = q * _qk_ssmax_scale(self.log_scale, self.ssmax_alpha, atom_valid, q.dtype)
        if precomputed_bias is not None:
            bias = precomputed_bias
        else:
            if not torch.is_grad_enabled():
                bias = self.bond_bias(bond_adj.clamp(0, 5)).permute(0, 3, 1, 2).to(q.dtype).contiguous()
            else:
                codes = torch.arange(6, device=a.device)[None, :, None, None]
                onehot = (bond_adj.clamp(0, 5)[:, None] == codes).to(q.dtype)
                bias = torch.bmm(self.bond_bias.weight.T.to(q.dtype).expand(N, -1, -1), onehot.flatten(2)).view(N, H, A, A)
                bias = bias.to(q.dtype)
            eye = torch.eye(A, device=a.device, dtype=torch.bool)[None, None, :, :]
            bias = bias.masked_fill(~(atom_valid[:, None, None, :] | eye), _neg_mask(bias.dtype))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        upd = self.drop(self.out(out.transpose(1, 2).reshape(N, A, d)))
        if self.ls is not None:
            upd = upd * self.ls.to(upd.dtype)
        return a + upd * atom_valid[..., None].to(a.dtype)


def _formula_group_mask(cand_valid: torch.Tensor, cand_formula_id: torch.Tensor | None) -> torch.Tensor:
    peers = cand_valid[:, :, None] & cand_valid[:, None, :]
    if cand_formula_id is not None:
        peers = (
            peers
            & (cand_formula_id[:, :, None] >= 0)
            & (cand_formula_id[:, None, :] >= 0)
            & (cand_formula_id[:, :, None] == cand_formula_id[:, None, :])
        )
    return peers


def _allow_self(peers: torch.Tensor) -> torch.Tensor:
    return peers | torch.eye(peers.shape[-1], device=peers.device, dtype=torch.bool)


class PeakCompHead(nn.Module):
    """Summarize the same-formula rivals' evidence at each peak."""

    def __init__(self, d: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, d))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(
        self,
        frag_code: torch.Tensor,
        frag_stat: torch.Tensor,
        valid: torch.Tensor,
        log_q: torch.Tensor | None,
        peers: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        hit = (frag_code > 0) & valid
        cuts = torch.where(hit, (frag_code.long() - 1) // 10, 3).float()
        unambig = torch.where(hit, torch.exp(-frag_stat[..., 0].float().clamp(min=0)), 0.0)
        if peers is None:
            count = valid.sum(dim=1, keepdim=True)
            hits = hit.sum(dim=1, keepdim=True)
            total_unambig = unambig.double().sum(dim=1, keepdim=True).float()
            min_cuts = cuts.masked_fill(~valid, torch.inf).amin(dim=1, keepdim=True)
        else:
            # Address each group by its first valid candidate. Only the lookup uses C x C storage.
            slots = torch.arange(peers.shape[-1], device=peers.device)
            group = torch.where(peers, slots, peers.shape[-1]).amin(dim=-1).clamp_max(peers.shape[-1] - 1)
            group = group[..., None].expand_as(frag_code)
            count = peers.sum(dim=-1, keepdim=True)
            hits = torch.zeros_like(frag_code, dtype=torch.int32).scatter_add(1, group, hit.int()).gather(1, group)
            unambig64 = unambig.double()
            total_unambig = torch.zeros_like(unambig64).scatter_add(1, group, unambig64).gather(1, group).float()
            min_cuts = torch.full_like(cuts, torch.inf).scatter_reduce(
                1, group, cuts.masked_fill(~valid, torch.inf), reduce="amin",
            ).gather(1, group)

        reach = hits / count.clamp(min=1)
        yield_margin = torch.zeros_like(unambig)
        if log_q is not None:
            log_q = log_q.detach().float()
            if peers is not None:
                empty = torch.full_like(log_q, -torch.inf)
                best = empty.scatter_reduce(
                    1, group, log_q.masked_fill(~valid, -torch.inf), reduce="amax",
                ).gather(1, group)
                at_best = valid & (log_q == best)
                n_best = torch.zeros_like(hits).scatter_add(1, group, at_best.int()).gather(1, group)
                second = empty.scatter_reduce(
                    1, group, log_q.masked_fill(~(valid & ~at_best), -torch.inf), reduce="amax",
                ).gather(1, group)
                best_other = torch.where(at_best & (n_best == 1), second, best)
                yield_margin = torch.where(count > 1, ((log_q - best_other) / 4).clamp(-2, 2), 0.0)
            elif log_q.shape[1] > 1:
                best, idx = log_q.masked_fill(~valid, -torch.inf).topk(2, dim=1)
                slot = torch.arange(log_q.shape[1], device=log_q.device)[None, :, None]
                best_other = torch.where(slot == idx[:, :1], best[:, 1:], best[:, :1])
                yield_margin = torch.where(count > 1, ((log_q - best_other) / 4).clamp(-2, 2), 0.0)

        features = torch.stack((
            reach.expand_as(unambig),
            hit * (1 - reach),
            ~hit * reach,
            yield_margin,
            (min_cuts - cuts) / 2,
            unambig - total_unambig / count.clamp(min=1),
        ), dim=-1)
        features = features.masked_fill(~valid[..., None], 0)
        return self.proj(features.to(dtype)).masked_fill(~valid[..., None], 0)


class FormulaCandComparativeBlock(nn.Module):
    """Zero-init candidate attention and FFN over a formula-local context."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.ln = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), ReLU2(), nn.Linear(2 * d, d))
        for projection in (self.out, self.ffn[-1]):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(
        self,
        x: torch.Tensor,
        cand_valid: torch.Tensor,
        attn_mask: torch.Tensor,
        *,
        precomputed_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        has_peaks = x.ndim == 4
        x = x.transpose(1, 2) if has_peaks else x.unsqueeze(1)
        B, P, C, d = x.shape
        valid = cand_valid[:, None, :, None]
        h = self.ln(x.masked_fill(~valid, 0)).reshape(B * P, C, d)
        q, k, v = self.qkv(h).view(B * P, C, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
        q = F.rms_norm(q, (self.hd,)).to(v.dtype)
        k = F.rms_norm(k, (self.hd,)).to(v.dtype)
        if (
            precomputed_bias is not None
            and has_peaks
            and precomputed_bias.dtype == q.dtype
            and precomputed_bias.shape == (B * P, 1, C, C)
        ):
            attn_bias = precomputed_bias
        else:
            mask = attn_mask[:, None].repeat_interleave(P, dim=0)
            attn_bias = torch.zeros(mask.shape, device=q.device, dtype=q.dtype).masked_fill(~mask, _neg_mask(q.dtype)).contiguous()
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        residual = self.out(a.transpose(1, 2).reshape(B, P, C, d)).to(x.dtype)
        x = x + residual.masked_fill(~valid, 0)
        # Keep the backbone's dropout RNG sequence identical at warm start.
        residual = self.ffn(self.ln_ffn(x)).to(x.dtype)
        x = x + residual.masked_fill(~valid, 0)
        return x.transpose(1, 2).contiguous() if has_peaks else x.squeeze(1)


class TreeCrossAxialLayer(nn.Module):
    """One factorized bidirectional layer: Peak->Atom -> Peak<->Peak (B_mist+B_tree) -> [Atom<-Peak+Bond] -> [CandAxial]."""

    def __init__(
        self,
        d: int,
        heads: int,
        ffn_mult: int,
        dropout: float,
        *,
        atom_update: bool,
        comparative: bool,
        comp_same_formula_only: bool = True,
        use_ssmax: bool = False,
        use_p2a_hit_bias: bool = False,
        layerscale_init: float = 0.0,
    ):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.p2a = CrossAttn(d, heads, dropout, use_ssmax=use_ssmax)
        self.p2a_hit_bias = nn.Parameter(torch.full((1, heads, 1, 1), 1.5)) if use_p2a_hit_bias else None
        self.ln_p = nn.LayerNorm(d)
        self.qkv_p = nn.Linear(d, 3 * d)
        if use_ssmax:
            self.p_log_scale = nn.Parameter(torch.zeros(heads))
            self.p_ssmax_alpha = nn.Parameter(torch.full((heads,), -2.0))
        else:
            self.p_log_scale = None
            self.p_ssmax_alpha = None
        self.out_p = nn.Linear(d, d)
        nn.init.normal_(self.out_p.weight, std=0.02)
        nn.init.zeros_(self.out_p.bias)
        self.ln_pf = nn.LayerNorm(d)
        self.ffn_p = nn.Sequential(nn.Linear(d, ffn_mult * d), ReLU2(), nn.Dropout(dropout), nn.Linear(ffn_mult * d, d))
        nn.init.normal_(self.ffn_p[-1].weight, std=0.02)
        nn.init.zeros_(self.ffn_p[-1].bias)
        self.drop = nn.Dropout(dropout)

        self.a2p = CrossAttn(d, heads, dropout, use_ssmax=use_ssmax) if atom_update else None
        a2p_init = 1.5 if use_p2a_hit_bias else 0.0
        self.a2p_hit_bias = nn.Parameter(torch.full((1, heads, 1, 1), a2p_init)) if atom_update else None
        self.bond_prop = (
            BondNeighborAttn(d, heads, dropout, use_ssmax=use_ssmax, layerscale_init=layerscale_init)
            if atom_update
            else None
        )
        self.ln_af = nn.LayerNorm(d) if atom_update else None
        self.ffn_a = (
            nn.Sequential(nn.Linear(d, 2 * d), ReLU2(), nn.Dropout(dropout), nn.Linear(2 * d, d))
            if atom_update
            else None
        )
        if self.ffn_a is not None:
            nn.init.normal_(self.ffn_a[-1].weight, std=0.02)
            nn.init.zeros_(self.ffn_a[-1].bias)

        if layerscale_init > 0.0:
            ls_val = float(layerscale_init)
            self.ls_p2a = nn.Parameter(torch.full((d,), ls_val))
            self.ls_p_attn = nn.Parameter(torch.full((d,), ls_val))
            self.ls_p_ffn = nn.Parameter(torch.full((d,), ls_val))
            self.ls_a2p = nn.Parameter(torch.full((d,), ls_val)) if atom_update else None
            self.ls_a_ffn = nn.Parameter(torch.full((d,), ls_val)) if atom_update else None
        else:
            self.ls_p2a = None
            self.ls_p_attn = None
            self.ls_p_ffn = None
            self.ls_a2p = None
            self.ls_a_ffn = None

        self.cand = None
        if comparative:
            self.cand = (
                FormulaCandComparativeBlock(d, heads)
                if comp_same_formula_only else CandComparativeBlock(d, heads, dropout)
            )

    def forward(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        peak_valid: torch.Tensor,
        atom_valid: torch.Tensor,
        bond_adj: torch.Tensor,
        frag_mask: torch.Tensor,
        peak_pair_bias: torch.Tensor,
        rope: MassRoPE,
        cos: torch.Tensor,
        sin: torch.Tensor,
        B_q: int,
        C: int,
        cand_valid: torch.Tensor,
        cand_attn_mask: torch.Tensor | None = None,
        pair_bias_preclamped: bool = False,
        frag_mask_t: torch.Tensor | None = None,
        layer_cache: dict[str, torch.Tensor] | None = None,
        cand_attn_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, P, d = x.shape
        H, hd = self.heads, self.hd

        if self.p2a_hit_bias is not None:
            if not torch.is_grad_enabled():
                act_dt = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
                p2a_bias = layer_cache.get("p2a_bias") if layer_cache is not None else None
                if (
                    p2a_bias is None
                    or p2a_bias.dtype != act_dt
                    or p2a_bias.shape != (N, H, P, a.shape[1])
                ):
                    any_a = atom_valid.any(dim=-1, keepdim=True)
                    safe_a = atom_valid | (~any_a & (torch.arange(a.shape[1], device=a.device)[None, :] == 0))
                    neg_x = _neg_mask(act_dt)
                    w_p2a_c = self.p2a_hit_bias.to(act_dt).clamp(min=neg_x)
                    p2a_bias = torch.where(
                        safe_a[:, None, None, :],
                        w_p2a_c * frag_mask[:, None, :, :].to(act_dt),
                        neg_x,
                    ).contiguous()
                    if layer_cache is not None:
                        layer_cache["p2a_bias"] = p2a_bias
                p2a_upd = self.p2a(x, a, atom_valid, attn_bias=p2a_bias, bias_premasked=True)
            else:
                fm_p2a = frag_mask.contiguous().view(N, 1, -1).to(x.dtype)
                w_p2a = self.p2a_hit_bias.view(1, H, 1).to(x.dtype).expand(N, -1, -1)
                p2a_bias = torch.bmm(w_p2a, fm_p2a).view(N, H, P, a.shape[1])
                p2a_upd = self.p2a(x, a, atom_valid, attn_bias=p2a_bias)
        else:
            p2a_upd = self.p2a(x, a, atom_valid)
        if self.ls_p2a is not None:
            p2a_upd = p2a_upd * self.ls_p2a.to(p2a_upd.dtype)
        x = x + p2a_upd

        q, k, v = self.qkv_p(self.ln_p(x)).view(N, P, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = F.rms_norm(q, (hd,)).to(v.dtype), F.rms_norm(k, (hd,)).to(v.dtype)
        if self.p_log_scale is not None and self.p_ssmax_alpha is not None:
            q = q * _qk_ssmax_scale(self.p_log_scale, self.p_ssmax_alpha, peak_valid, q.dtype)
        q = rope.apply(q, cos, sin).to(v.dtype)
        k = rope.apply(k, cos, sin).to(v.dtype)
        if pair_bias_preclamped and peak_pair_bias.dtype == q.dtype and peak_pair_bias.is_contiguous():
            pa_bias = peak_pair_bias
        else:
            pa_bias = peak_pair_bias.clamp(min=_neg_mask(q.dtype)).to(q.dtype).contiguous()
        if q.is_cuda and P >= 64:
            with sdpa_kernel(
                [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
                set_priority=True,
            ):
                pa = F.scaled_dot_product_attention(q, k, v, attn_mask=pa_bias)
        else:
            pa = F.scaled_dot_product_attention(q, k, v, attn_mask=pa_bias)
        pa_upd = self.drop(self.out_p(pa.transpose(1, 2).reshape(N, P, d)))
        if self.ls_p_attn is not None:
            pa_upd = pa_upd * self.ls_p_attn.to(pa_upd.dtype)
        x = x + pa_upd
        ffn_p_upd = self.drop(self.ffn_p(self.ln_pf(x)))
        if self.ls_p_ffn is not None:
            ffn_p_upd = ffn_p_upd * self.ls_p_ffn.to(ffn_p_upd.dtype)
        x = x + ffn_p_upd
        x = x * peak_valid[..., None].to(x.dtype)

        if self.a2p is not None:
            if not torch.is_grad_enabled():
                act_dt = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
                hit_bias = layer_cache.get("a2p_bias") if layer_cache is not None else None
                if (
                    hit_bias is None
                    or hit_bias.dtype != act_dt
                    or hit_bias.shape != (N, H, a.shape[1], P)
                ):
                    fm_t_3d = frag_mask_t if frag_mask_t is not None else frag_mask.transpose(1, 2).contiguous()
                    any_p = peak_valid.any(dim=-1, keepdim=True)
                    safe_p = peak_valid | (~any_p & (torch.arange(P, device=x.device)[None, :] == 0))
                    neg_x = _neg_mask(act_dt)
                    w_a2p_c = self.a2p_hit_bias.to(act_dt).clamp(min=neg_x)
                    hit_bias = torch.where(
                        safe_p[:, None, None, :],
                        w_a2p_c * fm_t_3d[:, None, :, :].to(act_dt),
                        neg_x,
                    ).contiguous()
                    if layer_cache is not None:
                        layer_cache["a2p_bias"] = hit_bias
                a2p_upd = self.a2p(a, x, peak_valid, attn_bias=hit_bias, bias_premasked=True)
            else:
                # Head-major bmm guarantees stride-1 last dim P for Inductor efficient attention in fwd + ckpt bwd
                fm_t = frag_mask.transpose(1, 2).contiguous().view(N, 1, -1).to(x.dtype)
                w_hit = self.a2p_hit_bias.view(1, H, 1).to(x.dtype).expand(N, -1, -1)
                hit_bias = torch.bmm(w_hit, fm_t).view(N, H, a.shape[1], P)
                a2p_upd = self.a2p(a, x, peak_valid, attn_bias=hit_bias)
            if self.ls_a2p is not None:
                a2p_upd = a2p_upd * self.ls_a2p.to(a2p_upd.dtype)
            a = a + a2p_upd
            bond_bias_c = None
            if layer_cache is not None and not torch.is_grad_enabled():
                act_dt = torch.get_autocast_dtype(a.device.type) if torch.is_autocast_enabled(a.device.type) else a.dtype
                A = a.shape[1]
                cached_bb = layer_cache.get("bond_bias")
                if cached_bb is not None and cached_bb.dtype == act_dt and cached_bb.shape == (N, self.bond_prop.heads, A, A):
                    bond_bias_c = cached_bb
                else:
                    eye_a = torch.eye(A, device=a.device, dtype=torch.bool)[None, None, :, :]
                    bond_bias_c = (
                        self.bond_prop.bond_bias(bond_adj.clamp(0, 5))
                        .permute(0, 3, 1, 2)
                        .to(act_dt)
                        .contiguous()
                        .masked_fill(~(atom_valid[:, None, None, :] | eye_a), _neg_mask(act_dt))
                    )
                    layer_cache["bond_bias"] = bond_bias_c
            a = self.bond_prop(a, atom_valid, bond_adj, precomputed_bias=bond_bias_c)
            ffn_a_upd = self.drop(self.ffn_a(self.ln_af(a)))
            if self.ls_a_ffn is not None:
                ffn_a_upd = ffn_a_upd * self.ls_a_ffn.to(ffn_a_upd.dtype)
            a = a + ffn_a_upd
            a = a * atom_valid[..., None].to(a.dtype)

        if self.cand is not None:
            x4 = x.view(B_q, C, P, d)
            if cand_attn_mask is None and isinstance(self.cand, FormulaCandComparativeBlock):
                cand_attn_mask = _allow_self(_formula_group_mask(cand_valid, None))
            if isinstance(self.cand, FormulaCandComparativeBlock):
                x4 = self.cand(x4, cand_valid, cand_attn_mask, precomputed_bias=cand_attn_bias)
            else:
                x4 = self.cand(x4, cand_valid, cand_valid if cand_attn_mask is None else cand_attn_mask)
            x = x4.reshape(N, P, d) * peak_valid[..., None].to(x.dtype)
        return x, a


class TreeCrossFormer(nn.Module):
    """Full end-to-end TreeCrossFormer scorer (v3: CleavedBond + IntensityBudget + Checkpointed Swapped-Perm)."""

    def __init__(self, cfg: TreeCrossConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_cross
        self.spec = MultiScanBagEncoder(cfg)
        self.mol = GraphTowerNoLeak(cfg)

        self.q_in = nn.Linear(cfg.d_spec, d)
        self.ann_in = nn.Linear(N_ANN_FEATURES, d)
        self.frag_code_emb = nn.Embedding(N_FRAGMENT_CODES, d)
        self.frag_stat_in = nn.Linear(N_FRAGMENT_STATS, d)
        self.frag_pool_ln = nn.LayerNorm(cfg.d_mol)
        pool_blocks = 4 if cfg.use_cleaved_bond else 2
        self.frag_pool_proj = nn.Linear(pool_blocks * cfg.d_mol, d)
        self.cleaved_in = (
            nn.Sequential(nn.Linear(N_CLEAVED_FEATURES, d), nn.GELU(), nn.Linear(d, d))
            if cfg.use_cleaved_bond
            else None
        )
        if self.cleaved_in is not None:
            nn.init.zeros_(self.cleaved_in[-1].weight)
            nn.init.zeros_(self.cleaved_in[-1].bias)
        self.atom_in = nn.Linear(cfg.d_mol, d) if cfg.d_mol != d else nn.Identity()

        self.mist_bias = MISTPairBias(cfg.cross_heads) if cfg.use_mist_bias else None
        self.tree_bias = FragTreePairBias(cfg.cross_heads) if cfg.use_tree_bias else None
        self.cross_rope = MassRoPE(cfg.cross_heads, d // cfg.cross_heads)

        self.layers = nn.ModuleList(
            TreeCrossAxialLayer(
                d,
                cfg.cross_heads,
                cfg.cross_ffn_mult,
                cfg.dropout,
                atom_update=cfg.use_atom_update and (i < cfg.cross_layers - 1),
                comparative=cfg.use_comparative and (i >= 1),
                comp_same_formula_only=cfg.comp_same_formula_only,
                use_ssmax=cfg.use_ssmax,
                use_p2a_hit_bias=cfg.use_p2a_hit_bias,
            )
            for i in range(cfg.cross_layers)
        )
        self.peak_ln = nn.LayerNorm(d)
        self.peak_pool = nn.Linear(d, 4)
        self.peak_out = nn.Linear(4 * d, d)
        self.atom_delta_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        nn.init.normal_(self.atom_delta_proj[-1].weight, std=0.02)
        nn.init.zeros_(self.atom_delta_proj[-1].bias)

        self.budget_proj = (
            nn.Sequential(
                nn.Linear(N_BUDGET_FEATURES + (N_YIELD_BUDGET_FEATURES if cfg.use_yield_head else 0), 64),
                nn.GELU(),
                nn.Linear(64, d),
            )
            if cfg.use_intensity_budget
            else None
        )
        if self.budget_proj is not None:
            nn.init.zeros_(self.budget_proj[-1].weight)
            nn.init.zeros_(self.budget_proj[-1].bias)

        # Intensity-free per-peak relative-yield head (v5):
        # Reads ONLY (frag_pool, cleaved_emb, f_code, f_stat, ann_proj, intensity-free peak_coord_emb) -> ZERO w/qp/s_energy!
        # Feeds detached yield residuals into CrossHead & IntensityBudget so YieldHead stays 100% calibrated and un-mutable.
        if cfg.use_yield_head:
            n_yf = max(8, cfg.n_fourier // 2)
            self.peak_coord_fourier = Fourier(n_yf)
            self.peak_coord_mlp = nn.Sequential(nn.Linear(6 * n_yf + 4, d), nn.GELU(), nn.Linear(d, d))
            self.peak_coord_stepped = nn.Linear(1, d, bias=False) if cfg.use_stepped_flag else None
            if self.peak_coord_stepped is not None:
                nn.init.zeros_(self.peak_coord_stepped.weight)
            self.peak_coord_latent_ce = (
                nn.Linear(1, d, bias=False) if (cfg.use_yield_latent_ce and cfg.use_latent_ce) else None
            )
            if self.peak_coord_latent_ce is not None:
                nn.init.zeros_(self.peak_coord_latent_ce.weight)
            self.peak_coord_add_emb = nn.Embedding(cfg.n_adducts + 2, d)
            self.peak_coord_pol_emb = nn.Embedding(3, d)
            self.yield_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
            self.yield_res_in = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, d))
            nn.init.zeros_(self.yield_res_in[-1].weight)
            nn.init.zeros_(self.yield_res_in[-1].bias)
        else:
            self.peak_coord_fourier = None
            self.peak_coord_mlp = None
            self.peak_coord_stepped = None
            self.peak_coord_latent_ce = None
            self.peak_coord_add_emb = None
            self.peak_coord_pol_emb = None
            self.yield_head = None
            self.yield_res_in = None

        self.peak_comp = PeakCompHead(d) if cfg.use_peak_comp else None
        self.post_cand = None
        if cfg.use_comparative:
            self.post_cand = (
                FormulaCandComparativeBlock(d, cfg.cross_heads)
                if cfg.comp_same_formula_only else CandComparativeBlock(d, cfg.cross_heads, cfg.dropout)
            )
        self.lib_readout = (
            LibraryDonorReadout(
                d_model=d,
                d_lib=64,
                n_heads=4,
                dropout=cfg.rag_dropout,
                flash_analog=True,
                direct_logit=True,
                direct_gate_scale=cfg.rag_direct_gate_scale,
                use_exact_flash_feat=cfg.rag_use_exact_flash_feat,
                use_c1_readout=cfg.rag_use_c1_readout,
                c1_dropout=cfg.rag_c1_dropout,
                c1_gate_scale=cfg.rag_c1_gate_scale,
            )
            if cfg.use_library_rag
            else None
        )
        self.regio_refiner = (
            FormulaDonorDiffRefiner(d_model=d, d_reg=64, n_heads=4, dropout=cfg.dropout)
            if (cfg.use_library_rag and cfg.use_regio_donor_refiner)
            else None
        )
        self.final_ln = nn.LayerNorm(d)
        self.score_head = nn.Linear(d, 1)

        # Cross-formula InfoNCE learnable temperature (clamped <= log(25))
        self.log_tau_bi = nn.Parameter(torch.tensor(math.log(14.0)))
        self.log_tau_view = nn.Parameter(torch.tensor(math.log(14.0))) if cfg.use_view_bridge else None

        # Upgraded training-only detached PoE structure-prior absorber (DISCARDED at eval!)
        # Reads `[z_mol, a_mean, log1p(n_atoms), log1p(n_frags)]` detached so it absorbs 100% of static priors.
        self.poe_head = nn.Sequential(
            nn.Linear(cfg.d_embed + cfg.d_mol + 2, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )
        nn.init.zeros_(self.poe_head[-1].weight)
        nn.init.zeros_(self.poe_head[-1].bias)

        # Training-only cut-free truth peak intensity & subformula anchor
        self.aux_peak_head = nn.Sequential(
            nn.Linear(d + N_ANN_FEATURES, d),
            nn.GELU(),
            nn.Linear(d, 2),
        )

    def _cleaved_bond_features(
        self,
        frag_mask: torch.Tensor,  # (N_pair, P, A) bf16/fp32
        a_raw: torch.Tensor,  # (N_pair, A, d_mol)
        a_valid: torch.Tensor,  # (N_pair, A) bool
        b_adj: torch.Tensor,  # (N_pair, A, A) long in 0..5 (5=self!)
        is_hetero: torch.Tensor,  # (N_pair, A) bool
        n_atoms: torch.Tensor,  # (N_pair,) float
        frag_code: torch.Tensor,  # (N_pair, P) long
        frag_stat: torch.Tensor,  # (N_pair, P, 3) float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Ambiguity-gated cleaved-bond counts + 1-GEMM border-atom pooling (strictly excludes diagonal 5!)."""
        dtype = a_raw.dtype
        m = frag_mask.to(dtype)
        m_cnt = m.float().sum(dim=-1)  # (N, P)
        matched = m_cnt > 0.5
        not_full_union = matched & (m_cnt < (n_atoms[:, None] - 0.5))
        not_m = (a_valid[:, None, :] & (~(m > 0.5))).to(dtype)

        # Strict bond masks (NEVER `b_adj > 0`, because diagonal is 5!)
        a_all = ((b_adj >= 1) & (b_adj <= 4)).to(dtype)
        ma = torch.bmm(m, a_all)  # (N, P, A): # of neighbors of atom v inside M
        deg = a_all.sum(dim=-1)  # (N, A)
        out_border = ((ma > 0.5) & (not_m > 0.5) & not_full_union[..., None]).to(dtype)
        in_border = (((deg[:, None, :] - ma) > 0.5) & (m > 0.5) & not_full_union[..., None]).to(dtype)

        in_b_mean = torch.bmm(in_border, a_raw) / in_border.sum(dim=-1, keepdim=True).clamp(min=1.0)
        out_b_mean = torch.bmm(out_border, a_raw) / out_border.sum(dim=-1, keepdim=True).clamp(min=1.0)

        # 4 cleaved-bond type reductions (single, multi=double|triple, aromatic, heteroatom-adjacent)
        a_s = (b_adj == 1).to(dtype)
        a_m = ((b_adj == 2) | (b_adj == 3)).to(dtype)
        a_ar = (b_adj == 4).to(dtype)
        a_het = a_all * (is_hetero[:, :, None] | is_hetero[:, None, :]).to(dtype)

        c_s = (torch.bmm(m, a_s) * not_m).float().sum(dim=-1).clamp(min=0.0)
        c_m = (torch.bmm(m, a_m) * not_m).float().sum(dim=-1).clamp(min=0.0)
        c_ar = (torch.bmm(m, a_ar) * not_m).float().sum(dim=-1).clamp(min=0.0)
        c_het = (torch.bmm(m, a_het) * not_m).float().sum(dim=-1).clamp(min=0.0)
        c_tot = (c_s + c_m + c_ar).clamp(min=0.0)

        g_nf = not_full_union.float()
        is_hit = (frag_code > 0) & matched
        best_cuts = torch.where(is_hit, (frag_code - 1).clamp(min=0) // 10, 0).float()
        cleaved_ratio = (c_tot / best_cuts.clamp(min=1.0)).clamp(max=4.0) * g_nf
        is_unambig = torch.exp(-frag_stat[..., 0].float().clamp(min=0.0)) * is_hit.float()
        het_frac = (c_het / c_tot.clamp(min=1.0)).clamp(max=1.0) * g_nf

        c_feat = torch.stack(
            [
                torch.log1p(c_s) * g_nf,
                torch.log1p(c_m) * g_nf,
                torch.log1p(c_ar) * g_nf,
                torch.log1p(c_het) * g_nf,
                cleaved_ratio,
                is_unambig,
                g_nf,
                het_frac,
            ],
            dim=-1,
        )
        return in_b_mean, out_b_mean, c_feat

    def _intensity_budget_features(
        self,
        w_pair: torch.Tensor,  # (N_pair, P) float32
        pmz_pair: torch.Tensor,  # (N_pair, P) float32
        p_valid: torch.Tensor,  # (N_pair, P) bool
        scan_idx_pair: torch.Tensor,  # (N_pair, P) long
        n_scans_cap: int,
        ann_matched: torch.Tensor,  # (N_pair, P) bool
        frag_code: torch.Tensor,  # (N_pair, P) long
        frag_stat: torch.Tensor,  # (N_pair, P, 3) float
        n_frags_pair: torch.Tensor,  # (N_pair,) float
    ) -> torch.Tensor:
        """13-dim strictly spectrum-grounded observed-intensity explanation budget (guards against n_frags bias)."""
        with torch.autocast(w_pair.device.type, enabled=False):
            w_p = w_pair.float().clamp(min=0.0) * p_valid.float()
            w_sum = w_p.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            w_bag = w_p / w_sum

            is_hit = (frag_code > 0) & p_valid
            c_m1 = (frag_code - 1).clamp(min=0)
            cuts = c_m1 // 10
            abs_dh = ((c_m1 % 10) // 2 - 2).abs()

            hit_0 = is_hit & (cuts == 0)
            hit_1 = is_hit & (cuts == 1)
            hit_2c = is_hit & (cuts >= 2) & (abs_dh <= 1)
            hit_2h = is_hit & (cuts >= 2) & (abs_dh >= 2)
            sub_only = (~is_hit) & ann_matched & p_valid
            unmatched = (~is_hit) & (~ann_matched) & p_valid

            w_0 = (w_bag * hit_0.float()).sum(dim=-1)
            w_1 = (w_bag * hit_1.float()).sum(dim=-1)
            w_2c = (w_bag * hit_2c.float()).sum(dim=-1)
            w_2h = (w_bag * hit_2h.float()).sum(dim=-1)
            w_sub = (w_bag * sub_only.float()).sum(dim=-1)
            w_unm = (w_bag * unmatched.float()).sum(dim=-1)

            # n_frags-adjusted 2-cut excess clamped >= 0 so 0-hit / frag_dropout queries NEVER leak -n_frags(c)!
            pmz_m = (pmz_pair.float() * p_valid.float()).sum(dim=-1) / p_valid.float().sum(dim=-1).clamp(min=1.0)
            exp_rand = (n_frags_pair.float() * 0.04 / pmz_m.clamp(min=100.0)).clamp(0.0, 0.5)
            w_2c_excess = (w_2c - exp_rand).clamp(min=0.0)

            is_unambig = torch.exp(-frag_stat[..., 0].float().clamp(min=0.0)) * is_hit.float()
            w_hit_tot = (w_bag * is_hit.float()).sum(dim=-1)
            w_abs_err = (w_bag * frag_stat[..., 2].float().abs() * is_hit.float()).sum(dim=-1) / w_hit_tot.clamp(min=1e-4)
            w_unambig = (w_bag * is_unambig).sum(dim=-1)

            # Per-scan explained intensity [min, mean, max, std] (targets >= 5 scans & H1 12-scan bags!)
            N = w_p.shape[0]
            S = max(1, int(n_scans_cap))
            si = scan_idx_pair.clamp(0, S - 1)
            sc_tot = torch.zeros((N, S), dtype=torch.float32, device=w_p.device).scatter_add_(1, si, w_p)
            sc_hit = torch.zeros((N, S), dtype=torch.float32, device=w_p.device).scatter_add_(1, si, w_p * is_hit.float())
            sc_ok = sc_tot > 1e-5
            e_s = torch.where(sc_ok, sc_hit / sc_tot.clamp(min=1e-6), 0.0)
            n_sc = sc_ok.float().sum(dim=-1).clamp(min=1.0)
            e_mean = e_s.sum(dim=-1) / n_sc
            e_min = torch.where(sc_ok, e_s, 1e9).amin(dim=-1)
            e_min = torch.where(sc_ok.any(dim=-1), e_min, 0.0)
            e_max = torch.where(sc_ok, e_s, -1e9).amax(dim=-1)
            e_max = torch.where(sc_ok.any(dim=-1), e_max, 0.0)
            e_var = (torch.where(sc_ok, (e_s - e_mean[:, None]).square(), 0.0).sum(dim=-1) / n_sc).clamp(min=0.0)
            e_std = torch.sqrt(e_var + 1e-6)

            return torch.stack(
                [w_0, w_1, w_2c, w_2h, w_sub, w_unm, w_2c_excess, w_abs_err, w_unambig, e_min, e_mean, e_max, e_std],
                dim=-1,
            )

    def _peak_coord_embed(
        self,
        mz: torch.Tensor,  # (B_q, P) float64
        pmz: torch.Tensor,  # (B_q, P) float32
        adduct: torch.Tensor,  # (B_q, P) long
        polarity: torch.Tensor,  # (B_q, P) long
        ce: torch.Tensor,  # (B_q, P, MAX_CE_VALUES) float32
        valid: torch.Tensor,  # (B_q, P) bool
        *,
        scan_idx: torch.Tensor | None = None,  # (B_q, P) long
        ce_hat: torch.Tensor | None = None,  # (B_q, S) float32
    ) -> torch.Tensor:
        """Strictly intensity-free peak coordinate + adduct + CE (+ candidate-blind latent CE) embedding for YieldHead."""
        assert self.peak_coord_fourier is not None and self.peak_coord_mlp is not None
        assert self.peak_coord_add_emb is not None and self.peak_coord_pol_emb is not None
        loss = (pmz.double() - mz).clamp(min=-50.0)
        known = torch.isfinite(ce) & (ce > 0.0)
        has_ce = known.any(-1, keepdim=True).float()
        ce_mean = torch.where(known, ce, 0.0).sum(-1, keepdim=True) / known.sum(-1, keepdim=True).clamp(min=1).float()
        ce_hi = torch.where(known, ce, -1e9).amax(-1, keepdim=True)
        ce_lo = torch.where(known, ce, 1e9).amin(-1, keepdim=True)
        ce_sp = torch.where(has_ce > 0.5, ce_hi - ce_lo, 0.0)
        feat = torch.cat(
            [
                self.peak_coord_fourier(mz),
                self.peak_coord_fourier(loss),
                self.peak_coord_fourier(pmz.double()),
                has_ce,
                ce_mean / 100.0,
                ce_sp / 100.0,
                pmz[..., None] / 1000.0,
            ],
            dim=-1,
        )
        add_c = adduct.clamp(0, self.cfg.n_adducts + 1)
        pol_c = polarity.clamp(0, 2)
        h = self.peak_coord_mlp(feat) + self.peak_coord_add_emb(add_c) + self.peak_coord_pol_emb(pol_c)
        if self.peak_coord_stepped is not None:
            is_stepped = (known.sum(-1, keepdim=True) >= 2).float().to(h.dtype)
            h = h + self.peak_coord_stepped(is_stepped)
        if self.peak_coord_latent_ce is not None and ce_hat is not None and scan_idx is not None:
            si = scan_idx.clamp(0, ce_hat.shape[1] - 1)
            # Detach ce_hat so yield_kl never hijacks latent_ce_est, gate to missing-CE scans only
            # so known-CE scans remain 100% intensity-free, and sanitize non-finite inputs cleanly.
            ce_hat_p = torch.nan_to_num(ce_hat.detach().gather(1, si)[..., None], nan=0.0, posinf=0.0, neginf=0.0)
            ce_hat_p = (ce_hat_p * (1.0 - has_ce)).to(h.dtype)
            h = h + self.peak_coord_latent_ce(ce_hat_p)
        return h * valid[..., None].to(h.dtype)

    def _score_cross(
        self,
        qp: torch.Tensor,  # (B_q, P, d_spec)
        mz: torch.Tensor,  # (B_q, P) float64
        pmz: torch.Tensor,  # (B_q, P) float32
        w: torch.Tensor,  # (B_q, P) float32
        peak_valid: torch.Tensor,  # (B_q, P) bool
        scan_idx: torch.Tensor,  # (B_q, P) long
        adduct: torch.Tensor,  # (B_q, P) long
        polarity: torch.Tensor,  # (B_q, P) long
        ce: torch.Tensor,  # (B_q, P, MAX_CE_VALUES) float32
        ann: torch.Tensor,  # (B_q, P, N_ANN) or (B_q, C, P, N_ANN) int16
        n_scans_cap: int,
        mol_atoms: torch.Tensor,  # (N_mol, A, d_mol)
        mol_atom_valid: torch.Tensor,  # (N_mol, A) bool
        mol_bond_adj: torch.Tensor,  # (N_mol, A, A) long
        mol_is_hetero: torch.Tensor,  # (N_mol, A) bool
        mol_n_frags: torch.Tensor,  # (N_mol,) float32
        cand_mol: torch.Tensor,  # (B_q, C) long
        cand_valid: torch.Tensor,  # (B_q, C) bool
        frag_code: torch.Tensor,  # (B_q, C, P) uint8/long
        frag_stat: torch.Tensor,  # (B_q, C, P, 3) float32
        frag_atoms: torch.Tensor,  # (B_q, C, P, A) bool/uint8
        *,
        frag_dropped: torch.Tensor | None = None,  # (B_q,) bool
        peak_comp_dropped: torch.Tensor | None = None,  # optional perm-pass dropout on the target slate
        library: LibraryEvidence | None = None,
        cand_formula_id: torch.Tensor | None = None,
        bag_f_ann: torch.Tensor | None = None,  # optional compact (B_q, F_max, P, N_ANN) indexed by cand_formula_id
        ce_hat: torch.Tensor | None = None,  # optional (B_q, S) candidate-independent latent CE
        disable_tree_bias: bool = False,
        disable_mist_bias: bool = False,
        checkpoint_layers: bool = False,
        return_h: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, LibraryReadoutOut | None, torch.Tensor | None, torch.Tensor | None]:
        B_q, P = mz.shape
        C = cand_mol.shape[1]
        N_mol = mol_atoms.shape[0]
        A = frag_atoms.shape[-1]
        N_pair = B_q * C

        flat_cm = cand_mol.clamp(0, N_mol - 1).reshape(-1)
        a_raw = mol_atoms[flat_cm]
        a_valid = mol_atom_valid[flat_cm]
        b_adj = mol_bond_adj[flat_cm]
        is_het = mol_is_hetero[flat_cm]
        n_frags_p = mol_n_frags[flat_cm]
        n_atoms = a_valid.float().sum(dim=-1)

        frag_mask = (frag_atoms.reshape(N_pair, P, A).bool() & a_valid[:, None, :]).to(a_raw.dtype)
        matched = frag_mask.sum(dim=-1, keepdim=True) > 0.5
        rest_mask = ((a_valid[:, None, :] & (~(frag_mask > 0.5))) & matched).to(a_raw.dtype)
        in_mean = torch.bmm(frag_mask, a_raw) / frag_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        out_mean = torch.bmm(rest_mask, a_raw) / rest_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)

        fc_flat = frag_code.reshape(N_pair, P).long().clamp(0, N_FRAGMENT_CODES - 1)
        fs_flat = frag_stat.reshape(N_pair, P, N_FRAGMENT_STATS).float()

        if self.cfg.use_cleaved_bond and self.cleaved_in is not None:
            in_b, out_b, c_feat = self._cleaved_bond_features(
                frag_mask, a_raw, a_valid, b_adj, is_het, n_atoms, fc_flat, fs_flat
            )
            frag_pool = self.frag_pool_proj(
                torch.cat(
                    [
                        self.frag_pool_ln(in_mean),
                        self.frag_pool_ln(out_mean),
                        self.frag_pool_ln(in_b),
                        self.frag_pool_ln(out_b),
                    ],
                    dim=-1,
                )
            )
            cleaved_emb = self.cleaved_in(c_feat.to(in_mean.dtype))
        else:
            frag_pool = self.frag_pool_proj(
                torch.cat([self.frag_pool_ln(in_mean), self.frag_pool_ln(out_mean)], dim=-1)
            )
            cleaved_emb = None

        qp_proj = self.q_in(qp).unsqueeze(1).expand(B_q, C, P, -1).reshape(N_pair, P, -1)
        use_f_ann = bag_f_ann is not None and cand_formula_id is not None
        if use_f_ann:
            assert bag_f_ann is not None and cand_formula_id is not None
            F_max = bag_f_ann.shape[1]
            fid_c = cand_formula_id.long().clamp(0, F_max - 1)  # (B_q, C)
            d_c = qp_proj.shape[-1]
            ann_proj_f = self.ann_in(annotation_features(bag_f_ann.reshape(B_q * F_max, P, -1))).view(B_q, F_max, P, d_c)
            ann_proj = ann_proj_f.gather(1, fid_c[:, :, None, None].expand(B_q, C, P, d_c)).reshape(N_pair, P, d_c)
            ann_matched_f = bag_f_ann[..., A_MATCHED] > 0  # (B_q, F_max, P)
            ann_matched_p = ann_matched_f.gather(1, fid_c[:, :, None].expand(B_q, C, P)).reshape(N_pair, P)
        elif ann.dim() == 3:
            ann_feat_q = annotation_features(ann)
            ann_proj = self.ann_in(ann_feat_q).unsqueeze(1).expand(B_q, C, P, -1).reshape(N_pair, P, -1)
            ann_matched_p = (ann[..., A_MATCHED] > 0).unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)
        else:
            ann_flat = ann.reshape(N_pair, P, -1)
            ann_proj = self.ann_in(annotation_features(ann_flat))
            ann_matched_p = ann_flat[..., A_MATCHED] > 0

        fc_oh = F.one_hot(fc_flat, N_FRAGMENT_CODES).to(qp_proj.dtype)
        f_code = fc_oh @ self.frag_code_emb.weight.to(qp_proj.dtype)
        f_stat = self.frag_stat_in(fs_flat)
        p_valid_pair = peak_valid.unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)
        w_pair = w.unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)
        si_pair = scan_idx.unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)

        # Intensity-free YieldHead -> per-scan log_q -> detached yield residuals into CrossHead & IntensityBudget!
        yield_logits: torch.Tensor | None = None
        yield_budget: torch.Tensor | None = None
        yield_res_emb: torch.Tensor | None = None
        lq_d: torch.Tensor | None = None
        if self.cfg.use_yield_head and self.yield_head is not None and self.yield_res_in is not None:
            pc_q = self._peak_coord_embed(
                mz, pmz, adduct, polarity, ce, peak_valid, scan_idx=scan_idx, ce_hat=ce_hat
            )  # (B_q, P, d)
            pc_pair = pc_q.unsqueeze(1).expand(B_q, C, P, -1).reshape(N_pair, P, -1)
            u_yield = frag_pool + f_code + f_stat + ann_proj + pc_pair
            if cleaved_emb is not None:
                u_yield = u_yield + cleaved_emb
            u_yield = u_yield * p_valid_pair[..., None].to(u_yield.dtype)
            y_hat = self.yield_head(u_yield).squeeze(-1)  # (N_pair, P)
            yield_logits = y_hat.view(B_q, C, P)

            with torch.autocast(y_hat.device.type, enabled=False):
                S_cap = max(1, int(n_scans_cap))
                si_c = si_pair.clamp(0, S_cap - 1)
                ar_s = torch.arange(S_cap, device=y_hat.device)
                in_s = p_valid_pair[:, :, None] & (si_c[:, :, None] == ar_s[None, None, :])  # (N_pair, P, S)
                y_s = y_hat.float()[:, :, None].masked_fill(~in_s, -1e9)
                lse_s = torch.logsumexp(y_s, dim=1)  # (N_pair, S)
                lse_p = lse_s.gather(1, si_c)
                log_q = torch.where(p_valid_pair, y_hat.float() - lse_p, 0.0).clamp(min=-20.0)
                lq_d = log_q.detach()

                # True linear TIC per scan: p_obs = w^2 / sum_{p in s} w^2 (since w = sqrt(I)/sum(sqrt(I))!)
                w2 = w_pair.float().clamp(min=0.0).square() * p_valid_pair.float()
                sc_w2 = torch.zeros((N_pair, S_cap), dtype=torch.float32, device=y_hat.device).scatter_add_(1, si_c, w2)
                p_obs = torch.where(p_valid_pair, w2 / sc_w2.gather(1, si_c).clamp(min=1e-8), 0.0)
                log_p_obs = torch.where(p_valid_pair, torch.log(p_obs.clamp(min=1e-4)), 0.0)

                keep_pair = (
                    (~frag_dropped)[:, None].expand(B_q, C).reshape(N_pair).float()
                    if frag_dropped is not None
                    else torch.ones((N_pair,), dtype=torch.float32, device=y_hat.device)
                )
                y_res = torch.stack(
                    [lq_d / 5.0, log_p_obs / 5.0, (lq_d - log_p_obs) / 5.0, p_obs * lq_d],
                    dim=-1,
                ) * (p_valid_pair.float() * keep_pair[:, None])[..., None]

                # Scan-level entropy-invariant KL + Bhattacharyya cosine for IntensityBudget (detached!)
                kl_p = torch.where(p_valid_pair, p_obs * (torch.log(p_obs.clamp(min=1e-6)) - lq_d), 0.0)
                sc_kl = torch.zeros((N_pair, S_cap), dtype=torch.float32, device=y_hat.device).scatter_add_(1, si_c, kl_p).clamp(0.0, 10.0)
                q_d = torch.where(p_valid_pair, torch.exp(lq_d), 0.0)
                cos_p = torch.sqrt((p_obs * q_d).clamp(min=0.0)) * p_valid_pair.float()
                sc_cos = torch.zeros((N_pair, S_cap), dtype=torch.float32, device=y_hat.device).scatter_add_(1, si_c, cos_p).clamp(0.0, 1.0)
                sc_ok = sc_w2 > 1e-8
                n_sc = sc_ok.float().sum(dim=-1).clamp(min=1.0)
                kl_mean = (torch.where(sc_ok, sc_kl, 0.0).sum(dim=-1) / n_sc) / 5.0
                kl_min = torch.where(sc_ok.any(dim=-1), torch.where(sc_ok, sc_kl, 1e9).amin(dim=-1), 0.0) / 5.0
                cos_mean = torch.where(sc_ok, sc_cos, 0.0).sum(dim=-1) / n_sc
                yield_budget = torch.stack([kl_mean, kl_min, cos_mean], dim=-1) * keep_pair[:, None]
            yield_res_emb = self.yield_res_in(y_res.to(qp_proj.dtype))

        x = qp_proj + ann_proj + f_code + f_stat + frag_pool
        if cleaved_emb is not None:
            x = x + cleaved_emb
        if yield_res_emb is not None:
            x = x + yield_res_emb
        x = x * p_valid_pair[..., None].to(qp_proj.dtype)

        eye_p = torch.eye(P, device=x.device, dtype=torch.bool)[None, None, :, :]
        pair_bias = torch.zeros((N_pair, self.cfg.cross_heads, P, P), dtype=torch.float32, device=x.device)
        if self.mist_bias is not None and not disable_mist_bias:
            if use_f_ann:
                assert bag_f_ann is not None and cand_formula_id is not None
                F_max = bag_f_ann.shape[1]
                fid_c = cand_formula_id.long().clamp(0, F_max - 1)
                w_f = w.unsqueeze(1).expand(B_q, F_max, P).reshape(B_q * F_max, P)
                ce_f = ce.unsqueeze(1).expand(B_q, F_max, P, -1).reshape(B_q * F_max, P, -1)
                pv_f = peak_valid.unsqueeze(1).expand(B_q, F_max, P).reshape(B_q * F_max, P)
                bm_f = self.mist_bias(bag_f_ann.reshape(B_q * F_max, P, -1), w_f, ce_f, pv_f).view(
                    B_q, F_max, self.cfg.cross_heads, P, P
                )
                pair_bias = pair_bias + bm_f.gather(
                    1, fid_c[:, :, None, None, None].expand(B_q, C, self.cfg.cross_heads, P, P)
                ).reshape(N_pair, self.cfg.cross_heads, P, P)
            elif ann.dim() == 3:
                bm = self.mist_bias(ann, w, ce, peak_valid)
                pair_bias = pair_bias + bm.unsqueeze(1).expand(B_q, C, -1, P, P).reshape(N_pair, -1, P, P)
            else:
                w_p = w.unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)
                ce_p = ce.unsqueeze(1).expand(B_q, C, P, -1).reshape(N_pair, P, -1)
                pair_bias = pair_bias + self.mist_bias(ann.reshape(N_pair, P, -1), w_p, ce_p, p_valid_pair)
        if self.tree_bias is not None and not disable_tree_bias:
            pair_bias = pair_bias + self.tree_bias(frag_mask, n_atoms)
        pair_bias = pair_bias.to(x.dtype).masked_fill(~(p_valid_pair[:, None, None, :] | eye_p), _neg_mask(x.dtype)).contiguous()

        cos_q, sin_q = self.cross_rope.angles(mz)
        cos_p = cos_q.repeat_interleave(C, dim=0)
        sin_p = sin_q.repeat_interleave(C, dim=0)

        a_init = self.atom_in(a_raw) * a_valid[..., None].to(x.dtype)
        a = a_init

        formula_attention = self.cfg.use_comparative and self.cfg.comp_same_formula_only
        peers = (
            _formula_group_mask(cand_valid, cand_formula_id)
            if formula_attention or (self.peak_comp is not None and cand_formula_id is not None)
            else None
        )
        cand_attn_mask = _allow_self(peers) if formula_attention else None

        if self.peak_comp is not None:
            valid = cand_valid[..., None] & p_valid_pair.view(B_q, C, P)
            dropped = frag_dropped if peak_comp_dropped is None else peak_comp_dropped
            if dropped is not None:
                valid = valid & ~dropped[:, None, None]
            comp = self.peak_comp(
                frag_code, frag_stat, valid, None if lq_d is None else lq_d.view(B_q, C, P),
                peers if cand_formula_id is not None else None, x.dtype,
            )
            x = x + comp.reshape_as(x).to(x.dtype)

        for layer in self.layers:
            if checkpoint_layers and self.training and torch.is_grad_enabled():
                def _run_layer(_x, _a, _pv, _av, _ba, _fm, _pb, _c, _s, _cv, _lay=layer):
                    return _lay(
                        _x, _a, _pv, _av, _ba, _fm, _pb, self.cross_rope, _c, _s, B_q, C, _cv, cand_attn_mask,
                    )

                x, a = grad_checkpoint(
                    _run_layer, x, a, p_valid_pair, a_valid, b_adj, frag_mask, pair_bias, cos_p, sin_p, cand_valid,
                    use_reentrant=False,
                )
            else:
                x, a = layer(
                    x, a, p_valid_pair, a_valid, b_adj, frag_mask, pair_bias, self.cross_rope,
                    cos_p, sin_p, B_q, C, cand_valid, cand_attn_mask,
                )

        x_ln = self.peak_ln(x)
        att = self.peak_pool(x_ln).float().masked_fill(~p_valid_pair[..., None], -1e9)
        pw = F.softmax(att, dim=1).to(x_ln.dtype)
        h_peak = self.peak_out(torch.einsum("nph,npd->nhd", pw, x_ln).reshape(N_pair, -1))
        h_atom_delta = ((a - a_init) * a_valid[..., None].to(a.dtype)).sum(dim=1) / n_atoms.clamp(min=1.0)[:, None].to(a.dtype)
        h_flat = h_peak + self.atom_delta_proj(h_atom_delta)

        explained_bag: torch.Tensor | None = None
        if self.cfg.use_intensity_budget and self.budget_proj is not None:
            pmz_pair = pmz.unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)
            b_feat = self._intensity_budget_features(
                w_pair, pmz_pair, p_valid_pair, si_pair, n_scans_cap, ann_matched_p, fc_flat, fs_flat, n_frags_p
            )
            if return_h or (self.lib_readout is not None and library is not None):
                explained_bag = b_feat[:, :4].sum(dim=-1).clamp(0.0, 1.0).view(B_q, C)
            if yield_budget is not None:
                b_feat = torch.cat([b_feat, yield_budget], dim=-1)
            h_flat = h_flat + self.budget_proj(b_feat.to(h_flat.dtype))

        h = h_flat.view(B_q, C, -1)
        h_base_out = h if return_h else None
        lib_out: LibraryReadoutOut | None = None
        score_0_rag: torch.Tensor | None = None
        if self.lib_readout is not None and library is not None:
            need_s0 = bool(self.lib_readout.use_c1_readout or self.regio_refiner is not None)
            if need_s0:
                with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
                    h0 = self.apply_post_cand(h.float(), cand_valid, cand_attn_mask=cand_attn_mask)
                    score_0_rag = self.score_head(self.final_ln(h0)).squeeze(-1)
            tc_ctx = None
            if self.lib_readout.use_c1_readout and score_0_rag is not None:
                expl_ctx = explained_bag if explained_bag is not None else torch.zeros_like(score_0_rag)
                gate_ctx = (peak_valid.float().sum(dim=-1) / 20.0).clamp(0.0, 1.0)
                tc_ctx = (score_0_rag, expl_ctx, gate_ctx)
            lib_out = self.lib_readout.forward_detailed(
                library, peak_valid, cand_valid, cand_valid, w, cand_formula_id=cand_formula_id, specuni_ctx=tc_ctx
            )
            h = h + lib_out.pooled.to(h.dtype)
        h = self.apply_post_cand(h, cand_valid, cand_attn_mask=cand_attn_mask)

        with torch.autocast(x.device.type, enabled=False):
            sc = self.score_head(self.final_ln(h.float())).squeeze(-1)
            if lib_out is not None and lib_out.r_lib is not None:
                sc = sc + lib_out.r_lib.float()
            if self.regio_refiner is not None and library is not None and lib_out is not None and score_0_rag is not None:
                sc = sc + self.regio_refiner(
                    h_flat.view(B_q, C, -1).float(),
                    score_0_rag,
                    lib_out,
                    library,
                    peak_valid,
                    cand_valid,
                    cand_formula_id,
                )
        return sc, yield_logits, lib_out, h_base_out, explained_bag

    def apply_post_cand(
        self,
        h: torch.Tensor,
        cand_valid: torch.Tensor,
        cand_formula_id: torch.Tensor | None = None,
        *,
        cand_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.post_cand is None:
            return h
        if self.cfg.comp_same_formula_only:
            if cand_attn_mask is None:
                cand_attn_mask = _allow_self(_formula_group_mask(cand_valid, cand_formula_id))
            return self.post_cand(h, cand_valid, cand_attn_mask)
        return self.post_cand(h, cand_valid, cand_valid)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        library: LibraryEvidence | None = None,
        cand_formula_id: torch.Tensor | None = None,
        disable_tree_bias: bool = False,
        disable_mist_bias: bool = False,
        compute_aux: bool = False,
        compute_perm: bool = False,
        return_h: bool = False,
        k_mem: int = 2,
    ) -> TreeCrossOut:
        mz = batch["mz"]
        B_q, P = mz.shape
        cand_mol = batch["cand_mol"].long()
        cand_valid = batch["cand_valid"].bool()
        if cand_formula_id is None:
            cand_formula_id = batch.get("cand_formula_id")
        C = cand_mol.shape[1]
        N_mol = batch["g_len"].shape[0]
        n_scans_cap = int(batch["s_valid"].shape[1])

        # 0. Optional domain-free physical preprocessing: soft `<1%` grass downweighting + dead-scan veto
        w_in = batch["w"]
        pv_in = batch["peak_valid"]
        sv_in = batch["s_valid"]
        se_in = batch["s_energy"]
        if self.cfg.grass_tau > 0.0:
            w_in, se_in = _apply_soft_grass_and_energy(
                mz, batch["pmz"], w_in, pv_in, batch["scan_idx"], sv_in, self.cfg.grass_tau
            )
        if self.cfg.use_dead_scan_veto:
            pv_in, sv_in, se_in = _apply_dead_scan_veto(
                w_in,
                pv_in,
                batch["scan_idx"],
                sv_in,
                se_in,
                batch["ann"],
                min_expl=self.cfg.dead_scan_min_expl,
                good_thresh=self.cfg.dead_scan_good_thresh,
                bag_f_ann=batch.get("bag_f_ann"),
                cand_formula_id=cand_formula_id,
                cand_valid=cand_valid,
            )

        # 1. Encode all query bags ONCE (`O(B_q)`) and all unique molecules ONCE (`O(N_mol)`)
        ce_hat = self.spec.estimate_latent_ce(
            batch["pmz"], pv_in, batch["scan_idx"], sv_in, batch["s_pol"], se_in
        )
        qp, z_spec, _, _, _ = self.spec(
            mz,
            batch["pmz"],
            w_in,
            pv_in,
            batch["scan_idx"],
            batch["adduct"],
            batch["polarity"],
            batch["ce"],
            sv_in,
            batch["s_add"],
            batch["s_pol"],
            batch["s_ce"],
            se_in,
            ce_hat=ce_hat,
        )
        z_mol, mol_atoms, mol_atom_valid, mol_bond_adj, mol_is_hetero = self.mol(batch, N_mol)
        if "mol_n_frags" in batch:
            mol_n_frags = batch["mol_n_frags"][:N_mol].float()
        else:
            mol_n_frags = torch.zeros((N_mol,), dtype=torch.float32, device=mz.device)

        # Group-level `frag_dropout` on real S_right queries (keeps (U, K=2) donor-centering & qce strictly consistent!)
        frag_code_in = batch["frag_code"]
        frag_stat_in = batch["frag_stat"]
        frag_atoms_in = batch["frag_atoms"]
        frag_dropped: torch.Tensor | None = None
        if self.training and self.cfg.frag_dropout > 0.0:
            if k_mem >= 2 and B_q % k_mem == 0:
                U = B_q // k_mem
                drop_u = torch.rand((U, 1), device=mz.device) < float(self.cfg.frag_dropout)
                frag_dropped = drop_u.expand(U, k_mem).reshape(B_q)
            else:
                frag_dropped = torch.rand((B_q,), device=mz.device) < float(self.cfg.frag_dropout)
            keep_q = ~frag_dropped
            frag_code_in = frag_code_in * keep_q[:, None, None].to(frag_code_in.dtype)
            frag_stat_in = frag_stat_in * keep_q[:, None, None, None].to(frag_stat_in.dtype)
            frag_atoms_in = frag_atoms_in & keep_q[:, None, None, None]

        # 2. Score real `(B_q, C)` pairs
        score, yield_logits, lib_out, h_base_out, explained_bag = self._score_cross(
            qp,
            mz,
            batch["pmz"],
            w_in,
            pv_in,
            batch["scan_idx"],
            batch["adduct"],
            batch["polarity"],
            batch["ce"],
            batch["ann"],
            n_scans_cap,
            mol_atoms,
            mol_atom_valid,
            mol_bond_adj,
            mol_is_hetero,
            mol_n_frags,
            cand_mol,
            cand_valid,
            frag_code_in,
            frag_stat_in,
            frag_atoms_in,
            frag_dropped=frag_dropped,
            library=library,
            cand_formula_id=cand_formula_id,
            bag_f_ann=batch.get("bag_f_ann"),
            ce_hat=ce_hat,
            disable_tree_bias=disable_tree_bias,
            disable_mist_bias=disable_mist_bias,
            checkpoint_layers=self.cfg.grad_checkpoint_layers,
            return_h=return_h,
        )

        # 3. Optional checkpointed wrong-formula swapped-spectrum pass (`B_perm` slice, bit-exact `perm_ann`, exact `match_fragments`)
        score_perm = None
        if compute_perm and "perm_q_idx" in batch:
            p_idx = batch["perm_q_idx"].long()  # (B_perm,) source spectrum index (different formula group!)
            B_p = p_idx.shape[0]
            perm_formula_id = cand_formula_id[:B_p] if cand_formula_id is not None else None
            perm_comp_dropped = (
                frag_dropped[:B_p] if self.peak_comp is not None and frag_dropped is not None else None
            )
            qp_p = qp[p_idx]
            mz_p = mz[p_idx]
            pmz_p = batch["pmz"][p_idx]
            w_p = w_in[p_idx]
            pv_p = pv_in[p_idx]
            si_p = batch["scan_idx"][p_idx]
            add_p = batch["adduct"][p_idx]
            pol_p = batch["polarity"][p_idx]
            ce_p = batch["ce"][p_idx]
            ce_hat_p = ce_hat[p_idx] if ce_hat is not None else None
            if "perm_ann" in batch:
                ann_p = batch["perm_ann"]
            else:
                ann_p = torch.zeros((B_p, P, batch["ann"].shape[-1]), dtype=batch["ann"].dtype, device=mz.device)
            perm_f_ann = batch.get("perm_f_ann")

            def _perm_fn(
                _qp, _mz, _pmz, _w, _pv, _si, _add, _pol, _ce, _ann, _ce_hat, _pf_ann,
                _ma, _mav, _mba, _mhet, _mnf, _cm, _cv, _fc, _fs, _fa,
            ):
                sc_p, _, _, _, _ = self._score_cross(
                    _qp, _mz, _pmz, _w, _pv, _si, _add, _pol, _ce, _ann, n_scans_cap,
                    _ma, _mav, _mba, _mhet, _mnf, _cm, _cv, _fc, _fs, _fa,
                    cand_formula_id=perm_formula_id,
                    bag_f_ann=_pf_ann,
                    ce_hat=_ce_hat,
                    peak_comp_dropped=perm_comp_dropped,
                    disable_tree_bias=disable_tree_bias,
                    disable_mist_bias=disable_mist_bias,
                )
                return sc_p

            score_perm = grad_checkpoint(
                _perm_fn,
                qp_p, mz_p, pmz_p, w_p, pv_p, si_p, add_p, pol_p, ce_p, ann_p, ce_hat_p, perm_f_ann,
                mol_atoms, mol_atom_valid, mol_bond_adj, mol_is_hetero, mol_n_frags,
                cand_mol[:B_p], cand_valid[:B_p],
                batch["perm_frag_code"], batch["perm_frag_stat"], batch["perm_frag_atoms"],
                use_reentrant=False,
            )

        # 3b. Optional DualPol-Bridge dedicated disjoint spectrum views (MultiScanBagEncoder ONLY -> ~4 ms/step!)
        z_bridge_a = None
        z_bridge_b = None
        if "br_mz" in batch:
            _, z_br, _, _, _ = self.spec(
                batch["br_mz"],
                batch["br_pmz"],
                batch["br_w"],
                batch["br_peak_valid"],
                batch["br_scan_idx"],
                batch["br_adduct"],
                batch["br_polarity"],
                batch["br_ce"],
                batch["br_s_valid"],
                batch["br_s_add"],
                batch["br_s_pol"],
                batch["br_s_ce"],
                batch["br_s_energy"],
            )
            half_br = z_br.shape[0] // 2
            z_bridge_a = z_br[:half_br]
            z_bridge_b = z_br[half_br : 2 * half_br]

        # 3c. Optional DualPol-Bridge disjoint cross-view CrossHead pass (`B_cv` partner views over same candidate slate!)
        z_spec_cv = None
        score_cv = None
        if "cv_mz" in batch and "cv_q_idx" in batch:
            cv_idx = batch["cv_q_idx"].long()
            cv_fid = cand_formula_id[cv_idx] if cand_formula_id is not None else None
            cv_cand_valid = cand_valid[cv_idx]
            cv_bag_f_ann = batch.get("cv_bag_f_ann")
            cv_w_in = batch["cv_w"]
            cv_pv_in = batch["cv_peak_valid"]
            cv_sv_in = batch["cv_s_valid"]
            cv_se_in = batch["cv_s_energy"]
            if self.cfg.grass_tau > 0.0:
                cv_w_in, cv_se_in = _apply_soft_grass_and_energy(
                    batch["cv_mz"], batch["cv_pmz"], cv_w_in, cv_pv_in, batch["cv_scan_idx"], cv_sv_in, self.cfg.grass_tau
                )
            if self.cfg.use_dead_scan_veto:
                cv_pv_in, cv_sv_in, cv_se_in = _apply_dead_scan_veto(
                    cv_w_in,
                    cv_pv_in,
                    batch["cv_scan_idx"],
                    cv_sv_in,
                    cv_se_in,
                    batch["cv_ann"],
                    min_expl=self.cfg.dead_scan_min_expl,
                    good_thresh=self.cfg.dead_scan_good_thresh,
                    bag_f_ann=cv_bag_f_ann,
                    cand_formula_id=cv_fid,
                    cand_valid=cv_cand_valid,
                )
            ce_hat_cv = self.spec.estimate_latent_ce(
                batch["cv_pmz"], cv_pv_in, batch["cv_scan_idx"], cv_sv_in, batch["cv_s_pol"], cv_se_in
            )
            qp_cv, z_spec_cv, _, _, _ = self.spec(
                batch["cv_mz"],
                batch["cv_pmz"],
                cv_w_in,
                cv_pv_in,
                batch["cv_scan_idx"],
                batch["cv_adduct"],
                batch["cv_polarity"],
                batch["cv_ce"],
                cv_sv_in,
                batch["cv_s_add"],
                batch["cv_s_pol"],
                batch["cv_s_ce"],
                cv_se_in,
                ce_hat=ce_hat_cv,
            )
            cv_fc = batch["cv_frag_code"]
            cv_fs = batch["cv_frag_stat"]
            cv_fa = batch["cv_frag_atoms"]
            cv_fd = frag_dropped[cv_idx] if frag_dropped is not None else None
            if cv_fd is not None:
                keep_cv = ~cv_fd
                cv_fc = cv_fc * keep_cv[:, None, None].to(cv_fc.dtype)
                cv_fs = cv_fs * keep_cv[:, None, None, None].to(cv_fs.dtype)
                cv_fa = cv_fa & keep_cv[:, None, None, None]
            cv_s_cap = int(cv_sv_in.shape[1])

            score_cv, _, _, _, _ = self._score_cross(
                qp_cv, batch["cv_mz"], batch["cv_pmz"], cv_w_in, cv_pv_in,
                batch["cv_scan_idx"], batch["cv_adduct"], batch["cv_polarity"], batch["cv_ce"], batch["cv_ann"],
                cv_s_cap,
                mol_atoms, mol_atom_valid, mol_bond_adj, mol_is_hetero, mol_n_frags,
                cand_mol[cv_idx], cv_cand_valid,
                cv_fc, cv_fs, cv_fa,
                frag_dropped=cv_fd,
                cand_formula_id=cv_fid,
                bag_f_ann=cv_bag_f_ann,
                ce_hat=ce_hat_cv,
                disable_tree_bias=disable_tree_bias,
                disable_mist_bias=disable_mist_bias,
                checkpoint_layers=self.cfg.grad_checkpoint_layers,
            )

        # 4. Training-only detached PoE prior absorber (reads `[z_mol, a_mean, log1p(n_atoms), log1p(n_frags)]`)
        flat_cm = cand_mol.clamp(0, N_mol - 1).reshape(-1)
        with torch.autocast(mz.device.type, enabled=False):
            n_at_m = mol_atom_valid.float().sum(dim=-1)
            a_mean_m = (mol_atoms.float() * mol_atom_valid[..., None].float()).sum(dim=1) / n_at_m.clamp(min=1.0)[:, None]
            poe_feat = torch.cat(
                [
                    z_mol.detach().float(),
                    a_mean_m.detach(),
                    torch.log1p(n_at_m)[:, None],
                    torch.log1p(mol_n_frags.clamp(min=0.0))[:, None],
                ],
                dim=-1,
            )
            poe_mol = self.poe_head(poe_feat).squeeze(-1)  # (N_mol,)
            poe_bias = poe_mol[flat_cm].view(B_q, C)

            aux_pred = None
            if compute_aux and "truth_slot" in batch and batch["ann"].dim() == 3:
                ann_feat_q = annotation_features(batch["ann"])
                t_slot = batch["truth_slot"].long()
                t_mol_idx = cand_mol.gather(1, t_slot[:, None]).squeeze(1).clamp(0, N_mol - 1)
                t_a = self.atom_in(mol_atoms[t_mol_idx])
                t_v = mol_atom_valid[t_mol_idx]
                t_mean = (t_a * t_v[..., None].to(t_a.dtype)).sum(dim=1) / t_v.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                t_exp = t_mean.float()[:, None, :].expand(B_q, P, -1)
                aux_pred = self.aux_peak_head(torch.cat([t_exp, ann_feat_q.float()], dim=-1))

        return TreeCrossOut(
            score=score,
            poe_bias=poe_bias,
            z_spec=z_spec,
            z_mol=z_mol,
            log_tau_bi=self.log_tau_bi,
            aux_peak_pred=aux_pred,
            score_perm=score_perm,
            yield_logits=yield_logits,
            frag_dropped=frag_dropped,
            lib_out=lib_out,
            h_base=h_base_out,
            z_bridge_a=z_bridge_a,
            z_bridge_b=z_bridge_b,
            z_spec_cv=z_spec_cv,
            score_cv=score_cv,
            log_tau_view=self.log_tau_view if self.log_tau_view is not None else self.log_tau_bi,
            ce_hat=ce_hat,
            explained_bag=explained_bag,
        )
