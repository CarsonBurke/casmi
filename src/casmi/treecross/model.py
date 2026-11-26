"""TreeCrossFormer: factorized bidirectional Peak<->Atom + MIST/Fragmentation-Tree + Comparative Axial Cross-Encoder.

Key physical & anti-leakage properties:
  1. Multi-scan bag encoder (`d_spec=384`, `6` layers) with Mass-RoPE, scan-relation bias (CE delta, adduct/polarity),
     and `q_strip_density` invariance across `<=4` scans packed into `P=96` peaks.
  2. CountFP-seeded 6-layer Graphormer (`1/sqrt(nnz)` scaled, `fp_bit_dropout=0.30`) whose global token enriches atom
     contexts inside the graph encoder, then is **strictly dropped** before CrossHead KV (`LayerNorm`'d heavy atoms only)
     so CrossHead cannot shortcut via a 1-hop CountFP/corpus-prior `f(c)`.
  3. 0.08-ms candidate-specific fragmentation-tree pair bias `B_tree(c, i, j)` via one BF16 GEMM `O = M @ M.T`
     (subgraph containment, complementary cleavage, shared-core Jaccard) fused with cut-free MIST formula-difference
     `f_i - f_j` + cross-CE breakdown pair bias `B_mist(i, j)` (covers rearrangements & >=3-cut cascades!).
  4. Unconditional `[mean_in, mean_out]` fragment/neutral-loss atom pooling + interleaved `Peak->Atom`,
     `Peak<->Peak (B_mist + B_tree)`, bidirectional `Atom<-Peak + bond-neighbor propagation`, and
     candidate-comparative axial attention (`CandComparativeBlock`).
  5. Algebraic `f(c)` immunity via donor-centered matching/gauge loss, training-only PoE prior absorber
     `b(stop_grad(z_mol))` (discarded at eval), and truth-only cut-free peak-intensity/subformula anchor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from casmi.forward.model import ForwardConfig
from casmi.forward.model import MoleculeEncoder as GraphEncoder
from casmi.inverse.annotate import A_MATCHED, N_ELEMENTS, RDBE_WEIGHT
from casmi.inverse.fingerprint import FP_DIM
from casmi.inverse.fragments import N_FRAGMENT_CODES, N_FRAGMENT_STATS
from casmi.inverse.model import Fourier, N_ANN_FEATURES, annotation_features
from casmi.isoformer.model import CandComparativeBlock, MassRoPE, PeakAttnBlock, ReLU2, _neg_mask
from casmi.molgraph import graph_pairs
from casmi.spectra import MAX_CE_VALUES

# Indices of key organic/NP elements in `casmi.chem.ELEMENTS`:
# ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", ...)
_KEY_ELEM_IDX = (0, 1, 2, 3, 4, 5)  # C, H, N, O, P, S
_HAL_ELEM_IDX = (6, 7, 8, 9)  # F, Cl, Br, I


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
    s_max: int = 4

    # Molecule encoder (CountFP-seeded 6L Graphormer)
    d_mol: int = 256
    mol_layers: int = 6
    mol_heads: int = 8
    mol_ffn_mult: int = 4
    mol_hidden: int = 1024
    d_embed: int = 512
    a_max: int = 96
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
    use_comparative: bool = True
    dropout: float = 0.10


class TreeCrossOut(NamedTuple):
    score: torch.Tensor  # (B_q, C) pure spectral ranking logit (ZERO PoE term!)
    poe_bias: torch.Tensor  # (B_q, C) training-only detached structure prior absorber (discarded at eval)
    z_spec: torch.Tensor  # (B_q, d_embed) unit spectrum-bag embedding (for cross-formula bi InfoNCE)
    z_mol: torch.Tensor  # (N_mol, d_embed) unit molecule embedding
    log_tau_bi: torch.Tensor  # () learnable InfoNCE temperature
    aux_peak_pred: torch.Tensor | None = None  # (B_q, P, 2) truth-only peak intensity/subformula anchor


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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(z_mol (N, d_embed), atom_states (N, A_max, d_mol), atom_valid (N, A_max), bond_adj (N, A_max, A_max))`."""
        if self.fp is not None:
            glob = self.fp(batch["fp_idx"], batch["fp_val"], batch["fp_row"], n_mols)
        else:
            glob = self.null_glob.expand(n_mols, -1)
        pair = graph_pairs(batch)
        x_flat, g = self.graph(
            batch["g_feat"].long(),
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
        z_mol = F.normalize(self.embed_out(g.float()), dim=-1, eps=1e-6)
        bond_adj = batch["mol_bond_adj"][:n_mols, :A, :A].long()  # (N, A, A) in 0..5
        return z_mol, atom_states, atom_valid, bond_adj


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
        self.scan_pair_mlp = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, cfg.spec_heads))
        nn.init.zeros_(self.scan_pair_mlp[-1].weight)
        nn.init.zeros_(self.scan_pair_mlp[-1].bias)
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

    def _scan_bias(
        self,
        s_valid: torch.Tensor,
        s_add: torch.Tensor,
        s_pol: torch.Tensor,
        s_ce: torch.Tensor,
    ) -> torch.Tensor:
        # s_ce: (B, S, MAX_CE_VALUES) float32 (NaN if missing)
        known = torch.isfinite(s_ce)
        has = known.any(-1)  # (B, S)
        ce_m = torch.where(known, s_ce, 0.0).sum(-1) / known.sum(-1).clamp(min=1).float()
        B, S = s_valid.shape
        eye = torch.eye(S, device=s_valid.device, dtype=torch.bool)[None, :, :]
        same_add = (s_add[:, :, None] == s_add[:, None, :]).float()
        same_pol = (s_pol[:, :, None] == s_pol[:, None, :]).float()
        both_ce = (has[:, :, None] & has[:, None, :]).float()
        dce = torch.where(both_ce > 0.5, (ce_m[:, None, :] - ce_m[:, :, None]) / 50.0, 0.0).clamp(-3.0, 3.0)
        feat = torch.stack([eye.expand(B, S, S).float(), same_add, same_pol, both_ce, dce, dce.abs()], dim=-1)
        return self.scan_pair_mlp(feat).permute(0, 3, 1, 2)  # (B, H, S, S)

    def forward(
        self,
        mz: torch.Tensor,  # (B, P) float64
        pmz: torch.Tensor,  # (B, P) float32
        w: torch.Tensor,  # (B, P) float32 (normalized per scan)
        valid: torch.Tensor,  # (B, P) bool
        scan_idx: torch.Tensor,  # (B, P) int64
        adduct: torch.Tensor,  # (B, P) int64
        polarity: torch.Tensor,  # (B, P) int64
        ce: torch.Tensor,  # (B, P, MAX_CE_VALUES) float32
        s_valid: torch.Tensor,  # (B, S) bool
        s_add: torch.Tensor,  # (B, S) int64
        s_pol: torch.Tensor,  # (B, S) int64
        s_ce: torch.Tensor,  # (B, S, MAX_CE_VALUES) float32
        s_energy: torch.Tensor,  # (B, S, 4) float32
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

        # Per-peak scan condition (zero density leakage: only physics & energy quantiles)
        known = torch.isfinite(ce)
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
        x = x * valid[..., None].to(x.dtype)

        cos, sin = self.rope.angles(mz)
        sb = self._scan_bias(s_valid, s_add, s_pol, s_ce)
        # Precompute (B, H, P, P) bias once for all 6 layers
        H, S = sb.shape[1], sb.shape[2]
        idx_i = si[:, None, :, None].expand(B, H, P, P)
        idx_j = si[:, None, None, :].expand(B, H, P, P)
        pair_idx = (idx_i * S + idx_j).reshape(B * H, P * P)
        p_bias = sb.reshape(B * H, S * S).gather(1, pair_idx).view(B, H, P, P)
        eye_p = torch.eye(P, device=x.device, dtype=torch.bool)[None, None, :, :]
        p_bias = p_bias.masked_fill(~(valid[:, None, None, :] | eye_p), _neg_mask(x.dtype))

        for blk in self.blocks:
            x = blk(x, self.rope, cos, sin, valid, si, sb, repeat_k=1, precomputed_attn_bias=p_bias)
        qp = self.ln(x) * valid[..., None].to(x.dtype)

        # Multi-head attention pool -> unit bag embedding z_spec (for cross-formula InfoNCE)
        att = self.pool_q(qp).masked_fill(~valid[..., None], -1e9)
        pw = F.softmax(att.float(), dim=1).to(qp.dtype)  # (B, P, 4)
        pooled = torch.einsum("bph,bpd->bhd", pw, qp).reshape(B, -1)
        z_spec = F.normalize(self.embed_out(pooled.float()), dim=-1, eps=1e-6)
        return qp, z_spec, cos, sin, sb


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
        ann: torch.Tensor,  # (B, P, N_ANN) int16
        w: torch.Tensor,  # (B, P) float32
        ce: torch.Tensor,  # (B, P, MAX_CE_VALUES) float32
        valid: torch.Tensor,  # (B, P) bool
    ) -> torch.Tensor:
        with torch.autocast(ann.device.type, enabled=False):
            f = ann[..., :N_ELEMENTS].float()  # (B, P, 16)
            matched = (ann[..., A_MATCHED] > 0) & valid  # (B, P)
            both_m = (matched[:, :, None] & matched[:, None, :]).float()

            df = f[:, :, None, :] - f[:, None, :, :]  # (B, P, P, 16): f_i - f_j
            is_sub_ji = (df >= -1e-4).all(dim=-1).float() * both_m  # f_j <= f_i (i -> j cascade)
            is_sub_ij = (df <= 1e-4).all(dim=-1).float() * both_m  # f_i <= f_j (j -> i cascade)
            same_sub = ((df.abs() < 1e-4).all(dim=-1)).float() * both_m  # same subformula across CE scans!

            key_df = df[..., _KEY_ELEM_IDX]  # (B, P, P, 6): C, H, N, O, P, S
            hal_df = df[..., _HAL_ELEM_IDX].sum(dim=-1, keepdim=True)  # (B, P, P, 1)
            elem_feat = torch.sign(torch.cat([key_df, hal_df], dim=-1)) * torch.log1p(
                torch.cat([key_df, hal_df], dim=-1).abs()
            )
            elem_feat = elem_feat * both_m[..., None]

            rdbe = 1.0 + (f * self.rdbe_w).sum(dim=-1)  # (B, P)
            d_rdbe = ((rdbe[:, :, None] - rdbe[:, None, :]) / 5.0).clamp(-3.0, 3.0) * both_m

            lw = torch.log(w.float().clamp(min=1e-4))
            log_w_ratio = ((lw[:, None, :] - lw[:, :, None]) / 5.0).clamp(-3.0, 3.0)

            known = torch.isfinite(ce)
            has_ce = known.any(-1)
            ce_m = torch.where(known, ce, 0.0).sum(-1) / known.sum(-1).clamp(min=1).float()
            both_ce = (has_ce[:, :, None] & has_ce[:, None, :]).float()
            dce = torch.where(both_ce > 0.5, (ce_m[:, None, :] - ce_m[:, :, None]) / 50.0, 0.0).clamp(-3.0, 3.0)

            feat = torch.cat(
                [
                    is_sub_ji[..., None],
                    is_sub_ij[..., None],
                    same_sub[..., None],
                    elem_feat,  # 7
                    d_rdbe[..., None],
                    log_w_ratio[..., None],
                    dce[..., None],
                    both_ce[..., None],
                ],
                dim=-1,
            )  # (B, P, P, 14)
            return self.mlp(feat).permute(0, 3, 1, 2)  # (B, H, P, P)


class FragTreePairBias(nn.Module):
    """0.08-ms candidate-specific fragmentation-tree pair bias via ONE BF16 GEMM `O = M @ M.T`."""

    def __init__(self, n_heads: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, n_heads))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, frag_mask: torch.Tensor, n_atoms: torch.Tensor) -> torch.Tensor:
        """`frag_mask`: `(N_pair, P, A)` float/bf16 in {0, 1}; `n_atoms`: `(N_pair,)` float."""
        m_bf = frag_mask.to(torch.bfloat16) if frag_mask.device.type == "cuda" else frag_mask.float()
        overlap = torch.bmm(m_bf, m_bf.transpose(1, 2)).float()  # (N, P, P) = |G_i ∩ G_j|
        sz = frag_mask.float().sum(dim=-1)  # (N, P)
        sz_i = sz[:, :, None]
        sz_j = sz[:, None, :]
        both = ((sz_i > 0.5) & (sz_j > 0.5)).float()
        cont_ji = (overlap / sz_j.clamp(min=1.0)) * both  # |G_i ∩ G_j| / |G_j|
        cont_ij = (overlap / sz_i.clamp(min=1.0)) * both  # |G_i ∩ G_j| / |G_i|
        jacc = (overlap / (sz_i + sz_j - overlap).clamp(min=1.0)) * both
        disjoint = (overlap < 0.5).float()
        comp = disjoint * ((sz_i + sz_j) / n_atoms.float().clamp(min=1.0)[:, None, None]).clamp(max=1.5) * both
        feat = torch.stack([cont_ji, cont_ij, jacc, comp, both], dim=-1)
        return self.mlp(feat).permute(0, 3, 1, 2)  # (N, H, P, P)


class CrossAttn(nn.Module):
    """Pre-norm multi-head cross-attention with QK RMSNorm and optional additive pair bias."""

    def __init__(self, d: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.out.weight, std=0.02)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        x: torch.Tensor,
        kv: torch.Tensor,
        kv_valid: torch.Tensor,
        *,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N, Lq, d = x.shape
        H, hd = self.heads, self.hd
        q = self.q(self.ln_q(x)).view(N, Lq, H, hd).transpose(1, 2)
        k, v = self.kv(self.ln_kv(kv)).view(N, -1, 2, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))
        # Guard all-masked rows (empty graphs) so softmax never produces NaN
        any_kv = kv_valid.any(dim=-1, keepdim=True)
        safe_kv = kv_valid | (~any_kv & (torch.arange(kv.shape[1], device=kv.device)[None, :] == 0))
        if attn_bias is not None:
            bias = attn_bias.to(q.dtype).masked_fill(~safe_kv[:, None, None, :], _neg_mask(q.dtype))
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_kv[:, None, None, :])
        out = self.drop(self.out(a.transpose(1, 2).reshape(N, Lq, d)))
        return out * any_kv[:, None, :].to(out.dtype)


class BondNeighborAttn(nn.Module):
    """1-layer bond-biased atom self-attention propagating corroboration/falsification along chemical bonds."""

    def __init__(self, d: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.ln = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.bond_bias = nn.Embedding(6, heads)  # 0=no bond, 1..4=bond type, 5=self
        nn.init.zeros_(self.bond_bias.weight)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.out.weight, std=0.02)
        nn.init.zeros_(self.out.bias)

    def forward(self, a: torch.Tensor, atom_valid: torch.Tensor, bond_adj: torch.Tensor) -> torch.Tensor:
        N, A, d = a.shape
        H, hd = self.heads, self.hd
        q, k, v = self.qkv(self.ln(a)).view(N, A, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))
        # Head-major one-hot matmul (no 4M-thread embedding atomicAdd contention into row 0!)
        codes = torch.arange(6, device=a.device)[None, :, None, None]
        onehot = (bond_adj.clamp(0, 5)[:, None] == codes).to(q.dtype)  # (N, 6, A, A)
        bias = torch.bmm(self.bond_bias.weight.T.to(q.dtype).expand(N, -1, -1), onehot.flatten(2)).view(N, H, A, A)
        eye = torch.eye(A, device=a.device, dtype=torch.bool)[None, None, :, :]
        bias = bias.masked_fill(~(atom_valid[:, None, None, :] | eye), _neg_mask(q.dtype))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return a + self.drop(self.out(out.transpose(1, 2).reshape(N, A, d))) * atom_valid[..., None].to(a.dtype)


class TreeCrossAxialLayer(nn.Module):
    """One factorized bidirectional layer: Peak->Atom -> Peak<->Peak (B_mist+B_tree) -> [Atom<-Peak+Bond] -> [CandAxial]."""

    def __init__(self, d: int, heads: int, ffn_mult: int, dropout: float, *, atom_update: bool, comparative: bool):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.p2a = CrossAttn(d, heads, dropout)
        self.ln_p = nn.LayerNorm(d)
        self.qkv_p = nn.Linear(d, 3 * d)
        self.out_p = nn.Linear(d, d)
        nn.init.normal_(self.out_p.weight, std=0.02)
        nn.init.zeros_(self.out_p.bias)
        self.ln_pf = nn.LayerNorm(d)
        self.ffn_p = nn.Sequential(nn.Linear(d, ffn_mult * d), ReLU2(), nn.Dropout(dropout), nn.Linear(ffn_mult * d, d))
        nn.init.normal_(self.ffn_p[-1].weight, std=0.02)
        nn.init.zeros_(self.ffn_p[-1].bias)
        self.drop = nn.Dropout(dropout)

        self.a2p = CrossAttn(d, heads, dropout) if atom_update else None
        self.a2p_hit_bias = nn.Parameter(torch.zeros(1, heads, 1, 1)) if atom_update else None
        self.bond_prop = BondNeighborAttn(d, heads, dropout) if atom_update else None
        self.ln_af = nn.LayerNorm(d) if atom_update else None
        self.ffn_a = (
            nn.Sequential(nn.Linear(d, 2 * d), ReLU2(), nn.Dropout(dropout), nn.Linear(2 * d, d))
            if atom_update
            else None
        )
        if self.ffn_a is not None:
            nn.init.normal_(self.ffn_a[-1].weight, std=0.02)
            nn.init.zeros_(self.ffn_a[-1].bias)

        self.cand = CandComparativeBlock(d, heads, dropout) if comparative else None

    def forward(
        self,
        x: torch.Tensor,  # (N_pair, P, d)
        a: torch.Tensor,  # (N_pair, A, d)
        peak_valid: torch.Tensor,  # (N_pair, P)
        atom_valid: torch.Tensor,  # (N_pair, A)
        bond_adj: torch.Tensor,  # (N_pair, A, A)
        frag_mask: torch.Tensor,  # (N_pair, P, A)
        peak_pair_bias: torch.Tensor,  # (N_pair, H, P, P)
        rope: MassRoPE,
        cos: torch.Tensor,  # (N_pair, 1, P, hd)
        sin: torch.Tensor,  # (N_pair, 1, P, hd)
        B_q: int,
        C: int,
        cand_valid: torch.Tensor,  # (B_q, C)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, P, d = x.shape
        H, hd = self.heads, self.hd

        # 1. Peak -> Atom cross-attention (heavy atoms ONLY, NO glob!)
        x = x + self.p2a(x, a, atom_valid)

        # 2. Peak <-> Peak self-attention with MassRoPE + B_mist + B_tree
        q, k, v = self.qkv_p(self.ln_p(x)).view(N, P, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))
        q = rope.apply(q, cos, sin)
        k = rope.apply(k, cos, sin)
        pa = F.scaled_dot_product_attention(q, k, v, attn_mask=peak_pair_bias.to(q.dtype))
        x = x + self.drop(self.out_p(pa.transpose(1, 2).reshape(N, P, d)))
        x = x + self.drop(self.ffn_p(self.ln_pf(x)))
        x = x * peak_valid[..., None].to(x.dtype)

        # 3. Bidirectional Atom <- Peak accounting + 1 bond-neighbor propagation pass
        if self.a2p is not None:
            hit_bias = (self.a2p_hit_bias * frag_mask.transpose(1, 2)[:, None, :, :]).contiguous()  # (N, H, A, P)
            a = a + self.a2p(a, x, peak_valid, attn_bias=hit_bias)
            a = self.bond_prop(a, atom_valid, bond_adj)
            a = a + self.drop(self.ffn_a(self.ln_af(a)))
            a = a * atom_valid[..., None].to(a.dtype)

        # 4. Candidate-comparative axial attention at every peak
        if self.cand is not None:
            x4 = x.view(B_q, C, P, d)
            x4 = self.cand(x4, cand_valid, cand_valid)
            x = x4.reshape(N, P, d) * peak_valid[..., None].to(x.dtype)
        return x, a


class TreeCrossFormer(nn.Module):
    """Full end-to-end TreeCrossFormer scorer."""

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
        self.frag_pool_proj = nn.Linear(2 * cfg.d_mol, d)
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
            )
            for i in range(cfg.cross_layers)
        )
        self.peak_ln = nn.LayerNorm(d)
        self.peak_pool = nn.Linear(d, 4)
        self.peak_out = nn.Linear(4 * d, d)
        self.atom_delta_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        nn.init.normal_(self.atom_delta_proj[-1].weight, std=0.02)
        nn.init.zeros_(self.atom_delta_proj[-1].bias)
        self.post_cand = CandComparativeBlock(d, cfg.cross_heads, cfg.dropout) if cfg.use_comparative else None
        self.final_ln = nn.LayerNorm(d)
        self.score_head = nn.Linear(d, 1)

        # Cross-formula InfoNCE learnable temperature (clamped <= log(25))
        self.log_tau_bi = nn.Parameter(torch.tensor(math.log(14.0)))

        # Training-only detached PoE structure-prior absorber (DISCARDED at eval!)
        self.poe_head = nn.Sequential(nn.Linear(cfg.d_embed, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.zeros_(self.poe_head[-1].weight)
        nn.init.zeros_(self.poe_head[-1].bias)

        # Training-only cut-free truth peak intensity & subformula anchor (prevents k=2 donor-centering collapse)
        self.aux_peak_head = nn.Sequential(
            nn.Linear(d + N_ANN_FEATURES, d),
            nn.GELU(),
            nn.Linear(d, 2),  # [predicted log-intensity logit, subformula presence logit]
        )

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        disable_tree_bias: bool = False,
        disable_mist_bias: bool = False,
        compute_aux: bool = False,
    ) -> TreeCrossOut:
        """Run full multi-scan + GraphTower + TreeCrossAxial pass.

        Expects:
          - Spectrum bag fields: `mz (B_q, P)`, `pmz (B_q, P)`, `w (B_q, P)`, `peak_valid (B_q, P)`,
            `scan_idx (B_q, P)`, `adduct (B_q, P)`, `polarity (B_q, P)`, `ce (B_q, P, MAX_CE_VALUES)`,
            `s_valid (B_q, S)`, `s_add (B_q, S)`, `s_pol (B_q, S)`, `s_ce (B_q, S, MAX_CE_VALUES)`,
            `s_energy (B_q, S, 4)`, `ann (B_q, P, N_ANN)` (shared per bag; or `(B_q, C, P, N_ANN)` if multi-formula eval).
          - Molecule fields for `N_mol` unique batch molecules (`fp_idx, fp_val, fp_row, g_feat, g_kind, g_mol,
            g_bond_pos, g_bond, g_mol_tok, g_tok, g_len, mol_bond_adj`).
          - Pair mapping: `cand_mol (B_q, C)` int64 indexing into `0..N_mol-1`, `cand_valid (B_q, C)` bool,
            `frag_code (B_q, C, P)` uint8/int64, `frag_stat (B_q, C, P, 3)` float32,
            `frag_atoms (B_q, C, P, A_max)` bool/uint8.
        """
        mz = batch["mz"]
        B_q, P = mz.shape
        cand_mol = batch["cand_mol"].long()  # (B_q, C)
        cand_valid = batch["cand_valid"].bool()  # (B_q, C)
        C = cand_mol.shape[1]
        N_mol = batch["g_len"].shape[0]
        A = batch["frag_atoms"].shape[-1]

        # 1. Encode all query bags ONCE (`O(B_q)`) and all unique molecules ONCE (`O(N_mol)`)
        qp, z_spec, _, _, _ = self.spec(
            mz,
            batch["pmz"],
            batch["w"],
            batch["peak_valid"],
            batch["scan_idx"],
            batch["adduct"],
            batch["polarity"],
            batch["ce"],
            batch["s_valid"],
            batch["s_add"],
            batch["s_pol"],
            batch["s_ce"],
            batch["s_energy"],
        )
        z_mol, mol_atoms, mol_atom_valid, mol_bond_adj = self.mol(batch, N_mol)

        # 2. Gather per-pair candidate heavy-atom states (NO `glob` token!)
        flat_cm = cand_mol.clamp(0, N_mol - 1).reshape(-1)  # (N_pair,)
        N_pair = B_q * C
        a_raw = mol_atoms[flat_cm]  # (N_pair, A, d_mol)
        a_valid = mol_atom_valid[flat_cm]  # (N_pair, A)
        b_adj = mol_bond_adj[flat_cm]  # (N_pair, A, A)
        n_atoms = a_valid.float().sum(dim=-1)  # (N_pair,)

        # 3. Unconditional `[mean_in, mean_out]` fragment & neutral-loss atom pooling
        frag_mask = (batch["frag_atoms"].reshape(N_pair, P, A).bool() & a_valid[:, None, :]).to(a_raw.dtype)
        matched = frag_mask.sum(dim=-1, keepdim=True) > 0.5  # (N_pair, P, 1)
        rest_mask = ((a_valid[:, None, :] & (~(frag_mask > 0.5))) & matched).to(a_raw.dtype)
        in_mean = torch.bmm(frag_mask, a_raw) / frag_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        out_mean = torch.bmm(rest_mask, a_raw) / rest_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        frag_pool = self.frag_pool_proj(
            torch.cat([self.frag_pool_ln(in_mean), self.frag_pool_ln(out_mean)], dim=-1)
        )

        # 4. Assemble initial peak tokens `(N_pair, P, d_cross)`
        qp_proj = self.q_in(qp).unsqueeze(1).expand(B_q, C, P, -1).reshape(N_pair, P, -1)
        ann = batch["ann"]
        if ann.dim() == 3:
            ann_feat_q = annotation_features(ann)  # (B_q, P, N_ANN_FEATURES)
            ann_proj = self.ann_in(ann_feat_q).unsqueeze(1).expand(B_q, C, P, -1).reshape(N_pair, P, -1)
        else:
            ann_feat_p = annotation_features(ann.reshape(N_pair, P, -1))
            ann_proj = self.ann_in(ann_feat_p)
        fc_oh = F.one_hot(batch["frag_code"].reshape(N_pair, P).long().clamp(0, N_FRAGMENT_CODES - 1), N_FRAGMENT_CODES).to(qp_proj.dtype)
        f_code = fc_oh @ self.frag_code_emb.weight.to(qp_proj.dtype)
        f_stat = self.frag_stat_in(batch["frag_stat"].reshape(N_pair, P, N_FRAGMENT_STATS).float())
        p_valid_pair = batch["peak_valid"].unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)
        x = (qp_proj + ann_proj + f_code + f_stat + frag_pool) * p_valid_pair[..., None].to(qp_proj.dtype)

        # 5. Build combined Peak<->Peak pair bias: `B_mist (cut-free)` + `B_tree (0.08ms M @ M.T)`
        eye_p = torch.eye(P, device=x.device, dtype=torch.bool)[None, None, :, :]
        pair_bias = torch.zeros((N_pair, self.cfg.cross_heads, P, P), dtype=torch.float32, device=x.device)
        if self.mist_bias is not None and not disable_mist_bias:
            if ann.dim() == 3:
                bm = self.mist_bias(ann, batch["w"], batch["ce"], batch["peak_valid"])  # (B_q, H, P, P)
                pair_bias = pair_bias + bm.unsqueeze(1).expand(B_q, C, -1, P, P).reshape(N_pair, -1, P, P)
            else:
                w_p = batch["w"].unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)
                ce_p = batch["ce"].unsqueeze(1).expand(B_q, C, P, -1).reshape(N_pair, P, -1)
                pair_bias = pair_bias + self.mist_bias(ann.reshape(N_pair, P, -1), w_p, ce_p, p_valid_pair)
        if self.tree_bias is not None and not disable_tree_bias:
            pair_bias = pair_bias + self.tree_bias(frag_mask, n_atoms)
        pair_bias = pair_bias.to(x.dtype).masked_fill(~(p_valid_pair[:, None, None, :] | eye_p), _neg_mask(x.dtype)).contiguous()

        cos_q, sin_q = self.cross_rope.angles(mz)  # (B_q, H, P, hd)
        cos_p = cos_q.repeat_interleave(C, dim=0)
        sin_p = sin_q.repeat_interleave(C, dim=0)

        a_init = self.atom_in(a_raw) * a_valid[..., None].to(x.dtype)
        a = a_init

        # 6. Run 3 factorized bidirectional TreeCrossAxial layers
        for layer in self.layers:
            x, a = layer(x, a, p_valid_pair, a_valid, b_adj, frag_mask, pair_bias, self.cross_rope, cos_p, sin_p, B_q, C, cand_valid)

        # 7. Dual Peak + Atom-Accounting Delta Readout + Post-Pool Comparative Block
        x_ln = self.peak_ln(x)
        att = self.peak_pool(x_ln).masked_fill(~p_valid_pair[..., None], -1e9)
        pw = F.softmax(att.float(), dim=1).to(x_ln.dtype)
        h_peak = self.peak_out(torch.einsum("nph,npd->nhd", pw, x_ln).reshape(N_pair, -1))
        h_atom_delta = ((a - a_init) * a_valid[..., None].to(a.dtype)).sum(dim=1) / n_atoms.clamp(min=1.0)[:, None].to(a.dtype)
        h = (h_peak + self.atom_delta_proj(h_atom_delta)).view(B_q, C, -1)
        if self.post_cand is not None:
            h = self.post_cand(h, cand_valid, cand_valid)

        with torch.autocast(x.device.type, enabled=False):
            score = self.score_head(self.final_ln(h.float())).squeeze(-1)  # (B_q, C)
            poe_bias = self.poe_head(z_mol[flat_cm].detach().float()).view(B_q, C)

            aux_pred = None
            if compute_aux and "truth_slot" in batch and ann.dim() == 3:
                # Truth-only cut-free peak anchor: predict observed intensity & subformula match from truth atom mean
                t_slot = batch["truth_slot"].long()  # (B_q,)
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
        )
