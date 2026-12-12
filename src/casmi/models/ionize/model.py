"""IonizeBayesNet: fast hybrid Edge-Aware GINE + Sparse WL Count-FP + Acid-Base PhysChem model.

Predicts a compact 33-float physical ionization/lability parameter vector per molecule M, completely
independent of the query spectrum so candidate inference runs once per unique structure (~10k mols/s).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from casmi.ionize.features import N_PHYSCHEM, WL_DIM

ADDUCT_NAMES = (
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
)
ADDUCT_TO_IDX = {a: i for i, a in enumerate(ADDUCT_NAMES)}
ADDUCT_POLARITY = (1, -1, 1, 1, -1, -1)

TRAIN_LIBS = (
    "enveda-180",
    "gnps",
    "pluskal_ms2",
    "riken",
    "massbank",
    "mona",
    "msdial",
    "spectraverse",
    "other",
)
TRAIN_LIB_TO_IDX = {lib: i for i, lib in enumerate(TRAIN_LIBS)}

CONT_CHANNELS = ("pol", "adduct", "ce_bpi", "step_bpi", "prec_logit", "prec_bpi")
N_CONT = len(CONT_CHANNELS)

PRESENCE_NAMES = ("has_pos", "has_neg", "has_Na", "has_NH4", "has_Form", "has_Cl")
N_PRESENCE = len(PRESENCE_NAMES)

SLICE_ALPHA = slice(0, 5)
SLICE_CE_BPI = slice(5, 11)
SLICE_PREC_LOGIT = slice(11, 17)
SLICE_PREC_BPI = slice(17, 21)
SLICE_PRESENCE = slice(21, 27)
SLICE_DLOGSIG = slice(27, 33)
PARAM_DIM = 33


@dataclass
class IonizeBayesConfig:
    d_gnn: int = 192
    n_gnn_layers: int = 4
    n_attn_heads: int = 4
    d_wl: int = 192
    d_phys: int = 128
    d_trunk: int = 256
    wl_dim: int = WL_DIM
    n_physchem: int = N_PHYSCHEM
    dropout: float = 0.20
    wl_drop: float = 0.25
    hetero_clamp: float = 0.30
    n_train_libs: int = len(TRAIN_LIBS)
    coupled_latent: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class SwiGLUBlock(nn.Module):
    def __init__(self, d: int, mult: int = 2, dropout: float = 0.10):
        super().__init__()
        h = d * mult
        self.norm = nn.LayerNorm(d)
        self.w_gate_val = nn.Linear(d, 2 * h)
        self.w_out = nn.Linear(h, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, v = self.w_gate_val(self.norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.w_out(F.silu(g) * v))


class AtomBondEncoder(nn.Module):
    """Embeds the 9 discrete atom features and 3 discrete bond features from PackedGraphs."""

    ATOM_VOCABS = (32, 8, 8, 8, 2, 4, 12, 8, 8)
    BOND_VOCABS = (8, 2, 2)

    def __init__(self, d: int):
        super().__init__()
        self.atom_embs = nn.ModuleList([nn.Embedding(v, d) for v in self.ATOM_VOCABS])
        self.bond_embs = nn.ModuleList([nn.Embedding(v, d) for v in self.BOND_VOCABS])
        self.atom_norm = nn.LayerNorm(d)
        self.bond_norm = nn.LayerNorm(d)

    def encode_atoms(self, af: torch.Tensor) -> torch.Tensor:
        out = None
        for i, emb in enumerate(self.atom_embs):
            v = af[:, i].long().clamp(0, self.ATOM_VOCABS[i] - 1)
            e = emb(v)
            out = e if out is None else out + e
        return self.atom_norm(out)

    def encode_bonds(self, ef: torch.Tensor) -> torch.Tensor:
        out = None
        for i, emb in enumerate(self.bond_embs):
            v = ef[:, i].long().clamp(0, self.BOND_VOCABS[i] - 1)
            e = emb(v)
            out = e if out is None else out + e
        return self.bond_norm(out)


class GINELayer(nn.Module):
    """Residual Edge-Aware GINE layer with LayerNorm and SwiGLU FFN."""

    def __init__(self, d: int, dropout: float = 0.10):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.edge_proj = nn.Linear(d, d)
        self.msg_mlp = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.eps = nn.Parameter(torch.zeros(1))
        self.ffn = SwiGLUBlock(d, mult=2, dropout=dropout)

    def forward(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        e: torch.Tensor,
    ) -> torch.Tensor:
        hn = self.norm1(h)
        if src.numel() > 0:
            msg = F.silu(hn[src] + self.edge_proj(e))
            agg = torch.zeros_like(hn)
            agg.index_add_(0, dst, msg.to(agg.dtype))
        else:
            agg = torch.zeros_like(hn)
        h = h + self.msg_mlp((1.0 + self.eps) * hn + agg)
        return self.ffn(h)


class MultiSiteGraphPool(nn.Module):
    """Multi-scale pooling: mean + max + log1p-sum + H learned attention heads.

    Physically critical: gas-phase acidity, proton affinity, Na+ chelation, and CID lability are
    dominated by the SINGLE strongest acidic/basic/chelating/labile site (`max` + attention heads),
    not just the molecular mean.
    """

    def __init__(self, d: int, n_heads: int = 4):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.attn_logits = nn.Linear(d, n_heads)
        self.attn_vals = nn.Linear(d, d)
        self.proj = nn.Sequential(
            nn.LayerNorm(d * (3 + n_heads)),
            nn.Linear(d * (3 + n_heads), d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

    def forward(self, h: torch.Tensor, batch: torch.Tensor, n_mols: int) -> torch.Tensor:
        device, dtype = h.device, h.dtype
        d = self.d
        if h.shape[0] == 0:
            return torch.zeros((n_mols, d), device=device, dtype=dtype)

        ones = torch.ones((h.shape[0], 1), device=device, dtype=torch.float32)
        cnt = torch.zeros((n_mols, 1), device=device, dtype=torch.float32)
        cnt.index_add_(0, batch, ones)
        cnt_safe = cnt.clamp(min=1.0)

        h_f = h.float()
        h_sum = torch.zeros((n_mols, d), device=device, dtype=torch.float32)
        h_sum.index_add_(0, batch, h_f)
        h_mean = h_sum / cnt_safe
        h_lsum = h_sum / torch.sqrt(cnt_safe)

        h_max = torch.full((n_mols, d), -1e4, device=device, dtype=torch.float32)
        h_max.scatter_reduce_(0, batch.unsqueeze(-1).expand(-1, d), h_f, reduce="amax", include_self=True)
        empty = (cnt.squeeze(-1) == 0)
        if empty.any():
            h_max = torch.where(empty.unsqueeze(-1), torch.zeros_like(h_max), h_max)

        logits = self.attn_logits(h).float()
        vals = self.attn_vals(h).float()
        l_max = torch.full((n_mols, self.n_heads), -1e4, device=device, dtype=torch.float32)
        l_max.scatter_reduce_(
            0, batch.unsqueeze(-1).expand(-1, self.n_heads), logits, reduce="amax", include_self=True
        )
        exp_l = torch.exp((logits - l_max[batch]).clamp(-20.0, 0.0))
        denom = torch.zeros((n_mols, self.n_heads), device=device, dtype=torch.float32)
        denom.index_add_(0, batch, exp_l)
        w = exp_l / denom[batch].clamp(min=1e-6)

        head_outs = []
        for k in range(self.n_heads):
            hk = torch.zeros((n_mols, d), device=device, dtype=torch.float32)
            hk.index_add_(0, batch, vals * w[:, k : k + 1])
            head_outs.append(hk)

        cat = torch.cat([h_mean, h_max, h_lsum, *head_outs], dim=-1).to(dtype)
        return self.proj(cat)


class IonizeBayesNet(nn.Module):
    def __init__(self, cfg: IonizeBayesConfig | None = None):
        super().__init__()
        self.cfg = cfg or IonizeBayesConfig()
        c = self.cfg

        self.ab_enc = AtomBondEncoder(c.d_gnn)
        self.gnn_layers = nn.ModuleList([GINELayer(c.d_gnn, c.dropout) for _ in range(c.n_gnn_layers)])
        self.gnn_pool = MultiSiteGraphPool(c.d_gnn, c.n_attn_heads)

        self.wl_bag = nn.EmbeddingBag(c.wl_dim, c.d_wl, mode="sum")
        nn.init.normal_(self.wl_bag.weight, mean=0.0, std=0.02)
        self.wl_mlp = nn.Sequential(
            nn.LayerNorm(c.d_wl),
            SwiGLUBlock(c.d_wl, mult=2, dropout=c.dropout),
        )

        self.phys_in = nn.Sequential(
            nn.Linear(c.n_physchem, c.d_phys),
            nn.LayerNorm(c.d_phys),
            nn.SiLU(),
            SwiGLUBlock(c.d_phys, mult=2, dropout=c.dropout),
        )

        in_fuse = c.d_gnn + c.d_wl + c.d_phys
        self.trunk_in = nn.Sequential(
            nn.LayerNorm(in_fuse),
            nn.Linear(in_fuse, c.d_trunk),
        )
        self.trunk_blocks = nn.Sequential(
            SwiGLUBlock(c.d_trunk, mult=2, dropout=c.dropout),
            SwiGLUBlock(c.d_trunk, mult=2, dropout=c.dropout),
        )
        self.trunk_norm = nn.LayerNorm(c.d_trunk)

        if c.coupled_latent:
            self.head_phi = nn.Linear(c.d_trunk, 6)
            self.pres_scale = nn.Parameter(torch.ones(6, dtype=torch.float32))
            self.pres_bias = nn.Parameter(torch.zeros(6, dtype=torch.float32))
            self.head_alpha = nn.Linear(c.d_trunk, 5)
            self.head_presence = nn.Linear(c.d_trunk, N_PRESENCE)
            nn.init.zeros_(self.head_alpha.weight)
            nn.init.zeros_(self.head_alpha.bias)
            nn.init.zeros_(self.head_presence.weight)
            nn.init.zeros_(self.head_presence.bias)
        else:
            self.head_alpha = nn.Linear(c.d_trunk, 5)
            self.head_presence = nn.Linear(c.d_trunk, N_PRESENCE)
        self.head_ce_bpi = nn.Linear(c.d_trunk, 6)
        self.head_prec_logit = nn.Linear(c.d_trunk, 6)
        self.head_prec_bpi = nn.Linear(c.d_trunk, 4)
        self.head_dlogsig = nn.Linear(c.d_trunk, N_CONT)
        nn.init.zeros_(self.head_dlogsig.weight)
        nn.init.zeros_(self.head_dlogsig.bias)

        init_sig = torch.tensor([2.0, 2.0, 0.7, 0.6, 2.0, 1.5], dtype=torch.float32)
        self.log_sigma_base = nn.Parameter(torch.log(init_sig))
        self.raw_nu = nn.Parameter(torch.full((N_CONT,), 3.0, dtype=torch.float32))

        self.lib_alpha_off = nn.Parameter(torch.zeros((c.n_train_libs, 6), dtype=torch.float32))
        self.lib_prec_off = nn.Parameter(torch.zeros((c.n_train_libs, 2), dtype=torch.float32))
        self.lib_pres_off = nn.Parameter(torch.zeros((c.n_train_libs, N_PRESENCE), dtype=torch.float32))

    def get_lib_alpha_off(self) -> torch.Tensor:
        """Library adduct log-BPI offsets with enveda-180 (row 0) and [M+H]+ (col 0) pinned to 0."""
        off = self.lib_alpha_off.clone()
        off[0, :] = 0.0
        off[:, 0] = 0.0
        return off

    def get_lib_prec_off(self) -> torch.Tensor:
        """Library precursor-logit offsets with enveda-180 (row 0) pinned to 0."""
        off = self.lib_prec_off.clone()
        off[0, :] = 0.0
        return off

    def get_lib_pres_off(self) -> torch.Tensor:
        """Library presence logit offsets with enveda-180 (row 0) pinned to 0."""
        off = self.lib_pres_off.clone()
        off[0, :] = 0.0
        return off

    def get_nu(self) -> torch.Tensor:
        return 3.0 + F.softplus(self.raw_nu)

    def forward(
        self,
        atom_feat: torch.Tensor,
        atom_batch: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_feat: torch.Tensor,
        wl_idx: torch.Tensor,
        wl_val: torch.Tensor,
        wl_off: torch.Tensor,
        physchem: torch.Tensor,
    ) -> torch.Tensor:
        """Return `(B, 33)` physical parameter tensor in fp32."""
        n_mols = physchem.shape[0]
        if atom_feat.shape[0] > 0:
            h = self.ab_enc.encode_atoms(atom_feat)
            e = self.ab_enc.encode_bonds(edge_feat) if edge_src.numel() > 0 else torch.zeros(
                (0, self.cfg.d_gnn), device=h.device, dtype=h.dtype
            )
            for layer in self.gnn_layers:
                h = layer(h, edge_src, edge_dst, e)
            g_emb = self.gnn_pool(h, atom_batch, n_mols)
        else:
            g_emb = torch.zeros((n_mols, self.cfg.d_gnn), device=physchem.device, dtype=physchem.dtype)

        w_eff = wl_val.to(self.wl_bag.weight.dtype)
        if self.training and self.cfg.wl_drop > 0.0:
            keep = (torch.rand_like(w_eff) >= self.cfg.wl_drop).to(w_eff.dtype)
            w_eff = w_eff * keep / (1.0 - self.cfg.wl_drop)
        wl_emb = self.wl_bag(wl_idx, wl_off, per_sample_weights=w_eff)
        wl_emb = self.wl_mlp(wl_emb)

        p_emb = self.phys_in(physchem)

        z = self.trunk_in(torch.cat([g_emb, wl_emb, p_emb], dim=-1))
        z = self.trunk_norm(self.trunk_blocks(z))

        if self.cfg.coupled_latent:
            phi = self.head_phi(z).float()
            res_a = self.head_alpha(z).float()
            res_p = self.head_presence(z).float()
            alpha = (phi[:, 1:] - phi[:, :1]) + 0.5 * res_a
            pres = F.softplus(self.pres_scale) * phi + self.pres_bias + 0.5 * res_p
            self._last_res_reg = 0.05 * ((res_a * res_a).mean() + (res_p * res_p).mean())
        else:
            alpha = self.head_alpha(z).float()
            pres = self.head_presence(z).float()
            self._last_res_reg = None
        ce_bpi = self.head_ce_bpi(z).float()
        prec_logit = self.head_prec_logit(z).float()
        prec_bpi = self.head_prec_bpi(z).float()
        dlogsig = self.cfg.hetero_clamp * torch.tanh(self.head_dlogsig(z).float())
        return torch.cat([alpha, ce_bpi, prec_logit, prec_bpi, pres, dlogsig], dim=-1)


def student_t_log_prob(
    y: torch.Tensor,
    loc: torch.Tensor,
    log_scale: torch.Tensor,
    df: torch.Tensor,
) -> torch.Tensor:
    """Exact Student-t log-density `log p(y | loc, scale, df)` (broadcast-safe, fp32)."""
    scale = torch.exp(log_scale.clamp(-3.0, 3.0))
    z = (y - loc) / scale
    half_df = 0.5 * df
    half_df1 = 0.5 * (df + 1.0)
    log_norm = (
        torch.lgamma(half_df1)
        - torch.lgamma(half_df)
        - 0.5 * torch.log(df * np.pi)
        - log_scale.clamp(-3.0, 3.0)
    )
    return log_norm - half_df1 * torch.log1p((z * z) / df)


def eval_ce_curve_torch(
    ce: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
) -> torch.Tensor:
    """Evaluate `g(CE) = c1 * x + c2 * x^2` with `x = (CE - 20.0) / 40.0` (clamped CE in [5, 120])."""
    x = (ce.clamp(5.0, 120.0) - 20.0) / 40.0
    return c1 * x + c2 * (x * x)


def eval_step_curve_torch(
    c1: torch.Tensor,
    c2: torch.Tensor,
    dstep: torch.Tensor,
) -> torch.Tensor:
    """Canonical stepped 20/40/60 eV log-BPI relative to 20 eV."""
    g20 = torch.zeros_like(c1)
    g40 = c1 * 0.5 + c2 * 0.25
    g60 = c1 * 1.0 + c2 * 1.0
    stacked = torch.stack([g20, g40, g60], dim=-1)
    return torch.logsumexp(stacked, dim=-1) - float(np.log(3.0)) + dstep
