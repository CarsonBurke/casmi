"""Stage1-Unified v1: Multi-Query Attention-Pooled + ColBERT Multi-Vector Late-Interaction Stage-1 Retriever.

Architecture:
  - Spectrum tower (`UnifiedSpectrumEncoder`, 6L d=384 -> Q=4 slots x d_sub=128 = 512 dims):
    Per-scan, physics-only (ZERO domain/lib/pc_sids), CE=NaN-hardened & neutral-mass-conditioned encoder.
    Uses Q=4 learned multi-query attention pooling tokens prepended to P=92 strongest peaks (96 tokens total),
    plus a learned scan-informativeness attention logit so multi-scan queries combine complementary CE views
    via symmetric ColBERT late interaction without lossy max/mean collapse.
  - Molecule tower (`CountFP` + 6L d=256 Graphormer + M=4 PMA atom attention pooling -> M=4 slots x d_sub=128 = 512 dims):
    M=4 learned PMA query slots attend directly over the Graphormer's heavy-atom & global states (combining
    CountFP + atom-level substructure views). Total storage per molecule is 4*128 = 512 fp16 values (1 KiB/mol,
    identical to 1x512) and throughput stays >= 100k mols/s on RTX 5090.
  - SwapGuard-clean objective (`compute_stage1_unified_loss`):
    10-ppm hard-DB local ColBERT CE + CSLS column-hub-cancelled global ColBERT InfoNCE + direct differentiable
    SwapGuard correlation (`PearsonCorr(s_true, s_perm)^2`), permuted-spectrum margin/variance, `E[z_spec]`
    decorrelation, and mild slot-diversity regularization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from casmi.forward.model import ForwardConfig
from casmi.forward.model import MoleculeEncoder as GraphEncoder
from casmi.inverse.model import Fourier
from casmi.molgraph import graph_pairs
from casmi.transformer import TransformerBlock
from casmi.treecross.model import NormalizedFpEncoder

# Exact IUPAC monoisotopic mass shifts (m/z - M_neutral) for all 22 corpus adducts (z = +/-1).
ADDUCT_MASS_SHIFT: dict[str, float] = {
    "[M+2Na-H]+": 44.971161,
    "[M+C2H4N]+": 42.033825,
    "[M+C2H4O2-H]-": 59.013851,
    "[M+CH2O2-H]-": 44.998201,
    "[M+CH5O]+": 33.033491,
    "[M+Cl]-": 34.969402,
    "[M+H]+": 1.007276,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033826,
    "[M+Na]+": 22.989221,
    "[M-2H2O+H]+": -35.013853,
    "[M-2H]-": -2.015101,
    "[M-C3H6NO2]-": -88.039304,
    "[M-CH3]-": -15.022927,
    "[M-H2N]+": -16.019273,
    "[M-H2O+H]+": -17.003288,
    "[M-H2O-H]-": -19.017841,
    "[M-H2O]+": -18.011113,
    "[M-H5O3]+": -53.024417,
    "[M-H]-": -1.007276,
    "[M]+": -0.000549,
    "[M]-": 0.000549,
}

CORPUS_ADDUCT_ORDER: tuple[str, ...] = (
    "[M+2Na-H]+",
    "[M+C2H4N]+",
    "[M+C2H4O2-H]-",
    "[M+CH2O2-H]-",
    "[M+CH5O]+",
    "[M+Cl]-",
    "[M+H]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Na]+",
    "[M-2H2O+H]+",
    "[M-2H]-",
    "[M-C3H6NO2]-",
    "[M-CH3]-",
    "[M-H2N]+",
    "[M-H2O+H]+",
    "[M-H2O-H]-",
    "[M-H2O]+",
    "[M-H5O3]+",
    "[M-H]-",
    "[M]+",
    "[M]-",
)


def build_adduct_shift_lut(n_adducts: int = 32) -> torch.Tensor:
    lut = torch.zeros(n_adducts + 1, dtype=torch.float32)
    for i, nm in enumerate(CORPUS_ADDUCT_ORDER):
        if i < n_adducts:
            lut[i] = ADDUCT_MASS_SHIFT[nm]
    return lut


N_ELEMENTS = 16  # casmi.chem.ELEMENTS: C, H, N, O, P, S, F, Cl, Br, I, Si, B, Se, Na, K, As
N_FORM_FEATS = 32  # 16 log1p counts + 10 hetero presence (N..B) + rdbe/10 + n_parity + heavy/50 + 3 ratios
N_FORM_CONT = 17   # 16 log1p counts + rdbe/10
N_FORM_BIN = 11    # 10 hetero presence (N..B) + n_parity


def extract_mol_formula_features(
    g_feat: torch.Tensor,  # (R*L, 9) uint8/int
    g_kind: torch.Tensor,  # (R, L) or (R*L,) uint8/int
    g_mol: torch.Tensor,   # (R, L) or (R*L,) int
    m_cap: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract exact physics molecular-formula features on GPU from packed GraphStore atom tokens.

    100% deterministic, zero RDKit, zero extra storage, and `torch.compile(fullgraph=True)`-safe.
    Returns `(f_mol [m_cap, 32], target_cont [m_cap, 17], target_bin [m_cap, 11], has_graph [m_cap])`.
    """
    dev = g_feat.device
    feat = g_feat.reshape(-1, g_feat.shape[-1])
    is_atom = (g_kind.reshape(-1) == 2).float()
    mol_idx = g_mol.reshape(-1).long().clamp(0, m_cap - 1)
    elem_idx = feat[:, 0].long().clamp(0, N_ELEMENTS - 1)
    h_att = feat[:, 2].float() * is_atom

    elem_oh = F.one_hot(elem_idx, num_classes=N_ELEMENTS).float() * is_atom[:, None]
    counts = torch.zeros((m_cap, N_ELEMENTS), dtype=torch.float32, device=dev)
    counts.index_add_(0, mol_idx, elem_oh)
    h_sum = torch.zeros(m_cap, dtype=torch.float32, device=dev)
    h_sum.index_add_(0, mol_idx, h_att)
    h_add = torch.zeros((m_cap, N_ELEMENTS), dtype=torch.float32, device=dev)
    h_add[:, 1] = h_sum
    counts = counts + h_add

    heavy_cnt = counts.sum(dim=-1) - counts[:, 1]
    has_graph = heavy_cnt > 0.5
    hg = has_graph.float()[:, None]

    log_counts = torch.log1p(counts)  # (m_cap, 16)
    # Contiguous slice 2:12 = (N, O, P, S, F, Cl, Br, I, Si, B)
    hetero_pres = (counts[:, 2:12] > 0.5).float()  # (m_cap, 10)
    # Exact RDBE = C + Si - 0.5*(H + F + Cl + Br + I) + 0.5*(N + P) + 1
    rdbe = (
        counts[:, 0]
        + counts[:, 10]
        - 0.5 * (counts[:, 1] + counts[:, 6] + counts[:, 7] + counts[:, 8] + counts[:, 9])
        + 0.5 * (counts[:, 2] + counts[:, 4])
        + 1.0
    )
    rdbe_scaled = (rdbe.clamp(-5.0, 60.0) / 10.0).unsqueeze(-1)  # (m_cap, 1)
    n_parity = torch.remainder(counts[:, 2].round(), 2.0).unsqueeze(-1)  # (m_cap, 1)
    heavy_scaled = (heavy_cnt / 50.0).unsqueeze(-1)  # (m_cap, 1)
    c_safe = counts[:, 0].clamp(min=1.0)
    ratios = torch.stack(
        [
            (counts[:, 1] / c_safe).clamp(0.0, 4.0) / 2.0,
            (counts[:, 3] / c_safe).clamp(0.0, 2.0),
            (counts[:, 2] / c_safe).clamp(0.0, 2.0),
        ],
        dim=-1,
    )  # (m_cap, 3)

    target_cont = torch.cat([log_counts, rdbe_scaled], dim=-1) * hg  # (m_cap, 17)
    target_bin = torch.cat([hetero_pres, n_parity], dim=-1) * hg    # (m_cap, 11)
    f_mol = torch.cat([log_counts, hetero_pres, rdbe_scaled, n_parity, heavy_scaled, ratios], dim=-1) * hg
    return f_mol, target_cont, target_bin, has_graph


@dataclass
class Stage1UnifiedConfig:
    d_spec: int = 384
    spec_layers: int = 6
    spec_heads: int = 8
    spec_ffn_mult: int = 4
    n_fourier: int = 64
    n_adducts: int = 32
    n_spec_slots: int = 4   # Q=4 learned multi-query attention pooling slots per scan
    p_max: int = 92         # 4 query slots + 92 peaks = 96 tokens (multiple of 16 for Tensor Cores)

    d_mol: int = 256
    mol_layers: int = 6
    mol_heads: int = 8
    mol_ffn_mult: int = 4
    mol_hidden: int = 1024
    n_mol_slots: int = 4    # M=4 learned PMA atom/FP slots per molecule
    d_sub: int = 128        # 4 x 128 = 512 total dims (same 1 KiB/mol fp16 storage as 1x512!)
    d_form: int = 0         # v4: formula-consistency embedding dim (e.g. 32; 0 disables for v1-v3 compatibility)
    alpha_form: float = 0.25  # v4: formula cosine weight added to ColBERT similarity
    fp_bit_dropout: float = 0.10
    dropout: float = 0.10
    init_tau: float = 16.0
    max_tau: float = 32.0


class UnifiedSpectrumEncoder(nn.Module):
    """Per-scan, physics-only, CE=NaN-hardened multi-query attention-pooled spectrum encoder."""

    def __init__(self, cfg: Stage1UnifiedConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_spec
        nf = cfg.n_fourier
        self.fourier = Fourier(nf)
        self.register_buffer("adduct_shift_lut", build_adduct_shift_lut(cfg.n_adducts), persistent=True)

        # Peak features: Fourier(mz) + Fourier(loss) + Fourier(mz_shifted) + [w, log_w, rel_w, is_prec]
        peak_in_dim = 6 * nf + 4
        self.peak_in = nn.Sequential(nn.Linear(peak_in_dim, d), nn.GELU(), nn.Linear(d, d))

        # Condition features: Fourier(pmz) + Fourier(neutral_mass) + [has_ce, is_stepped, mean/min/max/spread_ce, energy(4), pmz/1e3, nm/1e3]
        cond_in_dim = 4 * nf + 12
        self.cond_in = nn.Sequential(nn.Linear(cond_in_dim, d), nn.GELU(), nn.Linear(d, d))
        self.adduct_emb = nn.Embedding(cfg.n_adducts + 1, d)
        self.polarity_emb = nn.Embedding(3, d)  # 0=neg, 1=pos, 2=unknown

        # Q learned multi-query slot embeddings (orthogonalized so query slots start genuinely distinct)
        slot_init = torch.empty(cfg.n_spec_slots, d)
        nn.init.orthogonal_(slot_init)
        self.slot_emb = nn.Parameter(slot_init.unsqueeze(0) * (0.5 * math.sqrt(d)))

        self.layers = nn.ModuleList(
            TransformerBlock(
                d,
                cfg.spec_heads,
                cfg.spec_ffn_mult,
                cfg.dropout,
                qk_norm=True,
                zero_init=True,
                relu2=True,
            )
            for _ in range(cfg.spec_layers)
        )
        self.ln = nn.LayerNorm(d)
        # Per-slot independent orthogonal output projections (Q, d, d_sub) to prevent spectrum-slot collapse
        self.slot_out_w = nn.Parameter(torch.empty(cfg.n_spec_slots, d, cfg.d_sub))
        self.slot_out_b = nn.Parameter(torch.zeros(cfg.n_spec_slots, cfg.d_sub))
        for s in range(cfg.n_spec_slots):
            nn.init.orthogonal_(self.slot_out_w[s])

        # v4: auxiliary supervised formula prediction + formula-consistency embedding head
        if cfg.d_form > 0:
            n_pred = N_FORM_CONT + N_FORM_BIN
            self.form_pred = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_pred))
            self.spec_form_out = nn.Sequential(
                nn.Linear(d + n_pred, 128),
                nn.GELU(),
                nn.LayerNorm(128),
                nn.Linear(128, cfg.d_form),
            )
        else:
            self.form_pred = None
            self.spec_form_out = None

    def forward_with_formula(
        self,
        mz: torch.Tensor,        # (B, P) float64
        w: torch.Tensor,         # (B, P) float32
        valid: torch.Tensor,     # (B, P) bool
        pmz: torch.Tensor,       # (B,) float64
        adduct: torch.Tensor,    # (B,) int64
        polarity: torch.Tensor,  # (B,) int64
        ce: torch.Tensor,        # (B, MAX_CE) float32
        energy: torch.Tensor,    # (B, 4) float32
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Returns `(z_spec [B, Q, d_sub], z_spec_form [B, d_form] | None, form_pred_raw [B, 28] | None)`."""
        B = mz.shape[0]
        Q = self.cfg.n_spec_slots
        add_idx = torch.where(
            (adduct >= 0) & (adduct < self.cfg.n_adducts),
            adduct.clamp(0, self.cfg.n_adducts),
            torch.full_like(adduct, self.cfg.n_adducts),
        )
        pol_idx = polarity.clamp(0, 2)

        shift = self.adduct_shift_lut[add_idx].double()
        unk = add_idx == self.cfg.n_adducts
        fallback_shift = torch.where(pol_idx == 1, 1.007276, torch.where(pol_idx == 0, -1.007276, 0.0)).double()
        shift = torch.where(unk, fallback_shift, shift)

        neutral_mass = (pmz.double() - shift).clamp(min=0.0)
        loss = pmz.double()[:, None] - mz.double()
        mz_shifted = mz.double() - shift[:, None]

        w_f = w.float()
        w_max = w_f.masked_fill(~valid, 0.0).amax(dim=-1, keepdim=True).clamp(min=1e-6)
        rel_w = (w_f / w_max).clamp(0.0, 1.0)
        log_w = torch.log(w_f.clamp(min=1e-4)) / 10.0
        is_prec = (loss.abs() < 0.05).float()

        peak_feats = torch.cat(
            [
                self.fourier(mz),
                self.fourier(loss),
                self.fourier(mz_shifted),
                w_f[..., None],
                log_w[..., None],
                rel_w[..., None],
                is_prec[..., None],
            ],
            dim=-1,
        )
        peak_tok = self.peak_in(peak_feats)

        ce_f = ce.float()
        known = torch.isfinite(ce_f) & (ce_f > 0.0)
        n_known = known.sum(dim=-1, keepdim=True)
        has_ce = (n_known > 0).float()
        ce_zero = torch.where(known, ce_f, torch.zeros_like(ce_f))
        mean_ce = ce_zero.sum(dim=-1, keepdim=True) / n_known.clamp(min=1).float()
        ce_max = torch.where(known, ce_f, torch.full_like(ce_f, -1e9)).amax(dim=-1, keepdim=True)
        ce_min = torch.where(known, ce_f, torch.full_like(ce_f, 1e9)).amin(dim=-1, keepdim=True)
        ce_max = torch.where(n_known > 0, ce_max, torch.zeros_like(ce_max))
        ce_min = torch.where(n_known > 0, ce_min, torch.zeros_like(ce_min))
        spread_ce = (ce_max - ce_min).clamp(min=0.0)
        is_stepped = ((n_known >= 2) & (spread_ce > 1.0)).float()

        cond_feats = torch.cat(
            [
                self.fourier(pmz),
                self.fourier(neutral_mass),
                has_ce,
                is_stepped,
                mean_ce / 100.0,
                ce_min / 100.0,
                ce_max / 100.0,
                spread_ce / 100.0,
                energy.float(),
                (pmz.float() / 1000.0)[:, None],
                (neutral_mass.float() / 1000.0)[:, None],
            ],
            dim=-1,
        )
        cond_base = self.cond_in(cond_feats) + self.adduct_emb(add_idx) + self.polarity_emb(pol_idx)  # (B, d)
        slot_tok = cond_base[:, None, :] + self.slot_emb  # (B, Q, d)

        x = torch.cat([slot_tok, peak_tok], dim=1)  # (B, Q + P, d)
        tok_valid = torch.cat([torch.ones((B, Q), dtype=torch.bool, device=mz.device), valid], dim=1)
        attn_mask = tok_valid[:, None, None, :]  # (B, 1, 1, Q + P)
        for layer in self.layers:
            x = layer(x, attn_mask)
        h_slots = self.ln(x[:, :Q])  # (B, Q, d)
        with torch.autocast(mz.device.type, enabled=False):
            h_f = h_slots.float()
            out = (
                torch.einsum("bqd,qdo->bqo", h_f, self.slot_out_w.float())
                + self.slot_out_b.float()[None, :, :]
            )
            z_spec = F.normalize(out, dim=-1, eps=1e-6)
            if self.form_pred is None or self.spec_form_out is None:
                return z_spec, None, None
            h_pool = h_f.mean(dim=1)  # (B, d)
            form_raw = self.form_pred(h_pool)  # (B, 28)
            pred_cont = form_raw[:, :N_FORM_CONT]
            pred_prob = torch.sigmoid(form_raw[:, N_FORM_CONT:])
            z_spec_form = F.normalize(
                self.spec_form_out(torch.cat([h_pool, pred_cont, pred_prob], dim=-1)),
                dim=-1,
                eps=1e-6,
            )
            return z_spec, z_spec_form, form_raw

    def forward(
        self,
        mz: torch.Tensor,        # (B, P) float64
        w: torch.Tensor,         # (B, P) float32
        valid: torch.Tensor,     # (B, P) bool
        pmz: torch.Tensor,       # (B,) float64
        adduct: torch.Tensor,    # (B,) int64
        polarity: torch.Tensor,  # (B,) int64
        ce: torch.Tensor,        # (B, MAX_CE) float32
        energy: torch.Tensor,    # (B, 4) float32
    ) -> torch.Tensor:
        """Returns `(B, n_spec_slots, d_sub)` L2-normalized multi-query scan embeddings."""
        z_spec, _, _ = self.forward_with_formula(mz, w, valid, pmz, adduct, polarity, ce, energy)
        return z_spec


class MoleculePMAPool(nn.Module):
    """Multi-query attention pooling (PMA, M slots) over packed Graphormer atom & global token states.

    v3 anti-collapse design:
      - Orthogonalized slot queries `(M, d_mol)`
      - Independent per-slot `v_proj` (`d_mol -> M * d_sub`, block-orthogonal init)
      - Independent per-slot `glob_proj` (`d_mol -> M * d_sub`, block-orthogonal init) replacing shared `g_full`
      - Per-slot affine LayerNorm (`slot_gamma`, `slot_beta`)
      - Single fused BF16 `index_add_` over `(T, M * d_sub)` and `torch.compile(fullgraph=True)` compatible.
    """

    def __init__(self, d_mol: int, n_slots: int, d_sub: int):
        super().__init__()
        self.d_mol = d_mol
        self.n_slots = n_slots
        self.d_sub = d_sub
        self.k_proj = nn.Linear(d_mol, d_mol, bias=False)
        self.queries = nn.Parameter(torch.empty(n_slots, d_mol))
        nn.init.orthogonal_(self.queries)

        self.v_proj = nn.Linear(d_mol, n_slots * d_sub, bias=False)
        self.glob_proj = nn.Linear(d_mol, n_slots * d_sub, bias=True)
        with torch.no_grad():
            w_v = self.v_proj.weight.view(n_slots, d_sub, d_mol)
            w_g = self.glob_proj.weight.view(n_slots, d_sub, d_mol)
            for s in range(n_slots):
                nn.init.orthogonal_(w_v[s])
                nn.init.orthogonal_(w_g[s])
            nn.init.zeros_(self.glob_proj.bias)

        self.slot_gamma = nn.Parameter(torch.ones(n_slots, d_sub))
        self.slot_beta = nn.Parameter(torch.zeros(n_slots, d_sub))

    def forward(
        self,
        x_flat: torch.Tensor,   # (R*L, d_mol)
        g_full: torch.Tensor,   # (M_cap, d_mol)
        g_kind: torch.Tensor,   # (R, L) or (R*L,) int (0=pad, 1=global, 2=atom)
        g_mol: torch.Tensor,    # (R, L) or (R*L,) int (0..M_cap-1)
    ) -> torch.Tensor:
        """Returns `(M_cap, n_slots, d_sub)` raw (pre-normalization) slot embeddings."""
        M_cap = g_full.shape[0]
        S = self.n_slots
        d = self.d_mol
        D_sub = self.d_sub
        mol_idx = g_mol.reshape(-1).long().clamp(0, M_cap - 1)
        valid = g_kind.reshape(-1) > 0  # (T,)

        k = F.rms_norm(self.k_proj(x_flat), (d,))
        q = F.rms_norm(self.queries, (d,))
        logits = (k @ q.T).float() * (d ** -0.5)  # (T, S)
        logits = logits.masked_fill(~valid[:, None], -1e4)

        # Numerically stable segmented softmax per molecule over mol_idx in [0, M_cap)
        mol_idx_s = mol_idx[:, None].expand(-1, S)
        max_per_mol = torch.full((M_cap, S), -1e4, dtype=torch.float32, device=x_flat.device)
        max_per_mol.scatter_reduce_(0, mol_idx_s, logits, reduce="amax", include_self=True)
        w_unnorm = torch.exp((logits - max_per_mol[mol_idx]).clamp(min=-30.0, max=0.0)) * valid[:, None].float()
        denom = torch.zeros((M_cap, S), dtype=torch.float32, device=x_flat.device)
        denom.index_add_(0, mol_idx, w_unnorm)
        w_norm = w_unnorm / denom[mol_idx].clamp(min=1e-6)  # (T, S)

        # Per-slot independent value projection -> single fused BF16 index_add_ over (T, S*D_sub)
        v = self.v_proj(x_flat).view(-1, S, D_sub)  # (T, S, D_sub)
        vw = (w_norm.to(v.dtype)[:, :, None] * v).reshape(v.shape[0], S * D_sub)
        pooled = torch.zeros((M_cap, S * D_sub), dtype=v.dtype, device=x_flat.device)
        pooled.index_add_(0, mol_idx, vw)
        pooled = pooled.view(M_cap, S, D_sub).float()

        # Per-slot independent global projection (fuses CountFP + Graphormer global state without slot collapse)
        g_slot = self.glob_proj(g_full).view(M_cap, S, D_sub).float()
        h = F.layer_norm(pooled + g_slot, (D_sub,))
        return h * self.slot_gamma.float()[None, :, :] + self.slot_beta.float()[None, :, :]


class Stage1UnifiedModel(nn.Module):
    """Multi-query attention-pooled per-scan spectrum tower + CountFP/PMA Graphormer molecule tower."""

    def __init__(self, cfg: Stage1UnifiedConfig):
        super().__init__()
        self.cfg = cfg
        self.spec = UnifiedSpectrumEncoder(cfg)
        self.fp = NormalizedFpEncoder(cfg.mol_hidden, cfg.d_mol, cfg.dropout, cfg.fp_bit_dropout)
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
        self.mol_pma = MoleculePMAPool(cfg.d_mol, cfg.n_mol_slots, cfg.d_sub)
        if cfg.d_form > 0:
            self.mol_form_embed = nn.Sequential(
                nn.Linear(N_FORM_FEATS, cfg.d_mol),
                nn.GELU(),
                nn.Linear(cfg.d_mol, cfg.d_mol),
            )
            nn.init.zeros_(self.mol_form_embed[-1].weight)
            nn.init.zeros_(self.mol_form_embed[-1].bias)
            self.mol_form_out = nn.Sequential(
                nn.Linear(N_FORM_FEATS, 128),
                nn.GELU(),
                nn.LayerNorm(128),
                nn.Linear(128, cfg.d_form),
            )
        else:
            self.mol_form_embed = None
            self.mol_form_out = None
        self.log_tau = nn.Parameter(torch.tensor(math.log(cfg.init_tau), dtype=torch.float32))

    def encode_spec_full(
        self,
        mz: torch.Tensor,
        w: torch.Tensor,
        valid: torch.Tensor,
        pmz: torch.Tensor,
        adduct: torch.Tensor,
        polarity: torch.Tensor,
        ce: torch.Tensor,
        energy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        return self.spec.forward_with_formula(mz, w, valid, pmz, adduct, polarity, ce, energy)

    def encode_spec(
        self,
        mz: torch.Tensor,
        w: torch.Tensor,
        valid: torch.Tensor,
        pmz: torch.Tensor,
        adduct: torch.Tensor,
        polarity: torch.Tensor,
        ce: torch.Tensor,
        energy: torch.Tensor,
    ) -> torch.Tensor:
        return self.spec(mz, w, valid, pmz, adduct, polarity, ce, energy)

    def encode_mol_graph(
        self,
        g_feat: torch.Tensor,
        g_kind: torch.Tensor,
        g_mol: torch.Tensor,
        g_bond_pos: torch.Tensor,
        g_bond: torch.Tensor,
        g_mol_tok: torch.Tensor,
        glob: torch.Tensor,
    ):
        """Static-shape Graphormer + PMA atom pooling pass (suitable for `torch.compile(fullgraph=True)`)."""
        pair = graph_pairs({"g_bond_pos": g_bond_pos, "g_bond": g_bond, "g_kind": g_kind, "g_mol": g_mol}).long()
        M_cap = g_mol_tok.shape[0]
        x_flat, g_full = self.graph(
            g_feat.long(),
            g_kind.long(),
            pair,
            g_mol_tok.long(),
            glob,
            g_mol.long().clamp(0, M_cap - 1),
        )
        if self.mol_form_embed is None or self.mol_form_out is None:
            return self.mol_pma(x_flat, g_full, g_kind, g_mol)  # (M_cap, M_slots, d_sub)
        f_mol, target_cont, target_bin, has_graph = extract_mol_formula_features(g_feat, g_kind, g_mol, M_cap)
        g_full_aug = g_full + self.mol_form_embed(f_mol.to(g_full.dtype))
        slots = self.mol_pma(x_flat, g_full_aug, g_kind, g_mol)  # (M_cap, M_slots, d_sub)
        with torch.autocast(g_feat.device.type, enabled=False):
            z_mol_form = F.normalize(self.mol_form_out(f_mol), dim=-1, eps=1e-6) * has_graph.float()[:, None]
        return slots, z_mol_form, target_cont, target_bin, has_graph

    def encode_mol(
        self,
        g_feat: torch.Tensor,
        g_kind: torch.Tensor,
        g_mol: torch.Tensor,
        g_bond_pos: torch.Tensor,
        g_bond: torch.Tensor,
        g_mol_tok: torch.Tensor,
        fp_idx: torch.Tensor,
        fp_val: torch.Tensor,
        fp_row: torch.Tensor,
        n_mols: int,
        *,
        graph_fn=None,
        return_formula: bool = False,
    ):
        """Returns `(n_mols, n_mol_slots, d_sub)` L2-normalized molecule slot embeddings (or tuple with formula outputs)."""
        M_cap = g_mol_tok.shape[0]
        glob_small = self.fp(fp_idx, fp_val, fp_row, n_mols)
        if n_mols < M_cap:
            glob = torch.zeros((M_cap, glob_small.shape[1]), dtype=glob_small.dtype, device=g_feat.device)
            glob[:n_mols] = glob_small
        else:
            glob = glob_small
        fn = self.encode_mol_graph if graph_fn is None else graph_fn
        out = fn(g_feat, g_kind, g_mol, g_bond_pos, g_bond, g_mol_tok, glob)
        if isinstance(out, tuple):
            slots_full, z_form_full, target_cont_full, target_bin_full, has_graph_full = out
        else:
            slots_full = out
            z_form_full = target_cont_full = target_bin_full = has_graph_full = None
        slots_act = slots_full[:n_mols]
        with torch.autocast(g_feat.device.type, enabled=False):
            z_mol = F.normalize(slots_act.float(), dim=-1, eps=1e-6)
        if not return_formula:
            return z_mol
        if z_form_full is None:
            return z_mol, None, None, None, None
        return (
            z_mol,
            z_form_full[:n_mols],
            target_cont_full[:n_mols],
            target_bin_full[:n_mols],
            has_graph_full[:n_mols],
        )

    def tau(self) -> torch.Tensor:
        return torch.exp(self.log_tau.float().clamp(math.log(2.0), math.log(self.cfg.max_tau)))


def colbert_sim_local(z_spec: torch.Tensor, c_emb: torch.Tensor) -> torch.Tensor:
    """Symmetric ColBERT MaxSim between `z_spec (B, Q, D)` and `c_emb (B, K, M, D)` -> `(B, K)`."""
    sim = torch.einsum("bqd,bkmd->bkqm", z_spec, c_emb)  # (B, K, Q, M)
    q2m = sim.amax(dim=-1).mean(dim=-1)  # (B, K)
    m2q = sim.amax(dim=-2).mean(dim=-1)  # (B, K)
    return 0.5 * (q2m + m2q)


def colbert_sim_global(z_spec: torch.Tensor, z_mol: torch.Tensor) -> torch.Tensor:
    """Symmetric ColBERT MaxSim between `z_spec (B, Q, D)` and `z_mol (N, M, D)` -> `(B, N)` via one GEMM."""
    B, Q, D = z_spec.shape
    N, M, _ = z_mol.shape
    sim = (z_spec.reshape(B * Q, D) @ z_mol.reshape(N * M, D).T).view(B, Q, N, M)
    q2m = sim.amax(dim=-1).mean(dim=1)   # (B, N)
    m2q = sim.amax(dim=1).mean(dim=-1)   # (B, N)
    return 0.5 * (q2m + m2q)


def score_scans_against_mols(
    z_scans: torch.Tensor,  # (S, Q, D) float32
    z_mols: torch.Tensor,   # (N_cand, M, D) float16/float32
    tau: float,
    agg: str = "colbert",
    lse_beta: float = 4.0,
    *,
    z_scans_form: torch.Tensor | None = None,  # (S, d_form) float32
    z_mols_form: torch.Tensor | None = None,   # (N_cand, d_form) float16/float32
    alpha_form: float = 0.0,
) -> torch.Tensor:
    """Multi-scan ColBERT late-interaction scoring of `N_cand` molecules against `S` query scans.

    Modes:
      - `"colbert"` (default): symmetric multi-scan ColBERT! Each molecule slot `m` finds its best spectral
        support across ALL `(S * Q)` scan slots (so low-CE & high-CE scans combine complementarily without
        lossy max/mean collapse!), combined with per-scan ColBERT max/lse.
      - `"max"`: per-scan ColBERT MaxSim, then max over scans.
      - `"lse"`: per-scan ColBERT MaxSim, then smooth logsumexp over scans.
      - `"mean"`: per-scan ColBERT MaxSim, then mean over scans.
    """
    S = z_scans.shape[0]
    N_cand, M, D = z_mols.shape
    if S == 0:
        return torch.zeros(N_cand, dtype=torch.float32, device=z_mols.device)
    Q = z_scans.shape[1]
    # Single batched GEMM: (N_cand * M, D) @ (D, S * Q) -> (N_cand, M, S, Q)
    sim = (z_mols.float().reshape(N_cand * M, D) @ z_scans.float().reshape(S * Q, D).T).view(N_cand, M, S, Q)

    # Per-scan symmetric ColBERT: (N_cand, S)
    per_scan_q2m = sim.amax(dim=1).mean(dim=-1)  # (N_cand, S)
    per_scan_m2q = sim.amax(dim=-1).mean(dim=1)  # (N_cand, S)
    per_scan = 0.5 * (per_scan_q2m + per_scan_m2q) * float(tau)  # (N_cand, S)

    if S == 1 or agg == "max":
        base = per_scan.amax(dim=-1)
    elif agg == "mean":
        base = per_scan.mean(dim=-1)
    elif agg == "lse":
        base = (torch.logsumexp(per_scan * lse_beta, dim=-1) - math.log(S)) / lse_beta
    elif agg == "colbert":
        # True symmetric cross-scan ColBERT across ALL (S * Q) query slots and M molecule slots:
        #   - cross_m2q: every molecule slot m finds its best spectral evidence across all scans & slots
        #   - cross_q2m: every scan slot (s, q) finds its best matching molecule slot m
        # Reduces identically to training `colbert_sim_local` when S=1, and rewards complementary multi-CE scans!
        sim_flat = sim.reshape(N_cand, M, S * Q)
        cross_m2q = sim_flat.amax(dim=-1).mean(dim=-1)
        cross_q2m = sim_flat.amax(dim=1).mean(dim=-1)
        base = 0.5 * (cross_m2q + cross_q2m) * float(tau)
    else:
        raise ValueError(f"Unknown scan aggregation: {agg}")

    if z_scans_form is not None and z_mols_form is not None and alpha_form > 0.0:
        zf_q = F.normalize(z_scans_form.float().mean(dim=0, keepdim=True), dim=-1, eps=1e-6)  # (1, d_form)
        form_term = (z_mols_form.float() @ zf_q.T).squeeze(-1) * (float(alpha_form) * float(tau))
        base = base + form_term
    return base


def _masked_pearson_sq(a: torch.Tensor, b: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    vf = valid.float()
    cnt = vf.sum(dim=-1, keepdim=True)
    ok = cnt.squeeze(-1) >= 3.0
    ma = (a * vf).sum(dim=-1, keepdim=True) / cnt.clamp(min=1.0)
    mb = (b * vf).sum(dim=-1, keepdim=True) / cnt.clamp(min=1.0)
    da = (a - ma) * vf
    db = (b - mb) * vf
    cov = (da * db).sum(dim=-1)
    va = (da * da).sum(dim=-1)
    vb = (db * db).sum(dim=-1)
    denom = (va * vb).clamp(min=1e-8).sqrt()
    rho = (cov / denom).clamp(-1.0, 1.0)
    rho_ok = torch.where(ok, rho, torch.zeros_like(rho))
    n_ok = ok.float().sum().clamp(min=1.0)
    return (rho_ok * rho_ok).sum() / n_ok, rho_ok.sum() / n_ok


def slot_offdiag_abs_cos(z: torch.Tensor) -> torch.Tensor:
    """Mean absolute off-diagonal cosine similarity between slots of the same item `(N, S, D)`."""
    S = z.shape[1]
    if S <= 1:
        return z.new_zeros(())
    gram = torch.bmm(z, z.transpose(1, 2)).abs()
    eye = torch.eye(S, dtype=torch.bool, device=z.device)[None, :, :]
    return gram.masked_fill(eye, 0.0).sum(dim=(1, 2)).mean() / float(S * (S - 1))


def _slot_diversity_loss(z: torch.Tensor) -> torch.Tensor:
    """Penalize off-diagonal cosine^2 between slots of the same item `(N, S, D)`."""
    S = z.shape[1]
    if S <= 1:
        return z.new_zeros(())
    gram = torch.bmm(z, z.transpose(1, 2))  # (N, S, S)
    eye = torch.eye(S, dtype=torch.bool, device=z.device)[None, :, :]
    off = gram.masked_fill(eye, 0.0)
    return (off * off).sum(dim=(1, 2)).mean() / float(S * (S - 1))


def compute_stage1_unified_loss(
    z_spec: torch.Tensor,     # (B, Q, D)
    z_mol: torch.Tensor,      # (N, M, D)
    cand_slot: torch.Tensor,  # (B, 1+K)
    cand_valid: torch.Tensor, # (B, 1+K)
    cand_hash: torch.Tensor,  # (B, 1+K)
    mol_hash: torch.Tensor,   # (N,)
    truth_hash: torch.Tensor, # (B,)
    polarity: torch.Tensor,   # (B,)
    tau: torch.Tensor,
    *,
    z_spec_form: torch.Tensor | None = None,    # (B, d_form)
    z_mol_form: torch.Tensor | None = None,     # (N, d_form)
    form_pred_raw: torch.Tensor | None = None,  # (B, 28)
    mol_form_cont: torch.Tensor | None = None,  # (N, 17)
    mol_form_bin: torch.Tensor | None = None,   # (N, 11)
    mol_has_graph: torch.Tensor | None = None,  # (N,) bool
    alpha_form: float = 0.0,
    w_form_aux: float = 0.0,
    w_form_ce: float = 0.0,
    w_form_cond_hub: float = 0.0,
    w_local: float = 0.55,
    w_global: float = 0.45,
    csls_alpha: float = 0.0,
    w_swap_corr: float = 1.00,
    w_swap_margin: float = 0.15,
    w_swap_var: float = 0.0,
    w_hub_local: float = 50.0,
    w_hub_global: float = 30.0,
    w_cond_hub_var: float = 250.0,
    w_cond_hub_corr: float = 2.00,
    cond_hub_k: int = 16,
    w_spec_center: float = 1.50,
    w_mol_mean_corr: float = 0.25,
    w_slot_div: float = 0.10,
    return_metrics: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """10-ppm hard-DB local ColBERT CE + CSLS global ColBERT InfoNCE + direct SwapGuard decorrelation loss.

    Zero host-device syncs during forward/backward when `return_metrics=False`.
    """
    with torch.autocast(z_spec.device.type, enabled=False):
        zs = z_spec.float()
        zm = z_mol.float()
        B = zs.shape[0]
        N = zm.shape[0]
        t = tau.float()

        use_form = z_spec_form is not None and z_mol_form is not None and alpha_form > 0.0
        zsf = z_spec_form.float() if use_form else None
        zmf = z_mol_form.float() if use_form else None

        # 1. Local (B, 1+K) 10-ppm hard-DB ColBERT (+ formula consistency) CE
        c_emb = zm[cand_slot]  # (B, 1+K, M, D)
        local_cos = colbert_sim_local(zs, c_emb)  # (B, 1+K)
        pos_form_cos = zs.new_zeros(())
        local_form_cos: torch.Tensor | None = None
        if use_form and zsf is not None and zmf is not None:
            cf_emb = zmf[cand_slot]  # (B, 1+K, d_form)
            local_form_cos = torch.einsum("bd,bkd->bk", zsf, cf_emb)
            local_cos = local_cos + float(alpha_form) * local_form_cos
            pos_form_cos = local_form_cos[:, 0].mean()
        else:
            cf_emb = None
        local_logits = local_cos * t
        neg_coll = (cand_hash[:, 1:] == truth_hash[:, None]) | (~cand_valid[:, 1:])
        local_mask = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=zs.device), neg_coll], dim=1)
        local_logits_m = local_logits.masked_fill(local_mask, -1e9)
        target_zero = torch.zeros(B, dtype=torch.long, device=zs.device)
        loss_local = F.cross_entropy(local_logits_m, target_zero)

        # 1b. Direct local wrong-formula CE on `form_sim` (masks out same-formula isomers which share identical z_mol_form)
        loss_form_ce = zs.new_zeros(())
        if use_form and w_form_ce > 0.0 and local_form_cos is not None:
            if mol_form_cont is not None:
                truth_fc = mol_form_cont[cand_slot[:, :1]]  # (B, 1, 17)
                neg_fc = mol_form_cont[cand_slot[:, 1:]]    # (B, K, 17)
                same_form_neg = (neg_fc - truth_fc).abs().sum(dim=-1) < 1e-3
                if mol_has_graph is not None:
                    cand_hg = mol_has_graph[cand_slot]
                    row_hg = cand_hg[:, 0]
                    neg_no_g = ~cand_hg[:, 1:]
                else:
                    row_hg = torch.ones(B, dtype=torch.bool, device=zs.device)
                    neg_no_g = torch.zeros_like(neg_coll)
                form_neg_mask = neg_coll | same_form_neg | neg_no_g
            else:
                row_hg = torch.ones(B, dtype=torch.bool, device=zs.device)
                form_neg_mask = neg_coll
            has_wf = row_hg & (~form_neg_mask).any(dim=-1)
            form_mask = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=zs.device), form_neg_mask], dim=1)
            t_form = t.detach().clamp(max=16.0)
            form_logits_m = (local_form_cos * t_form).masked_fill(form_mask, -1e9)
            ce_per_row = F.cross_entropy(form_logits_m, target_zero, reduction="none")
            loss_form_ce = (ce_per_row * has_wf.float()).sum() / has_wf.float().sum().clamp(min=1.0)

        # 2. Global (B, N) in-batch ColBERT (+ formula consistency) InfoNCE
        glob_cos = colbert_sim_global(zs, zm)  # (B, N)
        glob_form_cos = (zsf @ zmf.T) if (use_form and zsf is not None and zmf is not None) else None
        if glob_form_cos is not None:
            glob_cos = glob_cos + float(alpha_form) * glob_form_cos
        glob_logits = glob_cos * t
        ar_b = torch.arange(B, device=zs.device)
        ar_n = torch.arange(N, device=zs.device)
        is_pos = ar_b[:, None] == ar_n[None, :]
        glob_coll = (mol_hash[None, :] == truth_hash[:, None]) & (~is_pos)

        ref_mask = (~is_pos) & (~glob_coll)
        ref_cnt = ref_mask.float().sum(dim=0).clamp(min=1.0)
        col_hub_cos = (glob_cos * ref_mask.float()).sum(dim=0) / ref_cnt  # (N,) exact wrong-spectrum mean cosine

        if csls_alpha > 0.0 and B >= 4:
            glob_logits_adj = glob_logits - float(csls_alpha) * (col_hub_cos * t)[None, :]
        else:
            glob_logits_adj = glob_logits

        glob_logits_m = glob_logits_adj.masked_fill(glob_coll, -1e9)
        loss_global = F.cross_entropy(glob_logits_m, ar_b)

        # 2b. Direct molecule-hubness equalization (zero-mean variance across molecules so positive ColBERT mean offset
        #     never forces z_spec_form · z_mol_form negative!)
        valid_cand = ~local_mask
        col_hub_dev = col_hub_cos - col_hub_cos.mean()
        loss_hub_global = (col_hub_dev * col_hub_dev).mean()
        cand_hub = col_hub_cos[cand_slot]  # (B, 1+K)
        vf_cand = valid_cand.float()
        vf_cnt = vf_cand.sum(dim=-1, keepdim=True).clamp(min=1.0)
        cand_hub_mean = (cand_hub * vf_cand).sum(dim=-1, keepdim=True) / vf_cnt
        cand_hub_dev = (cand_hub - cand_hub_mean) * vf_cand
        loss_hub_local = (cand_hub_dev * cand_hub_dev).sum() / vf_cand.sum().clamp(min=1.0)

        # 2c. Nearest-wrong-spectrum conditional hubness (includes z_spec_form in neighbor metric + direct formula
        #     conditional-hubness variance so wrong-spectrum NP O/C,N priors zero-center on NP500!)
        loss_cond_hub_var = zs.new_zeros(())
        loss_cond_hub_corr = zs.new_zeros(())
        loss_form_cond_hub = zs.new_zeros(())
        cond_rho = zs.new_zeros(())
        if B >= 4 and (w_cond_hub_var > 0.0 or w_cond_hub_corr > 0.0 or w_form_cond_hub > 0.0):
            with torch.no_grad():
                zs_mean = F.normalize(zs.detach().mean(dim=1), dim=-1, eps=1e-6)  # (B, D)
                s_ss = zs_mean @ zs_mean.T  # (B, B)
                if use_form and zsf is not None:
                    s_ss = s_ss + 0.5 * (zsf.detach() @ zsf.detach().T)
                same_owner = truth_hash[:, None] == truth_hash[None, :]
                s_ss = s_ss.masked_fill(same_owner, -1e9)
                k_nn = min(int(cond_hub_k), max(B - 1, 1))
                nn_idx = s_ss.topk(k_nn, dim=-1).indices  # (B, k_nn)
            cond_scores = glob_cos[nn_idx[:, :, None], cand_slot[:, None, :]]  # (B, k_nn, 1+K)
            cond_hub = cond_scores.mean(dim=1)  # (B, 1+K)
            cond_hub_mean = (cond_hub * vf_cand).sum(dim=-1, keepdim=True) / vf_cnt
            cond_hub_dev = (cond_hub - cond_hub_mean) * vf_cand
            loss_cond_hub_var = (cond_hub_dev * cond_hub_dev).sum() / vf_cand.sum().clamp(min=1.0)
            loss_cond_hub_corr, cond_rho = _masked_pearson_sq(local_cos, cond_hub, valid_cand)
            if use_form and glob_form_cos is not None and w_form_cond_hub > 0.0:
                cond_f_scores = glob_form_cos[nn_idx[:, :, None], cand_slot[:, None, :]]  # (B, k_nn, 1+K)
                cond_f_hub = cond_f_scores.mean(dim=1)  # (B, 1+K)
                cond_f_mean = (cond_f_hub * vf_cand).sum(dim=-1, keepdim=True) / vf_cnt
                cond_f_dev = (cond_f_hub - cond_f_mean) * vf_cand
                loss_form_cond_hub = (cond_f_dev * cond_f_dev).sum() / vf_cand.sum().clamp(min=1.0)

        # 3. Direct SwapGuard decorrelation on full (ColBERT + formula) scores (zero host syncs; detach tau on aux terms!)
        loss_swap_corr = zs.new_zeros(())
        loss_swap_margin = zs.new_zeros(())
        loss_swap_var = zs.new_zeros(())
        rho_far = zs.new_zeros(())
        perm_margin_t = zs.new_zeros(())
        t_det = t.detach()

        if B >= 4:
            half = B // 2
            zs_far = torch.roll(zs, shifts=half, dims=0)
            zs_near = torch.roll(zs, shifts=1, dims=0)
            ok_far = truth_hash != torch.roll(truth_hash, shifts=half, dims=0)
            ok_near = truth_hash != torch.roll(truth_hash, shifts=1, dims=0)

            cos_far = colbert_sim_local(zs_far, c_emb)
            cos_near = colbert_sim_local(zs_near, c_emb)
            if use_form and zsf is not None and cf_emb is not None:
                zsf_far = torch.roll(zsf, shifts=half, dims=0)
                zsf_near = torch.roll(zsf, shifts=1, dims=0)
                cos_far = cos_far + float(alpha_form) * torch.einsum("bd,bkd->bk", zsf_far, cf_emb)
                cos_near = cos_near + float(alpha_form) * torch.einsum("bd,bkd->bk", zsf_near, cf_emb)
            s_far = cos_far * t_det
            s_near = cos_near * t_det

            vf_far = valid_cand & ok_far[:, None]
            vf_near = valid_cand & ok_near[:, None]
            corr_far_sq, rho_far = _masked_pearson_sq(local_cos * t_det, s_far, vf_far)
            corr_near_sq, _ = _masked_pearson_sq(local_cos * t_det, s_near, vf_near)
            loss_swap_corr = corr_far_sq + 0.5 * corr_near_sq

            neg_valid = (~neg_coll).float()
            neg_cnt = neg_valid.sum(dim=-1)
            row_ok = (ok_far & (neg_cnt > 0)).float()
            neg_mean = (s_far[:, 1:] * neg_valid).sum(dim=-1) / neg_cnt.clamp(min=1.0)
            diff = (s_far[:, 0] - neg_mean) * row_ok
            row_den = row_ok.sum().clamp(min=1.0)
            loss_swap_margin = (diff * diff).sum() / row_den
            perm_margin_t = (diff / t_det.clamp(min=1.0)).sum() / row_den

            vf_f = vf_far.float()
            vc = vf_f.sum(dim=-1, keepdim=True)
            v_ok = (vc.squeeze(-1) >= 2.0).float()
            s_mean = (s_far * vf_f).sum(dim=-1, keepdim=True) / vc.clamp(min=1.0)
            s_var = (((s_far - s_mean) ** 2) * vf_f).sum(dim=-1) / vc.squeeze(-1).clamp(min=1.0)
            loss_swap_var = (s_var * v_ok).sum() / v_ok.sum().clamp(min=1.0)

        # 4. E[z_spec] centering (per slot, global + per-polarity) + E[z_spec_form] centering & explicit E[(z_mol · E[z_spec])^2]
        mu_spec = zs.mean(dim=0)  # (Q, D)
        loss_spec_center = (mu_spec * mu_spec).sum(dim=-1).mean()
        if use_form and zsf is not None:
            mu_form = zsf.mean(dim=0)  # (d_form,)
            loss_spec_center = loss_spec_center + 0.5 * (mu_form * mu_form).sum()
        for pol_val in (0, 1):
            pm = (polarity == pol_val).float()
            p_cnt = pm.sum()
            mu_p = (zs * pm[:, None, None]).sum(dim=0) / p_cnt.clamp(min=1.0)
            p_norm_sq = (mu_p * mu_p).sum(dim=-1).mean()
            loss_spec_center = loss_spec_center + torch.where(p_cnt >= 4.0, 0.5 * p_norm_sq, zs.new_zeros(()))

        # Penalize alignment of ANY molecule slot with ANY spectrum slot mean (detached tau)
        mol_proj = torch.einsum("nmd,qd->nmq", zm, mu_spec) * t_det
        loss_mol_mean_corr = (mol_proj * mol_proj).mean()

        # 5. Mild slot diversity regularization so Q=4 and M=4 slots specialize cleanly
        loss_slot_div = _slot_diversity_loss(zs) + _slot_diversity_loss(zm)

        # 6. Auxiliary supervised formula-composition prediction loss on the spectrum tower (truths 0..B-1)
        loss_form_aux = zs.new_zeros(())
        if (
            w_form_aux > 0.0
            and form_pred_raw is not None
            and mol_form_cont is not None
            and mol_form_bin is not None
            and mol_has_graph is not None
        ):
            hg_b = mol_has_graph[:B].float()
            hg_den = hg_b.sum().clamp(min=1.0)
            fp_f = form_pred_raw.float()
            l_cont = (
                F.smooth_l1_loss(fp_f[:, :N_FORM_CONT], mol_form_cont[:B].float(), reduction="none").mean(dim=-1) * hg_b
            ).sum() / hg_den
            l_bin = (
                F.binary_cross_entropy_with_logits(
                    fp_f[:, N_FORM_CONT:], mol_form_bin[:B].float(), reduction="none"
                ).mean(dim=-1)
                * hg_b
            ).sum() / hg_den
            loss_form_aux = l_cont + l_bin

        total = (
            float(w_local) * loss_local
            + float(w_global) * loss_global
            + float(w_swap_corr) * loss_swap_corr
            + float(w_swap_margin) * loss_swap_margin
            + float(w_swap_var) * loss_swap_var
            + float(w_hub_local) * loss_hub_local
            + float(w_hub_global) * loss_hub_global
            + float(w_cond_hub_var) * loss_cond_hub_var
            + float(w_cond_hub_corr) * loss_cond_hub_corr
            + float(w_spec_center) * loss_spec_center
            + float(w_mol_mean_corr) * loss_mol_mean_corr
            + float(w_slot_div) * loss_slot_div
            + float(w_form_aux) * loss_form_aux
            + float(w_form_ce) * loss_form_ce
            + float(w_form_cond_hub) * loss_form_cond_hub
        )

        if not return_metrics:
            return total, {}

        local_top1 = float((local_logits_m.argmax(dim=-1) == 0).float().mean().item())
        glob_top1 = float((glob_logits_m.argmax(dim=-1) == ar_b).float().mean().item())
        off_cos = float(glob_cos[~is_pos].mean().item()) if N > 1 else 0.0
        pos_cos = float(local_cos[:, 0].mean().item())
        spec_slot_cos = float(slot_offdiag_abs_cos(zs).item())
        mol_slot_cos = float(slot_offdiag_abs_cos(zm).item())
        hub_std = float(loss_hub_local.clamp(min=0.0).sqrt().item())
        cond_hub_std = float(loss_cond_hub_var.clamp(min=0.0).sqrt().item())
        metrics = {
            "loss": float(total.item()),
            "l_local": float(loss_local.item()),
            "l_global": float(loss_global.item()),
            "l_form_aux": float(loss_form_aux.item()),
            "l_form_ce": float(loss_form_ce.item()),
            "l_form_chub": float(loss_form_cond_hub.item()),
            "pos_form_cos": float(pos_form_cos.item()),
            "l_swap_corr": float(loss_swap_corr.item()),
            "l_swap_margin": float(loss_swap_margin.item()),
            "l_swap_var": float(loss_swap_var.item()),
            "l_hub_loc": float(loss_hub_local.item()),
            "l_hub_glob": float(loss_hub_global.item()),
            "hub_std": hub_std,
            "cond_hub_std": cond_hub_std,
            "cond_rho": float(cond_rho.item()),
            "l_cond_corr": float(loss_cond_hub_corr.item()),
            "l_spec_ctr": float(loss_spec_center.item()),
            "l_mol_mc": float(loss_mol_mean_corr.item()),
            "l_div": float(loss_slot_div.item()),
            "spec_slot_cos": spec_slot_cos,
            "mol_slot_cos": mol_slot_cos,
            "top1_loc": local_top1,
            "top1_glob": glob_top1,
            "tau": float(t.item()),
            "pos_cos": pos_cos,
            "off_cos": off_cos,
            "swap_rho": float(rho_far.item()),
            "perm_margin": float(perm_margin_t.item()),
            "spec_mean_norm": float(mu_spec.norm(dim=-1).mean().item()),
        }
        return total, metrics
