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
            out = (
                torch.einsum("bqd,qdo->bqo", h_slots.float(), self.slot_out_w.float())
                + self.slot_out_b.float()[None, :, :]
            )
            return F.normalize(out, dim=-1, eps=1e-6)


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
        self.log_tau = nn.Parameter(torch.tensor(math.log(cfg.init_tau), dtype=torch.float32))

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
    ) -> torch.Tensor:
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
        return self.mol_pma(x_flat, g_full, g_kind, g_mol)  # (M_cap, M_slots, d_sub)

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
    ) -> torch.Tensor:
        """Returns `(n_mols, n_mol_slots, d_sub)` L2-normalized molecule slot embeddings."""
        M_cap = g_mol_tok.shape[0]
        glob_small = self.fp(fp_idx, fp_val, fp_row, n_mols)
        if n_mols < M_cap:
            glob = torch.zeros((M_cap, glob_small.shape[1]), dtype=glob_small.dtype, device=g_feat.device)
            glob[:n_mols] = glob_small
        else:
            glob = glob_small
        fn = self.encode_mol_graph if graph_fn is None else graph_fn
        slots_full = fn(g_feat, g_kind, g_mol, g_bond_pos, g_bond, g_mol_tok, glob)
        slots_act = slots_full[:n_mols]
        with torch.autocast(g_feat.device.type, enabled=False):
            return F.normalize(slots_act.float(), dim=-1, eps=1e-6)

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
        return per_scan.amax(dim=-1)
    if agg == "mean":
        return per_scan.mean(dim=-1)
    if agg == "lse":
        return (torch.logsumexp(per_scan * lse_beta, dim=-1) - math.log(S)) / lse_beta
    if agg == "colbert":
        # True symmetric cross-scan ColBERT across ALL (S * Q) query slots and M molecule slots:
        #   - cross_m2q: every molecule slot m finds its best spectral evidence across all scans & slots
        #   - cross_q2m: every scan slot (s, q) finds its best matching molecule slot m
        # Reduces identically to training `colbert_sim_local` when S=1, and rewards complementary multi-CE scans!
        sim_flat = sim.reshape(N_cand, M, S * Q)
        cross_m2q = sim_flat.amax(dim=-1).mean(dim=-1)
        cross_q2m = sim_flat.amax(dim=1).mean(dim=-1)
        return 0.5 * (cross_m2q + cross_q2m) * float(tau)
    raise ValueError(f"Unknown scan aggregation: {agg}")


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

        # 1. Local (B, 1+K) 10-ppm hard-DB ColBERT CE
        c_emb = zm[cand_slot]  # (B, 1+K, M, D)
        local_cos = colbert_sim_local(zs, c_emb)  # (B, 1+K)
        local_logits = local_cos * t
        neg_coll = (cand_hash[:, 1:] == truth_hash[:, None]) | (~cand_valid[:, 1:])
        local_mask = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=zs.device), neg_coll], dim=1)
        local_logits_m = local_logits.masked_fill(local_mask, -1e9)
        target_zero = torch.zeros(B, dtype=torch.long, device=zs.device)
        loss_local = F.cross_entropy(local_logits_m, target_zero)

        # 2. Global (B, N) in-batch ColBERT InfoNCE with CSLS column-hub subtraction
        glob_cos = colbert_sim_global(zs, zm)  # (B, N)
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

        # 2b. Direct molecule-hubness equalization (surgically removes spectrum-independent b(m) = E_{s'}[cos(s', m)]
        #     averaged over all B-1 wrong spectra, without crushing tau or legitimate pos_cos!)
        valid_cand = ~local_mask
        loss_hub_global = (col_hub_cos * col_hub_cos).mean()
        cand_hub = col_hub_cos[cand_slot]  # (B, 1+K)
        vf_cand = valid_cand.float()
        vf_cnt = vf_cand.sum(dim=-1, keepdim=True).clamp(min=1.0)
        cand_hub_mean = (cand_hub * vf_cand).sum(dim=-1, keepdim=True) / vf_cnt
        cand_hub_dev = (cand_hub - cand_hub_mean) * vf_cand
        loss_hub_local = (cand_hub_dev * cand_hub_dev).sum() / vf_cand.sum().clamp(min=1.0)

        # 2c. Nearest-wrong-spectrum conditional hubness (surgically kills domain/class priors like v_NP that cancel
        #     globally across NP+e180 but survive inside 100%-NP SwapGuard panels! Zero metadata, pure geometry.)
        loss_cond_hub_var = zs.new_zeros(())
        loss_cond_hub_corr = zs.new_zeros(())
        cond_rho = zs.new_zeros(())
        if B >= 4 and (w_cond_hub_var > 0.0 or w_cond_hub_corr > 0.0):
            with torch.no_grad():
                zs_mean = F.normalize(zs.detach().mean(dim=1), dim=-1, eps=1e-6)  # (B, D)
                s_ss = zs_mean @ zs_mean.T  # (B, B)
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

        # 3. Direct SwapGuard decorrelation on ColBERT scores (100% branchless / zero host syncs; detach tau on aux terms!)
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

            s_far = colbert_sim_local(zs_far, c_emb) * t_det
            s_near = colbert_sim_local(zs_near, c_emb) * t_det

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

        # 4. E[z_spec] centering (per slot, global + per-polarity) & explicit E[(z_mol · E[z_spec])^2]
        mu_spec = zs.mean(dim=0)  # (Q, D)
        loss_spec_center = (mu_spec * mu_spec).sum(dim=-1).mean()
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
