"""IonizeBayes sub-head directly on shared Graphormer A_states + 54 zero-RDKit physchem descriptors.

Strict invariants:
  - ZERO raw BPI anywhere (only scale-invariant within-bag ratios & presence indicators).
  - ZERO RDKit in hot paths (reads packed graph arrays via `casmi.ionize.features`).
  - Returns exact 0.0 on bags with no active ionization observation channels.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.ionize.model import (
    N_CONT,
    N_PRESENCE,
    PARAM_DIM,
    MultiSiteGraphPool,
    SwiGLUBlock,
    eval_ce_curve_torch,
    eval_step_curve_torch,
    student_t_log_prob,
)
from casmi.ionize.score import BagObservation

# Scale-invariant bag-level ionization summary fed (via zero-init Linear) to MultiScanBagEncoder:
#   0: has_pol_ratio, 1: pol_ratio_clipped, 2: has_add_ratio, 3: add_ratio_mean,
#   4: has_ce_decay, 5: ce_decay_slope, 6: has_step_decay, 7: step_decay_val,
#   8: has_prec_logit, 9: prec_logit_mean, 10: has_pos, 11: has_neg,
#   12: has_na, 13: has_nh4, 14: has_form, 15: has_cl
N_BAG_ION_FEATURES = 16


class IonizeSubHead(nn.Module):
    """Coupled-latent IonizeBayes head reading shared Graphormer `A_states` + 54-dim `physchem`.

    Produces the exact 33-float `theta_ion(M)` parameterization of `casmi.ionize.model.IonizeBayesNet`:
      [0:5]   alpha_a        (log BPI ratios relative to [M+H]+: [M-H]-, Na+, NH4+, Form-, Cl-)
      [5:11]  ce_bpi         (pos c1, c2, dstep; neg c1, c2, dstep)
      [11:17] prec_logit     (pos p0, p1, p2; neg p0, p1, p2)
      [17:21] prec_bpi       (pos b0, b1; neg b0, b1)
      [21:27] presence       (6 adduct/mode presence logits)
      [27:33] dlogsig        (6 heteroscedastic log-scale offsets)
    """

    def __init__(
        self,
        d_mol: int = 256,
        n_physchem: int = 54,
        d_phys: int = 128,
        d_trunk: int = 256,
        n_attn_heads: int = 4,
        hetero_clamp: float = 1.5,
        coupled_latent: bool = True,
        dropout: float = 0.10,
        n_train_libs: int = 10,
    ):
        super().__init__()
        self.d_mol = d_mol
        self.hetero_clamp = float(hetero_clamp)
        self.coupled_latent = bool(coupled_latent)

        self.pool = MultiSiteGraphPool(d_mol, n_attn_heads)
        self.phys_in = nn.Sequential(
            nn.Linear(n_physchem, d_phys),
            nn.LayerNorm(d_phys),
            nn.SiLU(),
            SwiGLUBlock(d_phys, mult=2, dropout=dropout),
        )
        in_fuse = d_mol + d_phys
        self.trunk_in = nn.Sequential(nn.LayerNorm(in_fuse), nn.Linear(in_fuse, d_trunk))
        self.trunk_blocks = nn.Sequential(
            SwiGLUBlock(d_trunk, mult=2, dropout=dropout),
            SwiGLUBlock(d_trunk, mult=2, dropout=dropout),
        )
        self.trunk_norm = nn.LayerNorm(d_trunk)

        if self.coupled_latent:
            self.head_phi = nn.Linear(d_trunk, 6)
            self.pres_scale = nn.Parameter(torch.ones(6, dtype=torch.float32))
            self.pres_bias = nn.Parameter(torch.zeros(6, dtype=torch.float32))
            self.head_alpha = nn.Linear(d_trunk, 5)
            self.head_presence = nn.Linear(d_trunk, N_PRESENCE)
            nn.init.zeros_(self.head_alpha.weight)
            nn.init.zeros_(self.head_alpha.bias)
            nn.init.zeros_(self.head_presence.weight)
            nn.init.zeros_(self.head_presence.bias)
        else:
            self.head_phi = None
            self.pres_scale = None
            self.pres_bias = None
            self.head_alpha = nn.Linear(d_trunk, 5)
            self.head_presence = nn.Linear(d_trunk, N_PRESENCE)

        self.head_ce_bpi = nn.Linear(d_trunk, 6)
        self.head_prec_logit = nn.Linear(d_trunk, 6)
        self.head_prec_bpi = nn.Linear(d_trunk, 4)
        self.head_dlogsig = nn.Linear(d_trunk, N_CONT)
        nn.init.zeros_(self.head_dlogsig.weight)
        nn.init.zeros_(self.head_dlogsig.bias)

        init_sig = torch.tensor([2.0, 2.0, 0.7, 0.6, 2.0, 1.5], dtype=torch.float32)
        self.log_sigma_base = nn.Parameter(torch.log(init_sig))
        self.raw_nu = nn.Parameter(torch.full((N_CONT,), 3.0, dtype=torch.float32))

        # Training-only library offsets (row 0 = enveda-180 always pinned to 0)
        self.lib_alpha_off = nn.Parameter(torch.zeros((n_train_libs, 6), dtype=torch.float32))
        self.lib_prec_off = nn.Parameter(torch.zeros((n_train_libs, 2), dtype=torch.float32))
        self.lib_pres_off = nn.Parameter(torch.zeros((n_train_libs, N_PRESENCE), dtype=torch.float32))
        self._last_res_reg: torch.Tensor | None = None

    def get_lib_alpha_off(self) -> torch.Tensor:
        off = self.lib_alpha_off.clone()
        off[0, :] = 0.0
        off[:, 0] = 0.0
        return off

    def get_lib_prec_off(self) -> torch.Tensor:
        off = self.lib_prec_off.clone()
        off[0, :] = 0.0
        return off

    def get_lib_pres_off(self) -> torch.Tensor:
        off = self.lib_pres_off.clone()
        off[0, :] = 0.0
        return off

    def get_nu(self) -> torch.Tensor:
        return 3.0 + F.softplus(self.raw_nu)

    def _head_from_pooled(self, g_emb: torch.Tensor, physchem: torch.Tensor) -> torch.Tensor:
        p_emb = self.phys_in(physchem.to(g_emb.dtype))
        z = self.trunk_in(torch.cat([g_emb, p_emb], dim=-1))
        z = self.trunk_norm(self.trunk_blocks(z))

        with torch.autocast(z.device.type, enabled=False):
            zf = z.float()
            if self.coupled_latent and self.head_phi is not None:
                phi = self.head_phi(zf)
                res_a = self.head_alpha(zf)
                res_p = self.head_presence(zf)
                alpha = (phi[:, 1:] - phi[:, :1]) + 0.5 * res_a
                assert self.pres_scale is not None and self.pres_bias is not None
                pres = F.softplus(self.pres_scale) * phi + self.pres_bias + 0.5 * res_p
                self._last_res_reg = 0.05 * ((res_a * res_a).mean() + (res_p * res_p).mean())
            else:
                alpha = self.head_alpha(zf)
                pres = self.head_presence(zf)
                self._last_res_reg = None
            ce_bpi = self.head_ce_bpi(zf)
            prec_logit = self.head_prec_logit(zf)
            prec_bpi = self.head_prec_bpi(zf)
            dlogsig = self.hetero_clamp * torch.tanh(self.head_dlogsig(zf))
            theta = torch.cat([alpha, ce_bpi, prec_logit, prec_bpi, pres, dlogsig], dim=-1)
        assert theta.shape[-1] == PARAM_DIM
        return theta

    def forward_dense(
        self,
        atom_states: torch.Tensor,  # (n_mols, A_max, d_mol)
        atom_valid: torch.Tensor,  # (n_mols, A_max) bool
        physchem: torch.Tensor,  # (n_mols, 54) float32
    ) -> torch.Tensor:
        """Zero-sync dense equivalent of `forward(atom_states[atom_valid], flat_m, physchem)`."""
        dtype = atom_states.dtype
        v_f = atom_valid.float()  # (N, A)
        cnt = v_f.sum(dim=1, keepdim=True)  # (N, 1)
        cnt_safe = cnt.clamp(min=1.0)
        has_any = cnt > 0.5

        h_f = atom_states.float() * v_f[..., None]
        h_sum = h_f.sum(dim=1)  # (N, d)
        h_mean = h_sum / cnt_safe
        h_lsum = h_sum / torch.sqrt(cnt_safe)

        h_max = h_f.masked_fill(~atom_valid[..., None], -1e4).amax(dim=1)
        h_max = torch.where(has_any, h_max, torch.zeros_like(h_max))

        logits = self.pool.attn_logits(atom_states).float()  # (N, A, H)
        vals = self.pool.attn_vals(atom_states).float()  # (N, A, d)
        l_masked = logits.masked_fill(~atom_valid[..., None], -1e4)
        l_max = l_masked.amax(dim=1, keepdim=True)  # (N, 1, H)
        exp_l = torch.where(
            atom_valid[..., None],
            torch.exp((logits - l_max).clamp(-20.0, 0.0)),
            torch.zeros_like(logits),
        )
        denom = exp_l.sum(dim=1, keepdim=True).clamp(min=1e-6)
        w = exp_l / denom  # (N, A, H)
        # (N, H, d) -> (N, H*d) matching [hk for k in range(H)]
        head_outs = torch.einsum("nah,nad->nhd", w, vals).reshape(atom_states.shape[0], -1)

        cat = torch.cat([h_mean, h_max, h_lsum, head_outs], dim=-1).to(dtype)
        g_emb = self.pool.proj(cat)
        return self._head_from_pooled(g_emb, physchem)

    def forward(
        self,
        atom_h: torch.Tensor,  # (N_atoms, d_mol) flat heavy atoms
        atom_mol: torch.Tensor,  # (N_atoms,) int64 molecule id in [0, n_mols)
        physchem: torch.Tensor,  # (n_mols, 54) float32
    ) -> torch.Tensor:
        """Return `(n_mols, 33)` physical ionization parameter tensor in fp32."""
        n_mols = physchem.shape[0]
        g_emb = self.pool(atom_h, atom_mol, n_mols)
        return self._head_from_pooled(g_emb, physchem)


def extract_bag_ion_features(obs: BagObservation) -> np.ndarray:
    """Convert a scale-invariant `BagObservation` into a 16-float summary (ZERO raw BPI)."""
    feat = np.zeros(N_BAG_ION_FEATURES, dtype=np.float32)
    if obs.pol_ratios:
        vals = [float(r.y) for r in obs.pol_ratios]
        feat[0] = 1.0
        feat[1] = float(np.clip(np.mean(vals) / 5.0, -2.0, 2.0))
    if obs.adduct_ratios:
        vals = [float(r.y) for r in obs.adduct_ratios]
        feat[2] = 1.0
        feat[3] = float(np.clip(np.mean(vals) / 5.0, -2.0, 2.0))
    if obs.ce_decays:
        slopes = []
        for r in obs.ce_decays:
            dce = max(abs(float(r.ce_high) - float(r.ce_low)), 5.0)
            slopes.append(float(r.y) / (dce / 20.0))
        feat[4] = 1.0
        feat[5] = float(np.clip(np.mean(slopes) / 3.0, -2.0, 2.0))
    if obs.step_decays:
        feat[6] = 1.0
        feat[7] = float(np.clip(np.mean([float(r.y) for r in obs.step_decays]) / 3.0, -2.0, 2.0))
    if obs.prec_logits:
        feat[8] = 1.0
        feat[9] = float(np.clip(np.mean([float(r.y) for r in obs.prec_logits]) / 5.0, -2.0, 2.0))
    if obs.presence is not None and len(obs.presence) >= 6:
        for i in range(6):
            feat[10 + i] = float(obs.presence[i] > 0)
    return feat


def score_ionize_bag_torch(
    theta: torch.Tensor,  # (B_q, C, 33) float32
    log_sigma_base: torch.Tensor,  # (6,) float32
    nu: torch.Tensor,  # (6,) float32
    *,
    # Optional per-bag compact observation channels (zero-padded when absent)
    pol_y: torch.Tensor | None = None,  # (B_q,) float32
    pol_valid: torch.Tensor | None = None,  # (B_q,) bool
    pol_ce_pos: torch.Tensor | None = None,  # (B_q,) float32
    pol_ce_neg: torch.Tensor | None = None,  # (B_q,) float32
    pol_step_pos: torch.Tensor | None = None,  # (B_q,) bool
    pol_step_neg: torch.Tensor | None = None,  # (B_q,) bool
    prec_y: torch.Tensor | None = None,  # (B_q, M_prec) float32
    prec_ce: torch.Tensor | None = None,  # (B_q, M_prec) float32
    prec_mode: torch.Tensor | None = None,  # (B_q, M_prec) int64 (0=pos, 1=neg)
    prec_valid: torch.Tensor | None = None,  # (B_q, M_prec) bool
    pres_obs: torch.Tensor | None = None,  # (B_q, 6) float32 (0/1)
    pres_valid: torch.Tensor | None = None,  # (B_q,) bool
    ce_y: torch.Tensor | None = None,  # (B_q,) float32
    ce_lo: torch.Tensor | None = None,  # (B_q,) float32
    ce_hi: torch.Tensor | None = None,  # (B_q,) float32
    ce_mode: torch.Tensor | None = None,  # (B_q,) int64
    ce_valid: torch.Tensor | None = None,  # (B_q,) bool
    w_pol: float = 1.0,
    w_ce: float = 0.5,
    w_prec: float = 0.5,
    w_pres: float = 0.5,
    ll_cap: float = 6.0,
) -> torch.Tensor:
    """Differentiable within-bag Student-t / Bernoulli ionization LL `(B_q, C)`.

    Returns exact `0.0` on any bag where no observation channel is active.
    """
    B_q, C, _ = theta.shape
    dev = theta.device
    ll = torch.zeros((B_q, C), dtype=torch.float32, device=dev)

    alpha = theta[..., :5]  # (B, C, 5): 0=[M-H]-, 1=Na+, 2=NH4+, 3=Form-, 4=Cl-
    ce_bpi = theta[..., 5:11]  # (B, C, 6): pos(c1,c2,dstep), neg(c1,c2,dstep)
    prec_p = theta[..., 11:17]  # (B, C, 6): pos(p0,p1,p2), neg(p0,p1,p2)
    pres_l = theta[..., 21:27]  # (B, C, 6)
    dlogsig = theta[..., 27:33]  # (B, C, 6)

    # 1. Polarity log-BPI ratio channel ([M-H]- vs [M+H]+)
    if pol_y is not None and pol_valid is not None and pol_valid.any():
        cp_1, cp_2, cp_s = ce_bpi[..., 0], ce_bpi[..., 1], ce_bpi[..., 2]
        cn_1, cn_2, cn_s = ce_bpi[..., 3], ce_bpi[..., 4], ce_bpi[..., 5]
        if pol_ce_pos is not None and pol_step_pos is not None:
            gp = torch.where(
                pol_step_pos[:, None],
                eval_step_curve_torch(cp_1, cp_2, cp_s),
                eval_ce_curve_torch(pol_ce_pos[:, None], cp_1, cp_2),
            )
        else:
            gp = torch.zeros_like(cp_1)
        if pol_ce_neg is not None and pol_step_neg is not None:
            gn = torch.where(
                pol_step_neg[:, None],
                eval_step_curve_torch(cn_1, cn_2, cn_s),
                eval_ce_curve_torch(pol_ce_neg[:, None], cn_1, cn_2),
            )
        else:
            gn = torch.zeros_like(cn_1)
        loc = alpha[..., 0] + gn - gp
        ls = log_sigma_base[0] + dlogsig[..., 0]
        lp = student_t_log_prob(pol_y[:, None], loc, ls, nu[0])
        ll = ll + w_pol * torch.where(pol_valid[:, None], lp, torch.zeros_like(lp))

    # 2. Within-mode CE decay ratio channel
    if ce_y is not None and ce_valid is not None and ce_valid.any():
        is_neg = (ce_mode == 1)[:, None] if ce_mode is not None else torch.zeros((B_q, 1), dtype=torch.bool, device=dev)
        c1 = torch.where(is_neg, ce_bpi[..., 3], ce_bpi[..., 0])
        c2 = torch.where(is_neg, ce_bpi[..., 4], ce_bpi[..., 1])
        loc_ce = eval_ce_curve_torch(ce_hi[:, None], c1, c2) - eval_ce_curve_torch(ce_lo[:, None], c1, c2)
        ls_ce = log_sigma_base[2] + dlogsig[..., 2]
        lp_ce = student_t_log_prob(ce_y[:, None], loc_ce, ls_ce, nu[2])
        ll = ll + w_ce * torch.where(ce_valid[:, None], lp_ce, torch.zeros_like(lp_ce))

    # 3. Precursor survival logit channel (averaged over valid scans in bag)
    if prec_y is not None and prec_valid is not None and prec_valid.any():
        # prec_y: (B, M), prec_ce: (B, M), prec_mode: (B, M)
        M = prec_y.shape[1]
        is_neg_p = (prec_mode == 1)[:, None, :] if prec_mode is not None else torch.zeros((B_q, 1, M), dtype=torch.bool, device=dev)
        p0 = torch.where(is_neg_p, prec_p[..., 3:4], prec_p[..., 0:1])
        p1 = torch.where(is_neg_p, prec_p[..., 4:5], prec_p[..., 1:2])
        p2 = torch.where(is_neg_p, prec_p[..., 5:6], prec_p[..., 2:3])
        x_ce = (prec_ce.clamp(5.0, 120.0) - 20.0) / 40.0  # (B, M)
        loc_p = p0 + p1 * x_ce[:, None, :] + p2 * (x_ce[:, None, :] ** 2)  # (B, C, M)
        ls_p = (log_sigma_base[4] + dlogsig[..., 4])[:, :, None]
        lp_p = student_t_log_prob(prec_y[:, None, :], loc_p, ls_p, nu[4])
        pv = prec_valid[:, None, :]
        cnt_p = pv.float().sum(dim=-1).clamp(min=1.0)
        mean_lp_p = torch.where(pv, lp_p, torch.zeros_like(lp_p)).sum(dim=-1) / cnt_p
        has_p = prec_valid.any(dim=-1)[:, None]
        ll = ll + w_prec * torch.where(has_p, mean_lp_p, torch.zeros_like(mean_lp_p))

    # 4. Systematic adduct/polarity presence Bernoulli LL
    if pres_obs is not None and pres_valid is not None and pres_valid.any():
        # pres_obs: (B, 6) in {0, 1}
        bce = F.binary_cross_entropy_with_logits(
            pres_l, pres_obs[:, None, :].expand(B_q, C, 6), reduction="none"
        ).mean(dim=-1)
        ll = ll + w_pres * torch.where(pres_valid[:, None], -bce, torch.zeros_like(bce))

    # Soft symmetric cap to protect against extreme outlier BPI artifacts
    if ll_cap > 0.0:
        ll = ll_cap * torch.tanh(ll / math.e / (ll_cap / math.e))
    return ll
