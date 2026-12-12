"""IsoDiff-v3: Strictly Antisymmetric, Zero-Prior-Guaranteed Dual-Backbone (Forward-v5 LCE + Forward-v4.5)
Differential Top-8 Finalist Arbitrator with Latent-CE Multi-Energy & Dual-Polarity Self-Consistency.

Mathematical Guarantees (verified by unit tests in `tests/models/test_isodiff_v3.py`):
  1. Exact Algebraic Antisymmetry:
         A(i, j | S) = -A(j, i | S)   (< 1e-6 float32)
  2. Exact Candidate-Permutation Equivariance (including GPU Anchored Latent-CE posterior q_s(e)):
         delta_score(pi(C), S) == pi(delta_score(C, S))   (< 1e-5 float32)
  3. Exact Zero-Spectrum & Uninformative-Spectrum Vanishing (Zero Structure Prior):
         - Empty spectrum -> A_neural == 0.0, delta_score == 0.0, bag_spec_gate == 0.0 identically.
         - Identical Forward-v5 & Forward-v4.5 predictions across distinct graphs -> A_neural == 0.0 (< 1e-6).
  4. Cycle-Free Hodge / Copeland Projection:
         delta_score_i = (1 / (M - 1)) * sum_{j != i, valid} A_neural(i, j | S)   (strictly zero-sum).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from casmi.forward.data import N_PEAK_FEATURES
from casmi.isodiff_v2.extractor import _seg_softmax, _seg_sum, compute_batch_pairwise_wl
from casmi.isodiff_v2.graph_diff import N_PAIR_WL_FEATURES
from casmi.isodiff_v2.model import compute_sub_diff_embeddings
from casmi.isodiff_v3.extractor import (
    ANCHORED_CE_GRID,
    N_SCAN_FEAT_V3,
    DualBackboneLatentCEExtractor,
    build_v3_scan_features,
    compute_anchored_latent_ce_gpu,
)
from casmi.specduel.model import (
    CandidateAxisBlock,
    _gather_nd,
    _masked_max_k,
    _masked_mean_k,
    _masked_min_k,
    build_comparative_absent_tensor,
)


@dataclass(frozen=True)
class IsoDiffV3Config:
    d_model: int = 64
    d_frag_emb: int = 48
    n_heads: int = 4
    n_axial_layers: int = 1
    top_ions: int = 24
    absent_per_cand: int = 5
    absent_prob_floor: float = 0.005
    absent_tol_ppm: float = 15.0
    absent_tol_abs: float = 0.003
    max_absent_channels: int = 24
    anti_cap: float = 4.0
    atom_cap: int = 96
    dropout: float = 0.15
    proj_dropout: float = 0.10
    use_fwd45: bool = True
    use_lce_backbone: bool = True
    lce_p_native_ce: float = 0.50
    lce_p_native_nan: float = 0.20
    lce_beta: float = 8.0


class IsoDiffV3Arbitrator(nn.Module):
    """Dual-Backbone (Forward-v5 Anchored Latent-CE + Forward-v4.5) Pairwise Graph-Diff Arbitrator."""

    def __init__(self, cfg: IsoDiffV3Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        de = cfg.d_frag_emb
        dp = float(cfg.dropout)
        scan_dim = N_SCAN_FEAT_V3

        # 1. Zero-CE-safe scan encoder & dual-backbone observed/absent peak encoders
        self.scan_enc = nn.Sequential(
            nn.Linear(scan_dim, d),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # obs_in: 9 (v5) + 6 (v45 + dual-backbone agree/disagree) + (N_PEAK_FEATURES + 4) + 2*de
        obs_in = 15 + (N_PEAK_FEATURES + 4) + 2 * de
        abs_in = 10 + 2 * de
        self.obs_in = nn.Sequential(nn.Linear(obs_in, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dp))
        self.abs_in = nn.Sequential(nn.Linear(abs_in, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dp))

        self.obs_axial = nn.ModuleList(CandidateAxisBlock(d, cfg.n_heads) for _ in range(cfg.n_axial_layers))
        self.abs_axial = nn.ModuleList(CandidateAxisBlock(d, cfg.n_heads) for _ in range(cfg.n_axial_layers))

        # 2. Unique-Subgraph Difference Cross-Attention Queries (ONLY query differential peaks!)
        self.sub_obs_q = nn.Sequential(
            nn.Linear(de + 4, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dp), nn.Linear(d, d)
        )
        self.sub_abs_q = nn.Sequential(
            nn.Linear(de + 4, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dp), nn.Linear(d, d)
        )
        self.obs_k = nn.Linear(d, d, bias=False)
        self.obs_v = nn.Linear(d, d, bias=False)
        self.abs_k = nn.Linear(d, d, bias=False)
        self.abs_v = nn.Linear(d, d, bias=False)

        # Learned attention bias weights on dual-backbone peak disagreement & pairwise WL uniqueness
        self.obs_att_bias = nn.Linear(6, 1, bias=False)
        self.abs_att_bias = nn.Linear(4, 1, bias=False)

        # 3. Candidate-symmetric Spectrum-Support & Uncertainty Gate (dual-backbone + Latent-CE entropy!)
        self.spec_gate = nn.Sequential(
            nn.Linear(13, 32),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.spec_gate[-1].weight)
        nn.init.constant_(self.spec_gate[-1].bias, 1.0)  # sigmoid(1.0) = 0.73 open at step 0

        # 4. Per-scan pairwise state fusion (26 directional dual-backbone + LCE + WL physical scalars)
        self.n_scan_pair_scalars = 26
        self.pair_scan_fuse = nn.Sequential(
            nn.Linear(2 * d + self.n_scan_pair_scalars, d, bias=False),
            nn.LayerNorm(d, elementwise_affine=True),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(d, d, bias=False),
        )

        # 5. Candidate-symmetric scan-reliability gate (zero-init -> uniform 1/M_b at step 0)
        self.rel_gate = nn.Sequential(
            nn.Linear(scan_dim + 10, d),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(d, 1),
        )
        nn.init.zeros_(self.rel_gate[-1].weight)
        nn.init.zeros_(self.rel_gate[-1].bias)

        # 6. Multi-CE breakdown regime parameters (Low=15, Mid=35, High=60 eV; works on 0%-CE via q_ge!)
        self.register_buffer("ce_centers", torch.tensor([15.0, 35.0, 60.0], dtype=torch.float32), persistent=False)
        self.register_buffer("ce_grid_buf", torch.tensor(ANCHORED_CE_GRID, dtype=torch.float32), persistent=False)
        self.ce_log_width = nn.Parameter(torch.tensor(math.log(14.0)))

        # 7. Dual-Polarity, Latent-Multi-CE, & Dual-Backbone Antisymmetric Readout
        self.n_bag_pair_scalars = 20
        readout_in = 5 * d + self.n_bag_pair_scalars
        self.readout = nn.Sequential(
            nn.Linear(readout_in, 2 * d, bias=False),
            nn.LayerNorm(2 * d),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(2 * d, d, bias=False),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(d, 1, bias=False),
        )
        nn.init.normal_(self.readout[-1].weight, mean=0.0, std=1e-3)

        # Standalone dual-backbone physical anchor slopes (strictly positive; v5 LCE + v4.5)
        self.beta_v5_raw = nn.Parameter(torch.tensor(0.0))    # softplus(0) ~ 0.693
        self.beta_v45_raw = nn.Parameter(torch.tensor(-0.9))  # softplus(-0.9) ~ 0.341

    @property
    def beta_v5(self) -> torch.Tensor:
        return F.softplus(self.beta_v5_raw)

    @property
    def beta_v45(self) -> torch.Tensor:
        return F.softplus(self.beta_v45_raw) if self.cfg.use_fwd45 else self.beta_v45_raw.new_zeros(())

    def forward(
        self,
        *,
        # Bag / scan-group topology
        group_bag: torch.Tensor,          # (G,) int64 in [0, B)
        group_valid: torch.Tensor,        # (G, K) bool
        group_real: torch.Tensor,         # (G,) bool
        n_bags: int,
        bag_cand_valid: torch.Tensor,     # (B, K) bool
        # Per-scan Forward-v5 + Anchored Latent-CE + Forward-v4.5 tensors
        spec_ll: torch.Tensor,            # (G, K) float32
        bilateral_ll: torch.Tensor,       # (G, K) float32 (native Forward-v5)
        lce_bilat: torch.Tensor,          # (G, K) float32 (Anchored Latent-CE Forward-v5)
        lce_resid: torch.Tensor,          # (G, K) float32 (lce_bilat - bilateral_ll)
        explained: torch.Tensor,          # (G, K) float32
        v45_spec_ll: torch.Tensor,        # (G, K) float32
        v45_bilat_ll: torch.Tensor,       # (G, K) float32
        v45_explained: torch.Tensor,      # (G, K) float32
        spec_charge: torch.Tensor,        # (G,) float32 (+1 / -1)
        scan_feat: torch.Tensor,          # (G, N_SCAN_FEAT_V3) float32
        ce_vals: torch.Tensor,            # (G, MAX_CE_VALUES) float32
        ce_known: torch.Tensor,           # (G, MAX_CE_VALUES) bool
        has_ce_raw: torch.Tensor,         # (G,) bool
        ce_nat_mean: torch.Tensor,        # (G,) float32
        q_ge: torch.Tensor,               # (G, 5) float32 Anchored Latent-CE posterior
        q_ent: torch.Tensor,              # (G,) float32 normalized posterior entropy [0, 1]
        scan_min_w: torch.Tensor,         # (G,) float32
        prec_mz: torch.Tensor,            # (G,) float32
        # Observed peak tensors aligned across K candidates (P_grp unique group-peaks)
        gpeak_group: torch.Tensor,        # (P_grp,) int64 in [0, G)
        gpeak_valid: torch.Tensor,        # (P_grp,) bool
        gain: torch.Tensor,               # (P_grp, K) float32 (Forward-v5)
        resp: torch.Tensor,               # (P_grp, K) float32 (Forward-v5)
        supported: torch.Tensor,          # (P_grp, K) float32 (Forward-v5)
        dmz_ppm: torch.Tensor,            # (P_grp, K) float32
        v45_gain: torch.Tensor,           # (P_grp, K) float32 (Forward-v4.5)
        v45_resp: torch.Tensor,           # (P_grp, K) float32 (Forward-v4.5)
        u_obs_pair: torch.Tensor,         # (P_grp, K, K, 12) float32 pairwise WL diff
        e_obs: torch.Tensor,              # (P_grp, K, de) float32
        peak_w: torch.Tensor,             # (P_grp,) float32
        peak_mz: torch.Tensor,            # (P_grp,) float32
        peak_noise: torch.Tensor,         # (P_grp,) float32
        peak_feat: torch.Tensor,          # (P_grp, 14) float32
        # Top-T predicted-but-ABSENT ions per (G, K, T)
        top_mz: torch.Tensor,             # (G, K, T) float64
        top_p: torch.Tensor,              # (G, K, T) float32
        top_valid: torch.Tensor,          # (G, K, T) bool
        top_u_pair: torch.Tensor,         # (G, K, T, K, 12) float32
        top_e: torch.Tensor,              # (G, K, T, de) float32
        # Unique-subgraph difference embeddings per ordered pair (i > j)
        sub_diff_emb: torch.Tensor,       # (B, K, K, de) float32
        sub_diff_frac: torch.Tensor,      # (B, K, K, 4) float32
    ) -> dict[str, torch.Tensor]:
        G, K = group_valid.shape
        B = n_bags
        d = self.cfg.d_model
        dev = spec_ll.device
        dtype = (
            torch.get_autocast_dtype(dev.type)
            if torch.is_autocast_enabled(dev.type)
            else self.scan_enc[0].weight.dtype
        )

        gv = group_valid & group_real[:, None]
        pair_ok = bag_cand_valid[:, :, None] & bag_cand_valid[:, None, :]
        eye_k = torch.eye(K, dtype=torch.bool, device=dev)[None, :, :]
        pair_off = pair_ok & ~eye_k
        g_pair_off = (gv[:, :, None] & gv[:, None, :]) & ~eye_k

        # ---- 0. Hard Zero-Signal Mask & Candidate-Symmetric Dual-Backbone Spectrum-Support Gate ----
        pw_clean = torch.where(gpeak_valid, peak_w.clamp_min(0.0), torch.zeros_like(peak_w))
        scan_pw_sum = _seg_sum(pw_clean, gpeak_group, G, presorted=True)
        expl_max_g = _masked_max_k(explained, gv, dim=1).squeeze(1)
        expl_mean_g = _masked_mean_k(explained, gv, dim=1).squeeze(1)
        v45_expl_max_g = _masked_max_k(v45_explained, gv, dim=1).squeeze(1)
        v45_expl_mean_g = _masked_mean_k(v45_explained, gv, dim=1).squeeze(1)
        has_obs_signal_g = group_real & (scan_pw_sum > 1e-8) & ((expl_max_g > 1e-6) | (v45_expl_max_g > 1e-6))

        bl_ref = lce_bilat if self.cfg.use_lce_backbone else bilateral_ll
        ll_max_g = _masked_max_k(bl_ref, gv, dim=1).squeeze(1)
        ll_mean_g = _masked_mean_k(bl_ref, gv, dim=1).squeeze(1)
        v45_max_g = _masked_max_k(v45_bilat_ll, gv, dim=1).squeeze(1)
        v45_mean_g = _masked_mean_k(v45_bilat_ll, gv, dim=1).squeeze(1)

        obs_gain_g = _seg_sum(
            (pw_clean[:, None] * gain).masked_fill(~(group_valid[gpeak_group] & gpeak_valid[:, None]), 0.0),
            gpeak_group,
            G,
            presorted=True,
        )
        gain_max_g = _masked_max_k(obs_gain_g, gv, dim=1).squeeze(1)

        gate_in = torch.stack(
            (
                expl_max_g,
                expl_mean_g,
                (ll_max_g / 10.0).clamp(-3.0, 3.0),
                ((ll_max_g - ll_mean_g) / 10.0).clamp(0.0, 3.0),
                gain_max_g.asinh(),
                v45_expl_max_g,
                v45_expl_mean_g,
                (v45_max_g / 10.0).clamp(-3.0, 3.0),
                ((v45_max_g - v45_mean_g) / 10.0).clamp(0.0, 3.0),
                q_ent,
                q_ge[:, 0],
                has_ce_raw.float(),
                has_obs_signal_g.float(),
            ),
            dim=-1,
        )
        spec_gate_g = torch.sigmoid(self.spec_gate(gate_in.to(dtype)).squeeze(-1).float())
        spec_gate_g = torch.where(has_obs_signal_g, spec_gate_g, torch.zeros_like(spec_gate_g))  # EXACT 0.0 when empty!

        scan_emb = self.scan_enc(scan_feat.to(dtype))  # (G, d)
        sub_in = torch.cat((sub_diff_emb.float(), sub_diff_frac.float()), dim=-1).to(dtype)
        q_sub_obs = self.sub_obs_q(sub_in).float() * pair_off[:, :, :, None].float()
        q_sub_abs = self.sub_abs_q(sub_in).float() * pair_off[:, :, :, None].float()

        # ---- 1. Consensus-Subtracted Dual-Backbone Observed Peak Representation + Cross-Attention ----
        pk_cand_all = group_valid[gpeak_group] & gpeak_valid[:, None] & (pw_clean[:, None] > 0.0)
        pk_active = pk_cand_all.any(dim=1) & (
            (gain.abs() + resp.abs() + supported.abs() + dmz_ppm.abs() + v45_gain.abs() + v45_resp.abs())
            .masked_fill(~pk_cand_all, 0.0)
            .amax(dim=1)
            > 0.0
        )
        act_idx = torch.nonzero(pk_active, as_tuple=False).squeeze(-1)
        if act_idx.numel() > 0:
            ag_group = gpeak_group[act_idx]
            a_pw = pw_clean[act_idx]
            a_mz = peak_mz[act_idx]
            a_noise = peak_noise[act_idx]
            a_feat = peak_feat[act_idx]
            a_gain = gain[act_idx]
            a_resp = resp[act_idx]
            a_supp = supported[act_idx]
            a_dmz = dmz_ppm[act_idx]
            a_g45 = v45_gain[act_idx]
            a_r45 = v45_resp[act_idx]
            a_u_pair = u_obs_pair[act_idx]
            a_e_obs = e_obs[act_idx]
            pk_cand_ok = pk_cand_all[act_idx]

            gain_m = a_gain - _masked_mean_k(a_gain, pk_cand_ok, dim=1)
            gain_mx = a_gain - _masked_max_k(a_gain, pk_cand_ok, dim=1)
            resp_m = a_resp - _masked_mean_k(a_resp, pk_cand_ok, dim=1)
            supp_m = a_supp - _masked_mean_k(a_supp, pk_cand_ok, dim=1)
            dmz_m = a_dmz - _masked_mean_k(a_dmz, pk_cand_ok, dim=1)
            g45_m = a_g45 - _masked_mean_k(a_g45, pk_cand_ok, dim=1)
            r45_m = a_r45 - _masked_mean_k(a_r45, pk_cand_ok, dim=1)
            bb_min_g = torch.minimum(a_gain, a_g45)
            bb_diff_g = a_gain - a_g45
            e_obs_m = a_e_obs - _masked_mean_k(a_e_obs, pk_cand_ok, dim=1)
            disagree_p = (_masked_max_k(a_gain, pk_cand_ok, dim=1) - _masked_min_k(a_gain, pk_cand_ok, dim=1)).squeeze(1)

            pmz_g = prec_mz[ag_group].clamp_min(1.0)
            p_meta = torch.cat(
                (
                    a_feat.float(),
                    torch.stack((a_pw, a_mz / 500.0, a_mz / pmz_g, a_noise / 6.0), dim=-1),
                ),
                dim=-1,
            )
            p_meta_k = p_meta[:, None, :].expand(-1, K, -1)
            obs_scalars = torch.stack(
                (
                    a_gain.asinh(),
                    gain_m.asinh(),
                    gain_mx.asinh(),
                    a_resp,
                    resp_m,
                    a_supp,
                    supp_m,
                    a_dmz,
                    dmz_m,
                    a_g45.asinh(),
                    g45_m.asinh(),
                    a_r45,
                    r45_m,
                    bb_min_g.asinh(),
                    bb_diff_g.asinh(),
                ),
                dim=-1,
            )
            O_raw = torch.cat((obs_scalars, p_meta_k, a_e_obs.float(), e_obs_m.float()), dim=-1)
            O_raw = O_raw.masked_fill(~pk_cand_ok[:, :, None], 0.0)
            H_obs = self.obs_in(O_raw.to(dtype)) + _gather_nd(scan_emb, ag_group, presorted=True)[:, None, :]
            H_obs = H_obs.masked_fill(~pk_cand_ok[:, :, None], 0.0)
            for layer in self.obs_axial:
                H_obs = layer(H_obs, pk_cand_ok)

            k_obs = self.obs_k(H_obs).float()
            v_obs = self.obs_v(H_obs).float()
            pk_bag = group_bag[ag_group]
            pk_pair_ok = (pk_cand_ok[:, :, None] & pk_cand_ok[:, None, :]) & ~eye_k

            dg_ij = a_gain[:, :, None] - a_gain[:, None, :]
            dr_ij = a_resp[:, :, None] - a_resp[:, None, :]
            ds_ij = a_supp[:, :, None] - a_supp[:, None, :]
            dd_ij = a_dmz[:, :, None] - a_dmz[:, None, :]
            dg45_ij = a_g45[:, :, None] - a_g45[:, None, :]
            dr45_ij = a_r45[:, :, None] - a_r45[:, None, :]

            # Vanishes identically whenever candidates i and j have identical v5 AND v4.5 predictions!
            diff_act_obs = (
                torch.tanh(dg_ij.abs() + dr_ij.abs() + ds_ij.abs() + dd_ij.abs() + dg45_ij.abs() + dr45_ij.abs())
                * pk_pair_ok.float()
            )

            u_obs_in = a_u_pair[..., :4].mean(dim=-1)
            u_obs_out = a_u_pair[..., 4:8].mean(dim=-1)
            u_obs_cut = a_u_pair[..., 8:12].mean(dim=-1)

            q_obs_p = q_sub_obs[pk_bag]
            att_dot = torch.einsum("pid,pijd->pij", k_obs, q_obs_p) / math.sqrt(d)
            att_extra = self.obs_att_bias(
                torch.stack(
                    (
                        F.relu(dg_ij).asinh(),
                        F.relu(dr_ij),
                        F.relu(dg45_ij).asinh(),
                        F.relu(dr45_ij),
                        u_obs_in,
                        u_obs_cut,
                    ),
                    dim=-1,
                ).to(dtype)
            ).squeeze(-1).float()
            att_logits_obs = att_dot + att_extra + torch.log(a_pw.clamp_min(1e-5))[:, None, None]
            att_obs = _seg_softmax(att_logits_obs, ag_group, G, pk_pair_ok)
            w_att_obs = att_obs * diff_act_obs
            obs_pair_vec = _seg_sum(
                (w_att_obs[:, :, :, None] * v_obs[:, :, None, :]).reshape(a_pw.shape[0], K * K * d),
                ag_group,
                G,
                presorted=True,
            ).view(G, K, K, d)

            w_dg = a_pw[:, None, None] * F.relu(dg_ij) * pk_pair_ok.float()
            w_dis = (a_pw * (disagree_p / (disagree_p + 1.0)))[:, None, None] * F.relu(dg_ij) * pk_pair_ok.float()
            w_dg45 = a_pw[:, None, None] * F.relu(dg45_ij) * pk_pair_ok.float()
            w_bb_agree = a_pw[:, None, None] * torch.minimum(F.relu(dg_ij), F.relu(dg45_ij)) * pk_pair_ok.float()
            sc_obs_win = _seg_sum(w_dg, ag_group, G, presorted=True)
            sc_obs_dis = _seg_sum(w_dis, ag_group, G, presorted=True)
            sc_obs_uin = _seg_sum(w_dg * u_obs_in, ag_group, G, presorted=True)
            sc_obs_uout = _seg_sum(w_dg * u_obs_out, ag_group, G, presorted=True)
            sc_obs_ucut = _seg_sum(w_dg * u_obs_cut, ag_group, G, presorted=True)
            sc_obs_resp = _seg_sum(a_pw[:, None, None] * F.relu(dr_ij) * pk_pair_ok.float(), ag_group, G, presorted=True)
            sc_obs_supp = _seg_sum(a_pw[:, None, None] * F.relu(ds_ij) * pk_pair_ok.float(), ag_group, G, presorted=True)
            sc_v45_obs_win = _seg_sum(w_dg45, ag_group, G, presorted=True)
            sc_bb_peak_agree = _seg_sum(w_bb_agree, ag_group, G, presorted=True)
        else:
            obs_pair_vec = torch.zeros((G, K, K, d), dtype=torch.float32, device=dev)
            sc_obs_win = torch.zeros((G, K, K), dtype=torch.float32, device=dev)
            sc_obs_dis = torch.zeros((G, K, K), dtype=torch.float32, device=dev)
            sc_obs_uin = torch.zeros((G, K, K), dtype=torch.float32, device=dev)
            sc_obs_uout = torch.zeros((G, K, K), dtype=torch.float32, device=dev)
            sc_obs_ucut = torch.zeros((G, K, K), dtype=torch.float32, device=dev)
            sc_obs_resp = torch.zeros((G, K, K), dtype=torch.float32, device=dev)
            sc_obs_supp = torch.zeros((G, K, K), dtype=torch.float32, device=dev)
            sc_v45_obs_win = torch.zeros((G, K, K), dtype=torch.float32, device=dev)
            sc_bb_peak_agree = torch.zeros((G, K, K), dtype=torch.float32, device=dev)

        # ---- 2. Comparative Predicted-but-ABSENT Falsification + Pairwise Graph-Diff Cross-Attention ----
        dummy_u = torch.zeros((G, K, self.cfg.top_ions, 16), dtype=torch.float32, device=dev)
        absent = build_comparative_absent_tensor(
            top_mz,
            top_p,
            top_valid,
            dummy_u,
            top_e,
            gv,
            prec_mz,
            absent_per_cand=self.cfg.absent_per_cand,
            prob_floor=self.cfg.absent_prob_floor,
            tol_ppm=self.cfg.absent_tol_ppm,
            tol_abs=self.cfg.absent_tol_abs,
            max_channels=self.cfg.max_absent_channels,
        )
        P_k = absent["P_k"]
        P_dm = absent["P_diff_mean"]
        P_dmin = absent["P_diff_min"]
        chan_w = absent["chan_w"]
        chan_valid = absent["chan_valid"]
        chan_mz = absent["chan_mz"]
        e_abs = absent["e_abs"]
        J = P_k.shape[1]

        abs_cand_ok = gv[:, None, :] & chan_valid[:, :, None]
        floor_g = scan_min_w[:, None, None]
        P_above = (P_k - floor_g).clamp_min(0.0)
        P_above_m = torch.where(abs_cand_ok, P_above - _masked_mean_k(P_above, abs_cand_ok, dim=2), torch.zeros_like(P_above))
        logP = torch.log1p(P_k / 0.01)
        logP_m = logP - _masked_mean_k(logP, abs_cand_ok, dim=2)
        e_abs_m = e_abs - _masked_mean_k(e_abs, abs_cand_ok, dim=2)
        mz_500 = (chan_mz / 500.0)[:, :, None].expand(-1, -1, K)
        mz_rel = (chan_mz / prec_mz.clamp_min(1.0)[:, None])[:, :, None].expand(-1, -1, K)
        floor_b = floor_g.expand(-1, J, K)

        abs_scalars = torch.stack((P_k, P_dm, P_dmin, P_above, P_above_m, logP, logP_m, mz_500, mz_rel, floor_b), dim=-1)
        U_raw = torch.cat((abs_scalars, e_abs.float(), e_abs_m.float()), dim=-1)
        U_raw = U_raw.masked_fill(~abs_cand_ok[:, :, :, None], 0.0)
        H_abs = self.abs_in(U_raw.to(dtype)) + scan_emb[:, None, None, :]
        H_abs = H_abs.masked_fill(~abs_cand_ok[:, :, :, None], 0.0)
        for layer in self.abs_axial:
            H_abs = layer(H_abs, abs_cand_ok)

        tol_c = torch.clamp(chan_mz.double() * (self.cfg.absent_tol_ppm * 1e-6), min=self.cfg.absent_tol_abs)
        m_abs = (
            ((top_mz[:, None, :, :] - chan_mz.double()[:, :, None, None]).abs() <= tol_c[:, :, None, None])
            & top_valid[:, None, :, :]
            & gv[:, None, :, None]
            & chan_valid[:, :, None, None]
        )
        w_m = torch.where(m_abs, top_p[:, None, :, :], torch.zeros_like(m_abs, dtype=torch.float32))
        w_m_norm = w_m / P_k.clamp_min(1e-8)[:, :, :, None]
        u_abs_in_t = top_u_pair[..., :4].mean(dim=-1)
        u_abs_cut_t = top_u_pair[..., 8:12].mean(dim=-1)
        u_abs_in = torch.einsum("gmit,gitl->gmil", w_m_norm, u_abs_in_t)
        u_abs_cut = torch.einsum("gmit,gitl->gmil", w_m_norm, u_abs_cut_t)

        dp_ij = P_k[:, :, :, None] - P_k[:, :, None, :]
        dp_ab_ij = P_above[:, :, :, None] - P_above[:, :, None, :]
        abs_pair_ok = g_pair_off[:, None, :, :] & chan_valid[:, :, None, None]
        diff_act_abs = torch.tanh(10.0 * dp_ij.abs()) * abs_pair_ok.float()

        k_abs = self.abs_k(H_abs).float()
        v_abs = self.abs_v(H_abs).float()
        q_abs_g = q_sub_abs[group_bag]
        att_dot_abs = torch.einsum("gmid,gild->gmil", k_abs, q_abs_g) / math.sqrt(d)
        att_ex_abs = self.abs_att_bias(
            torch.stack((F.relu(dp_ij), F.relu(dp_ab_ij), u_abs_in, u_abs_cut), dim=-1).to(dtype)
        ).squeeze(-1).float()
        att_log_abs = att_dot_abs + att_ex_abs + torch.log(chan_w.clamp_min(1e-6))[:, :, None, None]
        any_j = abs_pair_ok.any(dim=1, keepdim=True)
        att_abs = torch.softmax(att_log_abs.masked_fill(~(abs_pair_ok | ~any_j), -1e9), dim=1)
        att_abs = torch.where(abs_pair_ok, att_abs, torch.zeros_like(att_abs))
        w_att_abs = att_abs * diff_act_abs
        abs_pair_vec = torch.einsum("gmil,gmid->gild", w_att_abs, v_abs)

        cw = chan_w[:, :, None, None] * abs_pair_ok.float()
        sc_abs_pen = (cw * F.relu(dp_ij)).sum(dim=1)
        sc_abs_ab = (cw * F.relu(dp_ab_ij)).sum(dim=1)
        sc_abs_uin = (cw * F.relu(dp_ij) * u_abs_in).sum(dim=1)
        sc_abs_ucut = (cw * F.relu(dp_ij) * u_abs_cut).sum(dim=1)

        # ---- 3. Per-Scan Dual-Backbone + Latent-CE Pairwise State Fusion ----
        spec_ll_ij = (spec_ll[:, :, None] - spec_ll[:, None, :]) * g_pair_off.float()
        bilat_ll_ij = (bilateral_ll[:, :, None] - bilateral_ll[:, None, :]) * g_pair_off.float()
        lce_bilat_ij = (lce_bilat[:, :, None] - lce_bilat[:, None, :]) * g_pair_off.float()
        lce_resid_ij = (lce_resid[:, :, None] - lce_resid[:, None, :]) * g_pair_off.float()
        expl_ij = (explained[:, :, None] - explained[:, None, :]) * g_pair_off.float()
        v45_ll_ij = (v45_spec_ll[:, :, None] - v45_spec_ll[:, None, :]) * g_pair_off.float()
        v45_bilat_ij = (v45_bilat_ll[:, :, None] - v45_bilat_ll[:, None, :]) * g_pair_off.float()
        v45_expl_ij = (v45_explained[:, :, None] - v45_explained[:, None, :]) * g_pair_off.float()

        def _scan_rms_norm(m: torch.Tensor) -> torch.Tensor:
            sq = (m * m * g_pair_off.float()).sum(dim=(1, 2), keepdim=True)
            cnt = g_pair_off.float().sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
            rms = (sq / cnt).clamp_min(0.0625).sqrt()
            return (m / rms).clamp(-4.5, 4.5) * g_pair_off.float()

        lce_z_g = _scan_rms_norm(lce_bilat_ij)
        v45_z_g = _scan_rms_norm(v45_bilat_ij)
        bb_cons_g = torch.where(
            (lce_z_g * v45_z_g) > 0.0,
            torch.sign(lce_z_g) * torch.minimum(lce_z_g.abs(), v45_z_g.abs()),
            torch.zeros_like(lce_z_g),
        )
        bb_diff_g = lce_z_g - v45_z_g

        scan_pair_scalars = torch.stack(
            (
                spec_ll_ij.asinh(),
                bilat_ll_ij.asinh(),
                expl_ij,
                sc_obs_win.asinh(),
                sc_obs_win.transpose(1, 2).asinh(),
                sc_obs_dis.asinh(),
                sc_obs_dis.transpose(1, 2).asinh(),
                sc_obs_uin.asinh(),
                sc_obs_uout.asinh(),
                sc_obs_ucut.asinh(),
                sc_obs_resp,
                sc_obs_supp,
                sc_abs_pen,
                sc_abs_ab,
                sc_abs_uin,
                sc_abs_ucut,
                lce_bilat_ij.asinh(),
                lce_resid_ij.asinh(),
                v45_ll_ij.asinh(),
                v45_bilat_ij.asinh(),
                v45_expl_ij,
                bb_cons_g,
                bb_diff_g,
                sc_v45_obs_win.asinh(),
                sc_v45_obs_win.transpose(1, 2).asinh(),
                sc_bb_peak_agree.asinh(),
            ),
            dim=-1,
        )  # (G, K, K, 26)

        sg_b = spec_gate_g[:, None, None, None]
        obs_pair_vec = obs_pair_vec * sg_b
        abs_pair_vec = abs_pair_vec * sg_b
        scan_pair_scalars = scan_pair_scalars * sg_b
        h_scan_pair = self.pair_scan_fuse(
            torch.cat((obs_pair_vec, abs_pair_vec, scan_pair_scalars), dim=-1).to(dtype)
        ).float()
        h_scan_pair = h_scan_pair * g_pair_off[:, :, :, None].float() * sg_b

        # ---- 4. Candidate-Symmetric Scan-Reliability Gate + Dual-Polarity & Latent-Multi-CE Pooling ----
        ll_diff_k = torch.where(gv, bl_ref - ll_mean_g[:, None], torch.zeros_like(bl_ref))
        ll_std_k = _masked_mean_k(ll_diff_k ** 2, gv, dim=1).squeeze(1).clamp_min(1e-8).sqrt()
        v45_diff_k = torch.where(gv, v45_bilat_ll - v45_mean_g[:, None], torch.zeros_like(v45_bilat_ll))
        v45_std_k = _masked_mean_k(v45_diff_k ** 2, gv, dim=1).squeeze(1).clamp_min(1e-8).sqrt()
        expl_std_k = _masked_mean_k((explained - expl_mean_g[:, None]) ** 2, gv, dim=1).squeeze(1).clamp_min(1e-8).sqrt()
        abs_sum_k = (chan_w[:, :, None] * P_k).sum(dim=1)
        abs_mean_k = _masked_mean_k(abs_sum_k, gv, dim=1).squeeze(1)
        abs_std_k = _masked_mean_k((abs_sum_k - abs_mean_k[:, None]) ** 2, gv, dim=1).squeeze(1).clamp_min(1e-8).sqrt()
        # Symmetric cosine agreement between v5 LCE and v4.5 centered scan profiles (candidate-permutation-invariant!)
        bb_cov = _masked_mean_k(ll_diff_k * v45_diff_k, gv, dim=1).squeeze(1)
        bb_corr_g = (bb_cov / (ll_std_k * v45_std_k).clamp_min(1e-6)).clamp(-1.0, 1.0)

        rel_in = torch.cat(
            (
                scan_feat.float(),
                torch.stack(
                    (
                        ll_std_k.asinh(),
                        v45_std_k.asinh(),
                        bb_corr_g,
                        expl_max_g,
                        expl_mean_g,
                        expl_std_k,
                        v45_expl_max_g,
                        abs_std_k,
                        spec_gate_g,
                        q_ent,
                    ),
                    dim=-1,
                ),
            ),
            dim=-1,
        ).to(dtype)
        rel_logit = self.rel_gate(rel_in).squeeze(-1).float()
        alpha_g = _seg_softmax(rel_logit, group_bag, B, group_real)
        bag_cnt = _seg_sum(group_real.float(), group_bag, B).clamp_min(1.0)
        ll_weight_g = alpha_g * bag_cnt[group_bag]

        bag_spec_gate = _seg_sum(alpha_g * spec_gate_g, group_bag, B)
        bag_has_signal = (_seg_sum(has_obs_signal_g.float(), group_bag, B) > 0.5).float()

        H_all = _seg_sum(
            (alpha_g[:, None, None, None] * h_scan_pair).reshape(G, K * K * d), group_bag, B
        ).view(B, K, K, d)
        S_all = _seg_sum(
            (alpha_g[:, None, None, None] * scan_pair_scalars).reshape(G, K * K * self.n_scan_pair_scalars),
            group_bag,
            B,
        ).view(B, K, K, self.n_scan_pair_scalars)

        # Calibrated Forward-v5 Anchored-LCE & Forward-v4.5 bag LLs
        LL_v5 = _seg_sum(ll_weight_g[:, None] * ll_diff_k, group_bag, B)
        LL_v5 = (LL_v5 - _masked_mean_k(LL_v5, bag_cand_valid, dim=1)) * bag_cand_valid.float()
        ll_v5_ij = (LL_v5[:, :, None] - LL_v5[:, None, :]) * pair_off.float()

        LL_v45 = _seg_sum(ll_weight_g[:, None] * v45_diff_k, group_bag, B)
        LL_v45 = (LL_v45 - _masked_mean_k(LL_v45, bag_cand_valid, dim=1)) * bag_cand_valid.float()
        ll_v45_ij = (LL_v45[:, :, None] - LL_v45[:, None, :]) * pair_off.float()

        lce_res_bag = _seg_sum(alpha_g[:, None, None] * lce_resid_ij, group_bag, B) * pair_off.float()

        def _pair_rms_norm(m: torch.Tensor) -> torch.Tensor:
            sq = (m * m * pair_off.float()).sum(dim=(1, 2), keepdim=True)
            cnt = pair_off.float().sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
            rms = (sq / cnt).clamp_min(0.0625).sqrt()
            return (m / rms).clamp(-4.5, 4.5) * pair_off.float()

        # View 2 & 3: Explicit Dual-Polarity (`+1` vs `-1`) Cross-View Complementarity
        is_pos = group_real & (spec_charge > 0.0)
        is_neg = group_real & (spec_charge < 0.0)
        alpha_pos = _seg_softmax(rel_logit, group_bag, B, is_pos)
        alpha_neg = _seg_softmax(rel_logit, group_bag, B, is_neg)
        has_pos = _seg_sum(is_pos.float(), group_bag, B) > 0.5
        has_neg = _seg_sum(is_neg.float(), group_bag, B) > 0.5
        has_both_pol = has_pos & has_neg

        H_pos = _seg_sum(
            (alpha_pos[:, None, None, None] * h_scan_pair).reshape(G, K * K * d), group_bag, B
        ).view(B, K, K, d)
        H_neg = _seg_sum(
            (alpha_neg[:, None, None, None] * h_scan_pair).reshape(G, K * K * d), group_bag, B
        ).view(B, K, K, d)

        ref_scan_ij = lce_bilat_ij if self.cfg.use_lce_backbone else bilat_ll_ij
        m_pos_raw = _seg_sum(alpha_pos[:, None, None] * ref_scan_ij, group_bag, B)
        m_neg_raw = _seg_sum(alpha_neg[:, None, None] * ref_scan_ij, group_bag, B)
        m_pos_z = _pair_rms_norm(m_pos_raw) * has_pos[:, None, None].float()
        m_neg_z = _pair_rms_norm(m_neg_raw) * has_neg[:, None, None].float()

        m_v45_pos_z = _pair_rms_norm(_seg_sum(alpha_pos[:, None, None] * v45_bilat_ij, group_bag, B)) * has_pos[:, None, None].float()
        m_v45_neg_z = _pair_rms_norm(_seg_sum(alpha_neg[:, None, None] * v45_bilat_ij, group_bag, B)) * has_neg[:, None, None].float()

        both_f = has_both_pol[:, None, None, None].float()
        H_pol_bal = torch.where(has_both_pol[:, None, None, None], 0.5 * (H_pos + H_neg), H_all)
        H_pol_agree = (H_pos * H_neg) * both_f
        both_s = has_both_pol[:, None, None].float()
        m_lce_z = _pair_rms_norm(ll_v5_ij)
        m_v45_z = _pair_rms_norm(ll_v45_ij)
        m_pol_bal = torch.where(has_both_pol[:, None, None], 0.5 * (m_pos_z + m_neg_z), m_lce_z)
        m_v45_pol_bal = torch.where(has_both_pol[:, None, None], 0.5 * (m_v45_pos_z + m_v45_neg_z), m_v45_z)
        m_pol_min = torch.minimum(m_pos_z, m_neg_z) * both_s
        m_pol_conc = (torch.tanh(m_pos_z) * torch.tanh(m_neg_z)) * both_s

        m_bb_cons = 0.5 * (m_lce_z + m_v45_z)
        m_bb_min = torch.where(
            (m_lce_z * m_v45_z) > 0.0,
            torch.sign(m_lce_z) * torch.minimum(m_lce_z.abs(), m_v45_z.abs()),
            torch.zeros_like(m_lce_z),
        )

        # View 4: Latent-CE-Powered Multi-Energy Breakdown Consistency (works on BOTH CE-present AND 0%-CE bags!)
        ce_width = self.ce_log_width.exp().clamp(4.0, 50.0)
        # Known-CE membership via RBF on raw ce_vals
        rbf_known = torch.exp(-0.5 * ((ce_vals[:, :, None] - self.ce_centers[None, None, :]) / ce_width) ** 2)
        rbf_known = rbf_known * ce_known[:, :, None].float()
        ce_w_known = rbf_known.sum(dim=1)  # (G, 3)
        ce_w_known = ce_w_known / ce_w_known.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # Latent-CE membership for 0%-CE scans via Anchored Latent-CE posterior q_ge over [ce_nat_mean, 15, 30, 45, 65]!
        nodes_lat = torch.cat(
            (ce_nat_mean.clamp(2.0, 180.0)[:, None], self.ce_grid_buf[None, :].expand(G, -1)),
            dim=-1,
        )  # (G, 5)
        rbf_lat = torch.exp(-0.5 * ((nodes_lat[:, :, None] - self.ce_centers[None, None, :]) / ce_width) ** 2)  # (G, 5, 3)
        ce_w_lat = (q_ge[:, :, None] * rbf_lat).sum(dim=1)  # (G, 3)
        ce_w_lat = ce_w_lat / ce_w_lat.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        has_ce_g = ce_known.any(dim=-1, keepdim=True)
        ce_w = torch.where(has_ce_g, ce_w_known, ce_w_lat)
        ce_w = ce_w * group_real[:, None].float() * alpha_g[:, None]

        ce_H = []
        ce_M = []
        ce_active = []
        for r_idx in range(3):
            rw = ce_w[:, r_idx]
            r_den = _seg_sum(rw, group_bag, B)
            r_ok = r_den > 1e-3
            ce_active.append(r_ok)
            rw_norm = rw / r_den[group_bag].clamp_min(1e-6)
            h_r = _seg_sum(
                (rw_norm[:, None, None, None] * h_scan_pair).reshape(G, K * K * d), group_bag, B
            ).view(B, K, K, d)
            m_r = _pair_rms_norm(_seg_sum(rw_norm[:, None, None] * ref_scan_ij, group_bag, B))
            ce_H.append(h_r * r_ok[:, None, None, None].float())
            ce_M.append(m_r * r_ok[:, None, None].float())

        h_low, _h_mid, h_high = ce_H
        ce_stack = torch.stack(ce_H, dim=1)
        ce_ok_stack = torch.stack(ce_active, dim=1)
        n_ce_reg = ce_ok_stack.sum(dim=1)
        has_multi_ce = n_ce_reg >= 2
        ce_det = ce_stack.detach().masked_fill(~ce_ok_stack[:, :, None, None, None], 1e9)
        ce_argmin = ce_det.argmin(dim=1, keepdim=True)
        ce_min_val = torch.gather(ce_stack, 1, ce_argmin).squeeze(1)
        H_ce_min = torch.where(has_multi_ce[:, None, None, None], ce_min_val, H_all)
        H_ce_spread = (h_high - h_low) * (ce_active[0] & ce_active[2])[:, None, None, None].float()

        ce_m_det = torch.stack(ce_M, dim=1).masked_fill(~ce_ok_stack[:, :, None, None], 1e9)
        m_ce_min_val = ce_m_det.amin(dim=1)
        m_ce_min = torch.where(
            has_multi_ce[:, None, None],
            torch.where(m_ce_min_val < 1e8, m_ce_min_val, torch.zeros_like(m_pol_bal)),
            m_pol_bal,
        )

        # 20 bag-level pairwise scalars (ALL strictly 0.0 on identical predictions / empty spectrum!)
        bag_scalars = (
            torch.stack(
                (
                    ll_v5_ij.asinh(),
                    ll_v5_ij / 10.0,
                    m_pol_bal,
                    m_pol_min,
                    m_pol_conc,
                    m_ce_min,
                    S_all[..., 3],   # obs_win
                    S_all[..., 5],   # obs_disagree_win
                    S_all[..., 7],   # obs_u_in
                    S_all[..., 9],   # obs_u_cut
                    S_all[..., 12],  # abs_pen
                    S_all[..., 13],  # abs_above_floor
                    S_all[..., 14],  # abs_u_in
                    S_all[..., 15],  # abs_u_cut
                    ll_v45_ij.asinh(),
                    ll_v45_ij / 10.0,
                    m_v45_pol_bal,
                    m_bb_cons,
                    m_bb_min,
                    lce_res_bag.asinh(),
                ),
                dim=-1,
            )
            * pair_off[:, :, :, None].float()
            * bag_has_signal[:, None, None, None]
        )

        # ---- 5. Strictly Antisymmetric & Zero-Prior-Guaranteed Readout + Cycle-Free Projection ----
        feat_ij = torch.cat((H_all, H_pol_bal, H_pol_agree, H_ce_min, H_ce_spread, bag_scalars), dim=-1)
        f_ij = self.readout(feat_ij.to(dtype)).squeeze(-1).float()

        raw_anti = f_ij - f_ij.transpose(1, 2)
        cap = float(self.cfg.anti_cap)
        gate_eff = (bag_spec_gate * bag_has_signal)[:, None, None]
        A_neural = (cap * torch.tanh(raw_anti / cap) * gate_eff).masked_fill(~pair_off, 0.0)
        A_total = (self.beta_v5 * ll_v5_ij + self.beta_v45 * ll_v45_ij + A_neural).masked_fill(~pair_off, 0.0)

        n_rivals = (bag_cand_valid.sum(dim=1, keepdim=True) - 1).clamp_min(1).float()
        delta_score = (A_neural.sum(dim=-1) / n_rivals) * bag_cand_valid.float()
        scores = (A_total.sum(dim=-1) / n_rivals) * bag_cand_valid.float()

        bag_has_ce = _seg_sum((group_real & has_ce_raw).float(), group_bag, B) > 0.5
        return {
            "scores": scores,
            "delta_score": delta_score,
            "A_total": A_total,
            "A_neural": A_neural,
            "LL": LL_v5,
            "LL_v45": LL_v45,
            "alpha_g": alpha_g,
            "rel_logit": rel_logit,
            "bag_spec_gate": bag_spec_gate * bag_has_signal,
            "bag_has_ce": bag_has_ce,
            "has_both_pol": has_both_pol,
            "has_multi_ce": has_multi_ce,
        }


class IsoDiffV3(nn.Module):
    """End-to-end IsoDiff-v3: DualBackboneLatentCEExtractor + IsoDiffV3Arbitrator."""

    def __init__(self, forward_v5, forward_v45=None, cfg: IsoDiffV3Config | None = None):
        super().__init__()
        self.cfg = cfg or IsoDiffV3Config(use_fwd45=(forward_v45 is not None))
        self.extractor = DualBackboneLatentCEExtractor(
            forward_v5,
            forward_v45 if self.cfg.use_fwd45 else None,
            d_frag_emb=self.cfg.d_frag_emb,
            top_ions=self.cfg.top_ions,
            dropout=self.cfg.proj_dropout,
        )
        self.arbitrator = IsoDiffV3Arbitrator(self.cfg)

    def trainable_parameters(self):
        return (
            list(self.extractor.frag_proj.parameters())
            + list(self.extractor.atom_proj.parameters())
            + list(self.arbitrator.parameters())
        )

    def forward_ragged(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        hits: int,
        *,
        bag_mols: torch.Tensor,         # (B_o, K) int64
        bag_valid: torch.Tensor,        # (B_o, K) bool
        inst_owner: torch.Tensor,       # (S,) int64 in [0, B_o)
        inst_cand: torch.Tensor,        # (S,) int64 in [0, K)
        inst_group: torch.Tensor,       # (S,) int64 in [0, G)
        group_bag: torch.Tensor,        # (G,) int64 in [0, B_all)
        group_spec: torch.Tensor,       # (G,) int64
        group_real: torch.Tensor,       # (G,) bool
        bag_cand_valid: torch.Tensor,   # (B_all, K) bool
        gpeaks_cap: int,
        ce_drop_bag: torch.Tensor | None = None,  # (B_all,) bool optional bag-level CE-dropout mask
    ) -> dict[str, torch.Tensor]:
        dev = raw["n"].device
        S = shape.spectra
        B_o, K = bag_mols.shape
        B_all = bag_cand_valid.shape[0]
        de = self.cfg.d_frag_emb

        n_inst = raw["n"].long()[1]
        inst_valid = torch.arange(S, device=dev) < n_inst

        # Optional bag-level CE-dropout projected cleanly onto instances BEFORE frozen backbones!
        ce_drop_inst = None
        if ce_drop_bag is not None:
            G_tot = group_bag.shape[0]
            safe_g_all = inst_group.clamp(0, max(0, G_tot - 1))
            inst_bag = group_bag[safe_g_all].clamp(0, B_all - 1)
            ce_drop_inst = ce_drop_bag[inst_bag] & inst_valid & (inst_group < G_tot)

        # 1. Exact GPU pairwise WL structural diff
        pair_diff, row_pair_wl, _slot_na = compute_batch_pairwise_wl(
            raw, shape, bag_mols, bag_valid, inst_owner, inst_cand, inst_valid, atom_cap=self.cfg.atom_cap
        )

        # 2. Dual-backbone (Frozen Forward-v5 + 4-grid LCE + Frozen Forward-v4.5) extraction
        ev = self.extractor(
            raw, shape, hits, row_pair_wl=row_pair_wl, ce_drop_inst=ce_drop_inst, with_embeddings=True
        )

        # 3. Unique-subgraph difference embeddings
        sub_emb_o, sub_frac_o = compute_sub_diff_embeddings(
            ev["atom_h_tok"], ev["tok_mol"], ev["tok_kind"], bag_mols, bag_valid, pair_diff, shape.mols
        )
        if B_all == 2 * B_o:
            sub_diff_emb = sub_emb_o.repeat_interleave(2, dim=0)
            sub_diff_frac = sub_frac_o.repeat_interleave(2, dim=0)
        elif B_all == B_o:
            sub_diff_emb = sub_emb_o
            sub_diff_frac = sub_frac_o
        else:
            raise ValueError(f"Expected B_all in {{B_o, 2*B_o}}, got B_all={B_all}, B_o={B_o}")

        G_eff = max(int(group_real.sum().item()), 1)
        group_bag_e = group_bag[:G_eff]
        group_spec_e = group_spec[:G_eff]
        group_real_e = group_real[:G_eff]

        # 4. Scatter per-instance tensors into scan-group x candidate layout (G_eff, K, ...)
        real_i = inst_valid & (inst_group < G_eff)
        safe_g = torch.where(real_i, inst_group, torch.zeros_like(inst_group))
        safe_k = torch.where(real_i, inst_cand, torch.zeros_like(inst_cand))
        lin_gk = safe_g * K + safe_k

        def _scatter_gk(src: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
            tail = src.shape[1:]
            flat = src.new_full((G_eff * K, *tail), fill)
            flat[lin_gk[real_i]] = src[real_i]
            return flat.view(G_eff, K, *tail)

        def _scatter_g(src: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
            tail = src.shape[1:]
            out = src.new_full((G_eff, *tail), fill)
            out[safe_g[real_i]] = src[real_i]
            return out

        group_valid = torch.zeros((G_eff * K,), dtype=torch.bool, device=dev)
        group_valid[lin_gk[real_i]] = True
        group_valid = group_valid.view(G_eff, K) & group_real_e[:, None]

        spec_ll = _scatter_gk(ev["spec_ll"])
        bilateral_ll = _scatter_gk(ev["bilateral_ll"])
        bilat_5 = _scatter_gk(ev["bilat_5"])
        explained = _scatter_gk(ev["explained"])
        v45_spec_ll = _scatter_gk(ev["v45_spec_ll"])
        v45_bilat_ll = _scatter_gk(ev["v45_bilat_ll"])
        v45_explained = _scatter_gk(ev["v45_explained"])
        top_mz = _scatter_gk(ev["top_mz"])
        top_p = _scatter_gk(ev["top_p"])
        top_valid = _scatter_gk(ev["top_valid"], fill=False)
        top_u_pair = _scatter_gk(ev["top_u_pair"])
        top_e = _scatter_gk(ev["top_e"].float())

        spec_charge = _scatter_g(ev["spec_charge"])
        ce_vals = _scatter_g(ev["ce_vals"])
        ce_known = _scatter_g(ev["ce_known"], fill=False)
        has_ce_raw = _scatter_g(ev["has_ce_raw"], fill=False)
        ce_span_raw = _scatter_g(ev["ce_span_raw"])
        is_stepped = _scatter_g(ev["is_stepped"])
        ce_nat_mean = _scatter_g(ev["ce_nat_mean"], fill=35.0)
        breakdown_6 = _scatter_g(ev["breakdown_6"])
        scan_min_w = _scatter_g(ev["scan_min_w"])
        scan_conc = _scatter_g(ev["scan_conc"])
        prec_mz = _scatter_g(ev["precursor_mz"])

        # 5. Compute exact candidate-permutation-invariant Anchored Latent-CE posterior on GPU!
        lce = compute_anchored_latent_ce_gpu(
            bilat_5,
            group_valid,
            has_ce_raw,
            ce_nat_mean,
            p_native_ce=self.cfg.lce_p_native_ce,
            p_native_nan=self.cfg.lce_p_native_nan,
            beta=self.cfg.lce_beta,
        )
        scan_feat = build_v3_scan_features(
            ce_eff_post=lce["ce_eff_post"],
            ce_nat_mean=ce_nat_mean,
            q_ge=lce["q_ge"],
            q_ent=lce["q_ent"],
            ce_std_post=lce["ce_std_post"],
            has_ce_raw=has_ce_raw,
            ce_span_raw=ce_span_raw,
            is_stepped=is_stepped,
            spec_charge=spec_charge,
            prec_mz=prec_mz,
            scan_min_w=scan_min_w,
            scan_conc=scan_conc,
            breakdown_6=breakdown_6,
        )

        # 6. Align observed peaks across K candidates into compact (P_eff, K, ...)
        s_peaks = raw["s_peaks"].long()
        g_npk = torch.where(
            group_real_e, s_peaks[group_spec_e.clamp(0, shape.uspectra - 1)], torch.zeros_like(group_spec_e)
        )
        g_pk_start = torch.cumsum(g_npk, dim=0) - g_npk
        tot_gp = int(g_npk.sum().item())
        P_eff = max(min(tot_gp, gpeaks_cap), 1)

        inst_npk = torch.where(
            real_i, s_peaks[raw["i_spec"].long().clamp(0, shape.uspectra - 1)], torch.zeros_like(inst_group)
        )
        inst_pk_start = torch.cumsum(inst_npk, dim=0) - inst_npk

        peak_spec = ev["peak_spec"].long()
        Q = peak_spec.shape[0]
        pk_real_i = real_i[peak_spec.clamp(0, S - 1)]
        local_p = torch.arange(Q, device=dev) - inst_pk_start[peak_spec.clamp(0, S - 1)]
        pk_g = safe_g[peak_spec.clamp(0, S - 1)]
        pk_k = safe_k[peak_spec.clamp(0, S - 1)]
        dst_p = g_pk_start[pk_g] + local_p
        pk_ok = pk_real_i & (local_p >= 0) & (local_p < inst_npk[peak_spec.clamp(0, S - 1)]) & (dst_p < P_eff)
        src_idx = torch.nonzero(pk_ok, as_tuple=False).squeeze(-1)
        dp_idx = dst_p[src_idx]
        dk_idx = pk_k[src_idx]
        lin_pk = dp_idx * K + dk_idx

        gain = torch.zeros((P_eff * K,), dtype=torch.float32, device=dev)
        resp = torch.zeros((P_eff * K,), dtype=torch.float32, device=dev)
        supported = torch.zeros((P_eff * K,), dtype=torch.float32, device=dev)
        dmz_ppm = torch.zeros((P_eff * K,), dtype=torch.float32, device=dev)
        v45_gain = torch.zeros((P_eff * K,), dtype=torch.float32, device=dev)
        v45_resp = torch.zeros((P_eff * K,), dtype=torch.float32, device=dev)
        u_obs_pair = torch.zeros((P_eff * K, K, N_PAIR_WL_FEATURES), dtype=torch.float32, device=dev)
        e_obs = torch.zeros((P_eff * K, de), dtype=ev["e_obs"].dtype, device=dev)

        gain[lin_pk] = ev["gain"][src_idx]
        resp[lin_pk] = ev["resp"][src_idx]
        supported[lin_pk] = ev["supported"][src_idx]
        dmz_ppm[lin_pk] = ev["dmz_ppm"][src_idx]
        v45_gain[lin_pk] = ev["v45_gain"][src_idx]
        v45_resp[lin_pk] = ev["v45_resp"][src_idx]
        u_obs_pair[lin_pk] = ev["u_obs_pair"][src_idx]
        e_obs[lin_pk] = ev["e_obs"][src_idx]

        gpeak_group = torch.full((P_eff,), G_eff - 1, dtype=torch.int64, device=dev)
        gpeak_valid = torch.zeros((P_eff,), dtype=torch.bool, device=dev)
        peak_w = torch.zeros((P_eff,), dtype=torch.float32, device=dev)
        peak_mz = torch.zeros((P_eff,), dtype=torch.float32, device=dev)
        peak_noise = torch.zeros((P_eff,), dtype=torch.float32, device=dev)
        peak_feat = torch.zeros((P_eff, N_PEAK_FEATURES), dtype=torch.float32, device=dev)

        if tot_gp > 0:
            use_gp = min(tot_gp, P_eff)
            gpeak_group[:use_gp] = torch.repeat_interleave(torch.arange(G_eff, device=dev), g_npk)[:use_gp]
        gpeak_valid[dp_idx] = ev["peak_keep"][src_idx]
        peak_w[dp_idx] = ev["peak_w"][src_idx]
        peak_mz[dp_idx] = ev["peak_mz"][src_idx]
        peak_noise[dp_idx] = ev["noise"][src_idx]
        peak_feat[dp_idx] = ev["peak_feat"][src_idx].float()

        return self.arbitrator(
            group_bag=group_bag_e,
            group_valid=group_valid,
            group_real=group_real_e,
            n_bags=B_all,
            bag_cand_valid=bag_cand_valid,
            spec_ll=spec_ll,
            bilateral_ll=bilateral_ll,
            lce_bilat=lce["lce_bilat"],
            lce_resid=lce["lce_resid"],
            explained=explained,
            v45_spec_ll=v45_spec_ll,
            v45_bilat_ll=v45_bilat_ll,
            v45_explained=v45_explained,
            spec_charge=spec_charge,
            scan_feat=scan_feat,
            ce_vals=ce_vals,
            ce_known=ce_known,
            has_ce_raw=has_ce_raw,
            ce_nat_mean=ce_nat_mean,
            q_ge=lce["q_ge"],
            q_ent=lce["q_ent"],
            scan_min_w=scan_min_w,
            prec_mz=prec_mz,
            gpeak_group=gpeak_group,
            gpeak_valid=gpeak_valid,
            gain=gain.view(P_eff, K),
            resp=resp.view(P_eff, K),
            supported=supported.view(P_eff, K),
            dmz_ppm=dmz_ppm.view(P_eff, K),
            v45_gain=v45_gain.view(P_eff, K),
            v45_resp=v45_resp.view(P_eff, K),
            u_obs_pair=u_obs_pair.view(P_eff, K, K, N_PAIR_WL_FEATURES),
            e_obs=e_obs.view(P_eff, K, de).float(),
            peak_w=peak_w,
            peak_mz=peak_mz,
            peak_noise=peak_noise,
            peak_feat=peak_feat,
            top_mz=top_mz,
            top_p=top_p,
            top_valid=top_valid,
            top_u_pair=top_u_pair,
            top_e=top_e,
            sub_diff_emb=sub_diff_emb,
            sub_diff_frac=sub_diff_frac,
        )


def isodiff_v3_loss(
    out_right: dict[str, torch.Tensor],
    out_wrong: dict[str, torch.Tensor] | None,
    *,
    bag_valid: torch.Tensor,          # (B, K) bool
    positive: torch.Tensor,           # (B, K) bool
    donor_truth: torch.Tensor | None, # (B, K) bool
    use_recip: torch.Tensor | None,   # (B,) bool
    label_smoothing: float = 0.03,
) -> dict[str, torch.Tensor]:
    """Calibrated Dual-Backbone + 0%-CE Uncertainty-Aware Objective for IsoDiff-v3:
      1. Dual-backbone hard-blocker weighted pairwise BCE + margin on A_neural and A_total,
      2. Label-smoothed Top-8 listwise CE on delta_score and total scores,
      3. Reciprocal measured-partner flip loss,
      4. Margin-calibrated bag_spec_gate supervision (target in [0.50, 1.00] on matched bags,
         0.0 on foreign SwapGuard null bags, upweighted 1.35x on 0%-CE bags to prevent 0%-CE overconfidence!).
    """
    B, K = bag_valid.shape
    dev = bag_valid.device
    A_n = out_right["A_neural"]
    A_t = out_right["A_total"]
    d_sc = out_right["delta_score"]
    t_sc = out_right["scores"]
    gate_r = out_right["bag_spec_gate"]
    has_ce_r = out_right.get("bag_has_ce", torch.ones(B, dtype=torch.bool, device=dev))

    has_pos = positive.any(dim=1)
    has_neg = (bag_valid & ~positive).any(dim=1)
    comp = has_pos & has_neg

    t_idx = positive.float().argmax(dim=1)
    ar_b = torch.arange(B, device=dev)
    rival_mask = bag_valid & ~positive

    # Dual-backbone hard-blocker weights: emphasize rivals that score high on EITHER Forward-v5 LCE OR Forward-v4.5!
    ll_v5 = out_right["LL"].detach()
    ll_v45 = out_right.get("LL_v45", torch.zeros_like(ll_v5)).detach()
    ll_ref = 0.65 * ll_v5 + 0.35 * ll_v45
    ll_rivals = ll_ref.masked_fill(~rival_mask, -1e9)
    hard_w = torch.softmax(ll_rivals * 0.5, dim=1)
    n_riv = rival_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
    pair_w = torch.where(rival_mask, 0.4 / n_riv + 0.6 * hard_w, torch.zeros_like(hard_w))

    # 1. Direct pairwise BCE + margin on A_neural(t, j) and A_total(t, j)
    a_n_tj = A_n[ar_b, t_idx, :]
    a_t_tj = A_t[ar_b, t_idx, :]
    bce_n = (F.softplus(-a_n_tj) * pair_w).sum(dim=1)
    bce_t = (F.softplus(-a_t_tj) * pair_w).sum(dim=1)
    margin_n = (F.relu(0.75 - a_n_tj) * pair_w).sum(dim=1)
    denom_c = comp.float().sum().clamp_min(1.0)
    loss_pair_neural = (bce_n * comp.float()).sum() / denom_c
    loss_pair_total = (bce_t * comp.float()).sum() / denom_c
    loss_margin = (margin_n * comp.float()).sum() / denom_c

    # 2. Label-smoothed Top-8 listwise CE over valid slots
    def _valid_ls_ce(logits: torch.Tensor, target_idx: torch.Tensor, valid_m: torch.Tensor) -> torch.Tensor:
        masked = logits.masked_fill(~valid_m, -1e9)
        log_p = F.log_softmax(masked, dim=1)
        nll = -log_p[ar_b, target_idx]
        if label_smoothing <= 0.0:
            return nll
        nv = valid_m.float().sum(dim=1).clamp_min(1.0)
        unif_nll = -torch.where(valid_m, log_p, torch.zeros_like(log_p)).sum(dim=1) / nv
        return (1.0 - label_smoothing) * nll + label_smoothing * unif_nll

    loss_list_delta = (_valid_ls_ce(d_sc, t_idx, bag_valid) * comp.float()).sum() / denom_c
    loss_list_total = (_valid_ls_ce(t_sc, t_idx, bag_valid) * comp.float()).sum() / denom_c

    # 3. Mild scan-reliability L2
    loss_rel = 0.04 * out_right["rel_logit"].square().mean()

    # 4. Calibrated uncertainty / gate loss (1.35x emphasis on 0%-CE bags!)
    zero_ce_w = torch.where(has_ce_r, torch.ones_like(gate_r), torch.full_like(gate_r, 1.35))
    max_riv_d = d_sc.detach().masked_fill(~rival_mask, -1e9).amax(dim=1)
    margin_r = (d_sc.detach()[ar_b, t_idx] - max_riv_d).clamp(-6.0, 6.0)
    # Soft correctness-calibrated target in [0.50, 1.00]: crisp wins -> ~0.95, ambiguous -> ~0.55!
    y_gate_r = 0.50 + 0.50 * torch.sigmoid(margin_r)
    loss_gate = 0.45 * ((gate_r - y_gate_r).square() * zero_ce_w * comp.float()).sum() / denom_c

    loss_recip = torch.zeros((), device=dev)
    loss_foreign_null = torch.zeros((), device=dev)

    if out_wrong is not None and use_recip is not None:
        A_nw = out_wrong["A_neural"]
        A_tw = out_wrong["A_total"]
        sc_dw = out_wrong["delta_score"]
        sc_tw = out_wrong["scores"]
        gate_w = out_wrong["bag_spec_gate"]
        has_ce_w = out_wrong.get("bag_has_ce", has_ce_r)
        zero_ce_ww = torch.where(has_ce_w, torch.ones_like(gate_w), torch.full_like(gate_w, 1.35))

        if donor_truth is not None:
            rec_m = use_recip & donor_truth.any(dim=1) & (bag_valid & ~donor_truth).any(dim=1)
            if rec_m.any():
                p_idx = donor_truth.float().argmax(dim=1)
                rec_riv = bag_valid & ~donor_truth
                rec_n = rec_riv.float().sum(dim=1, keepdim=True).clamp_min(1.0)
                rec_w = torch.where(rec_riv, 1.0 / rec_n, torch.zeros_like(sc_dw))
                rec_w = rec_w + torch.where(positive & rec_riv, 1.0 / rec_n, torch.zeros_like(sc_dw))
                rec_w = rec_w / rec_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
                a_nw_pj = A_nw[ar_b, p_idx, :]
                a_tw_pj = A_tw[ar_b, p_idx, :]
                rec_bce = (F.softplus(-a_nw_pj) * rec_w).sum(dim=1) + (F.softplus(-a_tw_pj) * rec_w).sum(dim=1)
                rec_ce = _valid_ls_ce(sc_dw, p_idx, bag_valid) + _valid_ls_ce(sc_tw, p_idx, bag_valid)
                rd = rec_m.float().sum().clamp_min(1.0)
                loss_recip = ((0.5 * rec_bce + 0.5 * rec_ce) * rec_m.float()).sum() / rd
                max_riv_rec = sc_dw.detach().masked_fill(~rec_riv, -1e9).amax(dim=1)
                y_gate_rec = 0.50 + 0.50 * torch.sigmoid((sc_dw.detach()[ar_b, p_idx] - max_riv_rec).clamp(-6.0, 6.0))
                loss_gate = loss_gate + 0.25 * ((gate_w - y_gate_rec).square() * zero_ce_ww * rec_m.float()).sum() / rd

        for_m = (~use_recip) & comp
        if for_m.any():
            fd = for_m.float().sum().clamp_min(1.0)
            pair_off = (bag_valid[:, :, None] & bag_valid[:, None, :]) & ~torch.eye(K, dtype=torch.bool, device=dev)[None, :, :]
            pair_cnt = pair_off.float().sum(dim=(1, 2)).clamp_min(1.0)
            null_quad = (A_nw.square() * pair_off.float()).sum(dim=(1, 2)) / pair_cnt
            log_p_w = F.log_softmax(sc_dw.masked_fill(~bag_valid, -1e9), dim=1)
            n_val = bag_valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            kl_unif = -(torch.where(bag_valid, log_p_w, torch.zeros_like(log_p_w)).sum(dim=1) / n_val.squeeze(1) + n_val.squeeze(1).log())
            loss_foreign_null = ((2.5 * null_quad + 1.0 * kl_unif.clamp_min(0.0)) * zero_ce_ww * for_m.float()).sum() / fd
            loss_gate = loss_gate + 1.00 * (gate_w.square() * zero_ce_ww * for_m.float()).sum() / fd

    total = (
        0.55 * loss_pair_total
        + 0.45 * loss_pair_neural
        + 0.25 * loss_margin
        + 0.50 * loss_list_total
        + 0.35 * loss_list_delta
        + 0.80 * loss_recip
        + 1.00 * loss_foreign_null
        + loss_gate
        + loss_rel
    )
    return {
        "loss": total,
        "pair_total": loss_pair_total.detach(),
        "pair_neural": loss_pair_neural.detach(),
        "list_total": loss_list_total.detach(),
        "list_delta": loss_list_delta.detach(),
        "recip": loss_recip.detach(),
        "foreign_null": loss_foreign_null.detach(),
        "gate": loss_gate.detach(),
        "gate_r_mean": gate_r[comp].mean().detach() if comp.any() else torch.zeros((), device=dev),
        "gate_f_mean": (
            out_wrong["bag_spec_gate"][(~use_recip) & comp].mean().detach()
            if (out_wrong is not None and use_recip is not None and ((~use_recip) & comp).any())
            else torch.zeros((), device=dev)
        ),
    }


__all__ = [
    "IsoDiffV3",
    "IsoDiffV3Arbitrator",
    "IsoDiffV3Config",
    "isodiff_v3_loss",
]
