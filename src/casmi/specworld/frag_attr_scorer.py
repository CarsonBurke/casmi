"""FragAttrScorer v1: Candidate-Independent Fragment-Attributed Spectrum-to-Graph Scorer
with Signed Per-Atom & Per-Bond Structural Evidence.

Architectural & Mathematical Guarantees:
  1. Built ON TOP of pretrained `ForwardPhysicsV5` (`v5_10x_zeroce` + `v6b_9p6m_libopen2_zeroce`,
     plus clean plug-in hooks for `SpecUni v30`'s `forward_v5` / `fwd.mol`), reusing ONE exact
     FP64 `compact_match_exact` call across all CE grid nodes and both backbones.
  2. Candidate-Independent `ScanCEEncoder`:
     - Encodes each unique scan `S` strictly from `(peaks, precursor_mz, instrument, adduct, optional CE)`
       in deterministic FP32 (using deterministic `segment_pool` / `segment_amax`).
     - Outputs `q(e | S)` over `(15, 30, 45, 65) eV` (supervised when CE is known, trained with 50%
       bag-level CE dropout -> bit-exact `0.0 ULP` `CE=0.0 == CE=NaN` parity), per-peak embeddings
       `h_peak`, candidate-independent background/rearrangement logit residual `delta_bg_logit`,
       and candidate-independent scan reliability `scan_rel_logit`.
     - **0.0 ULP Slate-Addition Invariance:** Adding/removing unrelated DB decoys or GC writers from
       a candidate slate cannot alter `q(e | S)`, `score(S, m)`, `atom_ev(S, m)`, or `bond_ev(S, m)`.
  3. Fragment-Attributed Evidence Head (`FragAttrHead`):
     - Computes signed per-fragment evidence `delta_f(S, m)` combining:
       (a) Observed ion posterior responsibility vs learned candidate-independent background/rearrangement route,
       (b) Complementary neutral-loss (`precursor - ion` vs `M \\ f`) energy-consistent agreement,
       (c) `q(e | S)`-marginalized detectable-but-absent peak veto (`delta_f < 0`).
  4. Signed Per-Atom & Per-Bond Attribution Maps (`AtomBondAttrHead`):
     - Projects signed fragment evidence onto atoms (`M_atom^T delta_f`) and bonds
       (`M_bond_intact^T delta_f`, `M_bond_cut^T delta_f`, `M_bond_nl^T delta_f`), normalized by
       per-bond fragment coverage, followed by 2-layer zero-bias spectrum-gated graph message passing.
     - **Algebraic Zero-Spectrum Vanishing:** Every un-gated linear/activation path has `bias=False`
       and every term vanishes identically at `S = null` (zero peaks), guaranteeing:
           `score(null, m) == 0.0`, `atom_ev(null, m) == 0.0`, `bond_ev(null, m) == 0.0`
       algebraically (zero spectrum-independent structural prior by construction).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from casmi.data.domains import DOMAINS
from casmi.e2s.gpumatch import columns, expand, segments
from casmi.forward.data import ITEMS, N_PEAK_FEATURES
from casmi.forward.kinetics import peak_features as gpu_peak_features
from casmi.forward.model import INDEX_FIELDS, LOGIT_CAP, NOISE_GATE_BOUND, recorded_model
from casmi.forward.physics_v5 import (
    ForwardPhysicsV5,
    PhysicsV5Config,
    compute_breakdown_features,
    grass_safe_weights,
    safe_row_lse,
    segment_lse_1d,
    segment_lse_2d,
    spec_denoise_keep_mask,
)
from casmi.kernels.gather import gather as safe_gather
from casmi.kernels.gather import segment_amax, segment_pool
from casmi.kernels.item_presence import item_presence
from casmi.kernels.match_lik import (
    compact_match,
    compact_match_exact,
    match_likelihood,
)
from casmi.specworld.frag_attr_kernels import project_frag_to_atom_bond

CE_GRID_EV: tuple[float, ...] = (15.0, 30.0, 45.0, 65.0)
N_CE_GRID: int = len(CE_GRID_EV)


@dataclass(frozen=True)
class FragAttrConfig:
    d_peak: int = 64
    d_attr: int = 32
    d_frag_proj: int = 48
    n_peak_layers: int = 2
    n_gnn_layers: int = 1
    n_adducts: int = 22
    n_domains: int = len(DOMAINS)
    ce_grid: tuple[float, ...] = CE_GRID_EV
    dropout: float = 0.10
    use_v6b: bool = True
    unfreeze_v5_backbone: bool = False
    precursor_attr_weight: float = 0.05
    proj_chunk_pairs: int = 32768
    init_temp: float = 1.0


def load_forward_backbone(
    ckpt_path: Path | str,
    device: torch.device | str = "cpu",
    *,
    specuni_mol_ckpt: Path | str | None = None,
) -> ForwardPhysicsV5:
    """Load `ForwardPhysicsV5` from EITHER a standalone `ForwardPhysicsV5` checkpoint (`v5_10x_zeroce`,
    `v6b_9p6m_libopen2_zeroce`) OR a `SpecUni` (`v29`/`v30`) checkpoint containing `forward_v5.*`.

    Optionally swaps `model.mol` from `specuni_mol_ckpt` (clean plug-in hook for `SpecUni v30`'s adapted `fwd.mol`).
    """
    ck = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    if "weights" in ck and "config" in ck:
        cfg_d = ck["config"]
        m_cfg = cfg_d.get("model", cfg_d) if isinstance(cfg_d, dict) else cfg_d
        if isinstance(m_cfg, dict):
            valid_f = set(PhysicsV5Config.__dataclass_fields__.keys())
            clean_d = {k: v for k, v in recorded_model(m_cfg, PhysicsV5Config).items() if k in valid_f}
            cfg = PhysicsV5Config(**clean_d)
        else:
            cfg = m_cfg
        model = ForwardPhysicsV5(cfg)
        model.load_state_dict(ck["weights"], strict=True)
    elif "model" in ck and isinstance(ck["model"], dict):
        # SpecUni v29/v30 checkpoint containing `forward_v5.*`
        sd = ck["model"]
        fwd_sd = {k[len("forward_v5.") :]: v for k, v in sd.items() if k.startswith("forward_v5.")}
        if not fwd_sd:
            raise ValueError(f"Checkpoint {ckpt_path} has neither 'weights' nor 'forward_v5.*' keys")
        su_cfg = ck.get("config", {})
        fwd_cfg_dict = su_cfg.get("forward_v5_cfg") or su_cfg.get("fwd_cfg") or {}
        if fwd_cfg_dict:
            valid_f = set(PhysicsV5Config.__dataclass_fields__.keys())
            clean_d = {k: v for k, v in recorded_model(fwd_cfg_dict, PhysicsV5Config).items() if k in valid_f}
            cfg = PhysicsV5Config(**clean_d)
        else:
            # Infer standard v5_10x_zeroce PhysicsV5Config dimensions from state_dict
            d_model = int(fwd_sd["mol.ln.weight"].shape[0])
            d_pair = int(fwd_sd["frag_proj.weight"].shape[0])
            n_layers = max(
                (int(k.split(".")[2]) + 1 for k in fwd_sd if k.startswith("mol.layers.")),
                default=6,
            )
            frag_layers = max(
                (int(k.split(".")[2]) + 1 for k in fwd_sd if k.startswith("frag_blocks.")),
                default=2,
            )
            n_adducts = int(fwd_sd["base_cond.adduct.weight"].shape[0]) - 1
            cfg = PhysicsV5Config(
                d_model=d_model,
                n_layers=n_layers,
                n_heads=8 if d_model == 256 else max(1, d_model // 32),
                d_pair=d_pair,
                n_adducts=n_adducts,
                frag_layers=frag_layers,
                frag_heads=8 if d_pair == 256 else 4,
                frag_cascade=True,
                frag_cascade_dag="hybrid",
                denoise_mode="ABC",
                grass_tau=0.0005,
                censored_floor=False,
                absence_weight=0.20,
                energy_before_hidden=True,
                ce_noise_summary=True,
                ce_param_temp=4.0,
                no_ce_quadrature=True,
                learned_stepped_weights=True,
                use_latent_ce="latent_ce_net.0.weight" in fwd_sd,
            )
        model = ForwardPhysicsV5(cfg)
        model.load_state_dict(fwd_sd, strict=True)
    else:
        raise ValueError(f"Unrecognized ForwardPhysicsV5 checkpoint format at {ckpt_path}")

    if specuni_mol_ckpt is not None:
        plug_adapted_mol_encoder(model, specuni_mol_ckpt)

    return model.to(device)


def plug_adapted_mol_encoder(model: ForwardPhysicsV5, ckpt_path: Path | str) -> int:
    """Plug-in hook: load `fwd.mol` (`forward_v5.mol.*` or `mol.*`) weights from a `SpecUni v30`
    or `ForwardPhysicsV5` checkpoint into `model.mol`. Returns number of tensors loaded.
    """
    ck = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck.get("model", ck.get("weights", {}))
    mol_sd: dict[str, torch.Tensor] = {}
    for prefix in ("forward_v5.mol.", "mol."):
        for k, v in sd.items():
            if k.startswith(prefix):
                mol_sd[k[len(prefix) :]] = v
        if mol_sd:
            break
    if not mol_sd:
        raise ValueError(f"No mol encoder weights found in {ckpt_path}")
    model.mol.load_state_dict(mol_sd, strict=True)
    return len(mol_sd)


def compute_ce_soft_targets(
    ce: torch.Tensor,
    ce_grid: tuple[float, ...] = CE_GRID_EV,
    sigma_ev: float = 12.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build smooth Gaussian target distribution `y_ce (S, G)` over `ce_grid` for scans with known CE.

    Handles both single-CE and stepped-CE scans naturally by averaging Gaussians over all known CE slots.
    Returns `(y_ce (S, G), has_ce (S,) bool)`.
    """
    dev = ce.device
    known = torch.isfinite(ce) & (ce > 0.0)  # (S, MAX_CE)
    has_ce = known.any(dim=-1)
    grid = torch.tensor(ce_grid, dtype=torch.float32, device=dev)  # (G,)
    ce_safe = torch.where(known, ce.float().clamp(1.0, 180.0), torch.zeros_like(ce, dtype=torch.float32))
    # (S, MAX_CE, G)
    diff2 = (ce_safe[:, :, None] - grid[None, None, :]).square()
    gauss = torch.exp(-0.5 * diff2 / (sigma_ev * sigma_ev))
    gauss = torch.where(known[:, :, None], gauss, torch.zeros_like(gauss))
    y = gauss.sum(dim=1)  # (S, G)
    y_sum = y.sum(dim=-1, keepdim=True)
    uniform = torch.full_like(y, 1.0 / float(len(ce_grid)))
    y_norm = torch.where((y_sum > 1e-12) & has_ce[:, None], y / y_sum.clamp_min(1e-12), uniform)
    return y_norm, has_ce


class ScanCEEncoder(nn.Module):
    """Strictly Candidate-Independent Per-Scan CE & Peak Encoder.

    Runs in deterministic FP32 (`segment_pool` + `segment_amax`, zero atomic adds, zero cross-scan ops)
    so every scan's `q(e | S)`, `h_peak`, `delta_bg_logit`, and `scan_rel_logit` are **0.0 ULP invariant**
    to batch composition and to adding/removing unrelated candidates.
    """

    def __init__(self, cfg: FragAttrConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_peak
        n_g = len(cfg.ce_grid)
        self.register_buffer("ce_grid", torch.tensor(cfg.ce_grid, dtype=torch.float32), persistent=False)

        self.adduct_emb = nn.Embedding(cfg.n_adducts + 1, d)
        self.domain_emb = nn.Embedding(cfg.n_domains + 1, d)
        self.mode_emb = nn.Embedding(2, d)
        # Condition features: [has_ce, ce_mean/100, ce_lo/100, ce_hi/100, n_ce/4, pmz/500, log(pmz/300), breakdown(9)] = 16
        self.cond_mlp = nn.Sequential(
            nn.Linear(16, d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # Peak input: [native14 (14), log_w_safe (1), w_safe (1), nl_frac (1), has_ce (1)] = 18
        self.peak_in = nn.Linear(N_PEAK_FEATURES + 4, d)
        self.peak_cond_in = nn.Linear(d, d)
        self.peak_norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(cfg.n_peak_layers))
        self.peak_mlps = nn.ModuleList(
            nn.Sequential(
                nn.Linear(3 * d, 2 * d),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(2 * d, d),
            )
            for _ in range(cfg.n_peak_layers)
        )
        self.peak_ln = nn.LayerNorm(d)

        # Heads (all strictly from scan + peaks alone!)
        # 1) CE distribution over {15, 30, 45, 65} eV: reads [h_scan_mean, h_scan_max, cond, breakdown(9), ce_raw(5)]
        self.ce_head = nn.Sequential(
            nn.Linear(3 * d + 14, d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, n_g),
        )
        # 2) Candidate-independent background/rearrangement logit residual per peak (zero-init -> 0 at step 0)
        self.bg_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )
        nn.init.zeros_(self.bg_head[-1].weight)
        nn.init.zeros_(self.bg_head[-1].bias)

        # 3) Candidate-independent scan quality / reliability logit (zero-init -> uniform scan weights at step 0)
        self.rel_head = nn.Sequential(
            nn.Linear(3 * d + 14, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )
        nn.init.zeros_(self.rel_head[-1].weight)
        nn.init.zeros_(self.rel_head[-1].bias)

    def forward(
        self,
        *,
        up_mz: torch.Tensor,          # (Pu,) float64
        up_w_safe: torch.Tensor,      # (Pu,) float32 (already denoised & grass-safe, 0 where invalid)
        up_feat: torch.Tensor,        # (Pu, 14) float32
        up_spec: torch.Tensor,        # (Pu,) int64 in [0, Su] (Su = pad)
        up_valid: torch.Tensor,       # (Pu,) bool (includes peak_keep)
        u_pmz: torch.Tensor,          # (Su,) float64
        u_charge: torch.Tensor,       # (Su,) int64
        u_adduct: torch.Tensor,       # (Su,) int64
        u_domain: torch.Tensor,       # (Su,) int64
        u_ce: torch.Tensor,           # (Su, MAX_CE) float32 (already CE-dropped if training!)
        u_valid: torch.Tensor,        # (Su,) bool
    ) -> dict[str, torch.Tensor]:
        dev = up_w_safe.device
        Su = u_pmz.shape[0]
        Pu = up_w_safe.shape[0]

        with torch.autocast(dev.type, enabled=False):
            # Strict deterministic FP32 for exact 0.0 ULP candidate-independence!
            # Sanitize ALL padded/invalid inputs BEFORE any arithmetic (clamp does NOT clear NaNs!).
            u_val = u_valid.bool()
            pmz_f = torch.where(
                u_val & torch.isfinite(u_pmz) & (u_pmz > 0.0),
                u_pmz.float(),
                torch.full((Su,), 300.0, dtype=torch.float32, device=dev),
            ).clamp(min=50.0)
            pv = (
                up_valid.bool()
                & (up_spec >= 0)
                & (up_spec < Su)
                & torch.isfinite(up_w_safe)
                & (up_w_safe > 0.0)
                & torch.isfinite(up_mz)
            )
            ps_clamped = up_spec.long().clamp(0, max(0, Su - 1))
            w_clean = torch.where(pv, up_w_safe.float(), torch.zeros_like(up_w_safe, dtype=torch.float32))
            mz_clean = torch.where(pv, up_mz.float(), torch.zeros_like(up_mz, dtype=torch.float32))

            # Scan-level peak mass & algebraic zero-spectrum indicator
            if Pu > 0:
                scan_w_sum = segment_pool(w_clean[:, None], ps_clamped, Su, presorted=True)[:, 0]
                scan_pk_cnt = segment_pool(pv.float()[:, None], ps_clamped, Su, presorted=True)[:, 0]
            else:
                scan_w_sum = torch.zeros(Su, dtype=torch.float32, device=dev)
                scan_pk_cnt = torch.zeros(Su, dtype=torch.float32, device=dev)
            has_peaks = (scan_w_sum > 0.0) & u_val

            # Candidate-blind breakdown physics (Su, 9)
            if Pu > 0:
                breakdown = compute_breakdown_features(
                    mz_clean.double(),
                    w_clean,
                    pv,
                    ps_clamped,
                    pmz_f.double(),
                    u_charge,
                    presorted=True,
                )
            else:
                breakdown = torch.zeros((Su, 9), dtype=torch.float32, device=dev)
            breakdown = torch.where(
                has_peaks[:, None] & torch.isfinite(breakdown), breakdown, torch.zeros_like(breakdown)
            )

            # Strictly CE=0.0 == CE=NaN safe CE summary features
            known = u_val[:, None] & torch.isfinite(u_ce) & (u_ce > 0.0)
            n_ce = known.sum(dim=-1)
            has_ce = (n_ce > 0).float()
            ce_vals = torch.where(known, u_ce.float().clamp(1.0, 200.0), torch.zeros_like(u_ce, dtype=torch.float32))
            ce_mean = ce_vals.sum(dim=-1) / n_ce.clamp_min(1).float() * has_ce
            ce_lo = torch.where(known, u_ce.float(), torch.full_like(u_ce, 1e4)).amin(dim=-1) * has_ce
            ce_hi = torch.where(known, u_ce.float(), torch.full_like(u_ce, -1e4)).amax(dim=-1) * has_ce
            ce_feats_5 = torch.stack(
                (has_ce, ce_mean / 100.0, ce_lo / 100.0, ce_hi / 100.0, n_ce.float() / 4.0),
                dim=-1,
            )

            cond_raw = torch.cat(
                (
                    ce_feats_5,
                    (pmz_f / 500.0)[:, None],
                    torch.log(pmz_f / 300.0)[:, None],
                    breakdown,
                ),
                dim=-1,
            )  # (Su, 16)
            aid = torch.where(u_val, u_adduct.long(), torch.zeros_like(u_adduct, dtype=torch.long)).clamp(0, self.cfg.n_adducts)
            did = torch.where(u_val, u_domain.long(), torch.zeros_like(u_domain, dtype=torch.long)).clamp(0, self.cfg.n_domains)
            mid = (u_charge > 0).long()
            cond = (
                self.cond_mlp(cond_raw)
                + self.adduct_emb(aid)
                + self.domain_emb(did)
                + self.mode_emb(mid)
            )
            cond = torch.where(u_val[:, None], cond, torch.zeros_like(cond))

            if Pu > 0:
                pmz_pk = safe_gather(pmz_f[:, None], ps_clamped, presorted=True)[:, 0]
                nl_frac = torch.where(pv, ((pmz_pk - mz_clean) / pmz_pk).clamp(-0.5, 1.5), torch.zeros_like(mz_clean))
                log_w = torch.where(pv, torch.log(w_clean.clamp_min(1e-6)) / 6.0, torch.zeros_like(w_clean))
                has_ce_pk = safe_gather(has_ce[:, None], ps_clamped, presorted=True)[:, 0]
                up_feat_clean = torch.where(
                    pv[:, None] & torch.isfinite(up_feat), up_feat.float(), torch.zeros_like(up_feat, dtype=torch.float32)
                )
                pk_in = torch.cat(
                    (
                        up_feat_clean,
                        log_w[:, None],
                        w_clean[:, None],
                        nl_frac[:, None],
                        (has_ce_pk * pv.float())[:, None],
                    ),
                    dim=-1,
                )
                h = self.peak_in(pk_in) + safe_gather(self.peak_cond_in(cond), ps_clamped, presorted=True)
                h = torch.where(pv[:, None], h, torch.zeros_like(h))

                cnt_safe = scan_pk_cnt.clamp_min(1.0)[:, None]
                for norm, mlp in zip(self.peak_norms, self.peak_mlps, strict=True):
                    x = torch.where(pv[:, None], norm(h), torch.zeros_like(h))
                    mean_s = segment_pool(x, ps_clamped, Su, presorted=True) / cnt_safe
                    x_top = torch.where(pv[:, None], x, torch.full_like(x, -1e9))
                    max_s = segment_amax(x_top, ps_clamped, Su)
                    max_s = torch.where(has_peaks[:, None] & (max_s > -1e8), max_s, torch.zeros_like(max_s))
                    upd = mlp(
                        torch.cat(
                            (
                                x,
                                safe_gather(mean_s, ps_clamped, presorted=True),
                                safe_gather(max_s, ps_clamped, presorted=True),
                            ),
                            dim=-1,
                        )
                    )
                    h = torch.where(pv[:, None], h + upd, torch.zeros_like(h))

                h_peak = torch.where(pv[:, None], self.peak_ln(h), torch.zeros_like(h))
                # Weighted mean & max pool over peaks per scan (zero when S = null!)
                w_norm = w_clean / safe_gather(scan_w_sum.clamp_min(1e-8)[:, None], ps_clamped, presorted=True)[:, 0]
                h_scan_mean = segment_pool(h_peak * w_norm[:, None], ps_clamped, Su, presorted=True)
                hp_top = torch.where(pv[:, None], h_peak, torch.full_like(h_peak, -1e9))
                h_scan_max = segment_amax(hp_top, ps_clamped, Su)
                h_scan_max = torch.where(has_peaks[:, None] & (h_scan_max > -1e8), h_scan_max, torch.zeros_like(h_scan_max))
                delta_bg_logit = 3.0 * torch.tanh(self.bg_head(h_peak).squeeze(-1) / 3.0)
                delta_bg_logit = torch.where(pv, delta_bg_logit, torch.zeros_like(delta_bg_logit))
            else:
                h_peak = torch.zeros((0, self.cfg.d_peak), dtype=torch.float32, device=dev)
                h_scan_mean = torch.zeros((Su, self.cfg.d_peak), dtype=torch.float32, device=dev)
                h_scan_max = torch.zeros((Su, self.cfg.d_peak), dtype=torch.float32, device=dev)
                delta_bg_logit = torch.zeros((0,), dtype=torch.float32, device=dev)

            scan_ctx = torch.cat((h_scan_mean, h_scan_max, cond, breakdown, ce_feats_5), dim=-1)
            q_ce_logits = self.ce_head(scan_ctx)
            q_ce = F.softmax(q_ce_logits, dim=-1)
            log_q_ce = F.log_softmax(q_ce_logits, dim=-1)
            scan_rel_logit = 3.0 * torch.tanh(self.rel_head(scan_ctx).squeeze(-1) / 3.0)
            scan_rel_logit = torch.where(has_peaks, scan_rel_logit, torch.full_like(scan_rel_logit, -1e9))

            return {
                "q_ce_logits": q_ce_logits,
                "q_ce": q_ce,
                "log_q_ce": log_q_ce,
                "h_peak": h_peak,
                "delta_bg_logit": delta_bg_logit,
                "scan_rel_logit": scan_rel_logit,
                "has_peaks": has_peaks,
                "scan_w_sum": scan_w_sum,
                "breakdown": breakdown,
            }


def _safe_segment_lse_1d(
    src_fin: torch.Tensor,
    valid: torch.Tensor,
    idx: torch.Tensor,
    size: int,
    *,
    presorted: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """NaN-proof segmented logsumexp taking strictly FINITE `src_fin` + bool `valid`.

    Never creates `-inf - (-inf)` in forward or backward! Returns `(lse_safe (size,), has_any (size,) bool)`
    where `lse_safe` is `0.0` wherever `~has_any`.
    """
    neg_big = torch.full_like(src_fin, -1e9)
    m_raw = segment_amax(torch.where(valid, src_fin, neg_big), idx, size)
    has_m = m_raw > -5e8
    m_safe = torch.where(has_m, m_raw, torch.zeros_like(m_raw)).detach()
    shifted = torch.where(valid, (src_fin - m_safe[idx]).clamp(-40.0, 0.0), torch.zeros_like(src_fin))
    exp_v = torch.where(valid, torch.exp(shifted), torch.zeros_like(src_fin))
    s = segment_pool(exp_v[:, None], idx, size, presorted=presorted)[:, 0]
    has = has_m & (s > 0.0)
    lse = torch.where(has, torch.log(s.clamp_min(1e-30)) + m_safe, torch.zeros_like(s))
    return lse, has


def _bit_test_128(lo: torch.Tensor, hi: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Test whether bit `idx` (`0 <= idx < 128`) is set in `(lo, hi)` (int64 bitmasks).
    `lo, hi`: `(..., 1)` or broadcastable to `idx`; returns bool tensor of broadcasted shape.
    """
    word = torch.where(idx < 64, lo, hi)
    return (((word >> (idx & 63)) & 1) == 1) & (idx >= 0) & (idx < 128)


class ZeroBiasGraphAttrBlock(nn.Module):
    """Single zero-bias spectrum-gated atom-bond message passing layer.

    Every linear map has `bias=False` and every nonlinearity maps `0 -> 0` (`SiLU(0) = 0`),
    while structural context enters strictly through multiplicative gates `g in (0, 1)`.
    Therefore `(h_a == 0, h_b == 0) => (h_a' == 0, h_b' == 0)` ALGEBRAICALLY (exact 0.0).
    """

    def __init__(self, d: int):
        super().__init__()
        self.w_be = nn.Linear(d, d, bias=False)
        self.w_aa = nn.Linear(d, d, bias=False)
        self.w_ba = nn.Linear(d, d, bias=False)
        self.w_bb = nn.Linear(d, d, bias=False)
        self.w_ab = nn.Linear(d, d, bias=False)

    def forward(
        self,
        h_a: torch.Tensor,          # (S, A, d)
        h_b: torch.Tensor,          # (S, B, d)
        g_a: torch.Tensor,          # (S, A, d) multiplicative structural gate in (0, 1)
        g_b: torch.Tensor,          # (S, B, d) multiplicative structural gate in (0, 1)
        bu: torch.Tensor,           # (S, B) int64 in [0, A)
        bv: torch.Tensor,           # (S, B) int64 in [0, A)
        atom_mask: torch.Tensor,    # (S, A) bool
        bond_mask: torch.Tensor,    # (S, B) bool
        inv_sqrt_deg: torch.Tensor, # (S, A, 1) float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        S, A, d = h_a.shape
        bm_f = bond_mask[:, :, None].to(h_b.dtype)
        am_f = atom_mask[:, :, None].to(h_a.dtype)

        # 1) Bond -> incident atom message passing (zero-bias, degree-normalized)
        m_b = (g_b * F.silu(self.w_be(h_b))) * bm_f  # (S, B, d)
        agg = torch.zeros_like(h_a)
        agg.scatter_add_(1, bu[:, :, None].expand(-1, -1, d), m_b)
        agg.scatter_add_(1, bv[:, :, None].expand(-1, -1, d), m_b)
        agg = agg * inv_sqrt_deg.to(h_a.dtype)
        h_a_new = (h_a + g_a * F.silu(self.w_aa(h_a) + self.w_ba(agg))) * am_f

        # 2) Updated endpoint atoms -> bond message passing (zero-bias)
        ha_u = torch.gather(h_a_new, 1, bu[:, :, None].expand(-1, -1, d))
        ha_v = torch.gather(h_a_new, 1, bv[:, :, None].expand(-1, -1, d))
        h_b_new = (h_b + g_b * F.silu(self.w_bb(h_b) + self.w_ab(ha_u + ha_v))) * bm_f
        return h_a_new, h_b_new


class FragAttrScorer(nn.Module):
    """Fragment-Attributed Spectrum-to-Graph Scorer + Signed Per-Atom/Per-Bond Attribution.

    Extends `ForwardPhysicsV5` (`v5` + optional `v6b`) with:
      - Candidate-independent `ScanCEEncoder` (`q(e | S)`, `h_peak`, `delta_bg_logit`, `scan_rel_logit`)
      - Fragment-attributed observed / neutral-loss / absent-peak / background evidence (`delta_f`)
      - Exact fragment-to-atom (`M_atom^T`) & fragment-to-bond (`M_bond_intact^T`, `M_bond_cut^T`,
        `M_bond_nl^T`) projections + zero-bias spectrum-gated graph refinement (`atom_ev[v]`, `bond_ev[e]`).
    """

    def __init__(
        self,
        cfg: FragAttrConfig,
        forward_v5: ForwardPhysicsV5,
        forward_v6b: ForwardPhysicsV5 | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.forward_v5 = forward_v5
        self.forward_v6b = forward_v6b

        # Freeze / gently unfreeze policy
        if not cfg.unfreeze_v5_backbone:
            self.forward_v5.eval().requires_grad_(False)
        else:
            # Keep observation calibration & noise gate anchored; gently unfreeze molecule + fragment cascade
            self.forward_v5.requires_grad_(True)
            self.forward_v5.obs.requires_grad_(False)
            self.forward_v5.peak_noise.requires_grad_(False)
        if self.forward_v6b is not None:
            self.forward_v6b.eval().requires_grad_(False)

        d_mol = int(forward_v5.cfg.d_model)
        d_pair = int(forward_v5.cfg.d_pair)
        dp = cfg.d_peak
        df = cfg.d_frag_proj
        da = cfg.d_attr
        n_g = len(cfg.ce_grid)

        # 1. Candidate-independent per-scan CE & peak encoder
        self.scan_ce_enc = ScanCEEncoder(cfg)

        # 2. Fragment-peak cross-compatibility projections (used ONLY multiplied by w_p * gamma_e!)
        self.peak_match_proj = nn.Linear(dp, df, bias=False)
        self.frag_match_proj = nn.Sequential(
            nn.LayerNorm(d_pair),
            nn.Linear(d_pair, df),
        )

        # 3. Observed-ion & neutral-loss edge modulation heads (strictly gated by w_p * gamma_e!)
        # Edge features (14-d):
        #   [dmz_z2, lp5/10, lp6/10, (lp5-lp6)/5, peak_resp, edge_share, peak_gain/5,
        #    nl_frac, h_shift/3, n_water/2, is_carrier, log_w/6, pk_frag_sim, has_v6b]
        self.edge_obs_mlp = nn.Sequential(
            nn.Linear(14, 32),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(32, 2),  # [obs_mult_raw, nl_mod_raw]
        )
        nn.init.zeros_(self.edge_obs_mlp[-1].weight)
        nn.init.zeros_(self.edge_obs_mlp[-1].bias)

        # 4. Absent-peak modulation head (strictly gated by has_peaks * p_hat_absent!)
        # Row absent features: [mass_frac, log_p5_abs/10, log_p6_abs/10, abs_diff, q_ce (n_g)] = 4 + n_g
        self.row_abs_mlp = nn.Sequential(
            nn.Linear(4 + n_g, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.row_abs_mlp[-1].weight)
        nn.init.zeros_(self.row_abs_mlp[-1].bias)

        # 5. Per-fragment specificity gate & scalar evidence weights (obs > 0, nl signed, abs > 0 subtracted)
        # Features (4-d): [cuts/3, frag_atom_frac, row_m_frac, log_alpha/5] -> softplus gate in (0, inf)
        # Strictly multiplies delta_*_p (which are exact 0.0 at S = null) -> preserves algebraic 0.0 vanishing!
        self.frag_spec_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.SiLU(),
            nn.Linear(16, 2),  # [obs_spec_gate, abs_spec_gate]
        )
        nn.init.zeros_(self.frag_spec_mlp[-1].weight)
        nn.init.zeros_(self.frag_spec_mlp[-1].bias)
        self.w_delta_obs_raw = nn.Parameter(torch.tensor(0.0))   # softplus(0) = 0.693
        self.w_delta_nl = nn.Parameter(torch.tensor(0.25))
        self.w_delta_abs_raw = nn.Parameter(torch.tensor(0.0))   # softplus(0) = 0.693

        # 6. Atom & Bond attribution projection + zero-bias spectrum-gated graph refinement
        # Atom raw channels (4): [in_obs, in_abs, in_nl, out_nl] -> all exact 0 at S=null!
        # Bond raw channels (5): [intact_obs, intact_abs, cut_obs, cut_abs, nl_obs] -> all exact 0 at S=null!
        self.atom_ev_in = nn.Linear(4, da, bias=False)
        self.bond_ev_in = nn.Linear(5, da, bias=False)

        # Structural multiplicative gates (ONLY multiply zero-at-null evidence!)
        self.atom_gate_mlp = nn.Sequential(
            nn.LayerNorm(d_mol),
            nn.Linear(d_mol, da),
        )
        self.bond_feat_emb = nn.ModuleList(nn.Embedding(v, 16) for v in (5, 2, 2))
        self.bond_gate_mlp = nn.Sequential(
            nn.LayerNorm(2 * d_mol + 16),
            nn.Linear(2 * d_mol + 16, da),
        )

        self.gnn_blocks = nn.ModuleList(ZeroBiasGraphAttrBlock(da) for _ in range(cfg.n_gnn_layers))
        self.atom_ev_out = nn.Linear(da, 1, bias=False)
        self.bond_ev_out = nn.Linear(da, 1, bias=False)
        # Zero-init GNN residual heads + bounded scale so 1-hop GNN refines local physics without smearing!
        nn.init.zeros_(self.atom_ev_out.weight)
        nn.init.zeros_(self.bond_ev_out.weight)
        self.gnn_atom_scale_raw = nn.Parameter(torch.tensor(-2.0))
        self.gnn_bond_scale_raw = nn.Parameter(torch.tensor(-2.0))
        # Positive-softplus direct physics weights on intact/cut channels + signed neutral-loss channel!
        # Atom channels: [in_obs (+), in_abs (<=0), in_nl (signed), out_nl (signed)]
        self.raw_atom_pos_raw = nn.Parameter(torch.tensor([0.6, 0.5]))
        self.raw_atom_nl_w = nn.Parameter(torch.tensor([0.2, -0.3]))
        # Bond channels: [intact_obs (+), intact_abs (<=0), cut_obs (+), cut_abs (<=0)] + signed [nl_obs]
        # Inside a matched ion (`intact_obs`) = positive; outside (`nl_obs`) starts negative (unobserved loss)
        # and `edge_obs_mlp`'s signed `nl_mod` distinguishes diagnostic vs unverified neutral losses!
        self.raw_bond_pos_raw = nn.Parameter(torch.tensor([0.8, 0.6, -0.6, -1.0]))
        self.raw_bond_nl_w = nn.Parameter(torch.tensor(-0.4))

        # 7. Final scalar score readout (strictly zero-bias -> exact 0.0 at S=null!)
        # Backbone physics anchors (positive softplus slopes, initialized near 0.5 each)
        self.alpha_v5_raw = nn.Parameter(torch.tensor(0.0))
        self.alpha_v6b_raw = nn.Parameter(torch.tensor(0.0 if cfg.use_v6b else -4.0))
        # Physics-sign-constrained fragment/atom/bond summary weights (zero-bias -> exact 0.0 at S=null!):
        #   7 positive softplus slopes on [sum_obs, sum_abs, -bg_share, mean_atom_ev, mean_bond_ev,
        #   -neg_bond_tail, -neg_atom_tail] + 1 signed slope on sum_nl.
        self.score_pos_raw = nn.Parameter(torch.tensor([-1.5, -1.5, -2.0, -2.5, -2.5, -2.0, -2.5]))
        self.score_nl_w = nn.Parameter(torch.tensor(0.05))

        # Decoupled learnable temperature for contrastive listwise / reciprocal loss
        # (prevents Forward-v5 contrastive-v1's unscaled emission blowup!)
        self.log_temp = nn.Parameter(torch.tensor(math.log(max(cfg.init_temp, 0.1))))

    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temp.clamp(-2.5, 2.5))

    def train(self, mode: bool = True) -> FragAttrScorer:
        super().train(mode)
        if not self.cfg.unfreeze_v5_backbone:
            self.forward_v5.eval()
        else:
            self.forward_v5.obs.eval()
            self.forward_v5.peak_noise.eval()
        if self.forward_v6b is not None:
            self.forward_v6b.eval()
        return self

    def _eval_backbone_4grid(
        self,
        model: ForwardPhysicsV5,
        indexed: dict[str, torch.Tensor],
        full: dict[str, torch.Tensor],
        full_ws: dict[str, torch.Tensor],
        pre_match,
        iv: torch.Tensor,
        present_bits: torch.Tensor,
        w_safe: torch.Tensor,
        peak_keep: torch.Tensor,
        f_obs: torch.Tensor,
        q_inst: torch.Tensor,          # (S, 4) float32 candidate-independent CE posterior
        log_q_inst: torch.Tensor,      # (S, 4) float32
        has_peaks_inst: torch.Tensor,  # (S,) bool
        eff_edges: int,
        eff_hits: int,
        *,
        allow_grad: bool = False,
        capture_atoms: bool = False,
        compute_native_gen: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run one `ForwardPhysicsV5` trunk ONCE + tiled batched-4 CE grid `{15, 30, 45, 65} eV`.

        Eliminates 4x serial energy/reduction/likelihood passes per backbone:
          1. Tiled batched-G=4 BF16 energy GEMM (`tile_p = 65536`, peak temp <= 100 MB, 4x wider GEMM!)
          2. ONE `segment_lse_2d` across all `(G * ITEMS)` columns (`4x` fewer launches!)
          3. ONE `combine_energies_and_observe(..., live=live_G, log_pi=log_q_inst)` OUTSIDE frozen `no_grad()`
             -> exact `q(e | S)`-marginalized `log_p_q` with smooth gradients into `ScanCEEncoder`!
          4. ONE `noise_logits` (conditioned on expected CE under `q(e|S)`) + ONE `match_likelihood`!
        """
        dev = indexed["row_spec"].device
        R = indexed["row_spec"].shape[0]
        S = indexed["spec_valid"].shape[0]
        P = indexed["pair_row"].shape[0]
        G_len = len(self.cfg.ce_grid)
        row_spec = indexed["row_spec"]
        pair_row = indexed["pair_row"]
        pair_spec = row_spec[pair_row]
        spec_v = full["spec_valid"] & has_peaks_inst
        denoise_on = model.cfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")

        ctx = torch.enable_grad() if allow_grad else torch.no_grad()
        with ctx:
            captured: list[torch.Tensor] = []
            hook = None
            if capture_atoms:
                def _grab_mol(_mod, _inp, out):
                    captured.append(out[0])
                hook = model.mol.register_forward_hook(_grab_mol)
            try:
                frag, glob = model.fragment_states(indexed)
            finally:
                if hook is not None:
                    hook.remove()
            atom_h_tok = None
            if capture_atoms and captured:
                tok_is_atom = indexed["tok_kind"] == 2
                atom_h_tok = captured[0] * tok_is_atom[:, None].to(captured[0].dtype)

            with torch.autocast(dev.type, enabled=False):
                cond_base = model.base_cond(indexed["adduct_id"], indexed["mode"], indexed["precursor_mz"])
                gamma_base, beta_base = model.film(cond_base).chunk(2, dim=-1)
                trans = model.obs.transmission(
                    full["row_mass"], full["spec_pmz"], full["row_spec"], full["domain_id"], presorted=True
                )
                ce_grid_vec = torch.tensor(self.cfg.ce_grid, dtype=torch.float32, device=dev).view(G_len, 1)
                has_g = torch.ones((G_len,), dtype=torch.float32, device=dev)
                ge_all, be_all = model.energy_cond(ce_grid_vec, has_g)  # (G, 1, d_pair)
                off_c = model.obs.offset_ppm.float().contiguous()
                lsp_c = model.obs.log_sigma_ppm.float().contiguous()
                lsa_c = model.obs.log_sigma_abs.float().contiguous()

            projected = model.frag_proj(frag)
            if model.cfg.frag_layers:
                projected = model.fragment_context(projected, indexed, glob)
            pair_x = projected[indexed["pair_frag"]]
            h_pair = pair_x * (1.0 + torch.tanh(gamma_base[pair_spec].to(pair_x.dtype))) + beta_base[pair_spec].to(pair_x.dtype)
            h_in = h_pair if model.cfg.energy_before_hidden else model.item_hidden_pre(h_pair)

            # Tiled batched-G energy projection: peak activation <= 4 * 65536 * d_pair, zero [4, P, d_pair] blowup!
            ge_s = (1.0 + torch.tanh(ge_all[:, 0, :])).to(h_in.dtype)  # (G, d_pair)
            be_s = be_all[:, 0, :].to(h_in.dtype)                     # (G, d_pair)
            tile_p = 65_536
            cap_chunks: list[torch.Tensor] = []
            ps_chunks: list[torch.Tensor] = []
            for p0 in range(0, P, tile_p):
                p1 = min(P, p0 + tile_p)
                ht = h_in[p0:p1]  # (T, d_pair)
                # (T, G, d_pair) -> single batched Tensor Core GEMM across all G=4 CE nodes!
                hg = ht[:, None, :] * ge_s[None, :, :] + be_s[None, :, :]
                if model.cfg.energy_before_hidden:
                    hg = model.item_hidden_pre(hg)
                raw_lg = model.item_out(hg).float()  # (T, G, ITEMS)
                cap_t = LOGIT_CAP * torch.tanh(raw_lg / LOGIT_CAP)
                ps_chunks.append(cap_t.amax(dim=-1))                # (T, G)
                cap_chunks.append(cap_t.reshape(p1 - p0, G_len * ITEMS))

            cap_flat = cap_chunks[0] if len(cap_chunks) == 1 else torch.cat(cap_chunks, dim=0)
            ps_grid = ps_chunks[0] if len(ps_chunks) == 1 else torch.cat(ps_chunks, dim=0)  # (P, G)

            with torch.autocast(dev.type, enabled=False):
                # ONE batched segment_lse_2d across all G=4 CE nodes (4x fewer kernel launches!)
                rl_all = (
                    segment_lse_2d(cap_flat, pair_row, R, presorted=True, all_finite=True)
                    .view(R, G_len, ITEMS)
                    .permute(1, 0, 2)
                    .contiguous()
                )  # (G, R, ITEMS)

            # Optional anchored native generative bilateral LL (used ONLY on truth scans in Arm 2!)
            j_col = torch.arange(ITEMS, device=dev)
            floor_v = model.cfg.absence_floor_nats
            floor_shift = math.log1p(math.exp(floor_v))
            floor_t = torch.full((S,), floor_v, dtype=torch.float32, device=dev)
            native_bilat = None
            if compute_native_gen:
                with torch.autocast(dev.type, enabled=False):
                    ce_eff_n, live_n, log_pi_n, has_ce_n = model.obs.calibrate_ce(
                        indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
                    )
                    ce_eff_n, log_pi_n, _ = model.apply_latent_ce(
                        ce_eff_n,
                        log_pi_n,
                        has_ce_n,
                        indexed["domain_id"],
                        full["peak_mz"],
                        w_safe,
                        peak_keep,
                        indexed["peak_spec"],
                        full["spec_pmz"],
                        full["spec_charge"],
                        indexed["spec_valid"],
                        ce_true=None,
                        presorted=True,
                    )
                    ge_n, be_n = model.energy_cond(ce_eff_n, has_ce_n)
                K_n = ce_eff_n.shape[1]
                per_k = [model._energy_capped(h_in, ge_n[:, k], be_n[:, k], pair_spec) for k in range(K_n)]
                with torch.autocast(dev.type, enabled=False):
                    cap_n = per_k[0] if K_n == 1 else torch.cat(per_k, dim=-1)
                    rl_n = segment_lse_2d(cap_n, pair_row, R, presorted=True, all_finite=True).view(R, K_n, ITEMS).permute(1, 0, 2)
                    t_n = model.noise_logits(
                        indexed,
                        cond_base,
                        ce_eff=ce_eff_n,
                        live=live_n,
                        has_ce=has_ce_n,
                        peak_valid=peak_keep if denoise_on else None,
                    ).float().contiguous()
                    lp_n, iv_n = model.combine_energies_and_observe(
                        rl_n,
                        iv,
                        full["row_mass"],
                        full["spec_pmz"],
                        full["row_spec"],
                        full["domain_id"],
                        live_n,
                        log_pi_n,
                        f_obs,
                        presorted=True,
                        trans=trans,
                    )
                    m_n = match_likelihood(
                        full_ws,
                        lp_n.contiguous(),
                        t_n,
                        off_c,
                        lsp_c,
                        lsa_c,
                        edges=eff_edges,
                        hits=eff_hits,
                        per_peak=True,
                        peak_signal=False,
                        edge_table=False,
                        precomputed_match=pre_match,
                    )
                    matched_n = (((present_bits[:, None] >> j_col[None, :]) & 1) != 0) & iv_n
                    rm_n = safe_row_lse(lp_n, matched_n)
                    raw_lmn = segment_lse_1d(rm_n, row_spec, S, presorted=True)
                    has_mn = torch.isfinite(raw_lmn) & spec_v
                    raw_sn = torch.where(has_mn, raw_lmn.clamp(max=0.0), torch.full_like(raw_lmn, -100.0))
                    sm_n = torch.where(spec_v, torch.logaddexp(raw_sn, floor_t) - floor_shift, torch.zeros_like(raw_lmn))
                    native_bilat = torch.where(spec_v, m_n["spec_ll"] + model.cfg.absence_weight * sm_n, torch.zeros_like(sm_n))

        # Differentiable q(e | S) marginalization + ONE combine + ONE noise_logits + ONE match_likelihood!
        with torch.autocast(dev.type, enabled=False):
            live_G = torch.ones((S, G_len), dtype=torch.bool, device=dev)
            log_p_det, iv_mask = model.combine_energies_and_observe(
                rl_all,
                iv,
                full["row_mass"],
                full["spec_pmz"],
                full["row_spec"],
                full["domain_id"],
                live_G,
                log_q_inst,
                f_obs,
                presorted=True,
                trans=trans,
            )
            ce_grid_row = torch.tensor(self.cfg.ce_grid, dtype=torch.float32, device=dev).view(1, G_len)
            ce_eff_q = (q_inst * ce_grid_row).sum(dim=-1, keepdim=True)  # (S, 1) candidate-independent!
            live_1 = torch.ones((S, 1), dtype=torch.bool, device=dev)
            has_1 = torch.ones((S,), dtype=torch.float32, device=dev)
            noise_q = model.noise_logits(
                indexed,
                cond_base,
                ce_eff=ce_eff_q,
                live=live_1,
                has_ce=has_1,
                peak_valid=peak_keep if denoise_on else None,
            ).float().contiguous()
            m_q = match_likelihood(
                full_ws,
                log_p_det.contiguous(),
                noise_q,
                off_c,
                lsp_c,
                lsa_c,
                edges=eff_edges,
                hits=eff_hits,
                per_peak=True,
                peak_signal=False,
                edge_table=False,
                precomputed_match=pre_match,
            )
            matched_mask = (((present_bits[:, None] >> j_col[None, :]) & 1) != 0) & iv_mask
            rm_lse = safe_row_lse(log_p_det, matched_mask)
            raw_lm = segment_lse_1d(rm_lse, row_spec, S, presorted=True)
            has_m = torch.isfinite(raw_lm) & spec_v
            raw_safe = torch.where(has_m, raw_lm.clamp(max=0.0), torch.full_like(raw_lm, -100.0))
            sm_q = torch.where(spec_v, torch.logaddexp(raw_safe, floor_t) - floor_shift, torch.zeros_like(raw_lm))
            ll_q = torch.where(spec_v, m_q["spec_ll"] + model.cfg.absence_weight * sm_q, torch.zeros(S, dtype=torch.float32, device=dev))

            q_pair = safe_gather(q_inst, pair_spec, presorted=True)
            pair_score_q = (q_pair * ps_grid).sum(dim=-1)
            # Strictly finite clamped log-prob for FragAttrHead (zero -inf into downstream math!)
            log_p_q_fin = torch.where(iv_mask, log_p_det, torch.full_like(log_p_det, -80.0)).clamp(-60.0, 0.0)
            log_p_q_fin = torch.where(iv_mask, log_p_q_fin, torch.full_like(log_p_q_fin, -80.0))

        return {
            "ll_q": ll_q,
            "log_p_q": log_p_q_fin,
            "item_valid": iv_mask,
            "pair_score_q": pair_score_q,
            "noise_q": noise_q,
            "atom_h_tok": atom_h_tok,
            "projected": projected if capture_atoms else None,
            "native_bilat": native_bilat,
        }

    def _project_frag_to_atom_bond(
        self,
        *,
        delta_obs_p: torch.Tensor,    # (P,) float32
        delta_abs_p: torch.Tensor,    # (P,) float32
        delta_nl_p: torch.Tensor,     # (P,) float32
        pair_frag: torch.Tensor,      # (P,) int64
        pair_spec: torch.Tensor,      # (P,) int64 (presorted in [0, S))
        pair_valid: torch.Tensor,     # (P,) bool
        frag_lo: torch.Tensor,        # (SL,) int64
        frag_hi: torch.Tensor,        # (SL,) int64
        frag_cuts: torch.Tensor,      # (SL,) int64
        spec_mol: torch.Tensor,       # (S,) int64
        mol_atoms: torch.Tensor,      # (M,) int64
        mol_bond_u: torch.Tensor,     # (M, B_max) int64
        mol_bond_v: torch.Tensor,     # (M, B_max) int64
        mol_bond_mask: torch.Tensor,  # (M, B_max) bool
        mol_atom_mask: torch.Tensor,  # (M, A_max) bool
        S: int,
        A_max: int,
        B_max: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact chunked deterministic fragment-to-atom (`M_atom^T`) and fragment-to-bond
        (`M_bond_intact^T`, `M_bond_cut^T`, `M_bond_nl^T`) projection with per-bond coverage normalization.

        Returns `(atom_raw (S, A_max, 4), bond_raw (S, B_max, 5))` in float32.
        Zero HBM explosion (chunks P by `proj_chunk_pairs`), zero atomics, exact 0.0 when deltas == 0.
        """
        return project_frag_to_atom_bond(
            delta_obs_p=delta_obs_p,
            delta_abs_p=delta_abs_p,
            delta_nl_p=delta_nl_p,
            pair_frag=pair_frag,
            pair_spec=pair_spec,
            pair_valid=pair_valid,
            frag_lo=frag_lo,
            frag_hi=frag_hi,
            frag_cuts=frag_cuts,
            spec_mol=spec_mol,
            mol_bond_u=mol_bond_u,
            mol_bond_v=mol_bond_v,
            mol_bond_mask=mol_bond_mask,
            mol_atom_mask=mol_atom_mask,
            S=S,
            A_max=A_max,
            B_max=B_max,
            prec_w=float(self.cfg.precursor_attr_weight),
            chunk=max(1024, int(self.cfg.proj_chunk_pairs)),
        )

    def forward(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        hits: int,
        *,
        ce_drop_u_mask: torch.Tensor | None = None,
        compute_native_gen: bool = False,
        return_attribution: bool = True,
        max_atoms: int | None = None,
        max_bonds: int | None = None,
        stage_events: list[tuple[str, torch.cuda.Event]] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Score every `(scan, candidate molecule)` instance in `raw` (`RaggedShape`).

        All outputs (`score_inst`, `atom_ev_inst`, `bond_ev_inst`, `q_ce`, `ll_q_v5`, `ll_q_v6b`)
        are strictly candidate-independent (`0.0 ULP` invariant to adding/removing any candidate)
        and vanish identically (`0.0`) at `S = null` (zero peaks).
        """
        def _mark(tag: str, _prev=None):
            if stage_events is None or not torch.cuda.is_available():
                return None
            # Async CUDA event recording ONLY — ZERO per-stage host sync barriers!
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            stage_events.append((tag, ev))
            return ev

        _ev = _mark("start", None)
        raw_use = raw
        if ce_drop_u_mask is not None:
            # Bag-level CE dropout applied BEFORE ScanCEEncoder AND BEFORE both ForwardPhysicsV5 backbones!
            raw_use = dict(raw)
            raw_use["s_ce"] = raw["s_ce"].masked_fill(ce_drop_u_mask[:, None], float("nan"))

        batch, physical = expand(raw_use, shape)
        dev = batch["row_spec"].device
        S = batch["spec_valid"].shape[0]
        R = batch["row_spec"].shape[0]
        Q = batch["peak_spec"].shape[0]
        P = batch["pair_row"].shape[0]
        Su = physical["u_valid"].shape[0]
        Pu = physical["up_valid"].shape[0]

        # Compute exact 14-d peak features on GPU ONCE per unique scan if not already present!
        with torch.autocast(dev.type, enabled=False):
            if "peak_feat" in batch and batch["peak_feat"] is not None:
                up_feat = raw_use["p_feat"].float()
            else:
                up_feat = gpu_peak_features(
                    physical["up_mz"],
                    physical["up_w"],
                    physical["up_spec"],
                    physical["u_pmz"],
                    physical["u_peaks"],
                )
                batch = dict(batch)
                batch["peak_feat"] = torch.where(
                    (batch["peak_spec"].long() < S - 1)[:, None] & batch["spec_valid"][batch["peak_spec"].long()][:, None],
                    up_feat[physical["peak_u"].clamp(max=max(0, Pu - 1))],
                    torch.zeros((Q, N_PEAK_FEATURES), dtype=torch.float32, device=dev),
                )

            full = batch | physical
            indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
            denoise_on = self.forward_v5.cfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")

            # SpecDenoise ABC + grass-safe peak weights ONCE per unique scan (strictly candidate-independent!)
            up_spec_clamped = physical["up_spec"].long().clamp(0, max(0, Su - 1))
            u_peak_keep = spec_denoise_keep_mask(
                physical["up_mz"],
                physical["up_w"],
                up_spec_clamped,
                physical["u_pmz"],
                physical["u_charge"],
                physical["u_valid"],
                self.forward_v5.cfg.denoise_mode,
                presorted=True,
            ) & physical["up_valid"]
            u_w_safe, _u_f_obs = grass_safe_weights(
                physical["up_w"],
                up_spec_clamped,
                physical["u_valid"],
                self.forward_v5.cfg.grass_tau,
                presorted=True,
                peak_keep=u_peak_keep if denoise_on else None,
            )

        # 1. Candidate-Independent ScanCEEncoder (runs ONCE per unique scan!)
        _ev = _mark("1_expand_denoise", _ev)
        scan_out = self.scan_ce_enc(
            up_mz=physical["up_mz"],
            up_w_safe=u_w_safe,
            up_feat=up_feat,
            up_spec=physical["up_spec"],
            up_valid=u_peak_keep,
            u_pmz=physical["u_pmz"],
            u_charge=physical["u_charge"],
            u_adduct=physical["u_adduct"],
            u_domain=physical["u_domain"],
            u_ce=physical["u_ce"],
            u_valid=physical["u_valid"],
        )

        # Broadcast unique-scan outputs to instances & instance-peaks (strictly candidate-independent, atomic-free!)
        _ev = _mark("2_scan_ce", _ev)
        with torch.autocast(dev.type, enabled=False):
            inst_spec = physical["inst_spec"].long().clamp(0, max(0, Su - 1))
            q_inst = safe_gather(scan_out["q_ce"], inst_spec, presorted=False)                # (S, G)
            log_q_inst = safe_gather(scan_out["log_q_ce"], inst_spec, presorted=False)        # (S, G)
            has_peaks_inst = scan_out["has_peaks"][inst_spec] & batch["spec_valid"]
            scan_rel_inst = safe_gather(scan_out["scan_rel_logit"][:, None], inst_spec, presorted=False)[:, 0]

            peak_u = physical["peak_u"].long().clamp(0, max(0, Pu - 1))
            peak_spec = indexed["peak_spec"]
            peak_real = batch["spec_valid"][peak_spec] & (peak_spec < S - 1)
            if Pu > 0:
                peak_keep = u_peak_keep[peak_u] & peak_real
                w_safe = torch.where(peak_keep, u_w_safe[peak_u], torch.zeros(Q, dtype=torch.float32, device=dev))
                dbg_gathered = safe_gather(scan_out["delta_bg_logit"][:, None], peak_u, presorted=False)[:, 0]
                delta_bg_inst = torch.where(peak_keep, dbg_gathered, torch.zeros(Q, dtype=torch.float32, device=dev))
            else:
                peak_keep = torch.zeros(Q, dtype=torch.bool, device=dev)
                w_safe = torch.zeros(Q, dtype=torch.float32, device=dev)
                delta_bg_inst = torch.zeros(Q, dtype=torch.float32, device=dev)
            # Reuse unique-scan observed floor f_obs directly (exact match, zero duplicate scan pass!)
            f_obs = torch.where(has_peaks_inst, _u_f_obs[inst_spec], torch.zeros(S, dtype=torch.float32, device=dev))
            full_ws = full | {"peak_w": w_safe}

            # Exact FP64 geometry match ONCE (reused across all 4 CE nodes AND both v5 & v6b!)
            if not torch.is_grad_enabled():
                pre_match, eff_edges, eff_hits, _ = compact_match_exact(
                    full, edges=int(shape.edges), hits=int(hits)
                )
            else:
                eff_edges, eff_hits = int(shape.edges), int(hits)
                pre_match = compact_match(full, edges=eff_edges, hits=eff_hits)
            if dev.type == "cuda":
                iv, ep_raw, ei_raw, dm_raw, emz_raw, info = pre_match
                n_edges_t = info[0]
            else:
                fields, info = pre_match
                iv = fields["item_valid"]
                ep_raw = fields["e_peak"]
                ei_raw = fields["e_item"]
                dm_raw = fields["e_dmz"]
                emz_raw = fields["e_mz"]
                n_edges_t = torch.tensor(int(info["edges"]), dtype=torch.int64, device=dev)

            # Compute item_presence ONCE for all 4 CE nodes & both backbones!
            E_cap = ep_raw.shape[0]
            edge_idx = torch.arange(E_cap, device=dev)
            edge_live = edge_idx < n_edges_t
            if denoise_on and Q > 0:
                ep_safe = ep_raw.long().clamp(0, Q - 1)
                ep_ok = edge_live & peak_keep[ep_safe]
            else:
                ep_ok = edge_live & (Q > 0)
            # Spread invalid/denoised edge dummy writes across dummy row R-1 bits (avoids single-bit atomic hotspot)
            dummy_ei = max(0, R - 1) * ITEMS + (edge_idx & 15)
            ei_use = torch.where(ep_ok, ei_raw.long(), dummy_ei).to(ei_raw.dtype)
            present_bits = item_presence(ei_use, n_edges_t, R, ITEMS)

        # 2. Evaluate Forward-v5 (frozen in Arm 1; gently unfrozen in Arm 2) + optional frozen Forward-v6b
        _ev = _mark("3_compact_match", _ev)
        v5_out = self._eval_backbone_4grid(
            self.forward_v5,
            indexed,
            full,
            full_ws,
            pre_match,
            iv,
            present_bits,
            w_safe,
            peak_keep,
            f_obs,
            q_inst,
            log_q_inst,
            has_peaks_inst,
            eff_edges,
            eff_hits,
            allow_grad=bool(self.cfg.unfreeze_v5_backbone and torch.is_grad_enabled()),
            capture_atoms=True,
            compute_native_gen=compute_native_gen,
        )
        _ev = _mark("4_v5_4grid", _ev)
        if self.forward_v6b is not None and self.cfg.use_v6b:
            v6_out = self._eval_backbone_4grid(
                self.forward_v6b,
                indexed,
                full,
                full_ws,
                pre_match,
                iv,
                present_bits,
                w_safe,
                peak_keep,
                f_obs,
                q_inst,
                log_q_inst,
                has_peaks_inst,
                eff_edges,
                eff_hits,
                allow_grad=False,
                capture_atoms=False,
                compute_native_gen=False,
            )
            has_v6b_flag = 1.0
        else:
            v6_out = v5_out
            has_v6b_flag = 0.0

        # 3. Fragment-Attributed Evidence Head (Observed Ions + Neutral Losses + Absent Veto + Background Route)
        _ev = _mark("5_v6b_4grid", _ev)
        row_spec = indexed["row_spec"]
        pair_row = indexed["pair_row"]
        pair_frag = indexed["pair_frag"]
        pair_spec = row_spec[pair_row]
        spec_v = batch["spec_valid"] & has_peaks_inst
        pair_valid = (pair_row < R - 1) & spec_v[pair_spec]

        # Build per-pair chemical allocation weight alpha_pair[p] = softmax_{p in row}(pair_score_q[p])
        with torch.autocast(dev.type, enabled=False):
            pair_sc = 0.5 * (v5_out["pair_score_q"] + v6_out["pair_score_q"])
            row_sc_safe, row_has = _safe_segment_lse_1d(pair_sc, pair_valid, pair_row, R, presorted=True)
            p_ok = pair_valid & row_has[pair_row]
            p_diff = torch.where(p_ok, (pair_sc - row_sc_safe[pair_row]).clamp(-30.0, 0.0), torch.zeros_like(pair_sc))
            alpha_pair = torch.where(p_ok, torch.exp(p_diff), torch.zeros_like(pair_sc))
            # Re-normalize strictly per row so sum_{p in r} alpha_pair[p] == 1.0
            row_alpha_sum = segment_pool(alpha_pair[:, None], pair_row, R, presorted=True)[:, 0]
            alpha_pair = torch.where(p_ok, alpha_pair / row_alpha_sum[pair_row].clamp_min(1e-8), torch.zeros_like(alpha_pair))

        # Per-row fragment representation (emission-weighted average over fragments of row r, atomic-free!)
        proj_frag = self.frag_match_proj(v5_out["projected"])  # (SL, df)
        with torch.autocast(dev.type, enabled=False):
            pf_emb = safe_gather(proj_frag.float(), pair_frag, presorted=False)
            row_frag_emb = segment_pool(pf_emb * alpha_pair[:, None], pair_row, R, presorted=True)  # (R, df)
            pk_match_emb = self.peak_match_proj(scan_out["h_peak"]).float()  # (Pu, df)

            # ---- Channel A & B: Observed Ion Evidence & Neutral Loss Evidence on matched edges ----
            lp5 = v5_out["log_p_q"]
            lp6 = v6_out["log_p_q"]
            iv_mask = v5_out["item_valid"]
            # Candidate-independent background/rearrangement logit: frozen PeakNoise + ScanCEEncoder residual!
            noise_q = NOISE_GATE_BOUND * torch.tanh(
                (0.5 * (v5_out["noise_q"] + v6_out["noise_q"]) + delta_bg_inst) / NOISE_GATE_BOUND
            )

            obs_row = torch.zeros(R, dtype=torch.float32, device=dev)
            nl_row = torch.zeros(R, dtype=torch.float32, device=dev)
            bg_share_s = torch.zeros(S, dtype=torch.float32, device=dev)

            if E_cap > 0 and Q > 0:
                ep_s = ep_raw.long().clamp(0, Q - 1)
                ei_s = ei_raw.long().clamp(0, max(0, R * ITEMS - 1))
                e_row = torch.div(ei_s, ITEMS, rounding_mode="floor").clamp(0, max(0, R - 1))
                e_col = torch.remainder(ei_s, ITEMS)
                e_sp = peak_spec[ep_s]
                e_ok = ep_ok & spec_v[e_sp] & iv_mask[e_row, e_col]

                # Atomic-free gathers for all edge-indexed differentiable tensors (zero padded-row atomic contention!)
                lp56_flat = torch.stack((lp5, lp6), dim=-1).reshape(R * ITEMS, 2)
                lp56_e = safe_gather(lp56_flat, ei_s, presorted=False)
                lp5_e = torch.where(e_ok, lp56_e[:, 0], torch.full((E_cap,), -60.0, device=dev))
                lp6_e = torch.where(e_ok, lp56_e[:, 1], torch.full((E_cap,), -60.0, device=dev))
                lp_mean_e = 0.5 * (lp5_e + lp6_e)

                # Calibrated mass error sigma from v5.obs
                dom_e = indexed["domain_id"][e_sp].clamp(0, self.forward_v5.obs.offset_ppm.shape[0] - 1)
                off_ppm = self.forward_v5.obs.offset_ppm[dom_e, 0].float()
                sig_ppm = torch.exp(self.forward_v5.obs.log_sigma_ppm[dom_e].float().clamp(-4.0, 4.0))
                sig_abs = torch.exp(self.forward_v5.obs.log_sigma_abs[dom_e].float().clamp(-12.0, -2.0))
                emz_f = torch.where(
                    e_ok & torch.isfinite(emz_raw) & (emz_raw > 0.0),
                    emz_raw.float(),
                    torch.full((E_cap,), 100.0, device=dev),
                ).clamp(min=1.0)
                dm_f = torch.where(e_ok & torch.isfinite(dm_raw), dm_raw.float(), torch.zeros(E_cap, device=dev))
                dmz_corr = dm_f - (off_ppm * 1e-6) * emz_f
                sig_da = torch.sqrt((sig_ppm * 1e-6 * emz_f).square() + sig_abs.square()).clamp_min(1e-5)
                dmz_z2 = (dmz_corr / sig_da).square().clamp(max=25.0)
                log_gauss = -0.5 * dmz_z2 - torch.log(sig_da) - 0.5 * math.log(2.0 * math.pi)

                edge_ll_fin = lp_mean_e + log_gauss
                log_sig_safe, has_sig = _safe_segment_lse_1d(edge_ll_fin, e_ok, ep_s, Q, presorted=False)
                pk_sup = has_sig & peak_keep & spec_v[peak_spec]
                lr_q = torch.where(
                    pk_sup & torch.isfinite(batch["log_range"][peak_spec]),
                    batch["log_range"][peak_spec].float(),
                    torch.zeros(Q, device=dev),
                )
                log_ratio_p = torch.where(
                    pk_sup,
                    log_sig_safe + lr_q - noise_q,
                    torch.full((Q,), -40.0, device=dev),
                )
                peak_gain_p = torch.where(pk_sup, F.softplus(log_ratio_p), torch.zeros(Q, device=dev))
                peak_resp_p = torch.where(pk_sup, torch.sigmoid(log_ratio_p), torch.zeros(Q, device=dev))

                # Unexplained/background mass per scan (exact 0.0 at S=null since w_safe == 0!)
                bg_share_s = segment_pool((w_safe * (1.0 - peak_resp_p))[:, None], peak_spec, S, presorted=True)[:, 0]
                bg_share_s = torch.where(spec_v, bg_share_s, torch.zeros_like(bg_share_s))

                # Exact posterior edge responsibility gamma_e (1 single atomic-free gather for all 3 peak scalars!)
                pk_pack_e = safe_gather(
                    torch.stack((log_sig_safe, peak_resp_p, peak_gain_p), dim=-1), ep_s, presorted=False
                )
                log_sig_e = pk_pack_e[:, 0]
                pk_resp_e = pk_pack_e[:, 1]
                pk_gain_e = pk_pack_e[:, 2]

                e_sup = e_ok & pk_sup[ep_s]
                e_diff = torch.where(e_sup, (edge_ll_fin - log_sig_e).clamp(-30.0, 0.0), torch.zeros(E_cap, device=dev))
                edge_share = torch.where(e_sup, torch.exp(e_diff), torch.zeros(E_cap, device=dev))
                gamma_e = pk_resp_e * edge_share
                w_e = w_safe[ep_s] * gamma_e  # exact 0.0 where invalid or S = null!

                # Peak-fragment cosine/dot compatibility & neutral-loss features (atomic-free gathers!)
                shift_c, loss_c, carr_c = columns(dev, torch.float32)
                h_sh_e = shift_c[e_col] / 3.0
                n_w_e = loss_c[e_col] / 2.0
                is_c_e = carr_c[e_col]
                pmz_e = torch.where(
                    e_ok & torch.isfinite(full["spec_pmz"][e_sp]) & (full["spec_pmz"][e_sp] > 0.0),
                    full["spec_pmz"][e_sp].float(),
                    torch.full((E_cap,), 300.0, device=dev),
                ).clamp(min=50.0)
                nl_frac_e = ((pmz_e - emz_f) / pmz_e).clamp(-0.2, 1.2)
                log_w_e = torch.log(w_safe[ep_s].clamp_min(1e-6)) / 6.0
                if Pu > 0:
                    pk_emb_e = safe_gather(pk_match_emb, peak_u[ep_s], presorted=False)
                    fr_emb_e = safe_gather(row_frag_emb, e_row, presorted=False)
                    sim_e = (pk_emb_e * fr_emb_e).sum(dim=-1) / math.sqrt(float(self.cfg.d_frag_proj))
                    sim_e = torch.tanh(sim_e)
                else:
                    sim_e = torch.zeros(E_cap, device=dev)

                edge_feat = torch.stack(
                    (
                        dmz_z2 / 10.0,
                        (lp5_e / 10.0).clamp(-3.0, 1.0),
                        (lp6_e / 10.0).clamp(-3.0, 1.0),
                        ((lp5_e - lp6_e) / 5.0).clamp(-3.0, 3.0),
                        pk_resp_e,
                        edge_share,
                        (pk_gain_e / 5.0).clamp(0.0, 4.0),
                        nl_frac_e,
                        h_sh_e,
                        n_w_e,
                        is_c_e,
                        log_w_e,
                        sim_e,
                        torch.full((E_cap,), has_v6b_flag, device=dev),
                    ),
                    dim=-1,
                )
                edge_mod = self.edge_obs_mlp(edge_feat)
                obs_mult = 1.0 + 0.8 * torch.tanh(edge_mod[:, 0])
                # Signed neutral-loss modulation centered at +0.5 so step-0 -0.4*nl_obs gives immediate
                # causal localization while edge_obs_mlp can flip diagnostic neutral losses cleanly!
                nl_mult = 0.5 + 1.5 * torch.tanh(edge_mod[:, 1])

                obs_contrib = torch.where(e_ok, w_e * pk_gain_e * obs_mult, torch.zeros(E_cap, device=dev))
                nl_contrib = torch.where(
                    e_ok & (nl_frac_e > 0.02), w_e * pk_gain_e * nl_mult, torch.zeros(E_cap, device=dev)
                )
                # ONE atomic-free segment_pool for both obs_row & nl_row!
                on_row = segment_pool(torch.stack((obs_contrib, nl_contrib), dim=-1), e_row, R, presorted=False)
                obs_row = on_row[:, 0]
                nl_row = on_row[:, 1]

            # ---- Channel C: Detectable-but-Absent Peak Veto (exact 0.0 at S = null!) ----
            j_col = torch.arange(ITEMS, device=dev)
            matched_mask = (((present_bits[:, None] >> j_col[None, :]) & 1) != 0) & iv_mask
            abs_mask = iv_mask & (~matched_mask) & spec_v[row_spec][:, None]
            p5_abs = torch.where(abs_mask, torch.exp(lp5.clamp(-30.0, 0.0)), torch.zeros_like(lp5))
            p6_abs = torch.where(abs_mask, torch.exp(lp6.clamp(-30.0, 0.0)), torch.zeros_like(lp6))
            p_abs = 0.5 * (p5_abs + p6_abs)
            # Strong detectable absent ions (above observed floor f_obs!)
            log_f_r = torch.log(f_obs[row_spec].clamp_min(1e-6))[:, None]
            log_p_abs = torch.log(p_abs.clamp_min(1e-8))
            above_floor = torch.sigmoid((log_p_abs - log_f_r) * 1.5)
            abs_mass_row = p_abs.sum(dim=-1)
            abs_strong_row = (p_abs * above_floor).sum(dim=-1)

            rm_clean = torch.where(
                spec_v[row_spec] & torch.isfinite(full["row_mass"]),
                full["row_mass"].float(),
                torch.zeros(R, device=dev),
            )
            spmz_r = torch.where(
                spec_v[row_spec] & torch.isfinite(full["spec_pmz"][row_spec]) & (full["spec_pmz"][row_spec] > 0.0),
                full["spec_pmz"][row_spec].float(),
                torch.full((R,), 300.0, device=dev),
            ).clamp(min=50.0)
            row_m_frac = (rm_clean / spmz_r).clamp(0.0, 1.2)
            row_abs_feat = torch.cat(
                (
                    row_m_frac[:, None],
                    (torch.log(p5_abs.sum(dim=-1).clamp_min(1e-6)) / 10.0)[:, None],
                    (torch.log(p6_abs.sum(dim=-1).clamp_min(1e-6)) / 10.0)[:, None],
                    (p5_abs.sum(dim=-1) - p6_abs.sum(dim=-1))[:, None],
                    safe_gather(q_inst, row_spec, presorted=True),
                ),
                dim=-1,
            )
            abs_mult = F.softplus(self.row_abs_mlp(row_abs_feat).squeeze(-1))
            has_pk_r = spec_v[row_spec].float()
            # Strictly negative (<= 0), identically 0.0 when S = null!
            abs_ev_row = -has_pk_r * (abs_mass_row + abs_strong_row * abs_mult)

            # Allocate row-level evidence to cut-tree fragment slots via alpha_pair + fragment-specificity gate!
            cuts_p = indexed["frag_cuts"][pair_frag]
            # Exact popcount of fragment atom bitmask (fast parallel SWAR bitcount on int64 lo + hi!)
            def _popcnt64(x: torch.Tensor) -> torch.Tensor:
                v = x.to(torch.int64)
                # Unsigned-safe nibble lookup via bit-shifts
                c = torch.zeros_like(v, dtype=torch.int32)
                for b0 in range(0, 64, 8):
                    byte = ((v >> b0) & 0xFF).to(torch.int32)
                    byte = (byte & 0x55) + ((byte >> 1) & 0x55)
                    byte = (byte & 0x33) + ((byte >> 2) & 0x33)
                    byte = (byte & 0x0F) + ((byte >> 4) & 0x0F)
                    c = c + byte
                return c

            n_frag_a = (_popcnt64(batch["frag_lo"][pair_frag]) + _popcnt64(batch["frag_hi"][pair_frag])).float()
            mol_na_p = raw_use["m_atoms"].long()[indexed["spec_mol"][pair_spec].clamp(0, max(0, int(shape.mols) - 1))].float().clamp_min(1.0)
            frag_a_frac = (n_frag_a / mol_na_p).clamp(0.0, 1.0)
            rm_f_p = row_m_frac[pair_row]
            log_al_p = torch.log(alpha_pair.clamp_min(1e-5)) / 5.0
            spec_in = torch.stack((cuts_p.float() / 3.0, frag_a_frac, rm_f_p, log_al_p), dim=-1)
            spec_gates = F.softplus(self.frag_spec_mlp(spec_in))  # (P, 2) > 0
            obs_sg = spec_gates[:, 0]
            abs_sg = spec_gates[:, 1]

            row_ev_p = safe_gather(
                torch.stack((obs_row, nl_row, abs_ev_row), dim=-1), pair_row, presorted=True
            )
            w_do = F.softplus(self.w_delta_obs_raw)
            w_da = F.softplus(self.w_delta_abs_raw)
            delta_obs_p = torch.where(pair_valid, w_do * obs_sg * alpha_pair * row_ev_p[:, 0], torch.zeros(P, device=dev))
            delta_nl_p = torch.where(
                pair_valid & (cuts_p > 0), self.w_delta_nl * alpha_pair * row_ev_p[:, 1], torch.zeros(P, device=dev)
            )
            delta_abs_p = torch.where(pair_valid, w_da * abs_sg * alpha_pair * row_ev_p[:, 2], torch.zeros(P, device=dev))
            delta_f_p = delta_obs_p + delta_nl_p + delta_abs_p

            # Per-instance fragment evidence sums (exact 0.0 at S = null!)
            sum_obs_s = segment_pool(delta_obs_p[:, None], pair_spec, S, presorted=True)[:, 0]
            sum_nl_s = segment_pool(delta_nl_p[:, None], pair_spec, S, presorted=True)[:, 0]
            sum_abs_s = segment_pool(delta_abs_p[:, None], pair_spec, S, presorted=True)[:, 0]

        # 4. Signed Per-Atom & Per-Bond Attribution Maps (`M_atom^T`, `M_bond^T` + Zero-Bias Spectrum-Gated GNN)
        _ev = _mark("6_frag_attr_head", _ev)
        M = int(shape.mols)
        na = raw_use["m_atoms"].long()[:M]
        nb = raw_use["m_bonds"].long()[:M]
        if max_atoms is not None:
            A_max = int(max_atoms)
        else:
            A_max = int(na.max().item()) if M > 0 and na.numel() > 0 else 0
        if max_bonds is not None:
            B_max = int(max_bonds)
        else:
            B_max = int(nb.max().item()) if M > 0 and nb.numel() > 0 else 0

        atom_ev_inst = torch.zeros((S, A_max), dtype=torch.float32, device=dev)
        bond_ev_inst = torch.zeros((S, B_max), dtype=torch.float32, device=dev)
        mean_atom_ev_s = torch.zeros(S, dtype=torch.float32, device=dev)
        mean_bond_ev_s = torch.zeros(S, dtype=torch.float32, device=dev)
        neg_atom_tail_s = torch.zeros(S, dtype=torch.float32, device=dev)
        neg_bond_tail_s = torch.zeros(S, dtype=torch.float32, device=dev)

        if return_attribution and A_max > 0:
            # Build per-molecule dense atom & bond tables ONCE per unique molecule M!
            am_idx, al_idx, av_mask, _ = segments(na, shape.atoms)
            mol_atom_mask = torch.zeros((M, A_max), dtype=torch.bool, device=dev)
            mol_atom_h = torch.zeros((M, A_max, v5_out["atom_h_tok"].shape[-1]), dtype=torch.float32, device=dev)
            tok0 = raw_use["m_tok0"].long()[:M]
            if shape.atoms > 0:
                atok = torch.where(av_mask, tok0[am_idx] + 1 + al_idx, torch.zeros_like(al_idx))
                mol_atom_mask[am_idx[av_mask], al_idx[av_mask]] = True
                mol_atom_h[am_idx[av_mask], al_idx[av_mask]] = v5_out["atom_h_tok"][atok[av_mask]].float()

            mol_bond_u = torch.zeros((M, B_max), dtype=torch.int64, device=dev)
            mol_bond_v = torch.zeros((M, B_max), dtype=torch.int64, device=dev)
            mol_bond_mask = torch.zeros((M, B_max), dtype=torch.bool, device=dev)
            mol_bond_feat = torch.zeros((M, B_max, 3), dtype=torch.int64, device=dev)
            mol_deg = torch.zeros((M, A_max), dtype=torch.float32, device=dev)
            if B_max > 0 and shape.bonds > 0:
                bm_idx, bl_idx, bv_mask, _ = segments(nb, shape.bonds)
                b_uv = raw_use["bonds"].long()
                b_ft = raw_use["bond_feat"].long()
                bm_v = bm_idx[bv_mask]
                bl_v = bl_idx[bv_mask]
                u_v = b_uv[bv_mask, 0].clamp(0, A_max - 1)
                v_v = b_uv[bv_mask, 1].clamp(0, A_max - 1)
                mol_bond_u[bm_v, bl_v] = u_v
                mol_bond_v[bm_v, bl_v] = v_v
                mol_bond_mask[bm_v, bl_v] = True
                mol_bond_feat[bm_v, bl_v] = b_ft[bv_mask]
                mol_deg.index_put_((bm_v, u_v), torch.ones_like(u_v, dtype=torch.float32), accumulate=True)
                mol_deg.index_put_((bm_v, v_v), torch.ones_like(v_v, dtype=torch.float32), accumulate=True)
            mol_inv_sqrt_deg = (1.0 / torch.sqrt(mol_deg + 1.0))[:, :, None]  # (M, A_max, 1)

            # Structural multiplicative gates computed ONCE per unique molecule M!
            mol_g_a = torch.sigmoid(self.atom_gate_mlp(mol_atom_h)) * mol_atom_mask[:, :, None].float()
            if B_max > 0:
                d_mol = mol_atom_h.shape[-1]
                hu_m = torch.gather(mol_atom_h, 1, mol_bond_u[:, :, None].expand(-1, -1, d_mol))
                hv_m = torch.gather(mol_atom_h, 1, mol_bond_v[:, :, None].expand(-1, -1, d_mol))
                bf_emb = sum(
                    emb(mol_bond_feat[:, :, i].clamp(0, emb.num_embeddings - 1))
                    for i, emb in enumerate(self.bond_feat_emb)
                )
                mol_g_b = (
                    torch.sigmoid(self.bond_gate_mlp(torch.cat((hu_m + hv_m, (hu_m - hv_m).abs(), bf_emb), dim=-1)))
                    * mol_bond_mask[:, :, None].float()
                )
            else:
                mol_g_b = torch.zeros((M, 0, self.cfg.d_attr), dtype=torch.float32, device=dev)

            # Project signed fragment evidence -> (atom_raw, bond_raw)
            _ev = _mark("7_mol_dense_gates", _ev)
            with torch.autocast(dev.type, enabled=False):
                sm = indexed["spec_mol"].clamp(0, max(0, M - 1))
                atom_raw, bond_raw = self._project_frag_to_atom_bond(
                    delta_obs_p=delta_obs_p,
                    delta_abs_p=delta_abs_p,
                    delta_nl_p=delta_nl_p,
                    pair_frag=pair_frag,
                    pair_spec=pair_spec,
                    pair_valid=pair_valid,
                    frag_lo=batch["frag_lo"],
                    frag_hi=batch["frag_hi"],
                    frag_cuts=indexed["frag_cuts"],
                    spec_mol=sm,
                    mol_atoms=na,
                    mol_bond_u=mol_bond_u,
                    mol_bond_v=mol_bond_v,
                    mol_bond_mask=mol_bond_mask,
                    mol_atom_mask=mol_atom_mask,
                    S=S,
                    A_max=A_max,
                    B_max=B_max,
                )
                # Mask invalid / null-spectrum instances strictly to 0.0
                _ev = _mark("8_triton_proj_fwd", _ev)
                sv_f = spec_v[:, None, None].float()
                atom_raw = atom_raw * sv_f * mol_atom_mask[sm][:, :, None].float()
                bond_raw = bond_raw * sv_f * mol_bond_mask[sm][:, :, None].float()

                # Zero-bias spectrum-gated 2-layer graph message passing!
                h_a = self.atom_ev_in(atom_raw)
                h_b = self.bond_ev_in(bond_raw)
                g_a_s = mol_g_a[sm]
                g_b_s = mol_g_b[sm]
                bu_s = mol_bond_u[sm]
                bv_s = mol_bond_v[sm]
                am_s = mol_atom_mask[sm] & spec_v[:, None]
                bm_s = mol_bond_mask[sm] & spec_v[:, None]
                isd_s = mol_inv_sqrt_deg[sm]

                if B_max > 0:
                    for blk in self.gnn_blocks:
                        h_a, h_b = blk(h_a, h_b, g_a_s, g_b_s, bu_s, bv_s, am_s, bm_s, isd_s)

                w_ra = torch.cat((F.softplus(self.raw_atom_pos_raw), self.raw_atom_nl_w), dim=0)
                g_as = 0.5 * torch.sigmoid(self.gnn_atom_scale_raw)
                atom_ev_inst = (
                    (atom_raw * w_ra[None, None, :]).sum(dim=-1)
                    + g_as * torch.tanh(self.atom_ev_out(h_a).squeeze(-1))
                ) * am_s.float()
                if B_max > 0:
                    w_rb = torch.cat((F.softplus(self.raw_bond_pos_raw), self.raw_bond_nl_w.view(1)), dim=0)
                    g_bs = 0.5 * torch.sigmoid(self.gnn_bond_scale_raw)
                    bond_ev_inst = (
                        (bond_raw * w_rb[None, None, :]).sum(dim=-1)
                        + g_bs * torch.tanh(self.bond_ev_out(h_b).squeeze(-1))
                    ) * bm_s.float()

                # Pooled atom & bond summaries (ALL exact 0.0 at S = null!)
                a_cnt = am_s.float().sum(dim=-1).clamp_min(1.0)
                mean_atom_ev_s = atom_ev_inst.sum(dim=-1) / a_cnt
                neg_atom_tail_s = F.relu(-atom_ev_inst).sum(dim=-1) / a_cnt
                if B_max > 0:
                    b_cnt = bm_s.float().sum(dim=-1).clamp_min(1.0)
                    mean_bond_ev_s = bond_ev_inst.sum(dim=-1) / b_cnt
                    neg_bond_tail_s = F.relu(-bond_ev_inst).sum(dim=-1) / b_cnt

        # 5. Final calibrated per-instance scalar score (EXACT 0.0 at S = null!)
        with torch.autocast(dev.type, enabled=False):
            a_v5 = F.softplus(self.alpha_v5_raw)
            a_v6 = F.softplus(self.alpha_v6b_raw) if (self.forward_v6b is not None and self.cfg.use_v6b) else a_v5.new_zeros(())
            score_phys = a_v5 * v5_out["ll_q"] + a_v6 * v6_out["ll_q"]
            pos_feats = torch.stack(
                (
                    sum_obs_s,
                    sum_abs_s,
                    -bg_share_s,
                    mean_atom_ev_s,
                    mean_bond_ev_s,
                    -neg_bond_tail_s,
                    -neg_atom_tail_s,
                ),
                dim=-1,
            )  # (S, 7) — every column is identically 0.0 at S = null!
            w_pos = F.softplus(self.score_pos_raw)
            score_attr = (pos_feats * w_pos[None, :]).sum(dim=-1) + self.score_nl_w * sum_nl_s
            score_inst = torch.where(spec_v, score_phys + score_attr, torch.zeros(S, dtype=torch.float32, device=dev))
        _ev = _mark("9_gnn_and_score", _ev)

        return {
            "score_inst": score_inst,
            "score_phys": score_phys,
            "score_attr": score_attr,
            "ll_q_v5": v5_out["ll_q"],
            "ll_q_v6b": v6_out["ll_q"],
            "native_bilat_v5": v5_out["native_bilat"],
            "atom_ev_inst": atom_ev_inst,
            "bond_ev_inst": bond_ev_inst,
            "delta_f_p": delta_f_p,
            "q_ce": scan_out["q_ce"],
            "q_ce_logits": scan_out["q_ce_logits"],
            "scan_rel_logit": scan_out["scan_rel_logit"],
            "scan_rel_inst": scan_rel_inst,
            "has_peaks_inst": has_peaks_inst,
            "bg_share_s": bg_share_s,
        }


def aggregate_bag_scores_and_attribution(
    score_inst: torch.Tensor,          # (S,) float32
    scan_rel_inst: torch.Tensor,       # (S,) float32 (candidate-independent scan weights!)
    has_peaks_inst: torch.Tensor,      # (S,) bool
    inst_cand_idx: torch.Tensor,       # (S,) int64 in [0, N_cand) (-1 for pad)
    n_cands: int,
    *,
    atom_ev_inst: torch.Tensor | None = None,  # (S, A_max)
    bond_ev_inst: torch.Tensor | None = None,  # (S, B_max)
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Candidate-independent multi-scan aggregation of `(score, atom_ev, bond_ev)` per candidate.

    Uses strictly candidate-independent `scan_rel_inst` weights softmaxed over each candidate's
    scans (which are identical across all candidates in a bag!). Exact 0.0 when all scans are null.
    """
    dev = score_inst.device
    valid = (inst_cand_idx >= 0) & (inst_cand_idx < n_cands) & has_peaks_inst
    idx_s = torch.where(valid, inst_cand_idx, torch.zeros_like(inst_cand_idx))
    rel_m = torch.where(valid, scan_rel_inst, torch.full_like(scan_rel_inst, -1e9))
    # Stable per-candidate softmax over scans (strictly finite -> zero 0*inf backward NaNs!)
    rel_max = torch.full((n_cands,), -1e9, dtype=torch.float32, device=dev)
    rel_max.scatter_reduce_(0, idx_s, rel_m, reduce="amax", include_self=True)
    has_any = rel_max > -5e8
    rm_safe = torch.where(has_any, rel_max, torch.zeros_like(rel_max)).detach()
    rel_diff = torch.where(valid, (scan_rel_inst - rm_safe[idx_s]).clamp(-30.0, 0.0), torch.zeros_like(scan_rel_inst))
    w_raw = torch.where(valid, torch.exp(rel_diff), torch.zeros_like(scan_rel_inst))
    w_sum = torch.zeros(n_cands, dtype=torch.float32, device=dev)
    w_sum.index_add_(0, idx_s, w_raw)
    w = torch.where(valid, w_raw / w_sum[idx_s].clamp_min(1e-12), torch.zeros_like(w_raw))

    bag_score = torch.zeros(n_cands, dtype=torch.float32, device=dev)
    bag_score.index_add_(0, idx_s, w * score_inst)

    bag_atom = None
    if atom_ev_inst is not None:
        bag_atom = torch.zeros((n_cands, atom_ev_inst.shape[1]), dtype=torch.float32, device=dev)
        bag_atom.index_add_(0, idx_s, w[:, None] * atom_ev_inst)

    bag_bond = None
    if bond_ev_inst is not None:
        bag_bond = torch.zeros((n_cands, bond_ev_inst.shape[1]), dtype=torch.float32, device=dev)
        bag_bond.index_add_(0, idx_s, w[:, None] * bond_ev_inst)

    return bag_score, bag_atom, bag_bond
