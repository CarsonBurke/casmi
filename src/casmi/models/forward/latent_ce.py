"""Candidate-blind physical spectrum breakdown features and effective-CE inference utilities.

Strictly candidate-blind (SwapGuard-safe) and domain-clean:
1. `extract_breakdown_features_batch`: fast Numba-accelerated 44-dim physical breakdown feature
   extractor matching `SpecDenoise ABC` + grass suppression (`tau=0.0005`), covering multi-tolerance
   precursor survival (0.015/0.05/0.5/1.5 Da), fractional neutral-loss depth, fragment-only
   mass-ratio quantiles, 7-bin relative m/z histogram, small/medium neutral-loss & low-mass ring
   fractions, linear & sqrt entropy / N_eff, precursor mass defect (saturation/lability proxy),
   and adduct/polarity/domain metadata.
2. `SpectrumCEPredictor`: ultra-lightweight (~50K params, <1 ms/400q) PyTorch MLP predicting
   `(ce_eff_mu, ce_eff_sigma, ce_raw_mu, ce_raw_sigma, log_p_grid)` over a discrete CE grid.
3. Query-shared per-scan latent-CE posterior & marginalization estimators (`infer_latent_ce_bag`),
   strictly invariant to candidate permutation (NEVER per-candidate `max_ce`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba as nb
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.data.domains import DOMAINS

CE_GRID_DEFAULT: tuple[float, ...] = (10.0, 20.0, 30.0, 40.0, 55.0, 75.0)
CE_GRID_COMPACT: tuple[float, ...] = (15.0, 30.0, 45.0, 65.0)
N_PHYS_FEATURES: int = 44
N_DOMAINS: int = len(DOMAINS)
N_ADDUCT_SLOTS: int = 23  # 22 known adducts + 1 unknown slot

# Exact SpecDenoise ABC constants (matches casmi.forward.physics_v5)
_RING_MIN: float = 0.05
_RING_MAX: float = 0.55
_ABOVE_PMZ: float = 0.45
_DEF_POS_S: float = 0.00112
_DEF_POS_I: float = 0.04
_DEF_NEG_S: float = 0.00105
_DEF_NEG_I: float = 0.04


@nb.njit(cache=True)
def extract_features_numba(
    peak_off: np.ndarray,
    peak_mz: np.ndarray,
    peak_w: np.ndarray,
    is_linear_int: bool,
    spec_indices: np.ndarray,
    spec_pmz: np.ndarray,
    spec_charge: np.ndarray,
    grass_tau: float = 0.0005,
) -> np.ndarray:
    """Extract 44 strictly candidate-blind physical breakdown features per scan in `spec_indices`."""
    n_s = len(spec_indices)
    out = np.zeros((n_s, N_PHYS_FEATURES), dtype=np.float32)

    for idx in range(n_s):
        sid = spec_indices[idx]
        a = peak_off[sid]
        b = peak_off[sid + 1]
        n_raw = b - a
        pmz = float(spec_pmz[sid])
        if not math.isfinite(pmz) or pmz < 20.0:
            pmz = 300.0
        chg = int(spec_charge[sid])
        out[idx, 39] = float(min(max(pmz / 500.0, 0.0), 4.0))
        out[idx, 40] = float(math.log(max(pmz, 50.0) / 300.0))
        md = pmz - math.floor(pmz + 0.5)
        out[idx, 41] = float(md)
        out[idx, 42] = float(md / (pmz / 1000.0))
        out[idx, 43] = float(min(max(chg, -2), 2))
        if n_raw <= 0:
            continue

        w_buf = np.empty(n_raw, dtype=np.float64)
        mz_buf = np.empty(n_raw, dtype=np.float64)
        keep_buf = np.zeros(n_raw, dtype=np.uint8)
        n_pos = 0
        n_keep = 0
        w_keep_sum = 0.0
        for j in range(n_raw):
            val = float(peak_w[a + j])
            mz = float(peak_mz[a + j])
            mz_buf[j] = mz
            if val > 0.0 and math.isfinite(val) and math.isfinite(mz):
                w = math.sqrt(val) if is_linear_int else val
                w_buf[j] = w
                n_pos += 1
                d = abs(mz - pmz)
                ok = not (d > _RING_MIN and d < _RING_MAX)
                if ok and mz > pmz + _ABOVE_PMZ:
                    ok = False
                if ok and abs(chg) == 1:
                    frac = mz - math.floor(mz)
                    if frac > (_DEF_POS_S * mz + _DEF_POS_I) and frac < (1.0 - (_DEF_NEG_S * mz + _DEF_NEG_I)):
                        ok = False
                if ok:
                    keep_buf[j] = 1
                    n_keep += 1
                    w_keep_sum += w
            else:
                w_buf[j] = 0.0

        if n_pos == 0:
            continue
        use_filter = n_keep >= 2 and w_keep_sum > 0.0

        max_w = 0.0
        for j in range(n_raw):
            if w_buf[j] > max_w and (not use_filter or keep_buf[j] == 1):
                max_w = w_buf[j]
        if max_w <= 1e-12:
            continue

        w_sum = 0.0
        lin_sum = 0.0
        n_eff_pk = 0
        n_gt1pct = 0
        for j in range(n_raw):
            if w_buf[j] > 0.0 and (not use_filter or keep_buf[j] == 1):
                rel = (w_buf[j] / max_w) ** 2
                if rel >= 0.01:
                    n_gt1pct += 1
                ws = w_buf[j] * (rel / (rel + grass_tau)) if grass_tau > 0.0 else w_buf[j]
                w_buf[j] = ws
                w_sum += ws
                lin_sum += ws * ws
                n_eff_pk += 1
            else:
                w_buf[j] = 0.0
        if w_sum <= 1e-12 or lin_sum <= 1e-24:
            continue

        w_p015 = l_p015 = w_p050 = l_p050 = w_p500 = l_p500 = w_p1500 = l_p1500 = 0.0
        nl_w = nl_l = 0.0
        frag_w_sum = frag_l_sum = frag_rmz_w = frag_rmz2_w = frag_rmz_l = frag_max_rmz = 0.0
        h0 = h1 = h2 = h3 = h4 = h5 = h6 = 0.0
        small_nl_l = med_nl_l = low150_l = low100_l = 0.0
        w_ent = l_ent = w_sq_sum = l_sq_sum = 0.0
        max_wn = max_ln = base_mz = 0.0
        t1_w = t2_w = t3_w = -1.0
        t1_r = t2_r = t3_r = 0.0
        n_frag = 0

        for j in range(n_raw):
            ws = w_buf[j]
            if ws <= 0.0:
                continue
            wn = ws / w_sum
            ln = (ws * ws) / lin_sum
            mz = mz_buf[j]
            rmz = min(max(mz / pmz, 0.0), 1.2)
            nl = pmz - mz
            rel_nl = min(max(nl / pmz, -0.2), 1.0)

            d_abs = abs(mz - pmz)
            if d_abs <= 1.5:
                w_p1500 += wn
                l_p1500 += ln
                if d_abs <= 0.5:
                    w_p500 += wn
                    l_p500 += ln
                    if d_abs <= 0.05:
                        w_p050 += wn
                        l_p050 += ln
                        if d_abs <= 0.015:
                            w_p015 += wn
                            l_p015 += ln

            nl_w += wn * rel_nl
            nl_l += ln * rel_nl

            if mz < pmz - 0.5:
                n_frag += 1
                frag_w_sum += wn
                frag_l_sum += ln
                frag_rmz_w += wn * rmz
                frag_rmz2_w += wn * rmz * rmz
                frag_rmz_l += ln * rmz
                if rmz > frag_max_rmz:
                    frag_max_rmz = rmz

            if rmz < 0.2:
                h0 += ln
            elif rmz < 0.4:
                h1 += ln
            elif rmz < 0.6:
                h2 += ln
            elif rmz < 0.8:
                h3 += ln
            elif rmz < 0.92:
                h4 += ln
            elif rmz < 0.995:
                h5 += ln
            else:
                h6 += ln

            if 15.0 <= nl <= 65.0:
                small_nl_l += ln
            elif 65.0 < nl <= 180.0:
                med_nl_l += ln
            if mz < 150.0:
                low150_l += ln
                if mz < 100.0:
                    low100_l += ln

            w_ent -= wn * math.log(max(wn, 1e-12))
            l_ent -= ln * math.log(max(ln, 1e-12))
            w_sq_sum += wn * wn
            l_sq_sum += ln * ln
            if wn > max_wn:
                max_wn = wn
                max_ln = ln
                base_mz = mz

            if wn > t1_w:
                t3_w, t3_r = t2_w, t2_r
                t2_w, t2_r = t1_w, t1_r
                t1_w, t1_r = wn, rmz
            elif wn > t2_w:
                t3_w, t3_r = t2_w, t2_r
                t2_w, t2_r = wn, rmz
            elif wn > t3_w:
                t3_w, t3_r = wn, rmz

        q25 = q50 = q75 = 0.0
        if n_frag > 0 and frag_w_sum > 1e-12:
            f_rmz = np.empty(n_frag, dtype=np.float64)
            f_w = np.empty(n_frag, dtype=np.float64)
            k_f = 0
            is_sorted = True
            prev_m = -1.0
            for j in range(n_raw):
                ws = w_buf[j]
                if ws > 0.0 and mz_buf[j] < pmz - 0.5:
                    m = mz_buf[j]
                    if m < prev_m:
                        is_sorted = False
                    prev_m = m
                    f_rmz[k_f] = min(max(m / pmz, 0.0), 1.0)
                    f_w[k_f] = (ws / w_sum) / frag_w_sum
                    k_f += 1
            if not is_sorted:
                ord_f = np.argsort(f_rmz)
                f_rmz = f_rmz[ord_f]
                f_w = f_w[ord_f]
            cdf = 0.0
            got25 = got50 = got75 = False
            for j in range(n_frag):
                cdf += f_w[j]
                if not got25 and cdf >= 0.25:
                    q25 = f_rmz[j]
                    got25 = True
                if not got50 and cdf >= 0.50:
                    q50 = f_rmz[j]
                    got50 = True
                if not got75 and cdf >= 0.75:
                    q75 = f_rmz[j]
                    got75 = True
            if not got75:
                q75 = f_rmz[n_frag - 1]
            if not got50:
                q50 = q75
            if not got25:
                q25 = q50

        f_mean_w = frag_rmz_w / frag_w_sum if frag_w_sum > 1e-12 else 0.0
        f_var_w = (frag_rmz2_w / frag_w_sum - f_mean_w * f_mean_w) if frag_w_sum > 1e-12 else 0.0
        f_std_w = math.sqrt(max(f_var_w, 0.0))
        f_mean_l = frag_rmz_l / frag_l_sum if frag_l_sum > 1e-12 else 0.0
        t_w_sum = max(t1_w, 0.0) + max(t2_w, 0.0) + max(t3_w, 0.0)
        top3_rmz = (
            (max(t1_w, 0.0) * t1_r + max(t2_w, 0.0) * t2_r + max(t3_w, 0.0) * t3_r) / t_w_sum
            if t_w_sum > 1e-12
            else 0.0
        )

        out[idx, 0] = w_p015
        out[idx, 1] = l_p015
        out[idx, 2] = w_p050
        out[idx, 3] = l_p050
        out[idx, 4] = w_p500
        out[idx, 5] = l_p500
        out[idx, 6] = w_p1500
        out[idx, 7] = l_p1500
        out[idx, 8] = 1.0 if abs(base_mz - pmz) <= 0.5 else 0.0

        out[idx, 9] = nl_w
        out[idx, 10] = nl_l
        out[idx, 11] = f_mean_w
        out[idx, 12] = f_mean_l
        out[idx, 13] = f_std_w
        out[idx, 14] = q25
        out[idx, 15] = q50
        out[idx, 16] = q75
        out[idx, 17] = frag_max_rmz
        out[idx, 18] = min(max(base_mz / pmz, 0.0), 1.2)
        out[idx, 19] = top3_rmz

        out[idx, 20] = h0
        out[idx, 21] = h1
        out[idx, 22] = h2
        out[idx, 23] = h3
        out[idx, 24] = h4
        out[idx, 25] = h5
        out[idx, 26] = h6

        out[idx, 27] = small_nl_l
        out[idx, 28] = med_nl_l
        out[idx, 29] = low150_l
        out[idx, 30] = low100_l

        out[idx, 31] = math.log1p(n_eff_pk) / 5.0
        out[idx, 32] = math.log1p(n_gt1pct) / 5.0
        out[idx, 33] = min(max(w_ent, 0.0), 10.0) / 5.0
        out[idx, 34] = min(max(l_ent, 0.0), 10.0) / 5.0
        out[idx, 35] = math.log(min(max(1.0 / max(w_sq_sum, 1e-12), 1.0), 500.0)) / 5.0
        out[idx, 36] = math.log(min(max(1.0 / max(l_sq_sum, 1e-12), 1.0), 500.0)) / 5.0
        out[idx, 37] = max_wn
        out[idx, 38] = max_ln

    return out


def extract_features_from_store(store, spec_indices: np.ndarray, *, grass_tau: float = 0.0005) -> np.ndarray:
    """Extract 44 physical features from either `SpectrumStore` or `PackedSpectra`."""
    idx = np.asarray(spec_indices, dtype=np.int64)
    if hasattr(store, "peak_off"):
        # SpectrumStore: raw linear intensity, mode -> charge (+/-1)
        if hasattr(store, "charge"):
            chg = np.asarray(store.charge, dtype=np.int32)
        else:
            mode_arr = store.meta["mode"].to_numpy()
            chg = np.where(mode_arr == "+", 1, -1).astype(np.int32)
        return extract_features_numba(
            np.asarray(store.peak_off, dtype=np.int64),
            np.asarray(store.mz, dtype=np.float64),
            np.asarray(store.intensity, dtype=np.float32),
            True,
            idx,
            np.asarray(store.precursor_mz, dtype=np.float64),
            chg,
            float(grass_tau),
        )
    return extract_features_numba(
        np.asarray(store.off, dtype=np.int64),
        np.asarray(store.mz, dtype=np.float64),
        np.asarray(store.w, dtype=np.float32),
        False,
        idx,
        np.asarray(store.precursor_mz, dtype=np.float64),
        np.asarray(store.charge, dtype=np.int32),
        float(grass_tau),
    )


@dataclass
class SpectrumCEConfig:
    in_dim: int = N_PHYS_FEATURES
    hidden: int = 128
    n_adducts: int = N_ADDUCT_SLOTS
    n_domains: int = N_DOMAINS
    use_domain: bool = True
    ce_grid: tuple[float, ...] = CE_GRID_DEFAULT


class SpectrumCEPredictor(nn.Module):
    """Compact heteroscedastic spectrum-only effective-CE estimator (`<1 ms / 400q`).

    Outputs:
      - `ce_eff_mu` (S,), `ce_eff_sigma` (S,) in Forward-v5 calibrated `CE_eff` space
      - `ce_raw_mu` (S,), `ce_raw_sigma` (S,) in instrument raw `CE` space (eV / NCE)
      - `log_p_grid` (S, G) calibrated discrete prior over `cfg.ce_grid` in `CE_eff` space
    """

    def __init__(self, cfg: SpectrumCEConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("feat_mean", torch.zeros(cfg.in_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(cfg.in_dim, dtype=torch.float32))
        self.adduct_emb = nn.Embedding(cfg.n_adducts, 16)
        self.domain_emb = nn.Embedding(cfg.n_domains, 8) if cfg.use_domain else None
        d_in = cfg.in_dim + 16 + (8 if cfg.use_domain else 0)
        h = cfg.hidden
        self.in_proj = nn.Sequential(nn.Linear(d_in, h), nn.LayerNorm(h), nn.SiLU())
        self.block1 = nn.Sequential(nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, h))
        self.block2 = nn.Sequential(nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, h))
        self.out_ln = nn.LayerNorm(h)
        self.head_reg = nn.Linear(h, 4)  # mu_eff, log_sig_eff, mu_raw, log_sig_raw
        self.head_grid = nn.Linear(h, len(cfg.ce_grid))

    def forward(
        self,
        phys_feat: torch.Tensor,
        adduct_id: torch.Tensor,
        domain_id: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        x = (phys_feat.float() - self.feat_mean) / self.feat_std.clamp(min=1e-4)
        x = x.clamp(-10.0, 10.0)
        ad = adduct_id.long().clamp(0, self.cfg.n_adducts - 1)
        parts = [x, self.adduct_emb(ad)]
        if self.domain_emb is not None:
            if domain_id is None:
                dom = torch.full_like(ad, self.cfg.n_domains - 1)
            else:
                dom = domain_id.long().clamp(0, self.cfg.n_domains - 1)
            parts.append(self.domain_emb(dom))
        h = self.in_proj(torch.cat(parts, dim=-1))
        h = h + self.block1(h)
        h = h + self.block2(h)
        h = self.out_ln(h)
        reg = self.head_reg(h)
        mu_eff = F.softplus(reg[:, 0] + 30.0).clamp(min=2.0, max=160.0)
        sig_eff = F.softplus(reg[:, 1] + 2.0).clamp(min=2.0, max=60.0)
        mu_raw = F.softplus(reg[:, 2] + 30.0).clamp(min=2.0, max=160.0)
        sig_raw = F.softplus(reg[:, 3] + 2.0).clamp(min=2.0, max=60.0)
        log_p_grid = F.log_softmax(self.head_grid(h), dim=-1)
        return {
            "ce_eff_mu": mu_eff,
            "ce_eff_sigma": sig_eff,
            "ce_raw_mu": mu_raw,
            "ce_raw_sigma": sig_raw,
            "log_p_grid": log_p_grid,
        }


def _logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(np.exp(np.where(np.isfinite(x), x - m_safe, -np.inf)), axis=axis, keepdims=True)
    res = np.where(s > 0.0, np.log(np.maximum(s, 1e-300)) + m_safe, -np.inf)
    if not keepdims:
        res = np.squeeze(res, axis=axis)
    return res


def infer_query_shared_ce_bag(
    L_kse: np.ndarray,
    *,
    log_prior_se: np.ndarray | None = None,
    beta: float | np.ndarray = 4.0,
    cand_temp: float = 0.0,
    n_iters: int = 1,
    prior_strength: float = 1.0,
    score_mode: str = "expected",
    L_score_kse: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly candidate-permutation-invariant per-scan latent-CE inference on one query bag.

    Args:
        L_kse: `(K, S, E)` log-likelihood tensor used to infer per-scan posterior `q_s(e)`.
        log_prior_se: optional `(S, E)` scan-level log-prior `log p(e | S_s)` (uniform if None).
        beta: scalar or `(S,)` per-scan inverse temperature (e.g., `N_eff(s)` or constant).
        cand_temp: inverse temperature for candidate posterior `pi(c)` in EM (`0.0` = uniform `1/K`!).
        n_iters: number of EM iterations (`1` with `cand_temp=0.0` = closed-form uniform-shortlist posterior).
        prior_strength: multiplier on `log_prior_se`.
        score_mode: `"expected"` (`sum_e q_s(e) * L_score[k, s, e]`) or `"map"` (plug-in argmax_e q_s(e)).
        L_score_kse: optional `(K, S, E)` scores to evaluate under `q_s(e)` (defaults to `L_kse`).

    Returns:
        `(bag_scores (K,), q_se (S, E))`.
    """
    L = np.asarray(L_kse, dtype=np.float64)
    L_sc = L if L_score_kse is None else np.asarray(L_score_kse, dtype=np.float64)
    K, S, E = L.shape
    if log_prior_se is None:
        lp = np.full((S, E), -math.log(E), dtype=np.float64)
    else:
        lp = np.asarray(log_prior_se, dtype=np.float64) * float(prior_strength)
        lp = lp - _logsumexp(lp, axis=-1, keepdims=True)

    b_arr = np.full((S,), float(beta), dtype=np.float64) if np.ndim(beta) == 0 else np.asarray(beta, dtype=np.float64)
    # Candidate weights pi(c): start uniform 1/K (strictly invariant to candidate order)
    log_pi_c = np.full((K,), -math.log(max(K, 1)), dtype=np.float64)
    q_se = np.exp(lp)

    for _ in range(max(1, int(n_iters))):
        # Exact scan-level marginal evidence:
        # log q_s(e) = log p(e | S_s) + log sum_c pi(c) * exp(beta_s * L(c, s, e))
        # Center per-scan across (K, E) for numerical stability (invariant constant per scan!)
        scaled = b_arr[None, :, None] * L  # (K, S, E)
        log_ev = _logsumexp(log_pi_c[:, None, None] + scaled, axis=0)  # (S, E)
        log_q = lp + log_ev
        log_q = log_q - _logsumexp(log_q, axis=-1, keepdims=True)
        q_se = np.exp(log_q)

        if cand_temp > 0.0 and n_iters > 1:
            # Update candidate posterior pi(c) symmetrically across K candidates
            cand_scores = np.sum(L_sc * q_se[None, :, :], axis=(1, 2))  # (K,)
            logits_c = float(cand_temp) * (cand_scores - np.max(cand_scores))
            log_pi_c = logits_c - _logsumexp(logits_c, axis=0)

    if score_mode == "expected":
        bag_scores = np.sum(L_sc * q_se[None, :, :], axis=(1, 2))
    elif score_mode == "map":
        e_star = np.argmax(q_se, axis=-1)  # (S,)
        bag_scores = np.sum(L_sc[:, np.arange(S), e_star], axis=1)
    else:
        raise ValueError(f"Unknown score_mode={score_mode!r}")
    return bag_scores, q_se


def marginalize_ce_bag_lse(
    L_kse: np.ndarray,
    *,
    log_prior_se: np.ndarray | None = None,
    beta: float = 1.0,
) -> np.ndarray:
    """Exact Bayesian per-scan marginal likelihood `sum_s (1/beta) * log sum_e p(e|S_s) exp(beta * L(c, s, e))`.

    NOTE: `beta = 1.0` is exact marginalization over `p(e | S_s)`. Large `beta` approaches per-candidate
    maximization (which can leak on SwapGuard); always verify against SwapGuard!
    """
    L = np.asarray(L_kse, dtype=np.float64)
    _, S, E = L.shape
    if log_prior_se is None:
        lp = np.full((S, E), -math.log(E), dtype=np.float64)
    else:
        lp = np.asarray(log_prior_se, dtype=np.float64)
        lp = lp - _logsumexp(lp, axis=-1, keepdims=True)
    b = float(beta)
    per_scan = _logsumexp(lp[None, :, :] + b * L, axis=-1) / b  # (K, S)
    return np.sum(per_scan, axis=1)


@dataclass(frozen=True)
class AnchoredLatentCEConfig:
    """Zero-parameter anchored query-shared per-scan latent-CE configuration for Forward-v5.

    Evaluates `[native, *ce_grid]` sharing the molecule/DAG/matching trunk ONCE per batch,
    then computes a strictly candidate-permutation-invariant per-scan posterior `q_s(e)` with
    prior mass `p_native_ce` on `native` when scan metadata CE is present and `p_native_nan`
    when CE is missing/<=0.
    """

    ce_grid: tuple[float, ...] = CE_GRID_COMPACT
    p_native_ce: float = 0.50
    p_native_nan: float = 0.20
    beta: float = 8.0

    def __post_init__(self) -> None:
        if not self.ce_grid:
            raise ValueError("AnchoredLatentCEConfig.ce_grid must be non-empty")
        for g in self.ce_grid:
            if not math.isfinite(float(g)) or float(g) <= 0.0:
                raise ValueError(f"AnchoredLatentCEConfig.ce_grid entries must be finite > 0, got {g!r}")
        for name, val in (("p_native_ce", self.p_native_ce), ("p_native_nan", self.p_native_nan)):
            if not math.isfinite(float(val)) or not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"AnchoredLatentCEConfig.{name} must be finite in [0, 1], got {val!r}")
        if not math.isfinite(float(self.beta)) or float(self.beta) <= 0.0:
            raise ValueError(f"AnchoredLatentCEConfig.beta must be finite > 0, got {self.beta!r}")


DEFAULT_ANCHORED_LATENT_CE_CONFIG = AnchoredLatentCEConfig()


def infer_anchored_latent_ce_bag(
    L_kse: np.ndarray,
    has_ce_s: np.ndarray,
    cfg: AnchoredLatentCEConfig = DEFAULT_ANCHORED_LATENT_CE_CONFIG,
) -> tuple[np.ndarray, np.ndarray]:
    """Candidate-permutation-invariant anchored per-scan latent-CE scoring for one bag.

    Args:
        L_kse: `(K, S, 1 + G)` bilateral log-likelihoods where index 0 is `native` and `1..G`
            are sharp single-energy hypotheses at `cfg.ce_grid` (`has_ce = 1.0`).
        has_ce_s: `(S,)` bool array (`True` if scan has finite CE > 0).
        cfg: `AnchoredLatentCEConfig`.

    Returns:
        `(bag_scores (K,), q_se (S, 1 + G))`.
    """
    L = np.asarray(L_kse, dtype=np.float64)
    _, S, E = L.shape
    G = E - 1
    if G < 1:
        raise ValueError(f"Expected E >= 2 hypotheses ([native, *grid]), got {E}")
    has_ce = np.asarray(has_ce_s, dtype=bool)
    if has_ce.shape != (S,):
        raise ValueError(f"has_ce_s shape {has_ce.shape} != ({S},)")

    lp = np.empty((S, E), dtype=np.float64)
    for s_i in range(S):
        pn = float(cfg.p_native_ce if has_ce[s_i] else cfg.p_native_nan)
        pn = min(max(pn, 1e-6), 1.0 - 1e-6)
        pg = (1.0 - pn) / float(G)
        lp[s_i, 0] = math.log(pn)
        lp[s_i, 1:] = math.log(pg)
    return infer_query_shared_ce_bag(L, log_prior_se=lp, beta=float(cfg.beta), cand_temp=0.0, n_iters=1)
