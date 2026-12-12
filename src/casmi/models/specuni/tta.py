"""Zero-retraining shared-trunk Test-Time Adaptation (`SpecUni-TTA`) for SpecUni v2.

Reuses the O(N_mol) shared molecule trunk (`mol_out`: 6L Graphormer + 2L FragmentCascadeBlock +
IonizeHead), graph adjacency, WL uniqueness features, and Head-1 2-cut fragment matches ONCE per batch,
then marginalizes query-shared physical instrument nuisances:

1. **Head 1 Mass Calibration (`delta_ppm in {-5.0, 0.0, +5.0}` ppm):**
   Ultra-fast (~1.5 ms/view) Triton `match_likelihood` + `censored_absence_score` reusing cached
   `log_p_all` & `noise`, combined via candidate-permutation-invariant query-shared Bayesian posterior
   weights `w_v(b) = softmax(log(prior_v) + tau * (LSE_c(ll_v) - LSE_c(ll_0)))`.
2. **Head 2 Shared-Trunk Nuisance Views (`stock 0.45 + grass_soft_01 0.30 + ce_nuisance_grass 0.25`):**
   Reuses `mol_out.atom_states`, `frag_code`, `frag_stat`, `frag_atoms`, and detached Head-1 physical
   residuals ONCE, re-running only `encode_spectrum_once` + `run_head2_cross` (plus lightweight
   `forward_rag_from_base` when a Flash v3 `LibraryEvidence` sidecar is provided).

Exact candidate-permutation invariance and SwapGuard cleanliness hold by construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F

from casmi.e2s.gpumatch import expand, segments
from casmi.forward.kinetics import peak_features as gpu_peak_features
from casmi.isoformer.library_data import LibraryEvidence
from casmi.specuni.data import (
    SharedChunkContext,
    build_gpu_mol_graph_aux,
    build_head2_frags_from_head1,
    build_spec_bag_tensors_gpu,
    compute_wl_for_unified_batch,
)
from casmi.specuni.model import SpecUni


@dataclass(frozen=True)
class SpecUniTTAConfig:
    """Configuration for zero-retraining shared-trunk SpecUni-TTA."""

    # Head-1 mass-calibration grid (ppm) & centered prior
    delta_ppm_grid: tuple[float, ...] = (-5.0, 0.0, 5.0)
    delta_ppm_prior: tuple[float, ...] = (0.20, 0.60, 0.20)
    delta_ppm_tau: float = 0.25
    # Head-2 view weights: (stock, grass_soft_01, ce_nuisance_grass)
    w_stock: float = 0.45
    w_grass: float = 0.30
    w_ce_grass: float = 0.25
    grass_tau_1: float = 0.01
    grass_tau_2: float = 0.005
    ce_fill_nan: float = 30.0
    ce_single_shift: float = 10.0


class SpecUniTTAOut(NamedTuple):
    """Unified stock + TTA outputs (both NoRAG and optional RAG) from ONE shared-trunk pass."""

    # Stock scores
    score_stock_norag: torch.Tensor  # (B_q, C)
    score_stock_rag: torch.Tensor | None  # (B_q, C)
    ll_fwd_stock: torch.Tensor  # (B_q, C)
    ll_ion: torch.Tensor  # (B_q, C)
    r_cross_stock: torch.Tensor  # (B_q, C)
    s_duel: torch.Tensor  # (B_q, C)
    p_absent_stock: torch.Tensor  # (B_q,)
    bag_spec_gate: torch.Tensor  # (B_q,)
    # TTA scores
    score_tta_norag: torch.Tensor  # (B_q, C)
    score_tta_rag: torch.Tensor | None  # (B_q, C)
    ll_fwd_tta: torch.Tensor  # (B_q, C)
    r_cross_tta_norag: torch.Tensor  # (B_q, C)
    r_cross_tta_rag: torch.Tensor | None  # (B_q, C)
    p_absent_tta: torch.Tensor  # (B_q,)


def _soft_grass_spec_batch(spec_batch: dict[str, torch.Tensor], tau: float) -> dict[str, torch.Tensor]:
    """Return a shallow-copied `spec_batch` with per-scan renormalized soft-grass peak weights."""
    out = dict(spec_batch)
    w = spec_batch["w"].float()
    pv = spec_batch["peak_valid"]
    si = spec_batch["scan_idx"].long()
    B_q, P = w.shape
    n_s = int(spec_batch["s_valid"].shape[1])

    w_soft = torch.where(pv, w * (w / (w + float(tau))), torch.zeros_like(w))
    # Renormalize per (bag, scan) so each live scan retains unit mass
    flat_bs = (torch.arange(B_q, device=w.device)[:, None] * n_s + si.clamp(0, n_s - 1)).reshape(-1)
    scan_sum = torch.zeros(B_q * n_s, dtype=torch.float32, device=w.device).scatter_add_(
        0, flat_bs, w_soft.reshape(-1)
    )
    denom = scan_sum[flat_bs].view(B_q, P)
    w_renorm = torch.where(pv & (denom > 1e-8), w_soft / denom.clamp(min=1e-8), w)
    out["w"] = w_renorm.to(spec_batch["w"].dtype)
    return out


def _transform_ce_nuisance(ce: torch.Tensor, valid: torch.Tensor, *, fill_nan: float = 30.0, shift: float = 10.0) -> torch.Tensor:
    """Apply physical CE nuisance transform: stepped->NaN fallback, NaN->fill_nan, single->+shift eV."""
    out = ce.float().clone()
    finite = torch.isfinite(out) & (out > 0.0)
    out = torch.where(finite, out, torch.full_like(out, math.nan))
    n_ce = finite.sum(dim=-1)
    is_nan = (n_ce == 0) & valid
    is_single = (n_ce == 1) & valid
    is_stepped = (n_ce >= 2) & valid

    # 1. Stepped-CE -> NaN (energy-agnostic fallback for unseen stepped-CE instruments)
    out = torch.where(is_stepped[..., None], torch.full_like(out, math.nan), out)
    # 2. Missing CE -> fill_nan eV
    fill = torch.full_like(out, math.nan)
    fill[..., 0] = float(fill_nan)
    out = torch.where(is_nan[..., None], fill, out)
    # 3. Single CE -> shifted by +shift eV (clamped to [5, 150])
    shifted = torch.where(finite, (out + float(shift)).clamp(min=5.0, max=150.0), out)
    out = torch.where(is_single[..., None], shifted, out)
    return out.to(ce.dtype)


def _ce_grass_spec_batch(
    spec_batch: dict[str, torch.Tensor], *, tau: float = 0.005, fill_nan: float = 30.0, shift: float = 10.0
) -> dict[str, torch.Tensor]:
    """Apply combined soft-grass + CE nuisance transform to `spec_batch`."""
    out = _soft_grass_spec_batch(spec_batch, tau=tau)
    out["ce"] = _transform_ce_nuisance(spec_batch["ce"], spec_batch["peak_valid"], fill_nan=fill_nan, shift=shift)
    out["s_ce"] = _transform_ce_nuisance(spec_batch["s_ce"], spec_batch["s_valid"], fill_nan=fill_nan, shift=shift)
    return out


def _aggregate_inst_to_bag_cand(
    inst_val: torch.Tensor,  # (S,)
    inst_to_bag: torch.Tensor,  # (S,)
    inst_to_cand: torch.Tensor,  # (S,)
    inst_valid: torch.Tensor,  # (S,)
    cand_valid: torch.Tensor,  # (B_q, C)
) -> torch.Tensor:
    B_q, C = cand_valid.shape
    dev = inst_val.device
    flat_bc = (inst_to_bag.clamp(0, B_q - 1) * C + inst_to_cand.clamp(0, C - 1)).long()
    iv_f = inst_valid.float()
    cnt_bc = torch.zeros(B_q * C, dtype=torch.float32, device=dev).scatter_add_(0, flat_bc, iv_f).clamp(min=1.0)
    val_sum = torch.zeros(B_q * C, dtype=torch.float32, device=dev).scatter_add_(0, flat_bc, inst_val.float() * iv_f)
    out = (val_sum / cnt_bc).view(B_q, C)
    return torch.where(cand_valid, out, torch.zeros_like(out))


@torch.no_grad()
def run_specuni_tta_from_raw(
    model: SpecUni,
    raw: dict[str, torch.Tensor],
    shape,
    meta: dict[str, torch.Tensor],
    *,
    library: LibraryEvidence | None = None,
    tta_cfg: SpecUniTTAConfig | None = None,
    chunk_k: int = 32,
    hits: int = 8,
    shared_ctx: SharedChunkContext | None = None,
    overflow_stats: dict[str, int] | None = None,
) -> SpecUniTTAOut:
    """Run ONE shared-trunk pass returning BOTH stock and `SpecUni-TTA` (NoRAG + optional RAG) scores."""
    cfg_tta = tta_cfg or SpecUniTTAConfig()
    cand_mol = meta["cand_mol"]
    cand_valid = meta["cand_valid"]
    dev = cand_mol.device
    B_q, C = cand_mol.shape
    S = int(shape.spectra)
    Q = int(shape.peaks)
    G = int(meta["group_bag"].shape[0])
    inst_valid = meta["inst_valid"]
    inst_cand = meta["inst_to_cand"]

    if shared_ctx is not None:
        batch = shared_ctx.batch
        physical = shared_ctx.physical
        mol_bond_adj = shared_ctx.mol_bond_adj
        mol_is_hetero = shared_ctx.mol_is_hetero
        mol_n_frags = shared_ctx.mol_n_frags
        u_atom_cand = shared_ctx.u_atom_cand
        row_wl_u = shared_ctx.row_wl_u
        precomputed_match = shared_ctx.precomputed_match
        precomputed_form_atoms = shared_ctx.form_atoms
        precomputed_spd_arom = shared_ctx.mol_spd_arom
        nl_static_feat = shared_ctx.nl_static_feat
    else:
        batch, physical = expand(raw, shape)
        if "peak_feat" not in batch:
            s_peaks = raw["s_peaks"].long()
            up_spec, _, up_valid, _ = segments(s_peaks, int(shape.upeaks))
            up_spec_pad = torch.where(up_valid, up_spec, int(s_peaks.shape[0]))
            up_feat = gpu_peak_features(
                raw["p_mz"].double(),
                raw["p_w"].float(),
                up_spec_pad,
                raw["s_pmz"].double(),
                s_peaks,
            )
            up_feat = torch.where(up_valid[:, None], up_feat, torch.zeros_like(up_feat))
            batch["peak_feat"] = up_feat[physical["peak_u"].long()]
        mol_bond_adj, mol_is_hetero, mol_n_frags = build_gpu_mol_graph_aux(raw, shape, a_max=model.cfg.a_max)
        u_atom_cand, row_wl_u = compute_wl_for_unified_batch(
            raw,
            shape,
            cand_mol,
            cand_valid,
            meta["inst_to_bag"],
            inst_cand,
            inst_valid,
            a_max=model.cfg.a_max,
            f_cap=meta.get("wl_f_cap"),
            u_cap=meta.get("wl_u_cap"),
        )
        precomputed_match = None
        precomputed_form_atoms = None
        precomputed_spd_arom = None
        nl_static_feat = None

    # 1. Shared Molecule Trunk ONCE (O(N_mol))
    mol_out = model.encode_molecules_once(
        batch,
        meta["physchem"],
        mol_bond_adj=mol_bond_adj,
        mol_is_hetero=mol_is_hetero,
        precomputed_spd_arom=precomputed_spd_arom,
    )

    # 3. Stock Head 1 ONCE (with TTA cache for 1.5 ms delta_ppm views!)
    eff_edges = (
        int(shared_ctx.match_edges)
        if (shared_ctx is not None and int(getattr(shared_ctx, "match_edges", 0)) > 0)
        else int(shape.edges)
    )
    eff_hits = int(getattr(shared_ctx, "match_hits", hits)) if shared_ctx is not None else int(hits)
    fwd_ev = model.run_head1_forward(
        mol_out,
        batch,
        physical,
        edges=eff_edges,
        hits=eff_hits,
        row_wl_u=row_wl_u,
        return_tta_cache=True,
        precomputed_match=precomputed_match,
        overflow_stats=overflow_stats,
    )

    # 3b. Head-1 Query-Shared `delta_ppm` Bayesian Marginalization IMMEDIATELY so `_tta_*` cache is freed before Head 2!
    with torch.autocast(dev.type, enabled=False):
        ll_0 = _aggregate_inst_to_bag_cand(
            fwd_ev["bilateral_ll"], meta["inst_to_bag"], inst_cand, inst_valid, cand_valid
        )
        ll_views: list[torch.Tensor] = []
        lse_views: list[torch.Tensor] = []
        for dppm in cfg_tta.delta_ppm_grid:
            if abs(dppm) < 1e-9:
                ll_v = ll_0
            else:
                bilat_v = model.score_head1_delta_ppm_only(
                    fwd_ev, batch, physical, delta_ppm=dppm, edges=eff_edges, hits=eff_hits
                )
                ll_v = _aggregate_inst_to_bag_cand(
                    bilat_v, meta["inst_to_bag"], inst_cand, inst_valid, cand_valid
                )
            ll_views.append(ll_v)
            lse_views.append(torch.logsumexp(ll_v.masked_fill(~cand_valid, -1e9), dim=1))

        ll_stack = torch.stack(ll_views, dim=0)  # (V, B_q, C)
        lse_stack = torch.stack(lse_views, dim=0)  # (V, B_q)
        log_prior = torch.tensor(cfg_tta.delta_ppm_prior, dtype=torch.float32, device=dev).clamp(min=1e-6).log()[:, None]
        zero_idx = min(range(len(cfg_tta.delta_ppm_grid)), key=lambda i: abs(cfg_tta.delta_ppm_grid[i]))
        lse_delta = (lse_stack - lse_stack[zero_idx : zero_idx + 1]).clamp(-20.0, 20.0)
        w_post = F.softmax(log_prior + float(cfg_tta.delta_ppm_tau) * lse_delta, dim=0)  # (V, B_q)
        ll_fwd_tta = (w_post[:, :, None] * ll_stack).sum(dim=0)
        ll_fwd_tta = torch.where(cand_valid, ll_fwd_tta, torch.zeros_like(ll_fwd_tta))

    # Free Head-1 TTA cache tensors immediately BEFORE Head 2/3 to keep peak FP16 VRAM < 5 GiB!
    for k in (
        "_tta_log_p_all",
        "_tta_row_logits_k",
        "_tta_live",
        "_tta_log_pi",
        "_tta_f_obs",
        "_tta_smooth_log_m",
        "_tta_match_tup",
    ):
        fwd_ev.pop(k, None)

    # 4. Dense spectrum bag + alignment tensors ONCE
    if shared_ctx is not None:
        spec_batch = shared_ctx.spec_batch
        group_inst = shared_ctx.group_inst
        group_valid = shared_ctx.group_valid
        gpeak_group = shared_ctx.gpeak_group
        gpeak_valid = shared_ctx.gpeak_valid
        gp_idx = shared_ctx.gp_idx
        rep_inst = shared_ctx.rep_inst
        rep_gp = shared_ctx.rep_gp
        grid_peak_idx = shared_ctx.grid_peak_idx
    else:
        if "sb_mz" in meta and "peak_scan_local" in meta:
            spec_batch = {k[3:]: v for k, v in meta.items() if k.startswith("sb_")}
            peak_scan_local = meta["peak_scan_local"]
        else:
            spec_batch, peak_scan_local = build_spec_bag_tensors_gpu(
                raw, shape, meta["bag_scans"], meta["bag_s_valid"], p_max=model.cfg.p_max, s_max=model.cfg.s_max
            )

        inst_group = meta["inst_group"]

        gi_flat = torch.full(((G + 1) * C,), S - 1, dtype=torch.long, device=dev)
        gv_flat = torch.zeros(((G + 1) * C,), dtype=torch.bool, device=dev)
        slot_id = torch.where(inst_valid, inst_group.clamp(0, G) * C + inst_cand.clamp(0, C - 1), G * C)
        gi_flat.scatter_(0, slot_id, torch.where(inst_valid, torch.arange(S, device=dev), S - 1))
        gv_flat.scatter_(0, slot_id, inst_valid & (inst_group < G))
        group_inst = gi_flat[: G * C].view(G, C)
        group_valid = gv_flat[: G * C].view(G, C) & meta["group_real"][:, None]

        s_peaks = raw["s_peaks"].long()
        g_npk = torch.where(meta["group_real"], s_peaks[meta["group_spec"].clamp(0, shape.uspectra - 1)], 0)
        gpeaks_cap = int(meta["gpeaks_cap"]) if "gpeaks_cap" in meta else max(int(g_npk.sum().item()), 1)
        gpeak_group, gpeak_local, gpeak_valid, _ = segments(g_npk, gpeaks_cap)

        inst_isp = torch.where(inst_valid, raw["i_spec"].long(), 0)
        inst_npk = torch.where(inst_valid, s_peaks[inst_isp], 0)
        inst_pstart = torch.cumsum(inst_npk, dim=0) - inst_npk

        inst_rk = group_inst[gpeak_group, :]
        gp_idx = (inst_pstart[inst_rk] + gpeak_local[:, None]).clamp(max=Q - 1)
        first_v = group_valid.float().argmax(dim=-1)
        rep_inst = group_inst[torch.arange(G, device=dev), first_v]
        rep_gp = gp_idx[torch.arange(gpeaks_cap, device=dev), first_v[gpeak_group]]

        s_cap = int(meta["bag_s_valid"].shape[1])
        bs_to_g = meta["bs_to_g"]
        p_spos = peak_scan_local[..., 0]
        p_loc = peak_scan_local[..., 1]
        p_has = p_spos >= 0
        b_ar = torch.arange(B_q, device=dev)[:, None]
        p_gid = torch.where(p_has, bs_to_g[b_ar, p_spos.clamp(0, s_cap - 1)], -1)
        p_gid_ok = p_gid >= 0
        p_inst = group_inst[p_gid.clamp(0, G - 1)]
        p_flat = (inst_pstart[p_inst] + p_loc[:, :, None].clamp(min=0)).clamp(0, Q - 1)
        P_cur = spec_batch["mz"].shape[1]
        grid_peak_idx = torch.where(
            p_gid_ok[:, None, :] & cand_valid[:, :, None],
            p_flat.transpose(1, 2),
            torch.full((B_q, C, P_cur), -1, dtype=torch.long, device=dev),
        )

    frag_code, frag_stat, frag_atoms = build_head2_frags_from_head1(
        fwd_ev,
        raw,
        physical,
        grid_peak_idx,
        cand_mol,
        cand_valid,
        a_max=model.cfg.a_max,
        use_real_frag_atoms=model.cfg.use_real_frag_atoms,
        precomputed_form_atoms=precomputed_form_atoms,
    )

    # 5. Stock forward (NoRAG) ONCE (populate view-invariant Head-2 TTA cache when active)
    if nl_static_feat is None and (model.spec.nl_bias is not None or model.cross_nl_bias is not None):
        from casmi.treecross.model import NeutralLossPairBias

        nl_static_feat = NeutralLossPairBias.compute_static_features(
            spec_batch["mz"], spec_batch["pmz"], spec_batch["peak_valid"]
        )
    tta_h2_cache: dict | None = (
        {}
        if (not model.cfg.use_in_context_library and model.grammar_free_nl is None)
        else None
    )
    qp_tuple_0 = model.encode_spectrum_once(
        spec_batch, bag_ion_feat=meta.get("bag_ion_feat"), nl_static_feat=nl_static_feat
    )
    out_0 = model.forward_unified(
        mol_out=mol_out,
        spec_batch=spec_batch,
        fwd_ev=fwd_ev,
        cand_mol=cand_mol,
        cand_valid=cand_valid,
        cand_formula_id=meta["cand_formula_id"],
        mol_bond_adj=mol_bond_adj,
        mol_is_hetero=mol_is_hetero,
        mol_n_frags=mol_n_frags,
        frag_code=frag_code,
        frag_stat=frag_stat,
        frag_atoms=frag_atoms,
        u_atom_cand=u_atom_cand,
        inst_to_bag=meta["inst_to_bag"],
        inst_to_cand=inst_cand,
        inst_valid=inst_valid,
        grid_peak_idx=grid_peak_idx,
        group_bag=meta["group_bag"],
        group_inst=group_inst,
        group_valid=group_valid,
        group_real=meta["group_real"],
        gpeak_group=gpeak_group,
        gpeak_valid=gpeak_valid,
        gp_idx=gp_idx,
        rep_inst=rep_inst,
        rep_gp=rep_gp,
        bag_ion_feat=meta.get("bag_ion_feat"),
        ion_obs=meta.get("ion_obs"),
        library=None,
        chunk_k=chunk_k,
        qp_precomputed=qp_tuple_0,
        tta_h2_cache=tta_h2_cache,
        nl_static_feat=nl_static_feat,
    )

    # Stock RAG directly from cached out_0.h_base (or full forward_unified when in-context library is active)
    has_rag = bool(library is not None and (model.lib_readout is not None or model.cfg.use_in_context_library))
    if has_rag:
        if model.cfg.use_in_context_library:
            out_0_rag = model.forward_unified(
                mol_out=mol_out,
                spec_batch=spec_batch,
                fwd_ev=fwd_ev,
                cand_mol=cand_mol,
                cand_valid=cand_valid,
                cand_formula_id=meta["cand_formula_id"],
                mol_bond_adj=mol_bond_adj,
                mol_is_hetero=mol_is_hetero,
                mol_n_frags=mol_n_frags,
                frag_code=frag_code,
                frag_stat=frag_stat,
                frag_atoms=frag_atoms,
                u_atom_cand=u_atom_cand,
                inst_to_bag=meta["inst_to_bag"],
                inst_to_cand=inst_cand,
                inst_valid=inst_valid,
                grid_peak_idx=grid_peak_idx,
                group_bag=meta["group_bag"],
                group_inst=group_inst,
                group_valid=group_valid,
                group_real=meta["group_real"],
                gpeak_group=gpeak_group,
                gpeak_valid=gpeak_valid,
                gp_idx=gp_idx,
                rep_inst=rep_inst,
                rep_gp=rep_gp,
                bag_ion_feat=meta.get("bag_ion_feat"),
                ion_obs=meta.get("ion_obs"),
                library=library,
                chunk_k=chunk_k,
                qp_precomputed=qp_tuple_0,
            )
            r_cross_0_rag = out_0_rag.r_cross
            score_stock_rag = out_0_rag.score
            s_duel_rag = out_0_rag.s_duel
        else:
            out_0_rag = model.forward_rag_from_base(
                h_base=out_0.h_base,
                qp=qp_tuple_0[0],
                w=qp_tuple_0[2],
                peak_valid=qp_tuple_0[3],
                cand_valid=cand_valid,
                cand_formula_id=meta["cand_formula_id"],
                ll_fwd=out_0.ll_fwd,
                ll_ion=out_0.ll_ion,
                s_duel=out_0.s_duel,
                explained_bag=out_0.explained_bag,
                unmatched_bag=out_0.unmatched_bag,
                bag_spec_gate=out_0.bag_spec_gate,
                library=library,
                r_rec=out_0.r_rec,
                r_gf=out_0.r_gf,
                s_bilat=out_0.s_bilat,
                score_0=out_0.score,
            )
            r_cross_0_rag = out_0_rag.r_cross
            score_stock_rag = out_0_rag.score
            s_duel_rag = out_0.s_duel
    else:
        r_cross_0_rag = None
        score_stock_rag = None
        s_duel_rag = out_0.s_duel

    # 6. Head-2 Shared-Trunk Nuisance Views (grass_soft_01 + ce_nuisance_grass)
    # Build detached per-peak & bag physical summaries ONCE for reuse across views
    with torch.autocast(dev.type, enabled=False):
        gp_valid = grid_peak_idx >= 0
        gp_safe = grid_peak_idx.clamp(0, Q - 1)
        phys_res_peak = (
            torch.stack(
                [
                    fwd_ev["log_p_det_peak"].detach()[gp_safe] / 10.0,
                    fwd_ev["gain"].detach()[gp_safe].asinh(),
                    fwd_ev["resp"].detach()[gp_safe],
                    fwd_ev["supported"].detach()[gp_safe],
                    fwd_ev["dmz_ppm"].detach()[gp_safe],
                ],
                dim=-1,
            )
            * gp_valid[..., None].float()
        )
        cnt_c = cand_valid.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        ll_mean_q = (out_0.ll_fwd.detach() * cand_valid.float()).sum(dim=1, keepdim=True) / cnt_c
        ll_diff_q = torch.where(cand_valid, (out_0.ll_fwd.detach() - ll_mean_q).asinh(), torch.zeros_like(out_0.ll_fwd))
        phys_bag_summary = torch.stack([ll_diff_q, out_0.explained_bag.detach(), out_0.unmatched_bag.detach()], dim=-1)

        mass_cal_peak_tta: torch.Tensor | None = None
        mass_cal_bag_tta: torch.Tensor | None = None
        bilat_bag_tta: torch.Tensor | None = None
        flat_bc = (meta["inst_to_bag"].clamp(0, B_q - 1) * C + inst_cand.clamp(0, C - 1)).long()
        iv_f = inst_valid.float()
        cnt_bc = torch.zeros(B_q * C, dtype=torch.float32, device=dev).scatter_add_(0, flat_bc, iv_f).clamp(min=1.0)
        if model.cfg.use_mass_self_cal and "dmz_ppm_cal" in fwd_ev:
            dmz_p_tta = fwd_ev["dmz_ppm"].detach()[gp_safe]
            dmz_cal_p_tta = fwd_ev["dmz_ppm_cal"].detach()[gp_safe]
            mass_cal_peak_tta = torch.stack([dmz_cal_p_tta, dmz_p_tta - dmz_cal_p_tta], dim=-1) * gp_valid[..., None].float()
            mc_sum = torch.zeros((B_q * C, 3), dtype=torch.float32, device=dev).scatter_add_(
                0, flat_bc[:, None].expand(-1, 3), fwd_ev["mass_cal_inst"].detach().float() * iv_f[:, None]
            )
            mass_cal_bag_tta = (mc_sum / cnt_bc[:, None]).view(B_q, C, 3) * cand_valid[..., None].float()
        if model.cfg.use_bilat_unmatched and "bilat_unm_feat" in fwd_ev:
            bf_sum = torch.zeros((B_q * C, 4), dtype=torch.float32, device=dev).scatter_add_(
                0, flat_bc[:, None].expand(-1, 4), fwd_ev["bilat_unm_feat"].detach().float() * iv_f[:, None]
            )
            bilat_bag_tta = (bf_sum / cnt_bc[:, None]).view(B_q, C, 4) * cand_valid[..., None].float()

    r_cross_tta_norag = float(cfg_tta.w_stock) * out_0.r_cross.float()
    r_cross_tta_rag = (float(cfg_tta.w_stock) * r_cross_0_rag.float()) if has_rag else None

    view_specs = (
        (cfg_tta.w_grass, _soft_grass_spec_batch(spec_batch, tau=cfg_tta.grass_tau_1)),
        (
            cfg_tta.w_ce_grass,
            _ce_grass_spec_batch(
                spec_batch, tau=cfg_tta.grass_tau_2, fill_nan=cfg_tta.ce_fill_nan, shift=cfg_tta.ce_single_shift
            ),
        ),
    )
    try:
        for vw, sb_v in view_specs:
            if vw <= 0.0:
                continue
            qp_v, _zs_v, w_v, pv_v, sv_v, _se_v = model.encode_spectrum_once(
                sb_v, bag_ion_feat=meta.get("bag_ion_feat"), nl_static_feat=nl_static_feat
            )
            n_scans_cap = int(sv_v.shape[1])
            _hc_v, rc_v_nr, _lo_v, hb_v = model.run_head2_cross(
                qp_v,
                sb_v["mz"],
                sb_v["pmz"],
                w_v,
                pv_v,
                sb_v["scan_idx"],
                sb_v["ce"],
                sb_v["ann"],
                n_scans_cap,
                mol_out.atom_states,
                mol_out.atom_valid,
                mol_bond_adj,
                mol_is_hetero,
                mol_n_frags,
                cand_mol,
                cand_valid,
                frag_code,
                frag_stat,
                frag_atoms,
                phys_res_peak,
                phys_bag_summary,
                u_atom_cand=u_atom_cand,
                cand_formula_id=meta["cand_formula_id"],
                library=None,
                adduct=sb_v["adduct"],
                polarity=sb_v["polarity"],
                mass_cal_peak=mass_cal_peak_tta,
                mass_cal_bag=mass_cal_bag_tta,
                bilat_bag=bilat_bag_tta,
                checkpoint_layers=False,
                tta_h2_cache=tta_h2_cache,
                nl_static_feat=nl_static_feat,
            )
            if out_0.r_rec is not None:
                rc_v_nr = rc_v_nr + out_0.r_rec.to(rc_v_nr.dtype)
            r_gf_v = getattr(model, "_last_gf_ll_bag", None)
            r_cross_tta_norag = r_cross_tta_norag + float(vw) * rc_v_nr.float()
            if has_rag:
                if model.cfg.use_in_context_library:
                    _hc_vr, rc_v_rg, _lo_vr, _hb_vr = model.run_head2_cross(
                        qp_v,
                        sb_v["mz"],
                        sb_v["pmz"],
                        w_v,
                        pv_v,
                        sb_v["scan_idx"],
                        sb_v["ce"],
                        sb_v["ann"],
                        n_scans_cap,
                        mol_out.atom_states,
                        mol_out.atom_valid,
                        mol_bond_adj,
                        mol_is_hetero,
                        mol_n_frags,
                        cand_mol,
                        cand_valid,
                        frag_code,
                        frag_stat,
                        frag_atoms,
                        phys_res_peak,
                        phys_bag_summary,
                        u_atom_cand=u_atom_cand,
                        cand_formula_id=meta["cand_formula_id"],
                        library=library,
                        adduct=sb_v["adduct"],
                        polarity=sb_v["polarity"],
                        checkpoint_layers=False,
                        tta_h2_cache=tta_h2_cache,
                        nl_static_feat=nl_static_feat,
                    )
                    r_cross_tta_rag = r_cross_tta_rag + float(vw) * rc_v_rg.float()
                else:
                    out_v_rag = model.forward_rag_from_base(
                        h_base=hb_v,
                        qp=qp_v,
                        w=w_v,
                        peak_valid=pv_v,
                        cand_valid=cand_valid,
                        cand_formula_id=meta["cand_formula_id"],
                        ll_fwd=ll_fwd_tta,
                        ll_ion=out_0.ll_ion,
                        s_duel=out_0.s_duel,
                        explained_bag=out_0.explained_bag,
                        unmatched_bag=out_0.unmatched_bag,
                        bag_spec_gate=out_0.bag_spec_gate,
                        library=library,
                        r_rec=out_0.r_rec,
                        r_gf=r_gf_v,
                        s_bilat=out_0.s_bilat,
                    )
                    r_cross_tta_rag = r_cross_tta_rag + float(vw) * out_v_rag.r_cross.float()
    finally:
        if tta_h2_cache is not None:
            tta_h2_cache.clear()

    # 8. Combine final TTA scores & calibrated p_absent
    with torch.autocast(dev.type, enabled=False):
        ll_fwd_tta_eff = out_0.ll_fwd.float() if (model.cfg.use_zeroce_multice_head1 and "multice_bilateral_ll" in fwd_ev) else ll_fwd_tta
        score_tta_norag = model.combine_scores(
            ll_fwd_tta_eff, out_0.ll_ion, r_cross_tta_norag, out_0.s_duel, cand_valid, s_bilat=out_0.s_bilat
        )
        score_tta_rag = (
            model.combine_scores(
                ll_fwd_tta_eff, out_0.ll_ion, r_cross_tta_rag, s_duel_rag, cand_valid, s_bilat=out_0.s_bilat
            )
            if has_rag and r_cross_tta_rag is not None
            else None
        )
        max_lib_sim = None
        if library is not None and hasattr(library, "donor") and library.donor is not None:
            max_lib_sim = library.donor[..., 0].float().amax(dim=1)
        _, p_abs_tta = model.run_head4_absent(
            qp_tuple_0[0],
            qp_tuple_0[3],
            score_tta_rag if score_tta_rag is not None else score_tta_norag,
            cand_valid,
            out_0.explained_bag,
            out_0.unmatched_bag,
            out_0.bag_spec_gate,
            max_lib_sim=max_lib_sim,
        )
        p_abs_stock = out_0.p_absent if out_0.p_absent is not None else torch.zeros(B_q, dtype=torch.float32, device=dev)
        p_abs_tta_out = p_abs_tta if p_abs_tta is not None else p_abs_stock

    return SpecUniTTAOut(
        score_stock_norag=out_0.score.float(),
        score_stock_rag=score_stock_rag.float() if score_stock_rag is not None else None,
        ll_fwd_stock=out_0.ll_fwd.float(),
        ll_ion=out_0.ll_ion.float(),
        r_cross_stock=out_0.r_cross.float(),
        s_duel=out_0.s_duel.float(),
        p_absent_stock=p_abs_stock.float(),
        bag_spec_gate=out_0.bag_spec_gate.float(),
        score_tta_norag=score_tta_norag.float(),
        score_tta_rag=score_tta_rag.float() if score_tta_rag is not None else None,
        ll_fwd_tta=ll_fwd_tta.float(),
        r_cross_tta_norag=r_cross_tta_norag.float(),
        r_cross_tta_rag=r_cross_tta_rag.float() if r_cross_tta_rag is not None else None,
        p_absent_tta=p_abs_tta_out.float(),
    )
