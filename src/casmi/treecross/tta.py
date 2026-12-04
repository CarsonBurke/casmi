"""Shared-molecule Test-Time Adaptation (TTA) for frozen TreeCrossFormer checkpoints.

Reuses the condition-independent molecule encoder (`model.mol`: GraphTower + CountFP)
and exact Triton 2-cut fragment matching (`frag_code`, `frag_stat`, `frag_atoms`) ONCE
per chunk, then evaluates compact physical nuisance views through `model.spec` +
`model._score_cross`:

1. Grass-safe peak filtering / reweighting (`soft`, `clip`, `power`) with exact
   recomputed per-scan `s_energy` and normalized weights `w`.
2. Collision-energy physics (`CE_eff` grid `{15, 30, 50}` eV on `CE=NaN` scans;
   individual stepped energies `{E_0, E_1, E_2}` and `CE=NaN` fallback on stepped-CE).
3. Candidate-permutation-invariant dead/ringing scan veto protecting `e_min` and
   multi-scan pooling on H1 and NP500.

Because TreeCross-v7b has `use_comparative=False` (pure pairwise cross-encoder) and
all view-level pooling / dead-scan masks are symmetric in candidate order, exact
candidate-permutation invariance holds by construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch

from casmi.inverse.annotate import A_MATCHED
from casmi.treecross.model import (
    TreeCrossFormer,
    _apply_dead_scan_veto,
    _apply_soft_grass_and_energy,
)


@dataclass(frozen=True)
class TreeCrossViewSpec:
    """One physical test-time nuisance view for TreeCross-TTA."""

    name: str
    ce_mode: str = "stock"  # stock | nan | fill_nan | shift | step_idx | step_nan
    ce_value: float = 0.0
    grass_mode: str = "none"  # none | soft | clip | power
    grass_param: float = 0.01
    grass_min_peaks: int = 8
    veto_dead_scans: bool = False
    veto_min_expl: float = 0.10
    veto_good_thresh: float = 0.25


class TreeCrossMolCache(NamedTuple):
    """Condition-independent molecule embeddings cached ONCE per chunk."""

    z_mol: torch.Tensor
    mol_atoms: torch.Tensor
    mol_atom_valid: torch.Tensor
    mol_bond_adj: torch.Tensor
    mol_is_hetero: torch.Tensor
    mol_n_frags: torch.Tensor


@torch.no_grad()
def encode_treecross_molecules(
    model: TreeCrossFormer,
    batch: dict[str, torch.Tensor],
) -> TreeCrossMolCache:
    """Run `model.mol` ONCE per chunk."""
    N_mol = batch["g_len"].shape[0]
    z_mol, mol_atoms, mol_atom_valid, mol_bond_adj, mol_is_hetero = model.mol(batch, N_mol)
    if "mol_n_frags" in batch:
        mol_n_frags = batch["mol_n_frags"][:N_mol].float()
    else:
        mol_n_frags = torch.zeros((N_mol,), dtype=torch.float32, device=z_mol.device)
    return TreeCrossMolCache(
        z_mol=z_mol,
        mol_atoms=mol_atoms,
        mol_atom_valid=mol_atom_valid,
        mol_bond_adj=mol_bond_adj,
        mol_is_hetero=mol_is_hetero,
        mol_n_frags=mol_n_frags,
    )


def _transform_ce_tensor(
    ce: torch.Tensor,
    valid: torch.Tensor,
    *,
    ce_mode: str,
    ce_value: float = 0.0,
) -> torch.Tensor:
    """Transform `(..., MAX_CE_VALUES)` CE tensor according to `ce_mode`."""
    if ce_mode == "stock":
        return ce
    out = ce.float().clone()
    finite = torch.isfinite(out) & (out > 0.0)
    out = torch.where(finite, out, torch.full_like(out, math.nan))
    n_ce = finite.sum(dim=-1)
    is_nan = (n_ce == 0) & valid
    is_single = (n_ce == 1) & valid
    is_stepped = (n_ce >= 2) & valid

    if ce_mode == "nan":
        return torch.full_like(out, math.nan)
    if ce_mode == "fill_nan":
        fill = torch.full_like(out, math.nan)
        fill[..., 0] = float(ce_value)
        return torch.where(is_nan[..., None], fill, out)
    if ce_mode == "shift":
        shifted = torch.where(finite, (out + float(ce_value)).clamp(min=2.0, max=150.0), out)
        return torch.where(is_single[..., None], shifted, out)
    if ce_mode == "step_nan":
        return torch.where(is_stepped[..., None], torch.full_like(out, math.nan), out)
    if ce_mode == "step_idx":
        j = int(round(ce_value))
        srt = torch.sort(torch.where(finite, out, torch.inf), dim=-1).values
        idx = torch.clamp(torch.full_like(n_ce, j), max=(n_ce - 1).clamp(min=0))
        picked = srt.gather(-1, idx[..., None]).squeeze(-1)
        single = torch.full_like(out, math.nan)
        single[..., 0] = torch.where(torch.isfinite(picked), picked, math.nan)
        return torch.where(is_stepped[..., None], single, out)
    raise ValueError(f"unknown ce_mode={ce_mode!r}")


def _recompute_scan_energy(
    mz: torch.Tensor,
    pmz: torch.Tensor,
    w: torch.Tensor,
    peak_valid: torch.Tensor,
    scan_idx: torch.Tensor,
    s_valid: torch.Tensor,
    *,
    grass_schema: bool = False,
) -> torch.Tensor:
    """Vectorized GPU equivalent of `casmi.treecross.data._scan_energy_features` -> `(B_q, S, 4)`.

    When `grass_schema=False` (default for `grass_tau == 0.0` checkpoints), matches
    `data._scan_energy_features` `[norm_entropy, max_w, low_mz_frac, mean_rel_loss]`.
    When `grass_schema=True` (`grass_tau > 0.0`), matches `model._recompute_scan_energy_dense`
    `[f_prec, mean_rmz, std_rmz, w_ent]`.
    """
    B_q, P = mz.shape
    S = s_valid.shape[1]
    dev = mz.device
    with torch.autocast(dev.type, enabled=False):
        si = scan_idx.clamp(0, S - 1)
        wv = torch.where(peak_valid, w.float().clamp(min=0.0), 0.0)
        mz32 = mz.float()
        pmz32 = pmz.float().clamp(min=1.0)

        def _sum_s(vals: torch.Tensor) -> torch.Tensor:
            return torch.zeros((B_q, S), dtype=torch.float32, device=dev).scatter_add_(1, si, vals)

        w_sum = _sum_s(wv).clamp(min=1e-8)
        n_pk = _sum_s(peak_valid.float()).clamp(min=2.0)
        if grass_schema:
            rel_mz = (mz32 / pmz32).clamp(0.0, 1.2)
            is_prec = ((mz32 - pmz32).abs() <= 1.5).float()
            neg_wlw = -wv * torch.log(wv.clamp(min=1e-8))
            f_prec = (_sum_s(wv * is_prec) / w_sum).clamp(0.0, 1.0)
            mean_rmz = (_sum_s(wv * rel_mz) / w_sum).clamp(0.0, 1.2)
            mean_rmz2 = _sum_s(wv * rel_mz.square()) / w_sum
            std_rmz = torch.sqrt((mean_rmz2 - mean_rmz.square()).clamp(min=0.0) + 1e-6)
            h_raw = (_sum_s(neg_wlw) / w_sum + torch.log(w_sum)).clamp(min=0.0)
            w_ent = (h_raw / torch.log(n_pk)).clamp(0.0, 1.0)
            out = torch.stack([f_prec, mean_rmz, std_rmz, w_ent], dim=-1)
        else:
            p = torch.where(peak_valid, wv / w_sum.gather(1, si), 0.0)
            ent = _sum_s(torch.where(peak_valid, -p * torch.log(p.clamp(min=1e-12)), 0.0)).clamp(min=0.0)
            norm_ent = (ent / torch.log(n_pk).clamp(min=1.0)).clamp(0.0, 1.0)
            max_w = torch.zeros((B_q, S), dtype=torch.float32, device=dev).scatter_reduce_(
                1, si, p, reduce="amax", include_self=True
            )
            low_mz_frac = _sum_s(torch.where(peak_valid & (mz32 < 0.5 * pmz32), p, 0.0))
            rel_loss = ((pmz32 - mz32) / pmz32) * p
            mean_rel_loss = _sum_s(torch.where(peak_valid, rel_loss, 0.0)).clamp(-0.5, 1.5)
            out = torch.stack([norm_ent, max_w, low_mz_frac, mean_rel_loss], dim=-1)
        return out * s_valid[..., None].float()


def _transform_treecross_grass(
    w: torch.Tensor,
    peak_valid: torch.Tensor,
    scan_idx: torch.Tensor,
    s_valid: torch.Tensor,
    *,
    grass_mode: str,
    grass_param: float = 0.01,
    grass_min_peaks: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-scan grass filtering / reweighting on `(B_q, P)` TreeCross peak bags."""
    if grass_mode == "none":
        return w, peak_valid
    B_q, P = w.shape
    S = s_valid.shape[1]
    dev = w.device
    with torch.autocast(dev.type, enabled=False):
        si = scan_idx.clamp(0, S - 1)
        wv = torch.where(peak_valid, w.float().clamp(min=0.0), 0.0)
        s_max = torch.zeros((B_q, S), dtype=torch.float32, device=dev)
        s_max.scatter_reduce_(1, si, wv, reduce="amax", include_self=True)
        denom = s_max.gather(1, si).clamp(min=1e-12)
        rel_i = (wv / denom).square()

        if grass_mode == "soft":
            w_new = wv * (rel_i / (rel_i + float(grass_param)))
            keep = peak_valid.clone()
        elif grass_mode == "power":
            w_new = torch.where(peak_valid & (wv > 0), (wv / denom).clamp(min=0.0).pow(2.0 * float(grass_param)), 0.0)
            keep = peak_valid.clone()
        elif grass_mode == "clip":
            # Deterministic per-(batch, scan) rank by descending weight
            key = torch.where(peak_valid, si.double() * 4.0 + (1.0 - (wv / denom).double()), 4.0 * S + 4.0)
            order = torch.argsort(key, dim=1, stable=True)
            inv = torch.empty_like(order)
            ar = torch.arange(P, device=dev)[None, :].expand(B_q, P)
            inv.scatter_(1, order, ar)
            s_cnt = torch.zeros((B_q, S), dtype=torch.long, device=dev).scatter_add_(1, si, peak_valid.long())
            s_start = torch.cumsum(s_cnt, dim=1) - s_cnt
            rank = inv - s_start.gather(1, si)
            keep = peak_valid & ((rel_i >= float(grass_param)) | (rank < int(grass_min_peaks)))
            # Never empty an active bag
            any_k = keep.any(dim=1, keepdim=True)
            keep = torch.where(any_k, keep, peak_valid)
            w_new = torch.where(keep, wv, 0.0)
        else:
            raise ValueError(f"unknown grass_mode={grass_mode!r}")

        s_sum = torch.zeros((B_q, S), dtype=torch.float32, device=dev).scatter_add_(1, si, torch.where(keep, w_new, 0.0))
        norm = s_sum.gather(1, si)
        w_out = torch.where(keep & (norm > 0), w_new / norm.clamp(min=1e-12), torch.where(keep, wv, 0.0))
        return w_out, keep


@torch.no_grad()
def compute_treecross_dead_scan_mask(
    batch: dict[str, torch.Tensor],
    *,
    min_expl: float = 0.10,
    good_thresh: float = 0.25,
    cand_formula_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """Candidate- and formula-permutation-invariant dead/ringing scan mask `(B_q, S)` bool (True = keep).

    Uses exact 2-cut fragment hit OR subformula annotation match, taking the maximum
    explained weight fraction across ALL valid candidates in the bag for each scan.
    """
    w = batch["w"].float()
    pv = batch["peak_valid"].bool()
    si = batch["scan_idx"].long()
    sv = batch["s_valid"].bool()
    cv = batch["cand_valid"].bool()
    fc = batch["frag_code"]  # (B_q, C, P)
    ann = batch["ann"]  # (B_q, P, N_ANN) or (B_q, C, P, N_ANN)
    bag_f_ann = batch.get("bag_f_ann")
    if cand_formula_id is None:
        cand_formula_id = batch.get("cand_formula_id")

    B_q, P = w.shape
    C = fc.shape[1]
    S = sv.shape[1]
    dev = w.device
    with torch.autocast(dev.type, enabled=False):
        si_c = si.clamp(0, S - 1)
        if bag_f_ann is not None and cand_formula_id is not None:
            F_max = bag_f_ann.shape[1]
            fid_c = cand_formula_id.long().clamp(0, F_max - 1)
            ann_m_f = bag_f_ann[..., A_MATCHED] > 0  # (B_q, F_max, P)
            ann_m = ann_m_f.gather(1, fid_c[:, :, None].expand(B_q, C, P))
        else:
            ann_m = (ann[..., A_MATCHED] > 0)[:, None, :] if ann.dim() == 3 else (ann[..., A_MATCHED] > 0)
        matched = ((fc > 0) | ann_m) & pv[:, None, :]  # (B_q, C, P)
        wv = torch.where(pv, w.clamp(min=0.0), 0.0)
        s_onehot = torch.nn.functional.one_hot(si_c, S).float() * pv[..., None].float()  # (B_q, P, S)
        scan_w = (wv[..., None] * s_onehot).sum(dim=1)  # (B_q, S)
        expl_ks = torch.bmm(matched.float() * wv[:, None, :], s_onehot)  # (B_q, C, S)
        expl_frac = expl_ks / scan_w[:, None, :].clamp(min=1e-8)
        expl_frac = torch.where(cv[:, :, None], expl_frac, torch.full_like(expl_frac, -1.0))
        max_expl = expl_frac.amax(dim=1)  # (B_q, S), symmetric in candidate order!
        max_expl = torch.where(sv & (scan_w > 0), max_expl, torch.full_like(max_expl, -1.0))
        best = max_expl.amax(dim=1, keepdim=True)
        n_sv = sv.sum(dim=1, keepdim=True)
        is_dead = sv & (n_sv >= 2) & (best >= good_thresh) & (max_expl < min_expl)
        surv = (sv & ~is_dead).sum(dim=1, keepdim=True)
        return torch.where(surv > 0, sv & ~is_dead, sv)


@torch.no_grad()
def evaluate_treecross_view(
    model: TreeCrossFormer,
    mcache: TreeCrossMolCache,
    batch: dict[str, torch.Tensor],
    view: TreeCrossViewSpec,
    *,
    cand_formula_id: torch.Tensor | None = None,
    disable_tree_bias: bool = False,
    disable_mist_bias: bool = False,
    return_h: bool = False,
    return_expl: bool = False,
):
    """Evaluate one `TreeCrossViewSpec` reusing `mcache` (`model.mol`) and `frag_code/stat/atoms`.

    Returns `(score (B_q, C), bi_score (B_q, C), h_base (B_q, C, d_cross) | None)`.
    """
    mz = batch["mz"]
    pmz = batch["pmz"]
    w = batch["w"]
    pv = batch["peak_valid"]
    si = batch["scan_idx"]
    add = batch["adduct"]
    pol = batch["polarity"]
    ce = batch["ce"]
    s_valid = batch["s_valid"]
    s_add = batch["s_add"]
    s_pol = batch["s_pol"]
    s_ce = batch["s_ce"]
    s_energy = batch["s_energy"]

    # 1. CE transform
    if view.ce_mode != "stock":
        ce = _transform_ce_tensor(ce, pv, ce_mode=view.ce_mode, ce_value=view.ce_value)
        s_ce = _transform_ce_tensor(s_ce, s_valid, ce_mode=view.ce_mode, ce_value=view.ce_value)

    # 2. Grass transform (apply native model grass_tau when view doesn't override)
    recompute_e = False
    if view.grass_mode != "none":
        w, pv = _transform_treecross_grass(
            w, pv, si, s_valid,
            grass_mode=view.grass_mode,
            grass_param=view.grass_param,
            grass_min_peaks=view.grass_min_peaks,
        )
        recompute_e = True
    elif model.cfg.grass_tau > 0.0:
        w, s_energy = _apply_soft_grass_and_energy(mz, pmz, w, pv, si, s_valid, model.cfg.grass_tau)

    if cand_formula_id is None:
        cand_formula_id = batch.get("cand_formula_id")
    bag_f_ann = batch.get("bag_f_ann")
    cand_valid = batch["cand_valid"].bool()

    # 3. Dead/ringing scan veto (apply native model dead-scan veto when view doesn't override)
    if view.veto_dead_scans:
        b_tmp = dict(batch)
        b_tmp["w"] = w
        b_tmp["peak_valid"] = pv
        b_tmp["s_valid"] = s_valid
        keep_s = compute_treecross_dead_scan_mask(
            b_tmp,
            min_expl=view.veto_min_expl,
            good_thresh=view.veto_good_thresh,
            cand_formula_id=cand_formula_id,
        )
        if not bool(torch.equal(keep_s, s_valid)):
            pk_ok = keep_s.gather(1, si.clamp(0, keep_s.shape[1] - 1))
            new_pv = pv & pk_ok
            any_p = new_pv.any(dim=1, keepdim=True)
            pv = torch.where(any_p, new_pv, pv)
            w = torch.where(pv, w, 0.0)
            s_valid = torch.where(any_p, keep_s, s_valid)
            recompute_e = True
    elif model.cfg.use_dead_scan_veto:
        pv, s_valid, s_energy = _apply_dead_scan_veto(
            w, pv, si, s_valid, s_energy, batch["ann"],
            min_expl=model.cfg.dead_scan_min_expl,
            good_thresh=model.cfg.dead_scan_good_thresh,
            bag_f_ann=bag_f_ann,
            cand_formula_id=cand_formula_id,
            cand_valid=cand_valid,
        )

    if recompute_e:
        s_energy = _recompute_scan_energy(
            mz, pmz, w, pv, si, s_valid, grass_schema=bool(getattr(model.cfg, "grass_tau", 0.0) > 0.0)
        )

    # 4. Lightweight SpectrumEncoder + Cross-Attention (reusing mcache!)
    ce_hat = model.spec.estimate_latent_ce(pmz, pv, si, s_valid, s_pol, s_energy)
    qp, z_spec, _, _, _ = model.spec(
        mz, pmz, w, pv, si, add, pol, ce, s_valid, s_add, s_pol, s_ce, s_energy, ce_hat=ce_hat
    )
    cand_mol = batch["cand_mol"].long()
    n_scans_cap = int(s_valid.shape[1])

    score, _, _, h_base, explained_bag = model._score_cross(
        qp,
        mz,
        pmz,
        w,
        pv,
        si,
        add,
        pol,
        ce,
        batch["ann"],
        n_scans_cap,
        mcache.mol_atoms,
        mcache.mol_atom_valid,
        mcache.mol_bond_adj,
        mcache.mol_is_hetero,
        mcache.mol_n_frags,
        cand_mol,
        cand_valid,
        batch["frag_code"],
        batch["frag_stat"],
        batch["frag_atoms"],
        cand_formula_id=cand_formula_id,
        bag_f_ann=bag_f_ann,
        ce_hat=ce_hat,
        disable_tree_bias=disable_tree_bias,
        disable_mist_bias=disable_mist_bias,
        checkpoint_layers=False,
        return_h=return_h,
    )
    zm_c = mcache.z_mol[cand_mol.clamp(0, mcache.z_mol.shape[0] - 1)]
    bi_score = (z_spec[:, None, :] * zm_c).sum(dim=-1)
    if return_expl:
        return score, bi_score, h_base, explained_bag
    return score, bi_score, h_base


def default_treecross_tta_views() -> tuple[TreeCrossViewSpec, ...]:
    """Comprehensive diagnostic + production view grid for TreeCross-TTA."""
    return (
        TreeCrossViewSpec(name="stock"),
        # Grass filtering / intensity reweighting
        TreeCrossViewSpec(name="grass_soft_01", grass_mode="soft", grass_param=0.01),
        TreeCrossViewSpec(name="grass_clip_005", grass_mode="clip", grass_param=0.005, grass_min_peaks=8),
        TreeCrossViewSpec(name="grass_clip_01", grass_mode="clip", grass_param=0.01, grass_min_peaks=8),
        TreeCrossViewSpec(name="grass_clip_02", grass_mode="clip", grass_param=0.02, grass_min_peaks=8),
        TreeCrossViewSpec(name="grass_pow_075", grass_mode="power", grass_param=0.75),
        # Collision energy views
        TreeCrossViewSpec(name="ce_15", ce_mode="fill_nan", ce_value=15.0),
        TreeCrossViewSpec(name="ce_30", ce_mode="fill_nan", ce_value=30.0),
        TreeCrossViewSpec(name="ce_50", ce_mode="fill_nan", ce_value=50.0),
        TreeCrossViewSpec(name="step_e0", ce_mode="step_idx", ce_value=0.0),
        TreeCrossViewSpec(name="step_e1", ce_mode="step_idx", ce_value=1.0),
        TreeCrossViewSpec(name="step_e2", ce_mode="step_idx", ce_value=2.0),
        TreeCrossViewSpec(name="step_nan", ce_mode="step_nan"),
        TreeCrossViewSpec(name="ce_nan_all", ce_mode="nan"),
        # Dead / ringing scan veto
        TreeCrossViewSpec(name="veto_dead", veto_dead_scans=True),
        # Combined
        TreeCrossViewSpec(name="grass_clip_01_veto", grass_mode="clip", grass_param=0.01, grass_min_peaks=8, veto_dead_scans=True),
    )


TREECROSS_PROD_V1_SPECS: tuple[tuple[TreeCrossViewSpec, float], ...] = (
    (TreeCrossViewSpec(name="stock"), 0.40),
    (TreeCrossViewSpec(name="grass_clip_01_veto", grass_mode="clip", grass_param=0.01, grass_min_peaks=8, veto_dead_scans=True), 0.35),
    (TreeCrossViewSpec(name="grass_soft_01", grass_mode="soft", grass_param=0.01), 0.25),
)


@torch.no_grad()
def score_treecross_tta_prod_v1(
    model: TreeCrossFormer,
    batch: dict[str, torch.Tensor],
    *,
    enabled: bool = True,
    cand_formula_id: torch.Tensor | None = None,
    disable_tree_bias: bool = False,
    disable_mist_bias: bool = False,
    return_per_view_h: bool = False,
    return_per_view_expl: bool = False,
):
    """Production shared-molecule TreeCross-TTA (`0.40 stock + 0.35 grass_clip_01_veto + 0.25 grass_soft_01`).

    Reuses `model.mol` and Triton 2-cut fragment matches ONCE per chunk. When `return_per_view_h=True`,
    returns weighted `(weight, h_base)` pairs so full-bag Flash v3 RAG can be applied per view and pooled
    linearly with exact SwapGuard compliance. When `enabled=False`, runs exact stock scoring.
    """
    mcache = encode_treecross_molecules(model, batch)
    if not enabled:
        res0 = evaluate_treecross_view(
            model,
            mcache,
            batch,
            TreeCrossViewSpec(name="stock"),
            cand_formula_id=cand_formula_id,
            disable_tree_bias=disable_tree_bias,
            disable_mist_bias=disable_mist_bias,
            return_h=return_per_view_h,
            return_expl=return_per_view_expl,
        )
        if return_per_view_expl:
            s0, bi0, h0, ex0 = res0
            return (
                s0,
                bi0,
                ([(1.0, h0)] if (return_per_view_h and h0 is not None) else None),
                ([(1.0, ex0)] if ex0 is not None else None),
            )
        s0, bi0, h0 = res0
        return s0, bi0, ([(1.0, h0)] if (return_per_view_h and h0 is not None) else None)

    score_acc = None
    bi_acc = None
    h_list: list[tuple[float, torch.Tensor]] = []
    ex_list: list[tuple[float, torch.Tensor]] = []
    for spec, weight in TREECROSS_PROD_V1_SPECS:
        res_v = evaluate_treecross_view(
            model,
            mcache,
            batch,
            spec,
            cand_formula_id=cand_formula_id,
            disable_tree_bias=disable_tree_bias,
            disable_mist_bias=disable_mist_bias,
            return_h=return_per_view_h,
            return_expl=return_per_view_expl,
        )
        if return_per_view_expl:
            sc, bi, hb, ex = res_v
            if ex is not None:
                ex_list.append((weight, ex))
        else:
            sc, bi, hb = res_v
        score_acc = sc.float() * weight if score_acc is None else (score_acc + sc.float() * weight)
        bi_acc = bi.float() * weight if bi_acc is None else (bi_acc + bi.float() * weight)
        if return_per_view_h and hb is not None:
            h_list.append((weight, hb))
    assert score_acc is not None and bi_acc is not None
    if return_per_view_expl:
        return score_acc, bi_acc, (h_list if return_per_view_h else None), (ex_list if ex_list else None)
    return score_acc, bi_acc, (h_list if return_per_view_h else None)

