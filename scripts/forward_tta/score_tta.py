"""Shared-trunk GPU Forward-TTA scorer for sealed Forward-v4 held panels.

Computes stock + stepped-CE peak-level superposition + (cond_domain, CE_eff) physics grid
+ decoupling diagnostics + delta_ppm calibration offsets + grass-safe peak reweighting
in a SINGLE GPU pass per checkpoint, reusing the molecule/fragment/cascade trunk and
exact FP64 peak-to-ion matching ONCE per tile.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from casmi import receipt, usage
from casmi.cuda_graph import StaticBatch, use_expandable_segments
from casmi.e2s.gpumatch import expand
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.model import (
    INDEX_FIELDS,
    LOGIT_CAP,
    NOISE_GATE_BOUND,
    ForwardConfig,
    ForwardModel,
    scatter_lse,
)
from casmi.forward.resident_data import sealed_stamp
from casmi.forward.tta import (
    DELTA_PPM_GRID,
    NAN_CE_GRID,
    SINGLE_CE_SHIFTS,
    TTA_DOMAIN_IDS,
    _peak_ll_from_signal,
    grass_reweight_peak_w,
)
from casmi.kernels.match_lik import _compact_op, _edge_op
from casmi.omni.contracts import OmniShape
from casmi.omni.startup import STEP_CODEC, Steps
from casmi.spectra import MAX_CE_VALUES
from scripts.forward_v3.peak_features import (
    FORMAT as PEAK_FORMAT,
)
from scripts.forward_v3.peak_features import (
    OUTPUTS as PEAK_OUTPUTS,
)
from scripts.forward_v3.peak_features import (
    PACKED_COLUMNS,
    RAW_COLUMNS,
    PeakFeatureSidecar,
    packed_eval_path,
)
from scripts.forward_v3.score import PeakBuffer, physical_slots
from scripts.fwd_cascade.eval_run import resolve_endpoint
from scripts.fwd_gap import fit_eval
from scripts.path_ion_fit.inputs import StagedEval
from scripts.path_ion_fit.replay import replay_buffers


def _stamp_eq(actual: list, expected: list) -> bool:
    """Compare sealed_stamp ignoring boot-volatile st_dev [0], strictly checking (inode, size, mtime_ns, ctime_ns)."""
    return len(actual) == len(expected) == 5 and actual[1:] == expected[1:]


def open_staged_ro(path: Path) -> StagedEval:
    """Read-only open_staged that checks exact (inode, size, mtime_ns, ctime_ns) across reboots."""
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["format"] != "path-ion-eval-input-v1" or manifest["codec"] != list(STEP_CODEC):
        raise ValueError(f"{path} is not a compatible PathIon evaluation stage")
    for name, stamp in manifest["outputs"].items():
        if not _stamp_eq(sealed_stamp(path / name), stamp):
            raise ValueError(f"staged evaluation file changed: {path / name}")
    spectrum_path = Path(manifest["spectra"])
    for name, stamp in manifest["spectra_stamps"].items():
        if not _stamp_eq(sealed_stamp(spectrum_path / name), stamp):
            raise ValueError(f"staged evaluation spectrum changed: {spectrum_path / name}")
    shapes = tuple(OmniShape(**sh) for sh in manifest["shapes"])
    with np.load(path / "index.npz", allow_pickle=False) as index:
        offsets, bucket, sizes, inst_off = (index[k] for k in ("offsets", "bucket", "sizes", "inst_off"))
    steps = Steps(path, 0, len(bucket), offsets, bucket, sizes)
    maps = tuple(
        np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in ("i_spec", "cell_index", "i_mol", "edges")
    )
    return StagedEval(
        manifest["panel"],
        pl.read_parquet(path / "rows.parquet"),
        pl.read_parquet(path / "bags.parquet"),
        PackedSpectra.load(spectrum_path),
        shapes,
        bucket,
        steps,
        inst_off,
        *maps,
        tuple(manifest["adducts"]),
        manifest["hits"],
        manifest["bindings"],
    )


def open_sidecar_ro(path: Path, packed_path: Path) -> PeakFeatureSidecar:
    """Read-only PeakFeatureSidecar.open checking exact (inode, size, mtime_ns, ctime_ns)."""
    path, packed_path = path.resolve(), packed_path.resolve()
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["format"] != PEAK_FORMAT or manifest["width"] != N_PEAK_FEATURES:
        raise ValueError("incompatible peak feature sidecar")
    for root_dir, names, key in (
        (packed_path, PACKED_COLUMNS, "packed"),
        (Path(manifest["raw_path"]), RAW_COLUMNS, "raw"),
        (path, PEAK_OUTPUTS, "output_stamps"),
    ):
        for n in names:
            if not _stamp_eq(sealed_stamp(root_dir / n), manifest[key][n]):
                raise ValueError(f"sidecar file changed: {root_dir / n}")
    off = np.load(path / "off.npy", mmap_mode="r", allow_pickle=False)
    features = np.load(path / "feat.npy", mmap_mode="r", allow_pickle=False)
    return PeakFeatureSidecar(np.asarray(off), np.asarray(features), receipt.file_digest(path / "manifest.json"))

FORMAT = "forward-tta-grid-v1"

SCORE_COLS: tuple[str, ...] = (
    "stock",
    *(f"d{d}_c{c}" for d in range(3) for c in range(7)),
    *(f"step_unif_d{d}" for d in range(3)),
    *(f"step_wstock_d{d}" for d in range(3)),
    "step_low_truedom",
    "step_high_truedom",
    "step_fullnoise_truedom",
    "step_unif_truedom",
    "step_wstock_truedom",
    "dom_pmix_all",
    "dom_pmix_qo",
    "dom_pmix_tq",
    "step_dom_pmix_all",
    "step_dom_pmix_qo",
    *(f"noisevar_d{d}" for d in range(3)),
    *(f"coupled_d{d}" for d in range(3)),
    *(f"ppm_{'m' if p < 0 else 'p'}{abs(int(p))}" for p in DELTA_PPM_GRID if p != 0.0),
    "grass_clip_005",
    "grass_clip_01",
    "grass_clip_02",
    "grass_clip_05",
    "grass_soft_01",
    "grass_pow_075",
    "grass_pow_100",
    "grass_clip_01_qtof",
    "grass_clip_01_step_qo",
)
COL_INDEX = {name: i for i, name in enumerate(SCORE_COLS)}


def _build_unique_ce_slots(u_ce: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 7 CE slots (7, Su, MAX_CE_VALUES) per unique spectrum.

    Slot semantics:
      n_ce == 0 (NaN):  c=0 NaN; c=1..6 -> (10, 20, 30, 40, 50, 65) eV
      n_ce == 1 (E0):   c=0 E0;  c=1..4 -> E0 + (-15, -7.5, +7.5, +15) clipped [5,100]; c=5 NaN; c=6 E0
      n_ce >= 2 (step): c=0 stock [E1..Em]; c=1..6 -> single E1..E6 (NaN where j > m)

    Returns:
      ce_slots: (7, Su, MAX_CE_VALUES) float32
      n_ce: (Su,) int64 count of finite CE values in original u_ce
      comp_valid: (6, Su) bool mask of valid stepped components j=0..5
    """
    Su = u_ce.shape[0]
    dev = u_ce.device
    finite = torch.isfinite(u_ce)
    n_ce = finite.sum(dim=1)  # (Su,)
    order = torch.argsort((~finite).to(torch.int8), dim=1, stable=True)
    sorted_ce = torch.gather(u_ce, 1, order)
    sorted_valid = torch.gather(finite, 1, order)  # (Su, MAX_CE_VALUES)

    is_nan = n_ce == 0
    is_single = n_ce == 1
    e0 = torch.where(sorted_valid[:, 0], sorted_ce[:, 0], torch.zeros(Su, device=dev))

    slots = torch.full((7, Su, MAX_CE_VALUES), math.nan, dtype=torch.float32, device=dev)
    slots[0] = u_ce
    nan_grid = torch.tensor(NAN_CE_GRID, dtype=torch.float32, device=dev)
    shifts = torch.tensor(SINGLE_CE_SHIFTS, dtype=torch.float32, device=dev)

    for j in range(6):
        val_nan = nan_grid[j].expand(Su)
        if j < 4:
            val_single = (e0 + shifts[j]).clamp(5.0, 100.0)
        elif j == 4:
            val_single = torch.full((Su,), math.nan, dtype=torch.float32, device=dev)
        else:
            val_single = e0
        val_step = torch.where(sorted_valid[:, j], sorted_ce[:, j], torch.full((Su,), math.nan, device=dev))
        scalar = torch.where(is_nan, val_nan, torch.where(is_single, val_single, val_step))
        slots[j + 1, :, 0] = scalar
    return slots, n_ce, sorted_valid.T  # comp_valid: (6, Su)


class TrunkModule(nn.Module):
    """Condition-independent trunk + exact FP64 matching, compiled once per shape bucket."""

    def __init__(self, model: ForwardModel, shape, hits: int):
        super().__init__()
        self.model = model
        self.shape = shape
        self.hits = hits

    def forward(self, v: dict[str, torch.Tensor]):
        batch, matching = expand(v, self.shape)
        indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
        frag, glob = self.model.fragment_states(indexed)
        row_spec = indexed["row_spec"]
        pair_row = indexed["pair_row"]
        pair_spec = row_spec[pair_row]
        projected = self.model.frag_proj(frag)
        if self.model.cfg.frag_layers:
            projected = self.model.fragment_context(projected, indexed, glob)
        pair_x = projected[indexed["pair_frag"]]
        iv, ep, ei, dm, mz, info = _compact_op(
            matching["row_mass"],
            matching["row_h"],
            matching["row_o"],
            batch["row_spec"],
            matching["spec_charge"],
            matching["spec_carrier_mass"],
            matching["spec_carrier_h"],
            matching["spec_pmz"],
            batch["spec_valid"],
            batch["peak_spec"],
            matching["peak_mz"],
            self.shape.edges,
            self.hits,
            None,
            None,
        )
        return (
            pair_x,
            glob,
            pair_spec,
            pair_row,
            batch["row_spec"],
            batch["peak_spec"],
            batch["peak_w"],
            batch["peak_feat"],
            batch["domain_id"],
            batch["mode"],
            batch["log_range"],
            batch["spec_valid"],
            batch["adduct_id"],
            batch["lib_id"],
            batch["ce"],
            batch["precursor_mz"],
            matching["inst_spec"],
            matching["peak_u"],
            matching["u_adduct"],
            matching["u_lib"],
            matching["u_domain"],
            (matching["u_charge"] > 0).long(),
            matching["u_ce"],
            matching["u_pmz"].float(),
            matching["up_spec"],
            v["p_feat"],
            iv,
            ep,
            ei,
            dm,
            mz,
            info,
        )


class HeadModule(nn.Module):
    """Lightweight FiLM + item decoder + scatter_lse + _edge_op, compiled once and reused across grid points."""

    def __init__(self, model: ForwardModel):
        super().__init__()
        self.model = model

    def forward(
        self,
        pair_x: torch.Tensor,
        pair_uspec: torch.Tensor,
        pair_row: torch.Tensor,
        row_spec: torch.Tensor,
        peak_spec: torch.Tensor,
        peak_w: torch.Tensor,
        meas_dom: torch.Tensor,
        mode: torch.Tensor,
        log_range: torch.Tensor,
        spec_valid: torch.Tensor,
        u_cond: torch.Tensor,
        t: torch.Tensor,
        iv: torch.Tensor,
        ep: torch.Tensor,
        ei: torch.Tensor,
        dm: torch.Tensor,
        mz: torch.Tensor,
    ):
        with torch.autocast(pair_x.device.type, enabled=False):
            gamma, beta = self.model.film(u_cond.float()).chunk(2, -1)
        h = pair_x * (1.0 + torch.tanh(gamma[pair_uspec])) + beta[pair_uspec]
        hidden = self.model.item_hidden(h)
        with torch.autocast(pair_x.device.type, enabled=False):
            raw_logits = self.model.item_out(hidden.float())
            logits = LOGIT_CAP * torch.tanh(raw_logits / LOGIT_CAP)
            row_logits = scatter_lse(logits, pair_row, row_spec.shape[0])
        out_sum, _, u, *_ = _edge_op(
            row_logits.contiguous(),
            t.float().contiguous(),
            iv,
            row_spec.contiguous(),
            peak_spec.contiguous(),
            peak_w.float().contiguous(),
            meas_dom.contiguous(),
            mode.contiguous(),
            log_range.float().contiguous(),
            ep,
            ei,
            dm,
            mz,
            self.model.offset_ppm.float().contiguous(),
            self.model.log_sigma_ppm.float().contiguous(),
            self.model.log_sigma_abs.float().contiguous(),
            spec_valid.contiguous(),
            None,
            True,
            False,
            True,
        )
        return out_sum[:, 0], u, row_logits


def _unique_peak_noise(
    model: ForwardModel,
    p_feat: torch.Tensor,
    up_spec: torch.Tensor,
    u_cond: torch.Tensor,
    peak_u: torch.Tensor,
) -> torch.Tensor:
    """Compute PeakNoise once on unique spectra (Su, Pu) and gather to instance peaks (Q,)."""
    # Add dummy row Su at tail so padded peaks pointing at Su get ignored cleanly.
    cond_pad = torch.cat([u_cond.float(), u_cond.new_zeros((1, u_cond.shape[1]), dtype=torch.float32)], dim=0)
    raw_u = model.peak_noise(p_feat, up_spec.long(), cond_pad)
    t_u = NOISE_GATE_BOUND * torch.tanh(raw_u / NOISE_GATE_BOUND)
    return t_u[peak_u.long()]


def _sum_peak_ll(
    peak_ll: torch.Tensor,
    peak_w: torch.Tensor,
    peak_spec: torch.Tensor,
    spec_valid: torch.Tensor,
) -> torch.Tensor:
    S = spec_valid.shape[0]
    ps = peak_spec.long()
    real = spec_valid[ps] & (ps < S - 1)
    return torch.zeros(S, dtype=torch.float32, device=peak_ll.device).index_add_(
        0, ps, torch.where(real, peak_w.float() * peak_ll.float(), torch.zeros_like(peak_ll, dtype=torch.float32))
    )


def _safe_lse_weighted(u_list: list[torch.Tensor], w_list: list[torch.Tensor]) -> torch.Tensor:
    """Numerically safe logsumexp_j (log w_j + u_j) over a list of (Q,) tensors, -inf where all unmatched."""
    u_stack = torch.stack(u_list, dim=0)  # (M, Q)
    w_stack = torch.stack(w_list, dim=0)  # (M, Q)
    active = w_stack > 0
    log_w = torch.where(active, torch.log(w_stack.clamp(min=1e-30)), torch.full_like(w_stack, -torch.inf))
    terms = torch.where(active, log_w + u_stack, torch.full_like(u_stack, -torch.inf))
    has_any = torch.isfinite(terms).any(dim=0)
    safe_terms = torch.where(has_any[None, :], terms, torch.zeros_like(terms))
    return torch.where(has_any, torch.logsumexp(safe_terms, dim=0), torch.full_like(u_list[0], -torch.inf))


@torch.no_grad()
def eval_tta_tile(
    model: ForwardModel,
    trunk_fn,
    head_fn,
    views: dict[str, torch.Tensor],
    *,
    mode: str = "full",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one tile in 'stock', 'stepped_only', 'compact', or 'full' TTA mode.

    Returns:
        scores: (S, n_cols) float32 tensor (n_cols = 1 for stock/stepped_only/compact, len(SCORE_COLS) for full)
        info: (3,) int64 edge/overflow counts
    """
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        (
            pair_x,
            glob,
            pair_spec,
            pair_row,
            row_spec,
            peak_spec,
            peak_w,
            peak_feat,
            meas_dom,
            pol_mode,
            log_range,
            spec_valid,
            adduct_id,
            lib_id,
            ce_inst,
            pmz_inst,
            inst_spec,
            peak_u,
            u_adduct,
            u_lib,
            u_domain,
            u_mode,
            u_ce,
            u_pmz,
            up_spec,
            p_feat,
            iv,
            ep,
            ei,
            dm,
            mz,
            info,
        ) = trunk_fn(views)

        S = spec_valid.shape[0]
        Su = u_adduct.shape[0]
        dev = pair_x.device
        pair_uspec = inst_spec[pair_spec]
        ps_long = peak_spec.long()
        peak_uspec = inst_spec[ps_long]

        # Stock condition & PeakNoise computed ONCE on unique spectra.
        with torch.autocast("cuda", enabled=False):
            u_cond_stock = model.cond(u_adduct, u_lib, u_domain, u_mode, u_ce.float(), u_pmz)
            t_stock = _unique_peak_noise(model, p_feat, up_spec, u_cond_stock, peak_u)

        ll_stock, u_stock, row_logits_stock = head_fn(
            pair_x, pair_uspec, pair_row, row_spec, peak_spec, peak_w, meas_dom, pol_mode,
            log_range, spec_valid, u_cond_stock, t_stock, iv, ep, ei, dm, mz,
        )

        if mode == "stock":
            return ll_stock[:, None], info

        ce_slots, n_ce_u, comp_valid_u = _build_unique_ce_slots(u_ce)  # (7, Su, 6), (Su,), (6, Su)
        max_step_m = int(n_ce_u.max().item()) if Su else 0
        has_stepped = bool((n_ce_u >= 2).any().item())
        is_stepped_p = (n_ce_u >= 2)[peak_uspec]  # (Q,)
        n_ce_p = n_ce_u[peak_uspec].float().clamp(min=1.0)

        if mode == "stepped_only":
            if not has_stepped:
                return ll_stock[:, None], info
            u_comps = [u_stock]
            w_comps = [torch.where(is_stepped_p, torch.zeros_like(n_ce_p), torch.ones_like(n_ce_p))]
            for j in range(min(max_step_m, 6)):
                with torch.autocast("cuda", enabled=False):
                    u_cond_j = model.cond(u_adduct, u_lib, u_domain, u_mode, ce_slots[j + 1], u_pmz)
                _, u_j, _ = head_fn(
                    pair_x, pair_uspec, pair_row, row_spec, peak_spec, peak_w, meas_dom, pol_mode,
                    log_range, spec_valid, u_cond_j, t_stock, iv, ep, ei, dm, mz,
                )
                u_comps.append(u_j)
                act_j = is_stepped_p & comp_valid_u[j][peak_uspec]
                w_comps.append(torch.where(act_j, 1.0 / n_ce_p, torch.zeros_like(n_ce_p)))
            u_mix = _safe_lse_weighted(u_comps, w_comps)
            pll_mix = _peak_ll_from_signal(u_mix, t_stock, log_range, peak_spec, per_peak=True)
            return _sum_peak_ll(pll_mix, peak_w, peak_spec, spec_valid)[:, None], info

        if mode == "prod_fast":
            # Exact minimal head calls for `forward_tta_v1_fast`:
            # - NaN-CE scans: 6 CE heads on true domain (c=1..6)
            # - Single-CE timsTOF/QTOF scans: 2 extra domain heads at stock CE (total 3 domains)
            # - Stepped-CE scans: stepped components across 3 domains
            # - Free delta_ppm on cached row_logits_stock + free soft grass on cached peak_ll_stock!
            pll_s = _peak_ll_from_signal(u_stock, t_stock, log_range, peak_spec, per_peak=True)
            w_soft = grass_reweight_peak_w(peak_w, peak_spec, S, mode="soft", threshold=0.01)
            ll_grass = _sum_peak_ll(pll_s, w_soft, peak_spec, spec_valid)
            has_nan = bool((n_ce_u == 0).any().item())
            has_non_orb = bool((u_domain != TTA_DOMAIN_IDS[2]).any().item())
            # Evaluate 8 delta_ppm offsets on cached edges (zero neural passes).
            ppm_acc = ll_stock.clone()
            for dppm in DELTA_PPM_GRID:
                if dppm == 0.0:
                    continue
                off_shift = (model.offset_ppm.float() + float(dppm)).contiguous()
                out_ppm, *_ = _edge_op(
                    row_logits_stock.contiguous(), t_stock.float().contiguous(), iv,
                    row_spec.contiguous(), peak_spec.contiguous(), peak_w.float().contiguous(),
                    meas_dom.contiguous(), pol_mode.contiguous(), log_range.float().contiguous(),
                    ep, ei, dm, mz, off_shift, model.log_sigma_ppm.float().contiguous(),
                    model.log_sigma_abs.float().contiguous(), spec_valid.contiguous(),
                    None, True, False, False,
                )
                ppm_acc = torch.maximum(ppm_acc, out_ppm[:, 0])
            if has_nan:
                for c_idx in range(1, 7):
                    with torch.autocast("cuda", enabled=False):
                        uc = model.cond(u_adduct, u_lib, u_domain, u_mode, ce_slots[c_idx], u_pmz)
                    ll_c, _, _ = head_fn(
                        pair_x, pair_uspec, pair_row, row_spec, peak_spec, peak_w, meas_dom, pol_mode,
                        log_range, spec_valid, uc, t_stock, iv, ep, ei, dm, mz,
                    )
                    ppm_acc = torch.maximum(ppm_acc, ll_c)
            if has_non_orb:
                for _d_idx, dom_id_val in enumerate(TTA_DOMAIN_IDS):
                    u_dom_vec = torch.full((Su,), dom_id_val, dtype=torch.int64, device=dev)
                    if has_stepped:
                        u_list = []
                        w_list = []
                        for j in range(min(max_step_m, 6)):
                            with torch.autocast("cuda", enabled=False):
                                uc = model.cond(u_adduct, u_lib, u_dom_vec, u_mode, ce_slots[j + 1], u_pmz)
                            _, u_j, _ = head_fn(
                                pair_x, pair_uspec, pair_row, row_spec, peak_spec, peak_w, meas_dom, pol_mode,
                                log_range, spec_valid, uc, t_stock, iv, ep, ei, dm, mz,
                            )
                            u_list.append(u_j)
                            act_j = is_stepped_p & comp_valid_u[j][peak_uspec]
                            w_list.append(torch.where(act_j, 1.0 / n_ce_p, torch.zeros_like(n_ce_p)))
                        if u_list:
                            u_m = _safe_lse_weighted(u_list, w_list)
                            pll_m = _peak_ll_from_signal(u_m, t_stock, log_range, peak_spec, per_peak=True)
                            ppm_acc = torch.maximum(ppm_acc, _sum_peak_ll(pll_m, peak_w, peak_spec, spec_valid))
                    else:
                        with torch.autocast("cuda", enabled=False):
                            uc = model.cond(u_adduct, u_lib, u_dom_vec, u_mode, ce_slots[0], u_pmz)
                        ll_d, _, _ = head_fn(
                            pair_x, pair_uspec, pair_row, row_spec, peak_spec, peak_w, meas_dom, pol_mode,
                            log_range, spec_valid, uc, t_stock, iv, ep, ei, dm, mz,
                        )
                        ppm_acc = torch.maximum(ppm_acc, ll_d)
            return (0.5 * ppm_acc + 0.5 * ll_grass)[:, None], info

        out = torch.empty((S, len(SCORE_COLS)), dtype=torch.float32, device=dev)
        out[:, COL_INDEX["stock"]] = ll_stock

        # Precompute grass-reweighted peak_w vectors (zero extra neural passes).
        w_clip_005 = grass_reweight_peak_w(peak_w, peak_spec, S, mode="clip", threshold=0.005)
        w_clip_01 = grass_reweight_peak_w(peak_w, peak_spec, S, mode="clip", threshold=0.01)
        w_clip_02 = grass_reweight_peak_w(peak_w, peak_spec, S, mode="clip", threshold=0.02)
        w_clip_05 = grass_reweight_peak_w(peak_w, peak_spec, S, mode="clip", threshold=0.05)
        w_soft_01 = grass_reweight_peak_w(peak_w, peak_spec, S, mode="soft", threshold=0.01)
        w_pow_075 = grass_reweight_peak_w(peak_w, peak_spec, S, mode="power", power=0.75)
        w_pow_100 = grass_reweight_peak_w(peak_w, peak_spec, S, mode="power", power=1.00)

        pll_stock = _peak_ll_from_signal(u_stock, t_stock, log_range, peak_spec, per_peak=True)
        out[:, COL_INDEX["grass_clip_005"]] = _sum_peak_ll(pll_stock, w_clip_005, peak_spec, spec_valid)
        out[:, COL_INDEX["grass_clip_01"]] = _sum_peak_ll(pll_stock, w_clip_01, peak_spec, spec_valid)
        out[:, COL_INDEX["grass_clip_02"]] = _sum_peak_ll(pll_stock, w_clip_02, peak_spec, spec_valid)
        out[:, COL_INDEX["grass_clip_05"]] = _sum_peak_ll(pll_stock, w_clip_05, peak_spec, spec_valid)
        out[:, COL_INDEX["grass_soft_01"]] = _sum_peak_ll(pll_stock, w_soft_01, peak_spec, spec_valid)
        out[:, COL_INDEX["grass_pow_075"]] = _sum_peak_ll(pll_stock, w_pow_075, peak_spec, spec_valid)
        out[:, COL_INDEX["grass_pow_100"]] = _sum_peak_ll(pll_stock, w_pow_100, peak_spec, spec_valid)

        # delta_ppm grid on cached row_logits_stock + edges (ZERO neural passes!).
        for dppm in DELTA_PPM_GRID:
            if dppm == 0.0:
                continue
            cname = f"ppm_{'m' if dppm < 0 else 'p'}{abs(int(dppm))}"
            off_shift = (model.offset_ppm.float() + float(dppm)).contiguous()
            out_ppm, *_ = _edge_op(
                row_logits_stock.contiguous(),
                t_stock.float().contiguous(),
                iv,
                row_spec.contiguous(),
                peak_spec.contiguous(),
                peak_w.float().contiguous(),
                meas_dom.contiguous(),
                pol_mode.contiguous(),
                log_range.float().contiguous(),
                ep,
                ei,
                dm,
                mz,
                off_shift,
                model.log_sigma_ppm.float().contiguous(),
                model.log_sigma_abs.float().contiguous(),
                spec_valid.contiguous(),
                None,
                True,
                False,
                False,
            )
            out[:, COL_INDEX[cname]] = out_ppm[:, 0]

        # 3 fragmentation domains x 7 CE slots (decoupled meas_dom = true instrument, PeakNoise = stock).
        u_c0_by_dom: list[torch.Tensor] = []
        u_step_unif_by_dom: list[torch.Tensor] = []
        pll_qtof_c0 = None

        # True-domain stepped components for step_{low,high,fullnoise,unif,wstock}_truedom.
        u_true_step: list[torch.Tensor] = [u_stock]
        t_true_step: list[torch.Tensor] = [t_stock]
        if has_stepped:
            for j in range(min(max_step_m, 6)):
                with torch.autocast("cuda", enabled=False):
                    uc_j = model.cond(u_adduct, u_lib, u_domain, u_mode, ce_slots[j + 1], u_pmz)
                    t_j = _unique_peak_noise(model, p_feat, up_spec, uc_j, peak_u)
                _, u_j, _ = head_fn(
                    pair_x, pair_uspec, pair_row, row_spec, peak_spec, peak_w, meas_dom, pol_mode,
                    log_range, spec_valid, uc_j, t_stock, iv, ep, ei, dm, mz,
                )
                u_true_step.append(u_j)
                t_true_step.append(t_j)
            w_unif = [torch.where(is_stepped_p, torch.zeros_like(n_ce_p), torch.ones_like(n_ce_p))]
            w_wstock = [torch.where(is_stepped_p, 1.0 / (n_ce_p + 1.0), torch.ones_like(n_ce_p))]
            w_low = [torch.where(is_stepped_p, torch.zeros_like(n_ce_p), torch.ones_like(n_ce_p))]
            w_high = [torch.where(is_stepped_p, torch.zeros_like(n_ce_p), torch.ones_like(n_ce_p))]
            m_eval = len(u_true_step) - 1
            for j in range(m_eval):
                act_j = is_stepped_p & comp_valid_u[j][peak_uspec]
                w_unif.append(torch.where(act_j, 1.0 / n_ce_p, torch.zeros_like(n_ce_p)))
                w_wstock.append(torch.where(act_j, 1.0 / (n_ce_p + 1.0), torch.zeros_like(n_ce_p)))
                # Linearly decaying (low-E heavy) vs rising (high-E heavy) weights over valid 0..m-1.
                # For m=3: low=[3,2,1]/6 = [0.5, 0.333, 0.167], high=[1,2,3]/6 = [0.167, 0.333, 0.5].
                denom_lin = 0.5 * n_ce_p * (n_ce_p + 1.0)
                w_low.append(torch.where(act_j, (n_ce_p - float(j)) / denom_lin, torch.zeros_like(n_ce_p)))
                w_high.append(torch.where(act_j, float(j + 1) / denom_lin, torch.zeros_like(n_ce_p)))

            for cname, wl in (
                ("step_unif_truedom", w_unif),
                ("step_wstock_truedom", w_wstock),
                ("step_low_truedom", w_low),
                ("step_high_truedom", w_high),
            ):
                u_m = _safe_lse_weighted(u_true_step, wl)
                pll_m = _peak_ll_from_signal(u_m, t_stock, log_range, peak_spec, per_peak=True)
                out[:, COL_INDEX[cname]] = _sum_peak_ll(pll_m, peak_w, peak_spec, spec_valid)

            # Full peak-density mixture with per-energy PeakNoise.
            pll_true_list = [
                _peak_ll_from_signal(u_true_step[k], t_true_step[k], log_range, peak_spec, per_peak=True)
                for k in range(len(u_true_step))
            ]
            pll_fn = _safe_lse_weighted(pll_true_list, w_unif)
            out[:, COL_INDEX["step_fullnoise_truedom"]] = _sum_peak_ll(pll_fn, peak_w, peak_spec, spec_valid)
        else:
            for cname in (
                "step_unif_truedom",
                "step_wstock_truedom",
                "step_low_truedom",
                "step_high_truedom",
                "step_fullnoise_truedom",
            ):
                out[:, COL_INDEX[cname]] = ll_stock

        # Domain x CE grid
        for d_idx, dom_id_val in enumerate(TTA_DOMAIN_IDS):
            u_dom_vec = torch.full((Su,), dom_id_val, dtype=torch.int64, device=dev)
            inst_dom_vec = torch.full((S,), dom_id_val, dtype=torch.int32, device=dev)
            u_dom_slots: list[torch.Tensor] = []

            for c_idx in range(7):
                with torch.autocast("cuda", enabled=False):
                    u_cond_dc = model.cond(u_adduct, u_lib, u_dom_vec, u_mode, ce_slots[c_idx], u_pmz)
                ll_dc, u_dc, rl_dc = head_fn(
                    pair_x, pair_uspec, pair_row, row_spec, peak_spec, peak_w, meas_dom, pol_mode,
                    log_range, spec_valid, u_cond_dc, t_stock, iv, ep, ei, dm, mz,
                )
                out[:, COL_INDEX[f"d{d_idx}_c{c_idx}"]] = ll_dc
                u_dom_slots.append(u_dc)

                if c_idx == 0:
                    u_c0_by_dom.append(u_dc)
                    if d_idx == 1:  # qtof
                        pll_qtof_c0 = _peak_ll_from_signal(u_dc, t_stock, log_range, peak_spec, per_peak=True)
                        out[:, COL_INDEX["grass_clip_01_qtof"]] = _sum_peak_ll(
                            pll_qtof_c0, w_clip_01, peak_spec, spec_valid
                        )
                    # Decoupling diagnostics at stock CE (c=0):
                    with torch.autocast("cuda", enabled=False):
                        t_dom = _unique_peak_noise(model, p_feat, up_spec, u_cond_dc, peak_u)
                    # 1) noisevar_d: cond_domain = noise_domain = d, meas_domain = true_domain
                    pll_nv = _peak_ll_from_signal(u_dc, t_dom, log_range, peak_spec, per_peak=True)
                    out[:, COL_INDEX[f"noisevar_d{d_idx}"]] = _sum_peak_ll(pll_nv, peak_w, peak_spec, spec_valid)
                    # 2) coupled_d: cond_domain = noise_domain = meas_domain = d
                    out_cp, *_ = _edge_op(
                        rl_dc.contiguous(),
                        t_dom.float().contiguous(),
                        iv,
                        row_spec.contiguous(),
                        peak_spec.contiguous(),
                        peak_w.float().contiguous(),
                        inst_dom_vec.contiguous(),
                        pol_mode.contiguous(),
                        log_range.float().contiguous(),
                        ep,
                        ei,
                        dm,
                        mz,
                        model.offset_ppm.float().contiguous(),
                        model.log_sigma_ppm.float().contiguous(),
                        model.log_sigma_abs.float().contiguous(),
                        spec_valid.contiguous(),
                        None,
                        True,
                        False,
                        False,
                    )
                    out[:, COL_INDEX[f"coupled_d{d_idx}"]] = out_cp[:, 0]

            # Per-domain stepped-CE peak-level superposition (uses u_dom_slots[0..6] already computed!).
            if has_stepped:
                w_u = [torch.where(is_stepped_p, torch.zeros_like(n_ce_p), torch.ones_like(n_ce_p))]
                w_ws = [torch.where(is_stepped_p, 1.0 / (n_ce_p + 1.0), torch.ones_like(n_ce_p))]
                for j in range(6):
                    act_j = is_stepped_p & comp_valid_u[j][peak_uspec]
                    w_u.append(torch.where(act_j, 1.0 / n_ce_p, torch.zeros_like(n_ce_p)))
                    w_ws.append(torch.where(act_j, 1.0 / (n_ce_p + 1.0), torch.zeros_like(n_ce_p)))
                u_su = _safe_lse_weighted(u_dom_slots, w_u)
                u_sws = _safe_lse_weighted(u_dom_slots, w_ws)
                u_step_unif_by_dom.append(u_su)
                out[:, COL_INDEX[f"step_unif_d{d_idx}"]] = _sum_peak_ll(
                    _peak_ll_from_signal(u_su, t_stock, log_range, peak_spec, per_peak=True),
                    peak_w, peak_spec, spec_valid,
                )
                out[:, COL_INDEX[f"step_wstock_d{d_idx}"]] = _sum_peak_ll(
                    _peak_ll_from_signal(u_sws, t_stock, log_range, peak_spec, per_peak=True),
                    peak_w, peak_spec, spec_valid,
                )
            else:
                u_step_unif_by_dom.append(u_dom_slots[0])
                out[:, COL_INDEX[f"step_unif_d{d_idx}"]] = out[:, COL_INDEX[f"d{d_idx}_c0"]]
                out[:, COL_INDEX[f"step_wstock_d{d_idx}"]] = out[:, COL_INDEX[f"d{d_idx}_c0"]]

        # Peak-level domain superpositions (exact ion-intensity mixtures across domains!).
        ones_q = torch.ones_like(u_stock)
        for cname, idxs, src in (
            ("dom_pmix_all", (0, 1, 2), u_c0_by_dom),
            ("dom_pmix_qo", (1, 2), u_c0_by_dom),
            ("dom_pmix_tq", (0, 1), u_c0_by_dom),
            ("step_dom_pmix_all", (0, 1, 2), u_step_unif_by_dom),
            ("step_dom_pmix_qo", (1, 2), u_step_unif_by_dom),
        ):
            w_eq = ones_q / float(len(idxs))
            u_dm = _safe_lse_weighted([src[i] for i in idxs], [w_eq] * len(idxs))
            pll_dm = _peak_ll_from_signal(u_dm, t_stock, log_range, peak_spec, per_peak=True)
            out[:, COL_INDEX[cname]] = _sum_peak_ll(pll_dm, peak_w, peak_spec, spec_valid)
            if cname == "step_dom_pmix_qo":
                out[:, COL_INDEX["grass_clip_01_step_qo"]] = _sum_peak_ll(pll_dm, w_clip_01, peak_spec, spec_valid)

        return out, info


def load_v4_model(run_dir: Path, audit: Path, device: torch.device) -> tuple[ForwardModel, dict, dict]:
    saved, finish = resolve_endpoint(run_dir, audit)
    cfg = ForwardConfig(**saved["config"]["model"])
    model = ForwardModel(cfg).to(device).eval()
    model.load_state_dict(saved["weights"], strict=True)
    return model, saved, finish


def _build_compiled_runners(model: ForwardModel, panel: StagedEval, device: torch.device, *, compile_modules: bool):
    trunks, heads, statics, peak_bufs = [], [], [], []
    for shape in panel.shapes:
        augmented = replace(shape, peak_feats=N_PEAK_FEATURES)
        tr_mod = TrunkModule(model, augmented, panel.hits).eval()
        hd_mod = HeadModule(model).eval()
        tr_fn = torch.compile(tr_mod, dynamic=False) if compile_modules else tr_mod
        hd_fn = torch.compile(hd_mod, dynamic=False) if compile_modules else hd_mod
        st = StaticBatch(shape, device)
        pb = PeakBuffer(shape, device)
        st.views["p_feat"] = pb.output
        trunks.append(tr_fn)
        heads.append(hd_fn)
        statics.append(st)
        peak_bufs.append(pb)
    return trunks, heads, statics, peak_bufs


def score_panel_tta(
    model: ForwardModel,
    panel: StagedEval,
    sidecar: PeakFeatureSidecar,
    workers: int,
    device: torch.device,
    *,
    mode: str = "full",
    max_steps: int | None = None,
    compile_modules: bool = True,
    runners=None,
) -> tuple[np.ndarray, dict]:
    """Score one staged panel returning per-instance float32 matrix (N_inst, n_cols) and timing stats."""
    n_cols = len(SCORE_COLS) if mode == "full" else 1
    total_inst = len(panel.cell_index) if max_steps is None else int(panel.inst_off[min(max_steps, len(panel))])
    out_gpu = torch.empty((total_inst, n_cols), dtype=torch.float32, device=device)

    if runners is None:
        trunks, heads, statics, peak_bufs = _build_compiled_runners(
            model, panel, device, compile_modules=compile_modules
        )
    else:
        trunks, heads, statics, peak_bufs = runners

    matching = torch.zeros(3, dtype=torch.int64, device=device)
    n_steps = len(panel) if max_steps is None else min(max_steps, len(panel))
    t_start = time.monotonic()
    t_warm_start = None
    warm_steps = 0
    warm_inst = 0

    for step, bucket, raw in replay_buffers(panel.steps, n_steps, workers):
        a, b = map(int, panel.inst_off[step:step + 2])
        views = panel.shapes[bucket].views(raw)
        scans = physical_slots(views["i_spec"][:b - a].numpy(), panel.i_spec[a:b])
        counts = views["s_peaks"].numpy()
        statics[bucket].load(raw)
        peak_bufs[bucket].load(sidecar, scans, counts[:len(scans)])
        if step == min(4, n_steps - 1):
            torch.cuda.synchronize()
            t_warm_start = time.monotonic()
        scores, info = eval_tta_tile(model, trunks[bucket], heads[bucket], statics[bucket].views, mode=mode)
        out_gpu[a:b].copy_(scores[:b - a])
        matching.add_(info)
        if t_warm_start is not None and step > min(4, n_steps - 1):
            warm_steps += 1
            warm_inst += (b - a)
        if (step + 1) % 512 == 0:
            print(f"  [{panel.panel} {mode}] {step + 1}/{n_steps} tiles ({time.monotonic() - t_start:.1f}s)", flush=True)

    torch.cuda.synchronize()
    t_end = time.monotonic()
    edges, edge_ov, hit_ov = matching.tolist()
    if edges <= 0 or edge_ov or hit_ov:
        raise ValueError(f"{panel.panel}: matching overflow or zero edges: {edges}, {edge_ov}, {hit_ov}")

    arr = out_gpu.cpu().numpy()
    if not np.isfinite(arr).all():
        bad = np.argwhere(~np.isfinite(arr))[:5].tolist()
        raise ValueError(f"{panel.panel}: nonfinite TTA scores at {bad}")

    warm_s = (t_end - t_warm_start) if t_warm_start is not None else (t_end - t_start)
    stats = {
        "panel": panel.panel,
        "mode": mode,
        "steps": n_steps,
        "instances": total_inst,
        "wall_s": t_end - t_start,
        "warm_s": warm_s,
        "warm_steps": warm_steps,
        "warm_inst": warm_inst,
        "ms_per_tile_warm": (1000.0 * warm_s / max(warm_steps, 1)) if warm_steps else None,
        "edges": edges,
        "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    return arr, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panels", nargs="+", default=["h1-k128", "np500-k128", "np500-table", "np500-table_perm", "w1"])
    ap.add_argument("--mode", choices=("full", "stock", "stepped_only", "prod_fast"), default="full")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--benchmark-overhead", action="store_true",
                    help="Interleave stock vs stepped_only vs full on --max-steps tiles to measure exact overhead ratio.")
    args = ap.parse_args()

    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    audit = args.data / fit_eval.GUARD
    model, saved, finish = load_v4_model(args.run, audit, device)
    _, stages, peaks, _ = fit_eval.registered_inputs(args.data, fit_eval.native.Inputs())
    stage_by_name = {json.loads((s / "manifest.json").read_text())["panel"]: s for s in stages}

    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        if args.benchmark_overhead:
            # Interleaved A B C A B C timing comparison (survives host contention cleanly per AGENTS.md).
            panel_name = args.panels[0]
            st_path = stage_by_name[panel_name]
            panel = open_staged_ro(st_path)
            sidecar = open_sidecar_ro(peaks[panel_name], packed_eval_path(st_path))
            steps = args.max_steps or 64
            runners = _build_compiled_runners(model, panel, device, compile_modules=not args.no_compile)
            # Warm compile once before interleaved timing.
            score_panel_tta(model, panel, sidecar, args.workers, device, mode="full", max_steps=min(8, steps), runners=runners)
            bench = {}
            for m in ("stock", "stepped_only", "prod_fast", "full", "stock", "stepped_only", "prod_fast", "full"):
                torch.cuda.reset_peak_memory_stats()
                arr, stats = score_panel_tta(
                    model, panel, sidecar, args.workers, device,
                    mode=m, max_steps=steps, runners=runners,
                )
                bench.setdefault(m, []).append(stats)
                if m == "full":
                    full_stock = arr[:, 0]
                elif m == "stock":
                    bare_stock = arr[:, 0]
            parity_max = float(np.max(np.abs(full_stock - bare_stock)))
            summary = {
                "panel": panel_name,
                "steps": steps,
                "stock_vs_full_max_abs_diff": parity_max,
                "runs": bench,
            }
            receipt.write(args.out / "benchmark.json", summary)
            print(json.dumps(summary, indent=2), flush=True)
            return

        results = {}
        for name in args.panels:
            st_path = stage_by_name[name]
            out_npy = args.out / f"{name}.npy"
            out_json = args.out / f"{name}.json"
            if out_npy.is_file() and out_json.is_file() and args.max_steps is None:
                print(f"Skipping completed panel {name}", flush=True)
                results[name] = json.loads(out_json.read_text())
                continue
            panel = open_staged_ro(st_path)
            sidecar = open_sidecar_ro(peaks[name], packed_eval_path(st_path))
            torch.cuda.reset_peak_memory_stats()
            arr, stats = score_panel_tta(
                model, panel, sidecar, args.workers, device,
                mode=args.mode, max_steps=args.max_steps, compile_modules=not args.no_compile,
            )
            np.save(out_npy, arr, allow_pickle=False)
            stats["columns"] = list(SCORE_COLS) if args.mode == "full" else [args.mode]
            stats["checkpoint"] = finish["checkpoint"]
            receipt.write(out_json, stats)
            results[name] = stats
            print(json.dumps(stats), flush=True)
            del panel, arr
            torch.compiler.reset()
            torch.cuda.empty_cache()

    receipt.write(args.out / "summary.json", {
        "format": FORMAT,
        "run": str(args.run),
        "checkpoint": finish["checkpoint"],
        "columns": list(SCORE_COLS),
        "panels": results,
        "usage": scope.report(),
    })


if __name__ == "__main__":
    main()
