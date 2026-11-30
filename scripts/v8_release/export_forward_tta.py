"""Fast, exact shared-trunk Forward-TTA (`forward_tta_v1_fast`) + zero-FLOP `bilat_log` (`unmatched_sum`) exporter.

Runs ONLY the exact minimal head passes required by ``casmi.forward.tta.score_bag_unified_tta(..., mode="fast")``
(3-9 heads/tile on known-CE tiles, 6-18 on NaN-CE tiles) plus optional exact 15ppm ``unmatched_sum``
computed directly from ``row_logits_stock`` against raw centroid stores (zero extra neural passes).

Exports clean ``v8-unify``-ready parquets keyed uniquely on ``(qid, ik14)`` with zero ``pc_sids``
and strict ``H2`` seal protection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import polars as pl
import torch
import triton
import triton.language as tl
from torch import nn

from casmi import compile_cache, receipt, usage
from casmi.cuda_graph import StaticBatch, use_expandable_segments
from casmi.data.domains import DOMAIN_INDEX
from casmi.e2s.gpumatch import expand, item_table
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.model import INDEX_FIELDS, ForwardModel, scatter_lse
from casmi.forward.tta import (
    DELTA_PPM_GRID,
    TTA_DOMAIN_IDS,
    _peak_ll_from_signal,
    grass_reweight_peak_w,
    score_bag_unified_tta,
)
from casmi.kernels.match_lik import _compact_op, _edge_op
from casmi.specworld.data import check_unsealed
from scripts.forward_tta.eval_tta import _bag_groups
from scripts.forward_tta.score_tta import (
    HeadModule,
    _build_unique_ce_slots,
    _safe_lse_weighted,
    _sum_peak_ll,
    _unique_peak_noise,
    load_v4_model,
    open_sidecar_ro,
    open_staged_ro,
)
from scripts.forward_v3.peak_features import packed_eval_path
from scripts.forward_v3.score import PeakBuffer, physical_slots
from scripts.fwd_gap import fit_eval
from scripts.path_ion_fit.replay import replay_buffers

FAST_COLS: tuple[str, ...] = (
    "stock",
    "grass_soft_01",
    *(f"ppm_{'m' if p < 0 else 'p'}{abs(int(p))}" for p in DELTA_PPM_GRID if p != 0.0),
    *(f"d{d}_c{c}" for d in range(3) for c in range(7)),
    *(f"step_unif_d{d}" for d in range(3)),
)
FAST_IDX = {name: i for i, name in enumerate(FAST_COLS)}
DOM_TO_TTA = {
    DOMAIN_INDEX["timstof"]: 0,
    DOMAIN_INDEX["qtof"]: 1,
    DOMAIN_INDEX["orbitrap"]: 2,
    DOMAIN_INDEX["itft"]: 2,
}


@triton.jit
def _absent_15ppm_kernel(
    mz,
    valid,
    rs,
    scan,
    off,
    observed,
    result,
    n: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    active = tl.load(valid + i, i < n, other=False)
    mass = tl.load(mz + i, active, other=1.0)
    inst = tl.load(rs + i // width, active, other=0)
    s = tl.load(scan + inst, active, other=0)
    first = tl.load(off + s, active, other=0)
    end = tl.load(off + s + 1, active, other=0)
    lo, hi = first, end
    while tl.sum((lo < hi).to(tl.int32), axis=0) > 0:
        mid = (lo + hi) // 2
        value = tl.load(observed + mid, lo < hi, other=float("inf"))
        right = (lo < hi) & (value < mass)
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(right, hi, mid)
    above = tl.load(observed + lo, lo < end, other=0.0)
    below = tl.load(observed + lo - 1, lo > first, other=0.0)
    match = ((lo < end) & (tl.abs(above - mass) <= 15e-6 * above)) | (
        (lo > first) & (tl.abs(below - mass) <= 15e-6 * below)
    )
    tl.store(result + i, active & ~match, i < n)


def absent_15ppm(
    mz: torch.Tensor,
    valid: torch.Tensor,
    row_spec: torch.Tensor,
    scan: torch.Tensor,
    off: torch.Tensor,
    observed: torch.Tensor,
) -> torch.Tensor:
    """Exact 15 ppm raw-centroid absence test matching ``absent_gpu.py``."""
    out = torch.empty_like(valid)
    grid = (triton.cdiv(mz.numel(), 256),)
    _absent_15ppm_kernel[grid](
        mz.contiguous(),
        valid.contiguous(),
        row_spec.int().contiguous(),
        scan.int().contiguous(),
        off.int().contiguous(),
        observed.contiguous(),
        out,
        mz.numel(),
        mz.shape[1],
        256,
    )
    return out


class FastTrunkModule(nn.Module):
    """Condition-independent trunk + exact FP64 peak matching + ion mass table for zero-FLOP bilat_log."""

    def __init__(self, model: ForwardModel, shape, hits: int, *, with_bilat: bool = False):
        super().__init__()
        self.model = model
        self.shape = shape
        self.hits = hits
        self.with_bilat = with_bilat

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
        if self.with_bilat:
            masses, mass_valid = item_table(
                matching["row_mass"],
                matching["row_h"],
                matching["row_o"],
                matching["spec_charge"][row_spec],
                matching["spec_carrier_mass"][row_spec],
                matching["spec_carrier_h"][row_spec],
                matching["spec_pmz"][row_spec],
            )
        else:
            masses = pair_x.new_empty((0, 0), dtype=torch.float64)
            mass_valid = pair_x.new_empty((0, 0), dtype=torch.bool)
        return (
            pair_x,
            pair_spec,
            pair_row,
            batch["row_spec"],
            batch["peak_spec"],
            batch["peak_w"],
            batch["domain_id"],
            batch["mode"],
            batch["log_range"],
            batch["spec_valid"],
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
            masses,
            mass_valid,
        )


def load_raw_observations(panel, raw_source: Path, device: torch.device):
    """Load exact 1-to-1 raw centroids for ``absent_15ppm`` (matches ``absent_gpu.py``)."""
    raw_off = np.load(raw_source / "peak_off.npy", mmap_mode="r")
    raw_mz = np.load(raw_source / "mz.npy", mmap_mode="r")
    raw_int = np.load(raw_source / "intensity.npy", mmap_mode="r")
    scans, inverse = np.unique(panel.i_spec, return_inverse=True)
    if len(raw_off) - 1 != len(panel.spectra.off) - 1:
        raise ValueError(f"{panel.panel}: raw observations scan count mismatch")
    chunks = []
    for s in scans:
        a, b = int(raw_off[s]), int(raw_off[s + 1])
        mz = np.asarray(raw_mz[a:b], np.float64)
        mz = np.unique(mz[np.isfinite(mz) & (mz > 0) & (raw_int[a:b] > 0)])
        chunks.append(mz)
    concat = np.concatenate(chunks)
    offsets = np.r_[0, np.cumsum([len(z) for z in chunks])].astype(np.int32)
    return (
        torch.as_tensor(offsets, device=device, dtype=torch.int32),
        torch.as_tensor(concat, device=device, dtype=torch.float64),
        inverse.astype(np.int32),
    )


@torch.no_grad()
def eval_fast_tile(
    model: ForwardModel,
    trunk_fn,
    head_fn,
    views: dict[str, torch.Tensor],
    *,
    with_bilat: bool = False,
    raw_scan: torch.Tensor | None = None,
    obs_off: torch.Tensor | None = None,
    obs_mz: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Compute ONLY exact minimal columns needed for ``score_bag_unified_tta(..., mode='fast')`` + optional ``unmatched_sum``."""
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        (
            pair_x,
            pair_spec,
            pair_row,
            row_spec,
            peak_spec,
            peak_w,
            meas_dom,
            pol_mode,
            log_range,
            spec_valid,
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
            masses,
            mass_valid,
        ) = trunk_fn(views)

        S = spec_valid.shape[0]
        Su = u_adduct.shape[0]
        dev = pair_x.device
        pair_uspec = inst_spec[pair_spec]
        peak_uspec = inst_spec[peak_spec.long()]

        with torch.autocast("cuda", enabled=False):
            u_cond_stock = model.cond(u_adduct, u_lib, u_domain, u_mode, u_ce.float(), u_pmz)
            t_stock = _unique_peak_noise(model, p_feat, up_spec, u_cond_stock, peak_u)

        ll_stock, u_stock, row_logits_stock = head_fn(
            pair_x, pair_uspec, pair_row, row_spec, peak_spec, peak_w, meas_dom, pol_mode,
            log_range, spec_valid, u_cond_stock, t_stock, iv, ep, ei, dm, mz,
        )

        # Optional zero-FLOP bilateral unmatched_sum on stock predicted ion distribution
        unm_sum = None
        if with_bilat:
            with torch.autocast("cuda", enabled=False):
                rs_l = row_spec.long()
                valid_m = mass_valid & spec_valid[rs_l, None] & row_logits_stock.isfinite()
                logits_m = row_logits_stock.float().masked_fill(~valid_m, -torch.inf)
                z = scatter_lse(logits_m.logsumexp(1), rs_l, S)
                p = (logits_m - torch.where(z.isfinite(), z, 0.0)[rs_l, None]).exp()
                miss = absent_15ppm(masses, valid_m, row_spec, raw_scan, obs_off, obs_mz)
                unm_sum = torch.zeros(S, dtype=torch.float32, device=dev).index_add_(
                    0, rs_l, torch.where(miss, p, 0.0).sum(1)
                )

        out = torch.empty((S, len(FAST_COLS)), dtype=torch.float32, device=dev)
        out[:, FAST_IDX["stock"]] = ll_stock

        # Free soft grass reweighting on stock peak likelihoods
        pll_stock = _peak_ll_from_signal(u_stock, t_stock, log_range, peak_spec, per_peak=True)
        w_soft = grass_reweight_peak_w(peak_w, peak_spec, S, mode="soft", threshold=0.01)
        out[:, FAST_IDX["grass_soft_01"]] = _sum_peak_ll(pll_stock, w_soft, peak_spec, spec_valid)

        # Free 8 delta_ppm offsets on cached edges & row_logits_stock
        for dppm in DELTA_PPM_GRID:
            if dppm == 0.0:
                continue
            cname = f"ppm_{'m' if dppm < 0 else 'p'}{abs(int(dppm))}"
            off_shift = (model.offset_ppm.float() + float(dppm)).contiguous()
            out_ppm, *_ = _edge_op(
                row_logits_stock.contiguous(), t_stock.float().contiguous(), iv,
                row_spec.contiguous(), peak_spec.contiguous(), peak_w.float().contiguous(),
                meas_dom.contiguous(), pol_mode.contiguous(), log_range.float().contiguous(),
                ep, ei, dm, mz, off_shift, model.log_sigma_ppm.float().contiguous(),
                model.log_sigma_abs.float().contiguous(), spec_valid.contiguous(),
                None, True, False, False,
            )
            out[:, FAST_IDX[cname]] = out_ppm[:, 0]

        ce_slots, n_ce_u, comp_valid_u = _build_unique_ce_slots(u_ce)
        max_step_m = int(n_ce_u.max().item()) if Su else 0
        has_nan = bool((n_ce_u == 0).any().item())
        has_stepped = bool((n_ce_u >= 2).any().item())
        is_stepped_p = (n_ce_u >= 2)[peak_uspec]
        n_ce_p = n_ce_u[peak_uspec].float().clamp(min=1.0)

        # Orbitrap/ITFT-only tiles ONLY ever read d=2 (orbitrap) in score_bag_unified_tta!
        orb_id = TTA_DOMAIN_IDS[2]
        itft_id = DOMAIN_INDEX["itft"]
        all_orb = bool(((u_domain == orb_id) | (u_domain == itft_id)).all().item())
        active_doms = (2,) if all_orb else (0, 1, 2)

        # Initialize unused slots to ll_stock (safe neutral fill)
        for d_idx in range(3):
            for c_idx in range(7):
                out[:, FAST_IDX[f"d{d_idx}_c{c_idx}"]] = ll_stock
            out[:, FAST_IDX[f"step_unif_d{d_idx}"]] = ll_stock

        for d_idx in active_doms:
            dom_id_val = TTA_DOMAIN_IDS[d_idx]
            u_dom_vec = torch.full((Su,), dom_id_val, dtype=torch.int64, device=dev)

            # c=0 (stock CE): reuse ll_stock/u_stock if every unique spectrum in tile already has this exact domain!
            if bool((u_domain == dom_id_val).all().item()):
                ll_d0, u_d0 = ll_stock, u_stock
            else:
                with torch.autocast("cuda", enabled=False):
                    uc0 = model.cond(u_adduct, u_lib, u_dom_vec, u_mode, ce_slots[0], u_pmz)
                ll_d0, u_d0, _ = head_fn(
                    pair_x, pair_uspec, pair_row, row_spec, peak_spec, peak_w, meas_dom, pol_mode,
                    log_range, spec_valid, uc0, t_stock, iv, ep, ei, dm, mz,
                )
            out[:, FAST_IDX[f"d{d_idx}_c0"]] = ll_d0

            # c=1..6 ONLY needed when tile has NaN-CE scans OR stepped-CE scans!
            need_c_max = 6 if has_nan else (min(max_step_m, 6) if has_stepped else 0)
            u_slots = [u_d0]
            for c_idx in range(1, need_c_max + 1):
                with torch.autocast("cuda", enabled=False):
                    uc = model.cond(u_adduct, u_lib, u_dom_vec, u_mode, ce_slots[c_idx], u_pmz)
                ll_dc, u_dc, _ = head_fn(
                    pair_x, pair_uspec, pair_row, row_spec, peak_spec, peak_w, meas_dom, pol_mode,
                    log_range, spec_valid, uc, t_stock, iv, ep, ei, dm, mz,
                )
                out[:, FAST_IDX[f"d{d_idx}_c{c_idx}"]] = ll_dc
                u_slots.append(u_dc)

            if has_stepped:
                w_u = [torch.where(is_stepped_p, torch.zeros_like(n_ce_p), torch.ones_like(n_ce_p))]
                for j in range(len(u_slots) - 1):
                    act_j = is_stepped_p & comp_valid_u[j][peak_uspec]
                    w_u.append(torch.where(act_j, 1.0 / n_ce_p, torch.zeros_like(n_ce_p)))
                u_su = _safe_lse_weighted(u_slots, w_u)
                out[:, FAST_IDX[f"step_unif_d{d_idx}"]] = _sum_peak_ll(
                    _peak_ll_from_signal(u_su, t_stock, log_range, peak_spec, per_peak=True),
                    peak_w, peak_spec, spec_valid,
                )
            else:
                out[:, FAST_IDX[f"step_unif_d{d_idx}"]] = ll_d0

        return out, unm_sum, info


def aggregate_fast_tta(arr: np.ndarray, panel) -> tuple[np.ndarray, np.ndarray]:
    """Run exact ``score_bag_unified_tta(..., mode='fast')`` per bag -> (tta_ll, stock_ll)."""
    n_rows = panel.rows.height
    stock_ll = np.bincount(panel.cell_index, weights=arr[:, FAST_IDX["stock"]].astype(np.float64), minlength=n_rows)
    tta_ll = np.full(n_rows, np.nan, dtype=np.float64)

    groups = _bag_groups(panel.rows, panel.cell_index, panel.i_spec)
    dom_ce_cols = np.array([[FAST_IDX[f"d{d}_c{c}"] for c in range(7)] for d in range(3)], dtype=np.int64)
    ppm_cols = np.array(
        [FAST_IDX["stock"] if p == 0.0 else FAST_IDX[f"ppm_{'m' if p < 0 else 'p'}{abs(int(p))}"] for p in DELTA_PPM_GRID],
        dtype=np.int64,
    )
    step_dom_cols = np.array([FAST_IDX[f"step_unif_d{d}"] for d in range(3)], dtype=np.int64)
    sp = panel.spectra

    for _bid, u_c, u_s, mat in groups:
        n_ce_s = np.isfinite(sp.ce[u_s]).sum(axis=1)
        dom_s = sp.domain_id[u_s]
        tta_d_s = np.array([DOM_TO_TTA.get(int(d), 1) for d in dom_s], dtype=np.int64)

        L_4d = arr[mat[:, :, None, None], dom_ce_cols[None, None, :, :]].astype(np.float64)
        L_step_d = arr[mat[:, :, None], step_dom_cols[None, None, :]].astype(np.float64)
        L_ppm = arr[mat[:, :, None], ppm_cols[None, None, :]].astype(np.float64)
        stock_ks = arr[mat, FAST_IDX["stock"]].astype(np.float64)
        grass_soft_ks = arr[mat, FAST_IDX["grass_soft_01"]].astype(np.float64)

        sc, _ = score_bag_unified_tta(
            L_4d, L_step_d, L_ppm, stock_ks, grass_soft_ks, n_ce_s, tta_d_s,
            mode="fast", grass_weight=0.5, use_ppm=True,
        )
        tta_ll[u_c] = sc
    if not np.isfinite(tta_ll).all():
        raise ValueError(f"{panel.panel}: nonfinite aggregated TTA scores")
    return tta_ll, stock_ll


def raw_store_for_panel(data: Path, panel_name: str) -> Path:
    if panel_name == "w1":
        return data / "corpus/spectra_store"
    if panel_name == "h1-k128":
        return data / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"
    return data / "bench/np-series/input-v1/input/spectra_store"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data"))
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--prefix", type=str, required=True, help="Column prefix, e.g. fwd40 or fwd45")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panels", nargs="+", default=["h1-k128", "np500-k128", "np500-table", "np500-table_perm", "w1"])
    ap.add_argument("--with-bilat", action="store_true", help="Also export exact 15ppm unmatched_sum for bilat_log")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("export_forward_tta.py must run through mlq and gpuscope")

    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    workers = compile_cache.pool_size(args.workers)
    audit = args.data / fit_eval.GUARD
    model, _, finish = load_v4_model(args.run, audit, device)
    _, stages, peaks, _ = fit_eval.registered_inputs(args.data, fit_eval.native.Inputs())
    stage_by_name = {json.loads((s / "manifest.json").read_text())["panel"]: s for s in stages}
    args.out.mkdir(parents=True, exist_ok=True)

    summary = {}
    with usage.Scope() as scope:
        for name in args.panels:
            out_pq = args.out / f"{name}.parquet"
            out_json = args.out / f"{name}.json"
            if out_pq.is_file() and out_json.is_file():
                print(f"[{args.prefix}/{name}] already exported -> skipping", flush=True)
                summary[name] = json.loads(out_json.read_text())
                continue

            t0 = time.monotonic()
            st_path = check_unsealed(stage_by_name[name])
            panel = open_staged_ro(st_path)
            sidecar = open_sidecar_ro(peaks[name], packed_eval_path(st_path))

            obs_off = obs_mz = scan_indices_host = None
            if args.with_bilat:
                obs_off, obs_mz, scan_indices = load_raw_observations(panel, raw_store_for_panel(args.data, name), device)
                scan_indices_host = torch.from_numpy(scan_indices)

            trunks, heads, statics, peak_bufs, raw_scan_bufs = [], [], [], [], []
            for shape in panel.shapes:
                augmented = replace(shape, peak_feats=N_PEAK_FEATURES)
                tr_mod = FastTrunkModule(model, augmented, panel.hits, with_bilat=args.with_bilat).eval()
                hd_mod = HeadModule(model).eval()
                trunks.append(torch.compile(tr_mod, dynamic=False) if not args.no_compile else tr_mod)
                heads.append(torch.compile(hd_mod, dynamic=False) if not args.no_compile else hd_mod)
                st = StaticBatch(shape, device)
                pb = PeakBuffer(shape, device)
                st.views["p_feat"] = pb.output
                statics.append(st)
                peak_bufs.append(pb)
                raw_scan_bufs.append(torch.zeros(shape.spectra, dtype=torch.int32, device=device) if args.with_bilat else None)

            total_inst = len(panel.cell_index)
            out_gpu = torch.empty((total_inst, len(FAST_COLS)), dtype=torch.float32, device=device)
            unm_gpu = torch.empty((total_inst,), dtype=torch.float32, device=device) if args.with_bilat else None
            matching = torch.zeros(3, dtype=torch.int64, device=device)
            torch.cuda.reset_peak_memory_stats()

            n_steps = len(panel)
            for step, bucket, raw in replay_buffers(panel.steps, n_steps, workers):
                a, b = map(int, panel.inst_off[step : step + 2])
                views = panel.shapes[bucket].views(raw)
                scans = physical_slots(views["i_spec"][: b - a].numpy(), panel.i_spec[a:b])
                counts = views["s_peaks"].numpy()
                statics[bucket].load(raw)
                peak_bufs[bucket].load(sidecar, scans, counts[: len(scans)])
                rscan = None
                if args.with_bilat:
                    rscan = raw_scan_bufs[bucket]
                    rscan[: b - a].copy_(scan_indices_host[a:b], non_blocking=False)
                sc_tile, unm_tile, info = eval_fast_tile(
                    model, trunks[bucket], heads[bucket], statics[bucket].views,
                    with_bilat=args.with_bilat, raw_scan=rscan, obs_off=obs_off, obs_mz=obs_mz,
                )
                out_gpu[a:b].copy_(sc_tile[: b - a])
                if args.with_bilat and unm_tile is not None:
                    unm_gpu[a:b].copy_(unm_tile[: b - a])
                matching.add_(info)
                if (step + 1) % 512 == 0:
                    print(f"  [{args.prefix}/{name}] {step+1}/{n_steps} tiles ({time.monotonic()-t0:.1f}s)", flush=True)

            torch.cuda.synchronize()
            edges, edge_ov, hit_ov = matching.tolist()
            if edges <= 0 or edge_ov or hit_ov:
                raise ValueError(f"{name}: matching overflow {edges}, {edge_ov}, {hit_ov}")

            arr = out_gpu.cpu().numpy()
            if not np.isfinite(arr).all():
                raise ValueError(f"{name}: nonfinite fast-TTA instance scores")
            tta_ll, stock_ll = aggregate_fast_tta(arr, panel)

            cols = [
                panel.rows["qid"].cast(pl.Int64),
                panel.rows["ik14"].cast(pl.String),
                pl.Series(f"{args.prefix}_tta_ll", tta_ll.astype(np.float64)),
                pl.Series(f"{args.prefix}_stock_ll", stock_ll.astype(np.float64)),
            ]
            unm_parity = None
            if args.with_bilat and unm_gpu is not None:
                unm_inst = unm_gpu.cpu().numpy().astype(np.float64)
                if not np.isfinite(unm_inst).all():
                    raise ValueError(f"{name}: nonfinite unmatched_sum")
                counts_row = np.bincount(panel.cell_index, minlength=panel.rows.height)
                unm_row = np.bincount(panel.cell_index, weights=unm_inst, minlength=panel.rows.height) / np.maximum(counts_row, 1)
                cols.append(pl.Series(f"{args.prefix}_unm_sum", unm_row))
                # Verify parity against archived absent_*.parquet when available
                ref_abs = args.data / f"tmp/lead/unexp_absent_20261127/absent_{name}.parquet"
                if ref_abs.is_file():
                    ref_df = pl.read_parquet(ref_abs, columns=["qid", "ik14", "unmatched_sum"]).with_columns(pl.col("qid").cast(pl.Int64))
                    chk = pl.DataFrame({"qid": panel.rows["qid"].cast(pl.Int64), "ik14": panel.rows["ik14"], "u": unm_row}).join(
                        ref_df, on=["qid", "ik14"], how="inner"
                    )
                    unm_parity = float(np.median(np.abs(chk["u"].to_numpy() - chk["unmatched_sum"].to_numpy())))

            df_out = pl.DataFrame(cols)
            if df_out.select("qid", "ik14").is_duplicated().any():
                raise ValueError(f"{name}: duplicate (qid, ik14) rows in export")
            tmp_pq = out_pq.with_suffix(".tmp.parquet")
            df_out.write_parquet(tmp_pq)
            tmp_pq.replace(out_pq)

            stats = {
                "panel": name,
                "prefix": args.prefix,
                "rows": df_out.height,
                "instances": total_inst,
                "wall_s": round(time.monotonic() - t0, 2),
                "peak_vram_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                "with_bilat": args.with_bilat,
                "unm_med_abs_diff_vs_ref": unm_parity,
                "checkpoint": finish["checkpoint"],
                "file": receipt.file_digest(out_pq),
            }
            receipt.write(out_json, stats)
            summary[name] = stats
            print(f"[{args.prefix}/{name}] DONE: {json.dumps(stats)}", flush=True)

            del panel, arr, out_gpu, unm_gpu, trunks, heads, statics, peak_bufs
            torch.compiler.reset()
            torch.cuda.empty_cache()

    receipt.write(args.out / "export_manifest.json", {
        "prefix": args.prefix,
        "run": str(args.run),
        "checkpoint": finish["checkpoint"],
        "panels": summary,
        "usage": scope.report(),
    })


if __name__ == "__main__":
    main()
