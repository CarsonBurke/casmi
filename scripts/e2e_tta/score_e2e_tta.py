"""Shared-structure GPU scorer for E2E-TTA (`IsoFormer-E2E v10.2`) across all 5 sealed panels.

Panels:
  - h1-k128         (308 bags / 154 primary, Orbitrap 100% CE=NaN)
  - np500-k128      (975 bags / 500 primary, QTOF+timsTOF 40.6% CE=NaN)
  - np500-table     (500 queries K64 SwapGuard right)
  - np500-table_perm(500 queries K64 SwapGuard permuted)
  - w1              (2,750 bags: 250 enveda-np-examples + 1,500 pub + 1,000 e180)

Reuses `OmniModel.structure` + IsoFormer molecule unpack (`mol_tokens`, `row_h`, `struct_bias`)
ONCE per batch, skips views that are bit-identical to `stock` on the current batch (e.g. NaN-CE
views on batches with no NaN-CE scans; stepped-CE views on batches with no stepped scans), and
emits compact per-panel parquets + receipts + timing telemetry under `data/tmp/e2e_tta_20261129/`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.batchbuf import views
from casmi.cache import release_random
from casmi.cuda_graph import use_expandable_segments
from casmi.device import amp_dtype as device_amp_dtype
from casmi.device import require_fp32_matmul
from casmi.e2s.ktrain import CostTables
from casmi.isoformer.data import (
    PrecomputedBagCPU,
    adduct_carrier_array,
    precompute_peak_bag_cpu,
    transfer_precomputed,
)
from casmi.isoformer.eval import (
    _build_full_ctx_selection,
    _load_compiled_scoring_bundle,
    _pack_read_batches,
    _prepare_table_units,
    _transfer_scores,
    bag_absent_probabilities,
)
from casmi.isoformer.fp_sidecar import FpSidecar
from casmi.isoformer.library_data import LibrarySidecar, move_library, project_library
from casmi.isoformer.library_route_plan import stage_native_routes
from casmi.isoformer.tta import (
    E2EViewSpec,
    capture_stock_anchor,
    default_e2e_tta_views,
    default_ll_only_tta_views,
    encode_e2e_structure,
    evaluate_e2e_ll_only_view,
    evaluate_e2e_view,
    infer_per_scan_ce_em_e2e,
)
from casmi.omni import data as odata
from casmi.omni import evaluate as oeval

CKPT_DEFAULT = Path("runs/isoformer/e2e-v10-2-cascade-s3perm/ema_fixed.pt")
BASE_RAG = Path("data/tmp/iso_rag_20261125")
FP_BASE = Path("data/tmp/gemini_20261125/fp_sidecars")
NP500_ARCH = Path("data/tmp/verifier_20261122/np500")

PANEL_CONFIGS = {
    "h1-k128": {
        "kind": "bags",
        "bags_dir": BASE_RAG / "wide-donors/h1-k128-input",
        "table_dir": BASE_RAG / "wide-donors/h1-k128-input/read-table",
        "library_sidecar": BASE_RAG / "e2e-topology-lanes/h1-k128",
        "fp_sidecar": FP_BASE / "h1-k128",
        "stock_ref": Path("data/tmp/e2e_v10_2_20261127/eval/h1-k128.parquet"),
    },
    "np500-k128": {
        "kind": "bags",
        "bags_dir": BASE_RAG / "wide-donors/np500-k128-input",
        "table_dir": BASE_RAG / "wide-donors/np500-k128-input/read-table",
        "library_sidecar": BASE_RAG / "e2e-topology-lanes/np500-k128",
        "fp_sidecar": FP_BASE / "np500",
        "stock_ref": Path("data/tmp/e2e_v10_2_20261127/eval/np500-k128.parquet"),
    },
    "w1": {
        "kind": "bags",
        "bags_dir": BASE_RAG / "wide-donors/w1-input",
        "table_dir": Path("data/tmp/iso_unified_20261124/w1-packed"),
        "library_sidecar": BASE_RAG / "e2e-topology-w1-full/w1-r25",
        "fp_sidecar": FP_BASE / "w1",
        "stock_ref": Path("data/tmp/e2e_v10_2_20261127/eval/w1.parquet"),
    },
    "np500-table": {
        "kind": "table",
        "table_dir": NP500_ARCH / "table",
        "proposal": NP500_ARCH / "table/scores/kin2.parquet",
        "fp_sidecar": FP_BASE / "np500",
        "stock_ref": Path("data/tmp/e2e_v10_2_20261127/eval/np500-table-k64.parquet"),
    },
    "np500-table_perm": {
        "kind": "table",
        "table_dir": NP500_ARCH / "table_perm",
        "proposal": NP500_ARCH / "table_perm/scores/kin2.parquet",
        "fp_sidecar": FP_BASE / "np500",
        "stock_ref": Path("data/tmp/e2e_v10_2_20261127/eval/np500-table_perm-k64.parquet"),
    },
}


def _view_is_noop_for_batch(view: E2EViewSpec, has_nan_ce: bool, has_stepped_ce: bool) -> bool:
    """Return True if `view` is guaranteed bit-identical to `stock` on this batch."""
    if view.name == "stock":
        return False
    if view.delta_ppm == 0.0 and view.sigma_scale == 1.0 and view.grass_mode == "none" and not view.veto_dead_scans and not view.disable_rag:
        if view.ce_mode == "fill_nan" and not has_nan_ce:
            return True
        if view.ce_mode in ("step_low_pi", "step_high_pi", "step_nan", "step_idx") and not has_stepped_ce:
            return True
    if view.name == "grass_clip_01_step_low" and not has_stepped_ce:
        # Identical to grass_clip_01 when no stepped scan exists (handled via alias lookup!)
        return False
    return False


def _select_views(view_names: Sequence[str] | None, include_ce_em: bool) -> tuple[list[E2EViewSpec], bool]:
    all_views = {v.name: v for v in default_e2e_tta_views()}
    if not view_names:
        chosen = list(default_e2e_tta_views())
        return chosen, include_ce_em
    chosen = []
    want_em = False
    for name in view_names:
        if name == "ce_em_inferred":
            want_em = True
        elif name in all_views:
            chosen.append(all_views[name])
        else:
            raise ValueError(f"unknown view {name!r}; available: {sorted(all_views)} + ['ce_em_inferred']")
    if not any(v.name == "stock" for v in chosen):
        chosen.insert(0, all_views["stock"])
    return chosen, want_em or include_ce_em


@torch.no_grad()
def score_bags_tta(
    panel: str,
    model,
    mcfg,
    backbone,
    device: torch.device,
    out_dir: Path,
    view_specs: list[E2EViewSpec],
    *,
    ll_only_specs: Sequence[E2EViewSpec] = (),
    include_ce_em: bool = True,
    p_max_eval: int = 256,
    hits: int = 32,
    cands: int = 128,
    ctx_k: int = 32,
    max_units: int = 1,
    primary_only: bool = False,
    limit_batches: int = 0,
    shard_idx: int = 0,
    shard_total: int = 1,
) -> dict:
    """Run shared-structure multi-view E2E-TTA on one Stage-3 bag panel."""
    cfg = PANEL_CONFIGS[panel]
    bags_dir: Path = cfg["bags_dir"]
    tdir: Path = cfg["table_dir"]
    sidecar_path: Path = cfg["library_sidecar"]
    fp_dir: Path = cfg["fp_sidecar"]

    t0 = time.perf_counter()
    bags_df = pl.read_parquet(bags_dir / "bags.parquet")
    lists_df = pl.read_parquet(bags_dir / "lists_s3.parquet")
    if primary_only:
        labels_path = Path("data/tmp/iso_unified_20261124/eval") / panel / "bags.parquet"
        if labels_path.exists():
            prim_ids = pl.read_parquet(labels_path).filter(variant="primary").select("bag_id")
            bags_df = bags_df.join(prim_ids, on="bag_id", how="semi")
            lists_df = lists_df.join(prim_ids, on="bag_id", how="semi")
    lists_df = lists_df.with_row_index("_row_id")

    loaded = oeval.load_table(tdir)
    if isinstance(loaded, pl.DataFrame):
        raise ValueError(f"{tdir} has no scorable cells")
    _t, _cells_all, _q_tab, store, spectra, raw_peaks, _base = loaded
    sidecar = LibrarySidecar.open(
        sidecar_path,
        bags_dir,
        tdir / "spectra",
        tdir / "packed",
        donor_readout=mcfg.library_donor_readout,
        flash_analog=mcfg.library_flash_analog,
        topology=mcfg.library_topology,
    )
    ep = tdir / "edges.npz"
    ct = CostTables(store, spectra, ep if ep.exists() else None)
    fp_sc = FpSidecar(fp_dir)
    carrier = adduct_carrier_array(backbone) if mcfg.use_subformula_ann else None
    amp_dt = device_amp_dtype(device) if device.type == "cuda" else torch.float32

    sub_l = lists_df.filter(pl.col("ok"))
    if "formula" in sub_l.columns:
        f_vocab = sub_l.select("formula").unique().with_row_index("_fid")
        sub_l = sub_l.join(f_vocab, on="formula", how="left", maintain_order="left")
    else:
        sub_l = sub_l.with_columns(pl.lit(-1, dtype=pl.Int64).alias("_fid"))

    rk_col = "rank" if "rank" in sub_l.columns else "_row_id"
    sub_for_chunk = sub_l.select(
        pl.col("_row_id").alias("orig_idx"),
        pl.col("bag_id").alias("qid"),
        "row",
        "ok",
        pl.col(rk_col).cast(pl.Float64).alias("_rk"),
    )
    sel = _build_full_ctx_selection(sub_for_chunk, ctx_k=ctx_k, cands=cands).rename({"qid": "bag_id"})
    bag_n_chunks = sel.group_by("bag_id").agg(pl.col("unit_q").n_unique().alias("_nchk"))
    first_uq = sel.group_by("bag_id").agg(pl.col("unit_q").min().alias("_first_uq"))
    sel = (
        sel.join(first_uq, on="bag_id", how="left")
        .join(bag_n_chunks, on="bag_id", how="left")
        .with_columns(
            (pl.col("unit_q") == pl.col("_first_uq")).alias("_is_first_chunk"),
            (pl.col("_nchk") > 1).alias("_is_chunked"),
        )
        .with_row_index("sel_cell")
    )

    b_spec = bags_df.select("bag_id", "spectra").filter(pl.col("spectra").list.len() > 0)
    uq_stats = (
        sel.group_by("unit_q")
        .agg(
            pl.col("bag_id").first().alias("bag_id"),
            pl.len().alias("_nc"),
            pl.col("_is_first_chunk").first().alias("_fc"),
            pl.col("_is_chunked").first().alias("_chk"),
        )
        .join(b_spec.select("bag_id", pl.col("spectra").list.len().alias("_ns")), on="bag_id", how="inner")
        .sort(["_ns", "_nc", "unit_q"])
        .with_row_index("q_compact")
    )
    uq_bag_id = uq_stats["bag_id"].to_numpy()
    uq_is_first = uq_stats["_fc"].to_numpy()
    uq_is_chunked = uq_stats["_chk"].to_numpy()
    sel_q = sel.select("sel_cell", "bag_id", "row", "unit_q").join(
        uq_stats.select("unit_q", "q_compact"), on="unit_q", how="inner"
    )
    terms = sel_q.join(b_spec, on="bag_id", how="inner").explode("spectra", empty_as_null=False)
    cells = odata.QueryCells.of_terms(
        terms["sel_cell"].to_numpy(), terms["q_compact"].to_numpy(), terms["row"].to_numpy(), terms["spectra"].to_numpy()
    )
    row_meta = sel.select("sel_cell", "orig_idx").join(
        sub_l.select(pl.col("_row_id").alias("orig_idx"), pl.col("_fid").cast(pl.Int64)),
        on="orig_idx",
        how="left",
        maintain_order="left",
    )
    cell_fid = row_meta["_fid"].fill_null(-1).to_numpy().astype(np.int64)

    rs = odata.QueryReadSet(panel, store, spectra, cells, cands=cands)
    instance_edges = ct.instance_edges(rs.i_mol, rs.i_spec) if mcfg.library_route_events != "none" else None
    shapes, bucket = _pack_read_batches(
        rs, ct, cands=cands, max_units=max_units, eval_pairs=750_000 if cands > 64 else 1_100_000, n_buckets=3, edge_counts=instance_edges
    )
    colls = [odata.QueryReadCollator(store, spectra, sh, raw_peaks=raw_peaks) for sh in shapes]
    layouts = [sh.layout()[0] for sh in shapes]
    n_batches = len(rs.ends)

    # Sharding / profiling slice over batches
    if shard_total > 1:
        batch_indices = [bi for bi in range(n_batches) if (bi % shard_total) == shard_idx]
    else:
        batch_indices = list(range(n_batches))
    if limit_batches > 0:
        batch_indices = batch_indices[:limit_batches]

    all_view_names = (
        [v.name for v in view_specs]
        + (["ce_em_inferred"] if include_ce_em else [])
        + [v.name for v in ll_only_specs]
    )
    n_total = lists_df.height
    out_scores = {vn: np.full(n_total, np.nan, dtype=np.float32) for vn in all_view_names}
    out_ll = {vn: np.full(n_total, np.nan, dtype=np.float32) for vn in all_view_names}
    out_r = {vn: np.full(n_total, np.nan, dtype=np.float32) for vn in all_view_names}
    bag_zabs: dict[str, dict[int, float]] = {vn: {} for vn in all_view_names}

    def _collate(bi: int):
        bk = int(bucket[bi])
        collated = colls[bk](rs, bi, include_physical_slots=True, include_mols=True)
        buf_cpu = collated["buf"]
        pre = precompute_peak_bag_cpu(
            buf_cpu,
            shapes[bk],
            p_max=p_max_eval,
            s_max=mcfg.s_max,
            peak_dropout=0.0,
            compute_ann=mcfg.use_subformula_ann,
            adduct_carrier=carrier,
            layout=layouts[bk],
            fp_sidecar=fp_sc,
            mol_rows=collated.get("mols"),
        )
        evidence = project_library(sidecar, rs, bi, uq_bag_id, collated["slot_spec"], pre)
        if mcfg.library_route_events != "none" and evidence is not None:
            a, z = rs.instances(bi)
            counts = instance_edges[a:z] if instance_edges is not None else None
            pre = pre._replace(
                route_plan=stage_native_routes(views(buf_cpu, layouts[bk]), shapes[bk], pre, evidence, instance_edges=counts)
            )
        return bi, bk, buf_cpu, pre, evidence

    sel_orig = sel["orig_idx"].to_numpy()
    sel_pri = sel["is_primary"].to_numpy()
    starts_u = np.r_[0, rs.ends[:-1]]

    print(
        f"[E2E-TTA] {panel}: {len(batch_indices)}/{n_batches} batches, {len(all_view_names)} views "
        f"(shard {shard_idx+1}/{shard_total}, primary_only={primary_only})",
        flush=True,
    )

    struct_s = 0.0
    view_s_by_name: dict[str, float] = {vn: 0.0 for vn in all_view_names}
    view_runs_by_name: dict[str, int] = {vn: 0 for vn in all_view_names}
    warm_start = min(3, len(batch_indices))
    t_warm0 = None

    with ThreadPoolExecutor(max_workers=2) as pool_ex:
        futs = [pool_ex.submit(_collate, bi) for bi in batch_indices[: min(4, len(batch_indices))]]
        for step_i, bi_exp in enumerate(batch_indices):
            bi, bk, buf_cpu, pre_cpu, evidence = futs.pop(0).result()
            assert bi == bi_exp
            if step_i + 4 < len(batch_indices):
                futs.append(pool_ex.submit(_collate, batch_indices[step_i + 4]))
            if step_i == warm_start:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_warm0 = time.perf_counter()

            buf = buf_cpu.to(device, non_blocking=True)
            pre = transfer_precomputed(pre_cpu, device)
            evidence = move_library(evidence, device)
            sh = shapes[bk]
            v = views(buf, layouts[bk])
            cids, gpos = rs.cells_of(bi)
            B_q = sh.units * sh.members
            fid_grid = np.full((B_q * cands,), -1, dtype=np.int64)
            fid_grid[gpos] = cell_fid[cids]
            fid_t = torch.from_numpy(fid_grid.reshape(B_q, cands)).to(device, non_blocking=True)

            u_a, u_e = int(starts_u[bi]), int(rs.ends[bi])
            is_chunked = any(uq_is_chunked[u_a:u_e])

            with torch.autocast(device.type, dtype=amp_dt, enabled=device.type == "cuda"):
                if device.type == "cuda" and step_i >= warm_start:
                    torch.cuda.synchronize()
                ts0 = time.perf_counter()
                scache = encode_e2e_structure(backbone, model, v, sh, pre=pre, cand_formula_id=fid_t)
                if device.type == "cuda" and step_i >= warm_start:
                    torch.cuda.synchronize()
                if step_i >= warm_start:
                    struct_s += time.perf_counter() - ts0

                u_valid = scache.q_index["u_valid"]
                n_ce = torch.isfinite(scache.v_base["s_ce"]).sum(dim=1)
                has_nan_ce = bool(((n_ce == 0) & u_valid).any().item())
                has_stepped_ce = bool(((n_ce >= 2) & u_valid).any().item())

                ctx_override = None
                if is_chunked:
                    # Pin ctx_mask strictly to top-ctx_k anchors for chunked >128 bags
                    ctx_override = scache.cand_valid.clone()
                    for loc_u, u_idx in enumerate(range(u_a, u_e)):
                        if uq_is_chunked[u_idx]:
                            ctx_override[loc_u, :] = False
                            ctx_override[loc_u, : min(ctx_k, cands)] = scache.cand_valid[loc_u, : min(ctx_k, cands)]

                batch_results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]] = {}
                stock_anchor = None
                for vs in view_specs:
                    # Exact skip if guaranteed bit-identical to stock or already computed alias
                    if _view_is_noop_for_batch(vs, has_nan_ce, has_stepped_ce):
                        batch_results[vs.name] = batch_results["stock"]
                        continue
                    if vs.name == "grass_clip_01_step_low" and not has_stepped_ce and "grass_clip_01" in batch_results:
                        batch_results[vs.name] = batch_results["grass_clip_01"]
                        continue

                    tv0 = time.perf_counter()
                    want_bb = (vs.name == "stock") and bool(ll_only_specs)
                    res, bb_out = evaluate_e2e_view(
                        backbone,
                        model,
                        scache,
                        sh,
                        hits,
                        pre,
                        vs,
                        p_max=p_max_eval,
                        library_features=evidence,
                        route_plan=pre.route_plan,
                        ctx_mask_override=ctx_override,
                        return_backbone_ll=want_bb,
                    )
                    if want_bb and bb_out is not None:
                        stock_anchor = capture_stock_anchor(
                            model, scache, bb_out, res, sh, pre, p_max=p_max_eval, ctx_mask_override=ctx_override
                        )
                    s_f, l_f, r_f, _w_f, za_np = _transfer_scores(res, cands)
                    if step_i >= warm_start:
                        view_s_by_name[vs.name] += time.perf_counter() - tv0
                        view_runs_by_name[vs.name] += 1
                    batch_results[vs.name] = (s_f, l_f, r_f, za_np)

                if ll_only_specs and stock_anchor is not None:
                    _, _, r_stock_np, za_stock_np = batch_results["stock"]
                    for vs in ll_only_specs:
                        if _view_is_noop_for_batch(vs, has_nan_ce, has_stepped_ce):
                            batch_results[vs.name] = batch_results["stock"]
                            continue
                        tv0 = time.perf_counter()
                        sc_t, ll_t = evaluate_e2e_ll_only_view(backbone, scache, stock_anchor, sh, hits, vs)
                        s_f = sc_t.detach().float().reshape(-1).cpu().numpy()
                        l_f = ll_t.detach().float().reshape(-1).cpu().numpy()
                        if step_i >= warm_start:
                            view_s_by_name[vs.name] += time.perf_counter() - tv0
                            view_runs_by_name[vs.name] += 1
                        batch_results[vs.name] = (s_f, l_f, r_stock_np, za_stock_np)

                if include_ce_em:
                    if not has_nan_ce:
                        batch_results["ce_em_inferred"] = batch_results["stock"]
                    else:
                        tv0 = time.perf_counter()
                        inferred_ce, _ = infer_per_scan_ce_em_e2e(
                            backbone, scache, sh, hits, pre, ce_grid=(15.0, 30.0, 50.0), beta=6.0
                        )
                        res_em, _ = evaluate_e2e_view(
                            backbone,
                            model,
                            scache,
                            sh,
                            hits,
                            pre,
                            E2EViewSpec(name="ce_em_inferred"),
                            p_max=p_max_eval,
                            library_features=evidence,
                            route_plan=pre.route_plan,
                            ctx_mask_override=ctx_override,
                            inferred_ce=inferred_ce,
                        )
                        s_f, l_f, r_f, _w_f, za_np = _transfer_scores(res_em, cands)
                        if step_i >= warm_start:
                            view_s_by_name["ce_em_inferred"] += time.perf_counter() - tv0
                            view_runs_by_name["ce_em_inferred"] += 1
                        batch_results["ce_em_inferred"] = (s_f, l_f, r_f, za_np)

            pri_m = sel_pri[cids]
            oid = sel_orig[cids[pri_m]]
            gp = gpos[pri_m]
            for vn, (s_f, l_f, r_f, za_np) in batch_results.items():
                out_scores[vn][oid] = s_f[gp].astype(np.float32)
                out_ll[vn][oid] = l_f[gp].astype(np.float32)
                out_r[vn][oid] = r_f[gp].astype(np.float32)
                if za_np is not None:
                    for loc_u, u_idx in enumerate(range(u_a, u_e)):
                        if uq_is_first[u_idx]:
                            bag_zabs[vn][int(uq_bag_id[u_idx])] = float(za_np[loc_u])

            if (step_i + 1) % 100 == 0 or (step_i + 1) == len(batch_indices):
                release_random()
                print(f"  [{panel}] {step_i+1}/{len(batch_indices)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    wall_s = time.perf_counter() - t0
    warm_batches = max(1, len(batch_indices) - warm_start)
    warm_s = (time.perf_counter() - t_warm0) if t_warm0 is not None else wall_s
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0

    # Check exact stock parity vs archived stock parquet!
    parity = {}
    ref_path: Path = cfg["stock_ref"]
    if ref_path.exists():
        ref_df = pl.read_parquet(ref_path, columns=["bag_id", "qid", "ik14", "score"])
        cur_df = lists_df.select("bag_id", "qid", "ik14").with_columns(cur=pl.Series(out_scores["stock"]))
        joined = cur_df.filter(pl.col("cur").is_finite()).join(ref_df, on=["bag_id", "qid", "ik14"], how="inner")
        if joined.height > 0:
            diff = np.abs(joined["cur"].to_numpy() - joined["score"].to_numpy())
            parity = {
                "n_compared": joined.height,
                "median_abs_diff": float(np.median(diff)),
                "mean_abs_diff": float(np.mean(diff)),
                "max_abs_diff": float(np.max(diff)),
            }

    tag = panel if shard_total == 1 else f"{panel}_s{shard_idx}of{shard_total}"
    if limit_batches > 0:
        tag = f"{tag}_prof{limit_batches}"

    out_dir.mkdir(parents=True, exist_ok=True)
    cols = [lists_df["bag_id"], lists_df["qid"], lists_df["ik14"]]
    bag_arr = lists_df["bag_id"].to_numpy()
    for vn in all_view_names:
        cols.append(pl.Series(f"s_{vn}", out_scores[vn]))
        cols.append(pl.Series(f"ll_{vn}", out_ll[vn]))
        cols.append(pl.Series(f"r_{vn}", out_r[vn]))
        if bag_zabs[vn]:
            _, p_abs = bag_absent_probabilities(out_scores[vn].astype(np.float64), bag_arr, bag_zabs[vn])
            cols.append(pl.Series(f"pabs_{vn}", p_abs.astype(np.float32)))

    out_pq = out_dir / f"{tag}.parquet"
    pl.DataFrame(cols).write_parquet(out_pq)

    meta = {
        "panel": panel,
        "tag": tag,
        "n_batches_run": len(batch_indices),
        "n_batches_total": n_batches,
        "views": all_view_names,
        "wall_s": round(wall_s, 2),
        "warm_s": round(warm_s, 2),
        "ms_per_batch_warm": round(1000.0 * warm_s / warm_batches, 2),
        "ms_struct_warm": round(1000.0 * struct_s / warm_batches, 2),
        "ms_per_view_warm": {
            vn: round(1000.0 * view_s_by_name[vn] / max(1, view_runs_by_name[vn]), 2)
            for vn in all_view_names
            if view_runs_by_name[vn] > 0
        },
        "view_runs_warm": view_runs_by_name,
        "peak_vram_gib": round(peak_vram, 3),
        "stock_parity": parity,
        "output": str(out_pq),
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[E2E-TTA] {tag} done in {wall_s:.1f}s | struct={meta['ms_struct_warm']}ms/b | parity={parity}", flush=True)
    return meta


@torch.no_grad()
def score_table_tta(
    panel: str,
    model,
    mcfg,
    backbone,
    device: torch.device,
    out_dir: Path,
    view_specs: list[E2EViewSpec],
    *,
    ll_only_specs: Sequence[E2EViewSpec] = (),
    include_ce_em: bool = True,
    p_max_eval: int = 256,
    hits: int = 32,
    topk: int = 64,
    max_units: int = 1,
    limit_batches: int = 0,
) -> dict:
    """Run shared-structure multi-view E2E-TTA on `np500-table` / `np500-table_perm` (K64 SwapGuard)."""
    cfg = PANEL_CONFIGS[panel]
    tdir: Path = cfg["table_dir"]
    prop_path: Path = cfg["proposal"]
    fp_dir: Path = cfg["fp_sidecar"]

    t0 = time.perf_counter()
    loaded = oeval.load_table(tdir)
    if isinstance(loaded, pl.DataFrame):
        raise ValueError(f"{tdir} has no scorable cells")
    t, _cells_all, queries, store, spectra, raw_peaks, _base = loaded
    ep = tdir / "edges.npz"
    ct = CostTables(store, spectra, ep if ep.exists() else None)
    fp_sc = FpSidecar(fp_dir)
    carrier = adduct_carrier_array(backbone) if mcfg.use_subformula_ann else None
    amp_dt = device_amp_dtype(device) if device.type == "cuda" else torch.float32

    df = t.with_row_index("orig_idx")
    if "pool" in df.columns:
        df = df.filter(pl.col("pool") == "db")
    prop = pl.read_parquet(prop_path, columns=["qid", "ik14", "score"]).rename({"score": "prop_score"})
    df = df.join(prop, on=["qid", "ik14"], how="left", maintain_order="left").with_columns(
        pl.col("prop_score").fill_nan(-1e9).fill_null(-1e9)
    )
    df = df.with_columns(pl.col("prop_score").rank(method="ordinal", descending=True).over("qid").alias("_rk"))
    sel = (
        df.filter((pl.col("_rk") <= topk) & pl.col("ok"))
        .sort(["qid", "_rk", "ik14"])
        .with_columns(unit_q=pl.col("qid").cast(pl.Int64), is_primary=pl.lit(True))
    )
    sel, rs, shapes, bucket = _prepare_table_units(tdir, sel, queries, store, spectra, ct, topk, max_units)
    colls = [odata.QueryReadCollator(store, spectra, sh, raw_peaks=raw_peaks) for sh in shapes]
    layouts = [sh.layout()[0] for sh in shapes]
    n_batches = len(rs.ends)
    batch_indices = list(range(n_batches))
    if limit_batches > 0:
        batch_indices = batch_indices[:limit_batches]

    all_view_names = (
        [v.name for v in view_specs]
        + (["ce_em_inferred"] if include_ce_em else [])
        + [v.name for v in ll_only_specs]
    )
    n_sel = sel.height
    out_scores = {vn: np.full(n_sel, np.nan, dtype=np.float32) for vn in all_view_names}
    out_ll = {vn: np.full(n_sel, np.nan, dtype=np.float32) for vn in all_view_names}
    out_r = {vn: np.full(n_sel, np.nan, dtype=np.float32) for vn in all_view_names}

    def _collate(bi: int):
        bk = int(bucket[bi])
        collated = colls[bk](rs, bi, include_mols=True)
        buf_cpu = collated["buf"]
        pre = precompute_peak_bag_cpu(
            buf_cpu,
            shapes[bk],
            p_max=p_max_eval,
            s_max=mcfg.s_max,
            peak_dropout=0.0,
            compute_ann=mcfg.use_subformula_ann,
            adduct_carrier=carrier,
            layout=layouts[bk],
            fp_sidecar=fp_sc,
            mol_rows=collated.get("mols"),
        )
        return bi, bk, buf_cpu, pre

    print(f"[E2E-TTA] {panel}: {len(batch_indices)}/{n_batches} batches, {len(all_view_names)} views", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool_ex:
        futs = [pool_ex.submit(_collate, bi) for bi in batch_indices[: min(4, len(batch_indices))]]
        for step_i, bi_exp in enumerate(batch_indices):
            bi, bk, buf_cpu, pre_cpu = futs.pop(0).result()
            assert bi == bi_exp
            if step_i + 4 < len(batch_indices):
                futs.append(pool_ex.submit(_collate, batch_indices[step_i + 4]))
            buf = buf_cpu.to(device, non_blocking=True)
            pre = transfer_precomputed(pre_cpu, device)
            sh = shapes[bk]
            v = views(buf, layouts[bk])
            cids, gpos = rs.cells_of(bi)

            with torch.autocast(device.type, dtype=amp_dt, enabled=device.type == "cuda"):
                scache = encode_e2e_structure(backbone, model, v, sh, pre=pre)
                u_valid = scache.q_index["u_valid"]
                n_ce = torch.isfinite(scache.v_base["s_ce"]).sum(dim=1)
                has_nan_ce = bool(((n_ce == 0) & u_valid).any().item())
                has_stepped_ce = bool(((n_ce >= 2) & u_valid).any().item())

                batch_results = {}
                stock_anchor = None
                for vs in view_specs:
                    if _view_is_noop_for_batch(vs, has_nan_ce, has_stepped_ce):
                        batch_results[vs.name] = batch_results["stock"]
                        continue
                    if vs.name == "grass_clip_01_step_low" and not has_stepped_ce and "grass_clip_01" in batch_results:
                        batch_results[vs.name] = batch_results["grass_clip_01"]
                        continue
                    want_bb = (vs.name == "stock") and bool(ll_only_specs)
                    res, bb_out = evaluate_e2e_view(
                        backbone, model, scache, sh, hits, pre, vs, p_max=p_max_eval, return_backbone_ll=want_bb
                    )
                    if want_bb and bb_out is not None:
                        stock_anchor = capture_stock_anchor(model, scache, bb_out, res, sh, pre, p_max=p_max_eval)
                    s_f, l_f, r_f, _w_f, _ = _transfer_scores(res, topk)
                    batch_results[vs.name] = (s_f, l_f, r_f)

                if ll_only_specs and stock_anchor is not None:
                    _, _, r_stock_np = batch_results["stock"]
                    for vs in ll_only_specs:
                        if _view_is_noop_for_batch(vs, has_nan_ce, has_stepped_ce):
                            batch_results[vs.name] = batch_results["stock"]
                            continue
                        sc_t, ll_t = evaluate_e2e_ll_only_view(backbone, scache, stock_anchor, sh, hits, vs)
                        s_f = sc_t.detach().float().reshape(-1).cpu().numpy()
                        l_f = ll_t.detach().float().reshape(-1).cpu().numpy()
                        batch_results[vs.name] = (s_f, l_f, r_stock_np)

                if include_ce_em:
                    if not has_nan_ce:
                        batch_results["ce_em_inferred"] = batch_results["stock"]
                    else:
                        inferred_ce, _ = infer_per_scan_ce_em_e2e(
                            backbone, scache, sh, hits, pre, ce_grid=(15.0, 30.0, 50.0), beta=6.0
                        )
                        res_em, _ = evaluate_e2e_view(
                            backbone, model, scache, sh, hits, pre,
                            E2EViewSpec(name="ce_em_inferred"), p_max=p_max_eval, inferred_ce=inferred_ce,
                        )
                        s_f, l_f, r_f, _w_f, _ = _transfer_scores(res_em, topk)
                        batch_results["ce_em_inferred"] = (s_f, l_f, r_f)

            for vn, (s_f, l_f, r_f) in batch_results.items():
                out_scores[vn][cids] = s_f[gpos].astype(np.float32)
                out_ll[vn][cids] = l_f[gpos].astype(np.float32)
                out_r[vn][cids] = r_f[gpos].astype(np.float32)
            if (step_i + 1) % 100 == 0 or (step_i + 1) == len(batch_indices):
                release_random()
                print(f"  [{panel}] {step_i+1}/{len(batch_indices)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Merge back onto full db table with exact tail fallback convention matching `score_table`!
    scored_cols = [sel["orig_idx"]]
    for vn in all_view_names:
        scored_cols.extend([pl.Series(f"s_{vn}", out_scores[vn]), pl.Series(f"ll_{vn}", out_ll[vn]), pl.Series(f"r_{vn}", out_r[vn])])
    scored_df = pl.DataFrame(scored_cols).with_columns(pl.lit(True).alias("scored_by_iso"))

    base_all = df.select("orig_idx", "qid", "ik14", "ok", "prop_score").join(
        scored_df, on="orig_idx", how="left", maintain_order="left"
    )
    tail_max = (
        base_all.filter(pl.col("scored_by_iso").is_null() & pl.col("ok"))
        .group_by("qid")
        .agg(pl.col("prop_score").max().alias("_tmax"))
    )
    base_all = base_all.join(tail_max, on="qid", how="left")
    out_exprs = [pl.col("qid"), pl.col("ik14"), pl.col("scored_by_iso").fill_null(False).alias("scored_by_iso")]
    for vn in all_view_names:
        q_min = base_all.group_by("qid").agg(pl.col(f"s_{vn}").min().alias(f"_qmin_{vn}"))
        base_all = base_all.join(q_min, on="qid", how="left")
        out_exprs.append(
            pl.when(pl.col("scored_by_iso").fill_null(False))
            .then(pl.col(f"s_{vn}"))
            .when(pl.col("ok"))
            .then(pl.col(f"_qmin_{vn}").fill_null(0.0) - 10.0 + (pl.col("prop_score") - pl.col("_tmax").fill_null(0.0)))
            .otherwise(None)
            .cast(pl.Float32)
            .alias(f"s_{vn}")
        )
        out_exprs.append(pl.col(f"ll_{vn}").cast(pl.Float32))
        out_exprs.append(pl.col(f"r_{vn}").cast(pl.Float32))

    final_df = base_all.select(out_exprs)
    tag = panel if limit_batches == 0 else f"{panel}_prof{limit_batches}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = out_dir / f"{tag}.parquet"
    final_df.write_parquet(out_pq)

    parity = {}
    ref_path: Path = cfg["stock_ref"]
    if ref_path.exists():
        ref_df = pl.read_parquet(ref_path, columns=["qid", "ik14", "score"])
        joined = final_df.filter(pl.col("scored_by_iso")).select("qid", "ik14", cur=pl.col("s_stock")).join(
            ref_df, on=["qid", "ik14"], how="inner"
        )
        if joined.height > 0:
            diff = np.abs(joined["cur"].to_numpy() - joined["score"].to_numpy())
            parity = {
                "n_compared": joined.height,
                "median_abs_diff": float(np.median(diff)),
                "mean_abs_diff": float(np.mean(diff)),
                "max_abs_diff": float(np.max(diff)),
            }

    wall_s = time.perf_counter() - t0
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    meta = {
        "panel": panel,
        "tag": tag,
        "n_batches_run": len(batch_indices),
        "n_batches_total": n_batches,
        "views": all_view_names,
        "wall_s": round(wall_s, 2),
        "peak_vram_gib": round(peak_vram, 3),
        "stock_parity": parity,
        "output": str(out_pq),
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[E2E-TTA] {tag} done in {wall_s:.1f}s | parity={parity}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=CKPT_DEFAULT)
    ap.add_argument("--panels", nargs="+", default=["h1-k128"])
    ap.add_argument("--views", nargs="*", default=None)
    ap.add_argument("--include-ll-only", action="store_true")
    ap.add_argument("--no-ce-em", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("data/tmp/e2e_tta_20261129/e2e"))
    ap.add_argument("--p-max-eval", type=int, default=256)
    ap.add_argument("--primary-only", action="store_true")
    ap.add_argument("--limit-batches", type=int, default=0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--shard-total", type=int, default=1)
    args = ap.parse_args()

    torch._dynamo.config.recompile_limit = 64
    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        require_fp32_matmul(device)

    view_specs, include_ce_em = _select_views(args.views, not args.no_ce_em)
    ll_only_specs = list(default_ll_only_tta_views()) if args.include_ll_only else []
    model, mcfg, backbone, _ = _load_compiled_scoring_bundle(args.ckpt, device)

    results = []
    for panel in args.panels:
        if panel not in PANEL_CONFIGS:
            raise ValueError(f"unknown panel {panel!r}")
        if PANEL_CONFIGS[panel]["kind"] == "bags":
            res = score_bags_tta(
                panel,
                model,
                mcfg,
                backbone,
                device,
                args.out_dir,
                view_specs,
                ll_only_specs=ll_only_specs,
                include_ce_em=include_ce_em,
                p_max_eval=args.p_max_eval,
                primary_only=args.primary_only,
                limit_batches=args.limit_batches,
                shard_idx=args.shard_idx,
                shard_total=args.shard_total,
            )
        else:
            res = score_table_tta(
                panel,
                model,
                mcfg,
                backbone,
                device,
                args.out_dir,
                view_specs,
                ll_only_specs=ll_only_specs,
                include_ce_em=include_ce_em,
                p_max_eval=args.p_max_eval,
                limit_batches=args.limit_batches,
            )
        results.append(res)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(json.dumps({"results": results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
