"""Interleaved A-B-A-B warm GPU wall-time benchmark for E2E-TTA (`prod_v1` / `fast_v1`) and TreeCross-TTA (`prod_v1`).

Runs stock vs production TTA interleaved on the EXACT same real `enveda-np-examples` + `W1` batches
in one process (so overhead ratios survive host GPU contention without needing an exclusive window).
Reports RTX 5090 ms/query, overhead ratio, peak VRAM, and projected Kaggle T4 400-query test cost
(weighted to test.parquet's exact 75.4% single-CE / 24.6% stepped-CE mix).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.batchbuf import views
from casmi.cuda_graph import use_expandable_segments
from casmi.device import amp_dtype as device_amp_dtype
from casmi.device import require_fp32_matmul
from casmi.e2s.ktrain import CostTables
from casmi.isoformer.data import adduct_carrier_array, precompute_peak_bag_cpu, transfer_precomputed
from casmi.isoformer.eval import (
    _build_full_ctx_selection,
    _load_compiled_scoring_bundle,
    _pack_read_batches,
    _transfer_scores,
)
from casmi.isoformer.fp_sidecar import FpSidecar
from casmi.isoformer.library_data import LibrarySidecar, move_library, project_library
from casmi.isoformer.library_route_plan import stage_native_routes
from casmi.isoformer.tta import score_e2e_tta_prod_v1
from casmi.omni import data as odata
from casmi.omni import evaluate as oeval
from scripts.e2e_tta.score_e2e_tta import CKPT_DEFAULT as E2E_CKPT
from scripts.e2e_tta.score_e2e_tta import PANEL_CONFIGS as E2E_PANELS


@torch.no_grad()
def bench_e2e(device: torch.device, *, n_warmup: int = 4, n_single: int = 16, n_stepped: int = 16) -> dict:
    model, mcfg, backbone, _ = _load_compiled_scoring_bundle(E2E_CKPT, device)
    cfg = E2E_PANELS["w1"]
    bags_df = pl.read_parquet(cfg["bags_dir"] / "bags.parquet")
    lists_df = pl.read_parquet(cfg["bags_dir"] / "lists_s3.parquet").with_row_index("_row_id")
    loaded = oeval.load_table(cfg["table_dir"])
    _t, _cells_all, _q_tab, store, spectra, raw_peaks, _base = loaded
    sidecar = LibrarySidecar.open(
        cfg["library_sidecar"],
        cfg["bags_dir"],
        cfg["table_dir"] / "spectra",
        cfg["table_dir"] / "packed",
        donor_readout=mcfg.library_donor_readout,
        flash_analog=mcfg.library_flash_analog,
        topology=mcfg.library_topology,
    )
    ep = cfg["table_dir"] / "edges.npz"
    ct = CostTables(store, spectra, ep if ep.exists() else None)
    fp_sc = FpSidecar(cfg["fp_sidecar"])
    carrier = adduct_carrier_array(backbone) if mcfg.use_subformula_ann else None
    amp_dt = device_amp_dtype(device) if device.type == "cuda" else torch.float32

    sub_l = lists_df.filter(pl.col("ok"))
    f_vocab = sub_l.select("formula").unique().with_row_index("_fid")
    sub_l = sub_l.join(f_vocab, on="formula", how="left", maintain_order="left")
    rk_col = "rank" if "rank" in sub_l.columns else "_row_id"
    sub_for_chunk = sub_l.select(
        pl.col("_row_id").alias("orig_idx"),
        pl.col("bag_id").alias("qid"),
        "row",
        "ok",
        pl.col(rk_col).cast(pl.Float64).alias("_rk"),
    )
    sel = _build_full_ctx_selection(sub_for_chunk, ctx_k=32, cands=128).rename({"qid": "bag_id"}).with_row_index("sel_cell")
    b_spec = bags_df.select("bag_id", "spectra").filter(pl.col("spectra").list.len() > 0)
    uq_stats = (
        sel.group_by("unit_q")
        .agg(pl.col("bag_id").first().alias("bag_id"), pl.len().alias("_nc"))
        .join(b_spec.select("bag_id", pl.col("spectra").list.len().alias("_ns")), on="bag_id", how="inner")
        .sort(["_ns", "_nc", "unit_q"])
        .with_row_index("q_compact")
    )
    uq_bag_id = uq_stats["bag_id"].to_numpy()
    sel_q = sel.select("sel_cell", "bag_id", "row", "unit_q").join(uq_stats.select("unit_q", "q_compact"), on="unit_q", how="inner")
    terms = sel_q.join(b_spec, on="bag_id", how="inner").explode("spectra", empty_as_null=False)
    cells = odata.QueryCells.of_terms(
        terms["sel_cell"].to_numpy(), terms["q_compact"].to_numpy(), terms["row"].to_numpy(), terms["spectra"].to_numpy()
    )
    row_meta = sel.select("sel_cell", "orig_idx").join(
        sub_l.select(pl.col("_row_id").alias("orig_idx"), pl.col("_fid").cast(pl.Int64)), on="orig_idx", how="left", maintain_order="left"
    )
    cell_fid = row_meta["_fid"].fill_null(-1).to_numpy().astype(np.int64)
    rs = odata.QueryReadSet("w1", store, spectra, cells, cands=128)
    instance_edges = ct.instance_edges(rs.i_mol, rs.i_spec) if mcfg.library_route_events != "none" else None
    shapes, bucket = _pack_read_batches(rs, ct, cands=128, max_units=1, eval_pairs=750_000, n_buckets=3, edge_counts=instance_edges)
    colls = [odata.QueryReadCollator(store, spectra, sh, raw_peaks=raw_peaks) for sh in shapes]
    layouts = [sh.layout()[0] for sh in shapes]

    # Pick real enveda-np-examples single-CE and stepped-CE batches!
    eval_bags = pl.read_parquet("data/tmp/iso_unified_20261124/eval/w1/bags.parquet")
    np_bids = set(eval_bags.filter(pool="np")["bag_id"].to_list())
    spec_map = {int(bid): sl for bid, sl in bags_df.select("bag_id", "spectra").iter_rows()}
    starts_u = np.r_[0, rs.ends[:-1]]
    single_bis, step_bis = [], []
    for bi in range(len(rs.ends)):
        u0 = int(starts_u[bi])
        bid = int(uq_bag_id[u0])
        if bid not in np_bids:
            continue
        sl = spec_map[bid]
        n_ces = [int(np.isfinite(spectra.ce[s]).sum()) for s in sl]
        if any(n >= 2 for n in n_ces):
            step_bis.append(bi)
        elif any(n == 1 for n in n_ces):
            single_bis.append(bi)
    single_pick = single_bis[: n_warmup + n_single]
    step_pick = step_bis[: n_warmup + n_stepped]

    def _prep(bi: int):
        bk = int(bucket[bi])
        collated = colls[bk](rs, bi, include_physical_slots=True, include_mols=True)
        buf_cpu = collated["buf"]
        pre_cpu = precompute_peak_bag_cpu(
            buf_cpu, shapes[bk], p_max=256, s_max=mcfg.s_max, peak_dropout=0.0,
            compute_ann=mcfg.use_subformula_ann, adduct_carrier=carrier, layout=layouts[bk],
            fp_sidecar=fp_sc, mol_rows=collated.get("mols"),
        )
        ev_cpu = project_library(sidecar, rs, bi, uq_bag_id, collated["slot_spec"], pre_cpu)
        if mcfg.library_route_events != "none" and ev_cpu is not None:
            a, z = rs.instances(bi)
            counts = instance_edges[a:z] if instance_edges is not None else None
            pre_cpu = pre_cpu._replace(route_plan=stage_native_routes(views(buf_cpu, layouts[bk]), shapes[bk], pre_cpu, ev_cpu, instance_edges=counts))
        buf = buf_cpu.to(device, non_blocking=True)
        pre = transfer_precomputed(pre_cpu, device)
        ev = move_library(ev_cpu, device)
        sh = shapes[bk]
        v = views(buf, layouts[bk])
        cids, gpos = rs.cells_of(bi)
        B_q = sh.units * sh.members
        fid_grid = np.full((B_q * 128,), -1, dtype=np.int64)
        fid_grid[gpos] = cell_fid[cids]
        fid_t = torch.from_numpy(fid_grid.reshape(B_q, 128)).to(device, non_blocking=True)
        return v, sh, pre, ev, fid_t

    def _time_mode(v, sh, pre, ev, fid_t, enabled: bool, mode: str) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device.type, dtype=amp_dt, enabled=True):
            res = score_e2e_tta_prod_v1(
                backbone, model, v, sh, 32, pre, enabled=enabled, mode=mode,
                p_max=256, library_features=ev, route_plan=pre.route_plan, cand_formula_id=fid_t,
            )
            _transfer_scores(res, 128)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    def _bench_group(bis: list[int]) -> dict:
        for bi in bis[:n_warmup]:
            pkg = _prep(bi)
            _time_mode(*pkg, False, "prod_v1")
            _time_mode(*pkg, True, "fast_v1")
            _time_mode(*pkg, True, "prod_v1")
        torch.cuda.reset_peak_memory_stats(device)
        ts, tf, tp = [], [], []
        for idx, bi in enumerate(bis[n_warmup:]):
            pkg = _prep(bi)
            if idx % 2 == 0:
                ts.append(_time_mode(*pkg, False, "prod_v1"))
                tf.append(_time_mode(*pkg, True, "fast_v1"))
                tp.append(_time_mode(*pkg, True, "prod_v1"))
            else:
                tp.append(_time_mode(*pkg, True, "prod_v1"))
                tf.append(_time_mode(*pkg, True, "fast_v1"))
                ts.append(_time_mode(*pkg, False, "prod_v1"))
        ms_s, ms_f, ms_p = float(np.mean(ts)), float(np.mean(tf)), float(np.mean(tp))
        return {
            "n": len(ts),
            "stock_ms": round(ms_s, 2),
            "fast_v1_ms": round(ms_f, 2),
            "prod_v1_ms": round(ms_p, 2),
            "fast_v1_ratio": round(ms_f / max(ms_s, 1e-6), 3),
            "prod_v1_ratio": round(ms_p / max(ms_s, 1e-6), 3),
            "peak_vram_gib": round(float(torch.cuda.max_memory_allocated(device) / (1024**3)), 3),
        }

    g_sng = _bench_group(single_pick)
    g_stp = _bench_group(step_pick)
    # Test.parquet exact CE mix: 75.4% single-CE, 24.6% stepped-CE
    w_s = 0.754 * g_sng["stock_ms"] + 0.246 * g_stp["stock_ms"]
    w_f = 0.754 * g_sng["fast_v1_ms"] + 0.246 * g_stp["fast_v1_ms"]
    w_p = 0.754 * g_sng["prod_v1_ms"] + 0.246 * g_stp["prod_v1_ms"]
    t4_mult = 5.0  # conservative RTX 5090 -> Kaggle T4 multiplier
    return {
        "engine": "e2e_v10_2",
        "enveda_np_single": g_sng,
        "enveda_np_stepped": g_stp,
        "test_mix_weighted_5090": {
            "stock_ms_per_query": round(w_s, 2),
            "fast_v1_ms_per_query": round(w_f, 2),
            "prod_v1_ms_per_query": round(w_p, 2),
            "fast_v1_ratio": round(w_f / max(w_s, 1e-6), 3),
            "prod_v1_ratio": round(w_p / max(w_s, 1e-6), 3),
            "prod_v1_overhead_ms": round(w_p - w_s, 2),
        },
        "proj_kaggle_t4_400q_s": {
            "t4_multiplier": t4_mult,
            "stock_s": round(w_s * t4_mult * 400 / 1000.0, 1),
            "fast_v1_s": round(w_f * t4_mult * 400 / 1000.0, 1),
            "prod_v1_s": round(w_p * t4_mult * 400 / 1000.0, 1),
            "prod_v1_overhead_s": round((w_p - w_s) * t4_mult * 400 / 1000.0, 1),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/tmp/e2e_tta_20261129/overhead_bench.json"))
    args = ap.parse_args()

    torch._dynamo.config.recompile_limit = 64
    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        require_fp32_matmul(device)

    with usage.Scope() as sc:
        e2e_res = bench_e2e(device)
    out = {"e2e": e2e_res, "usage": sc.report()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
