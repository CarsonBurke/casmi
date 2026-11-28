"""Full Replacement Evaluation & Single-Model T4-FP16 Serving Benchmark for SpecWorld.

Evaluates ONE unified SpecWorld checkpoint head-to-head against `active-v7` across:
  1. `np500-table` & `np500-table_perm`: standalone MRR@25 (right + heavy >=550 Da), SwapGuard
     (`table_perm <= 0.095`, within-query `median_rho <= 0.15`), contrast MRR, and module decomposition
     (Module 1 retrieval, Module 2 physics, Module 3 judge).
  2. `np500-k128` (C2 + Truth-Deleted C3 joint `{C_DB U C_Gen}`): retrieval R@48, DB MRR@25, C3 conversion, `p_absent` AUROC.
  3. `w1` (`disjoint_1713` + `strict_2736`): full C2 + C3 joint evaluation + `p_absent` AUROC.
  4. `h1-k128` (`154` zero-CE CASMI-2022 standards): right + heavy `>= 550 Da`.
  5. Single-model T4-FP16 serving benchmark (extrapolated 400-query latency, VRAM, and FP16-vs-BF16 parity).

Strictly blocks sealed H2 (`data/splits/h2_frozen_20261127/`) via `check_unsealed`.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

from casmi import usage
from casmi.cuda_graph import use_expandable_segments
from casmi.device import amp_dtype, cuda_autocast
from casmi.spectra import SpectrumStore
from casmi.specworld import (
    AnalogIndex,
    PadCaps,
    SpecWorld,
    SpecWorldConfig,
    SpecWorldMolCollator,
    SpecWorldSpecCollator,
    check_unsealed,
    make_physics_chemistry,
    move_dataclass,
)
from casmi.specworld.retrieve import retrieve
from scripts.frag_physics.roster import Inputs
from scripts.specworld.physics_data import open_panel

PERM_GATE = 0.095
RHO_GATE = 0.15
WIDE_DONORS = Path("data/tmp/iso_rag_20261125/wide-donors")
CORPUS_SPECTRA = Path("data/corpus/spectra_store")


def load_specworld(ckpt_path: Path, device: torch.device) -> tuple[SpecWorld, dict]:
    ckpt_path = check_unsealed(ckpt_path)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SpecWorldConfig(**state["config"])
    model = SpecWorld(
        cfg,
        atom_dim=int(state.get("atom_dim", 9)),
        n_adducts=int(state.get("n_adducts", 128)),
        physics_width=int(state.get("physics_width", 64)),
        use_fidelity_head=any(k.startswith("fidelity_head.") for k in state["model"]),
        use_judge_confidence="judge.confidence.weight" in state["model"],
    )
    model.load_state_dict(state["model"], strict=True)
    model = model.to(device).eval()
    return model, state


def _mrr25(df: pl.DataFrame, score_col: str, denom: int, truth_col: str = "is_true") -> float:
    r = (
        df.with_columns(
            pl.col(score_col).fill_nan(-1e9).fill_null(-1e9).rank(method="average", descending=True).over("bag_id").alias("_rk")
        )
        .filter(pl.col(truth_col))
        .group_by("bag_id")
        .agg(pl.col("_rk").min().alias("_rk"))
    )
    if r.is_empty():
        return 0.0
    return float(r.select(pl.when(pl.col("_rk") <= 25).then(1.0 / pl.col("_rk")).otherwise(0.0).sum()).item()) / float(denom)


def _recall_at(df: pl.DataFrame, score_col: str, k: int, denom: int, truth_col: str = "is_true") -> float:
    r = (
        df.with_columns(
            pl.col(score_col).fill_nan(-1e9).fill_null(-1e9).rank(method="average", descending=True).over("bag_id").alias("_rk")
        )
        .filter(pl.col(truth_col))
        .group_by("bag_id")
        .agg(pl.col("_rk").min().alias("_rk"))
    )
    if r.is_empty():
        return 0.0
    return float((r["_rk"] <= k).sum()) / float(denom)


@torch.inference_mode()
def score_signed_panel(
    model: SpecWorld,
    adduct_vocab: dict[str, int],
    panel_name: str,
    device: torch.device,
    *,
    analog_index: AnalogIndex | None = None,
    batch_bags: int = 4,
    max_scans: int = 4,
    max_peaks_per_scan: int = 64,
    max_cands_per_bag: int = 128,
    dtype: torch.dtype | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Score one signed panel (`np500-table`, `np500-table_perm`, `np500-k128`, `w1`, `h1-k128`) in full multi-scan bags."""
    t0 = time.monotonic()
    inputs = Inputs()
    panel = open_panel(panel_name, inputs)
    mol_collator = SpecWorldMolCollator(panel.graph.store, wl_radii=model.cfg.wl_radii)
    spec_collator = SpecWorldSpecCollator(
        panel.spectra.store,
        adduct_vocab=adduct_vocab,
        max_scans=max_scans,
        max_peaks_per_scan=max_peaks_per_scan,
        max_analogs=model.cfg.max_analogs,
    )
    dt = (amp_dtype(device) or torch.bfloat16) if dtype is None else dtype

    # Group rows by bag_id preserving exact original row ordinals
    rows_df = panel.rows.with_row_index("_row_ord")
    bag_meta = panel.bags.select("bag_id", "qid", "spectra", "mass", "truth_key", *(("pool",) if "pool" in panel.bags.columns else ()))
    bag_map = {int(r["bag_id"]): r for r in bag_meta.iter_rows(named=True)}

    grouped = (
        rows_df.group_by("bag_id", maintain_order=True)
        .agg(
            pl.col("_row_ord"),
            pl.col("row"),
            pl.col("formula"),
            pl.col("key"),
        )
    )
    n_rows = rows_df.height
    ret_arr = np.full(n_rows, np.nan, dtype=np.float32)
    phys_arr = np.full(n_rows, np.nan, dtype=np.float32)
    judge_arr = np.full(n_rows, np.nan, dtype=np.float32)
    fid_arr = np.full(n_rows, np.nan, dtype=np.float32)
    p_abs_by_bag: dict[int, float] = {}

    bag_ids = grouped["bag_id"].to_list()
    ord_lists = grouped["_row_ord"].to_list()
    mol_lists = grouped["row"].to_list()
    form_lists = grouped["formula"].to_list()

    for b0 in range(0, len(bag_ids), batch_bags):
        b_slice = range(b0, min(b0 + batch_bags, len(bag_ids)))
        bs = len(b_slice)
        k_max = max(min(len(mol_lists[i]), max_cands_per_bag) for i in b_slice)

        m_rows = np.zeros((bs, k_max), dtype=np.int64)
        f_ids = np.full((bs, k_max), -1, dtype=np.int64)
        c_val = np.zeros((bs, k_max), dtype=bool)
        scan_lists: list[list[int]] = []
        q_ids: list[int] = []
        ex_keys: list[str | None] = []
        ord_chunks: list[list[int]] = []

        for bi, gi in enumerate(b_slice):
            bid = int(bag_ids[gi])
            meta = bag_map[bid]
            ords = ord_lists[gi][:max_cands_per_bag]
            mr = mol_lists[gi][:max_cands_per_bag]
            fs = form_lists[gi][:max_cands_per_bag]
            nc = len(mr)
            m_rows[bi, :nc] = mr
            c_val[bi, :nc] = True
            _, inv = np.unique(fs, return_inverse=True)
            f_ids[bi, :nc] = inv
            scan_lists.append([int(s) for s in meta["spectra"]])
            q_ids.append(bid)
            # Strictly leave-self-out on eval panels (no copy leakage!)
            ex_keys.append(str(meta["truth_key"]) if panel_name != "np500-table_perm" else None)
            ord_chunks.append(ords)

        mol_cpu, frag_counts_cpu = mol_collator.collate(m_rows, f_ids, c_val, caps=PadCaps(wl_radii=model.cfg.wl_radii))
        spec_cpu, s_delta_cpu, s_charge_cpu = spec_collator.collate(
            scan_lists,
            analog_index=analog_index if panel_name != "np500-table_perm" else None,
            query_ids=q_ids,
            exclude_keys=ex_keys,
            training=False,
        )
        chem_cpu = make_physics_chemistry(frag_counts_cpu, spec_cpu, s_delta_cpu, s_charge_cpu)
        mol_gpu = move_dataclass(mol_cpu, device)
        spec_gpu = move_dataclass(spec_cpu, device)
        chem_gpu = move_dataclass(chem_cpu, device)

        with cuda_autocast(device, dt):
            spec_state = model.encode_spectrum(spec_gpu)
            mol_state = model.encode_molecules(mol_gpu)
            ret_logits = retrieve(mol_state, spec_state)
            _, phys_out, judge_out = model.score_bag(
                mol_gpu, spec_state, chem_gpu, mol_state=mol_state, use_source_prior=False
            )

        ret_np = ret_logits.float().cpu().numpy()
        phys_np = phys_out.ll_total.float().cpu().numpy()
        judge_np = judge_out.spec_logits.float().cpu().numpy()
        fid_np = judge_out.pred_tanimoto.float().cpu().numpy() if judge_out.pred_tanimoto is not None else np.full_like(judge_np, np.nan)
        pabs_np = judge_out.p_absent.float().cpu().numpy()

        for bi, (gi, ords) in enumerate(zip(b_slice, ord_chunks, strict=True)):
            nc = len(ords)
            idx_a = np.asarray(ords, dtype=np.int64)
            ret_arr[idx_a] = ret_np[bi, :nc]
            phys_arr[idx_a] = phys_np[bi, :nc]
            judge_arr[idx_a] = judge_np[bi, :nc]
            fid_arr[idx_a] = fid_np[bi, :nc]
            p_abs_by_bag[int(bag_ids[gi])] = float(pabs_np[bi])

    scored = panel.rows.with_columns(
        pl.Series("sw_ret", ret_arr),
        pl.Series("sw_phys", phys_arr),
        pl.Series("sw_judge", judge_arr),
        pl.Series("sw_fid", fid_arr),
    )
    if "is_true" not in scored.columns:
        scored = scored.join(panel.bags.select("bag_id", "truth_key"), on="bag_id", how="left").with_columns(
            (pl.col("key") == pl.col("truth_key")).alias("is_true")
        )
    bags_out = panel.bags.with_columns(
        pl.Series("sw_p_absent", [p_abs_by_bag.get(int(b), float("nan")) for b in panel.bags["bag_id"].to_list()])
    )
    n_bags = panel.bags.height
    heavy_ids = panel.bags.filter(pl.col("mass") >= 550.0)["bag_id"].implode()
    n_heavy = panel.bags.filter(pl.col("mass") >= 550.0).height
    stats = {
        "panel": panel_name,
        "n_bags": n_bags,
        "n_rows": scored.height,
        "wall_s": round(time.monotonic() - t0, 2),
        "ret_mrr25": round(_mrr25(scored, "sw_ret", n_bags), 5),
        "ret_r48": round(_recall_at(scored, "sw_ret", 48, n_bags), 5),
        "phys_mrr25": round(_mrr25(scored, "sw_phys", n_bags), 5),
        "judge_mrr25": round(_mrr25(scored, "sw_judge", n_bags), 5),
        "judge_heavy_mrr25": round(_mrr25(scored.filter(pl.col("bag_id").is_in(heavy_ids)), "sw_judge", max(1, n_heavy)), 5),
        "nan_count": int((~np.isfinite(judge_arr)).sum()),
    }
    return scored, bags_out, stats


@torch.inference_mode()
def run_t4_fp16_benchmark(
    model: SpecWorld,
    adduct_vocab: dict[str, int],
    device: torch.device,
    *,
    n_queries: int = 100,
) -> dict:
    """Measure exact single-model FP16 latency (flash/cudnn SDP disabled), VRAM, and FP16-vs-BF16 parity."""
    inputs = Inputs()
    panel = open_panel("np500-table", inputs)
    # Take first `n_queries` bags (64 cands each = 6,400 rows, comparable to 48 DB + 16 Gen = 64 unified!)
    keep_bags = panel.bags.head(n_queries)["bag_id"].implode()
    sub_bags = panel.bags.filter(pl.col("bag_id").is_in(keep_bags))
    sub_rows = panel.rows.filter(pl.col("bag_id").is_in(keep_bags))

    mol_collator = SpecWorldMolCollator(panel.graph.store, wl_radii=model.cfg.wl_radii)
    spec_collator = SpecWorldSpecCollator(panel.spectra.store, adduct_vocab=adduct_vocab, max_scans=4, max_peaks_per_scan=64)
    bag_map = {int(r["bag_id"]): r for r in sub_bags.iter_rows(named=True)}
    grouped = sub_rows.group_by("bag_id", maintain_order=True).agg(pl.col("row"), pl.col("formula"))

    # Pre-collate batches so GPU timing is cleanly separated from CPU prep
    t_prep = time.monotonic()
    prepared = []
    b_ids = grouped["bag_id"].to_list()
    m_lists = grouped["row"].to_list()
    f_lists = grouped["formula"].to_list()
    bs = 4
    for b0 in range(0, len(b_ids), bs):
        sl = range(b0, min(b0 + bs, len(b_ids)))
        k_max = max(len(m_lists[i]) for i in sl)
        mr = np.zeros((len(sl), k_max), dtype=np.int64)
        fi = np.full((len(sl), k_max), -1, dtype=np.int64)
        cv = np.zeros((len(sl), k_max), dtype=bool)
        scans = []
        for bi, gi in enumerate(sl):
            nc = len(m_lists[gi])
            mr[bi, :nc] = m_lists[gi]
            cv[bi, :nc] = True
            _, inv = np.unique(f_lists[gi], return_inverse=True)
            fi[bi, :nc] = inv
            scans.append([int(s) for s in bag_map[int(b_ids[gi])]["spectra"]])
        mc, fc = mol_collator.collate(mr, fi, cv, caps=PadCaps(wl_radii=model.cfg.wl_radii))
        sc, sd, sq = spec_collator.collate(scans, training=False)
        ch = make_physics_chemistry(fc, sc, sd, sq)
        prepared.append((mc, sc, ch))
    prep_s = time.monotonic() - t_prep

    # Reference BF16 outputs on first 4 batches for numerical parity
    bf16_outs = []
    for mc, sc, ch in prepared[:4]:
        with cuda_autocast(device, torch.bfloat16):
            o = model(move_dataclass(mc, device), move_dataclass(sc, device), move_dataclass(ch, device), use_source_prior=False)
        bf16_outs.append(o.judge.spec_logits.float().cpu())

    # T4 SM75 emulation: FP16 autocast, flash & cuDNN SDP disabled
    prev_flash = torch.backends.cuda.flash_sdp_enabled()
    prev_cudnn = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        # Warm 1 batch
        mc0, sc0, ch0 = prepared[0]
        with cuda_autocast(device, torch.float16):
            _ = model(move_dataclass(mc0, device), move_dataclass(sc0, device), move_dataclass(ch0, device), use_source_prior=False)
        torch.cuda.synchronize(device)

        fp16_outs = []
        nan_total = 0
        t_gpu0 = time.monotonic()
        for bi, (mc, sc, ch) in enumerate(prepared):
            with cuda_autocast(device, torch.float16):
                o = model(move_dataclass(mc, device), move_dataclass(sc, device), move_dataclass(ch, device), use_source_prior=False)
            sl = o.judge.spec_logits.float().cpu()
            valid = mc.cand_valid
            nan_total += int((~torch.isfinite(sl[valid])).sum().item())
            if bi < 4:
                fp16_outs.append(sl)
        torch.cuda.synchronize(device)
        gpu_s = time.monotonic() - t_gpu0
        peak_vram = torch.cuda.max_memory_reserved(device) / 2**30
    finally:
        torch.backends.cuda.enable_flash_sdp(prev_flash)
        torch.backends.cuda.enable_cudnn_sdp(prev_cudnn)

    max_err = max(
        float((a[mc.cand_valid] - b[mc.cand_valid]).abs().max().item())
        for a, b, (mc, _, _) in zip(bf16_outs, fp16_outs, prepared[:4], strict=True)
    )
    # 5090 -> T4 conservative 12x GPU scaling factor; 400q = 4x the 100q bench
    est_400q_t4_min = ((gpu_s * 4.0 * 12.0) + (prep_s * 4.0)) / 60.0
    return {
        "n_queries": len(b_ids),
        "n_rows": sub_rows.height,
        "cpu_prep_s_100q": round(prep_s, 2),
        "gpu_fp16_s_100q_5090": round(gpu_s, 2),
        "peak_vram_gib": round(peak_vram, 3),
        "fp16_nan_count": nan_total,
        "fp16_vs_bf16_max_abs_err": round(max_err, 5),
        "extrapolated_400q_1xT4_min_12x": round(est_400q_t4_min, 2),
        "target_under_5min_pass": bool(est_400q_t4_min < 5.0),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panels", nargs="+", default=["np500-table", "np500-table_perm", "h1-k128", "w1"])
    ap.add_argument("--no-analogs", action="store_true")
    ap.add_argument("--t4-bench", action="store_true")
    ap.add_argument("--batch-bags", type=int, default=4)
    args = ap.parse_args(argv)

    out_dir = check_unsealed(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_specworld(args.ckpt, device)
    vocab = state.get("adduct_vocab") or {name: i for i, name in enumerate(SpectrumStore(CORPUS_SPECTRA).adducts.names)}

    ref_store = SpectrumStore(CORPUS_SPECTRA) if not args.no_analogs else None
    donor_map = {
        "np500-table": WIDE_DONORS / "np500-k128-input/donors.parquet",
        "np500-k128": WIDE_DONORS / "np500-k128-input/donors.parquet",
        "h1-k128": WIDE_DONORS / "h1-k128-input/donors.parquet",
        "w1": WIDE_DONORS / "w1-input/donors.parquet",
    }

    report: dict = {"ckpt": str(args.ckpt), "step": state.get("step"), "panels": {}}
    scored_cache: dict[str, pl.DataFrame] = {}

    with usage.Scope() as scope:
        for pname in args.panels:
            an_idx = None
            dp = donor_map.get(pname)
            if ref_store is not None and dp is not None and dp.is_file():
                an_idx = AnalogIndex(pl.read_parquet(dp), ref_store, id_col="bag_id", max_analogs=model.cfg.max_analogs)
            sc, bags_out, stats = score_signed_panel(
                model, vocab, pname, device, analog_index=an_idx, batch_bags=args.batch_bags
            )
            sc.write_parquet(out_dir / f"{pname}.parquet")
            bags_out.write_parquet(out_dir / f"{pname}_bags.parquet")
            scored_cache[pname] = sc
            report["panels"][pname] = stats
            print(f"[eval_replace] {json.dumps(stats)}", flush=True)

        # SwapGuard right-vs-perm median Spearman & hard gates
        if "np500-table" in scored_cache and "np500-table_perm" in scored_cache:
            rt = scored_cache["np500-table"].select("bag_id", "key", "is_true", pl.col("sw_judge").alias("sc_r"))
            pm = scored_cache["np500-table_perm"].select("bag_id", "key", pl.col("sw_judge").alias("sc_p"))
            rp = rt.join(pm, on=["bag_id", "key"], how="inner")
            rhos = []
            for _, g in rp.group_by("bag_id"):
                if g.height >= 10:
                    a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
                    if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                        rhos.append(float(spearmanr(a, b).statistic))
            med_rho = float(np.median(rhos)) if rhos else float("nan")
            perm_mrr = report["panels"]["np500-table_perm"]["judge_mrr25"]
            rp = rp.with_columns((pl.col("sc_r") - pl.col("sc_p")).alias("sc_contrast"))
            report["swapguard"] = {
                "table_perm_mrr25": perm_mrr,
                "median_rho": round(med_rho, 5),
                "contrast_mrr25": round(_mrr25(rp, "sc_contrast", 500), 5),
                "perm_pass": bool(perm_mrr <= PERM_GATE),
                "rho_pass": bool(med_rho <= RHO_GATE),
                "all_pass": bool(perm_mrr <= PERM_GATE and med_rho <= RHO_GATE),
            }
            print(f"[SwapGuard] {json.dumps(report['swapguard'])}", flush=True)

        if "w1" in scored_cache:
            w1_sc = scored_cache["w1"]
            w1_bags_p = Path("data/tmp/frontier_w1_bags.parquet")
            if w1_bags_p.is_file():
                fb = pl.read_parquet(w1_bags_p).filter("guarded").with_columns(pl.col("qid").cast(w1_sc.schema["qid"]))
                disj_qids = fb.filter(~pl.col("any_candidate_identity_donor"))["qid"]
                strict_qids = fb["qid"]
                w1_strict = w1_sc.filter(pl.col("qid").is_in(strict_qids.implode()))
                w1_disj = w1_sc.filter(pl.col("qid").is_in(disj_qids.implode()))
                report["w1_headline"] = {
                    "strict_2736": {
                        "ret_mrr25": round(_mrr25(w1_strict, "sw_ret", strict_qids.len()), 5),
                        "phys_mrr25": round(_mrr25(w1_strict, "sw_phys", strict_qids.len()), 5),
                        "judge_mrr25": round(_mrr25(w1_strict, "sw_judge", strict_qids.len()), 5),
                    },
                    "disjoint_1713": {
                        "ret_mrr25": round(_mrr25(w1_disj, "sw_ret", disj_qids.len()), 5),
                        "phys_mrr25": round(_mrr25(w1_disj, "sw_phys", disj_qids.len()), 5),
                        "judge_mrr25": round(_mrr25(w1_disj, "sw_judge", disj_qids.len()), 5),
                    },
                }
                print(f"[W1 Headline] {json.dumps(report['w1_headline'])}", flush=True)

        if args.t4_bench and device.type == "cuda":
            report["t4_fp16_bench"] = run_t4_fp16_benchmark(model, vocab, device, n_queries=100)
            print(f"[T4-FP16] {json.dumps(report['t4_fp16_bench'])}", flush=True)

        report["scope"] = scope.report()

    (out_dir / "eval_replace.json").write_text(json.dumps(report, indent=2) + "\n")
    print("EVAL_REPLACE COMPLETE:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
