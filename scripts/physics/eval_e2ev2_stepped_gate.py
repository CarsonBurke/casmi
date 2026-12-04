"""Gate verification for E2E-v2-10xData-ZeroCE stepped-CE `{E_0, E_1, E_2}` multi-energy readout:
  1. Official 500q NP500-K64 SwapGuard (`67` stepped right queries + `71` stepped perm queries spliced
     into the exact 500q `sg_table_e2e_v2_ortho_scores` / `sg_table_perm_e2e_v2_ortho_scores` tables,
     plus exact parity verification between our `fast_v1` and archived `phys_e2e_tta`!).
  2. Out-of-EnvNP generalization on `W1 pub` stepped (`191` stepped NP queries, K=128).

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO pc_sids, strict V4 zero-exposure.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi.batchbuf import views as bb_views  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.device import amp_dtype as device_amp_dtype  # noqa: E402
from casmi.device import require_fp32_matmul  # noqa: E402
from casmi.e2s.ktrain import CostTables  # noqa: E402
from casmi.isoformer.data import (  # noqa: E402
    adduct_carrier_array,
    denoise_packed_spectra_with_raw_peaks,
    precompute_peak_bag_cpu,
    transfer_precomputed,
)
from casmi.isoformer.eval import (  # noqa: E402
    _build_full_ctx_selection,
    _load_compiled_scoring_bundle,
    _pack_read_batches,
)
from casmi.isoformer.fp_sidecar import FpSidecar  # noqa: E402
from casmi.isoformer.tta import (  # noqa: E402
    E2EViewSpec,
    capture_stock_anchor,
    encode_e2e_structure,
    evaluate_e2e_ll_only_view,
    evaluate_e2e_view,
)
from casmi.omni import data as odata  # noqa: E402
from casmi.omni import evaluate as oeval  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    SWAPGUARD_PERM_CAP,
    SWAPGUARD_RHO_CAP,
    load_swapguard_tables,
    load_w1_held_panel,
)
from scripts.physics.eval_stepped_ce_neural import _paired_boot, _per_query_rr  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
OUT_DIR = check_unsealed(DATA / "tmp/top8_tautomer_stepped_ce_20261203")
E2E_V2_CKPT = check_unsealed(MAIN_ROOT / "runs/isoformer/e2e_v2_10x_zeroce/best.pt")
E2E_BB_CKPT = check_unsealed(MAIN_ROOT / "runs/omni/omni-np/v5-cascade/ema_5176.pt")


@torch.no_grad()
def _score_e2ev2_subset(
    name: str,
    model,
    mcfg,
    backbone,
    tdir: Path,
    fp_dir: Path,
    q_sub: pl.DataFrame,
    cand_df: pl.DataFrame,
    device: torch.device,
    *,
    cands: int,
) -> pl.DataFrame:
    """Run shared-structure E2E-v2 stepped-CE views on a subset of stepped queries."""
    t0 = time.monotonic()
    amp_dt = device_amp_dtype(device) if device.type == "cuda" else torch.float32
    import os
    prev_cwd = os.getcwd()
    try:
        os.chdir(MAIN_ROOT)
        loaded = oeval.load_table(tdir)
    finally:
        os.chdir(prev_cwd)
    assert not isinstance(loaded, pl.DataFrame)
    _t, _cells_all, _q_tab, store, spectra, raw_peaks, _base = loaded
    denoise_mode = str(getattr(mcfg, "denoise_mode", "raw") or "raw")
    if denoise_mode != "raw":
        spectra, _orig_loc, raw_peaks, _dn = denoise_packed_spectra_with_raw_peaks(spectra, raw_peaks, denoise_mode)

    ep = tdir / "edges.npz"
    ct = CostTables(store, spectra, ep if ep.exists() else None)
    fp_sc = FpSidecar(fp_dir)
    carrier = adduct_carrier_array(backbone) if mcfg.use_subformula_ann else None

    sub_l = cand_df.with_row_index("_row_id")
    if "formula" in sub_l.columns:
        f_vocab = sub_l.select("formula").unique().with_row_index("_fid")
        sub_l = sub_l.join(f_vocab, on="formula", how="left", maintain_order="left")
    else:
        sub_l = sub_l.with_columns(pl.lit(-1, dtype=pl.Int64).alias("_fid"))

    ctx_k = int(mcfg.ctx_k)
    sub_for_chunk = sub_l.select(
        pl.col("_row_id").alias("orig_idx"),
        pl.col("qid"),
        "row",
        pl.lit(True).alias("ok"),
        pl.col("_row_id").cast(pl.Float64).alias("_rk"),
    )
    sel = _build_full_ctx_selection(sub_for_chunk, ctx_k=ctx_k, cands=cands).with_row_index("sel_cell")
    b_spec = q_sub.select("qid", "spectra").filter(pl.col("spectra").list.len() > 0)
    uq_stats = (
        sel.group_by("unit_q")
        .agg(pl.col("qid").first().alias("qid"), pl.len().alias("_nc"))
        .join(b_spec.select("qid", pl.col("spectra").list.len().alias("_ns")), on="qid", how="inner")
        .sort(["_ns", "_nc", "unit_q"])
        .with_row_index("q_compact")
    )
    sel_q = sel.select("sel_cell", "qid", "row", "unit_q").join(
        uq_stats.select("unit_q", "q_compact"), on="unit_q", how="inner"
    )
    terms = sel_q.join(b_spec, on="qid", how="inner").explode("spectra", empty_as_null=False)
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

    rs = odata.QueryReadSet(name, store, spectra, cells, cands=cands)
    shapes, bucket = _pack_read_batches(
        rs, ct, cands=cands, max_units=1, eval_pairs=750_000 if cands > 64 else 1_100_000, n_buckets=3
    )
    colls = [odata.QueryReadCollator(store, spectra, sh, raw_peaks=raw_peaks) for sh in shapes]
    layouts = [sh.layout()[0] for sh in shapes]

    view_specs = [
        E2EViewSpec(name="stock"),
        E2EViewSpec(name="step_e0", ce_mode="step_idx", ce_value=0.0),
        E2EViewSpec(name="step_e1", ce_mode="step_idx", ce_value=1.0),
        E2EViewSpec(name="step_e2", ce_mode="step_idx", ce_value=2.0),
        E2EViewSpec(name="step_nan", ce_mode="step_nan"),
        E2EViewSpec(name="step_low_pi", ce_mode="step_low_pi"),
    ]
    ll_spec = E2EViewSpec(name="llonly_sig3_ppmm2", delta_ppm=-2.0, sigma_scale=3.0)
    all_names = [v.name for v in view_specs] + [ll_spec.name]

    n_total = sub_l.height
    out_scores = {vn: np.full(n_total, np.nan, dtype=np.float32) for vn in all_names}
    sel_orig = sel["orig_idx"].to_numpy()
    sel_pri = sel["is_primary"].to_numpy()
    hits = 32
    p_max_eval = 256

    for bi in range(len(rs.ends)):
        bk = int(bucket[bi])
        collated = colls[bk](rs, bi, include_physical_slots=True, include_mols=True)
        buf_cpu = collated["buf"]
        pre_cpu = precompute_peak_bag_cpu(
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
        buf = buf_cpu.to(device, non_blocking=True)
        pre = transfer_precomputed(pre_cpu, device)
        sh = shapes[bk]
        v = bb_views(buf, layouts[bk])
        cids, gpos = rs.cells_of(bi)
        B_q = sh.units * sh.members
        fid_grid = np.full((B_q * cands,), -1, dtype=np.int64)
        fid_grid[gpos] = cell_fid[cids]
        fid_t = torch.from_numpy(fid_grid.reshape(B_q, cands)).to(device, non_blocking=True)

        with torch.autocast(device.type, dtype=amp_dt, enabled=device.type == "cuda"):
            scache = encode_e2e_structure(backbone, model, v, sh, pre=pre, cand_formula_id=fid_t)
            res_stock, bb_stock = evaluate_e2e_view(
                backbone, model, scache, sh, hits, pre, view_specs[0],
                p_max=p_max_eval, library_features=None, route_plan=None, return_backbone_ll=True,
            )
            assert bb_stock is not None
            anchor = capture_stock_anchor(model, scache, bb_stock, res_stock, sh, pre, p_max=p_max_eval)
            del bb_stock
            views_out = {"stock": res_stock}
            for vs in view_specs[1:]:
                res_v, _ = evaluate_e2e_view(
                    backbone, model, scache, sh, hits, pre, vs,
                    p_max=p_max_eval, library_features=None, route_plan=None, return_backbone_ll=False,
                )
                views_out[vs.name] = res_v
            ll_sc, _ = evaluate_e2e_ll_only_view(backbone, scache, anchor, sh, hits, ll_spec)

        pri_mask = sel_pri[cids]
        cids_p = cids[pri_mask]
        gpos_p = gpos[pri_mask]
        orig_p = sel_orig[cids_p]
        for vn, res_v in views_out.items():
            out_scores[vn][orig_p] = res_v.score.float().reshape(-1).cpu().numpy()[gpos_p]
        out_scores[ll_spec.name][orig_p] = ll_sc.float().reshape(-1).cpu().numpy()[gpos_p]

    cols = {c: sub_l[c] for c in ("qid", "ik14", "row", "is_true") if c in sub_l.columns}
    for vn, arr in out_scores.items():
        cols[f"s_{vn}"] = pl.Series(f"s_{vn}", arr, dtype=pl.Float64)
    df = pl.DataFrame(cols).with_columns(
        ((pl.col("s_step_e0") + pl.col("s_step_e1") + pl.col("s_step_e2")) / 3.0).alias("s_mean_e012"),
        ((pl.col("s_stock") + pl.col("s_step_e0") + pl.col("s_step_e1") + pl.col("s_step_e2")) / 4.0).alias("s_mean_nat_e012"),
        (0.40 * pl.col("s_llonly_sig3_ppmm2") + 0.30 * pl.col("s_step_low_pi") + 0.30 * pl.col("s_step_nan")).alias("s_fast_v1"),
        (0.40 * pl.col("s_llonly_sig3_ppmm2") + 0.60 * ((pl.col("s_step_e0") + pl.col("s_step_e1") + pl.col("s_step_e2")) / 3.0)).alias("s_fast_e012"),
    )
    print(f"[E2E-v2 {name}] Scored {df.height} rows ({df['qid'].n_unique()} q) in {time.monotonic()-t0:.1f}s", flush=True)
    return df


def _eval_sg_full(sg_r: pl.DataFrame, sc_r: np.ndarray, sg_p: pl.DataFrame, sc_p: np.ndarray) -> dict:
    def _mrr(df: pl.DataFrame, sc: np.ndarray) -> float:
        sub = df.select("qid", "ik14", "is_true").with_columns(pl.Series("__sc", sc).fill_nan(None))
        ranked = (
            sub.sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
            .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("rk"))
            .filter("is_true")
            .group_by("qid")
            .agg(pl.col("rk").min().alias("rk"))
        )
        return float((1.0 / ranked["rk"].to_numpy()).sum() / max(1, int(df["qid"].n_unique())))

    r_mrr = _mrr(sg_r, sc_r)
    p_mrr = _mrr(sg_p, sc_p)
    j = (
        sg_r.select("qid", "ik14")
        .with_columns(pl.Series("sr", sc_r))
        .join(sg_p.select("qid", "ik14").with_columns(pl.Series("sp", sc_p)), on=["qid", "ik14"], how="inner")
    )
    rhos = []
    for _, grp in j.group_by("qid"):
        a, b = grp["sr"].to_numpy(), grp["sp"].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        if int(ok.sum()) >= 3 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
            r = spearmanr(a[ok], b[ok]).statistic
            if np.isfinite(r):
                rhos.append(float(r))
    med_rho = float(np.median(rhos)) if rhos else float("nan")
    return {
        "right_mrr": round(r_mrr, 5),
        "perm_mrr": round(p_mrr, 5),
        "median_rho": round(med_rho, 5),
        "gate_pass": bool(p_mrr <= SWAPGUARD_PERM_CAP and med_rho <= SWAPGUARD_RHO_CAP),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    out_dir = check_unsealed(args.out_dir)

    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    require_fp32_matmul(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.monotonic()
    with Scope() as scope:
        model, mcfg, backbone, _ = _load_compiled_scoring_bundle(
            E2E_V2_CKPT, device, backbone_ckpt=E2E_BB_CKPT
        )

        # 1. NP500 SwapGuard right (67 stepped q) + perm (71 stepped q)
        st_np = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
        sg_r_base, sg_p_base, _ = load_swapguard_tables(DATA)
        arch_r = pl.read_parquet(check_unsealed(DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"))
        arch_p = pl.read_parquet(check_unsealed(DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"))
        sg_r_base = sg_r_base.select("qid", "ik14", "is_true").join(arch_r, on=["qid", "ik14"], how="left")
        sg_p_base = sg_p_base.select("qid", "ik14", "is_true").join(arch_p, on=["qid", "ik14"], how="left")

        np_fp = check_unsealed(DATA / "tmp/gemini_20261125/fp_sidecars/np500")
        sg_dfs: dict[str, pl.DataFrame] = {}
        for split, tname, base_df in [
            ("right", "table", sg_r_base),
            ("perm", "table_perm", sg_p_base),
        ]:
            tdir = check_unsealed(DATA / f"tmp/verifier_20261122/np500/{tname}")
            qdf = pl.read_parquet(tdir / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
            step_q = [
                int(q)
                for q, sps in qdf.select("qid", "spectra").iter_rows()
                if any(int(np.sum(np.isfinite(st_np.ce[int(s)]) & (st_np.ce[int(s)] > 0))) >= 2 for s in sps)
            ]
            tab = pl.read_parquet(tdir / "table.parquet", columns=["qid", "ik14", "formula", "row", "ok"]).with_columns(
                pl.col("qid").cast(pl.Int64), pl.col("row").cast(pl.Int64)
            ).filter(pl.col("ok")).unique(["qid", "ik14"], keep="first")
            cand = base_df.filter(pl.col("qid").is_in(step_q)).join(
                tab.select("qid", "ik14", "formula", "row"), on=["qid", "ik14"], how="inner"
            )
            sg_dfs[split] = _score_e2ev2_subset(
                f"sg_{split}", model, mcfg, backbone, tdir, np_fp,
                qdf.filter(pl.col("qid").is_in(step_q)), cand, device, cands=64,
            )
            sg_dfs[split].write_parquet(out_dir / f"part2_e2ev2_sg_{split}_stepped.parquet")

        # 2. W1 pub stepped (191q, K=128)
        st_w1 = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
        pub_qids = set(w1.owners.filter(pl.col("pool") == "pub")["qid"].to_list())
        w1_tdir = check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed")
        w1_fp = check_unsealed(DATA / "tmp/gemini_20261125/fp_sidecars/w1")
        q_w1 = pl.read_parquet(w1_tdir / "queries.parquet", columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        q_pub = q_w1.filter(pl.col("qid").is_in(list(pub_qids)))
        pub_step_q = [
            int(q)
            for q, sps in q_pub.select("qid", "spectra").iter_rows()
            if any(int(np.sum(np.isfinite(st_w1.ce[int(s)]) & (st_w1.ce[int(s)] > 0))) >= 2 for s in sps)
        ]
        tab_pub = (
            pl.read_parquet(w1_tdir / "table.parquet", columns=["qid", "ik14", "formula", "row", "is_true", "ok"])
            .with_columns(pl.col("qid").cast(pl.Int64), pl.col("row").cast(pl.Int64))
            .filter(pl.col("qid").is_in(pub_step_q) & pl.col("ok"))
        )
        pub_df = _score_e2ev2_subset(
            "w1_pub_step", model, mcfg, backbone, w1_tdir, w1_fp,
            q_pub.filter(pl.col("qid").is_in(pub_step_q)), tab_pub, device, cands=128,
        )
        pub_df.write_parquet(out_dir / "part2_e2ev2_w1_pub_stepped.parquet")

        del model, backbone
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Analyze SwapGuard parity & full 500q gate + NP500 stepped subset + W1 pub stepped
        j_par = sg_r_base.join(sg_dfs["right"].select("qid", "ik14", "s_fast_v1", "s_stock"), on=["qid", "ik14"], how="inner")
        par_fast = float(np.nanmedian(np.abs(j_par["phys_e2e_tta"].to_numpy() - j_par["s_fast_v1"].to_numpy())))
        par_stock = float(np.nanmedian(np.abs(j_par["phys_e2e_tta"].to_numpy() - j_par["s_stock"].to_numpy())))

        variants = ("s_stock", "s_fast_v1", "s_step_e1", "s_mean_e012", "s_mean_nat_e012", "s_fast_e012", "s_step_nan")
        sg_report: dict = {"archived_fast_v1": _eval_sg_full(sg_r_base, sg_r_base["phys_e2e_tta"].to_numpy(), sg_p_base, sg_p_base["phys_e2e_tta"].to_numpy()), "parity_med_abs": {"vs_fast_v1": round(par_fast, 5), "vs_stock": round(par_stock, 5)}, "spliced_500q": {}, "stepped_67q_right": {}}

        for vn in variants:
            jr = sg_r_base.join(sg_dfs["right"].select("qid", "ik14", pl.col(vn).alias("__v")), on=["qid", "ik14"], how="left", maintain_order="left")
            jp = sg_p_base.join(sg_dfs["perm"].select("qid", "ik14", pl.col(vn).alias("__v")), on=["qid", "ik14"], how="left", maintain_order="left")
            sc_r = np.where(np.isfinite(jr["__v"].fill_null(np.nan).to_numpy()), jr["__v"].fill_null(np.nan).to_numpy(), jr["phys_e2e_tta"].to_numpy())
            sc_p = np.where(np.isfinite(jp["__v"].fill_null(np.nan).to_numpy()), jp["__v"].fill_null(np.nan).to_numpy(), jp["phys_e2e_tta"].to_numpy())
            sg_report["spliced_500q"][vn] = _eval_sg_full(sg_r_base, sc_r, sg_p_base, sc_p)

        q67 = sorted(sg_dfs["right"]["qid"].unique().to_list())
        rr_sg0 = _per_query_rr(sg_dfs["right"], "s_stock", q67, max_rank=25)
        sg_report["stepped_67q_right"]["s_stock"] = {"mrr25": round(float(rr_sg0.mean()), 5)}
        for vn in variants:
            if vn == "s_stock":
                continue
            sg_report["stepped_67q_right"][vn] = _paired_boot(_per_query_rr(sg_dfs["right"], vn, q67, max_rank=25), rr_sg0)

        q191 = sorted(pub_df["qid"].unique().to_list())
        rr_p0 = _per_query_rr(pub_df, "s_stock", q191, max_rank=25)
        pub_report = {"n_q": len(q191), "s_stock": {"mrr25": round(float(rr_p0.mean()), 5)}}
        for vn in variants:
            if vn == "s_stock":
                continue
            pub_report[vn] = _paired_boot(_per_query_rr(pub_df, vn, q191, max_rank=25), rr_p0)

    peak_vram = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    rep = {
        "wall_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": peak_vram,
        "usage": scope.report(),
        "swapguard": sg_report,
        "w1_pub_stepped": pub_report,
    }
    (out_dir / "part2_e2ev2_gate_report.json").write_text(json.dumps(rep, indent=2) + "\n")

    print(f"\n=== E2E-v2 STEPPED-CE GATE REPORT (wall={rep['wall_s']}s, peak_vram={peak_vram} GiB) ===", flush=True)
    print(f"Parity med_abs vs archived phys_e2e_tta: {sg_report['parity_med_abs']}", flush=True)
    print(f"Archived 500q SG: {sg_report['archived_fast_v1']}", flush=True)
    print("\n--- Spliced 500q SwapGuard ---")
    for vn, d in sg_report["spliced_500q"].items():
        print(f"  {vn:18s}: right={d['right_mrr']:.5f} perm={d['perm_mrr']:.5f} rho={d['median_rho']:.5f} PASS={d['gate_pass']}", flush=True)
    print(f"\n--- NP500 stepped 67q right (stock={sg_report['stepped_67q_right']['s_stock']['mrr25']:.5f}) ---")
    for vn in variants[1:]:
        b = sg_report["stepped_67q_right"][vn]
        st = "*" if b["sig"] else " "
        print(f"  {vn:18s}: {b['mrr_a']:.5f} ({b['delta']:+.5f}{st} {b['ci95']} W/L={b['wins']}/{b['losses']})", flush=True)
    print(f"\n--- W1 pub stepped {pub_report['n_q']}q (stock={pub_report['s_stock']['mrr25']:.5f}) ---")
    for vn in variants[1:]:
        b = pub_report[vn]
        st = "*" if b["sig"] else " "
        print(f"  {vn:18s}: {b['mrr_a']:.5f} ({b['delta']:+.5f}{st} {b['ci95']} W/L={b['wins']}/{b['losses']})", flush=True)


if __name__ == "__main__":
    main()
