"""Leak-safe evaluation & reporting for IsoFormer on `np500` (+ `table_perm`) and `data/e2s/omni/w1`.

Commands:
    python -m casmi.isoformer.eval score-table --ckpt runs/isoformer/stage1-1a/ema_best.pt \
        --table data/tmp/verifier_20261122/np500/table --out data/tmp/gemini_20261124/stage1/1a_np500.parquet \
        --pool db --mode full
    python -m casmi.isoformer.eval score-table --ckpt runs/isoformer/stage1-1b/ema_best.pt \
        --table data/tmp/verifier_20261122/np500/table --out data/tmp/gemini_20261124/stage1/1b_np500_k64.parquet \
        --pool db --mode topk --proposal data/tmp/verifier_20261122/np500/table/scores/kin2.parquet --topk 64
    python -m casmi.isoformer.eval report-np500 --scores 1a_np500.parquet --perm 1a_np500_perm.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.batchbuf import views
from casmi.device import require_fp32_matmul
from casmi.e2s.kpack import canonical
from casmi.e2s.ktrain import CostTables
from casmi.isoformer.backbone import extract_backbone, load_frozen_omni
from casmi.isoformer.data import KMINE2, ROOT, build_peak_bag
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.metric import grouped_rr
from casmi.omni import data as odata
from casmi.omni import evaluate as oeval
from casmi.omni.contracts import OmniShape

NP500 = ROOT / "data/tmp/verifier_20261122/np500"
W1 = ROOT / "data/e2s/omni/w1"


def load_isoformer(ckpt_path: Path, device: torch.device) -> tuple[IsoFormer, IsoFormerConfig, Path]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = IsoFormerConfig(**ck["model_config"])
    model = IsoFormer(mcfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    bb_path = Path(ck["backbone_ckpt"])
    if not bb_path.is_absolute():
        bb_path = ROOT / bb_path
    return model, mcfg, bb_path


def _pack_read_batches(
    rs: odata.QueryReadSet,
    ct: CostTables,
    cands: int,
    *,
    max_units: int = 2,
    eval_pairs: int = 1_500_000,
) -> OmniShape:
    """Pack `QueryReadSet` units into batches of at most `max_units` and return a tight `OmniShape`."""
    pairs_per_inst = ct.frags[rs.i_mol].astype(np.int64)
    unit_pairs = np.add.reduceat(pairs_per_inst, rs.item_off[:-1]) if len(rs) else np.zeros(0, np.int64)

    ends = []
    cur_u = 0
    cur_p = 0
    for u_idx in range(len(rs)):
        p_u = int(unit_pairs[u_idx])
        if cur_u > 0 and (cur_u >= max_units or cur_p + p_u > eval_pairs):
            ends.append(u_idx)
            cur_u = 0
            cur_p = 0
        cur_u += 1
        cur_p += p_u
    if len(rs):
        ends.append(len(rs))
    rs.ends = np.asarray(ends, np.int64)

    row_len, chunk_len = 256, 256
    max_mols = max_atoms = max_bonds = max_codes = max_frags = max_forms = 0
    max_uspec = max_upeaks = max_inst = max_item_rows = max_pairs = max_peaks = max_edges = 0
    max_rows = max_chunks = max_queries = 0

    for b in range(len(ends)):
        a, e = rs.batch(b)
        ia, ie = rs.instances(b)
        im, isp = rs.i_mol[ia:ie], rs.i_spec[ia:ie]
        um = np.unique(im)
        # Distinct (query, spec) slots
        qs = rs.u_query[a:e]
        uq = np.unique(qs)
        max_queries = max(max_queries, len(uq))
        # Count distinct (unit_query, spec) pairs
        k_u = np.diff(rs.item_off[a : e + 1])
        u_q_inst = np.repeat(qs, k_u)
        pair_qs = (u_q_inst.astype(np.int64) << 32) | isp.astype(np.int64)
        _, first_qs = np.unique(pair_qs, return_index=True)
        slot_sp = isp[first_qs]
        max_uspec = max(max_uspec, len(slot_sp))
        max_upeaks = max(max_upeaks, int(ct.peaks[slot_sp].sum()))
        max_mols = max(max_mols, len(um))
        na = ct.atoms[um]
        nf = ct.frags[um]
        max_atoms = max(max_atoms, int(na.sum()))
        max_bonds = max(max_bonds, int(ct.bonds[um].sum()))
        max_codes = max(max_codes, int((na * na).sum()))
        max_frags = max(max_frags, int(nf.sum()))
        max_forms = max(max_forms, int(ct.formulas[um].sum()))
        max_inst = max(max_inst, len(im))
        max_item_rows = max(max_item_rows, int(ct.formulas[im].sum()))
        max_pairs = max(max_pairs, int(ct.frags[im].sum()))
        max_peaks = max(max_peaks, int(ct.peaks[isp].sum()))
        max_edges = max(max_edges, int(ct.inst(im, isp).sum()))
        max_rows = max(max_rows, int(np.ceil((na.sum() + len(um)) / (row_len * 0.70))) + 6)
        max_chunks = max(max_chunks, int(np.ceil(nf.sum() / chunk_len)) + len(um))

    caps = {
        "mols": max(max_mols, 1),
        "atoms": max(max_atoms, 1),
        "bonds": max(max_bonds, 1),
        "codes": max(max_codes, 1),
        "frags": max(max_frags, 1),
        "formulas": max(max_forms, 1),
        "uspectra": max(max_uspec, 1),
        "upeaks": max(max_upeaks, 1),
        "spectra": max(max_inst + 1, 2),
        "item_rows": max(max_item_rows + 1, 2),
        "pairs": max(max_pairs, 1),
        "peaks": max(max_peaks, 1),
        "edges": max(max_edges, 1),
    }
    shape = OmniShape.from_caps(caps, row_len, chunk_len, units=max_units, cands=cands, members=1)
    rows = max(shape.rows, max_rows)
    chunks = max(shape.chunks, max_chunks)
    shape = OmniShape(
        **{
            **shape.__dict__,
            "rows": rows,
            "atoms": rows * row_len,
            "codes": rows * row_len * row_len,
            "chunks": chunks,
            "frags": chunks * chunk_len,
            "queries": max(max_queries, 1),
            "raw_peaks": True,
            "drop": False,
            "weighted": False,
        }
    )
    return canonical(shape)


@torch.no_grad()
def score_table(
    ckpt_path: Path,
    table_dir: Path,
    out_path: Path,
    *,
    pool: str = "",
    mode: str = "full",
    proposal_path: Path | None = None,
    topk: int = 64,
    extra_random: int = 0,
    max_units: int = 2,
    hits: int = 32,
    seed: int = 0,
) -> None:
    """Score a packed omni table (`np500/table`, `np500/table_perm`, or `data/e2s/omni/w1`)."""
    require_fp32_matmul()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    loaded = oeval.load_table(table_dir)
    if isinstance(loaded, pl.DataFrame):
        raise ValueError(f"{table_dir} has no scorable cells")
    t, _cells_all, queries, store, spectra, raw_peaks, _base = loaded
    edges_path = table_dir / "edges.npz"
    if not edges_path.exists():
        raise FileNotFoundError(f"Missing {edges_path}")
    ct = CostTables(store, spectra, edges_path)

    # Filter table rows according to pool & mode
    df = t.with_row_index("orig_idx")
    if pool and "pool" in df.columns:
        df = df.filter(pl.col("pool") == pool)

    prop_scores: np.ndarray | None = None
    if mode in ("topk", "topk-plus-random"):
        if proposal_path is None:
            raise ValueError(f"--proposal is required for mode={mode}")
        prop = pl.read_parquet(proposal_path, columns=["qid", "ik14", "score"]).rename({"score": "prop_score"})
        df = df.join(prop, on=["qid", "ik14"], how="left", maintain_order="left")
        df = df.with_columns(pl.col("prop_score").fill_null(-1e9))
        # Select top-k per (qid, formula) group (for np500 each qid has 1 formula; for W1 each qid can have multiple)
        group_cols = ["qid", "formula"] if "formula" in df.columns else ["qid"]
        df = df.with_columns(
            pl.col("prop_score").rank(method="ordinal", descending=True).over(group_cols).alias("_rk")
        )
        if mode == "topk":
            sel = df.filter((pl.col("_rk") <= topk) & pl.col("ok"))
            cands = topk
        else:
            # Top-k + extra_random random tail rows per group (tail-decoy stability check!)
            rng = np.random.default_rng(seed)
            df = df.with_columns(pl.Series("_rnd", rng.random(df.height)))
            top_part = df.filter((pl.col("_rk") <= topk) & pl.col("ok"))
            tail_part = (
                df.filter((pl.col("_rk") > topk) & pl.col("ok"))
                .with_columns(pl.col("_rnd").rank(method="ordinal").over(group_cols).alias("_trk"))
                .filter(pl.col("_trk") <= extra_random)
                .drop("_trk")
            )
            sel = pl.concat([top_part, tail_part]).sort(["qid", "_rk"])
            cands = topk + extra_random
    else:
        sel = df.filter(pl.col("ok"))
        cands = 64

    # Build QueryCells on `sel` (indexing rows of `sel` as cell ids 0..len(sel)-1)
    sel = sel.with_row_index("sel_cell")
    q_nonempty = queries.filter(pl.col("spectra").list.len() > 0).with_row_index("query")
    terms = (
        sel.select("sel_cell", "qid", "row")
        .join(q_nonempty, on="qid", how="inner")
        .explode("spectra", empty_as_null=False)
    )
    cells = odata.QueryCells.of_terms(
        terms["sel_cell"].to_numpy(), terms["query"].to_numpy(), terms["row"].to_numpy(), terms["spectra"].to_numpy()
    )
    rs = odata.QueryReadSet(table_dir.name, store, spectra, cells, cands=cands)
    shape = _pack_read_batches(rs, ct, cands=cands, max_units=max_units)
    coll = odata.QueryReadCollator(store, spectra, shape, raw_peaks=raw_peaks)

    model, mcfg, bb_path = load_isoformer(ckpt_path, device)
    backbone = load_frozen_omni(bb_path, device)
    print(
        f"Scoring {table_dir.name} ({sel.height:,} rows, {len(rs)} units in {len(rs.ends)} batches, cands={cands}, mode={mode})...",
        flush=True,
    )

    n_sel = sel.height
    out_score = np.full(n_sel, np.nan, dtype=np.float64)
    out_ll = np.full(n_sel, np.nan, dtype=np.float64)
    out_r = np.full(n_sel, np.nan, dtype=np.float64)
    out_wll = np.full(n_sel, np.nan, dtype=np.float64)

    layout, _ = shape.layout()
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    for b in range(len(rs.ends)):
        buf = coll(rs, b)["buf"].to(device, non_blocking=True)
        v = views(buf, layout)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            bb = extract_backbone(backbone, v, shape, hits, read=True)
            bag, _u = build_peak_bag(v, bb, shape, p_max=mcfg.p_max, s_max=mcfg.s_max, ctx_k=mcfg.ctx_k, peak_dropout=0.0)
            res = model(bb, bag)
        cids, gpos = rs.cells_of(b)
        s_flat = res.score.reshape(-1).cpu().numpy()
        l_flat = res.ll_weighted.reshape(-1).cpu().numpy()
        r_flat = res.r_iso.reshape(-1).cpu().numpy()
        w_flat = res.w_ll.repeat_interleave(cands).cpu().numpy()
        out_score[cids] = s_flat[gpos]
        out_ll[cids] = l_flat[gpos]
        out_r[cids] = r_flat[gpos]
        out_wll[cids] = w_flat[gpos]
        if (b + 1) % 200 == 0 or (b + 1) == len(rs.ends):
            print(f"  batch {b+1}/{len(rs.ends)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    scored_df = sel.select("qid", "ik14").with_columns(
        score=pl.Series(out_score),
        ll_weighted=pl.Series(out_ll),
        r_iso=pl.Series(out_r),
        w_ll=pl.Series(out_wll),
        scored_by_iso=pl.lit(True),
    )

    # For topk modes, merge back with all rows of `df` so unscored tail rows keep proposal scores shifted strictly below
    # the minimum IsoFormer score of their query (so full-table MRR is exact and unambiguous!).
    if mode in ("topk", "topk-plus-random"):
        base_all = df.select("qid", "ik14", "prop_score").join(scored_df, on=["qid", "ik14"], how="left", maintain_order="left")
        q_min = base_all.group_by("qid").agg(pl.col("score").min().alias("_qmin"))
        base_all = base_all.join(q_min, on="qid", how="left")
        # Shift tail rows strictly below the scored top-K block while preserving their proposal order
        tail_max = base_all.filter(pl.col("scored_by_iso").is_null()).group_by("qid").agg(
            pl.col("prop_score").max().alias("_tmax")
        )
        base_all = base_all.join(tail_max, on="qid", how="left")
        final_df = base_all.with_columns(
            scored_by_iso=pl.col("scored_by_iso").fill_null(False),
            score=pl.when(pl.col("scored_by_iso").fill_null(False))
            .then(pl.col("score"))
            .otherwise(pl.col("_qmin").fill_null(0.0) - 10.0 + (pl.col("prop_score") - pl.col("_tmax").fill_null(0.0))),
        ).select("qid", "ik14", "score", "ll_weighted", "r_iso", "w_ll", "scored_by_iso")
    else:
        final_df = df.select("qid", "ik14").join(scored_df, on=["qid", "ik14"], how="left", maintain_order="left").with_columns(
            scored_by_iso=pl.col("scored_by_iso").fill_null(False)
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.write_parquet(out_path)
    print(f"Wrote {out_path} ({final_df.height:,} rows) in {time.perf_counter()-t0:.1f}s", flush=True)


def _eval_rr_per_query(df: pl.DataFrame, score_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict metric-key deduped `grouped_rr` per query -> `(qids, rr, rank)`."""
    d = df.sort("qid")
    qids = d["qid"].to_numpy()
    is_true = d["is_true"].to_numpy().astype(bool)
    scores = np.nan_to_num(d[score_col].to_numpy().astype(np.float64), nan=-1e9)
    keys = d["ik14"].to_numpy().astype(str)
    starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
    rr = np.nan_to_num(grouped_rr(starts, is_true, scores, keys=keys), nan=0.0)
    # Exact expected rank for bands
    ranks = np.where(rr > 0, np.round(1.0 / np.maximum(rr, 1e-12)), 999.0)
    return qids[starts], rr, ranks


def _paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.05, 0.95])
    return {"mean": float(diff.mean()), "ci90_lo": float(lo), "ci90_hi": float(hi)}


def report_np500(scores_path: Path, perm_path: Path | None = None, out_json: Path | None = None) -> None:
    """Comprehensive Stage 1 report on `np500` (standalone, tan>=0.8, heavy>=40, perm control, seen-rival audit)."""
    from scipy.stats import spearmanr

    rows = pl.read_parquet(NP500 / "rows.parquet").filter(pl.col("pool") == "db")
    nn = pl.read_parquet(NP500 / "nn.parquet")
    k2 = pl.read_parquet(NP500 / "table/scores/kin2.parquet", columns=["qid", "ik14", "score", "ll", "r_cell"]).rename(
        {"score": "k2_score", "ll": "k2_ll", "r_cell": "k2_r_cell"}
    )
    sc = pl.read_parquet(scores_path)
    df = rows.join(k2, on=["qid", "ik14"], how="left").join(sc, on=["qid", "ik14"], how="left")

    qids, rr_iso, rk_iso = _eval_rr_per_query(df, "score")
    _, rr_k2, rk_k2 = _eval_rr_per_query(df, "k2_score")
    _, rr_r_only, _ = _eval_rr_per_query(df, "r_iso")

    # Join query-level attributes (nn_db tan, heavy, n_scans)
    q_meta = (
        rows.filter(pl.col("is_true"))
        .select("qid", "heavy")
        .unique("qid")
        .join(nn.select("qid", "nn_db"), on="qid", how="left")
        .join(
            pl.read_parquet(NP500 / "table/queries.parquet").select("qid", pl.col("spectra").list.len().alias("n_scans")),
            on="qid",
            how="left",
        )
    )
    qdf = pl.DataFrame({"qid": qids, "rr_iso": rr_iso, "rk_iso": rk_iso, "rr_k2": rr_k2, "rk_k2": rk_k2, "rr_r_only": rr_r_only}).join(
        q_meta, on="qid", how="left"
    )

    def _stats(sub: pl.DataFrame) -> dict:
        a = sub["rr_iso"].to_numpy()
        b = sub["rr_k2"].to_numpy()
        rka = sub["rk_iso"].to_numpy()
        return {
            "n": len(a),
            "iso_mrr25": round(float(a.mean()), 4),
            "k2_mrr25": round(float(b.mean()), 4),
            "delta": _paired_boot(a, b),
            "iso_top1": round(float((rka == 1).mean()), 4),
            "k2_top1": round(float((sub["rk_k2"].to_numpy() == 1).mean()), 4),
            "iso_r2_5": round(float(((rka >= 2) & (rka <= 5)).mean()), 4),
            "iso_r6_25": round(float(((rka >= 6) & (rka <= 25)).mean()), 4),
            "iso_r26p": round(float((rka > 25).mean()), 4),
            "r_only_mrr25": round(float(sub["rr_r_only"].to_numpy().mean()), 4),
        }

    rep: dict = {
        "overall": _stats(qdf),
        "tan_ge_0.8": _stats(qdf.filter(pl.col("nn_db") >= 0.8)),
        "tan_0.6_0.8": _stats(qdf.filter((pl.col("nn_db") >= 0.6) & (pl.col("nn_db") < 0.8))),
        "tan_lt_0.6": _stats(qdf.filter(pl.col("nn_db") < 0.6)),
        "heavy_ge_40": _stats(qdf.filter(pl.col("heavy") >= 40)),
        "heavy_lt_40": _stats(qdf.filter(pl.col("heavy") < 40)),
        "scans_1": _stats(qdf.filter(pl.col("n_scans") == 1)),
        "scans_2_4": _stats(qdf.filter((pl.col("n_scans") >= 2) & (pl.col("n_scans") <= 4))),
        "scans_5p": _stats(qdf.filter(pl.col("n_scans") >= 5)),
    }

    # Seen-vs-unseen DB rival leak audit (red-team P0 check on the 3,058 lists_r0 DB rival overlaps!)
    r0_keys = set(pl.read_parquet(KMINE2 / "lists_r0.parquet", columns=["key"])["key"].drop_nulls().unique().to_list())
    neg = df.filter((~pl.col("is_true")) & pl.col("r_iso").is_not_null())
    seen_flag = neg["ik14"].is_in(list(r0_keys)).to_numpy()
    r_vals = neg["r_iso"].to_numpy()
    r_sd = float(np.std(r_vals)) + 1e-12
    rep["seen_rival_audit"] = {
        "n_seen": int(seen_flag.sum()),
        "n_unseen": int((~seen_flag).sum()),
        "mean_r_seen": round(float(r_vals[seen_flag].mean()), 5) if seen_flag.any() else None,
        "mean_r_unseen": round(float(r_vals[~seen_flag].mean()), 5) if (~seen_flag).any() else None,
        "diff_in_sd": round(float((r_vals[seen_flag].mean() - r_vals[~seen_flag].mean()) / r_sd), 4) if seen_flag.any() else None,
    }

    # Permuted spectrum control (rho_perm & spectrum_info)
    if perm_path is not None and perm_path.exists():
        psc = pl.read_parquet(perm_path).rename({"score": "perm_score", "r_iso": "perm_r_iso"})
        j = df.join(psc.select("qid", "ik14", "perm_score", "perm_r_iso"), on=["qid", "ik14"], how="inner")
        rhos_s, rhos_r = [], []
        info_nats = []
        for _, grp in j.group_by("qid"):
            s1 = grp["score"].to_numpy()
            s2 = grp["perm_score"].to_numpy()
            ok = np.isfinite(s1) & np.isfinite(s2)
            if ok.sum() >= 5 and np.std(s1[ok]) > 1e-8 and np.std(s2[ok]) > 1e-8:
                rhos_s.append(float(spearmanr(s1[ok], s2[ok]).statistic))
            r1 = grp["r_iso"].to_numpy()
            r2 = grp["perm_r_iso"].to_numpy()
            okr = np.isfinite(r1) & np.isfinite(r2)
            if okr.sum() >= 5 and np.std(r1[okr]) > 1e-8 and np.std(r2[okr]) > 1e-8:
                rhos_r.append(float(spearmanr(r1[okr], r2[okr]).statistic))
            # Softmax log-prob of truth under right vs perm (unit temperature)
            tr = grp["is_true"].to_numpy().astype(bool)
            if tr.any() and ok.sum() >= 2:
                x1 = s1[ok] - np.max(s1[ok])
                lp1 = np.max(x1[tr[ok]]) - np.log(np.sum(np.exp(x1)))
                x2 = s2[ok] - np.max(s2[ok])
                lp2 = np.max(x2[tr[ok]]) - np.log(np.sum(np.exp(x2)))
                info_nats.append(float(lp1 - lp2))
        _, rr_perm, _ = _eval_rr_per_query(j, "perm_score")
        rep["perm_control"] = {
            "perm_mrr25": round(float(rr_perm.mean()), 4),
            "median_rho_score": round(float(np.median(rhos_s)), 4) if rhos_s else None,
            "median_rho_r_iso": round(float(np.median(rhos_r)), 4) if rhos_r else None,
            "mean_info_nats_tau1": round(float(np.mean(info_nats)), 4) if info_nats else None,
        }

    print(json.dumps(rep, indent=2), flush=True)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rep, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="IsoFormer evaluation & reporting")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("score-table")
    sp.add_argument("--ckpt", required=True)
    sp.add_argument("--table", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--pool", default="")
    sp.add_argument("--mode", choices=("full", "topk", "topk-plus-random"), default="full")
    sp.add_argument("--proposal", default="")
    sp.add_argument("--topk", type=int, default=64)
    sp.add_argument("--extra-random", type=int, default=0)
    sp.add_argument("--max-units", type=int, default=2)
    sp.add_argument("--hits", type=int, default=32)
    sp.add_argument("--seed", type=int, default=0)

    rp = sub.add_parser("report-np500")
    rp.add_argument("--scores", required=True)
    rp.add_argument("--perm", default="")
    rp.add_argument("--out-json", default="")

    args = p.parse_args(argv)
    if args.cmd == "score-table":
        score_table(
            Path(args.ckpt),
            Path(args.table),
            Path(args.out),
            pool=args.pool,
            mode=args.mode,
            proposal_path=Path(args.proposal) if args.proposal else None,
            topk=args.topk,
            extra_random=args.extra_random,
            max_units=args.max_units,
            hits=args.hits,
            seed=args.seed,
        )
    else:
        report_np500(
            Path(args.scores),
            Path(args.perm) if args.perm else None,
            Path(args.out_json) if args.out_json else None,
        )


if __name__ == "__main__":
    main()
