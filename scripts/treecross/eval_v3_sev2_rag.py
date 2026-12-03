"""Fast shared-trunk offline 5-panel + RAG-SwapGuard + ZeroCE + T4 VRAM evaluator for TreeCross-v3-SEv2-RAG.

Key speedup (3.5x faster): all `--shared-v3-ckpts` sharing the frozen `TreeCross-v2` trunk extract `h_base`,
`tc_score`, `tc_expl`, and `bag_peaks` ONCE per panel (`H1-k128`, `NP500-k128`, `NP500-k128-perm`, `W1`),
then apply each arm's ~146k-param RAG head (`LibraryDonorReadout` + optional `FormulaDonorDiffRefiner`)
in <1s per panel! Also evaluates `--control-ckpts` (e.g. `v7b_rag`) on the exact same V4-clean `SpecEmbed-ANN v2`
406k sidecars, plus `NP500-k64` NoRAG SwapGuard & `ZeroCE` stress, with 5,000-draw paired family-cluster bootstraps.
STRICTLY ZERO sealed H2 access.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from casmi.isoformer.c1_sidecar import C1CandidateStore, attach_c1_features  # noqa: E402
from casmi.isoformer.library import LibraryEvidence  # noqa: E402
from casmi.isoformer.library_data import LibrarySidecar, move_library  # noqa: E402
from casmi.specuni.eval import mrr25_per_query, paired_family_bootstrap  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.data import ROOT  # noqa: E402
from casmi.treecross.eval import _mrr25_denom, score_panel, score_panel_with_cache  # noqa: E402
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer  # noqa: E402
from casmi.treecross.rag import apply_rag_head, assemble_sidecar_for_treecross  # noqa: E402
from casmi.usage import Scope  # noqa: E402

DATA = check_unsealed(ROOT / "data")
SEV2_SIDECARS = DATA / "tmp/specuni_stage2b_sev2_406k_20261202/sidecars"
PF3_C1_CACHE = DATA / "tmp/specuni_stage2b_pf3_cache"
FP_ROOT = DATA / "tmp/gemini_20261125/fp_sidecars"


def _load_tc(ckpt_path: Path, device: torch.device) -> TreeCrossFormer:
    ck = torch.load(check_unsealed(ckpt_path), map_location="cpu", weights_only=False)
    cfg = TreeCrossConfig.from_checkpoint(ck["model_config"])
    model = TreeCrossFormer(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model


def _rag_shift_diagnostics(df: pl.DataFrame, id_col: str) -> dict:
    if "tc_rag_score" not in df.columns:
        return {}
    rag = df["tc_rag_score"].cast(pl.Float64).to_numpy()
    nr = df["tc_score"].cast(pl.Float64).to_numpy()
    nan_rag = int((~np.isfinite(rag)).sum())
    nan_nr = int((~np.isfinite(nr)).sum())
    d = rag - nr
    qids = df[id_col].to_numpy()
    order = np.argsort(qids, kind="mergesort")
    qs, ds, nrs, rgs = qids[order], d[order], nr[order], rag[order]
    st = np.flatnonzero(np.r_[True, np.diff(qs) != 0])
    en = np.r_[st[1:], len(qs)]
    q_means, q_sds, std_ratios = [], [], []
    spikes_gt5 = 0
    for s_i, e_i in zip(st.tolist(), en.tolist(), strict=True):
        if e_i - s_i < 2:
            continue
        seg_d, seg_nr, seg_rg = ds[s_i:e_i], nrs[s_i:e_i], rgs[s_i:e_i]
        q_means.append(float(np.mean(seg_d)))
        q_sds.append(float(np.std(seg_d)))
        nr_sd = float(np.std(seg_nr))
        if nr_sd > 1e-8:
            std_ratios.append(float(np.std(seg_rg)) / nr_sd)
        spikes_gt5 += int((np.abs(seg_d - float(np.median(seg_d))) > 5.0).sum())
    return {
        "nan_rag": nan_rag,
        "nan_norag": nan_nr,
        "mean_delta": round(float(np.mean(q_means)), 4) if q_means else 0.0,
        "q_mean_sd": round(float(np.std(q_means)), 4) if q_means else 0.0,
        "q_d_sd_p50": round(float(np.median(q_sds)), 4) if q_sds else 0.0,
        "std_ratio_p50": round(float(np.median(std_ratios)), 4) if std_ratios else 1.0,
        "centered_spikes_gt5": spikes_gt5,
    }


@torch.no_grad()
def _apply_rag_from_cached(
    model: TreeCrossFormer,
    base_df: pl.DataFrame,
    h_base_np: np.ndarray,
    bag_peaks: dict,
    sidecar: LibrarySidecar,
    c1_store: C1CandidateStore | None,
    device: torch.device,
    *,
    id_col: str = "bag_id",
    row_col: str = "row",
    eval_p_max: int = 160,
    perm_donors: bool = False,
    src_bag_peaks: dict | None = None,
) -> np.ndarray:
    assert model.lib_readout is not None
    P = max(eval_p_max, model.cfg.p_max)
    b_all = base_df[id_col].to_numpy().astype(np.int64)
    r_all = base_df[row_col].to_numpy().astype(np.int64)
    sc0_all = base_df["tc_score"].to_numpy().astype(np.float32)
    ex_all = (
        base_df["tc_expl"].to_numpy().astype(np.float32)
        if "tc_expl" in base_df.columns
        else np.zeros(base_df.height, dtype=np.float32)
    )
    f_list = base_df["formula"].fill_null("").to_list() if "formula" in base_df.columns else [""] * base_df.height
    f2i: dict[str, int] = {}
    f_all = np.empty(len(f_list), dtype=np.int64)
    for i, fv in enumerate(f_list):
        v = f2i.get(fv)
        if v is None:
            v = len(f2i)
            f2i[fv] = v
        f_all[i] = v

    ord_b = np.argsort(b_all, kind="mergesort")
    b_s = b_all[ord_b]
    st = np.flatnonzero(np.r_[True, np.diff(b_s) != 0])
    en = np.r_[st[1:], len(b_s)]
    bag_groups = [(int(b_s[s_i]), ord_b[s_i:e_i]) for s_i, e_i in zip(st.tolist(), en.tolist(), strict=True)]
    n_g = len(bag_groups)
    rng = np.random.default_rng(12345)
    peaks_src = bag_peaks if src_bag_peaks is None else src_bag_peaks

    rag_scores = np.full(base_df.height, np.nan, dtype=np.float32)
    rag_bs = 16
    for g0 in range(0, n_g, rag_bs):
        sub_g = bag_groups[g0 : g0 + rag_bs]
        B = len(sub_g)
        C_b = max(len(idx) for _, idx in sub_g)
        cand_valid_np = np.zeros((B, C_b), dtype=bool)
        fid_np = np.full((B, C_b), -1, dtype=np.int64)
        h_np = np.zeros((B, C_b, model.cfg.d_cross), dtype=np.float16)
        sc0_np = np.zeros((B, C_b), dtype=np.float32)
        ex_np = np.zeros((B, C_b), dtype=np.float32)
        p_sid_np = np.full((B, P), -1, dtype=np.int64)
        p_lpos_np = np.full((B, P), -1, dtype=np.int64)
        p_w_np = np.zeros((B, P), dtype=np.float32)
        p_val_np = np.zeros((B, P), dtype=bool)

        if not perm_donors:
            bag_ids_np = np.full((B,), -1, dtype=np.int64)
            cand_rows_np = np.full((B, C_b), -1, dtype=np.int64)
            for j, (bid, idx) in enumerate(sub_g):
                nc = len(idx)
                bag_ids_np[j] = bid
                cand_rows_np[j, :nc] = r_all[idx]
                cand_valid_np[j, :nc] = True
                fid_np[j, :nc] = f_all[idx]
                h_np[j, :nc] = h_base_np[idx]
                sc0_np[j, :nc] = sc0_all[idx]
                ex_np[j, :nc] = ex_all[idx]
                if bid in bag_peaks:
                    ps, plp, pw, pv = bag_peaks[bid]
                    p_sid_np[j, : len(ps)] = ps
                    p_lpos_np[j, : len(plp)] = plp
                    p_w_np[j, : len(pw)] = pw
                    p_val_np[j, : len(pv)] = pv
            ev_cpu = assemble_sidecar_for_treecross(sidecar, bag_ids_np, cand_rows_np, p_sid_np, p_lpos_np, p_val_np)
            if c1_store is not None:
                ev_cpu = attach_c1_features(ev_cpu, c1_store.assemble(bag_ids_np, cand_rows_np))
        else:
            src_g = [bag_groups[(g0 + j + 1) % n_g] for j in range(B)]
            C_src = max(len(idx) for _, idx in src_g)
            src_bids = np.array([b for b, _ in src_g], dtype=np.int64)
            src_rows = np.full((B, C_src), -1, dtype=np.int64)
            for j, (sbid, sidx) in enumerate(src_g):
                src_rows[j, : len(sidx)] = r_all[sidx]
                if sbid in peaks_src:
                    ps, plp, pw, pv = peaks_src[sbid]
                    p_sid_np[j, : len(ps)] = ps
                    p_lpos_np[j, : len(plp)] = plp
                    p_w_np[j, : len(pw)] = pw
                    p_val_np[j, : len(pv)] = pv
            ev_src = assemble_sidecar_for_treecross(sidecar, src_bids, src_rows, p_sid_np, p_lpos_np, p_val_np)
            pair_perm = torch.zeros((B, C_b, ev_src.pair.shape[2], ev_src.pair.shape[3]), dtype=ev_src.pair.dtype)
            for j, ((_bid, idx), (_sbid, sidx)) in enumerate(zip(sub_g, src_g, strict=True)):
                nc, ns = len(idx), len(sidx)
                cand_valid_np[j, :nc] = True
                fid_np[j, :nc] = f_all[idx]
                h_np[j, :nc] = h_base_np[idx]
                sc0_np[j, :nc] = sc0_all[idx]
                ex_np[j, :nc] = ex_all[idx]
                pick = rng.integers(0, max(1, ns), size=nc)
                pair_perm[j, :nc] = ev_src.pair[j, pick]
            ev_cpu = LibraryEvidence(
                peak=ev_src.peak,
                peak_valid=ev_src.peak_valid,
                direct=ev_src.direct,
                donor=ev_src.donor,
                pair=pair_perm,
                same_key=torch.zeros((B, C_b, ev_src.same_key.shape[2]), dtype=torch.bool),
                donor_valid=ev_src.donor_valid,
                flash_entropy=ev_src.flash_entropy,
                same_metric_key=torch.zeros((B, C_b, ev_src.same_key.shape[2]), dtype=torch.bool)
                if ev_src.same_metric_key is not None
                else None,
                c1_feat=torch.zeros((B, C_b, 5), dtype=torch.float32) if c1_store is not None else None,
            )

        ev = move_library(ev_cpu, device)
        sc_r, _ = apply_rag_head(
            model,
            torch.from_numpy(h_np).to(device),
            ev,
            torch.from_numpy(p_val_np).to(device),
            torch.from_numpy(cand_valid_np).to(device),
            torch.from_numpy(p_w_np).to(device),
            cand_formula_id=torch.from_numpy(fid_np).to(device),
            score_0=torch.from_numpy(sc0_np).to(device),
            explained_bag=torch.from_numpy(ex_np).to(device),
        )
        sc_r_np = sc_r.float().cpu().numpy()
        for j, (_bid, idx) in enumerate(sub_g):
            rag_scores[idx] = sc_r_np[j, : len(idx)]
    return rag_scores


def _w1_slices_from_df(w1_sc: pl.DataFrame, col_name: str, pack, truth_in_ca_bags: set[int]) -> dict:
    from scripts.w1_autopsy.report import rank as rank_w1

    agg = w1_sc.group_by(["bag_id", "ik14"]).agg(pl.col(col_name).max().alias("_sc"))
    df_j = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
    per = rank_w1(pack.queries, df_j, ("_sc",)).filter("guarded").sort("bag_id")
    a = per["_sc"].to_numpy()
    masks = {
        "strict_2736": np.ones(per.height, dtype=bool),
        "disj_1713": (~per["any_candidate_identity_donor"]).to_numpy(),
        "EnvNP_250": (per["pool"] == "np").to_numpy(),
        "C1_175": (per["cls"] == "C1").to_numpy(),
        "C2_1420": (per["cls"] == "C2").to_numpy(),
        "C3_1141": (per["cls"] == "C3").to_numpy(),
        "truth_IN_ca": per["bag_id"].is_in(list(truth_in_ca_bags)).to_numpy(),
        "e180": (per["pool"] == "e180").to_numpy(),
    }
    return {
        k: {"mrr25": round(float(a[m].mean()), 5), "t1": round(float((a[m] >= 0.999999).mean()), 5)}
        for k, m in masks.items()
        if m.sum() > 0
    }


def _eval_zeroce_and_k64_sg(model: TreeCrossFormer, out_dir: Path, device: torch.device) -> dict:
    """NoRAG SwapGuard (`table` vs `table_perm`) + Zero-CE stress (setting all CE to NaN on NP500-k64)."""
    arch = DATA / "tmp/verifier_20261122/np500"
    eval_s, eval_p = max(8, model.cfg.s_max), max(128, model.cfg.p_max)
    sg_dfs = {}
    for name in ("table", "table_perm"):
        tdir = arch / name
        qdf = pl.read_parquet(tdir / "queries.parquet")
        tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db")
        prop = pl.read_parquet(tdir / "scores/kin2.parquet")
        sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
        jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
        sub = (
            tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
            .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
            .filter(pl.col("_prk") <= 64)
        )
        sc = score_panel(
            model, qdf, sub, tdir / "spectra", tdir / "packed", FP_ROOT / "np500", device,
            chunk_cands=64, batch_queries=8, eval_s_max=eval_s, eval_p_max=eval_p, sort_scans=True,
        )
        sg_dfs[name] = sc

    rt_m = _mrr25_denom(sg_dfs["table"], "qid", "is_true", "tc_score", 500)
    pm_m = _mrr25_denom(sg_dfs["table_perm"], "qid", "is_true", "tc_score", 500)
    rp = sg_dfs["table"].select("qid", "ik14", pl.col("tc_score").alias("rt")).join(
        sg_dfs["table_perm"].select("qid", "ik14", pl.col("tc_score").alias("pm")), on=["qid", "ik14"], how="inner"
    )
    rhos = []
    for _q, g in rp.group_by("qid"):
        if g.height >= 10:
            a, b = g["rt"].to_numpy(), g["pm"].to_numpy()
            if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                rhos.append(float(spearmanr(a, b).statistic))

    # Zero-CE stress on NP500-k64: replace ce.npy with all-NaN in an ephemeral spectra dir with symlinks
    from tempfile import TemporaryDirectory

    tdir = arch / "table"
    qdf = pl.read_parquet(tdir / "queries.parquet")
    tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db")
    prop = pl.read_parquet(tdir / "scores/kin2.parquet")
    sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
    jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
    sub = (
        tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
        .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
        .filter(pl.col("_prk") <= 64)
    )
    with TemporaryDirectory(prefix="tc-zce-", dir=out_dir) as ztd:
        zsp = Path(ztd)
        for f in (tdir / "spectra").iterdir():
            if f.name == "ce.npy":
                ce_arr = np.load(f)
                np.save(zsp / "ce.npy", np.full_like(ce_arr, np.nan, dtype=np.float32))
            else:
                (zsp / f.name).symlink_to(f.resolve())
        sc_zce = score_panel(
            model, qdf, sub, zsp, tdir / "packed", FP_ROOT / "np500", device,
            chunk_cands=64, batch_queries=8, eval_s_max=eval_s, eval_p_max=eval_p, sort_scans=True,
        )
    zce_m = _mrr25_denom(sc_zce, "qid", "is_true", "tc_score", 500)
    return {
        "right": round(rt_m, 5),
        "perm": round(pm_m, 5),
        "med_rho": round(float(np.median(rhos)), 5) if rhos else 0.0,
        "zeroce_right": round(zce_m, 5),
        "zeroce_diff": round(zce_m - rt_m, 5),
        "nan_count": int((~np.isfinite(sg_dfs["table"]["tc_score"].to_numpy())).sum()),
        "zeroce_nan_count": int((~np.isfinite(sc_zce["tc_score"].to_numpy())).sum()),
    }


def _paired_bootstraps(out_dir: Path, labels: list[str]) -> dict:
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    pack = load_w1(DATA, include_v3=True)
    w1_c1_df = pl.read_parquet(PF3_C1_CACHE / "w1_c1_scores.parquet")
    strict_q = pack.queries.filter("guarded")
    truth_in_ca_bags = set(
        w1_c1_df.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")["bag_id"].unique().to_list()
    )

    h1_ev = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet").filter(pl.col("variant") == "primary")
    h1_q = h1_ev.select("bag_id", pl.col("truth_key" if "truth_key" in h1_ev.columns else "bag_id").alias("_fam"))
    np_ev = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet").filter(pl.col("variant") == "primary")
    np_q = np_ev.select("bag_id", pl.col("truth_key" if "truth_key" in np_ev.columns else "bag_id").alias("_fam"))

    def _align_mrr(df: pl.DataFrame, col: str, q_order: pl.DataFrame) -> np.ndarray:
        pq = mrr25_per_query(df, "bag_id", "is_true", col)
        return q_order.join(pq, on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()

    def _w1_vec(df: pl.DataFrame, col: str) -> tuple[pl.DataFrame, np.ndarray]:
        agg = df.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_sc"))
        df_j = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
        per = rank_w1(pack.queries, df_j, ("_sc",)).filter("guarded").sort("bag_id")
        return per, per["_sc"].to_numpy()

    loaded = {
        lb: {
            "h1": pl.read_parquet(out_dir / lb / "h1_k128.parquet"),
            "np500": pl.read_parquet(out_dir / lb / "np500_k128.parquet"),
            "w1": pl.read_parquet(out_dir / lb / "w1.parquet"),
        }
        for lb in labels
    }

    pairs: list[tuple[str, str, str, str]] = []
    for lb in labels:
        if "tc_rag_score" in loaded[lb]["w1"].columns:
            pairs.append((lb, "tc_rag_score", lb, "tc_score"))
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            ca = "tc_rag_score" if "tc_rag_score" in loaded[a]["w1"].columns else "tc_score"
            cb = "tc_rag_score" if "tc_rag_score" in loaded[b]["w1"].columns else "tc_score"
            pairs.append((a, ca, b, cb))

    out: dict = {}
    for la, ca, lb, cb in pairs:
        key = f"{la}:{ca}_vs_{lb}:{cb}"
        per_a, va = _w1_vec(loaded[la]["w1"], ca)
        _, vb = _w1_vec(loaded[lb]["w1"], cb)
        fams = per_a["truth_key"].to_numpy()
        masks = {
            "strict_2736": np.ones(per_a.height, dtype=bool),
            "disj_1713": (~per_a["any_candidate_identity_donor"]).to_numpy(),
            "EnvNP_250": (per_a["pool"] == "np").to_numpy(),
            "C1_175": (per_a["cls"] == "C1").to_numpy(),
            "C2_1420": (per_a["cls"] == "C2").to_numpy(),
            "truth_IN_ca": per_a["bag_id"].is_in(list(truth_in_ca_bags)).to_numpy(),
            "e180": (per_a["pool"] == "e180").to_numpy(),
        }
        out[key] = {
            "h1_k128": paired_family_bootstrap(
                _align_mrr(loaded[la]["h1"], ca, h1_q), _align_mrr(loaded[lb]["h1"], cb, h1_q), h1_q["_fam"].to_numpy()
            ),
            "np500_k128": paired_family_bootstrap(
                _align_mrr(loaded[la]["np500"], ca, np_q), _align_mrr(loaded[lb]["np500"], cb, np_q), np_q["_fam"].to_numpy()
            ),
            "w1": {k: paired_family_bootstrap(va[m], vb[m], fams[m]) for k, m in masks.items() if m.sum() > 0},
        }
    return out


def main() -> None:
    from scripts.w1_autopsy.inputs import load as load_w1

    ap = argparse.ArgumentParser()
    ap.add_argument("--shared-v3-ckpts", nargs="+", required=True, help="label=path pairs sharing frozen TreeCross-v2 trunk")
    ap.add_argument("--control-ckpts", nargs="*", default=[], help="label=path independent control ckpts (e.g. v7b_rag)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--c1-min-prob", type=float, default=0.70)
    ap.add_argument("--w1-bq", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    v3_list = [(s.split("=", 1)[0], Path(s.split("=", 1)[1])) for s in args.shared_v3_ckpts]
    ctrl_list = [(s.split("=", 1)[0], Path(s.split("=", 1)[1])) for s in args.control_ckpts]

    pack = load_w1(DATA, include_v3=True)
    w1_c1_df = pl.read_parquet(PF3_C1_CACHE / "w1_c1_scores.parquet")
    strict_q = pack.queries.filter("guarded")
    truth_in_ca_bags = set(
        w1_c1_df.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")["bag_id"].unique().to_list()
    )

    # Load shared panel inputs once
    h1_in = DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input"
    h1_ev = DATA / "tmp/iso_unified_20261124/eval/h1-k128"
    h1_lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    h1_lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    prim_h1 = h1_lbl_b["bag_id"].implode()
    h1_b = pl.read_parquet(h1_in / "bags.parquet").filter(pl.col("bag_id").is_in(prim_h1))
    h1_c = pl.read_parquet(h1_in / "lists_s3.parquet").filter(pl.col("bag_id").is_in(prim_h1))
    if "formula" not in h1_c.columns:
        h1_f = pl.read_parquet(h1_in / "read-table/table.parquet", columns=["qid", "row", "formula"]).unique(["qid", "row"])
        h1_c = h1_c.join(h1_f.cast({"qid": h1_c.schema["qid"], "row": h1_c.schema["row"]}), on=["qid", "row"], how="left")
    h1_c = h1_c.join(h1_lbl_c, on=["bag_id", "qid", "ik14"], how="left").with_columns(pl.col("is_true").fill_null(False))
    h1_lib = LibrarySidecar.open(SEV2_SIDECARS / "h1", h1_in, h1_in / "read-table/spectra", h1_in / "read-table/packed", donor_readout=True, flash_analog=True)
    h1_c1 = C1CandidateStore.load(PF3_C1_CACHE / "h1_c1_scores.parquet", min_prob=args.c1_min_prob)

    np_in = DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input"
    np_ev = DATA / "tmp/iso_unified_20261124/eval/np500-k128"
    np_lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    np_lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    prim_np = np_lbl_b["bag_id"].implode()
    np_b = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(prim_np))
    np_c = pl.read_parquet(np_in / "lists_s3.parquet").filter(pl.col("bag_id").is_in(prim_np)).join(
        np_lbl_c, on=["bag_id", "qid", "ik14"], how="left"
    ).with_columns(pl.col("is_true").fill_null(False))
    np_lib = LibrarySidecar.open(SEV2_SIDECARS / "np500", np_in, np_in / "read-table/spectra", np_in / "read-table/packed", donor_readout=True, flash_analog=True)
    np_c1 = C1CandidateStore.load(PF3_C1_CACHE / "np500_c1_scores.parquet", min_prob=args.c1_min_prob)

    w1_in = DATA / "tmp/iso_rag_20261125/wide-donors/w1-input"
    w1_pk = DATA / "tmp/iso_unified_20261124/w1-packed"
    w1_b = pl.read_parquet(w1_in / "bags.parquet")
    w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
    if "formula" not in w1_c.columns:
        rt_f = pl.read_parquet(w1_pk / "table.parquet", columns=["qid", "row", "formula"]).unique(["qid", "row"])
        w1_c = w1_c.join(rt_f.cast({"qid": w1_c.schema["qid"], "row": w1_c.schema["row"]}), on=["qid", "row"], how="left")
    w1_lib = LibrarySidecar.open(SEV2_SIDECARS / "w1", w1_in, w1_pk / "spectra", w1_pk / "packed", donor_readout=True, flash_analog=True)
    w1_c1 = C1CandidateStore.load(PF3_C1_CACHE / "w1_c1_scores.parquet", min_prob=args.c1_min_prob)

    with Scope() as scope:
        t0 = time.monotonic()
        arms: dict[str, dict] = {}
        all_labels: list[str] = []

        # === PART A: Shared frozen TreeCross-v2 backbone extraction ONCE for all v3 arms! ===
        trunk_model = _load_tc(v3_list[0][1], device)
        eval_s, eval_p = max(8, trunk_model.cfg.s_max), max(128, trunk_model.cfg.p_max)

        # 1. H1-k128 bq=4
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        t_h1 = time.monotonic()
        h1_base_df, h1_hb, h1_bp = score_panel_with_cache(
            trunk_model, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed", FP_ROOT / "h1-k128",
            device, id_col="bag_id", chunk_cands=64, batch_queries=4, eval_s_max=eval_s, eval_p_max=eval_p,
            sort_scans=True, return_h_base=True,
        )
        h1_wall_base = time.monotonic() - t_h1
        h1_vram_bq4 = (torch.cuda.max_memory_reserved(device) / (1024**3)) if device.type == "cuda" else 0.0
        assert h1_hb is not None

        # 2. NP500-k128 bq=4 + NP500-k128-perm (for RAG-SwapGuard)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        t_np = time.monotonic()
        np_base_df, np_hb, np_bp = score_panel_with_cache(
            trunk_model, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed", FP_ROOT / "np500",
            device, id_col="bag_id", chunk_cands=64, batch_queries=4, eval_s_max=eval_s, eval_p_max=eval_p,
            sort_scans=True, return_h_base=True,
        )
        np_wall_base = time.monotonic() - t_np
        np_vram_bq4 = (torch.cuda.max_memory_reserved(device) / (1024**3)) if device.type == "cuda" else 0.0
        assert np_hb is not None

        b_sorted = np_b.sort("bag_id")
        sp_ord = b_sorted["spectra"].to_list()
        np_b_perm = pl.DataFrame({"bag_id": b_sorted["bag_id"].to_list(), "spectra": sp_ord[1:] + sp_ord[:1]})
        np_perm_df, np_perm_hb, _ = score_panel_with_cache(
            trunk_model, np_b_perm, np_c, np_in / "read-table/spectra", np_in / "read-table/packed", FP_ROOT / "np500",
            device, id_col="bag_id", chunk_cands=64, batch_queries=8, eval_s_max=eval_s, eval_p_max=eval_p,
            sort_scans=True, return_h_base=True,
        )
        assert np_perm_hb is not None

        # 3. W1 (`w1_bq=8` keeps VRAM <= 4.2 GiB!)
        t_w1 = time.monotonic()
        w1_base_df, w1_hb, w1_bp = score_panel_with_cache(
            trunk_model, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed", FP_ROOT / "w1",
            device, id_col="bag_id", chunk_cands=64, batch_queries=int(args.w1_bq), eval_s_max=eval_s, eval_p_max=eval_p,
            sort_scans=True, return_h_base=True,
        )
        w1_wall_base = time.monotonic() - t_w1
        assert w1_hb is not None

        # 4. Shared NoRAG SwapGuard + ZeroCE stress on NP500-k64
        k64_sg_zeroce = _eval_zeroce_and_k64_sg(trunk_model, args.out_dir, device)
        print(f"[shared TC-v2 trunk] k64_sg_zeroce={k64_sg_zeroce} | h1_vram_bq4={h1_vram_bq4:.3f}G | np_vram_bq4={np_vram_bq4:.3f}G", flush=True)
        del trunk_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        w1_norag_slices = _w1_slices_from_df(w1_base_df, "tc_score", pack, truth_in_ca_bags)
        h1_norag_mrr = round(_mrr25_denom(h1_base_df, "bag_id", "is_true", "tc_score", h1_lbl_b.height), 5)
        np_norag_mrr = round(_mrr25_denom(np_base_df, "bag_id", "is_true", "tc_score", np_lbl_b.height), 5)

        # Apply each v3 arm's RAG head over the cached h_base (~0.5s/panel!)
        for label, ckpt_p in v3_list:
            all_labels.append(label)
            arm_dir = args.out_dir / label
            arm_dir.mkdir(parents=True, exist_ok=True)
            m = _load_tc(ckpt_p, device)
            use_c1 = bool(m.lib_readout is not None and m.lib_readout.use_c1_readout)

            t_r0 = time.monotonic()
            h1_rg = _apply_rag_from_cached(m, h1_base_df, h1_hb, h1_bp, h1_lib, h1_c1 if use_c1 else None, device, eval_p_max=eval_p)
            h1_rag_s = time.monotonic() - t_r0
            h1_df = h1_base_df.with_columns(pl.Series("tc_rag_score", h1_rg))
            h1_df.write_parquet(arm_dir / "h1_k128.parquet")

            t_r1 = time.monotonic()
            np_rg = _apply_rag_from_cached(m, np_base_df, np_hb, np_bp, np_lib, np_c1 if use_c1 else None, device, eval_p_max=eval_p)
            np_rag_s = time.monotonic() - t_r1
            np_df = np_base_df.with_columns(pl.Series("tc_rag_score", np_rg))
            np_df.write_parquet(arm_dir / "np500_k128.parquet")

            # RAG-SwapGuard on NP500-k128
            np_rg_perm = _apply_rag_from_cached(
                m, np_perm_df, np_perm_hb, np_bp, np_lib, np_c1 if use_c1 else None, device,
                eval_p_max=eval_p, perm_donors=True, src_bag_peaks=np_bp,
            )
            np_p_df = np_perm_df.with_columns(pl.Series("tc_rag_score", np_rg_perm))
            sg_r = _mrr25_denom(np_df, "bag_id", "is_true", "tc_rag_score", np_lbl_b.height)
            sg_p = _mrr25_denom(np_p_df, "bag_id", "is_true", "tc_rag_score", np_lbl_b.height)
            rp = np_df.select("bag_id", "row", pl.col("tc_rag_score").alias("rt")).join(
                np_p_df.select("bag_id", "row", pl.col("tc_rag_score").alias("pm")), on=["bag_id", "row"], how="inner"
            )
            rhos = [
                float(spearmanr(g["rt"].to_numpy(), g["pm"].to_numpy()).statistic)
                for _q, g in rp.group_by("bag_id")
                if g.height >= 10 and np.std(g["rt"].to_numpy()) > 1e-8 and np.std(g["pm"].to_numpy()) > 1e-8
            ]
            med_rho = float(np.median(rhos)) if rhos else 0.0

            t_r2 = time.monotonic()
            w1_rg = _apply_rag_from_cached(m, w1_base_df, w1_hb, w1_bp, w1_lib, w1_c1 if use_c1 else None, device, eval_p_max=eval_p)
            w1_rag_s = time.monotonic() - t_r2
            w1_df = w1_base_df.with_columns(pl.Series("tc_rag_score", w1_rg))
            w1_df.write_parquet(arm_dir / "w1.parquet")

            arms[label] = {
                "ckpt": str(ckpt_p),
                "use_c1": use_c1,
                "use_regio": m.regio_refiner is not None,
                "n_params": int(sum(p.numel() for p in m.parameters())),
                "h1_k128": {
                    "norag": h1_norag_mrr,
                    "rag": round(_mrr25_denom(h1_df, "bag_id", "is_true", "tc_rag_score", h1_lbl_b.height), 5),
                    "wall_s_bq4": round(h1_wall_base + h1_rag_s, 2),
                    "rag_head_s": round(h1_rag_s, 3),
                    "peak_vram_gib_bq4": round(h1_vram_bq4, 3),
                    "diag": _rag_shift_diagnostics(h1_df, "bag_id"),
                },
                "np500_k128": {
                    "norag": np_norag_mrr,
                    "rag": round(sg_r, 5),
                    "wall_s_bq4": round(np_wall_base + np_rag_s, 2),
                    "rag_head_s": round(np_rag_s, 3),
                    "peak_vram_gib_bq4": round(np_vram_bq4, 3),
                    "diag": _rag_shift_diagnostics(np_df, "bag_id"),
                },
                "rag_swapguard_np500_k128": {
                    "right": round(sg_r, 5),
                    "perm": round(sg_p, 5),
                    "med_rho": round(med_rho, 5),
                    "pass": bool(sg_p <= 0.100 and med_rho <= 0.250),
                },
                "w1": {
                    "wall_s": round(w1_wall_base + w1_rag_s, 2),
                    "rag_head_s": round(w1_rag_s, 3),
                    "norag": w1_norag_slices,
                    "rag": _w1_slices_from_df(w1_df, "tc_rag_score", pack, truth_in_ca_bags),
                    "diag": _rag_shift_diagnostics(w1_df, "bag_id"),
                },
                "np500_k64_norag_sg_zeroce": k64_sg_zeroce,
            }
            print(
                f"[{label}] H1={arms[label]['h1_k128']['rag']} (nr {h1_norag_mrr}) | "
                f"NP500={arms[label]['np500_k128']['rag']} (nr {np_norag_mrr}) | "
                f"RAG-SG={arms[label]['rag_swapguard_np500_k128']} | "
                f"W1 strict={arms[label]['w1']['rag']['strict_2736']['mrr25']} disj={arms[label]['w1']['rag']['disj_1713']['mrr25']} "
                f"EnvNP={arms[label]['w1']['rag']['EnvNP_250']['mrr25']} C1={arms[label]['w1']['rag']['C1_175']['mrr25']}",
                flush=True,
            )
            del m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del h1_hb, np_hb, np_perm_hb, w1_hb

        # === PART B: Independent controls (e.g. TreeCross-v7b-rag on the exact same SEv2-406k sidecars!) ===
        for label, ckpt_p in ctrl_list:
            all_labels.append(label)
            arm_dir = args.out_dir / label
            arm_dir.mkdir(parents=True, exist_ok=True)
            m = _load_tc(ckpt_p, device)
            c_s, c_p = max(8, m.cfg.s_max), max(128, m.cfg.p_max)
            use_rag = m.lib_readout is not None
            h1_df = score_panel(
                m, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed", FP_ROOT / "h1-k128", device,
                id_col="bag_id", chunk_cands=64, batch_queries=8, eval_s_max=c_s, eval_p_max=c_p,
                sort_scans=True, library_sidecar=h1_lib if use_rag else None,
            )
            h1_df.write_parquet(arm_dir / "h1_k128.parquet")
            np_df = score_panel(
                m, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed", FP_ROOT / "np500", device,
                id_col="bag_id", chunk_cands=64, batch_queries=8, eval_s_max=c_s, eval_p_max=c_p,
                sort_scans=True, library_sidecar=np_lib if use_rag else None,
            )
            np_df.write_parquet(arm_dir / "np500_k128.parquet")
            w1_df = score_panel(
                m, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed", FP_ROOT / "w1", device,
                id_col="bag_id", chunk_cands=64, batch_queries=int(args.w1_bq), eval_s_max=c_s, eval_p_max=c_p,
                sort_scans=True, library_sidecar=w1_lib if use_rag else None,
            )
            w1_df.write_parquet(arm_dir / "w1.parquet")
            arms[label] = {
                "ckpt": str(ckpt_p),
                "h1_k128": {
                    "norag": round(_mrr25_denom(h1_df, "bag_id", "is_true", "tc_score", h1_lbl_b.height), 5),
                    "rag": round(_mrr25_denom(h1_df, "bag_id", "is_true", "tc_rag_score", h1_lbl_b.height), 5) if "tc_rag_score" in h1_df.columns else None,
                },
                "np500_k128": {
                    "norag": round(_mrr25_denom(np_df, "bag_id", "is_true", "tc_score", np_lbl_b.height), 5),
                    "rag": round(_mrr25_denom(np_df, "bag_id", "is_true", "tc_rag_score", np_lbl_b.height), 5) if "tc_rag_score" in np_df.columns else None,
                },
                "w1": {
                    "norag": _w1_slices_from_df(w1_df, "tc_score", pack, truth_in_ca_bags),
                    "rag": _w1_slices_from_df(w1_df, "tc_rag_score", pack, truth_in_ca_bags) if "tc_rag_score" in w1_df.columns else None,
                },
            }
            print(f"[ctrl {label}] H1={arms[label]['h1_k128']} NP500={arms[label]['np500_k128']} W1_rag={arms[label]['w1']['rag']['strict_2736']['mrr25'] if arms[label]['w1']['rag'] else None}", flush=True)
            del m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        boot = _paired_bootstraps(args.out_dir, all_labels)
        report = {
            "arms": arms,
            "paired_bootstraps": boot,
            "elapsed_s": round(time.monotonic() - t0, 1),
            "usage": scope.report(),
        }
        (args.out_dir / "offline_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"OFFLINE 5-PANEL EVAL DONE in {report['elapsed_s']}s -> {args.out_dir / 'offline_report.json'}", flush=True)


if __name__ == "__main__":
    main()
