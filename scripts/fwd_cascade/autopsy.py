"""Zero-GPU CPU error & physics autopsy for Forward-v4-cascade vs Forward-v3.1 vs legacy Fwd-v2."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from casmi import usage
from casmi.e2s.gpumatch import expand
from casmi.forward.cascade import CascadeContext
from casmi.forward.model import INDEX_FIELDS, ForwardConfig, ForwardModel
from casmi.omni.contracts import OmniShape
from casmi.omni.startup import Steps
from scripts.fwd_gap import fit_eval
from scripts.fwd_gap.analyze import CHECKPOINT as V31_CHECKPOINT
from scripts.fwd_gap.analyze import LEGACY, wins
from scripts.iso_unified.evaluate import paired

PACKED_DIRS = {
    "h1": Path("data/tmp/iso_rag_20261125/wide-donors/h1-k128-input/read-table/packed"),
    "np500": Path("data/tmp/iso_rag_20261125/wide-donors/np500-k128-input/read-table/packed"),
    "w1": Path("data/tmp/iso_unified_20261124/w1-packed/packed"),
}
V4_CKPT = Path("runs/forward/v4-cascade-normuon/ema_fixed.pt")
V4_REPORT = Path("data/tmp/codex_fwd_cascade_20261127/held-report")
V4_SCORES = Path("data/tmp/codex_fwd_cascade_20261127/held-scores")
V31_REPORT = Path("data/tmp/forward_v31_20261126/peak-mono-report")
V31_SCORES = Path("data/tmp/forward_v31_20261126/peak-mono-scores")
H1_STAGE = Path("data/tmp/path_ion_fit_20261126/eval-bounded/h1-k128")


def load_mol_stats(packed_dir: Path) -> dict[str, np.ndarray]:
    """O(1) mmap reads of per-row atom, fragment, formula counts and truncation status from a panel's packed store."""
    atom_off = np.load(packed_dir / "atom_off.npy", mmap_mode="r")
    frag_off = np.load(packed_dir / "frag_off.npy", mmap_mode="r")
    form_off = np.load(packed_dir / "formula_off.npy", mmap_mode="r")
    status = np.load(packed_dir / "status.npy", mmap_mode="r")
    return {
        "n_atoms": np.diff(atom_off).astype(np.int32),
        "n_frags": np.diff(frag_off).astype(np.int32),
        "n_formulas": np.diff(form_off).astype(np.int32),
        "status": np.asarray(status, dtype=np.int8),
    }


def classify_adduct(adducts: str) -> str:
    s = str(adducts or "")
    has_na = "[M+Na]+" in s
    has_cl = "[M+Cl]-" in s
    has_mh = "[M+H]+" in s
    has_mneg = "[M-H]-" in s
    if has_cl:
        return "Cl-"
    if has_na and not (has_mh or has_mneg):
        return "Na+_only"
    if has_na:
        return "Na+_mixed"
    if has_mh and has_mneg:
        return "both_M+H_M-H"
    if has_mh:
        return "[M+H]+"
    if has_mneg:
        return "[M-H]-"
    return "other"


def mass_bin(m: float) -> str:
    if m < 350:
        return "<350"
    if m < 550:
        return "350-550"
    if m < 650:
        return "550-650"
    return ">=650"


def frag_bin(n: int) -> str:
    if n < 500:
        return "<500"
    if n < 1500:
        return "500-1500"
    if n < 3000:
        return "1500-3000"
    return ">=3000"


def spearman_np(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def section_h1_and_candidate_bias(mol_stats_by_panel: dict[str, dict[str, np.ndarray]]):
    print("\n" + "=" * 90)
    print("SECTION 1: H1 HEAVY & ADDUCT/MASS/FRAGMENT AUTOPSY (v3.1 vs v4-cascade)")
    print("=" * 90)
    q31 = pl.read_parquet(V31_REPORT / "query_rr.parquet")
    q4 = pl.read_parquet(V4_REPORT / "query_rr.parquet")
    # Join query_rr for all 3 panels (h1, np500, w1)
    q = q31.select(
        "panel", "qid", "bag_id", "family", "pool", "mass", "adducts", "minor_adduct",
        "nn_tanimoto", "n_keys", "guarded", "any_candidate_identity_donor", "truth_key",
        pl.col("forward_v3_ll").alias("rr_v31"),
        pl.col("kin2").alias("rr_kin2"),
    ).join(
        q4.select("panel", "qid", pl.col("forward_v3_ll").alias("rr_v4")),
        on=["panel", "qid"],
        validate="1:1",
    )

    # Load candidate-level scores for H1 and NP500 to get truth row, n_frags, rank, bias correlations!
    for panel_key, score_name, pack_key in [
        ("h1-k128", "h1-k128.parquet", "h1"),
        ("np500-k128", "np500-k128.parquet", "np500"),
    ]:
        mol_stats = mol_stats_by_panel[pack_key]
        s31 = pl.read_parquet(V31_SCORES / score_name).rename(
            {"forward_v3_ll": "ll_v31", "mean_explained": "exp_v31"}
        )
        s4 = pl.read_parquet(V4_SCORES / score_name).select(
            "qid", "row", pl.col("forward_v3_ll").alias("ll_v4"), pl.col("mean_explained").alias("exp_v4")
        )
        sc = s31.join(s4, on=["qid", "row"], validate="1:1")
        rows = sc["row"].to_numpy()
        valid_r = (rows >= 0) & (rows < len(mol_stats["n_frags"]))
        nf = np.where(valid_r, mol_stats["n_frags"][np.clip(rows, 0, len(mol_stats["n_frags"]) - 1)], -1)
        na = np.where(valid_r, mol_stats["n_atoms"][np.clip(rows, 0, len(mol_stats["n_atoms"]) - 1)], -1)
        nform = np.where(valid_r, mol_stats["n_formulas"][np.clip(rows, 0, len(mol_stats["n_formulas"]) - 1)], -1)
        st = np.where(valid_r, mol_stats["status"][np.clip(rows, 0, len(mol_stats["status"]) - 1)], -1)
        sc = sc.with_columns(
            pl.Series("n_frags", nf),
            pl.Series("n_atoms", na),
            pl.Series("n_formulas", nform),
            pl.Series("status", st),
        )

        qp = q.filter(pl.col("panel") == panel_key)
        # Attach truth_ik14 from truth_key (first 14 chars) to find truth candidate row per query
        qp_map = {r["qid"]: r for r in qp.iter_rows(named=True)}
        per_q_diag = []
        for (qid,), grp in sc.group_by("qid"):
            meta = qp_map.get(qid)
            if meta is None:
                continue
            tk14 = str(meta["truth_key"])[:14]
            ll31 = grp["ll_v31"].to_numpy()
            ll4 = grp["ll_v4"].to_numpy()
            gnf = grp["n_frags"].to_numpy()
            gnform = grp["n_formulas"].to_numpy()
            gexp31 = grp["exp_v31"].to_numpy()
            gexp4 = grp["exp_v4"].to_numpy()
            gst = grp["status"].to_numpy()
            ik14 = grp["ik14"].to_numpy()

            is_t = ik14 == tk14
            t_nf = int(np.max(gnf[is_t])) if is_t.any() else -1
            t_st = int(np.max(gst[is_t])) if is_t.any() else -1
            t_ll31 = float(np.max(ll31[is_t])) if is_t.any() else float("nan")
            t_ll4 = float(np.max(ll4[is_t])) if is_t.any() else float("nan")
            t_exp4 = float(np.max(gexp4[is_t])) if is_t.any() else float("nan")
            best4 = int(np.argmax(ll4))
            best31 = int(np.argmax(ll31))
            r_nf4 = int(gnf[best4])
            r_exp4 = float(gexp4[best4])
            rank31 = int((ll31 > t_ll31).sum() + 1) if is_t.any() else -1
            rank4 = int((ll4 > t_ll4).sum() + 1) if is_t.any() else -1

            per_q_diag.append({
                "qid": qid,
                "mass": float(meta["mass"]),
                "mass_bin": mass_bin(float(meta["mass"])),
                "adduct_cls": classify_adduct(meta["adducts"]),
                "adducts": str(meta["adducts"]),
                "nn_tan": float(meta["nn_tanimoto"]) if meta["nn_tanimoto"] is not None else float("nan"),
                "n_keys": int(meta["n_keys"]),
                "rr_v31": float(meta["rr_v31"]),
                "rr_v4": float(meta["rr_v4"]),
                "delta_rr": float(meta["rr_v4"] - meta["rr_v31"]),
                "t_n_frags": t_nf,
                "frag_bin": frag_bin(t_nf) if t_nf >= 0 else "unk",
                "t_status": t_st,
                "rank31": rank31,
                "rank4": rank4,
                "top4_n_frags": r_nf4,
                "t_ll31": t_ll31,
                "t_ll4": t_ll4,
                "max_ll4": float(ll4[best4]),
                "max_ll31": float(ll31[best31]),
                "std_ll31": float(np.std(ll31)),
                "std_ll4": float(np.std(ll4)),
                "t_exp4": t_exp4,
                "top4_exp4": r_exp4,
                "rho_nf_v31": spearman_np(ll31, gnf),
                "rho_nf_v4": spearman_np(ll4, gnf),
                "rho_nform_v31": spearman_np(ll31, gnform),
                "rho_nform_v4": spearman_np(ll4, gnform),
                "rho_exp_v31": spearman_np(ll31, gexp31),
                "rho_exp_v4": spearman_np(ll4, gexp4),
            })
        df = pl.DataFrame(per_q_diag)
        print(f"\n--- {panel_key.upper()} (n={len(df)}) STRATIFIED BY MASS BIN ---")
        for mb in ("<350", "350-550", "550-650", ">=650"):
            sub = df.filter(pl.col("mass_bin") == mb)
            if not len(sub):
                continue
            print(
                f"  mass {mb:8s} n={len(sub):3d}: v31={sub['rr_v31'].mean():.4f} v4={sub['rr_v4'].mean():.4f} "
                f"delta={sub['delta_rr'].mean():+.4f} | med_t_frags={sub['t_n_frags'].median():.0f} "
                f"status1={(sub['t_status']==1).mean():.2f} | med_rho(ll,nfrags) v31={sub['rho_nf_v31'].drop_nans().median():+.3f} "
                f"v4={sub['rho_nf_v4'].drop_nans().median():+.3f} | med_rho(ll,nform) v31={sub['rho_nform_v31'].drop_nans().median():+.3f} "
                f"v4={sub['rho_nform_v4'].drop_nans().median():+.3f} | std(ll) v31={sub['std_ll31'].mean():.3f} v4={sub['std_ll4'].mean():.3f}"
            )

        print(f"\n--- {panel_key.upper()} STRATIFIED BY TRUTH FRAGMENT COUNT ---")
        for fb in ("<500", "500-1500", "1500-3000", ">=3000"):
            sub = df.filter(pl.col("frag_bin") == fb)
            if not len(sub):
                continue
            print(
                f"  frags {fb:10s} n={len(sub):3d}: v31={sub['rr_v31'].mean():.4f} v4={sub['rr_v4'].mean():.4f} "
                f"delta={sub['delta_rr'].mean():+.4f} | med_mass={sub['mass'].median():.0f} "
                f"status1={(sub['t_status']==1).mean():.2f} | med_rho(ll,nfrags) v31={sub['rho_nf_v31'].drop_nans().median():+.3f} "
                f"v4={sub['rho_nf_v4'].drop_nans().median():+.3f}"
            )

        print(f"\n--- {panel_key.upper()} STRATIFIED BY ADDUCT CLASS ---")
        for ac, sub in df.group_by("adduct_cls"):
            print(
                f"  adduct {ac[0]:14s} n={len(sub):3d}: v31={sub['rr_v31'].mean():.4f} v4={sub['rr_v4'].mean():.4f} "
                f"delta={sub['delta_rr'].mean():+.4f} | med_mass={sub['mass'].median():.0f}"
            )

        if panel_key == "h1-k128":
            heavy = df.filter(pl.col("mass") >= 550)
            print(f"\n--- H1 HEAVY (>=550 Da, n={len(heavy)}) BY STATUS & ADDUCT ---")
            for st_val in (0, 1):
                sub = heavy.filter(pl.col("t_status") == st_val)
                if len(sub):
                    print(
                        f"  status={st_val} n={len(sub):2d}: v31={sub['rr_v31'].mean():.4f} v4={sub['rr_v4'].mean():.4f} "
                        f"delta={sub['delta_rr'].mean():+.4f} | med_frags={sub['t_n_frags'].median():.0f}"
                    )
            for ac, sub in heavy.group_by("adduct_cls"):
                print(
                    f"  heavy adduct {ac[0]:14s} n={len(sub):2d}: v31={sub['rr_v31'].mean():.4f} v4={sub['rr_v4'].mean():.4f} "
                    f"delta={sub['delta_rr'].mean():+.4f}"
                )
            print("\n--- TOP 10 H1 HEAVY LOSSES (v4 < v3.1) ---")
            for r in heavy.sort("delta_rr").head(10).iter_rows(named=True):
                print(
                    f"  qid={r['qid']} m={r['mass']:.0f} add={r['adducts'][:20]:20s} frags={r['t_n_frags']:4d} st={r['t_status']} "
                    f"rank {r['rank31']:3d}->{r['rank4']:3d} rr {r['rr_v31']:.3f}->{r['rr_v4']:.3f} ({r['delta_rr']:+.3f}) "
                    f"top4_frags={r['top4_n_frags']:4d} t_exp={r['t_exp4']:.3f} top4_exp={r['top4_exp4']:.3f}"
                )
            print("\n--- TOP 8 H1 HEAVY WINS (v4 > v3.1) ---")
            for r in heavy.sort("delta_rr", descending=True).head(8).iter_rows(named=True):
                print(
                    f"  qid={r['qid']} m={r['mass']:.0f} add={r['adducts'][:20]:20s} frags={r['t_n_frags']:4d} st={r['t_status']} "
                    f"rank {r['rank31']:3d}->{r['rank4']:3d} rr {r['rr_v31']:.3f}->{r['rr_v4']:.3f} ({r['delta_rr']:+.3f}) "
                    f"top4_frags={r['top4_n_frags']:4d}"
                )
        else:
            # NP500 miss anatomy
            misses = df.filter(pl.col("rank4") > 1)
            print(f"\n--- NP500 MISS ANATOMY (rank4 > 1: {len(misses)}/{len(df)} = {len(misses)/len(df):.1%}) ---")
            print(
                f"  rank4 in 2..3: {len(misses.filter(pl.col('rank4')<=3))} | "
                f"4..10: {len(misses.filter((pl.col('rank4')>=4)&(pl.col('rank4')<=10)))} | "
                f">10: {len(misses.filter(pl.col('rank4')>10))}"
            )
            print(
                f"  among misses: truth_exp4={misses['t_exp4'].mean():.4f} vs top1_exp4={misses['top4_exp4'].mean():.4f} "
                f"(diff={(misses['t_exp4']-misses['top4_exp4']).mean():+.4f}) | "
                f"truth_frags={misses['t_n_frags'].median():.0f} vs top1_frags={misses['top4_n_frags'].median():.0f} | "
                f"margin_gap(max-truth) med={(misses['max_ll4']-misses['t_ll4']).median():.3f} nats"
            )
            for tb_name, cond in [
                ("tan<0.5", pl.col("nn_tan") < 0.5),
                ("0.5-0.7", (pl.col("nn_tan") >= 0.5) & (pl.col("nn_tan") < 0.7)),
                (">=0.7", pl.col("nn_tan") >= 0.7),
            ]:
                sub = df.filter(cond)
                if len(sub):
                    print(
                        f"  NP500 {tb_name:8s} n={len(sub):3d}: v31={sub['rr_v31'].mean():.4f} v4={sub['rr_v4'].mean():.4f} "
                        f"delta={sub['delta_rr'].mean():+.4f}"
                    )


def section_w1_gap(mol_stats: dict[str, np.ndarray]):
    print("\n" + "=" * 90)
    print("SECTION 2: W1 CLEAN (1,548) & W1 NP (143) REMAINING GAP vs LEGACY FWD-V2")
    print("=" * 90)
    v31_pairs = pl.read_parquet(V31_REPORT / "pair_margins.parquet")
    v4_pairs = pl.read_parquet(V4_REPORT / "pair_margins.parquet")
    pairs = v31_pairs.join(
        v4_pairs.select("panel", "qid", "truth_key", "rival_key", pl.col("forward_v3_ll").alias("v4")),
        on=["panel", "qid", "truth_key", "rival_key"],
        validate="1:1",
    )
    w1 = pairs.filter(pl.col("panel") == "w1", pl.col("both_endpoint_clean"))

    t_rows = w1["truth_row"].to_numpy()
    r_rows = w1["rival_row"].to_numpy()
    n_max = len(mol_stats["n_frags"]) - 1
    t_nf = mol_stats["n_frags"][np.clip(t_rows, 0, n_max)]
    r_nf = mol_stats["n_frags"][np.clip(r_rows, 0, n_max)]
    t_na = mol_stats["n_atoms"][np.clip(t_rows, 0, n_max)]
    w1 = w1.with_columns(
        pl.Series("t_n_frags", t_nf),
        pl.Series("r_n_frags", r_nf),
        pl.Series("t_n_atoms", t_na),
        pl.Series("mass_bin", [mass_bin(float(m)) for m in w1["mass"].to_list()]),
        pl.Series("frag_bin", [frag_bin(int(n)) for n in t_nf]),
        pl.Series("adduct_cls", [classify_adduct(a) for a in w1["adducts"].to_list()]),
    )

    def show_slice(label: str, sub: pl.DataFrame):
        if not len(sub):
            return
        w31 = wins(sub[fit_eval.LL].to_numpy())
        w4 = wins(sub["v4"].to_numpy())
        wv2 = wins(sub[LEGACY].to_numpy())
        fam = sub["family_component"].to_numpy()
        d_v4_v31 = paired(w4 - w31, fam)
        d_v4_v2 = paired(w4 - wv2, fam)
        print(
            f"  {label:24s} n={len(sub):4d}: v31={w31.mean():.4f}  v4={w4.mean():.4f}  v2={wv2.mean():.4f} | "
            f"v4-v31={d_v4_v31['delta']:+.4f}  v4-v2={d_v4_v2['delta']:+.4f} [{d_v4_v2['ci95'][0]:+.4f},{d_v4_v2['ci95'][1]:+.4f}]"
        )

    print("--- By Pool ---")
    for pool in ("np", "pub", "e180"):
        show_slice(f"pool={pool}", w1.filter(pl.col("pool") == pool))
    print("--- By Mass Bin ---")
    for mb in ("<350", "350-550", "550-650", ">=650"):
        show_slice(f"mass={mb}", w1.filter(pl.col("mass_bin") == mb))
    print("--- By Truth Frag Count ---")
    for fb in ("<500", "500-1500", "1500-3000", ">=3000"):
        show_slice(f"frags={fb}", w1.filter(pl.col("frag_bin") == fb))
    print("--- By Adduct Class ---")
    for ac in ("[M+H]+", "[M-H]-", "both_M+H_M-H", "Na+_only", "Na+_mixed", "Cl-", "other"):
        show_slice(f"add={ac}", w1.filter(pl.col("adduct_cls") == ac))
    print("--- By Scan Count ---")
    show_slice("n_scans == 1", w1.filter(pl.col("n_scans") == 1))
    show_slice("n_scans 2..3", w1.filter((pl.col("n_scans") >= 2) & (pl.col("n_scans") <= 3)))
    show_slice("n_scans >= 4", w1.filter(pl.col("n_scans") >= 4))
    print("--- By Physics Case ---")
    for pc, sub in w1.group_by("physics_case"):
        show_slice(f"case={pc[0]}", sub)
    print("--- By Truth vs Rival Frag-Count Sign ---")
    show_slice("t_frags > r_frags", w1.filter(pl.col("t_n_frags") > pl.col("r_n_frags")))
    show_slice("t_frags == r_frags", w1.filter(pl.col("t_n_frags") == pl.col("r_n_frags")))
    show_slice("t_frags < r_frags", w1.filter(pl.col("t_n_frags") < pl.col("r_n_frags")))
    print("--- By Truth vs Rival Edge-Count Sign (support vs intensity!) ---")
    w1 = w1.with_columns(
        pl.col("truth_edge_counts").list.sum().alias("t_edges"),
        pl.col("rival_edge_counts").list.sum().alias("r_edges"),
    )
    show_slice("t_edges > r_edges", w1.filter(pl.col("t_edges") > pl.col("r_edges")))
    show_slice("t_edges == r_edges", w1.filter(pl.col("t_edges") == pl.col("r_edges")))
    show_slice("t_edges < r_edges", w1.filter(pl.col("t_edges") < pl.col("r_edges")))
    print("--- By Truth Fit Scans (Rarity / Under-training!) ---")
    show_slice("truth_fit_scans == 0", w1.filter(pl.col("truth_fit_scans") == 0))
    show_slice("truth_fit_scans > 0", w1.filter(pl.col("truth_fit_scans") > 0))
    print("--- W1 NP (143) by Mass & Adduct ---")
    w1_np = w1.filter(pl.col("pool") == "np")
    for mb in ("<350", "350-550", "550-650", ">=650"):
        show_slice(f"NP mass={mb}", w1_np.filter(pl.col("mass_bin") == mb))
    for ac in ("[M+H]+", "[M-H]-", "both_M+H_M-H", "Na+_only", "Na+_mixed", "Cl-", "other"):
        show_slice(f"NP add={ac}", w1_np.filter(pl.col("adduct_cls") == ac))


def section_cascade_physics_weights_and_entropy():
    print("\n" + "=" * 90)
    print("SECTION 3: FragmentCascadeBlock WEIGHT NORMS & LIGHT vs HEAVY ATTENTION-ENTROPY AUTOPSY")
    print("=" * 90)
    saved = torch.load(V4_CKPT, map_location="cpu", weights_only=True)
    cfg = ForwardConfig(**saved["config"]["model"])
    net = ForwardModel(cfg).eval()
    net.load_state_dict(saved["weights"], strict=True)
    d = cfg.d_pair

    for li, blk in enumerate(net.frag_set):
        print(f"\n--- Layer {li} weight norms ---")
        w_loc = blk.local_in.weight.detach().float()
        print(
            f"  local_in slices (RMS): h={w_loc[:, :d].pow(2).mean().sqrt():.4f}, "
            f"h_comp={w_loc[:, d:2*d].pow(2).mean().sqrt():.4f}, "
            f"h_iso={w_loc[:, 2*d:3*d].pow(2).mean().sqrt():.4f}, "
            f"struct8={w_loc[:, 3*d:].pow(2).mean().sqrt():.4f} | "
            f"local_out RMS={blk.local_out.weight.detach().float().pow(2).mean().sqrt():.4f}"
        )
        gq = blk.geo_q.weight.detach().float()
        gk = blk.geo_k.weight.detach().float()
        print(
            f"  geo_q slices (RMS): u*0.25={gq[:, :32].pow(2).mean().sqrt():.4f}, "
            f"u/n_in={gq[:, 32:64].pow(2).mean().sqrt():.4f}, "
            f"struct8={gq[:, 64:].pow(2).mean().sqrt():.4f}"
        )
        print(
            f"  geo_k slices (RMS): u*0.25={gk[:, :32].pow(2).mean().sqrt():.4f}, "
            f"u/n_in={gk[:, 32:64].pow(2).mean().sqrt():.4f}, "
            f"struct8={gk[:, 64:].pow(2).mean().sqrt():.4f}"
        )
        print(
            f"  qkv RMS={blk.qkv.weight.detach().float().pow(2).mean().sqrt():.4f}, "
            f"attn_out RMS={blk.out.weight.detach().float().pow(2).mean().sqrt():.4f}, "
            f"ffn0 RMS={blk.ffn[0].weight.detach().float().pow(2).mean().sqrt():.4f}, "
            f"ffn2 RMS={blk.ffn[2].weight.detach().float().pow(2).mean().sqrt():.4f}"
        )
        print(f"  struct8 per-feature RMS in local_in: {[round(float(w_loc[:, 3*d+i].pow(2).mean().sqrt()), 4) for i in range(8)]}")

    # Load real staged H1 batches and sample light (<500), medium (500-1500), and heavy (>=2000) molecules!
    manifest = json.loads((H1_STAGE / "manifest.json").read_text())
    shapes = tuple(OmniShape(**s) for s in manifest["shapes"])
    with np.load(H1_STAGE / "index.npz", allow_pickle=False) as ix:
        steps = Steps(H1_STAGE, 0, len(ix["bucket"]), ix["offsets"], ix["bucket"], ix["sizes"])

    # Scan up to 40 batches to collect molecules across size bins (no need to run whole batch through attention,
    # we run fragment_states on 8 diverse batches that contain light, medium, and heavy molecules!)
    buckets_seen = {"light": [], "med": [], "heavy": []}
    picked_batches = []
    for idx in range(0, len(steps.bucket), max(1, len(steps.bucket) // 60)):
        b = int(steps.bucket[idx])
        sh = shapes[b]
        buf = steps.load(idx, int(steps.nbytes[idx]))
        v = sh.views(buf)
        n_mols = int(v["n"][0])
        nf = v["m_frags"][:n_mols].numpy()
        has_h = (nf >= 2000).any()
        has_l = ((nf >= 80) & (nf < 450)).any()
        if (has_h and len(buckets_seen["heavy"]) < 10) or (has_l and len(buckets_seen["light"]) < 10):
            picked_batches.append((idx, b, sh, buf))
        if len(picked_batches) >= 12:
            break

    print(f"\nRunning exact CPU FragmentCascadeBlock forward on {len(picked_batches)} real H1 staged batches...")
    stats = {k: [] for k in ("light(<500)", "med(500-1500)", "heavy(>=2000)")}
    with torch.no_grad():
        for _, _, sh, buf in picked_batches:
            v = sh.views(buf)
            batch, _ = expand(v, sh)
            indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
            frag, glob = net.fragment_states(indexed)
            x0 = net.frag_proj(frag).float()
            fm, lo, hi = indexed["frag_mol"], indexed["frag_lo"], indexed["frag_hi"]
            chunk_len = lo.shape[0] // indexed["chunk_row"].shape[0]
            ctx = CascadeContext.build(
                fm, lo, hi, indexed["mol_atoms"], indexed["frag_formula"], indexed["frag_cuts"],
                chunk_len, glob.shape[0], indexed["formula_vec"].shape[0], net.cascade_byte_table,
            )
            n_mols = int(v["n"][0])
            nf_arr = v["m_frags"][:n_mols].numpy()
            # Collect per-molecule indices for sampled molecules (cap at 4 mols per batch to keep CPU fast!)
            x = x0.clone()
            mol_ids = []
            for m in range(n_mols):
                nf_m = int(nf_arr[m])
                if nf_m >= 2000 and len(stats["heavy(>=2000)"]) < 15:
                    mol_ids.append((m, nf_m, "heavy(>=2000)"))
                elif 500 <= nf_m < 1500 and len(stats["med(500-1500)"]) < 15:
                    mol_ids.append((m, nf_m, "med(500-1500)"))
                elif 80 <= nf_m < 450 and len(stats["light(<500)"]) < 15:
                    mol_ids.append((m, nf_m, "light(<500)"))
                if len(mol_ids) >= 6:
                    break
            if not mol_ids:
                continue

            # Measure Layer 0 & Layer 1 per-molecule exact attention entropy, relation weights, and residual ratios!
            for m, nf_m, bname in mol_ids:
                sl_mask = (fm == m) & ctx.valid
                idx_m = torch.nonzero(sl_mask, as_tuple=False)[:, 0]
                if len(idx_m) < 20:
                    continue
                xm = x0[idx_m]  # (Nm, d)
                lo_m, hi_m = lo[idx_m], hi[idx_m]
                form_m = ctx.formula[idx_m]
                comp_m = ctx.comp_idx[idx_m]
                has_comp_m = ctx.has_comp[idx_m]
                struct_m = ctx.struct_feat[idx_m]
                geo_m = ctx.geo_feat[idx_m]
                # Map global comp_idx to local idx inside molecule
                glob_to_loc = torch.full((lo.shape[0],), -1, dtype=torch.long)
                glob_to_loc[idx_m] = torch.arange(len(idx_m))
                loc_comp = glob_to_loc[comp_m].clamp(min=0)

                # Subsample up to 128 query fragments from this molecule to compute exact attention over ALL Nm keys!
                Nm = len(idx_m)
                q_sel = torch.linspace(0, Nm - 1, min(128, Nm)).long()
                # Exact relation matrix for (q_sel, all keys):
                q_lo, q_hi = lo_m[q_sel][:, None], hi_m[q_sel][:, None]
                k_lo, k_hi = lo_m[None, :], hi_m[None, :]
                inter_lo, inter_hi = q_lo & k_lo, q_hi & k_hi
                has_inter = (inter_lo != 0) | (inter_hi != 0)
                is_self = q_sel[:, None] == torch.arange(Nm)[None, :]
                is_child = (~is_self) & (inter_lo == k_lo) & (inter_hi == k_hi)
                is_parent = (~is_self) & (inter_lo == q_lo) & (inter_hi == q_hi)
                is_comp = (loc_comp[q_sel][:, None] == torch.arange(Nm)[None, :]) & has_comp_m[q_sel][:, None]
                is_iso = (~is_self) & (form_m[q_sel][:, None] == form_m[None, :])
                is_disj = ~has_inter & (~is_comp)

                # Run Layer 0 exact on this molecule
                blk = net.frag_set[0]
                H, hd = blk.heads, d // blk.heads
                h = blk.ln1(xm)
                h_comp = h[loc_comp] * has_comp_m[:, None].float()
                # Exact isomer mean inside molecule
                uniq_f, inv_f = torch.unique(form_m, return_inverse=True)
                fsum = torch.zeros(len(uniq_f), d).index_add_(0, inv_f, h)
                fcnt = torch.zeros(len(uniq_f)).index_add_(0, inv_f, torch.ones(Nm))
                ocnt = (fcnt[inv_f] - 1.0).clamp(min=0.0)
                h_iso = torch.where((ocnt > 0.5)[:, None], (fsum[inv_f] - h) / ocnt.clamp(min=1.0)[:, None], 0.0)
                d_local = blk.local_out(F.gelu(blk.local_in(torch.cat((h, h_comp, h_iso, struct_m), dim=-1))))
                x1 = xm + d_local

                h2 = blk.ln2(x1)
                qkv = blk.qkv(h2).view(Nm, 3, H, hd)
                q_all, k_all, v_all = qkv[:, 0], qkv[:, 1], qkv[:, 2]
                dq = blk.geo_q(geo_m).view(Nm, H, hd)
                dk = blk.geo_k(geo_m).view(Nm, H, hd)
                q_pre = q_all + dq
                k_pre = k_all + dk
                q_n = F.rms_norm(q_pre, (hd,)) if blk.qk_norm else q_pre
                k_n = F.rms_norm(k_pre, (hd,)) if blk.qk_norm else k_pre

                # Compute exact attention scores for q_sel -> all Nm keys: (H, Qs, Nm)
                scores = torch.einsum("qhd,khd->hqk", q_n[q_sel], k_n) / math.sqrt(hd)
                probs = torch.softmax(scores, dim=-1)
                ent = -(probs * torch.log(probs.clamp(min=1e-12))).sum(-1)  # (H, Qs)
                norm_ent = ent / math.log(Nm)
                eff_n = torch.exp(ent)
                top5 = torch.topk(probs, min(5, Nm), dim=-1).values.sum(-1)
                top1 = probs.max(dim=-1).values
                logit_span = scores.max(dim=-1).values - scores.median(dim=-1).values
                a_out = torch.einsum("hqk,khd->qhd", probs, v_all).reshape(len(q_sel), d)
                d_attn = blk.out(a_out)
                d_ffn = blk.ffn(blk.ln3(x1[q_sel] + d_attn))

                # Measure geo vs content norm ratio before QK-norm!
                geo_q_ratio = (dq.norm(dim=-1) / q_all.norm(dim=-1).clamp(min=1e-6)).mean().item()
                geo_k_ratio = (dk.norm(dim=-1) / k_all.norm(dim=-1).clamp(min=1e-6)).mean().item()

                stats[bname].append({
                    "Nm": Nm,
                    "x_norm": xm[q_sel].norm(dim=-1).mean().item(),
                    "local_ratio": (d_local[q_sel].norm(dim=-1) / xm[q_sel].norm(dim=-1)).mean().item(),
                    "attn_ratio": (d_attn.norm(dim=-1) / xm[q_sel].norm(dim=-1)).mean().item(),
                    "ffn_ratio": (d_ffn.norm(dim=-1) / xm[q_sel].norm(dim=-1)).mean().item(),
                    "geo_q_ratio": geo_q_ratio,
                    "geo_k_ratio": geo_k_ratio,
                    "logit_span": logit_span.mean().item(),
                    "ent_nats": ent.mean().item(),
                    "norm_ent": norm_ent.mean().item(),
                    "eff_support": eff_n.mean().item(),
                    "top1_mass": top1.mean().item(),
                    "top5_mass": top5.mean().item(),
                    "w_self": (probs * is_self[None]).sum(-1).mean().item(),
                    "w_comp": (probs * is_comp[None]).sum(-1).mean().item(),
                    "w_iso": (probs * is_iso[None]).sum(-1).mean().item(),
                    "w_child": (probs * is_child[None]).sum(-1).mean().item(),
                    "w_parent": (probs * is_parent[None]).sum(-1).mean().item(),
                    "w_disj": (probs * is_disj[None]).sum(-1).mean().item(),
                    "has_comp_frac": has_comp_m.float().mean().item(),
                })

    print("\n--- LAYER 0 EXACT RESIDUAL & ATTENTION-ENTROPY SUMMARY BY MOLECULE SIZE ---")
    for bname, rows in stats.items():
        if not rows:
            print(f"  {bname}: no molecules sampled")
            continue
        m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        print(f"\n  [{bname}] n_mols={len(rows)}, mean_Nm={m['Nm']:.0f}, has_comp_frac={m['has_comp_frac']:.3f}:")
        print(
            f"    residual ratios (vs ||x||): local={m['local_ratio']:.3f}, attn={m['attn_ratio']:.3f}, "
            f"ffn={m['ffn_ratio']:.3f} | geo/content norm: q={m['geo_q_ratio']:.3f}, k={m['geo_k_ratio']:.3f}"
        )
        print(
            f"    softmax stats: logit_span(max-med)={m['logit_span']:.2f}, H={m['ent_nats']:.2f} nats, "
            f"H/log(N)={m['norm_ent']:.3f}, eff_support=exp(H)={m['eff_support']:.1f}, "
            f"top1={m['top1_mass']:.4f}, top5={m['top5_mass']:.4f}"
        )
        print(
            f"    attention mass by relation: self={m['w_self']:.4f}, comp={m['w_comp']:.4f}, iso={m['w_iso']:.4f}, "
            f"child={m['w_child']:.4f}, parent={m['w_parent']:.4f}, disj={m['w_disj']:.4f}"
        )


def main():
    with usage.Scope() as scope:
        mol_stats_by_panel = {k: load_mol_stats(p) for k, p in PACKED_DIRS.items()}
        section_h1_and_candidate_bias(mol_stats_by_panel)
        section_w1_gap(mol_stats_by_panel["w1"])
        section_cascade_physics_weights_and_entropy()
    print("\n--- USAGE ---")
    print(json.dumps(scope.report(), indent=2))


if __name__ == "__main__":
    main()
