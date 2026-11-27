"""Zero-GPU CPU audit: separate legacy exposure from real physics gaps on W1 >=650 Da and W1 Pub."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from casmi import usage
from scripts.frag_physics.roster import WIDE, Inputs, read
from scripts.fwd_cascade.autopsy import PACKED_DIRS, load_mol_stats, mass_bin
from scripts.fwd_gap.analyze import LEGACY, LL, wins
from scripts.fwd_gap.corpus_density import gather_bits, keys, load_corpora, neighbours
from scripts.iso_unified.evaluate import paired

ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = ROOT / "data"
AUTOPSY = DATA / "tmp/codex_fwd_gap_20261126/autopsy"
REPORTS = {
    "v3.1": DATA / "tmp/forward_v31_20261126/peak-mono-report",
    "v4.0": DATA / "tmp/codex_fwd_cascade_20261127/held-report",
    "v4.2": DATA / "tmp/codex_fwd_v42_physics_20261127/held-report",
    "v4.3": DATA / "tmp/codex_fwd_v43_ssmax_asym_20261127/held-report",
}
SCORES = {
    "v3.1": DATA / "tmp/forward_v31_20261126/peak-mono-scores",
    "v4.0": DATA / "tmp/codex_fwd_cascade_20261127/held-scores",
}


def held_draws_all_w1(data: Path, pairs: pl.DataFrame, roster: dict, inputs: Inputs) -> pl.DataFrame:
    """Exact held drawings for all 1,548 clean W1 pairs (truth + rival)."""
    stage = data / WIDE / "w1-input"
    manifest_path = stage / "input.json"
    manifest = read(inputs.bind(manifest_path, roster["inputs"][str(manifest_path.resolve())]))

    def opened(name: str):
        entry = manifest["tables"][name]
        return pl.scan_parquet(inputs.bind(stage / entry["path"], entry["digest"]))

    endpoints = pl.concat([
        pairs.select(
            "bag_id", "qid",
            row=f"{role}_row", ik14=f"{role}_ik14", key=f"{role}_key",
            other_key=f"{other}_key", role=pl.lit(role),
        )
        for role, other in (("truth", "rival"), ("rival", "truth"))
    ])
    names = opened("drawings").filter(pl.col("row").is_in(endpoints["row"].implode())).collect()
    frame = endpoints.join(names, on="row", validate="m:1", maintain_order="left")
    if len(frame) != len(endpoints) or frame["smiles"].null_count():
        raise ValueError("missing exact held W1 drawing")
    return frame


def pct_ci(a: np.ndarray, b: np.ndarray, fam: np.ndarray) -> str:
    d = paired(a - b, fam)
    if d["ci95"] is None:
        return f"{d['delta']*100:+6.2f}pp [  n/a ,   n/a ]"
    return f"{d['delta']*100:+6.2f}pp [{d['ci95'][0]*100:+6.2f}, {d['ci95'][1]*100:+6.2f}]"


def show_row(label: str, sub: pl.DataFrame) -> None:
    if len(sub) == 0:
        return
    fam = sub["family_component"].to_numpy()
    w_v2 = wins(sub[LEGACY].to_numpy())
    w_31 = wins(sub[LL].to_numpy())
    w_40 = wins(sub["ll_v40"].to_numpy())
    w_42 = wins(sub["ll_v42"].to_numpy())
    w_43 = wins(sub["ll_v43"].to_numpy())
    print(
        f"  {label:30s} n={len(sub):4d} | "
        f"v2={w_v2.mean()*100:6.2f}% v3.1={w_31.mean()*100:6.2f}% v4.0={w_40.mean()*100:6.2f}% "
        f"v4.2={w_42.mean()*100:6.2f}% v4.3={w_43.mean()*100:6.2f}% | "
        f"v2-v4.0: {pct_ci(w_v2, w_40, fam)}"
    )


def main() -> None:
    os.environ.setdefault(
        "CASMI_FILE_IDENTITY_REBIND",
        str(DATA / "tmp/codex_fwd_cascade_20261127/device-rebind.json"),
    )
    with usage.Scope() as scope:
        inputs = Inputs()
        ap = pl.read_parquet(AUTOPSY / "pairs.parquet").filter(pl.col("scope") == "W1_both_cleared").sort("bag_id")
        assert len(ap) == 1548, f"expected 1548 W1 clean pairs, got {len(ap)}"

        # Join v4.0, v4.2, v4.3 pair margins onto the exact 1,548 W1 clean roster
        join_keys = ["qid", "truth_row", "rival_row"]
        for tag, rname in [("v40", "v4.0"), ("v42", "v4.2"), ("v43", "v4.3")]:
            sub = pl.read_parquet(REPORTS[rname] / "pair_margins.parquet").filter(pl.col("panel") == "w1").select(
                [*join_keys, pl.col("forward_v3_ll").alias(f"ll_{tag}")]
            )
            ap = ap.join(sub, on=join_keys, how="inner", validate="1:1")
        assert len(ap) == 1548

        # Also join v4.0 & v3.1 mean_explained for truth & rival
        for tag, sname in [("v31", "v3.1"), ("v40", "v4.0")]:
            sc = pl.read_parquet(SCORES[sname] / "w1.parquet").select(["qid", "row", "mean_explained", "forward_v3_ll"])
            ap = ap.join(
                sc.rename({"row": "truth_row", "mean_explained": f"t_exp_{tag}", "forward_v3_ll": f"t_ll_{tag}"}),
                on=["qid", "truth_row"], how="left", validate="m:1",
            ).join(
                sc.rename({"row": "rival_row", "mean_explained": f"r_exp_{tag}", "forward_v3_ll": f"r_ll_{tag}"}),
                on=["qid", "rival_row"], how="left", validate="m:1",
            )

        # Add packed mol stats (n_frags, n_atoms) for truth and rival
        ms_w1 = load_mol_stats(ROOT / PACKED_DIRS["w1"])
        t_rows = ap["truth_row"].to_numpy()
        r_rows = ap["rival_row"].to_numpy()
        ap = ap.with_columns(
            pl.Series("mbin", [mass_bin(float(m)) for m in ap["mass"].to_list()]),
            pl.Series("t_nfrags", ms_w1["n_frags"][t_rows]),
            pl.Series("r_nfrags", ms_w1["n_frags"][r_rows]),
            pl.Series("t_natoms", ms_w1["n_atoms"][t_rows]),
            pl.Series("r_natoms", ms_w1["n_atoms"][r_rows]),
        )

        # ------------------------------------------------------------------
        # 1. TRAINING CORPUS MASS/SIZE CENSUS: Fwd-v2 (263,236) vs V4 (240,400)
        # ------------------------------------------------------------------
        print("=" * 100)
        print("SECTION 1: TRAINING CORPUS INVENTORY & EXACT MORGAN-r2-2048 PROXIMITY ON ALL 1,548 W1 CLEAN PAIRS")
        print("=" * 100)
        inventory, roster = load_corpora(DATA, inputs)
        corpus_meta = pl.read_parquet(DATA / "corpus/structures.parquet", columns=["mol_id", "mass", "formula"])
        inv_m = inventory.join(corpus_meta, on="mol_id", how="left")
        # Scan counts per owner in Fwd-v2 (all training splits) vs V4 epoch
        v4_roster = np.load(DATA / "tmp/path_ion_full_20261126/epoch/roster.npy", mmap_mode="r")
        scan_meta = pl.read_parquet(DATA / "corpus/spectra_store/meta.parquet")
        v4_mol_ids = scan_meta["mol_id"].to_numpy()[v4_roster[:, 1]]
        v4_scan_cnt = np.bincount(v4_mol_ids, minlength=len(inv_m))
        inv_m = inv_m.with_columns(pl.Series("v4_scans", v4_scan_cnt))

        print("\nTraining owner counts by neutral mass band (Fwd-v2 263,236 vs V4 240,400):")
        for lo, hi, lbl in [(0, 350, "<350"), (350, 550, "350-550"), (550, 650, "550-650"), (650, 99999, ">=650")]:
            sub = inv_m.filter((pl.col("mass") >= lo) & (pl.col("mass") < hi))
            n_old = int(sub["old"].sum())
            n_new = int(sub["new"].sum())
            n_only = int((sub["old"] & ~sub["new"]).sum())
            v4_sc = int(sub.filter(pl.col("new"))["v4_scans"].sum())
            print(
                f"  {lbl:8s}: v2_owners={n_old:6d}  v4_owners={n_new:6d}  "
                f"v2_only_embargoed={n_only:5d} ({n_only/max(n_old,1)*100:5.2f}%)  v4_scans={v4_sc:7d}"
            )

        # Compute exact Morgan r2/2048 nearest-neighbor Tanimoto across ALL 1,548 W1 clean pairs (3,096 endpoints)
        held = held_draws_all_w1(DATA, ap, roster, inputs)
        qbits_arr, rbits_arr, labels, lanes, fp_src = gather_bits(DATA, inventory, held, inputs)
        # Note: gather_bits returns (query, ref, labels, lanes, source)
        query, ref = qbits_arr, rbits_arr
        qpop = np.array([sum(int(w).bit_count() for w in row) for row in query], dtype=np.int64)
        rpop = np.array([sum(int(w).bit_count() for w in row) for row in ref], dtype=np.int64)
        leg_k, cor_k, q_k, o_k = keys(labels, held)
        # lanes: 0=v2, 1=v31(actual), 2=v31_same_spelling, 3=v2_only_owner
        cuts = np.array([0.60, 0.70, 0.80, 0.90], dtype=np.float64)
        best, nearest, counts, excluded = neighbours(
            query, ref, qpop, rpop, labels["mol_id"].to_numpy(), lanes, leg_k, cor_k, q_k, o_k, cuts
        )
        n_pairs = len(ap)
        # held has first n_pairs = truth, next n_pairs = rival
        t_v2_nn = best[:n_pairs, 0]
        t_v4_nn = best[:n_pairs, 1]
        t_v4_same_nn = best[:n_pairs, 2]
        r_v2_nn = best[n_pairs:, 0]
        r_v4_nn = best[n_pairs:, 1]
        t_v2_c70 = counts[:n_pairs, 0, 1]
        t_v4_c70 = counts[:n_pairs, 1, 1]
        t_v2_c90 = counts[:n_pairs, 0, 3]
        t_v4_c90 = counts[:n_pairs, 1, 3]
        t_ex_v2 = excluded[:n_pairs, 0]
        t_ex_v4 = excluded[:n_pairs, 1]

        ap = ap.with_columns(
            pl.Series("t_v2_nn", t_v2_nn),
            pl.Series("t_v4_nn", t_v4_nn),
            pl.Series("t_v4_same_nn", t_v4_same_nn),
            pl.Series("r_v2_nn", r_v2_nn),
            pl.Series("r_v4_nn", r_v4_nn),
            pl.Series("t_nn_adv", t_v2_nn - t_v4_nn),
            pl.Series("rel_nn_adv", (t_v2_nn - t_v4_nn) - (r_v2_nn - r_v4_nn)),
            pl.Series("t_v2_c70", t_v2_c70),
            pl.Series("t_v4_c70", t_v4_c70),
            pl.Series("t_v2_c90", t_v2_c90),
            pl.Series("t_v4_c90", t_v4_c90),
            pl.Series("t_ex_v2", t_ex_v2),
            pl.Series("t_ex_v4", t_ex_v4),
        )

        print(f"\nExact key-excluded hits in ref (should be 0 for clean W1): v2={int(t_ex_v2.sum())}, v4={int(t_ex_v4.sum())}")
        print("\nNearest-train Tanimoto coverage by W1 slice (Fwd-v2 vs V4 actual vs V4 same-spelling):")
        print(f"  {'slice':16s} {'n':>5s} | {'v2_tNN':>7s} {'v4_tNN':>7s} {'diff':>7s} | {'v2>=.80':>7s} {'v4>=.80':>7s} | {'v2>=.90':>7s} {'v4>=.90':>7s} | {'v2_c70':>6s} {'v4_c70':>6s}")
        slices = [
            ("ALL W1 clean", ap),
            ("mbin <350", ap.filter(pl.col("mbin") == "<350")),
            ("mbin 350-550", ap.filter(pl.col("mbin") == "350-550")),
            ("mbin 550-650", ap.filter(pl.col("mbin") == "550-650")),
            ("mbin >=650", ap.filter(pl.col("mbin") == ">=650")),
            ("pool np", ap.filter(pl.col("pool") == "np")),
            ("pool pub", ap.filter(pl.col("pool") == "pub")),
            ("pool e180", ap.filter(pl.col("pool") == "e180")),
            ("pub & >=650", ap.filter((pl.col("pool") == "pub") & (pl.col("mbin") == ">=650"))),
            ("np & >=650", ap.filter((pl.col("pool") == "np") & (pl.col("mbin") == ">=650"))),
            ("e180 & >=650", ap.filter((pl.col("pool") == "e180") & (pl.col("mbin") == ">=650"))),
        ]
        for lbl, s in slices:
            if len(s) == 0:
                continue
            v2m = s["t_v2_nn"].mean()
            v4m = s["t_v4_nn"].mean()
            print(
                f"  {lbl:16s} {len(s):5d} | {v2m:7.4f} {v4m:7.4f} {v2m-v4m:+7.4f} | "
                f"{(s['t_v2_nn']>=0.80).mean()*100:6.1f}% {(s['t_v4_nn']>=0.80).mean()*100:6.1f}% | "
                f"{(s['t_v2_nn']>=0.90).mean()*100:6.1f}% {(s['t_v4_nn']>=0.90).mean()*100:6.1f}% | "
                f"{s['t_v2_c70'].mean():6.2f} {s['t_v4_c70'].mean():6.2f}"
            )

        # Stratify win gaps by Tanimoto exposure advantage on W1 >=650 Da, W1 Pub, and ALL W1 clean!
        for focus_name, focus in [
            ("W1 >=650 Da (n=126)", ap.filter(pl.col("mbin") == ">=650")),
            ("W1 Pub (n=851)", ap.filter(pl.col("pool") == "pub")),
            ("W1 ALL clean (n=1548)", ap),
        ]:
            print(f"\n--- EXPOSURE STRATIFICATION ON {focus_name} ---")
            show_row("ALL", focus)
            print("  By truth nearest-neighbor advantage (t_v2_nn - t_v4_nn):")
            show_row("  v2_adv > +0.05", focus.filter(pl.col("t_nn_adv") > 0.05))
            show_row("  v2_adv (+0.005..+0.05]", focus.filter((pl.col("t_nn_adv") > 0.005) & (pl.col("t_nn_adv") <= 0.05)))
            show_row("  EQUAL NN (|adv|<=0.005)", focus.filter(pl.col("t_nn_adv").abs() <= 0.005))
            show_row("  v4_adv (adv < -0.005)", focus.filter(pl.col("t_nn_adv") < -0.005))
            print("  By absolute v2 truth nearest Tanimoto:")
            show_row("  v2_tNN < 0.55 (far)", focus.filter(pl.col("t_v2_nn") < 0.55))
            show_row("  v2_tNN [0.55, 0.75)", focus.filter((pl.col("t_v2_nn") >= 0.55) & (pl.col("t_v2_nn") < 0.75)))
            show_row("  v2_tNN [0.75, 0.90)", focus.filter((pl.col("t_v2_nn") >= 0.75) & (pl.col("t_v2_nn") < 0.90)))
            show_row("  v2_tNN >= 0.90 (near-copy)", focus.filter(pl.col("t_v2_nn") >= 0.90))
            truly_unseen = focus.filter((pl.col("t_nn_adv") <= 0.02) & (pl.col("t_v2_nn") < 0.75))
            show_row("  TRULY UNSEEN (adv<=.02,<.75)", truly_unseen)
            # Spearman of (v2_win - v40_win) with t_nn_adv and rel_nn_adv
            dw = wins(focus[LEGACY].to_numpy()) - wins(focus["ll_v40"].to_numpy())
            rho_t, p_t = spearmanr(dw, focus["t_nn_adv"].to_numpy())
            rho_r, p_r = spearmanr(dw, focus["rel_nn_adv"].to_numpy())
            rho_abs, p_abs = spearmanr(dw, focus["t_v2_nn"].to_numpy())
            print(
                f"  Spearman(v2_win - v4.0_win): vs t_nn_adv={rho_t:+.3f} (p={p_t:.3f}), "
                f"vs rel_nn_adv={rho_r:+.3f} (p={p_r:.3f}), vs t_v2_nn={rho_abs:+.3f} (p={p_abs:.3f})"
            )

        # ------------------------------------------------------------------
        # 2. GATE, SHARED-PEAK, LIBRARY, CE, TRUNCATION & CUT DECOMPOSITION
        # ------------------------------------------------------------------
        print("\n" + "=" * 100)
        print("SECTION 2: MECHANISM DECOMPOSITION ON W1 >=650 Da (n=126) AND W1 Pub (n=851)")
        print("=" * 100)
        for focus_name, focus in [
            ("W1 >=650 Da (n=126)", ap.filter(pl.col("mbin") == ">=650")),
            ("W1 >=650 EQUAL-NN (|adv|<=.005)", ap.filter((pl.col("mbin") == ">=650") & (pl.col("t_nn_adv").abs() <= 0.005))),
            ("W1 Pub (n=851)", ap.filter(pl.col("pool") == "pub")),
            ("W1 Pub EQUAL-NN (|adv|<=.005)", ap.filter((pl.col("pool") == "pub") & (pl.col("t_nn_adv").abs() <= 0.005))),
        ]:
            if len(focus) < 5:
                continue
            print(f"\n--- COUNTERFACTUAL GATE & SUPPORT REPLAYS ON {focus_name} (n={len(focus)}) ---")
            fam = focus["family_component"].to_numpy()
            w_40 = wins(focus["ll_v40"].to_numpy())
            for lbl, col in [
                ("Fwd-v2 native", LEGACY),
                ("Fwd-v2 replayed", "fwd_v2_replayed_margin"),
                ("Fwd-v2 + v3.1 PeakNoise gate", "fwd_v2_v31gate_margin"),
                ("Fwd-v2 symgate (cand-indep)", "fwd_v2_symgate_margin"),
                ("Fwd-v2 fixed 0.25 gate", "fwd_v2_gate25_margin"),
                ("Fwd-v2 fixed 0.80 gate", "fwd_v2_gate80_margin"),
                ("Fwd-v2 shared-4 native", "fwd_v2_common4_margin"),
                ("Fwd-v2 shared-4 conditional", "fwd_v2_common4_conditional_margin"),
                ("v3.1 native", LL),
                ("v3.1 + Fwd-v2 mol gate", "v31_fwd_v2gate_margin"),
                ("v3.1 fixed 0.25 gate", "v31_gate25_margin"),
                ("v3.1 fixed 0.80 gate", "v31_gate80_margin"),
                ("v3.1 shared-4 conditional", "v31_common4_conditional_margin"),
                ("v4.0-cascade native", "ll_v40"),
            ]:
                arr = focus[col].to_numpy()
                ok = np.isfinite(arr)
                if ok.sum() == 0:
                    continue
                w = wins(arr[ok])
                print(f"  {lbl:32s} n={int(ok.sum()):4d}: {w.mean()*100:6.2f}%  (vs v4.0: {pct_ci(w, w_40[ok], fam[ok])})")

            print(
                f"  Mean diagnostics: v31_gate_mean={focus['v31_gate_mean'].mean():.3f} | "
                f"v2_shared_tic={focus['fwd_v2_shared_tic'].mean():.3f} vs v31_shared_tic={focus['v31_shared_tic'].mean():.3f} | "
                f"v2_unmatched_tic={focus['fwd_v2_unmatched_tic'].mean():.3f} vs v31_unmatched_tic={focus['v31_unmatched_tic'].mean():.3f} | "
                f"v4.0 truth_exp={focus['t_exp_v40'].mean():.3f} rival_exp={focus['r_exp_v40'].mean():.3f} | "
                f"v3.1 truth_exp={focus['t_exp_v31'].mean():.3f} rival_exp={focus['r_exp_v31'].mean():.3f}"
            )

        # Detailed physics strata on W1 >=650 Da AND W1 Pub
        for focus_name, focus in [
            ("W1 >=650 Da (n=126)", ap.filter(pl.col("mbin") == ">=650")),
            ("W1 Pub (n=851)", ap.filter(pl.col("pool") == "pub")),
        ]:
            print(f"\n--- PHYSICS & METADATA STRATA ON {focus_name} ---")
            print("  By pool:")
            for v in ["np", "pub", "e180"]:
                show_row(f"  pool={v}", focus.filter(pl.col("pool") == v))
            print("  By CE state:")
            for v in sorted(focus["ce_state"].unique().drop_nulls().to_list()):
                show_row(f"  ce={v}", focus.filter(pl.col("ce_state") == v))
            print("  By fragment truncation (truth_frag_status / rival_frag_status):")
            show_row("  both intact (0,0)", focus.filter((pl.col("truth_frag_status") == 0) & (pl.col("rival_frag_status") == 0)))
            show_row("  any truncated (1)", focus.filter((pl.col("truth_frag_status") != 0) | (pl.col("rival_frag_status") != 0)))
            show_row("  truth trunc only", focus.filter((pl.col("truth_frag_status") != 0) & (pl.col("rival_frag_status") == 0)))
            show_row("  rival trunc only", focus.filter((pl.col("truth_frag_status") == 0) & (pl.col("rival_frag_status") != 0)))
            print("  By query_libraries (top 6):")
            lib_s = [",".join(sorted(x)) if isinstance(x, list) else str(x) for x in focus["query_libraries"].to_list()]
            f_lib = focus.with_columns(pl.Series("lib_str", lib_s))
            for lv, g in sorted(f_lib.group_by("lib_str"), key=lambda x: -len(x[1]))[:6]:
                show_row(f"  lib={lv[0][:24]}", g)
            print("  By truth n_frags:")
            show_row("  t_nfrags < 500", focus.filter(pl.col("t_nfrags") < 500))
            show_row("  t_nfrags 500-1500", focus.filter((pl.col("t_nfrags") >= 500) & (pl.col("t_nfrags") < 1500)))
            show_row("  t_nfrags 1500-3500", focus.filter((pl.col("t_nfrags") >= 1500) & (pl.col("t_nfrags") < 3500)))
            show_row("  t_nfrags >= 3500", focus.filter(pl.col("t_nfrags") >= 3500))
            print("  By truth_threecut_tic_band:")
            for v in sorted(focus["truth_threecut_tic_band"].unique().drop_nulls().to_list()):
                show_row(f"  3cut={v}", focus.filter(pl.col("truth_threecut_tic_band") == v))
            print("  By adduct_class:")
            for v in sorted(focus["adduct_class"].unique().drop_nulls().to_list()):
                show_row(f"  add={v}", focus.filter(pl.col("adduct_class") == v))
            print("  By n_scans:")
            show_row("  n_scans == 1", focus.filter(pl.col("n_scans") == 1))
            show_row("  n_scans 2-5", focus.filter((pl.col("n_scans") >= 2) & (pl.col("n_scans") <= 5)))
            show_row("  n_scans >= 6", focus.filter(pl.col("n_scans") >= 6))

        # ------------------------------------------------------------------
        # 3. CONCRETE WORST TRULY-UNSEEN W1 >=650 Da LOSSES (Fwd-v2 >> v4.0)
        # ------------------------------------------------------------------
        print("\n" + "=" * 100)
        print("SECTION 3: TOP 12 W1 >=650 Da EQUAL-COVERAGE LOSSES WHERE Fwd-v2 BEATS v4.0")
        print("=" * 100)
        h650 = ap.filter(pl.col("mbin") == ">=650").with_columns(
            (pl.col(LEGACY) > 0).alias("v2_win"),
            (pl.col("ll_v40") > 0).alias("v40_win"),
            (pl.col(LEGACY) - pl.col("ll_v40")).alias("v2_minus_v40_margin"),
        )
        losses = h650.filter(pl.col("v2_win") & (~pl.col("v40_win")) & (pl.col("t_nn_adv") <= 0.02)).sort(
            "v2_minus_v40_margin", descending=True
        )
        print(f"Total W1 >=650 losses where v2 wins & v4.0 loses: {len(h650.filter(pl.col('v2_win') & (~pl.col('v40_win'))))} "
              f"(of which adv<=.02: {len(losses)}; reverse v4.0 wins & v2 loses: {len(h650.filter((~pl.col('v2_win')) & pl.col('v40_win')))})")
        for row in losses.head(12).iter_rows(named=True):
            libs = ",".join(sorted(row["query_libraries"])) if isinstance(row["query_libraries"], list) else str(row["query_libraries"])
            print(
                f"  qid={row['qid']} pool={row['pool']:4s} mass={row['mass']:6.1f} form={row['truth_formula']:16s} "
                f"ce={str(row['ce_state']):10s} lib={libs[:15]:15s} st=({row['truth_frag_status']},{row['rival_frag_status']}) "
                f"nf=({row['t_nfrags']},{row['r_nfrags']}) nn=({row['t_v2_nn']:.2f}/{row['t_v4_nn']:.2f}) | "
                f"v2={row[LEGACY]:+6.2f} v2_pkG={row['fwd_v2_v31gate_margin']:+6.2f} v2_c4={row['fwd_v2_common4_conditional_margin']:+6.2f} "
                f"v3.1={row[LL]:+6.2f} v4.0={row['ll_v40']:+6.2f} exp40=({row['t_exp_v40']:.2f},{row['r_exp_v40']:.2f})"
            )

        # Also check V4 epoch manifest intensity_power / high_res_only vs Fwd-v2
        print("\n" + "=" * 100)
        print("SECTION 4: TRAINING DATA & OBJECTIVE DIFF (Fwd-v2 vs V4-cascade)")
        print("=" * 100)
        m_v4 = json.loads((DATA / "tmp/path_ion_full_20261126/epoch/manifest.json").read_text())
        print("V4 epoch source keys:", list(m_v4.get("source", {}).keys()))
        print("V4 epoch source summary:", json.dumps({k: v for k, v in m_v4.get("source", {}).items() if k != "corpus"}, indent=2)[:1200])
        # Check instrument_type & ce distribution of V4 training scans
        print("scan_meta cols:", scan_meta.columns)
        for col in ("instrument_type", "instrument", "domain", "lib", "library"):
            if col in scan_meta.columns:
                arr = scan_meta[col].to_numpy()[v4_roster[:, 1]]
                uniq_i, cnt_i = np.unique(arr.astype(str), return_counts=True)
                print(f"V4 training scans {col}:", dict(zip(uniq_i.tolist(), cnt_i.tolist(), strict=True)))
        for col in ("ce_ev", "ce", "collision_energy"):
            if col in scan_meta.columns:
                v4_ce = scan_meta[col].to_numpy()[v4_roster[:, 1]].astype(np.float64)
                print(f"V4 training scans missing/<=0 {col}: {((~np.isfinite(v4_ce)) | (v4_ce <= 0)).mean()*100:.2f}% (n={len(v4_ce)})")

    print("\nUSAGE:", json.dumps(scope.report(), indent=2))


if __name__ == "__main__":
    main()
