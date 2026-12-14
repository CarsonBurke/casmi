from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core.chem import metric_key
from casmi.pipeline.crossfit import ROOT, analog_bridge, analog_edits, analog_engine, analog_score, panel

ANALOG_DIR = panel.RUNS / "analog_s2"


def _gen_worker(
    args: tuple[str, str, float, list[tuple[str, str, float, float, int, int]], bool],
) -> tuple[str, list[tuple[str, str, str, str, float, int, int]]]:
    mid, _, q_nm, seeds, use_2edits = args
    if not np.isfinite(q_nm) or not seeds:
        return mid, []
    tol = max(0.015, 15e-6 * max(abs(q_nm), 200.0))
    smi_best: dict[str, tuple[str, str, float, int, int]] = {}
    for s_idx, (rk, smi, ref_nm, sim_j, nu, ns) in enumerate(seeds):
        dm = q_nm - ref_nm
        for e in analog_edits.ALL_EDITS:
            if abs(e.mass - dm) > tol:
                continue
            if e.kind == "move" and len(smi) > 120:
                continue
            gen_set = analog_edits.apply_extended_edit(smi, e)
            if e.kind == "move" and len(gen_set) > 48:
                gen_set = sorted(gen_set)[:48]
            for gen_smi in gen_set:
                prev = smi_best.get(gen_smi)
                if prev is None or sim_j > prev[2]:
                    smi_best[gen_smi] = (rk, e.name, sim_j, nu, ns)
        if use_2edits and s_idx < 8 and sim_j >= 0.30:
            for gen_smi, tag in analog_edits.apply_targeted_2edits(smi, dm, tol, max_mid=12, max_out=48):
                eff_sim = sim_j * 0.85
                prev = smi_best.get(gen_smi)
                if prev is None or eff_sim > prev[2]:
                    smi_best[gen_smi] = (rk, tag, eff_sim, nu, ns)
    items = sorted(smi_best.items(), key=lambda kv: -kv[1][2])[:400]
    cands: dict[str, tuple[str, str, str, float, int, int]] = {}
    for gen_smi, (rk, ename, sim_j, nu, ns) in items:
        mk = metric_key(gen_smi)
        if not mk:
            continue
        k = mk.decode() if isinstance(mk, bytes) else str(mk)
        prev = cands.get(k)
        if prev is None or sim_j > prev[3]:
            cands[k] = (gen_smi, rk, ename, sim_j, nu, ns)
    return mid, [(k, v[0], v[1], v[2], v[3], v[4], v[5]) for k, v in cands.items()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analog-dir", type=Path, default=ANALOG_DIR)
    ap.add_argument("--use-2edits", action="store_true")
    ap.add_argument("--use-bridge", action="store_true")
    ap.add_argument("--bridge-top-k", type=int, default=24)
    ap.add_argument("--bridge-min-tani", type=float, default=0.30)
    ap.add_argument("--bridge-sources", default="1,2,3")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()
    analog_dir = args.analog_dir
    ann = pl.read_parquet(panel.PANEL / "annotated_cal.parquet")
    bags = pl.read_parquet(panel.PANEL / "staged_bags.parquet", columns=["molecule_id", "query_mass"])
    ann = ann.join(bags, on="molecule_id", how="left")
    absent = ann.filter(pl.col("class") == 3)

    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles"])
    ref_smi = dict(zip(struct["key"].to_list(), struct["smiles"].to_list(), strict=True))
    ext_smi_p = analog_dir / "ext_smiles.parquet"
    if ext_smi_p.exists():
        ext_df = pl.read_parquet(ext_smi_p)
        for k, s in zip(ext_df["key"].to_list(), ext_df["smiles"].to_list(), strict=True):
            ref_smi.setdefault(k, s)

    abs_mids = absent["molecule_id"].to_list()
    df_all = pl.read_parquet(analog_dir / "analog_neighbors_all.parquet").filter(
        (pl.col("rank") < 32) & pl.col("molecule_id").is_in(abs_mids)
    )
    nb: dict[str, list[dict]] = {}
    for r in df_all.sort(["molecule_id", "rank"]).iter_rows(named=True):
        nb.setdefault(r["molecule_id"], []).append(r)

    tasks = []
    for row in absent.iter_rows(named=True):
        mid = row["molecule_id"]
        truth = row["key"]
        qm = float(row["query_mass"]) if row["query_mass"] is not None else float("nan")
        seeds = []
        if np.isfinite(qm):
            for r in nb.get(mid, []):
                if r["sim_joint"] < 0.10:
                    continue
                sm = ref_smi.get(r["ref_key"])
                if sm:
                    seeds.append((r["ref_key"], sm, float(r["ref_nm"]), float(r["sim_joint"]), int(r["n_unshifted"]), int(r["n_shifted"])))
        tasks.append((mid, truth, qm, seeds, args.use_2edits))

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=12, mp_context=ctx) as ex:
        gen_map = dict(ex.map(_gen_worker, tasks))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.use_bridge:
        b_idx = analog_bridge.AnalogBridgeIndex(workers=16)
        rem_b = pl.read_parquet(panel.PANEL / "removal_by_batch.parquet")
        batches_r = [int(b) for b in rem_b["batch"].to_list()]
        rem_keys_all = dict(zip(batches_r, analog_engine._mol_ids_to_keys(rem_b["remove_molecules_all"].to_list()), strict=True))
        ref_smis_u = sorted({ref_smi[r["ref_key"]] for lst in nb.values() for r in lst if r["ref_key"] in ref_smi})
        rs2i = {s: i for i, s in enumerate(ref_smis_u)}
        ref_m2 = analog_bridge.compute_m2_packed(ref_smis_u, workers=16)
        allowed_src = tuple(int(x) for x in args.bridge_sources.split(",") if x.strip())

        bridge_tasks = []
        for row in absent.iter_rows(named=True):
            mid = row["molecule_id"]
            qm = float(row["query_mass"]) if row["query_mass"] is not None else float("nan")
            rlist = [r for r in nb.get(mid, []) if r["sim_joint"] >= 0.15 and r["ref_key"] in ref_smi and ref_smi[r["ref_key"]] in rs2i]
            if not np.isfinite(qm) or not rlist:
                continue
            rfp = ref_m2[np.array([rs2i[ref_smi[r["ref_key"]]] for r in rlist], dtype=np.int64)]
            rsim = np.array([r["sim_joint"] for r in rlist], dtype=np.float32)
            excl = set(rem_keys_all.get(int(row["batch"]), set()))
            excl.add(str(row["key"]))
            for r in rlist:
                excl.add(str(r["ref_key"]))
                excl.add(str(r["ref_ik14"]))
            b_seeds = b_idx.select_seeds(
                qm,
                rfp,
                rsim,
                exclude_ik14s=excl,
                allowed_sources=allowed_src,
                top_k=args.bridge_top_k,
                min_bridge_tanimoto=args.bridge_min_tani,
                device=dev,
            )
            if b_seeds:
                bridge_tasks.append((mid, b_seeds))

        with ProcessPoolExecutor(max_workers=12, mp_context=ctx) as ex:
            b_outs = list(ex.map(analog_bridge.expand_bridge_seeds, [t[1] for t in bridge_tasks]))
        for (mid, _), bcands in zip(bridge_tasks, b_outs, strict=True):
            cur = {x[0]: x for x in gen_map.get(mid, [])}
            for gs, mk_s, p_ik, ename, b_sc, _, _ in bcands:
                eff_p = min(0.95, float(np.sqrt(max(b_sc, 0.0))))
                if mk_s not in cur:
                    cur[mk_s] = (mk_s, gs, p_ik, ename, eff_p, 0, 0)
            gen_map[mid] = list(cur.values())
        print(f"[c3] bridge expansion done in {time.time() - t0:.1f}s ({len(bridge_tasks)} queries)", flush=True)

    all_smis = sorted({s for lst in gen_map.values() for _, s, _, _, _, _, _ in lst} | {ref_smi[r["ref_key"]] for lst in nb.values() for r in lst if r["ref_key"] in ref_smi})
    s2i = {s: i for i, s in enumerate(all_smis)}
    packed, forms, _ = analog_score.compute_multi_fp(all_smis, workers=12)

    out_rows: list[dict] = []
    edit_counts: dict[str, Counter] = {"c3_np": Counter(), "c3_other_tims": Counter(), "c3_other_pub": Counter()}
    stats: dict[str, list[tuple[int, float, int, int]]] = {"c3_np": [], "c3_np_f0": [], "c3_other_tims": [], "c3_other_tims_f0": [], "c3_other_pub": []}
    same_parent_leaks = 0

    for row in absent.iter_rows(named=True):
        mid = row["molecule_id"]
        truth = row["key"]
        kind = row["kind"]
        tims = bool(row["tims"])
        fold = int(row["fold"])
        lst = gen_map.get(mid, [])
        iks = [x[0] for x in lst]
        hit_rec = next((x for x in lst if x[0] == truth), None)
        if hit_rec is not None and hit_rec[2] == truth:
            same_parent_leaks += 1

        rr = 0.0
        if lst:
            rlist = nb.get(mid, [])
            r_valid = [(j, s2i[ref_smi[r["ref_key"]]]) for j, r in enumerate(rlist) if r["ref_key"] in ref_smi and ref_smi[r["ref_key"]] in s2i]
            p_sim = np.array([x[4] for x in lst], dtype=np.float32)
            prop = np.zeros(len(lst), dtype=np.float32)
            if r_valid:
                ri = np.array([x[1] for x in r_valid], dtype=np.int64)
                ci = np.array([s2i[x[1]] for x in lst], dtype=np.int64)
                t_m2, t_multi = analog_score.multi_fp_tanimoto(packed[ci], packed[ri], device=dev)
                f_cons = analog_score.formula_consistency_matrix(forms[ci], forms[ri])
                r_sub = [rlist[x[0]] for x in r_valid]
                sc_d = analog_score.neighbor_propagation_scores(
                    t_m2,
                    t_multi,
                    f_cons,
                    iks,
                    [r["ref_key"] for r in r_sub],
                    np.array([r["sim_joint"] for r in r_sub], dtype=np.float32),
                    np.array([r["sim_unshifted"] for r in r_sub], dtype=np.float32),
                    np.array([r["sim_shifted"] for r in r_sub], dtype=np.float32),
                    np.array([r["n_unshifted"] for r in r_sub], dtype=np.int16),
                    np.array([r["n_shifted"] for r in r_sub], dtype=np.int16),
                    np.array([r["is_plausible_edit"] for r in r_sub], dtype=np.bool_),
                    np.array([r["n_spec_hits"] for r in r_sub], dtype=np.int32),
                )
                prop = sc_d["joint_chem"]
            sc = prop + 0.5 * p_sim
            ord_g = np.argsort(-sc)[:25]
            ranked = [iks[i] for i in ord_g.tolist()]
            rr = next((1.0 / (i + 1) for i, k in enumerate(ranked) if k == truth), 0.0)
            for r_i, idx_i in enumerate(ord_g.tolist()):
                k_i, smi_i, rk_i, en_i, ps_i, nu_i, ns_i = lst[idx_i]
                out_rows.append({
                    "molecule_id": mid,
                    "rank": r_i,
                    "key": k_i,
                    "smiles": smi_i,
                    "parent_key": rk_i,
                    "edit_name": en_i,
                    "parent_sim": float(ps_i),
                    "prop_score": float(prop[idx_i]),
                    "score": float(sc[idx_i]),
                    "n_unshifted": int(nu_i),
                    "n_shifted": int(ns_i),
                })

        is_hit = 1 if hit_rec is not None else 0
        rec_t = (is_hit, rr, len(lst), 1 if rr >= 1.0 else 0)
        if kind == "np":
            stats["c3_np"].append(rec_t)
            if fold == 0:
                stats["c3_np_f0"].append(rec_t)
            if hit_rec is not None:
                edit_counts["c3_np"][hit_rec[3]] += 1
        elif tims:
            stats["c3_other_tims"].append(rec_t)
            if fold == 0:
                stats["c3_other_tims_f0"].append(rec_t)
            if hit_rec is not None:
                edit_counts["c3_other_tims"][hit_rec[3]] += 1
        else:
            stats["c3_other_pub"].append(rec_t)
            if hit_rec is not None:
                edit_counts["c3_other_pub"][hit_rec[3]] += 1

    tag_parts = ["2edit" if args.use_2edits else "ext1edit"]
    if args.use_bridge:
        tag_parts.append("bridge")
    if args.tag:
        tag_parts.append(args.tag)
    tag_s = "_".join(tag_parts)
    pl.DataFrame(out_rows).write_parquet(analog_dir / f"c3_analog_{tag_s}_all.parquet")
    summary = {"same_parent_leaks": same_parent_leaks, "elapsed_s": round(time.time() - t0, 1), "slices": {}, "edit_breakdown": {k: dict(v.most_common()) for k, v in edit_counts.items()}}
    for k, vals in stats.items():
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        summary["slices"][k] = {
            "n": len(vals),
            "reached": f"{int(arr[:, 0].sum())}/{len(vals)} ({arr[:, 0].mean():.4f})",
            "rr25": round(float(arr[:, 1].mean()), 4),
            "top1": round(float(arr[:, 3].mean()), 4),
            "top5": round(float((arr[:, 1] >= 0.2).mean()), 4),
            "med_cands": float(np.median(arr[:, 2])),
        }
    (analog_dir / f"c3_all_absent_{tag_s}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
