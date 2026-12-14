from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl
import torch

from casmi.core.chem import metric_key
from casmi.models.generate import edits as gen_edits
from casmi.pipeline.crossfit import (
    ROOT,
    analog_score,
    c1_gate,
    panel,
)

ANALOG_DIR = panel.RUNS / "analog_s2"
ISO_RAW_F0 = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0.parquet"
ISO_LUT_F0 = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0_lut.parquet"
ANCHOR4_DIR = panel.RUNS / "anchor4_v3_isophys"
C1_GATE_DIR = panel.RUNS / "c1_gate"
C3_DIR = panel.RUNS / "c3_edit_reach"


def _load_ref_smiles() -> dict[str, str]:
    s = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles"])
    return dict(zip(s["key"].to_list(), s["smiles"].to_list(), strict=True))


def _group_neighbors(df: pl.DataFrame, max_k: int = 32) -> dict[str, dict[str, np.ndarray | list[str]]]:
    sub = df.filter(pl.col("rank") < max_k).sort(["molecule_id", "rank"])
    out: dict[str, dict[str, np.ndarray | list[str]]] = {}
    if sub.height == 0:
        return out
    mids = sub["molecule_id"].to_list()
    rkeys = sub["ref_key"].to_list()
    sj = sub["sim_joint"].to_numpy().astype(np.float32)
    su = sub["sim_unshifted"].to_numpy().astype(np.float32)
    ss = sub["sim_shifted"].to_numpy().astype(np.float32)
    nu = sub["n_unshifted"].to_numpy().astype(np.int16)
    ns = sub["n_shifted"].to_numpy().astype(np.int16)
    plaus = sub["is_plausible_edit"].to_numpy().astype(np.bool_)
    nsh = sub["n_spec_hits"].to_numpy().astype(np.int32)
    dm = sub["delta_mass"].to_numpy().astype(np.float64)
    rnm = sub["ref_nm"].to_numpy().astype(np.float64)

    start = 0
    n = len(mids)
    while start < n:
        mid = mids[start]
        end = start + 1
        while end < n and mids[end] == mid:
            end += 1
        out[mid] = {
            "ref_key": rkeys[start:end],
            "sim_joint": sj[start:end],
            "sim_unshifted": su[start:end],
            "sim_shifted": ss[start:end],
            "n_unshifted": nu[start:end],
            "n_shifted": ns[start:end],
            "is_plausible_edit": plaus[start:end],
            "n_spec_hits": nsh[start:end],
            "delta_mass": dm[start:end],
            "ref_nm": rnm[start:end],
        }
        start = end
    return out


def _rr_at_25(pred_keys: list[str], truth: str) -> float:
    for i, k in enumerate(pred_keys[:25]):
        if k == truth:
            return 1.0 / (i + 1)
    return 0.0


def _paired_bootstrap_delta(
    rr_a: np.ndarray,
    rr_b: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261213,
) -> dict[str, float]:
    diff = rr_b - rr_a
    mean_a = float(rr_a.mean()) if len(rr_a) else 0.0
    mean_b = float(rr_b.mean()) if len(rr_b) else 0.0
    delta = float(diff.mean()) if len(diff) else 0.0
    if len(diff) == 0:
        return {"n": 0, "a": 0.0, "b": 0.0, "delta": 0.0, "lo": 0.0, "hi": 0.0, "win": 0, "lose": 0}
    uniq_c, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq_c)
    c_sums = np.bincount(inv, weights=diff, minlength=n_c)
    c_cnts = np.bincount(inv, minlength=n_c).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_num = c_sums[draws].sum(axis=1)
    boot_den = c_cnts[draws].sum(axis=1)
    boot = boot_num / np.maximum(boot_den, 1.0)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n": int(len(diff)),
        "clusters": int(n_c),
        "a": round(mean_a, 4),
        "b": round(mean_b, 4),
        "delta": round(delta, 4),
        "lo": round(float(lo), 4),
        "hi": round(float(hi), 4),
        "win": int((diff > 1e-9).sum()),
        "lose": int((diff < -1e-9).sum()),
    }


def _eval_anchor4_fusion(
    df_cls: pl.DataFrame,
    df_all: pl.DataFrame,
    ref_smiles: dict[str, str],
    device: torch.device,
    workers: int,
) -> dict:
    t0 = time.time()
    raw = pl.read_parquet(ISO_RAW_F0)
    lut = pl.read_parquet(ISO_LUT_F0)
    raw = raw.join(lut, on="row", how="left")

    gate_raw = c1_gate.C1Gate.load(C1_GATE_DIR / "c1_gate_f0.json")
    gate = c1_gate.C1Gate(
        **{**gate_raw.to_dict(), "feature_names": gate_raw.feature_names, "mean": gate_raw.mean, "spread": gate_raw.spread, "weight": gate_raw.weight, "neural_temp": 1.0, "absent_floor": 0.50}
    )
    lib_cls = pl.read_parquet(C1_GATE_DIR / "lib_features_class.parquet")
    lib_all = pl.read_parquet(C1_GATE_DIR / "lib_features_all.parquet")

    f0_mids = set(raw["molecule_id"].unique().to_list())
    nb_cls = _group_neighbors(df_cls.filter(pl.col("molecule_id").is_in(list(f0_mids))), max_k=32)
    nb_all = _group_neighbors(df_all.filter(pl.col("molecule_id").is_in(list(f0_mids))), max_k=32)

    all_smis_set: set[str] = set()
    for s in lut["smiles"].to_list():
        if s:
            all_smis_set.add(s)
    for nb in (nb_cls, nb_all):
        for rec in nb.values():
            for rk in rec["ref_key"]:
                sm = ref_smiles.get(rk)
                if sm:
                    all_smis_set.add(sm)
    uniq_smis = sorted(all_smis_set)
    smi_to_idx = {s: i for i, s in enumerate(uniq_smis)}
    packed, forms, _ = analog_score.compute_multi_fp(uniq_smis, workers=workers)
    print(f"[anchor4] featurized {len(uniq_smis):,} unique SMILES in {time.time() - t0:.1f}s", flush=True)

    raw_by_mol: dict[str, dict] = {}
    for mid, grp in raw.group_by("molecule_id", maintain_order=True):
        m = str(mid[0])
        base_sc = (grp["s1"] + grp["cross"] + 0.75 * grp["prior"] + 4.0 * grp["isophys_score"]).to_numpy().astype(np.float64)
        ks = grp["key"].fill_null("").to_list()
        smis = grp["smiles"].fill_null("").to_list()
        c_idx = np.array([smi_to_idx.get(s, -1) for s in smis], dtype=np.int64)
        raw_by_mol[m] = {"keys": ks, "smiles": smis, "c_idx": c_idx, "base": base_sc}

    lib_by_arm: dict[str, dict[str, list[dict]]] = {}
    for arm, df_l in (("class", lib_cls), ("all", lib_all)):
        d: dict[str, list[dict]] = {}
        for row in df_l.filter(pl.col("molecule_id").is_in(list(f0_mids))).sort(["molecule_id", "rank"]).iter_rows(named=True):
            d.setdefault(row["molecule_id"], []).append(row)
        lib_by_arm[arm] = d

    parity_matches = {}
    for arm in ("class", "all"):
        ref_a4 = pl.read_parquet(ANCHOR4_DIR / f"v3_spec+iso4+prior+c1gate__{arm}.parquet").sort(["molecule_id", "rank"])
        ref_top1 = dict(zip(ref_a4.filter(pl.col("rank") == 0)["molecule_id"].to_list(), ref_a4.filter(pl.col("rank") == 0)["key"].to_list(), strict=True))
        eq1 = 0
        tot = 0
        for mid, rec in raw_by_mol.items():
            fused = c1_gate.fuse_bayes(rec["keys"], rec["base"], lib_by_arm[arm].get(mid), gate, max_rank=25, mode="bayes_odds", eps_cat=1.0)
            if mid in ref_top1 and fused:
                tot += 1
                if fused[0][0] == ref_top1[mid]:
                    eq1 += 1
        parity_matches[arm] = f"{eq1}/{tot}"
    print(f"[anchor4] reproduction top-1 parity: {parity_matches}", flush=True)

    analog_feats: dict[str, dict[str, dict[str, np.ndarray]]] = {"class": {}, "all": {}}
    for arm, nb_map in (("class", nb_cls), ("all", nb_all)):
        for mid, rec in raw_by_mol.items():
            nb = nb_map.get(mid)
            c_idx = rec["c_idx"]
            n_c = len(c_idx)
            if nb is None or n_c == 0:
                z = np.zeros(n_c, dtype=np.float32)
                analog_feats[arm][mid] = {k: z for k in ("classic_max", "joint_m2", "joint_multi", "joint_chem", "joint_chem_c1")}
                continue
            r_valid_i = []
            r_fp_idx = []
            for j, rk in enumerate(nb["ref_key"]):
                sm = ref_smiles.get(rk)
                if sm and sm in smi_to_idx:
                    r_valid_i.append(j)
                    r_fp_idx.append(smi_to_idx[sm])
            if not r_valid_i:
                z = np.zeros(n_c, dtype=np.float32)
                analog_feats[arm][mid] = {k: z for k in ("classic_max", "joint_m2", "joint_multi", "joint_chem", "joint_chem_c1")}
                continue
            rv = np.asarray(r_valid_i, dtype=np.int64)
            c_ok = c_idx >= 0
            p_cand = np.zeros((n_c, packed.shape[1]), dtype=np.uint8)
            f_cand = np.zeros((n_c, 16), dtype=np.int16)
            if c_ok.any():
                p_cand[c_ok] = packed[c_idx[c_ok]]
                f_cand[c_ok] = forms[c_idx[c_ok]]
            p_ref = packed[np.asarray(r_fp_idx, dtype=np.int64)]
            f_ref = forms[np.asarray(r_fp_idx, dtype=np.int64)]
            t_m2, t_multi = analog_score.multi_fp_tanimoto(p_cand, p_ref, device=device)
            f_cons = analog_score.formula_consistency_matrix(f_cand, f_ref)
            scores = analog_score.neighbor_propagation_scores(
                t_m2,
                t_multi,
                f_cons,
                rec["keys"],
                [nb["ref_key"][j] for j in r_valid_i],
                nb["sim_joint"][rv],
                nb["sim_unshifted"][rv],
                nb["sim_shifted"][rv],
                nb["n_unshifted"][rv],
                nb["n_shifted"][rv],
                nb["is_plausible_edit"][rv],
                nb["n_spec_hits"][rv],
            )
            analog_feats[arm][mid] = scores

    ann = pl.read_parquet(panel.PANEL / "annotated_cal.parquet").filter(pl.col("molecule_id").is_in(list(f0_mids)))
    truth_by_mid = dict(zip(ann["molecule_id"].to_list(), ann["key"].to_list(), strict=True))
    cluster_by_mid = dict(zip(ann["molecule_id"].to_list(), ann["cluster"].to_list(), strict=True))
    stratum_by_mid = dict(zip(ann["molecule_id"].to_list(), ann["cat_stratum"].to_list(), strict=True))
    tims_by_mid = dict(zip(ann["molecule_id"].to_list(), ann["tims"].to_list(), strict=True))
    pop_by_mid = dict(zip(ann["molecule_id"].to_list(), ann["population"].fill_null("").to_list(), strict=True))

    configs = [
        ("base_anchor4", "joint_chem", 0.0),
        ("pure_analog_classic", "classic_max", -1.0),
        ("pure_analog_joint_m2", "joint_m2", -1.0),
        ("pure_analog_joint_multi", "joint_multi", -1.0),
        ("pure_analog_joint_chem", "joint_chem", -1.0),
        ("fuse_classic_w8", "classic_max", 8.0),
        ("fuse_joint_m2_w8", "joint_m2", 8.0),
        ("fuse_joint_chem_w2", "joint_chem", 2.0),
        ("fuse_joint_chem_w4", "joint_chem", 4.0),
        ("fuse_joint_chem_w8", "joint_chem", 8.0),
        ("fuse_joint_chem_w12", "joint_chem", 12.0),
        ("fuse_joint_chem_w16", "joint_chem", 16.0),
        ("fuse_joint_chem_w24", "joint_chem", 24.0),
    ]

    save_names = ("fuse_joint_chem_w4", "fuse_joint_chem_w8", "fuse_joint_chem_w12", "fuse_joint_chem_w16")
    eval_out: dict[str, dict] = {"parity": parity_matches, "configs": {}}
    base_rrs: dict[str, dict[str, float]] = {}

    for cname, feat_key, w in configs:
        rr_arm: dict[str, dict[str, float]] = {"class": {}, "all": {}}
        rows_save: dict[str, tuple[list[str], list[int], list[str]]] = {"class": ([], [], []), "all": ([], [], [])}
        for arm in ("class", "all"):
            for mid, rec in raw_by_mol.items():
                af = analog_feats[arm][mid][feat_key].astype(np.float64)
                if w < 0.0:
                    sc = af
                    order = np.argsort(-sc)
                    seen_k: set[str] = set()
                    preds: list[str] = []
                    for i in order.tolist():
                        k = rec["keys"][i]
                        if k and k not in seen_k:
                            seen_k.add(k)
                            preds.append(k)
                            if len(preds) >= 25:
                                break
                else:
                    sc = rec["base"] + w * af
                    fused = c1_gate.fuse_bayes(rec["keys"], sc, lib_by_arm[arm].get(mid), gate, max_rank=25, mode="bayes_odds", eps_cat=1.0)
                    preds = [k for k, _, _ in fused]
                rr_arm[arm][mid] = _rr_at_25(preds, truth_by_mid[mid])
                if cname in save_names:
                    ms, rks, ks_o = rows_save[arm]
                    for ri, pk in enumerate(preds):
                        ms.append(mid)
                        rks.append(ri)
                        ks_o.append(pk)
        if cname == "base_anchor4":
            base_rrs = rr_arm
        if cname in save_names:
            for arm in ("class", "all"):
                ms, rks, ks_o = rows_save[arm]
                pl.DataFrame({"molecule_id": ms, "rank": pl.Series(rks, dtype=pl.Int32), "key": ks_o}).write_parquet(
                    ANALOG_DIR / f"anchor4_{cname}__{arm}.parquet"
                )

        summary: dict[str, dict] = {}
        slices = [
            ("all_class", lambda m: True, "class"),
            ("all_all", lambda m: True, "all"),
            ("c1_np_cls", lambda m: stratum_by_mid[m] == "c1_np" and pop_by_mid[m] == "", "class"),
            ("c1_np_removed", lambda m: stratum_by_mid[m] == "c1_np" and pop_by_mid[m] == "", "all"),
            ("c1_other_cls", lambda m: stratum_by_mid[m] == "c1_other" and pop_by_mid[m] == "", "class"),
            ("c2_np_not_pc", lambda m: stratum_by_mid[m] == "c2_np_not_pc", "class"),
            ("c2_other_lowlit_tims", lambda m: stratum_by_mid[m] == "c2_other_lowlit" and tims_by_mid[m], "class"),
            ("c2_other_lowlit_pub", lambda m: stratum_by_mid[m] == "c2_other_lowlit" and not tims_by_mid[m], "class"),
            ("c2_np_lowlit", lambda m: stratum_by_mid[m] == "c2_np_lowlit", "class"),
            ("paired_other_inst", lambda m: pop_by_mid[m] == "other_instrument_of_class1_np_timstof", "class"),
        ]
        for sname, pred_fn, arm in slices:
            ms = [m for m in raw_by_mol if pred_fn(m)]
            a_arr = np.array([base_rrs[arm][m] for m in ms], dtype=np.float64)
            b_arr = np.array([rr_arm[arm][m] for m in ms], dtype=np.float64)
            c_arr = np.array([cluster_by_mid[m] for m in ms], dtype=np.int64)
            summary[sname] = _paired_bootstrap_delta(a_arr, b_arr, c_arr)
        eval_out["configs"][cname] = summary
        print(
            f"[anchor4:{cname}] all_cls={summary['all_class']['b']:.4f} ({summary['all_class']['delta']:+.4f} [{summary['all_class']['lo']:+.4f},{summary['all_class']['hi']:+.4f}]) | "
            f"c1_np={summary['c1_np_cls']['b']:.4f} ({summary['c1_np_cls']['delta']:+.4f}) | "
            f"c2_notpc={summary['c2_np_not_pc']['b']:.4f} ({summary['c2_np_not_pc']['delta']:+.4f}) | "
            f"c2_oth_tims={summary['c2_other_lowlit_tims']['b']:.4f} ({summary['c2_other_lowlit_tims']['delta']:+.4f}) | "
            f"c1_rem={summary['c1_np_removed']['b']:.4f} ({summary['c1_np_removed']['delta']:+.4f})",
            flush=True,
        )
    return eval_out


def _analog_edit_worker(args: tuple[str, float, list[tuple[str, str, float, float]]]) -> tuple[str, list[tuple[str, str, str, float]]]:
    mid, q_nm, seeds = args
    tol = max(0.015, 15e-6 * max(abs(q_nm), 200.0))
    cands: dict[str, tuple[str, str, float]] = {}
    for rk, smi, ref_nm, sim_j in seeds:
        dm = q_nm - ref_nm
        for e in gen_edits.EDITS:
            if abs(e.mass - dm) > tol:
                continue
            for gen_smi in gen_edits.apply_edit(smi, e):
                mk = metric_key(gen_smi)
                if not mk:
                    continue
                k = mk.decode() if isinstance(mk, bytes) else str(mk)
                prev = cands.get(k)
                if prev is None or sim_j > prev[2]:
                    cands[k] = (gen_smi, f"{rk}|{e.name}", sim_j)
    return mid, [(k, v[0], v[1], v[2]) for k, v in cands.items()]


def _eval_c3_benchmark(
    df_all: pl.DataFrame,
    ref_smiles: dict[str, str],
    device: torch.device,
    workers: int,
) -> dict:
    t0 = time.time()
    reach = pl.read_parquet(C3_DIR / "absent_np_reach.parquet")
    bags = pl.read_parquet(panel.PANEL / "staged_bags.parquet", columns=["molecule_id", "key", "query_mass", "fold", "cluster"])
    c3_mids = reach["qid"].to_list()
    c3_meta = reach.join(bags, left_on="qid", right_on="molecule_id", how="left")
    truth_by_mid = dict(zip(c3_meta["qid"].to_list(), c3_meta["truth"].to_list(), strict=True))
    qmass_by_mid = dict(zip(c3_meta["qid"].to_list(), c3_meta["query_mass"].to_list(), strict=True))
    fold_by_mid = dict(zip(c3_meta["qid"].to_list(), c3_meta["fold"].to_list(), strict=True))

    nb_all_128 = _group_neighbors(df_all.filter(pl.col("molecule_id").is_in(c3_mids)), max_k=128)
    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles"])
    truth_smis_map = dict(zip(struct["key"].to_list(), struct["smiles"].to_list(), strict=True))

    all_smis: set[str] = set()
    for mid in c3_mids:
        ts = truth_smis_map.get(truth_by_mid[mid])
        if ts:
            all_smis.add(ts)
        nb = nb_all_128.get(mid)
        if nb:
            for rk in nb["ref_key"]:
                rs = ref_smiles.get(rk)
                if rs:
                    all_smis.add(rs)
    uniq_s = sorted(all_smis)
    s2i = {s: i for i, s in enumerate(uniq_s)}
    packed, forms, _ = analog_score.compute_multi_fp(uniq_s, workers=workers)

    prox_joint: dict[int, list[float]] = {k: [] for k in (1, 5, 10, 25, 128)}
    prox_classic: dict[int, list[float]] = {k: [] for k in (1, 5, 10, 25, 128)}
    for mid in c3_mids:
        ts = truth_smis_map.get(truth_by_mid[mid])
        nb = nb_all_128.get(mid)
        if not ts or ts not in s2i or not nb:
            for k in prox_joint:
                prox_joint[k].append(0.0)
                prox_classic[k].append(0.0)
            continue
        r_idx = [s2i[ref_smiles[rk]] for rk in nb["ref_key"] if rk in ref_smiles and ref_smiles[rk] in s2i]
        r_pos = [j for j, rk in enumerate(nb["ref_key"]) if rk in ref_smiles and ref_smiles[rk] in s2i]
        if not r_idx:
            for k in prox_joint:
                prox_joint[k].append(0.0)
                prox_classic[k].append(0.0)
            continue
        t_m2, _ = analog_score.multi_fp_tanimoto(packed[s2i[ts] : s2i[ts] + 1], packed[np.asarray(r_idx)], device=device)
        tv = t_m2[0]
        sim_c = np.maximum(nb["sim_unshifted"][r_pos], nb["sim_shifted"][r_pos])
        ord_c = np.argsort(-sim_c)
        for k in (1, 5, 10, 25, 128):
            prox_joint[k].append(float(tv[:k].max()))
            prox_classic[k].append(float(tv[ord_c[:k]].max()))

    prox_report = {}
    for k in (1, 5, 10, 25, 128):
        aj = np.asarray(prox_joint[k])
        ac = np.asarray(prox_classic[k])
        prox_report[f"top{k}"] = {
            "joint_med_tan": round(float(np.median(aj)), 4),
            "joint_ge70": round(float((aj >= 0.70).mean()), 4),
            "joint_ge80": round(float((aj >= 0.80).mean()), 4),
            "classic_med_tan": round(float(np.median(ac)), 4),
            "classic_ge70": round(float((ac >= 0.70).mean()), 4),
            "classic_ge80": round(float((ac >= 0.80).mean()), 4),
        }
    print(f"[c3] 180 absent|np parent structural proximity: {json.dumps(prox_report)}", flush=True)

    cands_f0 = pl.read_parquet(C3_DIR / "absent_np_f0_candidates.parquet").unique(["qid", "ik14"], keep="first")
    f0_mids = sorted([m for m in c3_mids if fold_by_mid[m] == 0])

    seed_hit_top = {k: 0 for k in (5, 25, 128)}
    cand_stage1_rows = []
    for mid in f0_mids:
        sub = cands_f0.filter(pl.col("qid") == mid)
        nb = nb_all_128.get(mid)
        rk_to_sim = {rk: float(sj) for rk, sj in zip(nb["ref_key"], nb["sim_joint"].tolist(), strict=True)} if nb else {}
        rk_to_rank = {rk: idx for idx, rk in enumerate(nb["ref_key"])} if nb else {}
        truth = truth_by_mid[mid]
        t_rows = sub.filter(pl.col("ik14") == truth)
        if t_rows.height > 0:
            t_seeds = t_rows["seed_ik14"].to_list()
            best_r = min((rk_to_rank.get(s, 9999) for s in t_seeds), default=9999)
            for k in seed_hit_top:
                if best_r < k:
                    seed_hit_top[k] += 1
        if sub.height == 0:
            continue
        p_sim = np.array([rk_to_sim.get(s, 0.0) for s in sub["seed_ik14"].to_list()], dtype=np.float32)
        bio = (
            0.5 * np.log1p(sub["seed_organisms"].fill_null(0).to_numpy().astype(np.float32))
            + 0.25 * np.log1p(sub["seed_literature"].fill_null(0).to_numpy().astype(np.float32))
            + 0.5 * np.log1p(sub["n_routes"].fill_null(1).to_numpy().astype(np.float32))
        )
        comb = 4.0 * p_sim + 0.35 * bio
        ord_p = np.argsort(-p_sim)[:1500]
        ord_b = np.argsort(-comb)[:1500]
        keep = np.unique(np.concatenate([ord_p, ord_b]))
        sub_k = sub[keep.tolist()].with_columns(
            pl.Series("parent_sim", p_sim[keep]),
            pl.Series("bio_score", bio[keep]),
        )
        cand_stage1_rows.append(sub_k)

    c_sel = pl.concat(cand_stage1_rows)
    u_csmi = sorted(set(c_sel["smiles"].to_list()))
    cs2i = {s: i for i, s in enumerate(u_csmi)}
    c_packed, c_forms, _ = analog_score.compute_multi_fp(u_csmi, workers=workers)

    f0_metrics: dict[str, list[float]] = {
        "bio_only": [],
        "parent_sim_only": [],
        "analog_prop_only": [],
        "analog_prop_plus_parent": [],
        "analog_prop_plus_parent_bio": [],
    }
    f0_rec64 = {k: 0 for k in f0_metrics}
    f0_top1 = {k: 0 for k in f0_metrics}
    f0_top5 = {k: 0 for k in f0_metrics}
    for mid in f0_mids:
        truth = truth_by_mid[mid]
        sub = c_sel.filter(pl.col("qid") == mid)
        nb = nb_all_128.get(mid)
        if sub.height == 0:
            for k in f0_metrics:
                f0_metrics[k].append(0.0)
            continue
        iks = sub["ik14"].to_list()
        psim = sub["parent_sim"].to_numpy().astype(np.float32)
        bio = sub["bio_score"].to_numpy().astype(np.float32)
        prop = np.zeros(sub.height, dtype=np.float32)
        if nb:
            r_valid = [(j, s2i[ref_smiles[rk]]) for j, rk in enumerate(nb["ref_key"][:32]) if rk in ref_smiles and ref_smiles[rk] in s2i]
            if r_valid:
                rv = np.array([x[0] for x in r_valid], dtype=np.int64)
                ri = np.array([x[1] for x in r_valid], dtype=np.int64)
                ci = np.array([cs2i[s] for s in sub["smiles"].to_list()], dtype=np.int64)
                t_m2, t_multi = analog_score.multi_fp_tanimoto(c_packed[ci], packed[ri], device=device)
                f_cons = analog_score.formula_consistency_matrix(c_forms[ci], forms[ri])
                sc_d = analog_score.neighbor_propagation_scores(
                    t_m2,
                    t_multi,
                    f_cons,
                    iks,
                    [nb["ref_key"][j] for j in rv.tolist()],
                    nb["sim_joint"][rv],
                    nb["sim_unshifted"][rv],
                    nb["sim_shifted"][rv],
                    nb["n_unshifted"][rv],
                    nb["n_shifted"][rv],
                    nb["is_plausible_edit"][rv],
                    nb["n_spec_hits"][rv],
                )
                prop = sc_d["joint_chem"]
        score_map = {
            "bio_only": bio,
            "parent_sim_only": psim + 0.01 * bio,
            "analog_prop_only": prop,
            "analog_prop_plus_parent": prop + 0.5 * psim,
            "analog_prop_plus_parent_bio": prop + 0.5 * psim + 0.08 * bio,
        }
        for k, arr in score_map.items():
            ord_k = np.argsort(-arr)
            ranked = [iks[i] for i in ord_k[:64].tolist()]
            rr = _rr_at_25(ranked, truth)
            f0_metrics[k].append(rr)
            if rr >= 1.0:
                f0_top1[k] += 1
            if rr >= 0.2:
                f0_top5[k] += 1
            if truth in ranked:
                f0_rec64[k] += 1

    f0_rerank_report = {
        "n_f0": len(f0_mids),
        "true_parent_in_analog_top": seed_hit_top,
        "methods": {
            k: {
                "rr25": round(float(np.mean(v)), 4),
                "top1": round(f0_top1[k] / len(f0_mids), 4),
                "top5": round(f0_top5[k] / len(f0_mids), 4),
                "rec64": round(f0_rec64[k] / len(f0_mids), 4),
            }
            for k, v in f0_metrics.items()
        },
    }
    print(f"[c3] fold-0 candidate reranking: {json.dumps(f0_rerank_report)}", flush=True)

    tasks = []
    for mid in c3_mids:
        nb = nb_all_128.get(mid)
        seeds = []
        if nb:
            for rk, rnm, sj in zip(nb["ref_key"][:32], nb["ref_nm"][:32].tolist(), nb["sim_joint"][:32].tolist(), strict=True):
                if sj < 0.10:
                    continue
                sm = ref_smiles.get(rk)
                if sm:
                    seeds.append((rk, sm, float(rnm), float(sj)))
        tasks.append((mid, float(qmass_by_mid[mid]), seeds))

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        gen_results = dict(ex.map(_analog_edit_worker, tasks))

    gen_smis = sorted({smi for lst in gen_results.values() for _, smi, _, _ in lst})
    gs2i = {s: i for i, s in enumerate(gen_smis)}
    g_packed, g_forms, _ = analog_score.compute_multi_fp(gen_smis, workers=workers)

    gen_rr_all, gen_rr_f0 = [], []
    gen_reached_all, gen_reached_f0 = 0, 0
    gen_top1_all, gen_top5_all = 0, 0
    gen_top1_f0, gen_top5_f0 = 0, 0
    gen_counts = []
    for mid in c3_mids:
        truth = truth_by_mid[mid]
        lst = gen_results.get(mid, [])
        gen_counts.append(len(lst))
        iks = [x[0] for x in lst]
        is_hit = truth in iks
        if is_hit:
            gen_reached_all += 1
            if fold_by_mid[mid] == 0:
                gen_reached_f0 += 1
        if not lst:
            rr = 0.0
        else:
            nb = nb_all_128.get(mid)
            p_sim = np.array([x[3] for x in lst], dtype=np.float32)
            prop = np.zeros(len(lst), dtype=np.float32)
            if nb:
                r_valid = [(j, s2i[ref_smiles[rk]]) for j, rk in enumerate(nb["ref_key"][:32]) if rk in ref_smiles and ref_smiles[rk] in s2i]
                if r_valid:
                    rv = np.array([x[0] for x in r_valid], dtype=np.int64)
                    ri = np.array([x[1] for x in r_valid], dtype=np.int64)
                    ci = np.array([gs2i[x[1]] for x in lst], dtype=np.int64)
                    t_m2, t_multi = analog_score.multi_fp_tanimoto(g_packed[ci], packed[ri], device=device)
                    f_cons = analog_score.formula_consistency_matrix(g_forms[ci], forms[ri])
                    sc_d = analog_score.neighbor_propagation_scores(
                        t_m2,
                        t_multi,
                        f_cons,
                        iks,
                        [nb["ref_key"][j] for j in rv.tolist()],
                        nb["sim_joint"][rv],
                        nb["sim_unshifted"][rv],
                        nb["sim_shifted"][rv],
                        nb["n_unshifted"][rv],
                        nb["n_shifted"][rv],
                        nb["is_plausible_edit"][rv],
                        nb["n_spec_hits"][rv],
                    )
                    prop = sc_d["joint_chem"]
            sc = prop + 0.5 * p_sim
            ord_g = np.argsort(-sc)
            ranked = [iks[i] for i in ord_g[:25].tolist()]
            rr = _rr_at_25(ranked, truth)
        gen_rr_all.append(rr)
        if rr >= 1.0:
            gen_top1_all += 1
        if rr >= 0.2:
            gen_top5_all += 1
        if fold_by_mid[mid] == 0:
            gen_rr_f0.append(rr)
            if rr >= 1.0:
                gen_top1_f0 += 1
            if rr >= 0.2:
                gen_top5_f0 += 1

    analog_gen_report = {
        "n_all": len(c3_mids),
        "n_f0": len(f0_mids),
        "median_cands": float(np.median(gen_counts)),
        "mean_cands": round(float(np.mean(gen_counts)), 1),
        "all_reached": f"{gen_reached_all}/{len(c3_mids)} ({gen_reached_all / len(c3_mids):.4f})",
        "all_rr25": round(float(np.mean(gen_rr_all)), 4),
        "all_top1": round(gen_top1_all / len(c3_mids), 4),
        "all_top5": round(gen_top5_all / len(c3_mids), 4),
        "f0_reached": f"{gen_reached_f0}/{len(f0_mids)} ({gen_reached_f0 / len(f0_mids):.4f})",
        "f0_rr25": round(float(np.mean(gen_rr_f0)), 4),
        "f0_top1": round(gen_top1_f0 / len(f0_mids), 4),
        "f0_top5": round(gen_top5_f0 / len(f0_mids), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[c3] analog-seeded 1-edit generation (weight-free): {json.dumps(analog_gen_report)}", flush=True)
    return {
        "parent_proximity_180": prox_report,
        "f0_candidate_rerank": f0_rerank_report,
        "analog_seeded_1edit_gen": analog_gen_report,
    }


def _eval_standalone(
    df_cls: pl.DataFrame,
    df_all: pl.DataFrame,
    ref_smiles: dict[str, str],
    device: torch.device,
    workers: int,
) -> dict:
    t0 = time.time()
    bags = pl.read_parquet(panel.PANEL / "staged_bags.parquet", columns=["molecule_id", "key", "query_mass", "batch", "cluster", "cell", "population"])
    rem = pl.read_parquet(panel.PANEL / "removal.parquet", columns=["molecule_id", "class"])
    bags = bags.join(rem, on="molecule_id", how="left")

    coco26 = (
        pl.read_parquet(
            ROOT / "data/tmp/public_cal_20261212/ds/casmi26-coconut-202609/coconut_structures.parquet",
            columns=["inchikey", "canonical_smiles", "exact_mass"],
        )
        .filter(pl.col("inchikey").is_not_null() & pl.col("canonical_smiles").is_not_null() & pl.col("exact_mass").is_finite())
        .select(
            key=pl.col("inchikey").str.slice(0, 14),
            smiles=pl.col("canonical_smiles"),
            mass=pl.col("exact_mass").cast(pl.Float64),
        )
    )
    coco = pl.read_parquet(ROOT / "data/tmp/public_cal_20261212/ds/coconut-casmi26-candidates/coco_candidates.parquet").select(
        key=pl.col("inchikey14"), smiles=pl.col("smiles"), mass=pl.col("monoisotopic_mass").cast(pl.Float64)
    )
    bio = pl.read_parquet(ROOT / "data/tmp/public_cal_20261212/ds/chebi-lipidmaps-casmi26/bio_candidates.parquet").select(
        key=pl.col("inchikey14"), smiles=pl.col("smiles"), mass=pl.col("monoisotopic_mass").cast(pl.Float64)
    )
    ext_p = ROOT / "data/tmp/crossfit_20261212/catalogue/ext.parquet"
    parts = [coco26, coco, bio]
    if ext_p.exists():
        ext_df = pl.read_parquet(ext_p, columns=["metric_key", "smiles"])
        ext_m = np.load(ROOT / "data/tmp/crossfit_20261212/catalogue/ext_mass.npy")
        parts.append(pl.DataFrame({"key": ext_df["metric_key"], "smiles": ext_df["smiles"], "mass": ext_m.astype(np.float64)}))
    train_s = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles", "mass"])
    parts.append(train_s.with_columns(pl.col("mass").cast(pl.Float64)))

    pool = (
        pl.concat(parts)
        .filter(pl.col("key").is_not_null() & pl.col("smiles").is_not_null() & pl.col("mass").is_finite())
        .unique("key", keep="first")
        .sort("mass")
    )
    p_mass = pool["mass"].to_numpy().astype(np.float64)
    p_keys = pool["key"].to_list()
    p_smis = pool["smiles"].to_list()
    print(f"[standalone] candidate pool size={pool.height:,} loaded in {time.time() - t0:.1f}s", flush=True)

    mids = bags["molecule_id"].to_list()
    qmasses = bags["query_mass"].to_numpy().astype(np.float64)
    truths = dict(zip(mids, bags["key"].to_list(), strict=True))
    nb_cls = _group_neighbors(df_cls, max_k=32)
    nb_all = _group_neighbors(df_all, max_k=32)

    q_cands: dict[str, np.ndarray] = {}
    needed_pool_idx: set[int] = set()
    for mid, qm in zip(mids, qmasses.tolist(), strict=True):
        if not np.isfinite(qm):
            q_cands[mid] = np.empty(0, dtype=np.int64)
            continue
        tol = max(0.015, 15e-6 * max(abs(qm), 200.0))
        lo = int(np.searchsorted(p_mass, qm - tol, "left"))
        hi = int(np.searchsorted(p_mass, qm + tol, "right"))
        idx = np.arange(lo, hi, dtype=np.int64)
        q_cands[mid] = idx
        needed_pool_idx.update(idx.tolist())

    all_smis_set = {p_smis[i] for i in needed_pool_idx}
    for nb in (nb_cls, nb_all):
        for rec in nb.values():
            for rk in rec["ref_key"]:
                sm = ref_smiles.get(rk)
                if sm:
                    all_smis_set.add(sm)
    uniq_s = sorted(all_smis_set)
    s2i = {s: i for i, s in enumerate(uniq_s)}
    packed, forms, _ = analog_score.compute_multi_fp(uniq_s, workers=workers)
    print(f"[standalone] featurized {len(uniq_s):,} unique SMILES in {time.time() - t0:.1f}s", flush=True)

    rem_b = pl.read_parquet(panel.PANEL / "removal_by_batch.parquet")
    bags_by_batch = {int(b[0]): set(g["key"].to_list()) for b, g in bags.group_by("batch")}
    train_keys_set = set(train_s["key"].to_list())
    non_train_keys = set(coco26["key"].to_list()) | set(coco["key"].to_list()) | set(bio["key"].to_list())
    if ext_p.exists():
        non_train_keys |= set(ext_df["metric_key"].to_list())
    train_only_keys = train_keys_set - non_train_keys
    batch_by_mid = dict(zip(mids, bags["batch"].to_list(), strict=True))
    cls_by_mid = dict(zip(mids, bags["class"].to_list(), strict=True))
    del rem_b

    variants = ("classic_max", "joint_m2", "joint_multi", "joint_chem", "joint_chem_c1")
    out_tables: dict[tuple[str, str], tuple[list[str], list[int], list[str]]] = {
        (v, arm): ([], [], []) for v in variants for arm in ("class", "all")
    }

    for arm, nb_map in (("class", nb_cls), ("all", nb_all)):
        for mid in mids:
            idx = q_cands[mid]
            if len(idx) == 0:
                continue
            b_id = batch_by_mid[mid]
            forb = bags_by_batch[b_id] if arm == "all" else {k for k in bags_by_batch[b_id] if k in train_only_keys and (cls_by_mid[mid] > 1 or k != truths[mid])}
            keep = [i for i in idx.tolist() if not (p_keys[i] in train_only_keys and p_keys[i] in forb)]
            if not keep:
                continue
            cks = [p_keys[i] for i in keep]
            ci = np.array([s2i[p_smis[i]] for i in keep], dtype=np.int64)
            nb = nb_map.get(mid)
            if nb is None:
                continue
            r_valid = [(j, s2i[ref_smiles[rk]]) for j, rk in enumerate(nb["ref_key"]) if rk in ref_smiles and ref_smiles[rk] in s2i]
            if not r_valid:
                continue
            rv = np.array([x[0] for x in r_valid], dtype=np.int64)
            ri = np.array([x[1] for x in r_valid], dtype=np.int64)
            t_m2, t_multi = analog_score.multi_fp_tanimoto(packed[ci], packed[ri], device=device)
            f_cons = analog_score.formula_consistency_matrix(forms[ci], forms[ri])
            sc_d = analog_score.neighbor_propagation_scores(
                t_m2,
                t_multi,
                f_cons,
                cks,
                [nb["ref_key"][j] for j in rv.tolist()],
                nb["sim_joint"][rv],
                nb["sim_unshifted"][rv],
                nb["sim_shifted"][rv],
                nb["n_unshifted"][rv],
                nb["n_shifted"][rv],
                nb["is_plausible_edit"][rv],
                nb["n_spec_hits"][rv],
            )
            for v in variants:
                arr = sc_d[v]
                ord_v = np.argsort(-arr)[:25]
                ms_o, rks_o, ks_o = out_tables[(v, arm)]
                for r_i, p_i in enumerate(ord_v.tolist()):
                    ms_o.append(mid)
                    rks_o.append(r_i)
                    ks_o.append(cks[p_i])

    ann = pl.read_parquet(panel.PANEL / "annotated_cal.parquet")
    ann_truth = dict(zip(ann["molecule_id"].to_list(), ann["key"].to_list(), strict=True))
    ann_cell = dict(zip(ann["molecule_id"].to_list(), ann["cat_stratum"].to_list(), strict=True))
    ann_pop = dict(zip(ann["molecule_id"].to_list(), ann["population"].fill_null("").to_list(), strict=True))

    report: dict[str, dict] = {}
    for v in variants:
        report[v] = {}
        for arm in ("class", "all"):
            ms_o, rks_o, ks_o = out_tables[(v, arm)]
            df_out = pl.DataFrame({"molecule_id": ms_o, "rank": pl.Series(rks_o, dtype=pl.Int32), "key": ks_o})
            df_out.write_parquet(ANALOG_DIR / f"standalone_{v}__{arm}.parquet")
            by_m: dict[str, list[str]] = {}
            for m, k in zip(ms_o, ks_o, strict=True):
                by_m.setdefault(m, []).append(k)
            cells = ("c1_np", "c1_other", "c2_np_lowlit", "c2_np_not_pc", "c2_other_lowlit")
            cell_res = {}
            for c in cells:
                c_mids = [m for m in mids if ann_cell.get(m) == c and (c != "c1_np" or ann_pop.get(m, "") == "")]
                rrs = [_rr_at_25(by_m.get(m, []), ann_truth[m]) for m in c_mids]
                cell_res[c] = round(float(np.mean(rrs)), 4) if rrs else 0.0
            report[v][arm] = cell_res
        print(f"[standalone:{v}] cls={report[v]['class']} | all_c1_np={report[v]['all']['c1_np']:.4f}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", default="anchor4,c3,standalone")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_cls = pl.read_parquet(ANALOG_DIR / "analog_neighbors_class.parquet")
    df_all = pl.read_parquet(ANALOG_DIR / "analog_neighbors_all.parquet")
    ref_smiles = _load_ref_smiles()
    todo = {x.strip() for x in args.benchmarks.split(",") if x.strip()}
    results: dict[str, dict] = {}
    if "anchor4" in todo:
        results["anchor4"] = _eval_anchor4_fusion(df_cls, df_all, ref_smiles, device, args.workers)
    if "c3" in todo:
        results["c3"] = _eval_c3_benchmark(df_all, ref_smiles, device, args.workers)
    if "standalone" in todo:
        results["standalone"] = _eval_standalone(df_cls, df_all, ref_smiles, device, args.workers)
    out_p = ANALOG_DIR / "eval_analog_s2_summary.json"
    merged = json.loads(out_p.read_text()) if out_p.exists() else {}
    merged.update(results)
    out_p.write_text(json.dumps(merged, indent=2) + "\n")
    print(f"wrote summary -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
