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
from casmi.pipeline.crossfit import ROOT, analog_edits, analog_score, c1_gate, panel

ANALOG_DIR = panel.RUNS / "analog_s2"
ISO_RAW_F0 = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0.parquet"
ISO_LUT_F0 = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0_lut.parquet"
C1_GATE_DIR = panel.RUNS / "c1_gate"


def _gen_1edit_worker(
    args: tuple[str, float, list[tuple[str, str, float, float, int, int]]],
) -> tuple[str, list[tuple[str, str, str, str, float, int, int]]]:
    mid, q_nm, seeds = args
    if not np.isfinite(q_nm) or not seeds:
        return mid, []
    tol = max(0.015, 15e-6 * max(abs(q_nm), 200.0))
    smi_best: dict[str, tuple[str, str, float, int, int]] = {}
    for rk, smi, ref_nm, sim_j, nu, ns in seeds:
        dm = q_nm - ref_nm
        for e in analog_edits.ALL_EDITS:
            if abs(e.mass - dm) > tol:
                continue
            if e.kind == "move" and len(smi) > 120:
                continue
            gen_set = analog_edits.apply_extended_edit(smi, e)
            if e.kind == "move" and len(gen_set) > 48:
                gen_set = sorted(gen_set)[:48]
            for g_smi in gen_set:
                prev = smi_best.get(g_smi)
                if prev is None or sim_j > prev[2]:
                    smi_best[g_smi] = (rk, e.name, sim_j, nu, ns)
    items = sorted(smi_best.items(), key=lambda kv: -kv[1][2])[:400]
    cands: dict[str, tuple[str, str, str, float, int, int]] = {}
    for g_smi, (rk, ename, sim_j, nu, ns) in items:
        mk = metric_key(g_smi)
        if not mk:
            continue
        k = mk.decode() if isinstance(mk, bytes) else str(mk)
        prev = cands.get(k)
        if prev is None or sim_j > prev[3]:
            cands[k] = (g_smi, rk, ename, sim_j, nu, ns)
    return mid, [(k, v[0], v[1], v[2], v[3], v[4], v[5]) for k, v in cands.items()]


def _group_nb(df: pl.DataFrame, max_k: int = 32) -> dict[str, list[dict]]:
    sub = df.filter(pl.col("rank") < max_k).sort(["molecule_id", "rank"])
    out: dict[str, list[dict]] = {}
    for r in sub.iter_rows(named=True):
        out.setdefault(r["molecule_id"], []).append(r)
    return out


def _score_cand_set(
    cand_keys: list[str],
    cand_idx: np.ndarray,
    rlist: list[dict],
    ref_smi: dict[str, str],
    s2i: dict[str, int],
    packed: np.ndarray,
    forms: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    n_c = len(cand_keys)
    if n_c == 0 or not rlist:
        return np.zeros(n_c, dtype=np.float32)
    r_valid = [(j, s2i[ref_smi[r["ref_key"]]]) for j, r in enumerate(rlist) if r["ref_key"] in ref_smi and ref_smi[r["ref_key"]] in s2i]
    if not r_valid:
        return np.zeros(n_c, dtype=np.float32)
    ri = np.array([x[1] for x in r_valid], dtype=np.int64)
    c_ok = cand_idx >= 0
    p_cand = np.zeros((n_c, packed.shape[1]), dtype=np.uint8)
    f_cand = np.zeros((n_c, 16), dtype=np.int16)
    if c_ok.any():
        p_cand[c_ok] = packed[cand_idx[c_ok]]
        f_cand[c_ok] = forms[cand_idx[c_ok]]
    t_m2, t_multi = analog_score.multi_fp_tanimoto(p_cand, packed[ri], device=device)
    f_cons = analog_score.formula_consistency_matrix(f_cand, forms[ri])
    r_sub = [rlist[x[0]] for x in r_valid]
    sc_d = analog_score.neighbor_propagation_scores(
        t_m2,
        t_multi,
        f_cons,
        cand_keys,
        [r["ref_key"] for r in r_sub],
        np.array([r["sim_joint"] for r in r_sub], dtype=np.float32),
        np.array([r["sim_unshifted"] for r in r_sub], dtype=np.float32),
        np.array([r["sim_shifted"] for r in r_sub], dtype=np.float32),
        np.array([r["n_unshifted"] for r in r_sub], dtype=np.int16),
        np.array([r["n_shifted"] for r in r_sub], dtype=np.int16),
        np.array([r["is_plausible_edit"] for r in r_sub], dtype=np.bool_),
        np.array([r["n_spec_hits"] for r in r_sub], dtype=np.int32),
    )
    return sc_d["joint_chem"]


def _insert_at(base_list: list[str], extra: list[str], start_pos: int, max_len: int = 25) -> list[str]:
    if not extra:
        return base_list[:max_len]
    seen = set(base_list[:start_pos])
    prefix = list(base_list[:start_pos])
    tail = [k for k in base_list[start_pos:] if k not in seen]
    ins = [k for k in extra if k not in seen]
    seen.update(ins)
    tail = [k for k in tail if k not in seen]
    return (prefix + ins + tail)[:max_len]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ann = pl.read_parquet(panel.PANEL / "annotated_cal.parquet")
    bags_q = pl.read_parquet(panel.PANEL / "staged_bags.parquet", columns=["molecule_id", "query_mass"])
    ann_f0 = ann.filter(pl.col("fold") == 0).join(bags_q, on="molecule_id", how="left")
    f0_mids = sorted(ann_f0["molecule_id"].to_list())
    qmass_by_mid = dict(zip(ann_f0["molecule_id"].to_list(), ann_f0["query_mass"].to_list(), strict=True))
    truth_by_mid = dict(zip(ann_f0["molecule_id"].to_list(), ann_f0["key"].to_list(), strict=True))

    raw = pl.read_parquet(ISO_RAW_F0).join(pl.read_parquet(ISO_LUT_F0), on="row", how="left")
    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles"])
    ref_smi = dict(zip(struct["key"].to_list(), struct["smiles"].to_list(), strict=True))

    gate_raw = c1_gate.C1Gate.load(C1_GATE_DIR / "c1_gate_f0.json")
    gate = c1_gate.C1Gate(
        **{**gate_raw.to_dict(), "feature_names": gate_raw.feature_names, "mean": gate_raw.mean, "spread": gate_raw.spread, "weight": gate_raw.weight, "neural_temp": 1.0, "absent_floor": 0.50}
    )
    lib_by_arm: dict[str, dict[str, list[dict]]] = {}
    for arm in ("class", "all"):
        df_l = pl.read_parquet(C1_GATE_DIR / f"lib_features_{arm}.parquet").filter(pl.col("molecule_id").is_in(f0_mids)).sort(["molecule_id", "rank"])
        d: dict[str, list[dict]] = {}
        for r in df_l.iter_rows(named=True):
            d.setdefault(r["molecule_id"], []).append(r)
        lib_by_arm[arm] = d

    nb_by_arm: dict[str, dict[str, list[dict]]] = {}
    for arm in ("class", "all"):
        df_nb = pl.read_parquet(ANALOG_DIR / f"analog_neighbors_{arm}.parquet").filter(pl.col("molecule_id").is_in(f0_mids))
        nb_by_arm[arm] = _group_nb(df_nb, max_k=32)

    st_by_arm: dict[str, dict[str, list[str]]] = {}
    for arm in ("class", "all"):
        df_st = pl.read_parquet(ANALOG_DIR / f"standalone_joint_chem__{arm}.parquet").filter(pl.col("molecule_id").is_in(f0_mids)).sort(["molecule_id", "rank"])
        d_st: dict[str, list[str]] = {}
        for m, k in zip(df_st["molecule_id"].to_list(), df_st["key"].to_list(), strict=True):
            d_st.setdefault(m, []).append(k)
        st_by_arm[arm] = d_st

    coco26 = pl.read_parquet(
        ROOT / "data/tmp/public_cal_20261212/ds/casmi26-coconut-202609/coconut_structures.parquet",
        columns=["inchikey", "canonical_smiles"],
    ).filter(pl.col("inchikey").is_not_null() & pl.col("canonical_smiles").is_not_null())
    pool_smi: dict[str, str] = dict(zip(coco26["inchikey"].str.slice(0, 14).to_list(), coco26["canonical_smiles"].to_list(), strict=True))
    for p_path, kcol, scol in (
        (ROOT / "data/tmp/public_cal_20261212/ds/coconut-casmi26-candidates/coco_candidates.parquet", "inchikey14", "smiles"),
        (ROOT / "data/tmp/public_cal_20261212/ds/chebi-lipidmaps-casmi26/bio_candidates.parquet", "inchikey14", "smiles"),
        (ROOT / "data/tmp/crossfit_20261212/catalogue/ext.parquet", "metric_key", "smiles"),
    ):
        if p_path.exists():
            d_p = pl.read_parquet(p_path, columns=[kcol, scol]).drop_nulls()
            for k, s in zip(d_p[kcol].to_list(), d_p[scol].to_list(), strict=True):
                pool_smi.setdefault(k, s)
    for k, s in ref_smi.items():
        pool_smi.setdefault(k, s)

    gen_by_arm: dict[str, dict[str, list[tuple[str, str, str, str, float, int, int]]]] = {}
    ctx = mp.get_context("spawn")
    for arm in ("class", "all"):
        tasks = []
        for mid in f0_mids:
            qm = float(qmass_by_mid[mid]) if qmass_by_mid[mid] is not None else float("nan")
            seeds = []
            for r in nb_by_arm[arm].get(mid, []):
                if r["sim_joint"] < 0.12:
                    continue
                sm = ref_smi.get(r["ref_key"])
                if sm:
                    seeds.append((r["ref_key"], sm, float(r["ref_nm"]), float(r["sim_joint"]), int(r["n_unshifted"]), int(r["n_shifted"])))
            tasks.append((mid, qm, seeds))
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            gen_by_arm[arm] = dict(ex.map(_gen_1edit_worker, tasks))
        print(f"[unified] generated 1-edit cands arm={arm} for {len(f0_mids)} f0 bags in {time.time() - t0:.1f}s", flush=True)

    all_smis: set[str] = set()
    for s in raw["smiles"].drop_nulls().to_list():
        all_smis.add(s)
    for arm in ("class", "all"):
        for rlist in nb_by_arm[arm].values():
            for r in rlist:
                if r["ref_key"] in ref_smi:
                    all_smis.add(ref_smi[r["ref_key"]])
        for ks in st_by_arm[arm].values():
            for k in ks[:10]:
                if k in pool_smi:
                    all_smis.add(pool_smi[k])
        for lst in gen_by_arm[arm].values():
            for _, smi, _, _, _, _, _ in lst:
                all_smis.add(smi)
    uniq_s = sorted(all_smis)
    s2i = {s: i for i, s in enumerate(uniq_s)}
    packed, forms, _ = analog_score.compute_multi_fp(uniq_s, workers=args.workers)
    print(f"[unified] featurized {len(uniq_s):,} SMILES in {time.time() - t0:.1f}s", flush=True)

    raw_by_mol: dict[str, dict] = {}
    for mid, grp in raw.group_by("molecule_id", maintain_order=True):
        m = str(mid[0])
        ks = grp["key"].fill_null("").to_list()
        smis = grp["smiles"].fill_null("").to_list()
        raw_by_mol[m] = {
            "keys": ks,
            "key_set": set(ks),
            "c_idx": np.array([s2i.get(s, -1) for s in smis], dtype=np.int64),
            "base": (grp["s1"] + grp["cross"] + 0.75 * grp["prior"] + 4.0 * grp["isophys_score"]).to_numpy().astype(np.float64),
            "iso": grp["isophys_score"].to_numpy().astype(np.float64),
        }

    variants = (
        "u0_w16",
        "u1_w24",
        "u2_w24_rescue",
        "u3_w24_rescue_c3tail3",
        "u4_w24_rescue_c3adapt_s2",
        "u5_w24_rescue_c3adapt_s1",
    )
    out_buf: dict[tuple[str, str], tuple[list[str], list[int], list[str]]] = {
        (v, arm): ([], [], []) for v in variants for arm in ("class", "all")
    }

    for arm in ("class", "all"):
        for mid in f0_mids:
            rlist = nb_by_arm[arm].get(mid, [])
            rec = raw_by_mol.get(mid)
            lib_hits = lib_by_arm[arm].get(mid)
            p_c1 = gate.predict_prob(lib_hits[0]) if lib_hits else 0.0

            if rec is not None:
                a4_analog = _score_cand_set(rec["keys"], rec["c_idx"], rlist, ref_smi, s2i, packed, forms, device)
                max_a4_an = float(a4_analog.max()) if len(a4_analog) else 0.0
                max_iso = float(rec["iso"].max()) if len(rec["iso"]) else -99.0
                fused_w16 = [k for k, _, _ in c1_gate.fuse_bayes(rec["keys"], rec["base"] + 16.0 * a4_analog, lib_hits, gate, max_rank=25, mode="bayes_odds", eps_cat=1.0)]
                fused_w24 = [k for k, _, _ in c1_gate.fuse_bayes(rec["keys"], rec["base"] + 24.0 * a4_analog, lib_hits, gate, max_rank=25, mode="bayes_odds", eps_cat=1.0)]
                db_key_set = rec["key_set"]
            else:
                max_a4_an = 0.0
                max_iso = -99.0
                fused_w16 = []
                fused_w24 = []
                db_key_set = set()

            st_ks = st_by_arm[arm].get(mid, [])[:10]
            missing_st = [k for k in st_ks if k not in db_key_set and k in pool_smi]
            rescue_ks: list[str] = []
            max_rescue_an = 0.0
            if missing_st and p_c1 < 0.50:
                m_idx = np.array([s2i[pool_smi[k]] for k in missing_st], dtype=np.int64)
                m_an = _score_cand_set(missing_st, m_idx, rlist, ref_smi, s2i, packed, forms, device)
                max_rescue_an = float(m_an.max()) if len(m_an) else 0.0
                ord_m = np.argsort(-m_an)
                for idx_m in ord_m[:3].tolist():
                    if float(m_an[idx_m]) > max(max_a4_an * 0.90, 0.08):
                        rescue_ks.append(missing_st[idx_m])
            max_db_an = max(max_a4_an, max_rescue_an)
            list_u2 = _insert_at(fused_w24, rescue_ks, start_pos=1 if max_a4_an < 0.15 else 2) if rescue_ks else list(fused_w24)
            if not list_u2 and st_ks:
                list_u2 = st_ks[:25]

            gen_lst = [x for x in gen_by_arm[arm].get(mid, []) if x[0] not in db_key_set and x[0] not in set(st_ks)]
            gen_ranked: list[str] = []
            best_gen_prop = 0.0
            best_gen_psim = 0.0
            if gen_lst:
                g_ks = [x[0] for x in gen_lst]
                g_idx = np.array([s2i[x[1]] for x in gen_lst], dtype=np.int64)
                g_psim = np.array([x[4] for x in gen_lst], dtype=np.float32)
                g_prop = _score_cand_set(g_ks, g_idx, rlist, ref_smi, s2i, packed, forms, device)
                g_sc = g_prop + 0.5 * g_psim
                ord_g = np.argsort(-g_sc)[:8]
                gen_ranked = [g_ks[i] for i in ord_g.tolist()]
                best_gen_prop = float(g_prop[ord_g[0]])
                best_gen_psim = float(g_psim[ord_g[0]])

            strong_c3 = bool(gen_ranked) and p_c1 < 0.25 and best_gen_psim >= 0.30 and best_gen_prop > max_db_an * 1.10
            very_strong_c3 = bool(gen_ranked) and p_c1 < 0.15 and best_gen_psim >= 0.45 and best_gen_prop > max_db_an * 1.25 and max_iso < -4.5

            list_u3 = _insert_at(list_u2, gen_ranked[:4], start_pos=3) if (gen_ranked and p_c1 < 0.35 and best_gen_psim >= 0.25) else list(list_u2)
            list_u4 = _insert_at(list_u2, gen_ranked[:4], start_pos=1 if strong_c3 else 3) if (gen_ranked and p_c1 < 0.35 and best_gen_psim >= 0.25) else list(list_u2)
            list_u5 = _insert_at(list_u2, gen_ranked[:5], start_pos=0 if very_strong_c3 else (1 if strong_c3 else 3)) if (gen_ranked and p_c1 < 0.35 and best_gen_psim >= 0.25) else list(list_u2)

            for v, preds in (
                ("u0_w16", fused_w16),
                ("u1_w24", fused_w24),
                ("u2_w24_rescue", list_u2),
                ("u3_w24_rescue_c3tail3", list_u3),
                ("u4_w24_rescue_c3adapt_s2", list_u4),
                ("u5_w24_rescue_c3adapt_s1", list_u5),
            ):
                ms_o, rks_o, ks_o = out_buf[(v, arm)]
                for ri, pk in enumerate(preds[:25]):
                    ms_o.append(mid)
                    rks_o.append(ri)
                    ks_o.append(pk)

    summary = {}
    for v in variants:
        summary[v] = {}
        for arm in ("class", "all"):
            ms_o, rks_o, ks_o = out_buf[(v, arm)]
            pl.DataFrame({"molecule_id": ms_o, "rank": pl.Series(rks_o, dtype=pl.Int32), "key": ks_o}).write_parquet(
                ANALOG_DIR / f"anchor4_ext_{v}__{arm}.parquet"
            )
            by_m: dict[str, list[str]] = {}
            for m, k in zip(ms_o, ks_o, strict=True):
                by_m.setdefault(m, []).append(k)
            rrs = {}
            for lbl, flt in (
                ("all_f0", pl.lit(True)),
                ("c1_np", (pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("population").is_null()),
                ("c1_oth", (pl.col("class") == 1) & (pl.col("kind") != "np") & pl.col("population").is_null()),
                ("np_not_pc", pl.col("cat_stratum") == "np_not_pc"),
                ("c2_oth_lo", (pl.col("class") == 2) & (pl.col("kind") != "np") & (pl.col("cat_stratum") == "pc_lowlit") & pl.col("tims")),
                ("c3_np", (pl.col("class") == 3) & (pl.col("kind") == "np")),
                ("c3_oth_tims", (pl.col("class") == 3) & (pl.col("kind") != "np") & pl.col("tims")),
            ):
                ms_s = ann_f0.filter(flt)["molecule_id"].to_list()
                vals = [next((1.0 / (i + 1) for i, k in enumerate(by_m.get(m, [])[:25]) if k == truth_by_mid[m]), 0.0) for m in ms_s]
                rrs[lbl] = round(float(np.mean(vals)), 4) if vals else 0.0
            summary[v][arm] = rrs
        print(f"[unified:{v}] cls={summary[v]['class']}", flush=True)

    (ANALOG_DIR / "eval_anchor4_unified_ext_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
