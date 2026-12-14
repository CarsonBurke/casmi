from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

import casmi.models
from casmi.core.chem import metric_key
from casmi.pipeline.crossfit import (
    ROOT,
    analog_bridge,
    analog_edits,
    analog_engine,
    analog_score,
    c1_gate,
    panel,
)

ANALOG_DIR = panel.RUNS / "analog_s2"
ISO_RAW_F0 = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0.parquet"
ISO_LUT_F0 = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0_lut.parquet"
ISO_CKPT = ROOT / "runs/isophys/f0_p2/last.pt"
ISO_SRC = ROOT / "data/tmp/isophys_src/casmi/models"
C1_GATE_DIR = panel.RUNS / "c1_gate"


def _raw_ce_list(val: object) -> list[float]:
    if val is None:
        return []
    if isinstance(val, (int, float)):
        return [float(val)] if np.isfinite(float(val)) else []
    if isinstance(val, (list, tuple)):
        return [float(x) for x in val if x is not None and np.isfinite(float(x))]
    out: list[float] = []
    for tok in str(val).replace(";", ",").replace("/", ",").split(","):
        tok = tok.strip().lower().replace("ev", "").replace("v", "").strip()
        try:
            f = float(tok)
            if np.isfinite(f):
                out.append(f)
        except ValueError:
            pass
    return out


def _gen_1edit_worker(
    args: tuple[str, float, list[tuple[str, str, float, float, int, int]], bool],
) -> tuple[str, list[tuple[str, str, str, str, float, int, int]]]:
    mid, q_nm, seeds, use_2edits = args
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
            for g_smi in gen_set:
                prev = smi_best.get(g_smi)
                if prev is None or sim_j > prev[2]:
                    smi_best[g_smi] = (rk, e.name, sim_j, nu, ns)
        if use_2edits and s_idx < 8 and sim_j >= 0.30:
            for g_smi, tag in analog_edits.apply_targeted_2edits(smi, dm, tol, max_mid=12, max_out=48):
                eff_sim = sim_j * 0.85
                prev = smi_best.get(g_smi)
                if prev is None or eff_sim > prev[2]:
                    smi_best[g_smi] = (rk, tag, eff_sim, nu, ns)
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
    *,
    withhold_own: bool = False,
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
        withhold_own=withhold_own,
    )
    return sc_d["joint_chem"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analog-dir", type=Path, default=ANALOG_DIR)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--iso-workers", type=int, default=8)
    ap.add_argument("--max-gen-per-bag", type=int, default=64)
    ap.add_argument("--use-2edits", action="store_true")
    ap.add_argument("--use-bridge", action="store_true")
    ap.add_argument("--bridge-top-k", type=int, default=24)
    ap.add_argument("--bridge-min-tani", type=float, default=0.30)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()
    analog_dir = args.analog_dir

    if str(ISO_SRC) not in casmi.models.__path__:
        casmi.models.__path__.append(str(ISO_SRC))
    from casmi.models.isophys.score import (
        SmilesRecordResolver,
        load_isophys_checkpoint,
        score_raw_bags_candidates,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ann = pl.read_parquet(panel.PANEL / "annotated_cal.parquet")
    bags_q = pl.read_parquet(panel.PANEL / "staged_bags.parquet", columns=["molecule_id", "query_mass"])
    ann_f0 = ann.filter(pl.col("fold") == 0).join(bags_q, on="molecule_id", how="left")
    f0_mids = sorted(ann_f0["molecule_id"].to_list())
    qmass_by_mid = dict(zip(ann_f0["molecule_id"].to_list(), ann_f0["query_mass"].to_list(), strict=True))
    truth_by_mid = dict(zip(ann_f0["molecule_id"].to_list(), ann_f0["key"].to_list(), strict=True))

    batches = sorted(ann_f0["batch"].unique().to_list())
    q_df = pl.concat(
        [pl.read_parquet(panel.QUERIES / f"batch{int(b):02d}/test.parquet").filter(pl.col("molecule_id").is_in(f0_mids)) for b in batches]
    )
    q_scans: dict[str, list[dict]] = {}
    for row in q_df.iter_rows(named=True):
        q_scans.setdefault(str(row["molecule_id"]), []).append({
            "mz": np.asarray(row["ms2_mzs"] or [], dtype=np.float64),
            "intensity": np.asarray(row["ms2_normalized_intensities"] or [], dtype=np.float32),
            "precursor_mz": float(row["precursor_mz"]) if row["precursor_mz"] is not None else float("nan"),
            "adduct": str(row["adduct"] or "[M+H]+"),
            "ce": _raw_ce_list(row.get("collision_energy_ev")),
        })

    raw = pl.read_parquet(ISO_RAW_F0).join(pl.read_parquet(ISO_LUT_F0), on="row", how="left")
    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles"])
    ref_smi = dict(zip(struct["key"].to_list(), struct["smiles"].to_list(), strict=True))
    ext_smi_p = analog_dir / "ext_smiles.parquet"
    if ext_smi_p.exists():
        ext_df = pl.read_parquet(ext_smi_p)
        for k, s in zip(ext_df["key"].to_list(), ext_df["smiles"].to_list(), strict=True):
            ref_smi.setdefault(k, s)

    gate_raw = c1_gate.C1Gate.load(C1_GATE_DIR / "c1_gate_f0.json")

    def _make_gate(ntemp: float) -> c1_gate.C1Gate:
        return c1_gate.C1Gate(
            **{
                **gate_raw.to_dict(),
                "feature_names": gate_raw.feature_names,
                "mean": gate_raw.mean,
                "spread": gate_raw.spread,
                "weight": gate_raw.weight,
                "neural_temp": ntemp,
                "absent_floor": 0.50,
            }
        )

    lib_by_arm: dict[str, dict[str, list[dict]]] = {}
    nb_by_arm: dict[str, dict[str, list[dict]]] = {}
    st_by_arm: dict[str, dict[str, list[str]]] = {}
    for arm in ("class", "all"):
        df_l = pl.read_parquet(C1_GATE_DIR / f"lib_features_{arm}.parquet").filter(pl.col("molecule_id").is_in(f0_mids)).sort(["molecule_id", "rank"])
        dl: dict[str, list[dict]] = {}
        for r in df_l.iter_rows(named=True):
            dl.setdefault(r["molecule_id"], []).append(r)
        lib_by_arm[arm] = dl
        nb_by_arm[arm] = _group_nb(pl.read_parquet(analog_dir / f"analog_neighbors_{arm}.parquet").filter(pl.col("molecule_id").is_in(f0_mids)), max_k=32)
        st_p = analog_dir / f"standalone_joint_chem__{arm}.parquet"
        if not st_p.exists():
            st_p = ANALOG_DIR / f"standalone_joint_chem__{arm}.parquet"
        df_st = pl.read_parquet(st_p).filter(pl.col("molecule_id").is_in(f0_mids)).sort(["molecule_id", "rank"])
        ds: dict[str, list[str]] = {}
        for m, k in zip(df_st["molecule_id"].to_list(), df_st["key"].to_list(), strict=True):
            ds.setdefault(m, []).append(k)
        st_by_arm[arm] = ds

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

    batch_by_mid = dict(zip(ann_f0["molecule_id"].to_list(), ann_f0["batch"].to_list(), strict=True))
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
            tasks.append((mid, qm, seeds, args.use_2edits))
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            gen_by_arm[arm] = dict(ex.map(_gen_1edit_worker, tasks))
        print(f"[iso-analog] generated 1/2-edit arm={arm} in {time.time() - t0:.1f}s", flush=True)

    if args.use_bridge:
        b_idx = analog_bridge.AnalogBridgeIndex(workers=args.workers)
        rem_b = pl.read_parquet(panel.PANEL / "removal_by_batch.parquet")
        batches_r = [int(b) for b in rem_b["batch"].to_list()]
        rem_keys_by_arm = {
            "class": dict(zip(batches_r, analog_engine._mol_ids_to_keys(rem_b["remove_molecules"].to_list()), strict=True)),
            "all": dict(zip(batches_r, analog_engine._mol_ids_to_keys(rem_b["remove_molecules_all"].to_list()), strict=True)),
        }
        ref_smis_u = sorted({ref_smi[r["ref_key"]] for arm in ("class", "all") for lst in nb_by_arm[arm].values() for r in lst if r["ref_key"] in ref_smi})
        rs2i = {s: i for i, s in enumerate(ref_smis_u)}
        ref_m2 = analog_bridge.compute_m2_packed(ref_smis_u, workers=args.workers)
        for arm in ("class", "all"):
            b_tasks = []
            for mid in f0_mids:
                qm = float(qmass_by_mid[mid]) if qmass_by_mid[mid] is not None else float("nan")
                rlist = [r for r in nb_by_arm[arm].get(mid, []) if r["sim_joint"] >= 0.15 and r["ref_key"] in ref_smi and ref_smi[r["ref_key"]] in rs2i]
                if not np.isfinite(qm) or not rlist:
                    continue
                rfp = ref_m2[np.array([rs2i[ref_smi[r["ref_key"]]] for r in rlist], dtype=np.int64)]
                rsim = np.array([r["sim_joint"] for r in rlist], dtype=np.float32)
                excl = set(rem_keys_by_arm[arm].get(int(batch_by_mid[mid]), set()))
                for r in rlist:
                    excl.add(str(r["ref_key"]))
                    excl.add(str(r["ref_ik14"]))
                b_seeds = b_idx.select_seeds(
                    qm,
                    rfp,
                    rsim,
                    exclude_ik14s=excl,
                    top_k=args.bridge_top_k,
                    min_bridge_tanimoto=args.bridge_min_tani,
                    device=device,
                )
                if b_seeds:
                    b_tasks.append((mid, b_seeds))
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
                b_outs = list(ex.map(analog_bridge.expand_bridge_seeds, [t[1] for t in b_tasks]))
            for (mid, _), bcands in zip(b_tasks, b_outs, strict=True):
                cur = {x[0]: x for x in gen_by_arm[arm].get(mid, [])}
                for gs, mk_s, p_ik, ename, b_sc, _, _ in bcands:
                    eff_p = min(0.95, float(np.sqrt(max(b_sc, 0.0))))
                    if mk_s not in cur:
                        cur[mk_s] = (mk_s, gs, p_ik, ename, eff_p, 0, 0)
                gen_by_arm[arm][mid] = list(cur.values())
            print(f"[iso-analog] bridge arm={arm} done in {time.time() - t0:.1f}s ({len(b_tasks)} queries)", flush=True)

    all_smis: set[str] = set(raw["smiles"].drop_nulls().to_list())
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
    print(f"[iso-analog] featurized {len(uniq_s):,} SMILES in {time.time() - t0:.1f}s", flush=True)

    raw_by_mol: dict[str, dict] = {}
    for mid_t, grp in raw.group_by("molecule_id", maintain_order=True):
        m = str(mid_t[0])
        ks = grp["key"].fill_null("").to_list()
        smis = grp["smiles"].fill_null("").to_list()
        raw_by_mol[m] = {
            "keys": ks,
            "smiles": smis,
            "key_set": set(ks),
            "c_idx": np.array([s2i.get(s, -1) for s in smis], dtype=np.int64),
            "s1c": (grp["s1"] + grp["cross"] + 0.75 * grp["prior"]).to_numpy().astype(np.float64),
            "iso": grp["isophys_score"].to_numpy().astype(np.float64),
            "base": (grp["s1"] + grp["cross"] + 0.75 * grp["prior"] + 4.0 * grp["isophys_score"]).to_numpy().astype(np.float64),
        }

    to_score_by_mid: dict[str, dict[str, str]] = {m: {} for m in f0_mids}
    precomp: dict[tuple[str, str], dict] = {}
    for arm in ("class", "all"):
        for mid in f0_mids:
            rlist = nb_by_arm[arm].get(mid, [])
            rec = raw_by_mol.get(mid)
            db_set = rec["key_set"] if rec is not None else set()
            a4_an = _score_cand_set(rec["keys"], rec["c_idx"], rlist, ref_smi, s2i, packed, forms, device, withhold_own=False) if rec is not None else np.zeros(0, dtype=np.float32)
            a4_an_wo = _score_cand_set(rec["keys"], rec["c_idx"], rlist, ref_smi, s2i, packed, forms, device, withhold_own=True) if rec is not None else np.zeros(0, dtype=np.float32)

            st_ks = st_by_arm[arm].get(mid, [])[:10]
            resc_ks = [k for k in st_ks if k not in db_set and k in pool_smi]
            resc_smis = [pool_smi[k] for k in resc_ks]
            resc_an = (
                _score_cand_set(resc_ks, np.array([s2i[s] for s in resc_smis], dtype=np.int64), rlist, ref_smi, s2i, packed, forms, device, withhold_own=False)
                if resc_ks
                else np.zeros(0, dtype=np.float32)
            )
            resc_an_wo = (
                _score_cand_set(resc_ks, np.array([s2i[s] for s in resc_smis], dtype=np.int64), rlist, ref_smi, s2i, packed, forms, device, withhold_own=True)
                if resc_ks
                else np.zeros(0, dtype=np.float32)
            )
            for k, s in zip(resc_ks, resc_smis, strict=True):
                to_score_by_mid[mid][k] = s

            gen_raw = [x for x in gen_by_arm[arm].get(mid, []) if x[4] >= 0.20 and x[0] not in db_set and x[0] not in set(st_ks)]
            gen_ks: list[str] = []
            gen_smis: list[str] = []
            gen_an = np.zeros(0, dtype=np.float32)
            gen_psim = np.zeros(0, dtype=np.float32)
            if gen_raw:
                gk = [x[0] for x in gen_raw]
                gs = [x[1] for x in gen_raw]
                gp = np.array([x[4] for x in gen_raw], dtype=np.float32)
                ga = _score_cand_set(gk, np.array([s2i[s] for s in gs], dtype=np.int64), rlist, ref_smi, s2i, packed, forms, device, withhold_own=True)
                ord_g = np.argsort(-(ga + 0.5 * gp))[: args.max_gen_per_bag]
                gen_ks = [gk[i] for i in ord_g.tolist()]
                gen_smis = [gs[i] for i in ord_g.tolist()]
                gen_an = ga[ord_g]
                gen_psim = gp[ord_g]
                for k, s in zip(gen_ks, gen_smis, strict=True):
                    to_score_by_mid[mid][k] = s

            precomp[(arm, mid)] = {
                "a4_an": a4_an,
                "a4_an_wo": a4_an_wo,
                "resc_ks": resc_ks,
                "resc_an": resc_an,
                "resc_an_wo": resc_an_wo,
                "gen_ks": gen_ks,
                "gen_an": gen_an,
                "gen_psim": gen_psim,
            }

    iso_model = load_isophys_checkpoint(ISO_CKPT, device, use_ema=True)
    iso_model._orig_mod = iso_model
    resolver = SmilesRecordResolver(heavy_3cut=True, workers=args.iso_workers, use_cache=False)

    parity_mids = [m for m in f0_mids if m in raw_by_mol and len(raw_by_mol[m]["smiles"]) >= 5][:5]
    p_scans = [q_scans.get(m, []) for m in parity_mids]
    p_smis = [raw_by_mol[m]["smiles"][:5] for m in parity_mids]
    p_out = score_raw_bags_candidates(iso_model, p_scans, p_smis, device, resolver=resolver, use_bilateral=True)
    diffs = [abs(float(p_out[i]["score"][j]) - float(raw_by_mol[m]["iso"][j])) for i, m in enumerate(parity_mids) for j in range(5)]
    print(f"[iso-analog] IsoPhys ROCm parity check (25 pairs): max_abs_diff={max(diffs):.4f}, med_abs_diff={float(np.median(diffs)):.4f}", flush=True)

    score_mids = [m for m in f0_mids if to_score_by_mid[m]]
    score_scans = [q_scans.get(m, []) for m in score_mids]
    score_k_lists = [list(to_score_by_mid[m].keys()) for m in score_mids]
    score_s_lists = [[to_score_by_mid[m][k] for k in ks] for m, ks in zip(score_mids, score_k_lists, strict=True)]
    tot_cands = sum(len(x) for x in score_s_lists)
    t_iso = time.time()
    iso_res = score_raw_bags_candidates(iso_model, score_scans, score_s_lists, device, resolver=resolver, use_bilateral=True)
    print(f"[iso-analog] IsoPhys scored {tot_cands:,} rescue+gen candidates across {len(score_mids)} f0 bags in {time.time() - t_iso:.1f}s", flush=True)

    iso_map: dict[str, dict[str, float]] = {}
    for m, ks, res_d in zip(score_mids, score_k_lists, iso_res, strict=True):
        iso_map[m] = {k: float(v) for k, v in zip(ks, res_d["score"].tolist(), strict=True)}

    c3_diag = {}
    for sname, flt in (
        ("c3_np_f0", (pl.col("class") == 3) & (pl.col("kind") == "np")),
        ("c3_other_tims_f0", (pl.col("class") == 3) & (pl.col("kind") != "np") & pl.col("tims")),
    ):
        ms_s = ann_f0.filter(flt)["molecule_id"].to_list()
        c3_diag[sname] = {}
        for mname, fn in (
            ("analog_only", lambda iso_v, an_v, ps_v: an_v + 0.5 * ps_v),
            ("isophys_only", lambda iso_v, an_v, ps_v: iso_v),
            ("iso_plus_an2", lambda iso_v, an_v, ps_v: iso_v + 2.0 * an_v + 1.0 * ps_v),
            ("iso_plus_an4", lambda iso_v, an_v, ps_v: iso_v + 4.0 * an_v + 1.5 * ps_v),
            ("iso_plus_an6", lambda iso_v, an_v, ps_v: iso_v + 6.0 * an_v + 2.0 * ps_v),
        ):
            rrs, t1, t5 = [], 0, 0
            for m in ms_s:
                pc = precomp[("all", m)]
                gks = pc["gen_ks"]
                if not gks:
                    rrs.append(0.0)
                    continue
                im = iso_map.get(m, {})
                iso_v = np.array([im.get(k, -1e9) for k in gks], dtype=np.float64)
                sc_v = fn(iso_v, pc["gen_an"].astype(np.float64), pc["gen_psim"].astype(np.float64))
                ord_v = np.argsort(-sc_v)[:25]
                ranked = [gks[i] for i in ord_v.tolist()]
                rr = next((1.0 / (i + 1) for i, k in enumerate(ranked) if k == truth_by_mid[m]), 0.0)
                rrs.append(rr)
                if rr >= 1.0:
                    t1 += 1
                if rr >= 0.2:
                    t5 += 1
            c3_diag[sname][mname] = {
                "rr25": round(float(np.mean(rrs)), 4),
                "top1": round(t1 / max(len(ms_s), 1), 4),
                "top5": round(t5 / max(len(ms_s), 1), 4),
            }
    print(f"[iso-analog] C3 standalone with IsoPhys: {json.dumps(c3_diag, indent=2)}", flush=True)

    configs = [
        ("sym_pen2_t100", 24.0, 0.0, 2.0, 0.0, 1.0, False),
        ("sym_pen2_t025", 24.0, 0.0, 2.0, 0.0, 0.25, False),
        ("sym_pen2_t018", 24.0, 0.0, 2.0, 0.0, 0.18, False),
        ("sym_pen2_t012", 24.0, 0.0, 2.0, 0.0, 0.12, False),
        ("sym_pen2_t018_wo", 24.0, 0.0, 2.0, 0.0, 0.18, True),
        ("c3_pen2_t100", 24.0, 0.0, 2.0, 4.0, 1.0, False),
        ("c3_pen2_t025", 24.0, 0.0, 2.0, 4.0, 0.25, False),
        ("c3_pen2_t018", 24.0, 0.0, 2.0, 4.0, 0.18, False),
        ("c3_pen2_t012", 24.0, 0.0, 2.0, 4.0, 0.12, False),
        ("c3_pen2_t018_wo", 24.0, 0.0, 2.0, 4.0, 0.18, True),
    ]

    pfx = f"{args.tag}_" if args.tag else ""
    summary = {"parity_max_diff": round(float(max(diffs)), 5), "c3_standalone": c3_diag, "joint": {}}
    for cname, w_an, resc_pen, c3_pen, ps_w, ntemp, wo in configs:
        gate = _make_gate(ntemp)
        summary["joint"][cname] = {}
        for arm in ("class", "all"):
            ms_o, rks_o, ks_o = [], [], []
            by_m: dict[str, list[str]] = {}
            for mid in f0_mids:
                rec = raw_by_mol.get(mid)
                pc = precomp[(arm, mid)]
                lib_hits = lib_by_arm[arm].get(mid)
                im = iso_map.get(mid, {})
                a4_an_use = pc["a4_an_wo"] if wo else pc["a4_an"]
                resc_an_use = pc["resc_an_wo"] if wo else pc["resc_an"]

                all_ks: list[str] = []
                all_sc: list[float] = []
                if rec is not None and len(rec["keys"]):
                    a4_sc = rec["base"] + w_an * a4_an_use.astype(np.float64)
                    all_ks.extend(rec["keys"])
                    all_sc.extend(a4_sc.tolist())
                    bg_anchor = float(np.quantile(rec["s1c"], 0.75))
                else:
                    bg_anchor = 0.0

                for k, an_v in zip(pc["resc_ks"], resc_an_use.tolist(), strict=True):
                    iv = im.get(k, -1e9)
                    if iv > -1e6:
                        all_ks.append(k)
                        all_sc.append(bg_anchor - resc_pen + 4.0 * iv + w_an * an_v)

                if c3_pen < 500.0:
                    for k, an_v, ps_v in zip(pc["gen_ks"], pc["gen_an"].tolist(), pc["gen_psim"].tolist(), strict=True):
                        if ps_v < 0.20:
                            continue
                        iv = im.get(k, -1e9)
                        if iv > -1e6:
                            all_ks.append(k)
                            all_sc.append(bg_anchor - c3_pen + 4.0 * iv + w_an * an_v + ps_w * ps_v)

                if all_ks:
                    fused = c1_gate.fuse_bayes(all_ks, np.asarray(all_sc, dtype=np.float64), lib_hits, gate, max_rank=25, mode="bayes_odds", eps_cat=1.0)
                    preds = [k for k, _, _ in fused]
                else:
                    preds = [""]
                if not preds:
                    preds = [""]
                by_m[mid] = preds
                for ri, pk in enumerate(preds):
                    ms_o.append(mid)
                    rks_o.append(ri)
                    ks_o.append(pk)

            pl.DataFrame({"molecule_id": ms_o, "rank": pl.Series(rks_o, dtype=pl.Int32), "key": ks_o}).write_parquet(
                analog_dir / f"anchor4_{pfx}{cname}__{arm}.parquet"
            )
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
            summary["joint"][cname][arm] = rrs
        print(f"[iso-analog:{cname}] cls={summary['joint'][cname]['class']}", flush=True)

    (analog_dir / f"eval_anchor4_isophys_analog_{pfx}summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
