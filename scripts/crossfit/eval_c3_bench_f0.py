from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing as mp
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem

from casmi.core.chem import formula_vector, parse_formula, tautomer_enumerator
from casmi.models.inverse.bag.serve import ServeEngine, _pack_test_spectra, load_bag_checkpoint
from casmi.models.inverse.bag.smiles_score import InMemoryMolecules, score_smiles_candidates
from casmi.models.inverse.bag.spectra import MAX_SCANS
from casmi.models.isophys.score import (
    SmilesRecordResolver,
    load_isophys_checkpoint,
    score_raw_bags_candidates,
)
from casmi.pipeline.crossfit import (
    ROOT,
    analog_edits,
    analog_score,
    c3_guided,
    c3_site_score,
    panel,
)

BAG_V41_CKPT = ROOT / "runs/inverse_base/v4_1-s2-f0/last.pt"
ISO_CKPT = ROOT / "runs/isophys/f0_p2/last.pt"
C3_BENCH = panel.RUNS / "c3_bench_f0"
PC_DIR = panel.RUNS / "pubchem_c3_parents"
_FAST_TAUT = tautomer_enumerator(max_tautomers=16)
_EDIT_BY_NAME = {e.name: e for e in analog_edits.ALL_EDITS}
_W_VOCAB: dict[str, list[tuple[str, int, int]]] | None = None
_W_BANK: dict[tuple[str, str], list[tuple[str, int, int]]] | None = None


def _init_w(v: dict[str, list[tuple[str, int, int]]], b: dict[tuple[str, str], list[tuple[str, int, int]]]) -> None:
    global _W_VOCAB, _W_BANK
    _W_VOCAB, _W_BANK = v, b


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


def _fast_ik14(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ""
    Chem.RemoveStereochemistry(m)
    try:
        return Chem.MolToInchiKey(m)[:14] or ""
    except (ValueError, RuntimeError):
        return ""


def _canon_ik14(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ""
    Chem.RemoveStereochemistry(m)
    try:
        return Chem.MolToInchiKey(_FAST_TAUT.Canonicalize(m))[:14] or ""
    except (ValueError, RuntimeError):
        return _fast_ik14(smi)


def _expand_bench_worker(args: tuple) -> tuple[str, list[tuple[str, str, str, str, str]]]:
    mid, qm, pc_parents, pc_scafs, top_forms, spec_seeds = args
    vocab = _W_VOCAB or {}
    bank = _W_BANK or {}
    by_smi: dict[str, tuple[str, str, str]] = {}

    for psmi, ename in pc_parents:
        e = _EDIT_BY_NAME.get(ename)
        if e is None or not psmi:
            continue
        for gs in sorted(analog_edits.apply_extended_edit(psmi, e))[:20]:
            if gs not in by_smi:
                by_smi[gs] = (f"pc1:{ename}", psmi, e.kind)

    tol = max(0.015, 15e-6 * max(abs(qm), 200.0)) if np.isfinite(qm) else 0.015
    for s_idx, (_rk, smi, ref_nm, sim_j) in enumerate(spec_seeds):
        if not np.isfinite(qm):
            break
        dm = qm - ref_nm
        for e in analog_edits.ALL_EDITS:
            if abs(e.mass - dm) > tol or (e.kind == "move" and len(smi) > 120):
                continue
            for gs in sorted(analog_edits.apply_extended_edit(smi, e))[:16]:
                if gs not in by_smi:
                    by_smi[gs] = (f"spec:{e.name}", smi, e.kind)
        if s_idx < 8 and sim_j >= 0.30:
            for gs, tag in analog_edits.apply_targeted_2edits(smi, dm, tol, max_mid=10, max_out=32):
                if gs not in by_smi:
                    by_smi[gs] = (f"spec2:{tag}", smi, "2edit")

    scaf_smis = [s for s in pc_scafs if s]
    for gs, _, ename in c3_guided.expand_isomer_moves(scaf_smis[:12], max_per_seed=12, max_out=64, compute_keys=False):
        if gs not in by_smi:
            by_smi[gs] = (f"pcmove:{ename}", "", "move")

    for gs, tag in c3_site_score.expand_graph_switches(scaf_smis[:8], scaf_smis[:12], max_per_seed=10, max_out=48):
        if gs not in by_smi:
            by_smi[gs] = (f"pcswitch:{tag}", "", "switch")

    ex_seeds = list(dict.fromkeys(scaf_smis[:12] + [p[0] for p in pc_parents[:16]] + [s[1] for s in spec_seeds[:6]]))
    if vocab and top_forms:
        for gs, _, tag in c3_guided.expand_rgroup_exchange(ex_seeds, top_forms[:4], vocab, max_out=96, compute_keys=False):
            if gs not in by_smi:
                by_smi[gs] = (f"exchange:{tag}", "", "exchange")

    if bank and top_forms:
        fvecs = []
        for fs in top_forms[:4]:
            with contextlib.suppress(Exception):
                fvecs.append(formula_vector(parse_formula(fs)))
        if fvecs:
            for gs, _, tag in c3_guided.expand_retrosynthetic_couple(ex_seeds, fvecs, bank, max_out=64, compute_keys=False):
                if gs not in by_smi:
                    by_smi[gs] = (f"couple:{tag}", "", "couple")
            dc_seeds = list(dict.fromkeys([p[0] for p in pc_parents[:32]] + scaf_smis[:8] + [s[1] for s in spec_seeds[:8]]))
            for gs, _, tag in c3_guided.expand_direct_couple(dc_seeds, fvecs, bank, max_out=64, compute_keys=False):
                if gs not in by_smi:
                    by_smi[gs] = (f"dcouple:{tag}", "", "dcouple")

    by_k: dict[str, tuple[str, str, str, str]] = {}
    for gs, (route, psmi, ekind) in by_smi.items():
        k = _fast_ik14(gs)
        if k and k not in by_k:
            by_k[k] = (gs, route, psmi, ekind)
    return mid, [(k, v[0], v[1], v[2], v[3]) for k, v in by_k.items()]


def _load_nb(path: Path) -> dict[str, list[dict]]:
    df = pl.read_parquet(path).filter(pl.col("rank") < 24).sort(["molecule_id", "rank"])
    out: dict[str, list[dict]] = {}
    for r in df.iter_rows(named=True):
        out.setdefault(str(r["molecule_id"]), []).append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=panel.RUNS / "c3_bench_f0_eval")
    ap.add_argument("--bag-ckpt", type=Path, default=BAG_V41_CKPT)
    ap.add_argument("--max-gen", type=int, default=64)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ann_f0 = pl.read_parquet(panel.PANEL / "annotated_cal.parquet").filter(pl.col("fold") == 0).join(
        pl.read_parquet(panel.PANEL / "staged_bags.parquet", columns=["molecule_id", "query_mass"]), on="molecule_id", how="left"
    )
    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles", "libs", "train_ik14s"])
    smi_by_key = dict(zip(struct["key"].to_list(), struct["smiles"].to_list(), strict=True))
    enveda_keys: set[str] = set()
    for k, lbs, tiks in zip(struct["key"].to_list(), struct["libs"].to_list(), struct["train_ik14s"].to_list(), strict=True):
        if any(str(lb).startswith("enveda") for lb in (lbs or [])):
            if k:
                enveda_keys.add(str(k))
            for t in tiks or []:
                if t:
                    enveda_keys.add(str(t))
    f0_panel_keys = set(ann_f0["key"].drop_nulls().to_list())
    truth_key = dict(zip(ann_f0["molecule_id"].to_list(), ann_f0["key"].to_list(), strict=True))
    truth_smi = {m: smi_by_key.get(k, "") for m, k in truth_key.items()}
    qm_map = dict(zip(ann_f0["molecule_id"].to_list(), ann_f0["query_mass"].to_list(), strict=True))

    c3a_df = pl.read_parquet(C3_BENCH / "c3a_absent_np_f0_masks.parquet")
    c3b_df = pl.read_parquet(C3_BENCH / "c3b_timstof_f0_masks.parquet")
    c3o_mids = ann_f0.filter((pl.col("class") == 3) & (pl.col("kind") != "np") & pl.col("tims"))["molecule_id"].to_list()
    all_mids = sorted(set(c3a_df["molecule_id"].to_list()) | set(c3b_df["molecule_id"].to_list()) | set(c3o_mids))

    sub_f0 = ann_f0.filter(pl.col("molecule_id").is_in(all_mids))
    batches = sorted(sub_f0["batch"].unique().to_list())
    q_df = pl.concat(
        [pl.read_parquet(panel.QUERIES / f"batch{int(b):02d}/test.parquet").filter(pl.col("molecule_id").is_in(all_mids)) for b in batches]
    )
    q_scans: dict[str, list[dict]] = {}
    for row in q_df.iter_rows(named=True):
        q_scans.setdefault(str(row["molecule_id"]), []).append(
            {
                "mz": np.asarray(row["ms2_mzs"] or [], dtype=np.float64),
                "intensity": np.asarray(row["ms2_normalized_intensities"] or [], dtype=np.float32),
                "precursor_mz": float(row["precursor_mz"]) if row["precursor_mz"] is not None else float("nan"),
                "adduct": str(row["adduct"] or "[M+H]+"),
                "ce": _raw_ce_list(row.get("collision_energy_ev")),
            }
        )

    bag_model, _, adduct_names, _ = load_bag_checkpoint(args.bag_ckpt, device)
    spectra, neutral, mol_ids_bag, scan_groups = _pack_test_spectra(q_df, adduct_names)
    n_q = len(mol_ids_bag)
    scans = np.full((n_q, MAX_SCANS), -1, dtype=np.int32)
    mass_bag = np.zeros(n_q, dtype=np.float64)
    for i, grp in enumerate(scan_groups):
        use = grp[:MAX_SCANS]
        scans[i, : len(use)] = use
        ms = neutral[np.asarray(use, dtype=np.int64)]
        ms = ms[np.isfinite(ms)]
        mass_bag[i] = float(np.median(ms)) if len(ms) else 0.0
    mid_to_qi = {m: i for i, m in enumerate(mol_ids_bag)}
    bag_engine = ServeEngine(bag_model, InMemoryMolecules.from_smiles(["CCO"], workers=1), spectra, device, eval_units=min(256, n_q), eval_rows=144)
    u_bag = bag_engine.encode_units(scans, mass_bag)
    print(f"[c3-bench] BagModel v4.1 encoded {n_q} bags in {time.time() - t0:.1f}s", flush=True)

    nb_noabs = _load_nb(panel.RUNS / "analog_s2_clean_noabs/analog_neighbors_all.parquet")
    nb_f0mask = _load_nb(panel.RUNS / "analog_s2_clean_f0mask/analog_neighbors_all.parquet")
    c3a_excl = {
        str(r["molecule_id"]): (
            set(r["remove_ik14s_tan85"]) | set(r["remove_db_ik14s_tan85"]) | {str(r["key"])} | f0_panel_keys | enveda_keys
        )
        for r in c3a_df.iter_rows(named=True)
    }
    c3a_excl_fd = {
        str(r["molecule_id"]): (
            set(r["remove_ik14s_fold_disjoint"])
            | set(r["remove_db_ik14s_fold_disjoint"])
            | {str(r["key"])}
            | f0_panel_keys
            | enveda_keys
        )
        for r in c3a_df.iter_rows(named=True)
    }
    c3b_ex85 = {
        str(r["molecule_id"]): (
            set(r["remove_ik14s_tan85"]) | set(r["remove_db_ik14s_tan85"]) | {str(r["key"])} | enveda_keys
        )
        for r in c3b_df.iter_rows(named=True)
    }
    c3b_ex65 = {
        str(r["molecule_id"]): (
            set(r["remove_ik14s_tan65"]) | set(r["remove_db_ik14s_tan65"]) | {str(r["key"])} | enveda_keys
        )
        for r in c3b_df.iter_rows(named=True)
    }

    vocab = c3_guided.load_or_build_rgroup_vocab(held_fold=0, workers=args.workers)
    bank = c3_guided.load_or_build_partner_bank(held_fold=0, workers=args.workers)

    regimes = [
        ("c3a_absent_np_f0", "c3a_absent_np_f0", c3a_df["molecule_id"].to_list(), nb_noabs, c3a_excl),
        ("c3a_absent_np_f0_fd", "c3a_absent_np_f0", c3a_df["molecule_id"].to_list(), nb_f0mask, c3a_excl_fd),
        ("c3b_timstof_f0_tan85", "c3b_timstof_f0_tan85", c3b_df["molecule_id"].to_list(), nb_noabs, c3b_ex85),
        ("c3b_timstof_f0_tan65", "c3b_timstof_f0_tan65", c3b_df["molecule_id"].to_list(), nb_f0mask, c3b_ex65),
        ("c3_other_noabs", "c3_other_noabs", c3o_mids, nb_noabs, {m: {truth_key[m]} for m in c3o_mids}),
        ("c3_other_f0mask", "c3_other_f0mask", c3o_mids, nb_f0mask, {m: {truth_key[m]} for m in c3o_mids}),
    ]

    expanded_by_reg: dict[str, dict[str, list[tuple[str, str, str, str, str]]]] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_init_w, initargs=(vocab, bank)) as ex:
        for rname, pc_tag, mids, nbm, exm in regimes:
            p_df = pl.read_parquet(PC_DIR / f"pubchem_parents_{pc_tag}.parquet")
            s_df = pl.read_parquet(PC_DIR / f"pubchem_scaffolds_{pc_tag}.parquet")
            f_df = pl.read_parquet(PC_DIR / f"pubchem_formulas_{pc_tag}.parquet")
            p_m: dict[str, list[tuple[str, str]]] = {}
            s_m: dict[str, list[str]] = {}
            f_m: dict[str, list[str]] = {}
            for r in p_df.iter_rows(named=True):
                mid_r = str(r["molecule_id"])
                if str(r["ik14"]) not in exm.get(mid_r, set()):
                    p_m.setdefault(mid_r, []).append((str(r["smiles"]), str(r["edit_name"])))
            for r in s_df.iter_rows(named=True):
                mid_r = str(r["molecule_id"])
                if str(r["ik14"]) not in exm.get(mid_r, set()):
                    s_m.setdefault(mid_r, []).append(str(r["smiles"]))
            for r in f_df.iter_rows(named=True):
                f_m.setdefault(str(r["molecule_id"]), []).append(str(r["formula"]))
            tasks = []
            for m in mids:
                excl = exm.get(m, set())
                specs = [
                    (str(r["ref_key"]), smi_by_key[str(r["ref_key"])], float(r["ref_nm"]), float(r["sim_joint"]))
                    for r in nbm.get(m, [])
                    if float(r["sim_joint"]) >= 0.12 and str(r["ref_key"]) not in excl and str(r["ref_key"]) in smi_by_key
                ]
                qm = float(qm_map[m]) if qm_map.get(m) is not None else float("nan")
                tasks.append((m, qm, p_m.get(m, []), s_m.get(m, []), f_m.get(m, []), specs))
            expanded_by_reg[rname] = dict(ex.map(_expand_bench_worker, tasks))
            print(f"[c3-bench] expanded {rname} ({len(mids)} bags) at {time.time() - t0:.1f}s", flush=True)

    iso_model = load_isophys_checkpoint(ISO_CKPT, device, use_ema=True)
    iso_model._orig_mod = iso_model
    resolver = SmilesRecordResolver(heavy_3cut=True, workers=8, use_cache=False)

    summary = {}
    for rname, _pc_tag, mids, nbm, exm in regimes:
        tr = time.time()
        exp_m = expanded_by_reg[rname]
        all_smis: set[str] = set()
        for m in mids:
            excl = exm.get(m, set())
            for r in nbm.get(m, []):
                rk = str(r["ref_key"])
                if rk not in excl and rk in smi_by_key:
                    all_smis.add(smi_by_key[rk])
            for _k, s, _rt, _ps, _ek in exp_m.get(m, []):
                all_smis.add(s)
        uniq_s = sorted(all_smis)
        s2i = {s: i for i, s in enumerate(uniq_s)}
        packed, forms, _ = analog_score.compute_multi_fp(uniq_s, workers=args.workers)

        an_by_m: dict[str, np.ndarray] = {}
        for m in mids:
            excl = exm.get(m, set())
            rlist = [r for r in nbm.get(m, []) if str(r["ref_key"]) not in excl and str(r["ref_key"]) in smi_by_key and smi_by_key[str(r["ref_key"])] in s2i]
            lst = exp_m.get(m, [])
            if not lst or not rlist:
                an_by_m[m] = np.zeros(len(lst), dtype=np.float32)
                continue
            ci = np.array([s2i[x[1]] for x in lst], dtype=np.int64)
            ri = np.array([s2i[smi_by_key[str(r["ref_key"])]] for r in rlist], dtype=np.int64)
            t_m2, t_multi = analog_score.multi_fp_tanimoto(packed[ci], packed[ri], device=device)
            qm = float(qm_map[m]) if qm_map.get(m) is not None else float("nan")
            exp_dm = np.array([qm - float(r["ref_nm"]) for r in rlist], dtype=np.float64) if np.isfinite(qm) else None
            fc = analog_score.formula_consistency_matrix(forms[ci], forms[ri], expected_delta_mass=exp_dm)
            scd = analog_score.neighbor_propagation_scores(
                t_m2,
                t_multi,
                fc,
                [x[0] for x in lst],
                [str(r["ref_key"]) for r in rlist],
                np.array([r["sim_joint"] for r in rlist], dtype=np.float32),
                np.array([r["sim_unshifted"] for r in rlist], dtype=np.float32),
                np.array([r["sim_shifted"] for r in rlist], dtype=np.float32),
                np.array([r["n_unshifted"] for r in rlist], dtype=np.int16),
                np.array([r["n_shifted"] for r in rlist], dtype=np.int16),
                np.array([r["is_plausible_edit"] for r in rlist], dtype=np.bool_),
                np.array([r["n_spec_hits"] for r in rlist], dtype=np.int32),
                withhold_own=True,
            )
            an_by_m[m] = scd["joint_chem"]

        valid_mids = [m for m in mids if exp_m.get(m) and m in mid_to_qi]
        qis = np.array([mid_to_qi[m] for m in valid_mids], dtype=np.int64)
        s_lists = [[x[1] for x in exp_m[m]] for m in valid_mids]
        u_sub = {k: v[qis] for k, v in u_bag.items() if torch.is_tensor(v) and v.shape[0] == n_q}
        s1_pre, _ = score_smiles_candidates(bag_model, spectra, scans[qis], mass_bag[qis], s_lists, device, workers=args.workers, score_cross=False, u_precomputed=u_sub)

        kept_k: list[list[str]] = []
        kept_s: list[list[str]] = []
        kept_a: list[np.ndarray] = []
        kept_r: list[list[str]] = []
        kept_nd: list[list[bool]] = []
        for m, s1_arr in zip(valid_mids, s1_pre, strict=True):
            lst = exp_m[m]
            an_arr = an_by_m[m]
            pre = s1_arr.astype(np.float64) + 20.0 * an_arr.astype(np.float64)
            ord_g = np.argsort(-pre)[: args.max_gen]
            ks, ss, aa, rr, nd = [], [], [], [], []
            seen = set()
            ts_m = truth_smi.get(m, "")
            for j in ord_g.tolist():
                ck = _canon_ik14(lst[j][1]) or lst[j][0]
                if ck in seen:
                    continue
                seen.add(ck)
                ks.append(ck)
                ss.append(lst[j][1])
                aa.append(float(an_arr[j]))
                rr.append(lst[j][2])
                nd.append(not c3_guided.is_derivative_seed_leak(lst[j][3], ts_m, lst[j][4]))
            kept_k.append(ks)
            kept_s.append(ss)
            kept_a.append(np.asarray(aa, dtype=np.float32))
            kept_r.append(rr)
            kept_nd.append(nd)

        bag_s1, bag_x = score_smiles_candidates(bag_model, spectra, scans[qis], mass_bag[qis], kept_s, device, workers=args.workers, score_cross=True, u_precomputed=u_sub)
        iso_res = score_raw_bags_candidates(iso_model, [q_scans.get(m, []) for m in valid_mids], kept_s, device, resolver=resolver, use_bilateral=True)

        metrics = {}
        r_raw = sum(any((_canon_ik14(x[1]) or x[0]) == truth_key[m] or x[0] == truth_key[m] for x in exp_m.get(m, [])) for m in mids)
        r_raw_nd = sum(
            any(
                ((_canon_ik14(x[1]) or x[0]) == truth_key[m] or x[0] == truth_key[m])
                and not c3_guided.is_derivative_seed_leak(x[3], truth_smi.get(m, ""), x[4])
                for x in exp_m.get(m, [])
            )
            for m in mids
        )
        r_kept = sum(truth_key[m] in ks for m, ks in zip(valid_mids, kept_k, strict=True))
        for mname, wx, w_iso, w_an in (
            ("bag_only", 1.0, 0.0, 0.0),
            ("bag_iso", 1.0, 4.0, 0.0),
            ("bag_bal_iso", 0.3, 2.0, 0.0),
            ("bag_bal_an24", 0.3, 2.0, 24.0),
            ("bag_iso_an24", 1.0, 4.0, 24.0),
        ):
            rrs = []
            rrs_nd = []
            t1 = t5 = t1_nd = 0
            hit_routes: Counter[str] = Counter()
            for m, ks, aa, rts, nds, s1v, xv, ir in zip(valid_mids, kept_k, kept_a, kept_r, kept_nd, bag_s1, bag_x, iso_res, strict=True):
                sc = s1v.astype(np.float64) + wx * xv.astype(np.float64) + w_iso * ir["score"].astype(np.float64) + w_an * aa.astype(np.float64)
                ord_v = np.argsort(-sc)[:25]
                ranked = [ks[j] for j in ord_v.tolist()]
                pos = next((j for j, k in enumerate(ranked) if k == truth_key[m]), -1)
                rr = 1.0 / (pos + 1) if pos >= 0 else 0.0
                rrs.append(rr)
                t1 += int(pos == 0)
                t5 += int(0 <= pos < 5)
                is_nd_hit = pos >= 0 and nds[ord_v[pos]]
                rrs_nd.append(rr if is_nd_hit else 0.0)
                t1_nd += int(pos == 0 and is_nd_hit)
                if pos == 0:
                    hit_routes[rts[ord_v[0]].split(":", 1)[0]] += 1
            while len(rrs) < len(mids):
                rrs.append(0.0)
                rrs_nd.append(0.0)
            n = max(len(mids), 1)
            metrics[mname] = {
                "rr25": round(float(np.mean(rrs)), 4),
                "rr25_noderiv": round(float(np.mean(rrs_nd)), 4),
                "top1": f"{t1}/{len(mids)} ({t1 / n:.4f})",
                "top1_noderiv": f"{t1_nd}/{len(mids)} ({t1_nd / n:.4f})",
                "top5": f"{t5}/{len(mids)} ({t5 / n:.4f})",
                "top1_routes": dict(hit_routes.most_common()),
            }
        summary[rname] = {
            "n": len(mids),
            "elapsed_s": round(time.time() - tr, 1),
            "raw_reach": f"{r_raw}/{len(mids)} ({r_raw / max(len(mids), 1):.4f})",
            "raw_reach_noderiv": f"{r_raw_nd}/{len(mids)} ({r_raw_nd / max(len(mids), 1):.4f})",
            "kept_reach": f"{r_kept}/{len(mids)} ({r_kept / max(len(mids), 1):.4f})",
            "metrics": metrics,
        }
        print(f"[c3-bench:{rname}] {json.dumps(summary[rname], indent=2)}", flush=True)

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[c3-bench] all done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
