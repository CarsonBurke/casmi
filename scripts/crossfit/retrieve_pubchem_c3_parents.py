from __future__ import annotations

import argparse
import contextlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from casmi.core.chem import ELEMENTS, formula_vector, hill, metric_key, parse_formula
from casmi.models.inverse.bag.serve import ServeEngine, _pack_test_spectra, load_bag_checkpoint
from casmi.models.inverse.bag.smiles_score import InMemoryMolecules
from casmi.models.inverse.bag.spectra import MAX_SCANS
from casmi.pipeline.crossfit import (
    ROOT,
    analog_edits,
    c3_guided,
    c3_pseudo_ms3,
    c3_pubchem_guided,
    panel,
    roster,
)

BAG_V41_CKPT = ROOT / "runs/inverse_base/v4_1-s2-f0/last.pt"
ISO_RAW_F0 = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0.parquet"
ISO_LUT_F0 = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0_lut.parquet"
C3_BENCH_DIR = panel.RUNS / "c3_bench_f0"


def _pack_m2_u64(smiles_list: list[str]) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.zeros((len(smiles_list), 32), dtype=np.uint64)
    for i, s in enumerate(smiles_list):
        if not s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is not None and mol.GetNumAtoms() > 0:
            out[i] = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8)).view(np.uint64)
    return out


def _group_nb(path: Path | None, mids: set[str], max_k: int = 24) -> dict[str, list[dict]]:
    if path is None or not path.is_file():
        return {}
    df = (
        pl.read_parquet(path)
        .filter(pl.col("molecule_id").is_in(list(mids)) & (pl.col("rank") < max_k))
        .sort(["molecule_id", "rank"])
    )
    out: dict[str, list[dict]] = {}
    for r in df.iter_rows(named=True):
        out.setdefault(str(r["molecule_id"]), []).append(r)
    return out


def _select_candidate_formulas(
    qm: float,
    formula_u: torch.Tensor,
    formula_mod,
    formula_w: float,
    group_mass_sorted: np.ndarray,
    group_mass_ord: np.ndarray,
    group_formula: np.ndarray,
    guided_smis: list[str],
    top_k: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    f_map: dict[tuple[int, ...], np.ndarray] = {}
    if np.isfinite(qm):
        tol = max(0.015, 15e-6 * max(abs(qm), 200.0))
        lo = int(np.searchsorted(group_mass_sorted, qm - tol, "left"))
        hi = int(np.searchsorted(group_mass_sorted, qm + tol, "right"))
        if hi > lo:
            gids = group_mass_ord[lo:hi]
            if len(gids) > 512:
                gids = gids[:512]
            for fv in group_formula[gids]:
                if int(fv[0]) > 0 and int(fv.sum()) > int(fv[1]):
                    f_map[tuple(fv.tolist())] = np.asarray(fv, dtype=np.int16)
    for s in guided_smis[:12]:
        with contextlib.suppress(Exception):
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                fv = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(mol)))
                if int(fv[0]) > 0:
                    f_map[tuple(fv.tolist())] = np.asarray(fv, dtype=np.int16)
    if not f_map:
        return np.zeros((0, 16), dtype=np.int16), np.zeros(0, dtype=np.float32)
    f_arr = np.vstack(list(f_map.values())).astype(np.int16)
    with torch.no_grad():
        ll = (
            formula_w
            * formula_mod.loglik(formula_u[None, None], torch.from_numpy(f_arr)[None]).squeeze(0).float()
        ).numpy()
    ord_f = np.argsort(-ll)[:top_k]
    return f_arr[ord_f], ll[ord_f].astype(np.float32)


def _eval_one_edit_reach(
    parents_by_mid: dict[str, list[dict]],
    mids: list[str],
    truth_key: dict[str, str],
    truth_smi: dict[str, str],
) -> dict:
    edit_by_name = {e.name: e for e in analog_edits.ALL_EDITS}
    reached = 0
    reached_noderiv = 0
    edit_cnt: Counter[str] = Counter()
    cands_n: list[int] = []
    for mid in mids:
        tk = truth_key[mid]
        ts = truth_smi.get(mid, "")
        tmol = Chem.MolFromSmiles(ts) if ts else None
        tform = rdMolDescriptors.CalcMolFormula(tmol) if tmol is not None else ""
        plist = parents_by_mid.get(mid, [])
        seen_smi: set[str] = set()
        hit_any = False
        hit_noderiv = False
        hit_edit = ""
        for p in plist:
            e = edit_by_name.get(p["edit_name"])
            if e is None:
                continue
            psmi = p["smiles"]
            is_deriv = False
            if tmol is not None and e.kind == "detach" and psmi:
                pmol = Chem.MolFromSmiles(psmi)
                is_deriv = pmol is not None and pmol.HasSubstructMatch(tmol)
            for gs in sorted(analog_edits.apply_extended_edit(psmi, e))[:16]:
                if gs in seen_smi:
                    continue
                seen_smi.add(gs)
                gmol = Chem.MolFromSmiles(gs)
                if gmol is None or (tform and rdMolDescriptors.CalcMolFormula(gmol) != tform):
                    continue
                mk = metric_key(gs)
                if not mk:
                    continue
                gk = mk.decode() if isinstance(mk, bytes) else str(mk)
                if gk == tk:
                    hit_any = True
                    if not is_deriv:
                        hit_noderiv = True
                        if not hit_edit:
                            hit_edit = e.name
        cands_n.append(len(seen_smi))
        reached += int(hit_any)
        reached_noderiv += int(hit_noderiv)
        if hit_edit:
            edit_cnt[hit_edit] += 1
    n = max(len(mids), 1)
    return {
        "n": len(mids),
        "reached_any": f"{reached}/{len(mids)} ({reached / n:.4f})",
        "reached_noderiv": f"{reached_noderiv}/{len(mids)} ({reached_noderiv / n:.4f})",
        "med_cands": float(np.median(cands_n)) if cands_n else 0.0,
        "top_edits": dict(edit_cnt.most_common(12)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bag-ckpt", type=Path, default=BAG_V41_CKPT)
    ap.add_argument("--noabs-analog", type=Path, default=None)
    ap.add_argument("--f0mask-analog", type=Path, default=None)
    ap.add_argument("--top-formulas", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=96)
    ap.add_argument("--top-k-2edit", type=int, default=24)
    ap.add_argument("--scaffold-top-k", type=int, default=24)
    ap.add_argument("--core-top-k", type=int, default=48)
    ap.add_argument("--partner-bank", type=Path, default=c3_guided.DEFAULT_PARTNER_CACHE)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--all-f0", action="store_true")
    ap.add_argument("--skip-reach-eval", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ann = pl.read_parquet(panel.PANEL / "annotated_cal.parquet")
    bags_q = pl.read_parquet(panel.PANEL / "staged_bags.parquet", columns=["molecule_id", "query_mass", "mass_ok"])
    ann_f0 = ann.filter(pl.col("fold") == 0).join(bags_q, on="molecule_id", how="left")
    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles", "libs", "train_ik14s"])
    smi_by_key = dict(zip(struct["key"].to_list(), struct["smiles"].to_list(), strict=True))
    enveda_keys: set[str] = set()
    for k, lbs, tiks in zip(struct["key"].to_list(), struct["libs"].to_list(), struct["train_ik14s"].to_list(), strict=True):
        if lbs and all(str(lb).startswith("enveda") for lb in lbs):
            if k:
                enveda_keys.add(str(k))
            for t in tiks or []:
                if t:
                    enveda_keys.add(str(t))
    f0_panel_keys = set(ann_f0["key"].drop_nulls().to_list())

    c3a_df = pl.read_parquet(C3_BENCH_DIR / "c3a_absent_np_f0_masks.parquet")
    c3b_df = pl.read_parquet(C3_BENCH_DIR / "c3b_timstof_f0_masks.parquet")
    c3o_df = ann_f0.filter((pl.col("class") == 3) & (pl.col("kind") != "np") & pl.col("tims"))

    c3a_mids = c3a_df["molecule_id"].to_list()
    c3b_mids = c3b_df["molecule_id"].to_list()
    c3o_mids = c3o_df["molecule_id"].to_list()
    all_f0_mids = sorted(ann_f0["molecule_id"].to_list())
    bench_mids = all_f0_mids if args.all_f0 else sorted(set(c3a_mids) | set(c3b_mids) | set(c3o_mids))

    sub_f0 = ann_f0.filter(pl.col("molecule_id").is_in(bench_mids))
    qmass_by_mid = dict(zip(sub_f0["molecule_id"].to_list(), sub_f0["query_mass"].to_list(), strict=True))
    truth_key = dict(zip(sub_f0["molecule_id"].to_list(), sub_f0["key"].to_list(), strict=True))
    truth_smi = {m: smi_by_key.get(k, "") for m, k in truth_key.items()}

    tbl = roster.load()
    absent_keys = set(tbl.filter(pl.col("absent"))["key"].drop_nulls().to_list())
    folds_df = pl.read_parquet(ROOT / "data/tmp/crossfit_20261212/folds.parquet", columns=["mol_id", "fold", "buffer"])
    struct_mid = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "key"])
    f0_or_buf = folds_df.filter((pl.col("fold") == 0) | ((pl.col("buffer") & 1) != 0)).join(struct_mid, on="mol_id")
    f0_disjoint_keys = set(f0_or_buf["key"].drop_nulls().to_list()) | absent_keys

    c3a_excl = {
        str(r["molecule_id"]): (
            set(r["remove_ik14s_tan85"])
            | set(r["remove_db_ik14s_tan85"])
            | {str(r["key"])}
            | absent_keys
            | f0_panel_keys
            | enveda_keys
        )
        for r in c3a_df.iter_rows(named=True)
    }
    c3a_excl_fd = {
        str(r["molecule_id"]): (
            set(r["remove_ik14s_fold_disjoint"])
            | set(r["remove_db_ik14s_fold_disjoint"])
            | {str(r["key"])}
            | absent_keys
            | f0_panel_keys
            | enveda_keys
        )
        for r in c3a_df.iter_rows(named=True)
    }
    c3b_excl85 = {
        str(r["molecule_id"]): (
            set(r["remove_ik14s_tan85"]) | set(r["remove_db_ik14s_tan85"]) | {str(r["key"])} | enveda_keys
        )
        for r in c3b_df.iter_rows(named=True)
    }
    c3b_excl65 = {
        str(r["molecule_id"]): (
            set(r["remove_ik14s_tan65"]) | set(r["remove_db_ik14s_tan65"]) | {str(r["key"])} | enveda_keys
        )
        for r in c3b_df.iter_rows(named=True)
    }

    batches = sorted(sub_f0["batch"].unique().to_list())
    q_df = pl.concat(
        [
            pl.read_parquet(panel.QUERIES / f"batch{int(b):02d}/test.parquet").filter(
                pl.col("molecule_id").is_in(bench_mids)
            )
            for b in batches
        ]
    )
    bag_model, _, adduct_names, _ = load_bag_checkpoint(args.bag_ckpt, torch.device("cpu"))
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

    eng = ServeEngine(bag_model, InMemoryMolecules.from_smiles(["CCO"], workers=1), spectra, torch.device("cpu"), eval_units=32, eval_rows=32)
    u_bag = eng.encode_units(scans, mass_bag)
    bq_all = u_bag.get("bit_query", u_bag.get("bits"))[:, :2048].float().numpy()
    formula_u_all = u_bag["formula"]
    formula_mod = bag_model.formula
    formula_w = float(bag_model.formula_w().float().item())
    print(f"[pubchem-c3] BagModel v4.1 encoded {n_q} benchmark bags in {time.time() - t0:.1f}s", flush=True)

    raw_by_mol: dict[str, list[tuple[str, str]]] = {}
    if ISO_RAW_F0.is_file() and ISO_LUT_F0.is_file():
        raw = pl.read_parquet(ISO_RAW_F0).filter(pl.col("molecule_id").is_in(bench_mids)).join(
            pl.read_parquet(ISO_LUT_F0), on="row", how="left"
        )
        for mid_t, grp in raw.group_by("molecule_id", maintain_order=True):
            m = str(mid_t[0])
            ks = grp["key"].fill_null("").to_list()
            smis = grp["smiles"].fill_null("").to_list()
            sc = (
                grp["s1"].to_numpy().astype(np.float64)
                + grp["cross"].to_numpy().astype(np.float64)
                + 0.75 * grp["prior"].to_numpy().astype(np.float64)
                + 4.0 * grp["isophys_score"].to_numpy().astype(np.float64)
            )
            ord_b = np.argsort(-sc)
            raw_by_mol[m] = [(ks[j], smis[j]) for j in ord_b[:32].tolist() if smis[j]]

    nb_noabs = _group_nb(args.noabs_analog, set(bench_mids))
    nb_f0mask = _group_nb(args.f0mask_analog, set(bench_mids))

    pc_idx = c3_pubchem_guided.PubChemFormulaIndex()
    g_mass = np.array(np.load(pc_idx.path / "group_mass.npy", mmap_mode="r"), dtype=np.float64)
    g_mass_ord = np.argsort(g_mass)
    g_mass_sorted = g_mass[g_mass_ord]
    partner_specs: list[tuple[str, str, np.ndarray]] = []
    clean_specs: list[tuple[str, str, np.ndarray, float]] = []
    pms3_q_by_mid: dict[str, dict[tuple[str, str], np.ndarray]] = {}
    nl_i_by_mid: dict[str, dict[tuple[str, str], float]] = {}
    if args.core_top_k > 0 and args.partner_bank.is_file():
        p_bank = c3_guided.load_or_build_partner_bank(cache_path=args.partner_bank, held_fold=0, workers=args.threads)
        clean_specs = c3_pseudo_ms3.clean_partner_specs(p_bank)
        partner_specs = [(r, f, fv) for r, f, fv, _nl in clean_specs]
        q_scans_all: dict[str, list[dict]] = {}
        for row in q_df.iter_rows(named=True):
            q_scans_all.setdefault(str(row["molecule_id"]), []).append(
                {
                    "precursor_mz": float(row["precursor_mz"]) if row["precursor_mz"] is not None else float("nan"),
                    "adduct": str(row["adduct"] or ""),
                    "mz": np.asarray(row["ms2_mzs"] or [], dtype=np.float64),
                    "intensity": np.asarray(row["ms2_normalized_intensities"] or [], dtype=np.float32),
                }
            )
        pms3_rows: list[dict] = []
        v_id_meta: dict[str, tuple[str, str, str]] = {}
        for mid in bench_mids:
            det_nls = c3_pseudo_ms3.detect_neutral_losses(q_scans_all.get(mid, []), clean_specs, top_k=3)
            if not det_nls:
                continue
            nl_i_by_mid[mid] = {(pr, pf): ni for pr, pf, _fv, _nlm, ni in det_nls}
            sub_q = q_df.filter(pl.col("molecule_id") == mid)
            for pr, pf, _fv, nlm, _ni in det_nls:
                vid = f"{mid}__{pr}__{pf}"
                v_id_meta[vid] = (mid, pr, pf)
                for row in sub_q.iter_rows(named=True):
                    pmz = float(row["precursor_mz"]) if row["precursor_mz"] is not None else float("nan")
                    if not np.isfinite(pmz):
                        continue
                    ag_pmz = pmz - nlm
                    if ag_pmz < 70.0:
                        continue
                    mzs = row["ms2_mzs"] or []
                    ins = row["ms2_normalized_intensities"] or []
                    km = [float(mv) for mv, iv in zip(mzs, ins, strict=False) if float(mv) <= ag_pmz + 0.5]
                    ki = [float(iv) for mv, iv in zip(mzs, ins, strict=False) if float(mv) <= ag_pmz + 0.5]
                    if not km:
                        continue
                    mx = max(ki)
                    if mx > 0.0:
                        ki = [v / mx for v in ki]
                    r2 = dict(row)
                    r2["molecule_id"] = vid
                    r2["precursor_mz"] = ag_pmz
                    r2["ms2_mzs"] = km
                    r2["ms2_normalized_intensities"] = ki
                    pms3_rows.append(r2)
        if pms3_rows:
            pms3_df = pl.DataFrame(pms3_rows, schema=q_df.schema)
            p_spec, p_neut, p_mids, p_grps = _pack_test_spectra(pms3_df, adduct_names)
            p_n = len(p_mids)
            p_scans = np.full((p_n, MAX_SCANS), -1, dtype=np.int32)
            p_mass = np.zeros(p_n, dtype=np.float64)
            for i, grp in enumerate(p_grps):
                use = grp[:MAX_SCANS]
                p_scans[i, : len(use)] = use
                ms = p_neut[np.asarray(use, dtype=np.int64)]
                ms = ms[np.isfinite(ms)]
                p_mass[i] = float(np.median(ms)) if len(ms) else 0.0
            p_eng = ServeEngine(bag_model, InMemoryMolecules.from_smiles(["CCO"], workers=1), p_spec, torch.device("cpu"), eval_units=32, eval_rows=32)
            u_pms3 = p_eng.encode_units(p_scans, p_mass)
            bq_pms3 = u_pms3.get("bit_query", u_pms3.get("bits"))[:, :2048].float().numpy()
            for i, vid in enumerate(p_mids):
                orig_mid, pr, pf = v_id_meta[vid]
                pms3_q_by_mid.setdefault(orig_mid, {})[(pr, pf)] = bq_pms3[i]
    print(
        f"[pubchem-c3] loaded 90M PubChem index ({len(pc_idx.fp):,} mols, {len(g_mass):,} groups, {len(partner_specs)} core partners, {len(pms3_q_by_mid)} pms3 bags) in {time.time() - t0:.1f}s",
        flush=True,
    )

    regimes = [
        ("c3a_absent_np_f0", c3a_mids, c3a_excl, nb_noabs),
        ("c3a_absent_np_f0_fd", c3a_mids, c3a_excl_fd, nb_f0mask),
        ("c3b_timstof_f0_tan85", c3b_mids, c3b_excl85, nb_noabs),
        ("c3b_timstof_f0_tan65", c3b_mids, c3b_excl65, nb_f0mask),
        ("c3_other_noabs", c3o_mids, {m: absent_keys | {truth_key[m]} for m in c3o_mids}, nb_noabs),
        ("c3_other_f0mask", c3o_mids, {m: f0_disjoint_keys | {truth_key[m]} for m in c3o_mids}, nb_f0mask),
    ]
    if args.all_f0:
        cls_by_mid = dict(zip(sub_f0["molecule_id"].to_list(), sub_f0["class"].to_list(), strict=True))
        regimes.extend(
            [
                (
                    "panel_f0_noabs",
                    all_f0_mids,
                    {m: (absent_keys | {truth_key[m]}) if cls_by_mid[m] == 3 else absent_keys for m in all_f0_mids},
                    nb_noabs,
                ),
                (
                    "panel_f0_f0mask",
                    all_f0_mids,
                    {m: f0_disjoint_keys | ({truth_key[m]} if cls_by_mid[m] == 3 else set()) for m in all_f0_mids},
                    nb_f0mask,
                ),
            ]
        )

    summary: dict[str, dict] = {}
    for rname, mids, excl_map, nb_map in regimes:
        tr = time.time()
        f_hit1 = f_hit4 = f_hit8 = 0
        f_total = 0

        def _run_one(
            mid: str,
            _excl_map: dict[str, set[str]] = excl_map,
            _nb_map: dict[str, list[dict]] = nb_map,
        ) -> tuple[str, list[dict], list[dict], list[dict], list[tuple[str, float]], int]:
            qi = mid_to_qi.get(mid)
            if qi is None:
                return mid, [], [], [], [], -1
            excl = _excl_map[mid]
            qm = float(qmass_by_mid[mid]) if qmass_by_mid[mid] is not None else float("nan")
            g_smis = [s for k, s in raw_by_mol.get(mid, []) if k not in excl][:16]
            f_vecs, f_lls = _select_candidate_formulas(
                qm,
                formula_u_all[qi],
                formula_mod,
                formula_w,
                g_mass_sorted,
                g_mass_ord,
                pc_idx.group_formula,
                g_smis,
                top_k=args.top_formulas,
            )
            f_rank = -1
            ts = truth_smi.get(mid, "")
            if ts and len(f_vecs):
                tmol = Chem.MolFromSmiles(ts)
                if tmol is not None:
                    tfv = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(tmol)))
                    matches = np.flatnonzero((f_vecs == tfv[None, :]).all(axis=1))
                    if len(matches):
                        f_rank = int(matches[0])

            g_m2 = _pack_m2_u64(g_smis) if g_smis else None
            a_valid = [
                r
                for r in _nb_map.get(mid, [])
                if float(r["sim_joint"]) >= 0.12
                and str(r["ref_key"]) not in excl
                and str(r["ref_key"]) in smi_by_key
            ]
            a_m2 = _pack_m2_u64([smi_by_key[str(r["ref_key"])] for r in a_valid]) if a_valid else None
            a_w = (
                np.power(np.clip(np.array([float(r["sim_joint"]) for r in a_valid], dtype=np.float32), 0.0, 1.0), 2.0)
                if a_valid
                else None
            )
            hits = pc_idx.select_parents(
                f_vecs,
                f_lls,
                q_m2=bq_all[qi],
                guided_m2_u64=g_m2,
                analog_m2_u64=a_m2,
                analog_w=a_w,
                exclude_ik14s=excl,
                top_k=args.top_k,
            )
            hits2 = (
                pc_idx.select_parents_2edit(
                    f_vecs,
                    f_lls,
                    q_m2=bq_all[qi],
                    guided_m2_u64=g_m2,
                    analog_m2_u64=a_m2,
                    analog_w=a_w,
                    exclude_ik14s=excl,
                    top_k=args.top_k_2edit,
                )
                if args.top_k_2edit > 0
                else []
            )
            scafs = pc_idx.select_same_formula_scaffolds(
                f_vecs,
                f_lls,
                q_m2=bq_all[qi],
                guided_m2_u64=g_m2,
                analog_m2_u64=a_m2,
                analog_w=a_w,
                exclude_ik14s=excl,
                top_k=args.scaffold_top_k,
            )
            cores = (
                pc_idx.select_retrosynthetic_cores(
                    f_vecs,
                    f_lls,
                    partner_specs,
                    q_m2=bq_all[qi],
                    guided_m2_u64=g_m2,
                    analog_m2_u64=a_m2,
                    analog_w=a_w,
                    pms3_q_m2=pms3_q_by_mid.get(mid),
                    nl_inten=nl_i_by_mid.get(mid),
                    exclude_ik14s=excl,
                    top_k=args.core_top_k,
                )
                if partner_specs
                else []
            )
            f_strs = [
                (
                    hill({el: int(v) for el, v in zip(ELEMENTS, fv.tolist(), strict=True) if int(v) > 0}),
                    float(ll),
                )
                for fv, ll in zip(f_vecs, f_lls.tolist(), strict=True)
            ]
            return mid, hits, hits2, scafs, cores, f_strs, f_rank

        with ThreadPoolExecutor(max_workers=args.threads) as ex:
            results = list(ex.map(_run_one, mids))

        parents_by_mid: dict[str, list[dict]] = {}
        rows_out: list[dict] = []
        rows2_out: list[dict] = []
        scaf_out: list[dict] = []
        core_out: list[dict] = []
        form_out: list[dict] = []
        for mid, hits, hits2, scafs, cores, f_strs, f_rank in results:
            parents_by_mid[mid] = hits
            f_total += 1
            if 0 <= f_rank < 1:
                f_hit1 += 1
            if 0 <= f_rank < 4:
                f_hit4 += 1
            if 0 <= f_rank < 8:
                f_hit8 += 1
            for rank_i, h in enumerate(hits):
                rows_out.append({"molecule_id": mid, "rank": rank_i, **h})
            for rank_i, h in enumerate(hits2):
                rows2_out.append({"molecule_id": mid, "rank": rank_i, **h})
            for rank_i, h in enumerate(scafs):
                scaf_out.append({"molecule_id": mid, "rank": rank_i, **h})
            for rank_i, h in enumerate(cores):
                core_out.append({"molecule_id": mid, "rank": rank_i, **h})
            for rank_i, (fs, fll) in enumerate(f_strs):
                form_out.append({"molecule_id": mid, "rank": rank_i, "formula": fs, "formula_ll": fll})

        if rows_out:
            pl.DataFrame(rows_out).write_parquet(args.out_dir / f"pubchem_parents_{rname}.parquet")
        if rows2_out:
            pl.DataFrame(rows2_out).write_parquet(args.out_dir / f"pubchem_parents2_{rname}.parquet")
        if scaf_out:
            pl.DataFrame(scaf_out).write_parquet(args.out_dir / f"pubchem_scaffolds_{rname}.parquet")
        if core_out:
            pl.DataFrame(core_out).write_parquet(args.out_dir / f"pubchem_cores_{rname}.parquet")
        if form_out:
            pl.DataFrame(form_out).write_parquet(args.out_dir / f"pubchem_formulas_{rname}.parquet")
        reach = {} if args.skip_reach_eval else _eval_one_edit_reach(parents_by_mid, mids, truth_key, truth_smi)
        summary[rname] = {
            "elapsed_s": round(time.time() - tr, 2),
            "formula_recall": {
                "top1": f"{f_hit1}/{f_total} ({f_hit1 / max(f_total, 1):.4f})",
                "top4": f"{f_hit4}/{f_total} ({f_hit4 / max(f_total, 1):.4f})",
                "top8": f"{f_hit8}/{f_total} ({f_hit8 / max(f_total, 1):.4f})",
            },
            "one_edit_reach": reach,
        }
        print(f"[pubchem-c3:{rname}] {json.dumps(summary[rname], indent=2)}", flush=True)

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[pubchem-c3] all done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
