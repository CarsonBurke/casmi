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
import torch.nn.functional as F
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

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
    analog_bridge,
    analog_edits,
    analog_score,
    c3_guided,
    c3_prior,
    c3_pseudo_ms3,
    c3_site_score,
    panel,
)

BAG_V41_CKPT = ROOT / "runs/inverse_base/v4_1-s2-f0/last.pt"
ISO_CKPT = ROOT / "runs/isophys/v3_f0_p2/last.pt" if (ROOT / "runs/isophys/v3_f0_p2/last.pt").is_file() else ROOT / "runs/isophys/f0_p2/last.pt"
ISO_RAW_F0 = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0.parquet"
ISO_LUT_F0 = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0_lut.parquet"
C3_BENCH = panel.RUNS / "c3_bench_f0"
PC_DIR = panel.RUNS / "pubchem_c3_parents"
_FAST_TAUT = tautomer_enumerator(max_tautomers=16)
_M2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_EDIT_BY_NAME = {e.name: e for e in analog_edits.ALL_EDITS}
_SUBSET_BY_REGIME = {
    "c3a_absent_np_f0": "c3a_tan85",
    "c3a_absent_np_f0_fd": "c3a_fold_disjoint",
    "c3b_timstof_f0_tan85": "c3b_tan85",
    "c3b_timstof_f0_tan65": "c3b_tan65",
}
_TAN_CAP_BY_REGIME = {
    "c3a_absent_np_f0": 0.85,
    "c3a_absent_np_f0_fd": 0.65,
    "c3b_timstof_f0_tan85": 0.85,
    "c3b_timstof_f0_tan65": 0.65,
}


def _generic_skel(mol: Chem.Mol | None) -> str:
    if mol is None:
        return ""
    try:
        sc = MurckoScaffold.GetScaffoldForMol(mol)
        if sc is None or sc.GetNumHeavyAtoms() < 6:
            return ""
        gs = MurckoScaffold.MakeScaffoldGeneric(sc)
        return Chem.MolToSmiles(gs, isomericSmiles=False) if gs is not None else ""
    except (ValueError, RuntimeError):
        return ""


def _seed_fp_and_skel(smi: str, cache: dict[str, tuple[object | None, str]]) -> tuple[object | None, str]:
    hit = cache.get(smi)
    if hit is not None:
        return hit
    m = Chem.MolFromSmiles(smi) if smi else None
    val = (_M2_GEN.GetFingerprint(m), _generic_skel(m)) if m is not None else (None, "")
    cache[smi] = val
    return val


def _seed_violates_cap(
    smi: str,
    truth_fp: object | None,
    truth_skel: str,
    tan_cap: float | None,
    cache: dict[str, tuple[object | None, str]],
) -> bool:
    if tan_cap is None or truth_fp is None or not smi:
        return False
    sfp, sskel = _seed_fp_and_skel(smi, cache)
    if sfp is None:
        return False
    if DataStructs.TanimotoSimilarity(truth_fp, sfp) >= tan_cap:
        return True
    return bool(truth_skel and sskel and sskel == truth_skel)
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


def _expand_bench_worker(args: tuple) -> tuple[str, list[tuple[str, str, str, str, str, str, float, float]]]:
    mid, qm, pc_parents, pc_parents2, pc_scafs, pc_cores, pms3_cores, coco_seeds, scaf_seeds, top_forms, spec_seeds = args
    vocab = _W_VOCAB or {}
    bank = _W_BANK or {}
    by_smi: dict[str, tuple[str, str, str, str, float, float]] = {}
    spec_rk_by_smi = {s[1]: s[0] for s in spec_seeds if s[0] and s[1]}

    if bank and pms3_cores:
        pms3_tuples = [(smi_c, pr, pf, sim_c) for _rk, smi_c, pr, pf, sim_c in pms3_cores]
        rk_dm_by_core: dict[str, tuple[str, float]] = {}
        for rk_c, smi_c, pr, pf, _sim_c in pms3_cores:
            if smi_c not in rk_dm_by_core and rk_c:
                rk_dm_by_core[smi_c] = (rk_c, c3_pseudo_ms3.partner_nl_mass(pr, pf))
        for gs, csmi, tag, psim in c3_pseudo_ms3.couple_targeted_cores(
            pms3_tuples, bank, max_out=160, max_per_core=20, max_partners=3
        ):
            prev = by_smi.get(gs)
            if prev is None or psim > prev[5]:
                rk_c, dm_c = rk_dm_by_core.get(csmi, ("", float("nan")))
                by_smi[gs] = (tag, csmi, "pms3", rk_c, float(dm_c), float(psim))

    if bank and pc_cores:
        for gs, csmi, tag, _psim in c3_pseudo_ms3.couple_targeted_cores(pc_cores, bank, max_out=96, max_per_core=8, max_partners=3):
            if gs not in by_smi:
                by_smi[gs] = (f"dcouple:{tag}", csmi, "dcouple", "", float("nan"), 0.0)

    for psmi, ename in pc_parents:
        e = _EDIT_BY_NAME.get(ename)
        if e is None or not psmi:
            continue
        rk_p = spec_rk_by_smi.get(psmi, "")
        dm_p = float(e.mass) if rk_p else float("nan")
        for gs in sorted(analog_edits.apply_extended_edit(psmi, e))[:20]:
            if gs not in by_smi:
                by_smi[gs] = (f"pc1:{ename}", psmi, e.kind, rk_p, dm_p, 0.0)

    n_pc2 = 0
    for psmi, e1, e2 in pc_parents2:
        if n_pc2 >= 128 or not psmi:
            break
        for gs in analog_edits.apply_named_2edit(psmi, e1, e2, max_mid=10, max_out=16):
            if gs not in by_smi:
                by_smi[gs] = (f"pc2:{e1}+{e2}", psmi, "2edit", "", float("nan"), 0.0)
                n_pc2 += 1
                if n_pc2 >= 128:
                    break

    n_coco = 0
    for csmi, ename in coco_seeds:
        if n_coco >= 200:
            break
        e = _EDIT_BY_NAME.get(ename)
        if e is None or not csmi:
            continue
        for gs in sorted(analog_edits.apply_extended_edit(csmi, e))[:16]:
            if gs not in by_smi:
                by_smi[gs] = (f"coco:{ename}", csmi, e.kind, "", float("nan"), 0.0)
                n_coco += 1
                if n_coco >= 200:
                    break

    tol = max(0.015, 15e-6 * max(abs(qm), 200.0)) if np.isfinite(qm) else 0.015
    for s_idx, (rk, smi, ref_nm, sim_j) in enumerate(spec_seeds):
        if not np.isfinite(qm):
            break
        dm = qm - ref_nm
        for e in analog_edits.ALL_EDITS:
            if abs(e.mass - dm) > tol or (e.kind == "move" and len(smi) > 120):
                continue
            for gs in sorted(analog_edits.apply_extended_edit(smi, e))[:16]:
                if gs not in by_smi:
                    by_smi[gs] = (f"spec:{e.name}", smi, e.kind, rk, float(dm), 0.0)
        if s_idx < 8 and sim_j >= 0.30:
            for gs, tag in analog_edits.apply_targeted_2edits(smi, dm, tol, max_mid=10, max_out=32):
                if gs not in by_smi:
                    by_smi[gs] = (f"spec2:{tag}", smi, "2edit", rk, float(dm), 0.0)

    if np.isfinite(qm) and scaf_seeds:
        n_scaf2 = 0
        for smi_s, mass_s in scaf_seeds[:12]:
            if n_scaf2 >= 64:
                break
            dm = qm - mass_s
            for gs, tag in analog_edits.apply_targeted_2edits(smi_s, dm, tol, max_mid=8, max_out=20):
                if gs not in by_smi:
                    by_smi[gs] = (f"coco2:{tag}", smi_s, "2edit", "", float("nan"), 0.0)
                    n_scaf2 += 1
                    if n_scaf2 >= 64:
                        break

    scaf_smis = [s for s in pc_scafs if s]
    for gs, _, ename in c3_guided.expand_isomer_moves(scaf_smis[:12], max_per_seed=12, max_out=64, compute_keys=False):
        if gs not in by_smi:
            by_smi[gs] = (f"pcmove:{ename}", "", "move", "", float("nan"), 0.0)

    for gs, tag in c3_site_score.expand_graph_switches(scaf_smis[:8], scaf_smis[:12], max_per_seed=10, max_out=48):
        if gs not in by_smi:
            by_smi[gs] = (f"pcswitch:{tag}", "", "switch", "", float("nan"), 0.0)

    ex_seeds = list(
        dict.fromkeys(
            scaf_smis[:12]
            + [p[0] for p in pc_parents[:16]]
            + [c[0] for c in coco_seeds[:8]]
            + [s[1] for s in spec_seeds[:6]]
        )
    )
    if vocab and top_forms:
        for gs, _, tag in c3_guided.expand_rgroup_exchange(ex_seeds, top_forms[:6], vocab, max_out=96, compute_keys=False):
            if gs not in by_smi:
                by_smi[gs] = (f"exchange:{tag}", "", "exchange", "", float("nan"), 0.0)

    if bank and top_forms:
        fvecs = []
        for fs in top_forms[:6]:
            with contextlib.suppress(Exception):
                fvecs.append(formula_vector(parse_formula(fs)))
        if fvecs:
            for gs, _, tag in c3_guided.expand_retrosynthetic_couple(ex_seeds, fvecs, bank, max_out=96, compute_keys=False):
                if gs not in by_smi:
                    by_smi[gs] = (f"couple:{tag}", "", "couple", "", float("nan"), 0.0)
            dc_seeds = list(
                dict.fromkeys(
                    [p[0] for p in pc_parents[:24]]
                    + [c[0] for c in coco_seeds[:12]]
                    + scaf_smis[:8]
                    + [s[1] for s in spec_seeds[:8]]
                )
            )
            for gs, _, tag in c3_guided.expand_direct_couple(
                dc_seeds, fvecs, bank, max_out=96, max_per_seed=10, compute_keys=False
            ):
                if gs not in by_smi:
                    by_smi[gs] = (f"dcouple:{tag}", "", "dcouple", "", float("nan"), 0.0)

    by_k: dict[str, tuple[str, str, str, str, str, float, float]] = {}
    for gs, (route, psmi, ekind, rkey, dm_v, psim) in by_smi.items():
        k = _fast_ik14(gs)
        if not k:
            continue
        prev = by_k.get(k)
        if prev is None or psim > prev[6]:
            by_k[k] = (gs, route, psmi, ekind, rkey, dm_v, psim)
    return mid, [(k, v[0], v[1], v[2], v[3], v[4], v[5], v[6]) for k, v in by_k.items()]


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
    ap.add_argument("--iso-ckpt", type=Path, default=ISO_CKPT)
    ap.add_argument("--max-gen", type=int, default=192)
    ap.add_argument("--min-per-group", type=int, default=28)
    ap.add_argument("--coco-top-k", type=int, default=48)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--emit-issued", type=str, default="")
    ap.add_argument("--emit-ranker", type=str, default="adapt_pms24_site15")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ann_f0 = pl.read_parquet(panel.PANEL / "annotated_cal.parquet").filter(pl.col("fold") == 0).join(
        pl.read_parquet(panel.PANEL / "staged_bags.parquet", columns=["molecule_id", "query_mass"]), on="molecule_id", how="left"
    )
    struct = pl.read_parquet(
        ROOT / "data/corpus/structures.parquet", columns=["mol_id", "key", "smiles", "libs", "train_ik14s"]
    )
    smi_by_key = dict(zip(struct["key"].to_list(), struct["smiles"].to_list(), strict=True))
    mol_keys_by_id: dict[int, list[str]] = {}
    enveda_keys: set[str] = set()
    for mid_s, k, lbs, tiks in zip(
        struct["mol_id"].to_list(),
        struct["key"].to_list(),
        struct["libs"].to_list(),
        struct["train_ik14s"].to_list(),
        strict=True,
    ):
        ks_row: list[str] = []
        if k:
            ks_row.append(str(k))
        for t in tiks or []:
            if t:
                ks_row.append(str(t))
        if ks_row:
            mol_keys_by_id[int(mid_s)] = ks_row
        if lbs and all(str(lb).startswith("enveda") for lb in lbs):
            enveda_keys.update(ks_row)
    gnps_sub_keys: dict[str, set[str]] = {}
    gnps_sub_p = C3_BENCH / "gnps_sub_mol_ids.parquet"
    if gnps_sub_p.is_file():
        gdf = pl.read_parquet(gnps_sub_p)
        for g_name, mids_g in zip(gdf["gnps_sub"].to_list(), gdf["mol_ids"].to_list(), strict=True):
            ks_g: set[str] = set()
            for mid_g in mids_g or ():
                ks_g.update(mol_keys_by_id.get(int(mid_g), ()))
            gnps_sub_keys[str(g_name)] = ks_g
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
    bit_q_all = F.normalize(u_bag.get("bit_query", u_bag.get("bits")), dim=-1).float()
    bit_scale_val = float(bag_model.bit_scale().float().item())
    formula_w_val = float(bag_model.formula_w().float().item()) if bag_model.cfg.formula else 0.0
    formula_mod = bag_model.formula if bag_model.cfg.formula else None
    print(f"[c3-bench] BagModel v4.1 encoded {n_q} bags in {time.time() - t0:.1f}s", flush=True)

    raw_top_smis: dict[str, list[tuple[str, str]]] = {}
    if ISO_RAW_F0.is_file() and ISO_LUT_F0.is_file():
        raw_df = pl.read_parquet(ISO_RAW_F0).filter(pl.col("molecule_id").is_in(all_mids)).join(
            pl.read_parquet(ISO_LUT_F0), on="row", how="left"
        )
        for mid_t, grp in raw_df.group_by("molecule_id", maintain_order=True):
            m_id = str(mid_t[0])
            ks_g = grp["key"].fill_null("").to_list()
            ss_g = grp["smiles"].fill_null("").to_list()
            sc_g = (
                grp["s1"].to_numpy().astype(np.float64)
                + grp["cross"].to_numpy().astype(np.float64)
                + 0.75 * grp["prior"].to_numpy().astype(np.float64)
                + 4.0 * grp["isophys_score"].to_numpy().astype(np.float64)
            )
            ord_g = np.argsort(-sc_g)[:16]
            raw_top_smis[m_id] = [(ks_g[j], ss_g[j]) for j in ord_g.tolist() if ss_g[j]]

    nb_noabs = _load_nb(panel.RUNS / "analog_s2_clean_noabs/analog_neighbors_all.parquet")
    nb_f0mask = _load_nb(panel.RUNS / "analog_s2_clean_f0mask/analog_neighbors_all.parquet")
    for p_ext in (panel.RUNS / "analog_s2_clean_noabs/ext_smiles.parquet", panel.RUNS / "analog_s2_clean_f0mask/ext_smiles.parquet"):
        if p_ext.is_file():
            edf = pl.read_parquet(p_ext)
            for k, s in zip(edf["key"].to_list(), edf["smiles"].to_list(), strict=True):
                smi_by_key.setdefault(str(k), str(s))

    guided_pool_smis = sorted(
        {s for lst in raw_top_smis.values() for _, s in lst}
        | {smi_by_key[str(r["ref_key"])] for nbm in (nb_noabs, nb_f0mask) for lst in nbm.values() for r in lst if str(r["ref_key"]) in smi_by_key}
    )
    gs2i = {s: i for i, s in enumerate(guided_pool_smis)}
    guided_m2_all = analog_bridge.compute_m2_packed(guided_pool_smis, workers=args.workers)
    coco_idx = c3_guided.Coco9216Index(workers=args.workers)
    def _row_gnps_keys(r: dict) -> set[str]:
        out_g: set[str] = set()
        for g_name in r.get("gnps_sub") or ():
            out_g |= gnps_sub_keys.get(str(g_name), set())
        return out_g

    c3a_excl = {
        str(r["molecule_id"]): (
            set(r["remove_ik14s_tan85"])
            | set(r["remove_db_ik14s_tan85"])
            | {str(r["key"])}
            | f0_panel_keys
            | enveda_keys
            | _row_gnps_keys(r)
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
            | _row_gnps_keys(r)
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
    pms3_specs = (
        c3_pseudo_ms3.clean_partner_specs(bank)
        + c3_pseudo_ms3.composite_partner_specs(bank)
        + c3_pseudo_ms3.edit_conjugate_specs()
    )
    pms3_det_all = {
        m: c3_pseudo_ms3.detect_neutral_losses(q_scans.get(m, []), pms3_specs, min_inten=0.015, top_k=12)
        for m in all_mids
    }

    regimes = [
        ("c3a_absent_np_f0", "c3a_absent_np_f0", c3a_df["molecule_id"].to_list(), nb_noabs, c3a_excl),
        ("c3a_absent_np_f0_fd", "c3a_absent_np_f0_fd", c3a_df["molecule_id"].to_list(), nb_f0mask, c3a_excl_fd),
        ("c3b_timstof_f0_tan85", "c3b_timstof_f0_tan85", c3b_df["molecule_id"].to_list(), nb_noabs, c3b_ex85),
        ("c3b_timstof_f0_tan65", "c3b_timstof_f0_tan65", c3b_df["molecule_id"].to_list(), nb_f0mask, c3b_ex65),
        ("c3_other_noabs", "c3_other_noabs", c3o_mids, nb_noabs, {m: {truth_key[m]} for m in c3o_mids}),
        ("c3_other_f0mask", "c3_other_f0mask", c3o_mids, nb_f0mask, {m: {truth_key[m]} for m in c3o_mids}),
    ]

    seed_cache: dict[str, tuple[object | None, str]] = {}
    truth_fp_skel: dict[str, tuple[object | None, str]] = {
        m: _seed_fp_and_skel(truth_smi.get(m, ""), seed_cache) for m in all_mids
    }
    expanded_by_reg: dict[str, dict[str, list[tuple[str, str, str, str, str, str, float, float]]]] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_init_w, initargs=(vocab, bank)) as ex:
        for rname, pc_tag, mids, nbm, exm in regimes:
            tan_cap = _TAN_CAP_BY_REGIME.get(rname)
            pms3_cores_reg = c3_pseudo_ms3.search_pseudo_ms3_cores(
                {m: q_scans.get(m, []) for m in mids},
                {m: pms3_det_all.get(m, []) for m in mids},
                exm,
            )
            p_path = PC_DIR / f"pubchem_parents_{pc_tag}.parquet"
            p2_path = PC_DIR / f"pubchem_parents2_{pc_tag}.parquet"
            s_path = PC_DIR / f"pubchem_scaffolds_{pc_tag}.parquet"
            f_path = PC_DIR / f"pubchem_formulas_{pc_tag}.parquet"
            c_path = PC_DIR / f"pubchem_cores_{pc_tag}.parquet"
            for req_p in (p_path, s_path, f_path):
                if not req_p.is_file():
                    raise FileNotFoundError(f"missing required PubChem parquet for {rname}: {req_p}")
            p_df = pl.read_parquet(p_path)
            s_df = pl.read_parquet(s_path)
            f_df = pl.read_parquet(f_path)
            p_m: dict[str, list[tuple[str, str]]] = {}
            p2_m: dict[str, list[tuple[str, str, str]]] = {}
            s_m: dict[str, list[str]] = {}
            c_m: dict[str, list[tuple[str, str, str, float]]] = {}
            f_m: dict[str, list[str]] = {}
            n_cap_drop = 0
            for r in p_df.iter_rows(named=True):
                mid_r = str(r["molecule_id"])
                smi_r = str(r["smiles"])
                if str(r["ik14"]) in exm.get(mid_r, set()):
                    continue
                tfp_r, tsk_r = truth_fp_skel.get(mid_r, (None, ""))
                if _seed_violates_cap(smi_r, tfp_r, tsk_r, tan_cap, seed_cache):
                    n_cap_drop += 1
                    continue
                p_m.setdefault(mid_r, []).append((smi_r, str(r["edit_name"])))
            if p2_path.is_file():
                for r in pl.read_parquet(p2_path).iter_rows(named=True):
                    mid_r = str(r["molecule_id"])
                    smi_r = str(r["smiles"])
                    if str(r["ik14"]) in exm.get(mid_r, set()):
                        continue
                    tfp_r, tsk_r = truth_fp_skel.get(mid_r, (None, ""))
                    if _seed_violates_cap(smi_r, tfp_r, tsk_r, tan_cap, seed_cache):
                        n_cap_drop += 1
                        continue
                    p2_m.setdefault(mid_r, []).append((smi_r, str(r["edit1"]), str(r["edit2"])))
            for r in s_df.iter_rows(named=True):
                mid_r = str(r["molecule_id"])
                smi_r = str(r["smiles"])
                if str(r["ik14"]) in exm.get(mid_r, set()):
                    continue
                tfp_r, tsk_r = truth_fp_skel.get(mid_r, (None, ""))
                if _seed_violates_cap(smi_r, tfp_r, tsk_r, tan_cap, seed_cache):
                    n_cap_drop += 1
                    continue
                s_m.setdefault(mid_r, []).append(smi_r)
            if c_path.is_file():
                for r in pl.read_parquet(c_path).iter_rows(named=True):
                    mid_r = str(r["molecule_id"])
                    smi_r = str(r["smiles"])
                    if str(r["ik14"]) in exm.get(mid_r, set()):
                        continue
                    tfp_r, tsk_r = truth_fp_skel.get(mid_r, (None, ""))
                    if _seed_violates_cap(smi_r, tfp_r, tsk_r, tan_cap, seed_cache):
                        n_cap_drop += 1
                        continue
                    c_m.setdefault(mid_r, []).append((smi_r, str(r["partner_role"]), str(r["partner_formula"]), 0.0))
            for r in f_df.iter_rows(named=True):
                f_m.setdefault(str(r["molecule_id"]), []).append(str(r["formula"]))
            tasks = []
            for m in mids:
                excl = exm.get(m, set())
                tfp_m, tsk_m = truth_fp_skel.get(m, (None, ""))
                specs = [
                    (str(r["ref_key"]), smi_by_key[str(r["ref_key"])], float(r["ref_nm"]), float(r["sim_joint"]))
                    for r in nbm.get(m, [])
                    if float(r["sim_joint"]) >= 0.12
                    and str(r["ref_key"]) not in excl
                    and str(r["ref_key"]) in smi_by_key
                    and not _seed_violates_cap(smi_by_key[str(r["ref_key"])], tfp_m, tsk_m, tan_cap, seed_cache)
                ]
                qm = float(qm_map[m]) if qm_map.get(m) is not None else float("nan")
                qi = mid_to_qi.get(m)
                coco_seeds: list[tuple[str, str]] = []
                scaf_seeds: list[tuple[str, float]] = []
                if qi is not None and np.isfinite(qm):
                    g_smis = [s for k, s in raw_top_smis.get(m, []) if k not in excl and s in gs2i]
                    g_m2 = guided_m2_all[np.array([gs2i[s] for s in g_smis], dtype=np.int64)] if g_smis else None
                    a_smis = [s[1] for s in specs if s[1] in gs2i]
                    a_m2 = guided_m2_all[np.array([gs2i[s] for s in a_smis], dtype=np.int64)] if a_smis else None
                    a_sim = np.array([s[3] for s in specs if s[1] in gs2i], dtype=np.float32) if a_smis else None
                    c_raw = coco_idx.select_guided_parents(
                        qm,
                        bit_q_all[qi],
                        bit_scale_val,
                        u_bag["formula"][qi] if formula_mod is not None else None,
                        formula_mod,
                        formula_w_val,
                        guided_m2=g_m2,
                        analog_m2=a_m2,
                        analog_sim=a_sim,
                        exclude_ik14s=excl,
                        top_k=args.coco_top_k,
                        device=device,
                    )
                    coco_seeds = [
                        (s, e.name)
                        for s, _k, e, _, _, _ in c_raw
                        if not _seed_violates_cap(s, tfp_m, tsk_m, tan_cap, seed_cache)
                    ]
                    s_raw = coco_idx.select_scaffold_parents(
                        qm,
                        bit_q_all[qi],
                        bit_scale_val,
                        guided_m2=g_m2,
                        analog_m2=a_m2,
                        analog_sim=a_sim,
                        exclude_ik14s=excl,
                        top_k=16,
                        device=device,
                    )
                    scaf_seeds = [
                        (s, m_s)
                        for s, _k, m_s, _ in s_raw
                        if not _seed_violates_cap(s, tfp_m, tsk_m, tan_cap, seed_cache)
                    ]
                pms3_m = [
                    x
                    for x in pms3_cores_reg.get(m, [])
                    if not _seed_violates_cap(x[1], tfp_m, tsk_m, tan_cap, seed_cache)
                ]
                tasks.append(
                    (
                        m,
                        qm,
                        p_m.get(m, []),
                        p2_m.get(m, []),
                        s_m.get(m, []),
                        c_m.get(m, []),
                        pms3_m,
                        coco_seeds,
                        scaf_seeds,
                        f_m.get(m, []),
                        specs,
                    )
                )
            expanded_by_reg[rname] = dict(ex.map(_expand_bench_worker, tasks))
            print(
                f"[c3-bench] expanded {rname} ({len(mids)} bags, tan_cap={tan_cap}, filtered={n_cap_drop}) at {time.time() - t0:.1f}s",
                flush=True,
            )

    coco_idx.release_gpu()
    spec_parent_keys = {
        x[5]
        for exp_m in expanded_by_reg.values()
        for lst in exp_m.values()
        for x in lst
        if x[5]
    }
    ref_spectra = c3_site_score.load_ref_spectra_by_key(spec_parent_keys)
    print(f"[c3-bench] loaded {len(ref_spectra):,} donor spectra for {len(spec_parent_keys):,} spec parent keys", flush=True)

    iso_model = load_isophys_checkpoint(args.iso_ckpt, device, use_ema=True)
    resolver = SmilesRecordResolver(heavy_3cut=True, workers=8, use_cache=False)
    print(f"[c3-bench] loaded IsoPhys from {args.iso_ckpt}", flush=True)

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
            for _k, s, _rt, _ps, _ek, _rk, _dm, _pm in exp_m.get(m, []):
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
        kept_pms: list[np.ndarray] = []
        kept_pr: list[np.ndarray] = []
        kept_site: list[np.ndarray] = []
        kept_qnp: list[float] = []
        kept_r: list[list[str]] = []
        kept_nd: list[list[bool]] = []
        truth_mols = {m: Chem.MolFromSmiles(truth_smi[m]) if truth_smi.get(m) else None for m in mids}
        truth_forms = {
            m: rdMolDescriptors.CalcMolFormula(tm) if tm is not None else ""
            for m, tm in truth_mols.items()
        }
        for m, s1_arr in zip(valid_mids, s1_pre, strict=True):
            lst = exp_m[m]
            an_arr = an_by_m[m]
            pm_arr = np.array([x[7] for x in lst], dtype=np.float64)
            pre = s1_arr.astype(np.float64) + 20.0 * an_arr.astype(np.float64) + 12.0 * pm_arr
            pms_rank = 30.0 * pm_arr + 0.35 * s1_arr.astype(np.float64)
            ord_g = c3_site_score.select_stratified_topk(
                pre,
                [x[2] for x in lst],
                max_gen=args.max_gen,
                min_per_group=args.min_per_group,
                group_scores={"pms3": pms_rank},
            )
            ks, ss, aa, pm_l, rr, nd = [], [], [], [], [], []
            ps_l, pk_l, pdm_l = [], [], []
            seen = set()
            ts_m = truth_smi.get(m, "")
            tm_m = truth_mols.get(m)
            for j in ord_g.tolist():
                ck = _canon_ik14(lst[j][1]) or lst[j][0]
                if ck in seen:
                    continue
                seen.add(ck)
                ks.append(ck)
                ss.append(lst[j][1])
                aa.append(float(an_arr[j]))
                pm_l.append(float(pm_arr[j]))
                rr.append(lst[j][2])
                nd.append(not c3_guided.is_derivative_seed_leak(lst[j][3], ts_m, lst[j][4], truth_mol=tm_m))
                ps_l.append(lst[j][3])
                pk_l.append(lst[j][5])
                pdm_l.append(lst[j][6])
            kept_k.append(ks)
            kept_s.append(ss)
            kept_a.append(np.asarray(aa, dtype=np.float32))
            kept_pms.append(np.asarray(pm_l, dtype=np.float32))
            excl_m = exm.get(m, set())
            q_np_est = c3_prior.estimate_query_np([s for k_c, s in raw_top_smis.get(m, []) if k_c not in excl_m])
            kept_qnp.append(float(q_np_est))
            pr_arr, _, _ = c3_prior.score_chemical_prior(ss, query_np_est=q_np_est)
            kept_pr.append(pr_arr)
            kept_site.append(c3_site_score.score_bag_shift_sites(q_scans.get(m, []), ss, ps_l, pk_l, pdm_l, ref_spectra))
            kept_r.append(rr)
            kept_nd.append(nd)

        bag_s1, bag_x = score_smiles_candidates(bag_model, spectra, scans[qis], mass_bag[qis], kept_s, device, workers=args.workers, score_cross=True, u_precomputed=u_sub)
        iso_res = score_raw_bags_candidates(iso_model, [q_scans.get(m, []) for m in valid_mids], kept_s, device, resolver=resolver, use_bilateral=True)

        metrics = {}
        r_raw = 0
        r_raw_nd = 0
        raw_routes: Counter[str] = Counter()
        for m in mids:
            tk = truth_key[m]
            ts_m = truth_smi.get(m, "")
            tm_m = truth_mols.get(m)
            tf_m = truth_forms.get(m, "")
            hit_any = False
            hit_nd = False
            hit_rt = ""
            for x in exp_m.get(m, []):
                matched = x[0] == tk
                if not matched and tf_m:
                    xm = Chem.MolFromSmiles(x[1])
                    if xm is not None and rdMolDescriptors.CalcMolFormula(xm) == tf_m:
                        matched = (_canon_ik14(x[1]) or x[0]) == tk
                if matched:
                    hit_any = True
                    if not c3_guided.is_derivative_seed_leak(x[3], ts_m, x[4], truth_mol=tm_m):
                        hit_nd = True
                        if not hit_rt:
                            hit_rt = x[2].split(":", 1)[0]
                        break
            r_raw += int(hit_any)
            r_raw_nd += int(hit_nd)
            if hit_rt:
                raw_routes[hit_rt] += 1
        r_kept = sum(truth_key[m] in ks for m, ks in zip(valid_mids, kept_k, strict=True))
        for mname, mode, ws1, wx, w_iso, w_an, w_pms, w_pr, w_site in (
            ("bag_only", "fixed", 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            ("bag_bal_an24_pms14", "fixed", 1.0, 0.3, 2.0, 24.0, 14.0, 0.0, 0.0),
            ("phys_lead", "fixed", 0.25, 0.05, 4.0, 12.0, 14.0, 0.0, 0.0),
            ("phys_lead_pr20", "fixed", 0.25, 0.05, 4.0, 12.0, 14.0, 2.0, 0.0),
            ("phys_mid_pr15", "fixed", 0.40, 0.10, 4.0, 16.0, 14.0, 1.5, 0.0),
            ("phys_mid_pr15_site15", "fixed", 0.40, 0.10, 4.0, 16.0, 14.0, 1.5, 1.5),
            ("phys_pms24_pr20", "fixed", 0.15, 0.0, 4.0, 20.0, 24.0, 2.0, 0.0),
            ("adapt_phys_pr", "adapt", 0.0, 0.0, 0.0, 0.0, 14.0, 2.0, 0.0),
            ("adapt_phys_pr_site15", "adapt", 0.0, 0.0, 0.0, 0.0, 14.0, 2.0, 1.5),
            ("adapt_pms24_site15", "adapt24", 0.0, 0.0, 0.0, 0.0, 24.0, 2.0, 1.5),
            ("iso_pure", "fixed", 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0),
        ):
            rrs = []
            rrs_nd = []
            t1 = t5 = t1_nd = 0
            hit_routes: Counter[str] = Counter()
            emit_rows: list[dict] = []
            for m, ks, aa, pmv, prv, st, qnp, rts, nds, s1v, xv, ir in zip(
                valid_mids,
                kept_k,
                kept_a,
                kept_pms,
                kept_pr,
                kept_site,
                kept_qnp,
                kept_r,
                kept_nd,
                bag_s1,
                bag_x,
                iso_res,
                strict=True,
            ):
                if mode == "adapt":
                    alpha = float(np.clip((qnp + 0.5) / 2.0, 0.0, 1.0))
                    c_s1 = 1.0 - 0.70 * alpha
                    c_x = 0.30 - 0.25 * alpha
                    c_iso = 2.0 + 2.0 * alpha
                    c_an = 24.0 - 10.0 * alpha
                    c_pr = w_pr * alpha
                elif mode == "adapt24":
                    alpha = float(np.clip((qnp + 0.5) / 2.0, 0.0, 1.0))
                    c_s1 = 1.0 - 0.85 * alpha
                    c_x = 0.30 * (1.0 - alpha)
                    c_iso = 2.0 + 2.0 * alpha
                    c_an = 24.0 - 4.0 * alpha
                    c_pr = w_pr * alpha
                else:
                    c_s1, c_x, c_iso, c_an, c_pr = ws1, wx, w_iso, w_an, w_pr
                sc = (
                    c_s1 * s1v.astype(np.float64)
                    + c_x * xv.astype(np.float64)
                    + c_iso * ir["score"].astype(np.float64)
                    + c_an * aa.astype(np.float64)
                    + w_pms * pmv.astype(np.float64)
                    + c_pr * prv.astype(np.float64)
                    + w_site * st.astype(np.float64)
                )
                ord_v = np.argsort(-sc)[:25]
                ranked = [ks[j] for j in ord_v.tolist()]
                if args.emit_issued and mname == args.emit_ranker and rname in _SUBSET_BY_REGIME:
                    for rk_i, k_i in enumerate(ranked, 1):
                        emit_rows.append({"molecule_id": m, "rank": rk_i, "key": k_i})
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
            if args.emit_issued and mname == args.emit_ranker and rname in _SUBSET_BY_REGIME and emit_rows:
                iss_dir = C3_BENCH / "issued"
                iss_dir.mkdir(parents=True, exist_ok=True)
                sub_name = _SUBSET_BY_REGIME[rname]
                out_p = iss_dir / f"{args.emit_issued}__{sub_name}.parquet"
                pl.DataFrame(emit_rows).write_parquet(out_p)
                out_p.with_suffix(".meta.json").write_text(
                    json.dumps(
                        {
                            "subset": sub_name,
                            "exclude_gnps_sub": sub_name.startswith("c3a_"),
                            "exclude_f0_panel": sub_name.startswith("c3a_"),
                            "exclude_enveda_only": True,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        summary[rname] = {
            "n": len(mids),
            "elapsed_s": round(time.time() - tr, 1),
            "raw_reach": f"{r_raw}/{len(mids)} ({r_raw / max(len(mids), 1):.4f})",
            "raw_reach_noderiv": f"{r_raw_nd}/{len(mids)} ({r_raw_nd / max(len(mids), 1):.4f})",
            "raw_routes_noderiv": dict(raw_routes.most_common()),
            "kept_reach": f"{r_kept}/{len(mids)} ({r_kept / max(len(mids), 1):.4f})",
            "metrics": metrics,
        }
        print(f"[c3-bench:{rname}] {json.dumps(summary[rname], indent=2)}", flush=True)

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[c3-bench] all done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
