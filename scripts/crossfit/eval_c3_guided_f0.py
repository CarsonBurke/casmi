from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from casmi.core.chem import formula_vector, parse_formula, tautomer_enumerator
from casmi.pipeline.crossfit import (
    ROOT,
    analog_bridge,
    analog_edits,
    analog_score,
    c1_gate,
    c3_gate,
    c3_guided,
    c3_prior,
    c3_pseudo_ms3,
    c3_site_score,
    panel,
)

ISO_RAW_F0 = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0.parquet"
ISO_LUT_F0 = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0_lut.parquet"
ISO_CKPT = ROOT / "runs/isophys/f0_p2/last.pt"
BAG_CKPT = ROOT / "runs/inverse_base/v4_1-s2-f0/last.pt"
C1_GATE_DIR = panel.RUNS / "c1_gate"
BASE_ANALOG_DIR = panel.RUNS / "analog_s2"
_FAST_TAUT = tautomer_enumerator(max_tautomers=16)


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
        try:
            return Chem.MolToInchiKey(m)[:14] or ""
        except (ValueError, RuntimeError):
            return ""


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


def _group_nb(df: pl.DataFrame, max_k: int = 32) -> dict[str, list[dict]]:
    sub = df.filter(pl.col("rank") < max_k).sort(["molecule_id", "rank"])
    out: dict[str, list[dict]] = {}
    for r in sub.iter_rows(named=True):
        out.setdefault(r["molecule_id"], []).append(r)
    return out


_WORKER_VOCAB: dict[str, list[tuple[str, int, int]]] | None = None
_WORKER_BANK: dict[tuple[str, str], list[tuple[str, int, int]]] | None = None


def _init_worker(
    vocab: dict[str, list[tuple[str, int, int]]],
    bank: dict[tuple[str, str], list[tuple[str, int, int]]],
) -> None:
    global _WORKER_VOCAB, _WORKER_BANK
    _WORKER_VOCAB = vocab
    _WORKER_BANK = bank


def _expand_query_worker(args: tuple) -> tuple[str, list[tuple[str, str, str, str, str, str, float]]]:
    (
        mid,
        q_nm,
        pc_seeds,
        pc_seeds2,
        pc_scafs,
        pc_cores,
        pms3_cores,
        coco_seeds,
        scaf_seeds,
        spec_seeds,
        guided_smis,
        top_formulas,
        top_fvecs,
        use_exchange,
    ) = args
    vocab = _WORKER_VOCAB or {}
    bank = _WORKER_BANK or {}
    by_smi: dict[str, tuple[str, str, str, str, float]] = {}

    if use_exchange and bank and pms3_cores:
        for gs, csmi, tag, psim in c3_pseudo_ms3.couple_targeted_cores(
            pms3_cores, bank, max_out=160, max_per_core=20, max_partners=3
        ):
            prev = by_smi.get(gs)
            if prev is None or psim > prev[4]:
                by_smi[gs] = ("pms3", csmi, tag, "pms3", float(psim))

    if use_exchange and bank and pc_cores:
        for gs, csmi, tag, _psim in c3_pseudo_ms3.couple_targeted_cores(pc_cores, bank, max_out=96, max_per_core=8, max_partners=3):
            if gs not in by_smi:
                by_smi[gs] = ("dcouple", csmi, f"dcouple:{tag}", "dcouple", 0.0)

    n_pc = 0
    for smi, p_ik, edit in pc_seeds:
        if n_pc >= 240:
            break
        outs = analog_edits.apply_extended_edit(smi, edit)
        for gs in sorted(outs)[:18]:
            if gs not in by_smi:
                by_smi[gs] = (p_ik, smi, f"pc1:{edit.name}", edit.kind, 0.0)
                n_pc += 1
                if n_pc >= 240:
                    break

    n_pc2 = 0
    for smi, p_ik, e1, e2 in pc_seeds2:
        if n_pc2 >= 128 or not smi:
            break
        for gs in analog_edits.apply_named_2edit(smi, e1, e2, max_mid=10, max_out=16):
            if gs not in by_smi:
                by_smi[gs] = (p_ik, smi, f"pc2:{e1}+{e2}", "2edit", 0.0)
                n_pc2 += 1
                if n_pc2 >= 128:
                    break

    n_coco = 0
    for smi, p_ik, edit in coco_seeds:
        if n_coco >= 200:
            break
        outs = analog_edits.apply_extended_edit(smi, edit)
        for gs in sorted(outs)[:16]:
            if gs not in by_smi:
                by_smi[gs] = (p_ik, smi, f"coco:{edit.name}", edit.kind, 0.0)
                n_coco += 1
                if n_coco >= 200:
                    break

    tol = max(0.015, 15e-6 * max(abs(q_nm), 200.0)) if np.isfinite(q_nm) else 0.015
    n_spec = 0
    for s_idx, (rk, smi, ref_nm, sim_j) in enumerate(spec_seeds):
        if not np.isfinite(q_nm) or n_spec >= 200:
            break
        dm = q_nm - ref_nm
        for e in analog_edits.ALL_EDITS:
            if abs(e.mass - dm) > tol:
                continue
            if e.kind == "move" and len(smi) > 120:
                continue
            outs = analog_edits.apply_extended_edit(smi, e)
            for gs in sorted(outs)[:16]:
                if gs not in by_smi:
                    by_smi[gs] = (rk, smi, f"spec:{e.name}", e.kind, 0.0)
                    n_spec += 1
        if s_idx < 8 and sim_j >= 0.30:
            for gs, tag in analog_edits.apply_targeted_2edits(smi, dm, tol, max_mid=10, max_out=32):
                if gs not in by_smi:
                    by_smi[gs] = (rk, smi, f"spec2:{tag}", "2edit", 0.0)

    if np.isfinite(q_nm) and scaf_seeds:
        n_scaf2 = 0
        for smi_s, ik_s, mass_s in scaf_seeds[:12]:
            if n_scaf2 >= 64:
                break
            dm = q_nm - mass_s
            for gs, tag in analog_edits.apply_targeted_2edits(smi_s, dm, tol, max_mid=8, max_out=20):
                if gs not in by_smi:
                    by_smi[gs] = (ik_s, smi_s, f"scaf2:{tag}", "2edit", 0.0)
                    n_scaf2 += 1
                    if n_scaf2 >= 64:
                        break

    move_seeds = list(dict.fromkeys(pc_scafs[:10] + guided_smis[:8]))
    for gs, _, ename in c3_guided.expand_isomer_moves(move_seeds, max_per_seed=12, max_out=56, compute_keys=False):
        if gs not in by_smi:
            by_smi[gs] = ("guided", "", f"gmove:{ename}", "move", 0.0)

    sw_seeds = list(dict.fromkeys(pc_scafs[:6] + guided_smis[:4]))
    sw_refs = list(dict.fromkeys(pc_scafs[:10] + guided_smis[:8]))
    for gs, tag in c3_site_score.expand_graph_switches(sw_seeds, sw_refs, max_per_seed=8, max_out=40):
        if gs not in by_smi:
            by_smi[gs] = ("switch", "", f"pcswitch:{tag}", "switch", 0.0)

    if use_exchange and vocab and top_formulas:
        ex_seeds = list(
            dict.fromkeys(
                pc_scafs[:10]
                + guided_smis[:8]
                + [s[0] for s in pc_seeds[:12]]
                + [s[0] for s in scaf_seeds[:8]]
                + [s[0] for s in coco_seeds[:6]]
                + [s[1] for s in spec_seeds[:6]]
            )
        )
        for gs, _, tag in c3_guided.expand_rgroup_exchange(
            ex_seeds, top_formulas[:6], vocab, max_out=96, compute_keys=False
        ):
            if gs not in by_smi:
                by_smi[gs] = ("exchange", "", tag, "exchange", 0.0)

    if use_exchange and bank and top_fvecs:
        cp_seeds = list(
            dict.fromkeys(
                pc_scafs[:10]
                + guided_smis[:8]
                + [s[0] for s in pc_seeds[:12]]
                + [s[0] for s in scaf_seeds[:8]]
                + [s[0] for s in coco_seeds[:6]]
                + [s[1] for s in spec_seeds[:6]]
            )
        )
        for gs, _, tag in c3_guided.expand_retrosynthetic_couple(
            cp_seeds, top_fvecs[:6], bank, max_out=96, compute_keys=False
        ):
            if gs not in by_smi:
                by_smi[gs] = ("couple", "", tag, "couple", 0.0)
        dc_seeds = list(
            dict.fromkeys(
                [s[0] for s in pc_seeds[:24]]
                + [s[0] for s in scaf_seeds[:10]]
                + [s[1] for s in spec_seeds[:6]]
            )
        )
        for gs, _, tag in c3_guided.expand_direct_couple(
            dc_seeds, top_fvecs[:6], bank, max_out=96, max_per_seed=10, compute_keys=False
        ):
            if gs not in by_smi:
                by_smi[gs] = ("dcouple", "", tag, "dcouple", 0.0)

    by_key: dict[str, tuple[str, str, str, str, str, float]] = {}
    for gs, (parent_ik, parent_smi, route, edit_kind, psim) in by_smi.items():
        k = _fast_ik14(gs)
        if not k:
            continue
        prev = by_key.get(k)
        if prev is None or psim > prev[5]:
            by_key[k] = (gs, parent_ik, parent_smi, route, edit_kind, psim)

    return mid, [(k, v[0], v[1], v[2], v[3], v[4], v[5]) for k, v in by_key.items()]


def _score_analog_set(
    cand_keys: list[str],
    cand_idx: np.ndarray,
    rlist: list[dict],
    ref_smi: dict[str, str],
    s2i: dict[str, int],
    packed: np.ndarray,
    forms: np.ndarray,
    device: torch.device,
    q_nm: float = float("nan"),
) -> np.ndarray:
    n_c = len(cand_keys)
    if n_c == 0 or not rlist:
        return np.zeros(n_c, dtype=np.float32)
    r_valid = [
        (j, s2i[ref_smi[r["ref_key"]]])
        for j, r in enumerate(rlist)
        if r["ref_key"] in ref_smi and ref_smi[r["ref_key"]] in s2i
    ]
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
    r_sub = [rlist[x[0]] for x in r_valid]
    exp_dm = (
        np.array([q_nm - float(r["ref_nm"]) for r in r_sub], dtype=np.float64)
        if np.isfinite(q_nm)
        else None
    )
    f_cons = analog_score.formula_consistency_matrix(f_cand, forms[ri], expected_delta_mass=exp_dm)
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
        withhold_own=True,
    )
    return sc_d["joint_chem"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analog-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bag-ckpt", type=Path, default=BAG_CKPT)
    ap.add_argument("--iso-ckpt", type=Path, default=ROOT / "runs/isophys/v3_f0_p2/last.pt" if (ROOT / "runs/isophys/v3_f0_p2/last.pt").is_file() else ISO_CKPT)
    ap.add_argument("--pubchem-parents", type=Path, default=None)
    ap.add_argument("--pubchem-parents2", type=Path, default=None)
    ap.add_argument("--pubchem-scaffolds", type=Path, default=None)
    ap.add_argument("--pubchem-cores", type=Path, default=None)
    ap.add_argument("--pubchem-formulas", type=Path, default=None)
    ap.add_argument("--coco-top-k", type=int, default=48)
    ap.add_argument("--max-gen-per-bag", type=int, default=192)
    ap.add_argument("--min-per-group", type=int, default=28)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--iso-workers", type=int, default=8)
    ap.add_argument("--no-exchange", action="store_true")
    ap.add_argument("--rescore-cat", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from casmi.models.inverse.bag.serve import ServeEngine, _pack_test_spectra, load_bag_checkpoint
    from casmi.models.inverse.bag.smiles_score import InMemoryMolecules, score_smiles_candidates
    from casmi.models.inverse.bag.spectra import MAX_SCANS
    from casmi.models.isophys.score import (
        SmilesRecordResolver,
        load_isophys_checkpoint,
        score_raw_bags_candidates,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ann = pl.read_parquet(panel.PANEL / "annotated_cal.parquet")
    bags_q = pl.read_parquet(panel.PANEL / "staged_bags.parquet", columns=["molecule_id", "query_mass", "mass_ok"])
    ann_f0 = ann.filter(pl.col("fold") == 0).join(bags_q, on="molecule_id", how="left")
    f0_mids = sorted(ann_f0["molecule_id"].to_list())
    qmass_by_mid = dict(zip(ann_f0["molecule_id"].to_list(), ann_f0["query_mass"].to_list(), strict=True))
    truth_by_mid = dict(zip(ann_f0["molecule_id"].to_list(), ann_f0["key"].to_list(), strict=True))
    from casmi.pipeline.crossfit import analog_engine

    seed_mask_mode = "fold_disjoint" if "f0mask" in args.tag else "no_absent"
    global_excl = analog_engine._extra_mask_keys(seed_mask_mode, held_fold=0 if seed_mask_mode == "fold_disjoint" else None)
    print(f"[c3-guided] seed exclusion mode={seed_mask_mode} ({len(global_excl):,} excluded keys, zero oracle cls/truth branching)", flush=True)

    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles"])
    ref_smi = dict(zip(struct["key"].to_list(), struct["smiles"].to_list(), strict=True))
    ext_smi_p = args.analog_dir / "ext_smiles.parquet"
    if ext_smi_p.exists():
        ext_df = pl.read_parquet(ext_smi_p)
        for k, s in zip(ext_df["key"].to_list(), ext_df["smiles"].to_list(), strict=True):
            ref_smi.setdefault(k, s)

    batches = sorted(ann_f0["batch"].unique().to_list())
    q_df = pl.concat(
        [pl.read_parquet(panel.QUERIES / f"batch{int(b):02d}/test.parquet").filter(pl.col("molecule_id").is_in(f0_mids)) for b in batches]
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

    raw = pl.read_parquet(ISO_RAW_F0).join(pl.read_parquet(ISO_LUT_F0), on="row", how="left")
    raw_by_mol: dict[str, dict] = {}
    for mid_t, grp in raw.group_by("molecule_id", maintain_order=True):
        m = str(mid_t[0])
        ks = grp["key"].fill_null("").to_list()
        smis = grp["smiles"].fill_null("").to_list()
        s1 = grp["s1"].to_numpy().astype(np.float64)
        cross = grp["cross"].to_numpy().astype(np.float64)
        prior = grp["prior"].to_numpy().astype(np.float64)
        iso = grp["isophys_score"].to_numpy().astype(np.float64)
        base = s1 + cross + 0.75 * prior + 4.0 * iso
        ord_b = np.argsort(-base)
        raw_by_mol[m] = {
            "keys": ks,
            "smiles": smis,
            "key_set": set(ks),
            "s1": s1,
            "cross": cross,
            "prior": prior,
            "iso": iso,
            "base": base,
            "top16_smis": [smis[j] for j in ord_b[:16].tolist() if smis[j]],
        }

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

    dummy_mem = InMemoryMolecules.from_smiles(["CCO"], workers=1)
    bag_engine = ServeEngine(bag_model, dummy_mem, spectra, device, eval_units=min(256, max(n_q, 1)), eval_rows=144)
    u_bag = bag_engine.encode_units(scans, mass_bag)
    bit_q_all = F.normalize(u_bag.get("bit_query", u_bag.get("bits")), dim=-1).float()
    bit_scale_val = float(bag_model.bit_scale().float().item())
    formula_w_val = float(bag_model.formula_w().float().item()) if bag_model.cfg.formula else 0.0
    formula_mod = bag_model.formula if bag_model.cfg.formula else None
    print(f"[c3-guided] BagModel ({args.bag_ckpt.parent.name}) encoded {n_q} f0 bags in {time.time() - t0:.1f}s", flush=True)

    coco_idx = c3_guided.Coco9216Index(workers=args.workers)
    vocab = {} if args.no_exchange else c3_guided.load_or_build_rgroup_vocab(held_fold=0, workers=args.workers)
    bank = {} if args.no_exchange else c3_guided.load_or_build_partner_bank(held_fold=0, workers=args.workers)

    edit_by_name = {e.name: e for e in analog_edits.ALL_EDITS}
    pubchem_by_mid: dict[str, list[tuple[str, str, analog_edits.Edit]]] = {}
    if args.pubchem_parents is not None and args.pubchem_parents.is_file():
        pc_df = pl.read_parquet(args.pubchem_parents)
        for r in pc_df.iter_rows(named=True):
            e_obj = edit_by_name.get(str(r["edit_name"]))
            if e_obj is not None and r["smiles"]:
                pubchem_by_mid.setdefault(str(r["molecule_id"]), []).append(
                    (str(r["smiles"]), str(r["ik14"]), e_obj)
                )
        print(f"[c3-guided] loaded PubChem parents for {len(pubchem_by_mid)} bags from {args.pubchem_parents}", flush=True)

    pubchem2_by_mid: dict[str, list[tuple[str, str, str, str]]] = {}
    if args.pubchem_parents2 is not None and args.pubchem_parents2.is_file():
        pc2_df = pl.read_parquet(args.pubchem_parents2)
        for r in pc2_df.iter_rows(named=True):
            if r["smiles"]:
                pubchem2_by_mid.setdefault(str(r["molecule_id"]), []).append(
                    (str(r["smiles"]), str(r["ik14"]), str(r["edit1"]), str(r["edit2"]))
                )
        print(f"[c3-guided] loaded PubChem 2-edit parents for {len(pubchem2_by_mid)} bags from {args.pubchem_parents2}", flush=True)

    pc_scafs_by_mid: dict[str, list[str]] = {}
    if args.pubchem_scaffolds is not None and args.pubchem_scaffolds.is_file():
        sc_df = pl.read_parquet(args.pubchem_scaffolds)
        for r in sc_df.iter_rows(named=True):
            if r["smiles"]:
                pc_scafs_by_mid.setdefault(str(r["molecule_id"]), []).append(str(r["smiles"]))
        print(f"[c3-guided] loaded PubChem scaffolds for {len(pc_scafs_by_mid)} bags", flush=True)

    pc_cores_by_mid: dict[str, list[tuple[str, str, str, float]]] = {}
    if args.pubchem_cores is not None and args.pubchem_cores.is_file():
        cr_df = pl.read_parquet(args.pubchem_cores)
        for r in cr_df.iter_rows(named=True):
            if r["smiles"] and str(r["ik14"]) not in global_excl:
                pc_cores_by_mid.setdefault(str(r["molecule_id"]), []).append(
                    (str(r["smiles"]), str(r["partner_role"]), str(r["partner_formula"]), 0.0)
                )
        print(f"[c3-guided] loaded PubChem cores for {len(pc_cores_by_mid)} bags", flush=True)

    pms3_cores_by_mid: dict[str, list[tuple[str, str, str, float]]] = {}
    if bank:
        pms3_specs = (
            c3_pseudo_ms3.clean_partner_specs(bank)
            + c3_pseudo_ms3.composite_partner_specs(bank)
            + c3_pseudo_ms3.edit_conjugate_specs()
        )
        pms3_det = {
            m: c3_pseudo_ms3.detect_neutral_losses(q_scans.get(m, []), pms3_specs, min_inten=0.015, top_k=12)
            for m in f0_mids
        }
        pms3_raw = c3_pseudo_ms3.search_pseudo_ms3_cores(q_scans, pms3_det, {m: global_excl for m in f0_mids}, use_extlib=True)
        for m, lst in pms3_raw.items():
            if lst:
                pms3_cores_by_mid[m] = [(smi_c, pr, pf, sim_c) for _rk, smi_c, pr, pf, sim_c in lst]
        print(f"[c3-guided] Pseudo-MS3 spectral cores matched {len(pms3_cores_by_mid)} bags", flush=True)

    pc_forms_by_mid: dict[str, list[str]] = {}
    if args.pubchem_formulas is not None and args.pubchem_formulas.is_file():
        fm_df = pl.read_parquet(args.pubchem_formulas)
        for r in fm_df.iter_rows(named=True):
            if r["formula"]:
                pc_forms_by_mid.setdefault(str(r["molecule_id"]), []).append(str(r["formula"]))
        print(f"[c3-guided] loaded PubChem formulas for {len(pc_forms_by_mid)} bags", flush=True)

    nb_by_arm: dict[str, dict[str, list[dict]]] = {}
    lib_by_arm: dict[str, dict[str, list[dict]]] = {}
    for arm in ("class", "all"):
        nb_by_arm[arm] = _group_nb(
            pl.read_parquet(args.analog_dir / f"analog_neighbors_{arm}.parquet").filter(pl.col("molecule_id").is_in(f0_mids)),
            max_k=32,
        )
        df_l = pl.read_parquet(C1_GATE_DIR / f"lib_features_{arm}.parquet").filter(pl.col("molecule_id").is_in(f0_mids)).sort(["molecule_id", "rank"])
        dl: dict[str, list[dict]] = {}
        for r in df_l.iter_rows(named=True):
            dl.setdefault(r["molecule_id"], []).append(r)
        lib_by_arm[arm] = dl

    guided_smis_all = sorted({s for rec in raw_by_mol.values() for s in rec["top16_smis"]} | {ref_smi[r["ref_key"]] for arm in ("class", "all") for lst in nb_by_arm[arm].values() for r in lst if r["ref_key"] in ref_smi})
    gs2i = {s: i for i, s in enumerate(guided_smis_all)}
    guided_m2_all = analog_bridge.compute_m2_packed(guided_smis_all, workers=args.workers)

    gen_by_arm: dict[str, dict[str, list[tuple[str, str, str, str, str, str, float]]]] = {}
    nb_sig_cls: dict[str, tuple[tuple[str, float], ...]] = {}
    for arm in ("class", "all"):
        tasks = []
        reused: dict[str, list[tuple[str, str, str, str, str, str, float]]] = {}
        for mid in f0_mids:
            rlist = nb_by_arm[arm].get(mid, [])
            sig = tuple((str(r["ref_key"]), round(float(r["sim_joint"]), 5)) for r in rlist)
            if arm == "class":
                nb_sig_cls[mid] = sig
            elif sig == nb_sig_cls.get(mid) and mid in gen_by_arm["class"]:
                reused[mid] = gen_by_arm["class"][mid]
                continue
            qm = float(qmass_by_mid[mid]) if qmass_by_mid[mid] is not None else float("nan")
            qi = mid_to_qi.get(mid)
            rec = raw_by_mol.get(mid)
            g_smis = rec["top16_smis"] if rec is not None else []
            g_m2 = guided_m2_all[np.array([gs2i[s] for s in g_smis if s in gs2i], dtype=np.int64)] if g_smis else None

            a_valid = [r for r in rlist if float(r["sim_joint"]) >= 0.12 and r["ref_key"] in ref_smi and ref_smi[r["ref_key"]] in gs2i]
            a_m2 = guided_m2_all[np.array([gs2i[ref_smi[r["ref_key"]]] for r in a_valid], dtype=np.int64)] if a_valid else None
            a_sim = np.array([float(r["sim_joint"]) for r in a_valid], dtype=np.float32) if a_valid else None

            pc_seeds: list[tuple[str, str, analog_edits.Edit]] = []
            pc_seeds2: list[tuple[str, str, str, str]] = []
            pc_scafs = pc_scafs_by_mid.get(mid, [])
            pc_cores = pc_cores_by_mid.get(mid, [])
            coco_seeds = []
            scaf_seeds: list[tuple[str, str, float]] = []
            top_formulas: list[str] = []
            top_fvecs: list[np.ndarray] = []
            if qi is not None and np.isfinite(qm):
                if mid in pubchem_by_mid:
                    pc_seeds = [(ps, pk, pe) for ps, pk, pe in pubchem_by_mid[mid] if pk not in global_excl]
                if mid in pubchem2_by_mid:
                    pc_seeds2 = [(ps, pk, e1, e2) for ps, pk, e1, e2 in pubchem2_by_mid[mid] if pk not in global_excl]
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
                    exclude_ik14s=global_excl,
                    top_k=args.coco_top_k,
                    device=device,
                )
                coco_seeds = [(s, k, e) for s, k, e, _, _, _ in c_raw]
                s_raw = coco_idx.select_scaffold_parents(
                    qm,
                    bit_q_all[qi],
                    bit_scale_val,
                    guided_m2=g_m2,
                    analog_m2=a_m2,
                    analog_sim=a_sim,
                    exclude_ik14s=global_excl,
                    top_k=16,
                    device=device,
                )
                scaf_seeds = [(s, k, m_s) for s, k, m_s, _ in s_raw]

                if mid in pc_forms_by_mid:
                    for fs in pc_forms_by_mid[mid][:6]:
                        try:
                            fv = np.asarray(formula_vector(parse_formula(fs)), dtype=np.int16)
                            top_formulas.append(fs)
                            top_fvecs.append(fv)
                        except Exception:
                            pass
                if not top_formulas and formula_mod is not None:
                    f_set: dict[tuple[int, ...], np.ndarray] = {}
                    for smi_c, _, edit_c in coco_seeds[:32]:
                        try:
                            mol_c = Chem.MolFromSmiles(smi_c)
                            if mol_c is not None:
                                fv = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(mol_c)))
                                dv = formula_vector(analog_edits.edit_delta_counts(edit_c))
                                cf = fv + dv
                                if cf.min() >= 0:
                                    f_set[tuple(cf.tolist())] = cf.astype(np.int16)
                        except Exception:
                            pass
                    for s_g in g_smis[:12]:
                        try:
                            mol_g = Chem.MolFromSmiles(s_g)
                            if mol_g is not None:
                                fv = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(mol_g)))
                                f_set[tuple(fv.tolist())] = fv.astype(np.int16)
                        except Exception:
                            pass
                    if f_set:
                        f_arr = np.vstack(list(f_set.values()))
                        with torch.no_grad():
                            f_ll = formula_mod.loglik(u_bag["formula"][qi][None, None], torch.from_numpy(f_arr).to(device)[None]).squeeze(0).float().cpu().numpy()
                        ord_f = np.argsort(-f_ll)[:4]
                        top_formulas = [c3_guided.formula_vec_to_hill(f_arr[j]) for j in ord_f.tolist()]
                        top_fvecs = [f_arr[j] for j in ord_f.tolist()]

            spec_seeds = [(str(r["ref_key"]), ref_smi[r["ref_key"]], float(r["ref_nm"]), float(r["sim_joint"])) for r in a_valid]
            tasks.append(
                (
                    mid,
                    qm,
                    pc_seeds,
                    pc_seeds2,
                    pc_scafs,
                    pc_cores,
                    pms3_cores_by_mid.get(mid, []),
                    coco_seeds,
                    scaf_seeds,
                    spec_seeds,
                    g_smis,
                    top_formulas,
                    top_fvecs,
                    not args.no_exchange,
                )
            )

        ctx = mp.get_context("spawn")
        if tasks:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_init_worker, initargs=(vocab, bank)) as ex:
                expanded = dict(ex.map(_expand_query_worker, tasks))
        else:
            expanded = {}
        reused.update(expanded)
        gen_by_arm[arm] = reused
        print(f"[c3-guided] expanded arm={arm} ({len(tasks)} computed, {len(reused) - len(tasks)} reused) in {time.time() - t0:.1f}s", flush=True)

    c3_reach = {}
    for sname, flt in (
        ("c3_np_f0_all", (pl.col("class") == 3) & (pl.col("kind") == "np")),
        ("c3_np_f0_mass_ok", (pl.col("class") == 3) & (pl.col("kind") == "np") & pl.col("mass_ok")),
        ("c3_other_tims_f0", (pl.col("class") == 3) & (pl.col("kind") != "np") & pl.col("tims")),
    ):
        ms_s = ann_f0.filter(flt)["molecule_id"].to_list()
        route_cnt: Counter[str] = Counter()
        reached = 0
        reached_nd = 0
        cands_n = []
        for m in ms_s:
            lst = gen_by_arm["all"].get(m, [])
            cands_n.append(len(lst))
            hit = next((x for x in lst if x[0] == truth_by_mid[m]), None)
            if hit is not None:
                reached += 1
                is_d = c3_guided.is_derivative_seed_leak(hit[3], ref_smi.get(truth_by_mid[m], ""), hit[5])
                if not is_d:
                    reached_nd += 1
                    route_cnt[hit[4].split(":", 1)[0]] += 1
        c3_reach[sname] = {
            "reached": f"{reached}/{len(ms_s)} ({reached / max(len(ms_s), 1):.4f})",
            "reached_noderiv": f"{reached_nd}/{len(ms_s)} ({reached_nd / max(len(ms_s), 1):.4f})",
            "med_cands": float(np.median(cands_n)) if cands_n else 0.0,
            "routes": dict(route_cnt.most_common()),
        }
    print(f"[c3-guided] raw reach (all arm): {json.dumps(c3_reach, indent=2)}", flush=True)

    all_smis: set[str] = set(raw["smiles"].drop_nulls().to_list())
    for arm in ("class", "all"):
        for rlist in nb_by_arm[arm].values():
            for r in rlist:
                if r["ref_key"] in ref_smi:
                    all_smis.add(ref_smi[r["ref_key"]])
        for lst in gen_by_arm[arm].values():
            for _, smi, _, _, _, _, _ in lst:
                all_smis.add(smi)
    uniq_s = sorted(all_smis)
    s2i = {s: i for i, s in enumerate(uniq_s)}
    packed, forms, _ = analog_score.compute_multi_fp(uniq_s, workers=args.workers)
    print(f"[c3-guided] multi-FP featurized {len(uniq_s):,} SMILES in {time.time() - t0:.1f}s", flush=True)

    pre_gen_smis: dict[str, dict[str, str]] = {m: {} for m in f0_mids}
    cand_pool: dict[tuple[str, str], dict] = {}
    for arm in ("class", "all"):
        for mid in f0_mids:
            rlist = nb_by_arm[arm].get(mid, [])
            rec = raw_by_mol.get(mid)
            db_set = rec["key_set"] if rec is not None else set()
            qm_v = float(qmass_by_mid[mid]) if qmass_by_mid[mid] is not None else float("nan")
            a4_an = (
                _score_analog_set(rec["keys"], np.array([s2i.get(s, -1) for s in rec["smiles"]], dtype=np.int64), rlist, ref_smi, s2i, packed, forms, device, q_nm=qm_v)
                if rec is not None
                else np.zeros(0, dtype=np.float32)
            )
            g_raw = [x for x in gen_by_arm[arm].get(mid, []) if x[0] not in db_set]
            gk = [x[0] for x in g_raw]
            gs = [x[1] for x in g_raw]
            ga = (
                _score_analog_set(gk, np.array([s2i[s] for s in gs], dtype=np.int64), rlist, ref_smi, s2i, packed, forms, device, q_nm=qm_v)
                if g_raw
                else np.zeros(0, dtype=np.float32)
            )
            gp = np.array([x[6] for x in g_raw], dtype=np.float32) if g_raw else np.zeros(0, dtype=np.float32)
            cand_pool[(arm, mid)] = {"a4_an": a4_an, "gk": gk, "gs": gs, "ga": ga, "gp": gp, "routes": [x[4] for x in g_raw]}
            for k, s in zip(gk, gs, strict=True):
                pre_gen_smis[mid][k] = s

    s1_mids = [m for m in f0_mids if pre_gen_smis[m] and m in mid_to_qi]
    s1_qis = np.array([mid_to_qi[m] for m in s1_mids], dtype=np.int64)
    s1_k_lists = [list(pre_gen_smis[m].keys()) for m in s1_mids]
    s1_s_lists = [[pre_gen_smis[m][k] for k in ks] for m, ks in zip(s1_mids, s1_k_lists, strict=True)]
    u_sub = {k: v[s1_qis] for k, v in u_bag.items() if torch.is_tensor(v) and v.shape[0] == n_q}
    t_s1 = time.time()
    bag_s1_pre, _ = score_smiles_candidates(
        bag_model, spectra, scans[s1_qis], mass_bag[s1_qis], s1_s_lists, device, workers=args.workers, score_cross=False, u_precomputed=u_sub
    )
    print(f"[c3-guided] BagModel Stage-1 prescored {sum(len(x) for x in s1_s_lists):,} C3 cands in {time.time() - t_s1:.1f}s", flush=True)
    s1_pre_map = {m: {k: float(v) for k, v in zip(ks, sc.tolist(), strict=True)} for m, ks, sc in zip(s1_mids, s1_k_lists, bag_s1_pre, strict=True)}

    top_gen_by_mid: dict[str, dict[str, str]] = {m: {} for m in f0_mids}
    kept_pool: dict[tuple[str, str], dict] = {}
    for arm in ("class", "all"):
        for mid in f0_mids:
            cp = cand_pool[(arm, mid)]
            gk, gs, ga, gp = cp["gk"], cp["gs"], cp["ga"], cp["gp"]
            s1m = s1_pre_map.get(mid, {})
            if gk:
                s1_arr = np.array([s1m.get(k, -1e9) for k in gk], dtype=np.float64)
                pre_sc = s1_arr + 20.0 * ga.astype(np.float64) + 12.0 * gp.astype(np.float64)
                pms_rank = 30.0 * gp.astype(np.float64) + 0.35 * s1_arr
                ord_g = c3_site_score.select_stratified_topk(
                    pre_sc,
                    cp["routes"],
                    max_gen=args.max_gen_per_bag,
                    min_per_group=args.min_per_group,
                    group_scores={"pms3": pms_rank},
                )
                k_sel: list[str] = []
                s_sel: list[str] = []
                a_sel_list: list[float] = []
                p_sel_list: list[float] = []
                seen_ck: set[str] = set()
                for j in ord_g.tolist():
                    smi_j = gs[j]
                    ck = _canon_ik14(smi_j) or gk[j]
                    if ck in seen_ck:
                        continue
                    seen_ck.add(ck)
                    k_sel.append(ck)
                    s_sel.append(smi_j)
                    a_sel_list.append(float(ga[j]))
                    p_sel_list.append(float(gp[j]))
                    top_gen_by_mid[mid][ck] = smi_j
                a_sel = np.asarray(a_sel_list, dtype=np.float32)
                p_sel = np.asarray(p_sel_list, dtype=np.float32)
                rec_m = raw_by_mol.get(mid)
                q_np_est = c3_prior.estimate_query_np(rec_m["top16_smis"] if rec_m is not None else [])
                pr_sel, _, _ = c3_prior.score_chemical_prior(s_sel, query_np_est=q_np_est)
            else:
                k_sel, s_sel, a_sel, p_sel, pr_sel = [], [], np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
            kept_pool[(arm, mid)] = {"a4_an": cp["a4_an"], "gen_ks": k_sel, "gen_smis": s_sel, "gen_an": a_sel, "gen_pms": p_sel, "gen_pr": pr_sel}

    score_mids = [m for m in f0_mids if top_gen_by_mid[m] and m in mid_to_qi]
    sc_qis = np.array([mid_to_qi[m] for m in score_mids], dtype=np.int64)
    sc_k_lists = [list(top_gen_by_mid[m].keys()) for m in score_mids]
    sc_s_lists = [[top_gen_by_mid[m][k] for k in ks] for m, ks in zip(score_mids, sc_k_lists, strict=True)]
    u_sc = {k: v[sc_qis] for k, v in u_bag.items() if torch.is_tensor(v) and v.shape[0] == n_q}
    t_x = time.time()
    bag_s1_top, bag_x_top = score_smiles_candidates(
        bag_model, spectra, scans[sc_qis], mass_bag[sc_qis], sc_s_lists, device, workers=args.workers, score_cross=True, u_precomputed=u_sc
    )
    print(f"[c3-guided] BagModel Stage-1+CrossHead scored {sum(len(x) for x in sc_s_lists):,} top C3 cands in {time.time() - t_x:.1f}s", flush=True)
    bag_s1_map = {m: {k: float(v) for k, v in zip(ks, sc.tolist(), strict=True)} for m, ks, sc in zip(score_mids, sc_k_lists, bag_s1_top, strict=True)}
    bag_x_map = {m: {k: float(v) for k, v in zip(ks, sc.tolist(), strict=True)} for m, ks, sc in zip(score_mids, sc_k_lists, bag_x_top, strict=True)}

    if args.rescore_cat:
        cat_mids = [m for m in f0_mids if m in raw_by_mol and m in mid_to_qi and len(raw_by_mol[m]["smiles"]) > 0]
        cat_qis = np.array([mid_to_qi[m] for m in cat_mids], dtype=np.int64)
        cat_s_lists = [raw_by_mol[m]["smiles"] for m in cat_mids]
        u_cat = {k: v[cat_qis] for k, v in u_bag.items() if torch.is_tensor(v) and v.shape[0] == n_q}
        t_c = time.time()
        c_s1, c_x = score_smiles_candidates(
            bag_model, spectra, scans[cat_qis], mass_bag[cat_qis], cat_s_lists, device, workers=args.workers, score_cross=True, u_precomputed=u_cat
        )
        for m, s1_a, x_a in zip(cat_mids, c_s1, c_x, strict=True):
            rec = raw_by_mol[m]
            rec["s1"] = s1_a.astype(np.float64)
            rec["cross"] = x_a.astype(np.float64)
            rec["base"] = rec["s1"] + rec["cross"] + 0.75 * rec["prior"] + 4.0 * rec["iso"]
        print(f"[c3-guided] rescored {sum(len(x) for x in cat_s_lists):,} catalogue cands with {args.bag_ckpt.parent.name} in {time.time() - t_c:.1f}s", flush=True)

    del bag_engine, bag_model, u_bag
    coco_idx.release_gpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    iso_model = load_isophys_checkpoint(args.iso_ckpt, device, use_ema=True)
    resolver = SmilesRecordResolver(heavy_3cut=True, workers=args.iso_workers, use_cache=False)
    print(f"[c3-guided] loaded IsoPhys from {args.iso_ckpt}", flush=True)
    t_iso = time.time()
    iso_res = score_raw_bags_candidates(
        iso_model, [q_scans.get(m, []) for m in score_mids], sc_s_lists, device, resolver=resolver, use_bilateral=True
    )
    print(f"[c3-guided] IsoPhys scored {sum(len(x) for x in sc_s_lists):,} top C3 cands in {time.time() - t_iso:.1f}s", flush=True)
    iso_map = {m: {k: float(v) for k, v in zip(ks, res["score"].tolist(), strict=True)} for m, ks, res in zip(score_mids, sc_k_lists, iso_res, strict=True)}

    if args.rescore_cat and args.iso_ckpt.resolve() != ISO_CKPT.resolve():
        cat_mids_i = [m for m in f0_mids if m in raw_by_mol and len(raw_by_mol[m]["smiles"]) > 0]
        cat_s_i = [raw_by_mol[m]["smiles"] for m in cat_mids_i]
        t_ci = time.time()
        cat_iso_res = score_raw_bags_candidates(
            iso_model, [q_scans.get(m, []) for m in cat_mids_i], cat_s_i, device, resolver=resolver, use_bilateral=True
        )
        for m, res in zip(cat_mids_i, cat_iso_res, strict=True):
            rec = raw_by_mol[m]
            rec["iso"] = res["score"].astype(np.float64)
            rec["base"] = rec["s1"] + rec["cross"] + 0.75 * rec["prior"] + 4.0 * rec["iso"]
        print(f"[c3-guided] IsoPhys rescored {sum(len(x) for x in cat_s_i):,} catalogue cands with {args.iso_ckpt.parent.name} in {time.time() - t_ci:.1f}s", flush=True)

    standalone = {}
    for sname, flt in (
        ("c3_np_f0_all", (pl.col("class") == 3) & (pl.col("kind") == "np")),
        ("c3_np_f0_mass_ok", (pl.col("class") == 3) & (pl.col("kind") == "np") & pl.col("mass_ok")),
        ("c3_other_tims_f0", (pl.col("class") == 3) & (pl.col("kind") != "np") & pl.col("tims")),
    ):
        ms_s = ann_f0.filter(flt)["molecule_id"].to_list()
        standalone[sname] = {}
        for mname, ws1, wx, w_iso, w_an, w_pm, w_pr in (
            ("bag_bal_an24_pms14", 1.0, 0.3, 2.0, 24.0, 14.0, 0.0),
            ("phys_lead", 0.25, 0.05, 4.0, 12.0, 14.0, 0.0),
            ("phys_lead_pr15", 0.25, 0.05, 4.0, 12.0, 14.0, 1.5),
            ("phys_mid_pr15", 0.40, 0.10, 4.0, 16.0, 14.0, 1.5),
            ("phys_pms24_pr20", 0.15, 0.0, 4.0, 20.0, 24.0, 2.0),
        ):
            rrs, t1, t5, r_kept = [], 0, 0, 0
            for m in ms_s:
                kp = kept_pool[("all", m)]
                gks = kp["gen_ks"]
                if truth_by_mid[m] in gks:
                    r_kept += 1
                if not gks:
                    rrs.append(0.0)
                    continue
                s1m = bag_s1_map.get(m, {})
                xm = bag_x_map.get(m, {})
                im = iso_map.get(m, {})
                sc_v = np.array(
                    [
                        ws1 * s1m.get(k, -1e9)
                        + wx * xm.get(k, 0.0)
                        + w_iso * im.get(k, -1e9)
                        + w_an * float(an_v)
                        + w_pm * float(pm_v)
                        + w_pr * float(pr_v)
                        for k, an_v, pm_v, pr_v in zip(gks, kp["gen_an"], kp["gen_pms"], kp["gen_pr"], strict=True)
                    ],
                    dtype=np.float64,
                )
                ord_v = np.argsort(-sc_v)[:25]
                ranked = [gks[j] for j in ord_v.tolist()]
                rr = next((1.0 / (j + 1) for j, k in enumerate(ranked) if k == truth_by_mid[m]), 0.0)
                rrs.append(rr)
                t1 += int(rr >= 1.0)
                t5 += int(rr >= 0.2)
            standalone[sname][mname] = {
                "kept_reach": f"{r_kept}/{len(ms_s)} ({r_kept / max(len(ms_s), 1):.4f})",
                "rr25": round(float(np.mean(rrs)), 4),
                "top1": round(t1 / max(len(ms_s), 1), 4),
                "top5": round(t5 / max(len(ms_s), 1), 4),
            }
    print(f"[c3-guided] standalone C3: {json.dumps(standalone, indent=2)}", flush=True)

    gate_raw = c1_gate.C1Gate.load(C1_GATE_DIR / "c1_gate_f0.json")
    configs: list[tuple[str, float, float | c3_gate.C3GateParams, float]] = [
        ("cat_only", 24.0, 999.0, 0.18),
        ("unified_pen0", 24.0, 0.0, 0.18),
        ("unified_pen2", 24.0, 2.0, 0.18),
        ("unified_pen4", 24.0, 4.0, 0.18),
        ("unified_pen6", 24.0, 6.0, 0.18),
        ("gate_bal", 24.0, c3_gate.C3GateParams(base_pen=1.5, w_c1_prob=14.0, w_cat_iso=1.5, w_cat_prior=0.75, iso_floor_margin=0.6, iso_floor_pen=6.0), 0.18),
        ("gate_cons", 24.0, c3_gate.C3GateParams(base_pen=2.5, w_c1_prob=16.0, w_cat_iso=2.0, w_cat_prior=0.90, iso_floor_margin=0.4, iso_floor_pen=8.0), 0.18),
    ]
    summary = {"tag": args.tag, "analog_dir": str(args.analog_dir), "raw_reach": c3_reach, "standalone": standalone, "joint": {}}
    for cname, w_an, c3_cfg, ntemp in configs:
        gate = replace(gate_raw, neural_temp=ntemp)
        summary["joint"][cname] = {}
        for arm in ("class", "all"):
            ms_o, rks_o, ks_o = [], [], []
            by_m: dict[str, list[str]] = {}
            for mid in f0_mids:
                rec = raw_by_mol.get(mid)
                kp = kept_pool[(arm, mid)]
                lib_hits = lib_by_arm[arm].get(mid)
                all_ks: list[str] = []
                all_sc: list[float] = []
                cat_top1_iso = 0.0
                cat_top1_prior = 0.0
                if rec is not None and len(rec["keys"]):
                    a4_sc = rec["base"] + w_an * kp["a4_an"].astype(np.float64)
                    all_ks.extend(rec["keys"])
                    all_sc.extend(a4_sc.tolist())
                    best_cat_i = int(np.argmax(a4_sc))
                    cat_top1_iso = float(rec["iso"][best_cat_i])
                    cat_top1_prior = float(rec["prior"][best_cat_i])
                if kp["gen_ks"] and (isinstance(c3_cfg, c3_gate.C3GateParams) or c3_cfg < 500.0):
                    s1m = bag_s1_map.get(mid, {})
                    xm = bag_x_map.get(mid, {})
                    im = iso_map.get(mid, {})
                    v_ks, v_s1, v_x, v_i, v_a = [], [], [], [], []
                    for k, an_v in zip(kp["gen_ks"], kp["gen_an"].tolist(), strict=True):
                        s1v = s1m.get(k, -1e9)
                        iv = im.get(k, -1e9)
                        if s1v > -1e6 and iv > -1e6:
                            v_ks.append(k)
                            v_s1.append(s1v)
                            v_x.append(xm.get(k, 0.0))
                            v_i.append(iv)
                            v_a.append(an_v)
                    if v_ks:
                        if isinstance(c3_cfg, c3_gate.C3GateParams):
                            c1_p = float(gate.predict_prob(lib_hits[0])) if lib_hits else 0.0
                            g_sc = c3_gate.c3_candidate_scores(
                                np.asarray(v_s1),
                                np.asarray(v_x),
                                np.asarray(v_i),
                                np.asarray(v_a),
                                w_iso=4.0,
                                w_an=w_an,
                                c1_prob=c1_p,
                                cat_top1_iso=cat_top1_iso,
                                cat_top1_prior=cat_top1_prior,
                                params=c3_cfg,
                            )
                        else:
                            g_sc = (
                                np.asarray(v_s1)
                                + np.asarray(v_x)
                                + 4.0 * np.asarray(v_i)
                                + w_an * np.asarray(v_a)
                                - float(c3_cfg)
                            )
                        all_ks.extend(v_ks)
                        all_sc.extend(g_sc.tolist())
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
                args.out_dir / f"c3g_{args.tag}_{cname}__{arm}.parquet"
            )
            rrs = {}
            for lbl, flt in (
                ("all_f0", pl.lit(True)),
                ("c1_np", (pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("population").is_null()),
                ("c2_oth_lo", (pl.col("class") == 2) & (pl.col("kind") != "np") & (pl.col("cat_stratum") == "pc_lowlit") & pl.col("tims")),
                ("c3_np_mok", (pl.col("class") == 3) & (pl.col("kind") == "np") & pl.col("mass_ok")),
                ("c3_oth_tims", (pl.col("class") == 3) & (pl.col("kind") != "np") & pl.col("tims")),
            ):
                ms_s = ann_f0.filter(flt)["molecule_id"].to_list()
                vals = [next((1.0 / (j + 1) for j, k in enumerate(by_m.get(m, [])[:25]) if k == truth_by_mid[m]), 0.0) for m in ms_s]
                rrs[lbl] = round(float(np.mean(vals)), 4) if vals else 0.0
            summary["joint"][cname][arm] = rrs
        print(f"[c3-guided:{cname}] cls={summary['joint'][cname]['class']}", flush=True)

    (args.out_dir / f"c3g_{args.tag}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    score_rows: list[dict] = []
    for arm in ("class", "all"):
        for mid in f0_mids:
            rec = raw_by_mol.get(mid)
            kp = kept_pool[(arm, mid)]
            lib_hits = lib_by_arm[arm].get(mid)
            c1_p = float(gate_raw.predict_prob(lib_hits[0])) if lib_hits else 0.0
            if rec is not None and len(rec["keys"]):
                for k, s1v, xv, pv, iv, anv in zip(
                    rec["keys"], rec["s1"].tolist(), rec["cross"].tolist(), rec["prior"].tolist(), rec["iso"].tolist(), kp["a4_an"].tolist(), strict=True
                ):
                    score_rows.append({"arm": arm, "molecule_id": mid, "key": k, "is_gen": False, "s1": s1v, "cross": xv, "prior": pv, "iso": iv, "an": anv, "pms3": 0.0, "chem_prior": 0.0, "c1_prob": c1_p})
            s1m = bag_s1_map.get(mid, {})
            xm = bag_x_map.get(mid, {})
            im = iso_map.get(mid, {})
            for k, anv, pmv, prv in zip(kp["gen_ks"], kp["gen_an"].tolist(), kp["gen_pms"].tolist(), kp["gen_pr"].tolist(), strict=True):
                s1v = s1m.get(k, -1e9)
                iv = im.get(k, -1e9)
                if s1v > -1e6 and iv > -1e6:
                    score_rows.append({"arm": arm, "molecule_id": mid, "key": k, "is_gen": True, "s1": s1v, "cross": xm.get(k, 0.0), "prior": 0.0, "iso": iv, "an": float(anv), "pms3": float(pmv), "chem_prior": float(prv), "c1_prob": c1_p})
    if score_rows:
        pl.DataFrame(score_rows).write_parquet(args.out_dir / f"c3g_{args.tag}_scores.parquet")
    print(f"done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
