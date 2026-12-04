"""Gate 1 (Within-Molecule Localization: Real vs Shuffled) & Gate 2 (28 One-Edit z_np + W1 C3/np Rescue).

Clean CPU/GPU split (per AGENTS.md — zero CPU FindMCS / switch-enumeration grind on a GPU lease!):
  - `--stage prep` (runs under `cpujob --mem 4G --threads 4`):
      1. 4-worker parallel RDKit `FindMCS` to build held-out `W1` (NP + pub) near-miss pairs
         (`0.15 < frac_wrong < 0.85`) saved to `prep/w1_pairs.parquet` + `prep/w1_y_atom.npy`.
      2. 4-worker parallel `FindMCS` on `z_np` DB+V5 seed pairs saved to `prep/znp_mcs.parquet` + `prep/znp_y_atom.npy`.
      3. Numba `wl_hash`-accelerated 1-edit witness detection on `W1 C3/np` (`n=97`) saved to `prep/w1_c3np_1edit.json`.
      4. Pre-packs all `z_np` and `W1 C3/np` seed SMILES via `mol_cache()` into `prep/packed_*`.
  - `--stage gpu` (runs under `mlq` + `gpuscope --mem 7G --vram 6`):
      Pure GPU inference + fast 2-switch proposal + GPU rescore for Gate 1a (`W1`), Gate 1b (`z_np`),
      Gate 2a (EXACT 28 one-edit `z_np` H2H vs `error-map-v1` `0/28` + uniform control), and
      Gate 2b (`W1 C3/np` 1-edit subset).

Strict compliance: ZERO NIST, ZERO `pc_sids`, NEVER touches sealed `H2`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi import usage
from casmi.absent.error_map_edit import (
    DEFAULT_SPECTRA_STORE,
    EditProposal,
    _fast_ik14,
    _pack_smiles_to_store,
    load_znp_panel,
    propose_edits_for_query,
)
from casmi.chem import metric_key
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.generate.switch import Graph, apply_switch, from_smiles, switches, to_smiles, units, wl_hash
from casmi.plddt.mcs_data import assign_mass_matched_shuffles, compute_mcs_atom_mask, mol_from_packed
from casmi.plddt.model import extract_frozen_specuni_features
from casmi.plddt.search import (
    load_plddt_head,
    propose_edits_plddt_refined_for_query,
    score_smiles_bags_plddt,
)
from casmi.plddt.train import (
    DEFAULT_SPECUNI_CKPT,
    load_frozen_specuni,
    top_k_wrong_hit_rate,
    within_molecule_auroc,
)
from casmi.spectra import SpectrumStore
from casmi.specuni.data import ROOT, FastBagPacker
from casmi.specuni.eval import mrr25_per_query, paired_family_bootstrap
from casmi.specuni.train import _build_adduct_map, _enable_cuda_fast_math, _move_to_dev
from casmi.specworld.data import check_unsealed

RDLogger.DisableLog("rdApp.*")

_W1_STORE: PackedStore | None = None


def _init_w1_worker(packed_dir_str: str) -> None:
    global _W1_STORE
    RDLogger.DisableLog("rdApp.*")
    _W1_STORE = PackedStore(Path(packed_dir_str))


def _w1_mcs_chunk(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    assert _W1_STORE is not None
    store = _W1_STORE
    out: list[dict[str, Any]] = []
    for t in tasks:
        mt = mol_from_packed(store, int(t["owner_row"]))
        mc = mol_from_packed(store, int(t["cand_row"]))
        if mt is None or mc is None:
            continue
        na = mc.GetNumAtoms()
        if na < 6 or na > 80:
            continue
        mcs_out = compute_mcs_atom_mask(mc, mt, timeout=1)
        if mcs_out is None:
            continue
        y_atom, fw, _ = mcs_out
        if not (0.15 < fw < 0.85):
            continue
        padded = np.zeros(80, dtype=np.float16)
        padded[:na] = y_atom.astype(np.float16)
        out.append({**t, "n_atoms": int(na), "frac_wrong": float(fw), "y_atom": padded})
    return out


def _znp_mcs_chunk(tasks: list[tuple[int, str, str]]) -> list[dict[str, Any]]:
    RDLogger.DisableLog("rdApp.*")
    out: list[dict[str, Any]] = []
    for qid, cand_smi, truth_smi in tasks:
        mc = Chem.MolFromSmiles(cand_smi)
        mt = Chem.MolFromSmiles(truth_smi)
        if mc is None or mt is None:
            continue
        na = mc.GetNumAtoms()
        if na < 6 or na > 80:
            continue
        mcs_out = compute_mcs_atom_mask(mc, mt, timeout=1)
        if mcs_out is None:
            continue
        y_atom, fw, _ = mcs_out
        if not (0.15 < fw < 0.85):
            continue
        padded = np.zeros(80, dtype=np.float16)
        padded[:na] = y_atom.astype(np.float16)
        out.append(
            {
                "qid": int(qid),
                "smiles": cand_smi,
                "n_atoms": int(na),
                "frac_wrong": float(fw),
                "y_atom": padded,
            }
        )
    return out


def _check_1edit_witness_fast(
    seeds_smiles: list[str],
    truth_smiles: str,
    truth_key: str,
    truth_ik14: str,
    target_formula: str,
) -> bool:
    """Fast Numba `wl_hash`-prefiltered exact check: is any seed 1 formula-neutral 2-switch from `truth_smiles`?"""
    tg = from_smiles(truth_smiles)
    truth_wl = int(wl_hash(tg.element, tg.hs, tg.bonds)) if tg is not None else None
    for smi in seeds_smiles:
        g = from_smiles(smi)
        if g is None or len(g) == 0:
            continue
        sw = switches(g.bonds, g.hs, units(g.bonds, g.hs))
        seen_wl: set[int] = {int(wl_hash(g.element, g.hs, g.bonds))}
        for idx in range(sw.shape[0]):
            a, b, c, d = int(sw[idx, 3]), int(sw[idx, 4]), int(sw[idx, 5]), int(sw[idx, 6])
            ok, nb, nh = apply_switch(g.bonds, g.hs, a, b, c, d)
            if not ok:
                continue
            h = int(wl_hash(g.element, nh, nb))
            if h in seen_wl:
                continue
            seen_wl.add(h)
            if truth_wl is not None and h != truth_wl:
                continue
            psmi = to_smiles(Graph(g.element, nh, nb))
            if psmi is None:
                continue
            mol = Chem.MolFromSmiles(psmi)
            if mol is None or CalcMolFormula(mol) != target_formula:
                continue
            mk = _fast_ik14(mol)
            if mk is not None and mk in (truth_key, truth_ik14) and metric_key(psmi) == truth_key:
                return True
    return False


def run_prep(out_dir: Path, *, w1_max_pairs: int = 600, workers: int = 4) -> dict[str, Any]:
    """CPU-only prep stage (runs under `cpujob`): precomputes all FindMCS masks & 1-edit witness sets."""
    t0 = time.monotonic()
    prep_dir = out_dir / "prep"
    prep_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(int(workers), grant()))

    # 1. Held-out W1 (NP + pub) near-miss pairs via 4-worker FindMCS
    w1_in = check_unsealed(ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input")
    w1_ev = check_unsealed(ROOT / "data/tmp/iso_unified_20261124/eval/w1")
    w1_pk = check_unsealed(ROOT / "data/tmp/iso_unified_20261124/w1-packed")

    bags_ev = pl.read_parquet(w1_ev / "bags.parquet").filter(pl.col("bag_has_truth"))
    bags_in = pl.read_parquet(w1_in / "bags.parquet")
    lists_in = pl.read_parquet(w1_in / "lists_s3.parquet")
    lists_ev = pl.read_parquet(w1_ev / "lists_s3.parquet", columns=["bag_id", "ik14", "is_true"])
    cands = lists_in.join(lists_ev, on=["bag_id", "ik14"], how="left").with_columns(pl.col("is_true").fill_null(False))
    spectra_w1 = PackedSpectra.load(w1_pk / "spectra")

    b_meta = (
        bags_ev.select("bag_id", "qid", "pool", "cls", "truth_formula", "truth_key")
        .join(bags_in.select("bag_id", "spectra"), on="bag_id", how="inner")
        .with_columns(
            pl.when(pl.col("pool") == "np").then(0).when(pl.col("pool") == "pub").then(1).otherwise(2).alias("_ord")
        )
        .sort("_ord", "bag_id")
    )
    cand_by_bag: dict[int, list[dict]] = defaultdict(list)
    for r in cands.select("bag_id", "row", "formula", "ik14", "is_true", "rank").sort("bag_id", "rank").iter_rows(named=True):
        cand_by_bag[int(r["bag_id"])].append(r)

    w1_tasks: list[dict[str, Any]] = []
    max_cand_tasks = int(w1_max_pairs * 2.2)
    for br in b_meta.iter_rows(named=True):
        if len(w1_tasks) >= max_cand_tasks:
            break
        bid = int(br["bag_id"])
        tf = br["truth_formula"]
        scans = [int(s) for s in br["spectra"] if 0 <= int(s) < len(spectra_w1.kept) and spectra_w1.kept[int(s)]][:8]
        if not scans:
            continue
        rows_b = cand_by_bag.get(bid, [])
        true_rows = [int(x["row"]) for x in rows_b if x["is_true"] and x["formula"] == tf]
        if not true_rows:
            continue
        r_t = true_rows[0]
        pmz = float(np.median(spectra_w1.precursor_mz[np.asarray(scans, dtype=np.int64)]))
        picked = 0
        for cand in rows_b:
            if cand["is_true"] or cand["formula"] != tf:
                continue
            r_c = int(cand["row"])
            if r_c == r_t:
                continue
            w1_tasks.append(
                {
                    "bag_id": bid,
                    "qid": int(br["qid"]),
                    "pool": str(br["pool"]),
                    "owner_row": r_t,
                    "cand_row": r_c,
                    "pmz": pmz,
                    "spectra": scans,
                }
            )
            picked += 1
            if picked >= 3 or len(w1_tasks) >= max_cand_tasks:
                break

    chunks = [w1_tasks[i : i + 32] for i in range(0, len(w1_tasks), 32)]
    w1_kept: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_w1_worker, initargs=(str(w1_pk / "packed"),)) as ex:
        for res_list in ex.map(_w1_mcs_chunk, chunks):
            w1_kept.extend(res_list)
    # Cap to <= 2 pairs per bag and w1_max_pairs total
    per_bag_cnt: dict[int, int] = defaultdict(int)
    w1_final: list[dict[str, Any]] = []
    for item in w1_kept:
        bid = int(item["bag_id"])
        if per_bag_cnt[bid] >= 2:
            continue
        per_bag_cnt[bid] += 1
        w1_final.append(item)
        if len(w1_final) >= w1_max_pairs:
            break

    w1_y = np.stack([x["y_atom"] for x in w1_final], axis=0) if w1_final else np.zeros((0, 80), dtype=np.float16)
    pl.DataFrame([{k: v for k, v in x.items() if k != "y_atom"} for x in w1_final]).write_parquet(
        prep_dir / "w1_pairs.parquet"
    )
    np.save(prep_dir / "w1_y_atom.npy", w1_y)
    print(f"[prep 1/3] W1 near-miss pairs: {len(w1_final)} kept in {time.monotonic() - t0:.1f}s", flush=True)

    # 2. Precompute FindMCS for z_np q131 candidate seeds + pre-pack seed SMILES!
    t1 = time.monotonic()
    _, q131, db, offers, _w1_qids = load_znp_panel()
    q131_ids = sorted(q131["qid"].to_list())
    q131_formula = dict(zip(q131["qid"].to_list(), q131["formula"].to_list(), strict=True))
    q131_truth_smi = dict(zip(q131["qid"].to_list(), q131["truth_smiles"].to_list(), strict=True))
    db_q = db.filter(pl.col("qid").is_in(q131_ids))
    v5_q = offers.join(q131.select("qid", "formula"), on=["qid", "formula"], how="semi")
    db_by_q: dict[int, list[str]] = defaultdict(list)
    for r in db_q.sort("qid", "rank").iter_rows(named=True):
        if r["formula"] == q131_formula[r["qid"]]:
            db_by_q[int(r["qid"])].append(r["smiles"])
    v5_by_q: dict[int, list[str]] = defaultdict(list)
    for r in v5_q.sort("qid", "source_rank").iter_rows(named=True):
        v5_by_q[int(r["qid"])].append(r["smiles"])

    znp_mcs_tasks: list[tuple[int, str, str]] = []
    all_znp_smis: list[str] = []
    for qid in q131_ids:
        pool = list(dict.fromkeys(db_by_q[qid] + v5_by_q[qid][:8]))
        all_znp_smis.extend(pool)
        tsmi = q131_truth_smi[qid]
        for s in pool:
            znp_mcs_tasks.append((qid, s, tsmi))
    zchunks = [znp_mcs_tasks[i : i + 32] for i in range(0, len(znp_mcs_tasks), 32)]
    znp_kept: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res_list in ex.map(_znp_mcs_chunk, zchunks):
            znp_kept.extend(res_list)
    znp_y = np.stack([x["y_atom"] for x in znp_kept], axis=0) if znp_kept else np.zeros((0, 80), dtype=np.float16)
    pl.DataFrame([{k: v for k, v in x.items() if k != "y_atom"} for x in znp_kept]).write_parquet(
        prep_dir / "znp_mcs.parquet"
    )
    np.save(prep_dir / "znp_y_atom.npy", znp_y)
    # Warm mol_cache for all z_np seed SMILES
    _pack_smiles_to_store(all_znp_smis, prep_dir / "packed_znp_seeds")
    print(f"[prep 2/3] z_np MCS pairs: {len(znp_kept)} kept in {time.monotonic() - t1:.1f}s", flush=True)

    # 3. Identify W1 C3/np 1-edit subset using fast Numba wl_hash prefilter
    t2 = time.monotonic()
    store_w1 = PackedStore(w1_pk / "packed")
    bags_c3np = pl.read_parquet(w1_ev / "bags.parquet").filter((pl.col("pool") == "np") & (pl.col("cls") == "C3"))
    b_c3 = bags_c3np.select("bag_id", "qid", "truth_key", "truth_formula", "truth_smiles").join(
        bags_in.select("bag_id", "spectra"), on="bag_id", how="inner"
    )
    w1_c3_records: list[dict[str, Any]] = []
    all_c3_smis: list[str] = []
    for br in b_c3.iter_rows(named=True):
        bid = int(br["bag_id"])
        tf = br["truth_formula"]
        tk = br["truth_key"]
        tsmi = br["truth_smiles"]
        tik14 = _fast_ik14(Chem.MolFromSmiles(tsmi)) or ""
        scans = [int(s) for s in br["spectra"] if 0 <= int(s) < len(spectra_w1.kept) and spectra_w1.kept[int(s)]][:12]
        if not scans:
            continue
        smis: list[str] = []
        seen_mk: set[str] = {tk, tik14}
        for c in cand_by_bag.get(bid, []):
            if c["formula"] != tf:
                continue
            mc = mol_from_packed(store_w1, int(c["row"]))
            if mc is None:
                continue
            smi = Chem.MolToSmiles(mc, isomericSmiles=False)
            mk = _fast_ik14(mc)
            if mk is None or mk in seen_mk:
                continue
            seen_mk.add(mk)
            smis.append(smi)
            if len(smis) >= 8:
                break
        if smis and _check_1edit_witness_fast(smis, tsmi, tk, tik14, tf):
            w1_c3_records.append(
                {
                    "bag_id": bid,
                    "truth_key": tk,
                    "truth_ik14": tik14,
                    "truth_smiles": tsmi,
                    "formula": tf,
                    "smiles": smis,
                    "spectra": scans,
                }
            )
            all_c3_smis.extend(smis)

    (prep_dir / "w1_c3np_1edit.json").write_text(
        json.dumps({"n_total": int(bags_c3np.height), "records": w1_c3_records}, indent=2) + "\n"
    )
    if all_c3_smis:
        _pack_smiles_to_store(all_c3_smis, prep_dir / "packed_w1_c3np_seeds")
    print(f"[prep 3/3] W1 C3/np 1-edit subset: {len(w1_c3_records)}/{bags_c3np.height} in {time.monotonic() - t2:.1f}s", flush=True)

    meta = {
        "n_w1_pairs": len(w1_final),
        "n_znp_mcs_pairs": len(znp_kept),
        "n_w1_c3np_total": int(bags_c3np.height),
        "n_w1_c3np_1edit": len(w1_c3_records),
        "prep_wall_s": round(time.monotonic() - t0, 2),
    }
    (prep_dir / "prep_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


@torch.no_grad()
def run_gpu(
    plddt_ckpt: Path,
    specuni_ckpt: Path,
    out_dir: Path,
    *,
    budget: int = 64,
    batch_queries: int = 4,
) -> dict[str, Any]:
    """GPU-only evaluation stage using prebuilt `prep/` artifacts (zero CPU FindMCS grind!)."""
    t0 = time.monotonic()
    prep_dir = out_dir / "prep"
    if not (prep_dir / "prep_meta.json").is_file():
        raise FileNotFoundError(f"Missing prep artifacts under {prep_dir}; run --stage prep under cpujob first!")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    specuni_p = specuni_ckpt if specuni_ckpt.is_absolute() else (ROOT / specuni_ckpt)
    plddt_p = plddt_ckpt if plddt_ckpt.is_absolute() else (ROOT / plddt_ckpt)
    specuni = load_frozen_specuni(specuni_p, device)
    head, _ = load_plddt_head(plddt_p, device)

    # --- GATE 1a: Held-out W1 (NP + pub) Real vs Random-Shuf vs Mass-Matched-Shuf ---
    w1_pk = check_unsealed(ROOT / "data/tmp/iso_unified_20261124/w1-packed")
    store_w1 = PackedStore(w1_pk / "packed")
    spectra_w1 = PackedSpectra.load(w1_pk / "spectra")
    adduct_w1 = _build_adduct_map(spectra_w1, specuni.cfg.adducts)
    packer_w1 = FastBagPacker(store_w1, spectra_w1, adduct_map=adduct_w1, p_max=specuni.cfg.p_max)

    w1_df = pl.read_parquet(prep_dir / "w1_pairs.parquet")
    w1_y = np.load(prep_dir / "w1_y_atom.npy")
    N_w1 = w1_df.height
    pmz = w1_df["pmz"].to_numpy().astype(np.float32)
    qids_w1 = w1_df["qid"].to_numpy().astype(np.int64)
    cand_rows_w1 = w1_df["cand_row"].to_numpy()
    na_w1 = w1_df["n_atoms"].to_numpy()
    pools_w1 = w1_df["pool"].to_list()
    scans_w1 = w1_df["spectra"].to_list()

    mass_shuf = assign_mass_matched_shuffles(pmz, qids_w1, np.zeros(N_w1, dtype=np.int8), max_delta_da=2.0, seed=20261203)
    rng = np.random.default_rng(20261203)
    rand_shuf = np.empty(N_w1, dtype=np.int32)
    for i in range(N_w1):
        j = int(rng.integers(0, N_w1))
        while qids_w1[j] == qids_w1[i]:
            j = (j + 1) % N_w1
        rand_shuf[i] = j

    def _score_w1_arm(shuf_map: np.ndarray | None) -> tuple[list[float], list[float], list[float], list[float], list[str]]:
        ar_p, ar_v1, t3a, t3p, pl_out = [], [], [], [], []
        use_bf16 = device.type == "cuda"
        for i0 in range(0, N_w1, 16):
            i1 = min(i0 + 16, N_w1)
            bags = []
            for idx in range(i0, i1):
                sp = scans_w1[idx] if shuf_map is None else scans_w1[int(shuf_map[idx])]
                bags.append(
                    {"qid": int(qids_w1[idx]), "rows": [int(cand_rows_w1[idx])], "formula_ids": [0], "spectra": sp[:8], "is_true": [False]}
                )
            raw_cpu, shape, meta_cpu = packer_w1.pack(bags, c_max=1, s_max=8, hits=4, perm_b=0, pin=False)
            raw, meta = _move_to_dev(raw_cpu, device), _move_to_dev(meta_cpu, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                feats = extract_frozen_specuni_features(specuni, raw, shape, meta, hits=4, s_max=8)
                out = head(
                    feats["atom_states"], feats["atom_valid"], feats["atom_ev"],
                    feats["qp"], feats["peak_valid"], feats["peak_cand_feat"],
                    feats["atom_peak_bias"], feats["bond_adj"],
                )
            pa = out["p_atom"].float().cpu().numpy()[:, 0, :]
            v1 = (feats["e_abs_v1"] - feats["e_supp_v1"]).float().cpu().numpy()[:, 0, :]
            for k, idx in enumerate(range(i0, i1)):
                na = int(na_w1[idx])
                y = w1_y[idx, :na].astype(np.float32)
                wr = 1.0 - pa[k, :na]
                ap = within_molecule_auroc(wr, y)
                av1 = within_molecule_auroc(v1[k, :na], y)
                t3 = top_k_wrong_hit_rate(wr, y, k=3)
                if ap is not None and av1 is not None and t3 is not None:
                    ar_p.append(ap)
                    ar_v1.append(av1)
                    t3a.append(t3[0])
                    t3p.append(t3[1])
                    pl_out.append(pools_w1[idx])
        return ar_p, ar_v1, t3a, t3p, pl_out

    ar_p, ar_v1, t3a_r, t3p_r, pl_l = _score_w1_arm(None)
    as_rand_p, as_rand_v1, t3a_sr, t3p_sr, _ = _score_w1_arm(rand_shuf)
    as_mass_p, as_mass_v1, t3a_sm, t3p_sm, _ = _score_w1_arm(mass_shuf)
    ar_arr, as_rand_arr, as_mass_arr = np.asarray(ar_p), np.asarray(as_rand_p), np.asarray(as_mass_p)
    np_mask = np.asarray([x == "np" for x in pl_l])
    gap_rand = float(ar_arr.mean() - as_rand_arr.mean())
    gap_mass = float(ar_arr.mean() - as_mass_arr.mean())
    gate1_w1: dict[str, Any] = {
        "n_pairs": len(ar_p),
        "n_np_pairs": int(np_mask.sum()),
        "plddt_auroc_real": round(float(ar_arr.mean()), 5),
        "plddt_auroc_shuf_rand": round(float(as_rand_arr.mean()), 5),
        "plddt_auroc_shuf_mass": round(float(as_mass_arr.mean()), 5),
        "plddt_gap_vs_rand": round(gap_rand, 5),
        "plddt_gap_vs_mass": round(gap_mass, 5),
        "v1_auroc_real": round(float(np.mean(ar_v1)), 5),
        "v1_auroc_shuf_rand": round(float(np.mean(as_rand_v1)), 5),
        "v1_auroc_shuf_mass": round(float(np.mean(as_mass_v1)), 5),
        "plddt_top3_any_real": round(float(np.mean(t3a_r)), 5),
        "plddt_top3_any_shuf_rand": round(float(np.mean(t3a_sr)), 5),
        "plddt_top3_any_shuf_mass": round(float(np.mean(t3a_sm)), 5),
        "plddt_top3_prec_real": round(float(np.mean(t3p_r)), 5),
        "plddt_top3_prec_shuf_rand": round(float(np.mean(t3p_sr)), 5),
        "plddt_top3_prec_shuf_mass": round(float(np.mean(t3p_sm)), 5),
        "gate1_pass_rand": bool(gap_rand >= 0.12),
        "gate1_pass_mass": bool(gap_mass >= 0.12),
    }
    if int(np_mask.sum()) >= 5:
        gate1_w1["w1_np_only"] = {
            "n": int(np_mask.sum()),
            "auroc_real": round(float(ar_arr[np_mask].mean()), 5),
            "auroc_shuf_rand": round(float(as_rand_arr[np_mask].mean()), 5),
            "auroc_shuf_mass": round(float(as_mass_arr[np_mask].mean()), 5),
            "gap_vs_rand": round(float((ar_arr[np_mask] - as_rand_arr[np_mask]).mean()), 5),
            "gap_vs_mass": round(float((ar_arr[np_mask] - as_mass_arr[np_mask]).mean()), 5),
        }
    print("[Gate 1a W1]", json.dumps(gate1_w1), flush=True)

    # --- GATE 1b & GATE 2a: z_np (131 routed misses, EXACT 28 one-edit witnesses) ---
    truth_204, q131, db, offers, w1_qids = load_znp_panel()
    q131_ids = sorted(q131["qid"].to_list())
    q131_formula = dict(zip(q131["qid"].to_list(), q131["formula"].to_list(), strict=True))
    q131_truth = dict(zip(q131["qid"].to_list(), q131["truth_key"].to_list(), strict=True))
    q131_truth_smi = dict(zip(q131["qid"].to_list(), q131["truth_smiles"].to_list(), strict=True))
    q131_truth_ik14 = {int(q): _fast_ik14(Chem.MolFromSmiles(s)) or "" for q, s in q131_truth_smi.items()}
    q131_family = dict(zip(q131["qid"].to_list(), q131["family"].to_list(), strict=True))
    q131_spectra = dict(zip(q131["qid"].to_list(), q131["spectra"].to_list(), strict=True))

    scan_ids = sorted({int(s) for sc in q131["spectra"].to_list() for s in sc})
    spec_store = SpectrumStore(check_unsealed(ROOT / DEFAULT_SPECTRA_STORE))
    spectra_znp = PackedSpectra.build(spec_store, ids=np.asarray(scan_ids, dtype=np.int64), max_peaks=128)

    db_q = db.filter(pl.col("qid").is_in(q131_ids))
    v5_q = offers.join(q131.select("qid", "formula"), on=["qid", "formula"], how="semi")
    db_by_q: dict[int, list[str]] = defaultdict(list)
    for r in db_q.sort("qid", "rank").iter_rows(named=True):
        if r["formula"] == q131_formula[r["qid"]]:
            db_by_q[int(r["qid"])].append(r["smiles"])
    v5_by_q: dict[int, list[str]] = defaultdict(list)
    for r in v5_q.sort("qid", "source_rank").iter_rows(named=True):
        v5_by_q[int(r["qid"])].append(r["smiles"])

    seed_bags = []
    for qid in q131_ids:
        pool = list(dict.fromkeys(db_by_q[qid] + v5_by_q[qid][:8]))
        if pool:
            seed_bags.append({"qid": qid, "spectra": q131_spectra[qid], "smiles": pool})

    seed_scores = score_smiles_bags_plddt(
        specuni, head, seed_bags, spectra_znp, out_dir / "packed_znp_seeds", device,
        batch_queries=batch_queries, chunk_k=32, need_atom_maps=True,
    )
    shuf_seed_bags = [
        {"qid": seed_bags[i]["qid"], "spectra": seed_bags[(i + 1) % len(seed_bags)]["spectra"], "smiles": seed_bags[i]["smiles"]}
        for i in range(len(seed_bags))
    ]
    shuf_seed_scores = score_smiles_bags_plddt(
        specuni, head, shuf_seed_bags, spectra_znp, out_dir / "packed_znp_seeds_shuf", device,
        batch_queries=batch_queries, chunk_k=32, need_atom_maps=True,
    )

    # Gate 1b using prebuilt znp_mcs.parquet (ZERO FindMCS on GPU!)
    znp_mcs_df = pl.read_parquet(prep_dir / "znp_mcs.parquet")
    znp_y = np.load(prep_dir / "znp_y_atom.npy")
    z_ar_p, z_as_p, z_ar_v1, z_as_v1, z_t3_r, z_t3_s = [], [], [], [], [], []
    for row_i, r in enumerate(znp_mcs_df.iter_rows(named=True)):
        qid, smi, na = int(r["qid"]), r["smiles"], int(r["n_atoms"])
        ent_r = seed_scores.get(qid, {}).get(smi)
        ent_s = shuf_seed_scores.get(qid, {}).get(smi)
        if ent_r is None or ent_s is None:
            continue
        y_gt = znp_y[row_i, :na].astype(np.float32)
        ap = within_molecule_auroc(ent_r["p_wrong"][:na], y_gt)
        aps = within_molecule_auroc(ent_s["p_wrong"][:na], y_gt)
        av1 = within_molecule_auroc((ent_r["e_abs_v1"] - ent_r["e_supp_v1"])[:na], y_gt)
        av1s = within_molecule_auroc((ent_s["e_abs_v1"] - ent_s["e_supp_v1"])[:na], y_gt)
        t3r = top_k_wrong_hit_rate(ent_r["p_wrong"][:na], y_gt, k=3)
        t3s = top_k_wrong_hit_rate(ent_s["p_wrong"][:na], y_gt, k=3)
        if ap is not None and aps is not None and av1 is not None and av1s is not None and t3r and t3s:
            z_ar_p.append(ap)
            z_as_p.append(aps)
            z_ar_v1.append(av1)
            z_as_v1.append(av1s)
            z_t3_r.append(t3r[0])
            z_t3_s.append(t3s[0])

    gate1_znp = {
        "n_pairs": len(z_ar_p),
        "plddt_auroc_real": round(float(np.mean(z_ar_p)), 5) if z_ar_p else 0.5,
        "plddt_auroc_shuf": round(float(np.mean(z_as_p)), 5) if z_as_p else 0.5,
        "plddt_gap": round(float(np.mean(z_ar_p) - np.mean(z_as_p)), 5) if z_ar_p else 0.0,
        "v1_auroc_real": round(float(np.mean(z_ar_v1)), 5) if z_ar_v1 else 0.5,
        "v1_auroc_shuf": round(float(np.mean(z_as_v1)), 5) if z_as_v1 else 0.5,
        "top3_any_real": round(float(np.mean(z_t3_r)), 5) if z_t3_r else 0.0,
        "top3_any_shuf": round(float(np.mean(z_t3_s)), 5) if z_t3_s else 0.0,
        "gate1_pass": bool(z_ar_p and (float(np.mean(z_ar_p) - np.mean(z_as_p)) >= 0.12)),
    }
    print("[Gate 1b z_np]", json.dumps(gate1_znp), flush=True)

    # Gate 2a: Select Top-4 Head-1 DB + Top-4 V5 seeds (exact error-map-v1 protocol)
    selected_seeds: dict[int, list[tuple[str, dict]]] = {}
    for qid in q131_ids:
        sc_map = seed_scores.get(qid, {})
        db_ranked = sorted([s for s in dict.fromkeys(db_by_q[qid]) if s in sc_map], key=lambda s: -sc_map[s]["ll_fwd"])[:4]
        v5_ranked = [s for s in dict.fromkeys(v5_by_q[qid]) if s in sc_map][:4]
        seen_mk: set[str] = set()
        chosen: list[tuple[str, dict]] = []
        for s in db_ranked + v5_ranked:
            mk = _fast_ik14(Chem.MolFromSmiles(s))
            if mk is None or mk in seen_mk:
                continue
            seen_mk.add(mk)
            chosen.append((s, sc_map[s]))
        selected_seeds[qid] = chosen

    # Fast Numba wl_hash oracle ceiling on the 28 1-edit witnesses
    w1_seed_reachable = sum(
        1
        for qid in sorted(w1_qids)
        if _check_1edit_witness_fast(
            [s for s, _ in selected_seeds[qid]],
            q131_truth_smi[qid],
            q131_truth[qid],
            q131_truth_ik14[qid],
            q131_formula[qid],
        )
    )

    arms_props: dict[str, dict[int, list[EditProposal]]] = {
        "v1_untrained": {},
        "plddt_dropin": {},
        "plddt_refined": {},
        "uniform_control": {},
    }
    for qid in q131_ids:
        chosen = selected_seeds[qid]
        seeds_v1 = [(s, ent["e_abs_v1"] - ent["e_supp_v1"]) for s, ent in chosen]
        seeds_plddt = [(s, ent["p_wrong"]) for s, ent in chosen]
        arms_props["v1_untrained"][qid] = propose_edits_for_query(
            seeds_v1, budget=budget, top_k_atoms=4, mode="guided", seed_rng=20261201 + qid
        )
        arms_props["plddt_dropin"][qid] = propose_edits_for_query(
            seeds_plddt, budget=budget, top_k_atoms=4, mode="guided", seed_rng=20261201 + qid
        )
        arms_props["plddt_refined"][qid] = propose_edits_plddt_refined_for_query(
            seeds_plddt, budget=budget, top_k_atoms=8, strain_penalty=0.25
        )
        arms_props["uniform_control"][qid] = propose_edits_for_query(
            seeds_plddt, budget=budget, top_k_atoms=4, mode="uniform", seed_rng=20261201 + qid
        )

    rescore_bags = []
    for qid in q131_ids:
        union_s = list(dict.fromkeys(p.smiles for arm_m in arms_props.values() for p in arm_m[qid]))
        if union_s:
            rescore_bags.append({"qid": qid, "spectra": q131_spectra[qid], "smiles": union_s})
    edit_scores = score_smiles_bags_plddt(
        specuni, head, rescore_bags, spectra_znp, out_dir / "packed_znp_edits", device,
        batch_queries=batch_queries, chunk_k=32, need_atom_maps=False,
    )

    def _summarize_arm(props_map: dict[int, list[EditProposal]]) -> tuple[dict, np.ndarray, np.ndarray]:
        w1_rec = {k: 0 for k in (8, 16, 32, 64)}
        q131_rec = {k: 0 for k in (8, 16, 32, 64)}
        n_cands, edit_rows, union_rows = [], [], []
        for qid in q131_ids:
            tk, tik = q131_truth[qid], q131_truth_ik14[qid]
            props = props_map[qid]
            n_cands.append(len(props))
            sc_e = edit_scores.get(qid, {})
            is_hit_flags = [p.mkey in (tk, tik) and metric_key(p.smiles) == tk for p in props]
            for k in (8, 16, 32, 64):
                if any(is_hit_flags[:k]):
                    q131_rec[k] += 1
                    if qid in w1_qids:
                        w1_rec[k] += 1
            for p, is_t in zip(props, is_hit_flags, strict=True):
                sc = sc_e.get(p.smiles, {}).get("ll_fwd", -1e9)
                row = {"qid": qid, "mkey": p.mkey, "is_true": is_t, "ll_fwd": sc}
                edit_rows.append(row)
                union_rows.append(row)
            for s, ent_s in selected_seeds[qid]:
                mk = _fast_ik14(Chem.MolFromSmiles(s)) or ""
                is_st = mk in (tk, tik) and metric_key(s) == tk
                union_rows.append({"qid": qid, "mkey": mk, "is_true": is_st, "ll_fwd": ent_s["ll_fwd"]})
        edf = pl.DataFrame(edit_rows) if edit_rows else pl.DataFrame({"qid": [], "mkey": [], "is_true": [], "ll_fwd": []})
        udf = pl.DataFrame(union_rows) if union_rows else pl.DataFrame({"qid": [], "mkey": [], "is_true": [], "ll_fwd": []})
        if udf.height > 0:
            udf = udf.group_by(["qid", "mkey"]).agg(pl.col("is_true").any().alias("is_true"), pl.col("ll_fwd").max().alias("ll_fwd"))
        base_q = pl.DataFrame({"qid": q131_ids})
        mrr_e = base_q.join(mrr25_per_query(edf, "qid", "is_true", "ll_fwd"), on="qid", how="left").fill_null(0.0)["mrr25"].to_numpy()
        mrr_u = base_q.join(mrr25_per_query(udf, "qid", "is_true", "ll_fwd"), on="qid", how="left").fill_null(0.0)["mrr25"].to_numpy()
        return {
            "mean_cands": round(float(np.mean(n_cands)), 2),
            "w1_hits": w1_rec,
            "w1_rate_64": round(w1_rec[64] / max(1, len(w1_qids)), 4),
            "q131_hits": q131_rec,
            "q131_rate_64": round(q131_rec[64] / max(1, len(q131_ids)), 4),
            "q131_head1_mrr25_edits_only": round(float(mrr_e.mean()), 5),
            "q131_head1_mrr25_seeds_plus_edits": round(float(mrr_u.mean()), 5),
            "znp204_head1_mrr25_lift": round(float(mrr_u.sum()) / float(truth_204.height), 5),
        }, mrr_e, mrr_u

    arm_summaries, arm_e_arr, arm_u_arr = {}, {}, {}
    for aname, pmap in arms_props.items():
        s, me, mu = _summarize_arm(pmap)
        arm_summaries[aname], arm_e_arr[aname], arm_u_arr[aname] = s, me, mu
    fams = np.asarray([q131_family[q] for q in q131_ids])
    bootstraps = {
        "dropin_vs_uniform_edits": paired_family_bootstrap(arm_e_arr["plddt_dropin"], arm_e_arr["uniform_control"], fams),
        "refined_vs_uniform_edits": paired_family_bootstrap(arm_e_arr["plddt_refined"], arm_e_arr["uniform_control"], fams),
        "refined_vs_v1_edits": paired_family_bootstrap(arm_e_arr["plddt_refined"], arm_e_arr["v1_untrained"], fams),
        "refined_vs_uniform_union": paired_family_bootstrap(arm_u_arr["plddt_refined"], arm_u_arr["uniform_control"], fams),
    }

    # --- GATE 2b: W1 C3/np 1-edit subset from prebuilt w1_c3np_1edit.json ---
    c3_data = json.loads((prep_dir / "w1_c3np_1edit.json").read_text())
    c3_recs = c3_data["records"]
    gate2_w1_c3np: dict[str, Any] = {"n_w1_c3np_total": c3_data["n_total"], "n_w1_c3np_1edit": len(c3_recs)}
    if c3_recs:
        c3_bags = [{"qid": r["bag_id"], "spectra": r["spectra"], "smiles": r["smiles"]} for r in c3_recs]
        c3_scores = score_smiles_bags_plddt(
            specuni, head, c3_bags, spectra_w1, out_dir / "packed_w1_c3np_seeds", device,
            batch_queries=batch_queries, chunk_k=32, need_atom_maps=True,
        )
        arm_hits = {k: {c: 0 for c in (8, 16, 32, 64)} for k in ("v1_untrained", "plddt_dropin", "plddt_refined", "uniform_control")}
        for rec in c3_recs:
            bid = int(rec["bag_id"])
            sc_map = c3_scores.get(bid, {})
            chosen = [(s, sc_map[s]) for s in rec["smiles"] if s in sc_map]
            if not chosen:
                continue
            seeds_v1 = [(s, ent["e_abs_v1"] - ent["e_supp_v1"]) for s, ent in chosen]
            seeds_plddt = [(s, ent["p_wrong"]) for s, ent in chosen]
            props_by_arm = {
                "v1_untrained": propose_edits_for_query(seeds_v1, budget=budget, top_k_atoms=4, mode="guided", seed_rng=20261203 + bid),
                "plddt_dropin": propose_edits_for_query(seeds_plddt, budget=budget, top_k_atoms=4, mode="guided", seed_rng=20261203 + bid),
                "plddt_refined": propose_edits_plddt_refined_for_query(seeds_plddt, budget=budget, top_k_atoms=8, strain_penalty=0.25),
                "uniform_control": propose_edits_for_query(seeds_plddt, budget=budget, top_k_atoms=4, mode="uniform", seed_rng=20261203 + bid),
            }
            tk, tik = rec["truth_key"], rec["truth_ik14"]
            for aname, props in props_by_arm.items():
                flags = [p.mkey in (tk, tik) and metric_key(p.smiles) == tk for p in props]
                for c in (8, 16, 32, 64):
                    if any(flags[:c]):
                        arm_hits[aname][c] += 1
        gate2_w1_c3np["arms_hits"] = arm_hits

    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    )
    report = {
        "plddt_ckpt": str(plddt_ckpt),
        "specuni_ckpt": str(specuni_ckpt),
        "gate1_w1": gate1_w1,
        "gate1_znp": gate1_znp,
        "gate2_znp": {
            "n_q131": len(q131_ids),
            "n_w1_witnesses": len(w1_qids),
            "w1_oracle_seed_reachable": w1_seed_reachable,
            "arms": arm_summaries,
            "bootstraps": bootstraps,
        },
        "gate2_w1_c3np": gate2_w1_c3np,
        "peak_vram_gib": peak_vram_gib,
        "gpu_wall_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[Gate 2a z_np]", json.dumps(arm_summaries, indent=2), flush=True)
    print("[Gate 2b W1 C3/np]", json.dumps(gate2_w1_c3np, indent=2), flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Gate 1 & Gate 2 eval with clean CPU prep / GPU inference split")
    p.add_argument("--stage", choices=("prep", "gpu"), required=True)
    p.add_argument("--plddt-ckpt", type=Path, default=Path("runs/plddt/atom_plddt_v1/best_ema.pt"))
    p.add_argument("--specuni-ckpt", type=Path, default=DEFAULT_SPECUNI_CKPT)
    p.add_argument("--out-dir", type=Path, default=Path("data/tmp/atom_plddt_20261203/gate1_gate2"))
    p.add_argument("--w1-max-pairs", type=int, default=600)
    p.add_argument("--budget", type=int, default=64)
    p.add_argument("--batch-queries", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)

    with usage.Scope(whole=True) as scope:
        if args.stage == "prep":
            meta = run_prep(args.out_dir, w1_max_pairs=args.w1_max_pairs, workers=args.workers)
            meta["scope"] = scope.report()
            (args.out_dir / "prep/prep_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        else:
            report = run_gpu(
                args.plddt_ckpt,
                args.specuni_ckpt,
                args.out_dir,
                budget=args.budget,
                batch_queries=args.batch_queries,
            )
            report["scope"] = scope.report()
            (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
