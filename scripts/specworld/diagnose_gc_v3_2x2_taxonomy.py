"""Stage-1 Pre-Training Diagnostic for `GC v4` (`specworld-gc-v4-wrong-core`):
1. 2x2 Crossed Right/Foreign Matrix ({Right-Spec, Foreign-Spec} Retrieval x {Right-Spec, Foreign-Spec} Decode),
   holding formula menu, raw draw attempts, RNG seed, and shared canonical `@32` / `@25` strictly fixed.
2. Exact 4-Bucket Miss Taxonomy (Formula miss / Compatible-core miss `<40%` MCS / Decode miss `>=40%` MCS
   [decomposed into Contaminated locked-core vs Clean exact-subgraph-provided!] / Rerank-cap miss `@32` & `@25`)
   across `z_np (204q, 96 heavy)` and `W1 C3/np (97q, 15 heavy)` under BOTH `masked` and `v4clean`.

Fully decoupled GPU-saturated pipeline (ZERO CPU RDKit / donor building inside GPU leases!):
  1. `--phase gpu_retrieve`: SpecEmbed-v3 + Atom-pLDDT for BOTH `masked` and `v4clean` (~40s GPU).
  2. `--phase cpu_donors_mcs` (`cpujob --threads 8`): parallel `build_partial_donors_v3` + exact RDKit MCS
     and core-contamination audit for BOTH regimes (~20s CPU, 0 GPU).
  3. `--phase gpu_decode --regime {masked,v4clean}`: pure GPU decode from prebuilt donor jobs with
     parallel Numba `prange` frontier stepping (`~3-6 min` GPU, 0 RDKit).
  4. `--phase cpu_render --regime {masked,v4clean}` (`cpujob --threads 8`): parallel RDKit render & dedupe.
  5. `--phase gpu_rerank --regime {masked,v4clean}`: SpecUni v29 rerank + full 2x2 & 4-bucket JSON report.

ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO sealed `H2` access.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import multiprocessing as mp
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numba
import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/library_open_v2").exists() else ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import compile_cache, usage  # noqa: E402
from casmi.absent.error_map_edit import DEFAULT_SPECTRA_STORE  # noqa: E402
from casmi.chem import MetricKeys  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.e2s.kpack import PackedSpectra  # noqa: E402
from casmi.plddt.search import load_plddt_head, score_smiles_bags_plddt  # noqa: E402
from casmi.plddt.train import DEFAULT_SPECUNI_CKPT, load_frozen_specuni  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.discrete_generator import (  # noqa: E402
    GraphCompletionConfig,
    GraphCompletionDecoder,
)
from casmi.specworld.graph_completion_data import (  # noqa: E402
    _build_store_adduct_lut,
    _build_store_pol_lut,
)
from scripts.specworld.eval_graph_completion import (  # noqa: E402
    DEFAULT_PLDDT_CKPT,
    PREP_EVAL_DIR,
    _derangement,
    _formula_vec_and_mass,
    _load_fh_top2_map,
    _load_query_scans,
    _load_v4_h2_clean_forbid,
    _resolve_mkeys_and_fps,
    _soft_fp_tanimoto,
)
from scripts.specworld.eval_graph_completion_v3 import (  # noqa: E402
    _bucket_for_formula,
    _record_donor_forbid,
    _render_payload_chunk,
    build_partial_donors_v3,
    filter_embargoed_cross_donors,
    filter_embargoed_smiles,
    retrieve_unified_specembed_v3_donors,
)

RDLogger.DisableLog("rdApp.*")

_BOND_RDKIT = (None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)

# Larger decode batch sizes (same exact per-job seeds & outputs, better 5090 saturation!)
FAST_DECODE_BUCKETS: tuple[tuple[int, int], ...] = (
    (24, 512),
    (38, 384),
    (52, 256),
    (72, 160),
    (96, 96),
)


def _attach_truth_smiles(znp_records: list[dict[str, Any]], w1_c3_records: list[dict[str, Any]]) -> None:
    z_meta_df = pl.read_parquet(
        check_unsealed(DATA_ROOT / "data/tmp/c3_writer_next_20261129/phase1_v2/z_np_meta.parquet"),
        columns=["qid", "smiles"],
    )
    z_qid2smi = dict(zip(z_meta_df["qid"].to_list(), z_meta_df["smiles"].to_list(), strict=True))
    for r in znp_records:
        r["truth_smiles"] = str(z_qid2smi.get(int(r["qid"]), ""))

    w1_q_df = pl.read_parquet(
        check_unsealed(DATA_ROOT / "data/splits/queries.parquet"),
        columns=["key", "smiles"],
    )
    w1_k2smi = {
        str(k)[:14]: str(s)
        for k, s in zip(w1_q_df["key"].to_list(), w1_q_df["smiles"].to_list(), strict=True)
        if k and s
    }
    for r in w1_c3_records:
        r["truth_smiles"] = w1_k2smi.get(str(r["truth_key"])[:14], w1_k2smi.get(str(r.get("truth_ik14", ""))[:14], ""))


def _load_panels() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    znp_records = json.loads((DATA_ROOT / PREP_EVAL_DIR / "znp_records.json").read_text())
    npex_records = json.loads((DATA_ROOT / PREP_EVAL_DIR / "npex_records.json").read_text())
    w1_c3_records = [r for r in npex_records if r["cls"] == "C3"]
    return znp_records, npex_records, w1_c3_records


def _build_v4_forbid(znp_records: list[dict[str, Any]], npex_records: list[dict[str, Any]]) -> set[str]:
    forbid = _load_v4_h2_clean_forbid()
    for r in (*znp_records, *npex_records):
        for col in ("truth_key", "truth_ik14"):
            k = str(r.get(col, ""))[:14]
            if k:
                forbid.add(k)
    return forbid


def _sub_to_query_mol(elems: np.ndarray, bonds: np.ndarray) -> Chem.Mol | None:
    rw = Chem.RWMol()
    for z in elems.tolist():
        rw.AddAtom(Chem.Atom(int(z)))
    us, vs = np.nonzero(np.triu(bonds, 1))
    for u, v in zip(us.tolist(), vs.tolist(), strict=True):
        code = int(bonds[u, v])
        if 1 <= code <= 3:
            rw.AddBond(u, v, _BOND_RDKIT[code])
    mol = rw.GetMol()
    with contextlib.suppress(Exception):
        mol.UpdatePropertyCache(strict=False)
    return mol


def _elem_overlap(mol_t: Chem.Mol, mol_d: Chem.Mol) -> int:
    ct: dict[int, int] = {}
    for a in mol_t.GetAtoms():
        z = a.GetAtomicNum()
        ct[z] = ct.get(z, 0) + 1
    ov = 0
    for a in mol_d.GetAtoms():
        z = a.GetAtomicNum()
        rem = ct.get(z, 0)
        if rem > 0:
            ov += 1
            ct[z] = rem - 1
    return ov


def _mcs_exact_atoms(mol_t: Chem.Mol, mol_d: Chem.Mol, *, bound: int = 0, timeout_s: int = 1) -> int:
    if mol_t is None or mol_d is None:
        return 0
    if _elem_overlap(mol_t, mol_d) <= bound:
        return 0
    try:
        r_exact = rdFMCS.FindMCS(
            [mol_t, mol_d],
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrderExact,
            ringMatchesRingOnly=True,
            completeRingsOnly=False,
            matchValences=False,
            timeout=timeout_s,
        )
        return int(r_exact.numAtoms) if r_exact is not None else 0
    except Exception:
        return 0


def _build_query_donors_and_mcs_worker(item: dict[str, Any]) -> dict[str, Any]:
    """Build exact `build_partial_donors_v3` jobs for a query AND (if `compute_mcs`) run MCS/contamination audit."""
    RDLogger.DisableLog("rdApp.*")
    qi = int(item["qi"])
    qid = int(item["qid"])
    f_menu: list[tuple[str, float]] = list(item["f_menu"])
    quotas: list[int] = list(item["quotas"])
    max_donors = int(item["max_donors"])
    base_draws = int(item["base_draws"])
    draws_empty = int(item["draws_empty"])
    cos_gate = float(item["cos_gate"])
    donor_forbid: set[str] | None = item["donor_forbid"]

    key_cache: dict[str, tuple[str, str] | None] = {}
    clean_seeds, n_sd_drop = filter_embargoed_smiles(
        list(item["seed_smiles"]), donor_forbid, key_hints=item.get("seed_mks"), key_cache=key_cache
    )
    c_don, n_cd_drop = filter_embargoed_cross_donors(item["cross_donors"], donor_forbid, key_cache=key_cache)
    atom_scores: dict[str, np.ndarray] = item["atom_scores"]

    # Build jobs matching `eval_graph_completion_v3.generate_panel_graphs_gpu` identically!
    jobs: list[tuple[int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]] = []
    donors_by_form: dict[str, list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray], int]]] = {}
    if f_menu:
        for fi, ((form, _fp), quota) in enumerate(zip(f_menu, quotas, strict=True)):
            scale = quota / 32.0
            n_d_max = max(2, int(round(max_donors * scale))) if len(f_menu) > 1 else max_donors
            n_emp_q = max(8, int(round(max(16, draws_empty // 2) * scale)))
            donors = build_partial_donors_v3(
                clean_seeds,
                form,
                atom_scores=atom_scores,
                cross_formula_donors=c_don,
                cos_gate=cos_gate,
                max_donors=n_d_max,
                base_draws=base_draws,
            )
            donors_by_form[form] = donors
            for d_sub, n_dr in donors:
                jobs.append((qi, fi, quota, form, d_sub, n_dr))
            jobs.append((qi, fi, quota, form, None, n_emp_q))

    mcs_info: dict[str, Any] | None = None
    if item["compute_mcs"]:
        t_smi = str(item["truth_smiles"])
        t_form = str(item["truth_formula"])
        forms_only = [f for f, _ in f_menu]
        formula_hit = t_form in forms_only
        mol_t = Chem.MolFromSmiles(t_smi) if t_smi else None
        if mol_t is None:
            mcs_info = {"qid": qid, "valid": False, "formula_hit": formula_hit, "n_truth": 0}
        else:
            mol_t_kek = Chem.Mol(mol_t)
            with contextlib.suppress(Exception):
                Chem.Kekulize(mol_t_kek, clearAromaticFlags=True)
            n_t = int(mol_t.GetNumHeavyAtoms())

            best_mcs_seed = 0
            for smi in clean_seeds[:4]:
                md = Chem.MolFromSmiles(smi)
                if md is None:
                    continue
                ne = _mcs_exact_atoms(mol_t, md, bound=best_mcs_seed, timeout_s=1)
                if ne > best_mcs_seed:
                    best_mcs_seed = ne

            best_mcs_gated = 0
            best_mcs_ungated = 0
            eff_gate = cos_gate if clean_seeds else min(cos_gate, 0.65)
            for smi, sim_v, _src in c_don[:8]:
                md = Chem.MolFromSmiles(smi)
                if md is None:
                    continue
                is_g = float(sim_v) >= eff_gate
                cur_b = min(best_mcs_gated, best_mcs_ungated) if is_g else best_mcs_ungated
                ne = _mcs_exact_atoms(mol_t, md, bound=cur_b, timeout_s=1)
                if ne > best_mcs_ungated:
                    best_mcs_ungated = ne
                if is_g and ne > best_mcs_gated:
                    best_mcs_gated = ne

            best_mcs_avail = max(best_mcs_seed, best_mcs_gated)
            best_mcs_all8 = max(best_mcs_seed, best_mcs_ungated)

            n_cores_provided = 0
            n_clean_cores_exact = 0
            n_clean_cores_topo = 0
            max_clean_exact_atoms = 0
            max_clean_topo_atoms = 0
            min_wrong_bonds = 999

            if formula_hit and t_form in donors_by_form:
                donors_t = donors_by_form[t_form]
                n_cores_provided = len(donors_t)
                mol_t_topo = Chem.RWMol(mol_t_kek)
                for b in mol_t_topo.GetBonds():
                    b.SetBondType(Chem.BondType.SINGLE)
                mol_t_topo = mol_t_topo.GetMol()

                for (de, db, _dq), _ndr in donors_t:
                    m_sub = _sub_to_query_mol(de, db)
                    if m_sub is None:
                        continue
                    m_atoms = int(len(de))

                    if mol_t_kek.HasSubstructMatch(m_sub):
                        n_clean_cores_exact += 1
                        max_clean_exact_atoms = max(max_clean_exact_atoms, m_atoms)
                        min_wrong_bonds = 0

                    m_sub_topo = Chem.RWMol(m_sub)
                    for b in m_sub_topo.GetBonds():
                        b.SetBondType(Chem.BondType.SINGLE)
                    m_sub_topo = m_sub_topo.GetMol()
                    if mol_t_topo.HasSubstructMatch(m_sub_topo):
                        n_clean_cores_topo += 1
                        max_clean_topo_atoms = max(max_clean_topo_atoms, m_atoms)

                # If NO clean core was provided despite >=40% MCS donor, measure min wrong bonds on top-2 cores only
                if n_clean_cores_exact == 0 and best_mcs_avail >= max(3, int(round(0.40 * n_t))):
                    for (de, db, _dq), _ndr in donors_t[:3]:
                        m_sub = _sub_to_query_mol(de, db)
                        if m_sub is None:
                            continue
                        n_sub_bonds = int(np.triu(db > 0, 1).sum())
                        try:
                            r_c = rdFMCS.FindMCS(
                                [mol_t_kek, m_sub],
                                atomCompare=rdFMCS.AtomCompare.CompareElements,
                                bondCompare=rdFMCS.BondCompare.CompareOrderExact,
                                ringMatchesRingOnly=True,
                                completeRingsOnly=False,
                                matchValences=False,
                                timeout=1,
                            )
                            c_bonds = int(r_c.numBonds) if r_c is not None else 0
                        except Exception:
                            c_bonds = 0
                        min_wrong_bonds = min(min_wrong_bonds, max(0, n_sub_bonds - c_bonds))

            mcs_info = {
                "qid": qid,
                "valid": True,
                "is_heavy_500": bool(item["is_heavy_500"]),
                "formula_hit": formula_hit,
                "n_truth": n_t,
                "mcs_seed_frac": round(best_mcs_seed / max(n_t, 1), 4),
                "mcs_gated_frac": round(best_mcs_gated / max(n_t, 1), 4),
                "mcs_avail_frac": round(best_mcs_avail / max(n_t, 1), 4),
                "mcs_all8_frac": round(best_mcs_all8 / max(n_t, 1), 4),
                "n_cores_provided": n_cores_provided,
                "n_clean_cores_exact": n_clean_cores_exact,
                "n_clean_cores_topo": n_clean_cores_topo,
                "max_clean_exact_frac": round(max_clean_exact_atoms / max(n_t, 1), 4),
                "max_clean_topo_frac": round(max_clean_topo_atoms / max(n_t, 1), 4),
                "min_wrong_bonds_in_core": None if min_wrong_bonds >= 999 else int(min_wrong_bonds),
            }

    return {
        "qi": qi,
        "jobs": jobs,
        "n_sd_drop": n_sd_drop,
        "n_cd_drop": n_cd_drop,
        "has_gated_cross": bool(c_don and any(s >= cos_gate for _, s, _ in c_don)),
        "has_gated_distill": bool(c_don and any(s >= cos_gate and src == "distill" for _, s, src in c_don)),
        "mcs_info": mcs_info,
    }


def run_phase_gpu_retrieve(args: argparse.Namespace) -> None:
    """Phase 1 (~40s GPU): SpecEmbed-v3 retrieval + Atom-pLDDT scoring for BOTH `masked` and `v4clean`."""
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    _enable_cuda_fast_math(device)

    with usage.Scope() as sc:
        t0 = time.monotonic()
        sp_store = SpectrumStore(check_unsealed(DATA_ROOT / DEFAULT_SPECTRA_STORE))
        znp_records, npex_records, w1_c3_records = _load_panels()
        v4_h2_forbid = _build_v4_forbid(znp_records, npex_records)

        scan_ids_z = sorted({int(s) for r in znp_records for s in r["raw_spectra"]})
        spectra_znp = PackedSpectra.build(sp_store, ids=np.asarray(scan_ids_z, dtype=np.int64), max_peaks=128)
        spectra_w1 = PackedSpectra.load(check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed/spectra"))

        out_by_regime: dict[str, dict[str, Any]] = {}
        for regime in ("masked", "v4clean"):
            forbid = v4_h2_forbid if regime == "v4clean" else None
            z_se_real = retrieve_unified_specembed_v3_donors(
                znp_records, sp_store, "raw_spectra", device,
                v4_clean_forbid=forbid, use_distill_bank=True, shuffle_spec=False,
            )
            z_se_shuf = retrieve_unified_specembed_v3_donors(
                znp_records, sp_store, "raw_spectra", device,
                v4_clean_forbid=forbid, use_distill_bank=True, shuffle_spec=True,
            )
            w1_se_real = retrieve_unified_specembed_v3_donors(
                w1_c3_records, sp_store, "w1_spectra", device,
                v4_clean_forbid=forbid, use_distill_bank=True, shuffle_spec=False,
            )
            w1_se_shuf = retrieve_unified_specembed_v3_donors(
                w1_c3_records, sp_store, "w1_spectra", device,
                v4_clean_forbid=forbid, use_distill_bank=True, shuffle_spec=True,
            )
            out_by_regime[regime] = {
                "z_se_real": z_se_real,
                "z_se_shuf": z_se_shuf,
                "w1_se_real": w1_se_real,
                "w1_se_shuf": w1_se_shuf,
            }

        specuni = load_frozen_specuni(DATA_ROOT / DEFAULT_SPECUNI_CKPT, device)
        plddt_head, _ = load_plddt_head(DATA_ROOT / DEFAULT_PLDDT_CKPT, device)

        def _score_panel_shared(
            su_mod: torch.nn.Module,
            pl_mod: torch.nn.Module,
            panel_tag: str,
            recs: list[dict[str, Any]],
            pk_spec: PackedSpectra,
            spec_field: str,
            key_pref: str,
            shuffle_spec: bool,
        ) -> None:
            n_q = len(recs)
            perm = _derangement(n_q, seed=20269999) if (shuffle_spec and n_q > 1) else np.arange(n_q, dtype=np.int64)
            se_key = f"{key_pref}_se_{'shuf' if shuffle_spec else 'real'}"
            asc_key = f"{key_pref}_atom_{'shuf' if shuffle_spec else 'real'}"
            key_cache: dict[str, tuple[str, str] | None] = {}
            bags: list[dict[str, Any]] = []
            for qi, rec in enumerate(recs):
                smis_u: list[str] = []
                for regime in ("masked", "v4clean"):
                    forbid = v4_h2_forbid if regime == "v4clean" else None
                    eff_forbid = _record_donor_forbid(rec, forbid)
                    c_seeds, _ = filter_embargoed_smiles(
                        list(rec.get("seed_smiles", [])), eff_forbid, key_hints=rec.get("seed_mks"), key_cache=key_cache
                    )
                    c_cross, _ = filter_embargoed_cross_donors(
                        out_by_regime[regime][se_key][qi], eff_forbid, key_cache=key_cache
                    )
                    smis_u.extend(c_seeds[:4])
                    smis_u.extend(s for s, _sim, _src in c_cross[:8])
                smis_dedup = list(dict.fromkeys(smis_u))
                scans = [int(s) for s in recs[int(perm[qi])][spec_field]]
                if smis_dedup and scans:
                    bags.append({"qid": int(rec["qid"]), "spectra": scans, "smiles": smis_dedup})
            p_dir = work_dir / f"plddt_shared_{panel_tag}_{'shuf' if shuffle_spec else 'real'}"
            p_dir.mkdir(parents=True, exist_ok=True)
            sc_map = score_smiles_bags_plddt(
                su_mod, pl_mod, bags, pk_spec, p_dir, device,
                batch_queries=8, chunk_k=24, need_atom_maps=True,
            ) if bags else {}
            per_q = [
                {smi: ent["p_atom"] for smi, ent in sc_map.get(int(rec["qid"]), {}).items() if "p_atom" in ent}
                for rec in recs
            ]
            for regime in ("masked", "v4clean"):
                out_by_regime[regime][asc_key] = per_q

        _score_panel_shared(specuni, plddt_head, "z", znp_records, spectra_znp, "raw_spectra", "z", False)
        _score_panel_shared(specuni, plddt_head, "z", znp_records, spectra_znp, "raw_spectra", "z", True)
        _score_panel_shared(specuni, plddt_head, "w1", w1_c3_records, spectra_w1, "w1_spectra", "w1", False)
        _score_panel_shared(specuni, plddt_head, "w1", w1_c3_records, spectra_w1, "w1_spectra", "w1", True)
        del specuni, plddt_head
        gc.collect()
        torch.cuda.empty_cache()

        peak_vram = round(torch.cuda.max_memory_reserved() / (1024**3), 3) if device.type == "cuda" else 0.0
        out_pkl = work_dir / "donors_raw.pkl"
        with out_pkl.open("wb") as fh:
            pickle.dump({"by_regime": out_by_regime, "wall_s": round(time.monotonic() - t0, 2), "vram_gib": peak_vram}, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[gpu_retrieve DONE] saved {out_pkl} wall={time.monotonic()-t0:.1f}s vram={peak_vram} GiB", flush=True)
    print(f"[scope] {sc.report()}", flush=True)


def run_phase_cpu_donors_mcs(args: argparse.Namespace) -> None:
    """Phase 2 (`cpujob --threads 8`, ~20s CPU, 0 GPU): parallel donor graph construction + exact MCS audit."""
    work_dir = args.work_dir
    with usage.Scope() as sc:
        t0 = time.monotonic()
        with (work_dir / "donors_raw.pkl").open("rb") as fh:
            raw = pickle.load(fh)
        znp_records, npex_records, w1_c3_records = _load_panels()
        _attach_truth_smiles(znp_records, w1_c3_records)
        v4_h2_forbid = _build_v4_forbid(znp_records, npex_records)
        fh_znp = _load_fh_top2_map("z_np")
        n_workers = args.workers if args.workers > 0 else max(1, min(8, compile_cache.grant()))
        ctx = mp.get_context("forkserver")

        prebuilt: dict[str, dict[str, Any]] = {}
        mcs_summary: dict[str, dict[str, Any]] = {}

        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for regime in ("masked", "v4clean"):
                forbid_base = v4_h2_forbid if regime == "v4clean" else None
                d = raw["by_regime"][regime]
                prebuilt[regime] = {}
                mcs_summary[regime] = {}

                for panel, recs, fh_map, key_pref in (
                    ("z_np", znp_records, fh_znp, "z"),
                    ("w1_c3np", w1_c3_records, None, "w1"),
                ):
                    for ret_tag in ("Rret", "Fret"):
                        se_list = d[f"{key_pref}_se_{'real' if ret_tag == 'Rret' else 'shuf'}"]
                        asc_list = d[f"{key_pref}_atom_{'real' if ret_tag == 'Rret' else 'shuf'}"]
                        items = []
                        for qi, rec in enumerate(recs):
                            qid = int(rec["qid"])
                            if fh_map is not None:
                                f_menu = fh_map.get(qid)
                                if not f_menu:
                                    bf = str(rec.get("blind_formula") or "").strip()
                                    f_menu = [(bf, 1.0)] if bf else []
                                quotas = ([20, 12] if f_menu[1][1] >= 0.05 else [24, 8]) if len(f_menu) == 2 else ([32] if f_menu else [])
                            else:
                                bf = str(rec.get("blind_formula") or "").strip()
                                f_menu = [(bf, 1.0)] if bf else []
                                quotas = [32] if f_menu else []
                            eff_forbid = _record_donor_forbid(rec, forbid_base)
                            items.append(
                                {
                                    "qi": qi,
                                    "qid": qid,
                                    "is_heavy_500": bool(rec.get("is_heavy_500")),
                                    "truth_smiles": str(rec.get("truth_smiles", "")),
                                    "truth_formula": str(rec["truth_formula"]),
                                    "f_menu": f_menu,
                                    "quotas": quotas,
                                    "seed_smiles": rec.get("seed_smiles", []),
                                    "seed_mks": rec.get("seed_mks", []),
                                    "donor_forbid": eff_forbid,
                                    "cross_donors": se_list[qi],
                                    "atom_scores": asc_list[qi],
                                    "cos_gate": args.cos_gate,
                                    "max_donors": args.max_donors,
                                    "base_draws": args.draws_per_donor,
                                    "draws_empty": args.draws_empty,
                                    "compute_mcs": (ret_tag == "Rret"),
                                }
                            )
                        res_list = list(ex.map(_build_query_donors_and_mcs_worker, items, chunksize=4))
                        all_jobs = [j for r in res_list for j in r["jobs"]]
                        q_top0_form = [
                            (it["f_menu"][0][0] if it["f_menu"] else "")
                            for it in items
                        ]
                        prebuilt[regime][f"{panel}_{ret_tag}"] = {
                            "jobs": all_jobs,
                            "q_top0_form": q_top0_form,
                            "n_cross_used": sum(1 for r in res_list if r["has_gated_cross"]),
                            "n_distill_used": sum(1 for r in res_list if r["has_gated_distill"]),
                            "n_sd_drop": sum(r["n_sd_drop"] for r in res_list),
                            "n_cd_drop": sum(r["n_cd_drop"] for r in res_list),
                        }
                        if ret_tag == "Rret":
                            mcs_rows = [r["mcs_info"] for r in res_list if r["mcs_info"] is not None]
                            mcs_summary[regime][panel] = mcs_rows
                            # Print immediate early diagnostic summary!
                            for sl_name, filt in (("ALL", lambda x: True), ("H500", lambda x: x.get("is_heavy_500"))):
                                sub = [x for x in mcs_rows if filt(x)]
                                n_s = len(sub)
                                f_miss = sum(1 for x in sub if not x["formula_hit"])
                                f_ok = [x for x in sub if x["formula_hit"]]
                                b2_lt40 = sum(1 for x in f_ok if x["mcs_avail_frac"] < 0.40)
                                b2_gate = sum(1 for x in f_ok if x["mcs_avail_frac"] < 0.40 and x["mcs_all8_frac"] >= 0.40)
                                ge40 = [x for x in f_ok if x["mcs_avail_frac"] >= 0.40]
                                clean_ex = sum(1 for x in ge40 if x["n_clean_cores_exact"] > 0)
                                clean_tp = sum(1 for x in ge40 if x["n_clean_cores_topo"] > 0)
                                contam_ex = len(ge40) - clean_ex
                                contam_tp = len(ge40) - clean_tp
                                print(
                                    f"[early-tax] {regime:7s} {panel:7s} {sl_name:4s} (n={n_s:3d}): "
                                    f"B1_form={f_miss:2d} | B2_mcs<40={b2_lt40:3d} (gate_lost={b2_gate:2d}) | "
                                    f"ge40={len(ge40):3d} [clean_exact={clean_ex:2d}, contam_exact={contam_ex:3d}; "
                                    f"clean_topo={clean_tp:2d}, contam_topo={contam_tp:3d}]",
                                    flush=True,
                                )

        out_pkl = work_dir / "prebuilt_donors_mcs.pkl"
        with out_pkl.open("wb") as fh:
            pickle.dump(
                {
                    "prebuilt": prebuilt,
                    "mcs_summary": mcs_summary,
                    "meta": {
                        "cos_gate": args.cos_gate,
                        "max_donors": args.max_donors,
                        "draws_per_donor": args.draws_per_donor,
                        "draws_empty": args.draws_empty,
                    },
                    "wall_s": round(time.monotonic() - t0, 2),
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        (work_dir / "early_mcs_audit.json").write_text(json.dumps(mcs_summary, indent=2) + "\n")
        print(f"[cpu_donors_mcs DONE] wall={time.monotonic()-t0:.1f}s saved {out_pkl}", flush=True)
    print(f"[scope] {sc.report()}", flush=True)


@torch.inference_mode()
def _decode_arm_from_prebuilt(
    model: GraphCompletionDecoder,
    records: list[dict[str, Any]],
    sp_store: SpectrumStore,
    adduct_lut: np.ndarray,
    pol_lut: np.ndarray,
    spec_field: str,
    device: torch.device,
    pre: dict[str, Any],
    *,
    rounds: int,
    shuffle_spec: bool,
    seed: int,
) -> dict[str, Any]:
    t0 = time.monotonic()
    n_q = len(records)
    perm = _derangement(n_q, seed=20269999) if (shuffle_spec and n_q > 1) else np.arange(n_q, dtype=np.int64)
    packed_specs = [
        _load_query_scans(sp_store, adduct_lut, pol_lut, [int(s) for s in records[int(perm[i])][spec_field]])
        for i in range(n_q)
    ]

    spec_items: list[tuple[int, str]] = []
    spec_key_to_idx: dict[tuple[int, str], int] = {}
    q_top0_sidx: list[int] = []
    for qi, form0 in enumerate(pre["q_top0_form"]):
        if form0:
            k0 = (qi, form0)
            if k0 not in spec_key_to_idx:
                spec_key_to_idx[k0] = len(spec_items)
                spec_items.append(k0)
            q_top0_sidx.append(spec_key_to_idx[k0])
        else:
            q_top0_sidx.append(-1)

    jobs_meta: list[tuple[int, int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]] = []
    for qi, fi, quota, form, d_sub, n_dr in pre["jobs"]:
        sk = (qi, form)
        if sk not in spec_key_to_idx:
            spec_key_to_idx[sk] = len(spec_items)
            spec_items.append(sk)
        jobs_meta.append((qi, fi, quota, spec_key_to_idx[sk], form, d_sub, n_dr))

    n_spec = len(spec_items)
    pmz_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_mz"] for qi, _ in spec_items])).to(device)
    pnl_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_nl"] for qi, _ in spec_items])).to(device)
    pint_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_int"] for qi, _ in spec_items])).to(device)
    padd_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_adduct"] for qi, _ in spec_items])).to(device)
    pce_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_ce"] for qi, _ in spec_items])).to(device)
    phce_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_has_ce"] for qi, _ in spec_items])).to(device)
    ppol_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_pol"] for qi, _ in spec_items])).to(device)
    pmask_t = torch.from_numpy(np.stack([packed_specs[qi]["peak_mask"] for qi, _ in spec_items])).to(device)
    fvecs, pmasses = zip(*(_formula_vec_and_mass(f) for _, f in spec_items), strict=True)
    fvec_t = torch.from_numpy(np.stack(fvecs)).to(device)
    pmass_t = torch.from_numpy(np.asarray(pmasses, dtype=np.float32)).to(device)

    hq_chunks, hp_chunks, fp_chunks = [], [], []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False):
        for s0 in range(0, n_spec, 128):
            s1 = min(s0 + 128, n_spec)
            hq_b, hp_b = model.encode_spectrum(
                pmz_t[s0:s1], pnl_t[s0:s1], pint_t[s0:s1], padd_t[s0:s1],
                pce_t[s0:s1], phce_t[s0:s1], ppol_t[s0:s1], pmask_t[s0:s1],
                pmass_t[s0:s1], fvec_t[s0:s1],
            )
            hq_chunks.append(hq_b)
            hp_chunks.append(hp_b)
            fp_chunks.append(torch.sigmoid(model.fp_head(hq_b).float()).cpu().numpy())
    hq_all = torch.cat(hq_chunks, dim=0)
    hp_all = torch.cat(hp_chunks, dim=0)
    fp_all = np.concatenate(fp_chunks, axis=0)
    pred_fp_by_q = np.zeros((n_q, fp_all.shape[1]), dtype=np.float16)
    for qi, sidx in enumerate(q_top0_sidx):
        if sidx >= 0:
            pred_fp_by_q[qi] = fp_all[sidx].astype(np.float16)

    by_bucket: dict[int, list[int]] = defaultdict(list)
    for j_idx, job in enumerate(jobs_meta):
        by_bucket[_bucket_for_formula(job[4])].append(j_idx)

    unique_payloads: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str]] = []
    sig_to_uid: dict[bytes, int] = {}
    q_refs: list[list[tuple[int, int, int, float]]] = [[] for _ in range(n_q)]
    total_draws = 0
    total_completed = 0

    for bi in sorted(by_bucket.keys()):
        j_list = by_bucket[bi]
        max_dr_batch = FAST_DECODE_BUCKETS[bi][1]
        pos = 0
        batch_seq = 0
        while pos < len(j_list):
            cur_idxs: list[int] = []
            cur_dr = 0
            while pos < len(j_list):
                ji = j_list[pos]
                dr_j = jobs_meta[ji][6]
                if cur_idxs and cur_dr + dr_j > max_dr_batch:
                    break
                cur_idxs.append(ji)
                cur_dr += dr_j
                pos += 1

            sub_forms = [jobs_meta[ji][4] for ji in cur_idxs]
            sub_sidxs = [jobs_meta[ji][3] for ji in cur_idxs]
            sub_dons = [jobs_meta[ji][5] for ji in cur_idxs]
            sub_drs = [jobs_meta[ji][6] for ji in cur_idxs]

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False):
                out_g = model.sample_complete_graphs(
                    sub_forms,
                    pmz_t, pnl_t, pint_t, padd_t, pce_t, phce_t, ppol_t, pmask_t, pmass_t, fvec_t,
                    donor_subgraphs=sub_dons,
                    query_indices=sub_sidxs,
                    draws_per_job=sub_drs,
                    rounds=rounds,
                    temperatures=(0.25, 0.45, 0.70, 1.00),
                    seed=seed + bi * 100003 + batch_seq * 97,
                    precomputed_spec=(hq_all, hp_all),
                )
            batch_seq += 1

            for ji, row_g in zip(cur_idxs, out_g, strict=True):
                qi, fi, quota, _, _, _, want_d = jobs_meta[ji]
                for item in row_g[:want_d]:
                    total_draws += 1
                    if item is None:
                        continue
                    total_completed += 1
                    az, bm, chg, vals, rem_h, ht, qt, form, sc = item
                    sig = az.tobytes() + bm.tobytes() + chg.tobytes() + rem_h.tobytes()
                    uid = sig_to_uid.get(sig)
                    if uid is None:
                        uid = len(unique_payloads)
                        sig_to_uid[sig] = uid
                        unique_payloads.append((az, bm, chg, vals, rem_h, ht, qt, form))
                    q_refs[qi].append((fi, quota, uid, float(sc)))

    wall_s = time.monotonic() - t0
    print(
        f"[gpu_decode] n={n_q} shuf={shuffle_spec}: draws={total_draws:,} comp={total_completed:,} "
        f"uniq={len(unique_payloads):,} gpu={wall_s:.1f}s ({total_draws / max(wall_s, 1e-3):.1f} dr/s)",
        flush=True,
    )
    return {
        "n_queries": n_q,
        "shuffle_spec": shuffle_spec,
        "seed": seed,
        "total_draws": total_draws,
        "total_completed": total_completed,
        "n_unique_graphs": len(unique_payloads),
        "gpu_wall_s": round(wall_s, 2),
        "pred_fp_by_q": pred_fp_by_q,
        "unique_payloads": unique_payloads,
        "q_refs": q_refs,
    }


def run_phase_gpu_decode(args: argparse.Namespace) -> None:
    """Phase 3 (pure GPU decode, ZERO RDKit, parallel Numba prange)."""
    work_dir = args.work_dir
    out_dir = work_dir / f"diag_{args.regime}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    _enable_cuda_fast_math(device)
    n_threads = max(1, compile_cache.grant())
    numba.set_num_threads(n_threads)

    with usage.Scope() as sc:
        t0 = time.monotonic()
        with (work_dir / "prebuilt_donors_mcs.pkl").open("rb") as fh:
            pre_bundle = pickle.load(fh)
        pre_reg = pre_bundle["prebuilt"][args.regime]

        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        cfg = GraphCompletionConfig.from_dict(ckpt["config"])
        model = GraphCompletionDecoder(cfg).to(device).eval()
        weights = ckpt.get("ema_model", ckpt["model"])
        cleaned = {k.removeprefix("_orig_mod."): v for k, v in weights.items()}
        model.load_state_dict(cleaned, strict=True)

        sp_store = SpectrumStore(check_unsealed(DATA_ROOT / DEFAULT_SPECTRA_STORE))
        adduct_lut = _build_store_adduct_lut(sp_store)
        pol_lut = _build_store_pol_lut(sp_store)
        znp_records, _, w1_c3_records = _load_panels()

        print(f"[gpu_decode] regime={args.regime} numba_threads={n_threads} ckpt={args.ckpt.name}", flush=True)
        arms: dict[str, dict[str, Any]] = {}
        for tag, ret_tag, shuf_dec in (
            ("Rret_Rdec", "Rret", False),
            ("Rret_Fdec", "Rret", True),
            ("Fret_Rdec", "Fret", False),
            ("Fret_Fdec", "Fret", True),
        ):
            arms[f"z_np_{tag}"] = _decode_arm_from_prebuilt(
                model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device,
                pre_reg[f"z_np_{ret_tag}"], rounds=args.rounds, shuffle_spec=shuf_dec, seed=args.seed,
            )
        for tag, ret_tag, shuf_dec in (
            ("Rret_Rdec", "Rret", False),
            ("Rret_Fdec", "Rret", True),
            ("Fret_Rdec", "Fret", False),
            ("Fret_Fdec", "Fret", True),
        ):
            arms[f"w1_c3np_{tag}"] = _decode_arm_from_prebuilt(
                model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device,
                pre_reg[f"w1_c3np_{ret_tag}"], rounds=args.rounds, shuffle_spec=shuf_dec, seed=args.seed + 101,
            )

        peak_vram = round(torch.cuda.max_memory_reserved() / (1024**3), 3) if device.type == "cuda" else 0.0
        bundle = {
            "meta": {
                **pre_bundle["meta"],
                "ckpt": str(args.ckpt),
                "regime": args.regime,
                "rounds": args.rounds,
                "seed": args.seed,
                "gpu_decode_wall_s": round(time.monotonic() - t0, 2),
                "gpu_decode_peak_vram_gib": peak_vram,
            },
            "mcs_per_panel": pre_bundle["mcs_summary"][args.regime],
            "arms": arms,
        }
        out_pkl = out_dir / "diag_phase_a.pkl"
        with out_pkl.open("wb") as fh:
            pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"[gpu_decode DONE] regime={args.regime} wall={bundle['meta']['gpu_decode_wall_s']}s "
            f"vram={peak_vram} GiB saved {out_pkl}",
            flush=True,
        )
    print(f"[scope] {sc.report()}", flush=True)


def run_phase_cpu_render(args: argparse.Namespace) -> None:
    out_dir = args.work_dir / f"diag_{args.regime}"
    in_pkl = out_dir / "diag_phase_a.pkl"
    with usage.Scope() as scope:
        t0 = time.monotonic()
        with in_pkl.open("rb") as fh:
            bundle = pickle.load(fh)
        znp_records, _, w1_c3_records = _load_panels()
        n_workers = args.workers if args.workers > 0 else max(1, min(8, compile_cache.grant()))

        global_payloads: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str]] = []
        sig_to_gid: dict[bytes, int] = {}
        arm_uid_to_gid: dict[str, list[int]] = {}
        for aname, adata in bundle["arms"].items():
            mapping: list[int] = []
            for p in adata["unique_payloads"]:
                az, bm, chg, vals, rem_h, ht, qt, form = p
                sig = az.tobytes() + bm.tobytes() + chg.tobytes() + rem_h.tobytes()
                gid = sig_to_gid.get(sig)
                if gid is None:
                    gid = len(global_payloads)
                    sig_to_gid[sig] = gid
                    global_payloads.append(p)
                mapping.append(gid)
            arm_uid_to_gid[aname] = mapping

        print(f"[cpu_render] regime={args.regime} rendering {len(global_payloads):,} unique graphs on {n_workers} CPUs...", flush=True)
        indexed = list(enumerate(global_payloads))
        chunks = [indexed[i : i + 128] for i in range(0, len(indexed), 128)]
        rendered: dict[int, tuple[str, str, str, np.ndarray]] = {}
        ctx = mp.get_context("forkserver")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for res_c in ex.map(_render_payload_chunk, chunks):
                for gid, smi, ik14, mk, fp_b in res_c:
                    rendered[gid] = (smi, ik14, mk, np.frombuffer(fp_b, dtype=np.uint8).copy())

        mk_store: MetricKeys | None = None
        with contextlib.suppress(Exception):
            mk_store = MetricKeys()
        seed_mk_cache: dict[str, str] = {}
        seed_fp_cache: dict[str, np.ndarray] = {}
        all_seed_smis = [s for r in (*znp_records, *w1_c3_records) for s in r.get("seed_smiles", [])]
        _resolve_mkeys_and_fps(all_seed_smis, seed_mk_cache, seed_fp_cache, mk_store, workers=n_workers)

        arms_rendered: dict[str, Any] = {}
        for aname, adata in bundle["arms"].items():
            recs = znp_records if aname.startswith("z_np") else w1_c3_records
            uid2gid = arm_uid_to_gid[aname]
            pred_fp = adata["pred_fp_by_q"].astype(np.float32)

            dedup_by_q: list[dict[int, tuple[int, dict[str, tuple[str, float, int]]]]] = []
            pre_cap_hits: list[int] = []
            total_valid = 0
            for qi, rec in enumerate(recs):
                qid = int(rec["qid"])
                tkey = str(rec["truth_key"])
                excl = set(rec.get("seed_mks", []))
                for ss in rec.get("seed_smiles", []):
                    ms = seed_mk_cache.get(ss)
                    if ms:
                        excl.add(ms)
                by_fi_mk: dict[int, tuple[int, dict[str, tuple[str, float, int]]]] = {}
                all_mks: set[str] = set()
                fp_q = pred_fp[qi]
                for fi, quota, uid, sc in adata["q_refs"][qi]:
                    smi, ik14, mk, fp_arr = rendered[uid2gid[uid]]
                    if not (smi and ik14):
                        continue
                    total_valid += 1
                    if not mk or mk in excl:
                        continue
                    all_mks.add(mk)
                    if fi not in by_fi_mk:
                        by_fi_mk[fi] = (quota, {})
                    d_mk = by_fi_mk[fi][1]
                    sc_nat = float(sc) + 1.5 * _soft_fp_tanimoto(fp_q, fp_arr)
                    prev = d_mk.get(mk)
                    if prev is None:
                        d_mk[mk] = (smi, sc_nat, 1)
                    else:
                        d_mk[mk] = (prev[0] if prev[1] >= sc_nat else smi, max(prev[1], sc_nat), prev[2] + 1)
                if tkey in all_mks:
                    pre_cap_hits.append(qid)
                dedup_by_q.append(by_fi_mk)

            arms_rendered[aname] = {
                "meta": {k: v for k, v in adata.items() if k not in ("pred_fp_by_q", "unique_payloads", "q_refs")},
                "total_valid": total_valid,
                "validity_rate": round(total_valid / max(int(adata["total_draws"]), 1), 5),
                "raw_hits_pre_cap": len(pre_cap_hits),
                "pre_cap_hit_qids": pre_cap_hits,
                "dedup_by_q": dedup_by_q,
            }
            print(f"[cpu_render] {args.regime:7s} {aname:20s} valid={total_valid:,} pre_cap={len(pre_cap_hits):2d}", flush=True)

        out_b = {
            "meta": bundle["meta"],
            "seed_mk_cache": seed_mk_cache,
            "arms": arms_rendered,
            "mcs_per_panel": bundle["mcs_per_panel"],
            "cpu_wall_s": round(time.monotonic() - t0, 2),
        }
        out_pkl = out_dir / "diag_phase_b.pkl"
        with out_pkl.open("wb") as fh:
            pickle.dump(out_b, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[cpu_render DONE] wall={out_b['cpu_wall_s']}s saved {out_pkl}", flush=True)
    print(f"[scope] {scope.report()}", flush=True)


def _summarize_4bucket(
    mcs_rows: list[dict[str, Any]],
    pre_cap_hits: set[int],
    hits_32: set[int],
    hits_25: set[int],
    nat_hits_32: set[int],
    *,
    heavy_only: bool = False,
) -> dict[str, Any]:
    rows = [r for r in mcs_rows if (not heavy_only or r.get("is_heavy_500"))]
    n_tot = len(rows)
    n_hit32 = n_hit25 = n_nat32 = b4_rerank32 = b1_formula = 0
    b2_no_compat_40 = b2_gated_out_compat = b3_decode_miss = 0
    b3a_all_cores_contaminated = b3a_topo_contaminated = 0
    b3b_clean_exact_provided = b3b_clean_exact_ge40 = 0
    b3_mcs_50 = b3_mcs_70 = hit_clean_exact = hit_contaminated_only = 0
    wrong_bonds_b3: list[int] = []

    for r in rows:
        qid = int(r["qid"])
        in_pre = qid in pre_cap_hits
        in_32 = qid in hits_32
        if qid in nat_hits_32:
            n_nat32 += 1
        if qid in hits_25:
            n_hit25 += 1
        if in_32:
            n_hit32 += 1
            if r.get("n_clean_cores_exact", 0) > 0:
                hit_clean_exact += 1
            else:
                hit_contaminated_only += 1
            continue
        if in_pre:
            b4_rerank32 += 1
            continue
        if not r.get("formula_hit", False):
            b1_formula += 1
            continue
        mcs_av = float(r.get("mcs_avail_frac", 0.0))
        mcs_all8 = float(r.get("mcs_all8_frac", 0.0))
        if mcs_av < 0.40:
            b2_no_compat_40 += 1
            if mcs_all8 >= 0.40:
                b2_gated_out_compat += 1
            continue
        b3_decode_miss += 1
        if mcs_av >= 0.50:
            b3_mcs_50 += 1
        if mcs_av >= 0.70:
            b3_mcs_70 += 1
        if r.get("n_clean_cores_exact", 0) == 0:
            b3a_all_cores_contaminated += 1
        else:
            b3b_clean_exact_provided += 1
            if float(r.get("max_clean_exact_frac", 0.0)) >= 0.40:
                b3b_clean_exact_ge40 += 1
        if r.get("n_clean_cores_topo", 0) == 0:
            b3a_topo_contaminated += 1
        wb = r.get("min_wrong_bonds_in_core")
        if wb is not None:
            wrong_bonds_b3.append(int(wb))

    b4_rerank25 = sum(1 for r in rows if int(r["qid"]) in pre_cap_hits and int(r["qid"]) not in hits_25)
    assert n_hit32 + b4_rerank32 + b1_formula + b2_no_compat_40 + b3_decode_miss == n_tot
    return {
        "n_total": n_tot,
        "hits_specuni_32": n_hit32,
        "hits_specuni_25": n_hit25,
        "hits_native_32": n_nat32,
        "hits_pre_cap": n_hit32 + b4_rerank32,
        "hit_had_clean_exact_core": hit_clean_exact,
        "hit_had_no_clean_core": hit_contaminated_only,
        "misses_total_at32": n_tot - n_hit32,
        "bucket1_formula_miss": b1_formula,
        "bucket2_compat_core_miss_lt40": b2_no_compat_40,
        "bucket2_lost_to_cos_gate_070": b2_gated_out_compat,
        "bucket3_decode_miss_ge40": b3_decode_miss,
        "bucket3_mcs_ge50": b3_mcs_50,
        "bucket3_mcs_ge70": b3_mcs_70,
        "bucket3a_zero_clean_exact_core_provided": b3a_all_cores_contaminated,
        "bucket3a_zero_clean_topo_core_provided": b3a_topo_contaminated,
        "bucket3b_clean_exact_core_provided": b3b_clean_exact_provided,
        "bucket3b_clean_exact_core_ge40_provided": b3b_clean_exact_ge40,
        "bucket3_median_min_wrong_bonds": round(float(np.median(wrong_bonds_b3)), 1) if wrong_bonds_b3 else 0.0,
        "bucket4_rerank_cap_miss_at32": b4_rerank32,
        "bucket4_rerank_cap_miss_at25": b4_rerank25,
    }


def run_phase_gpu_rerank(args: argparse.Namespace) -> None:
    out_dir = args.work_dir / f"diag_{args.regime}"
    in_pkl = out_dir / "diag_phase_b.pkl"
    out_json = args.out if args.out is not None else (args.work_dir / f"stage1_diag_{args.regime}.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    _enable_cuda_fast_math(device)

    with usage.Scope() as sc:
        t0 = time.monotonic()
        with in_pkl.open("rb") as fh:
            bdata = pickle.load(fh)

        sp_store = SpectrumStore(check_unsealed(DATA_ROOT / DEFAULT_SPECTRA_STORE))
        znp_records, _, w1_c3_records = _load_panels()
        seed_mk_cache: dict[str, str] = bdata["seed_mk_cache"]

        scan_ids_z = sorted({int(s) for r in znp_records for s in r["raw_spectra"]})
        spectra_znp = PackedSpectra.build(sp_store, ids=np.asarray(scan_ids_z, dtype=np.int64), max_peaks=128)
        spectra_w1 = PackedSpectra.load(check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed/spectra"))
        specuni = load_frozen_specuni(DATA_ROOT / DEFAULT_SPECUNI_CKPT, device)
        plddt_head, _ = load_plddt_head(DATA_ROOT / DEFAULT_PLDDT_CKPT, device)

        def _cap_and_score(
            recs: list[dict[str, Any]],
            dedup_by_q: list[dict[int, tuple[int, dict[str, tuple[str, float, int]]]]],
            su_by_qid: dict[int, dict[str, dict]],
            use_specuni: bool,
        ) -> dict[str, Any]:
            h8, h16, h25, h32, hh32 = [], [], [], [], []
            for qi, rec in enumerate(recs):
                qid = int(rec["qid"])
                tkey = str(rec["truth_key"])
                excl = set(rec.get("seed_mks", []))
                for ss in rec.get("seed_smiles", []):
                    ms = seed_mk_cache.get(ss)
                    if ms:
                        excl.add(ms)
                su_q = su_by_qid.get(qid, {}) if use_specuni else {}
                final_props: list[tuple[str, str, float]] = []
                seen_mk: set[str] = set(excl)
                for fi in sorted(dedup_by_q[qi].keys()):
                    quota, d_mk = dedup_by_q[qi][fi]
                    if use_specuni and su_q:
                        def _kf(kv, _su=su_q):
                            smi_k, sc_k, cnt_k = kv[1]
                            st_k = _su.get(smi_k)
                            if st_k is not None and np.isfinite(st_k["ll_fwd"]):
                                return -(float(st_k["ll_fwd"]) + 0.15 * float(st_k["mol_score"]))
                            return -(sc_k + 0.15 * np.log1p(cnt_k) - 100.0)
                        ranked = sorted(d_mk.items(), key=_kf)
                    else:
                        ranked = sorted(d_mk.items(), key=lambda kv: -(kv[1][1] + 0.15 * np.log1p(kv[1][2])))
                    added = 0
                    for mk, (smi, sc_v, _cnt) in ranked:
                        if mk in seen_mk:
                            continue
                        seen_mk.add(mk)
                        final_props.append((mk, smi, float(sc_v)))
                        added += 1
                        if added >= quota or len(final_props) >= 32:
                            break
                final_props = final_props[:32]
                if tkey in {x[0] for x in final_props[:8]}:
                    h8.append(qid)
                if tkey in {x[0] for x in final_props[:16]}:
                    h16.append(qid)
                if tkey in {x[0] for x in final_props[:25]}:
                    h25.append(qid)
                if tkey in {x[0] for x in final_props[:32]}:
                    h32.append(qid)
                    if rec.get("is_heavy_500"):
                        hh32.append(qid)
            return {
                "hits_8": len(h8),
                "hits_16": len(h16),
                "hits_25": len(h25),
                "hits_32": len(h32),
                "heavy_hits_32": len(hh32),
                "hit_qids_25": h25,
                "hit_qids_32": h32,
                "heavy_hit_qids_32": hh32,
            }

        def _run_su(
            aname: str,
            adata: dict[str, Any],
            recs: list[dict[str, Any]],
            spec_field: str,
            pk_spec: PackedSpectra,
            p_use: np.ndarray,
            tag: str,
        ) -> dict[int, dict[str, dict]]:
            bags = []
            for qi, rec in enumerate(recs):
                cand_smis = list(
                    dict.fromkeys(
                        smi for _, d_mk in adata["dedup_by_q"][qi].values() for smi, _sc, _cnt in d_mk.values()
                    )
                )
                scans = [int(s) for s in recs[int(p_use[qi])][spec_field]]
                if cand_smis and scans:
                    bags.append({"qid": int(rec["qid"]), "spectra": scans, "smiles": cand_smis})
            if not bags:
                return {}
            rr_dir = out_dir / f"rr_{aname}_{tag}"
            rr_dir.mkdir(parents=True, exist_ok=True)
            return score_smiles_bags_plddt(
                specuni, plddt_head, bags, pk_spec, rr_dir, device,
                batch_queries=4, chunk_k=32, need_atom_maps=False,
            )

        results_2x2: dict[str, Any] = {}
        for aname, adata in bdata["arms"].items():
            is_z = aname.startswith("z_np")
            recs = znp_records if is_z else w1_c3_records
            spec_field = "raw_spectra" if is_z else "w1_spectra"
            pk_spec = spectra_znp if is_z else spectra_w1
            shuf_dec = bool(adata["meta"]["shuffle_spec"])
            n_q = len(recs)
            id_perm = np.arange(n_q, dtype=np.int64)
            perm = _derangement(n_q, seed=20269999) if (shuf_dec and n_q > 1) else id_perm

            su_dec = _run_su(aname, adata, recs, spec_field, pk_spec, perm if shuf_dec else id_perm, "dec")
            su_right = su_dec if not shuf_dec else _run_su(aname, adata, recs, spec_field, pk_spec, id_perm, "right")

            nat_m = _cap_and_score(recs, adata["dedup_by_q"], {}, use_specuni=False)
            rr_dec_m = _cap_and_score(recs, adata["dedup_by_q"], su_dec, use_specuni=bool(su_dec))
            rr_right_m = _cap_and_score(recs, adata["dedup_by_q"], su_right, use_specuni=bool(su_right))

            results_2x2[aname] = {
                "total_draws": adata["meta"]["total_draws"],
                "validity_rate": adata["validity_rate"],
                "raw_hits_pre_cap": adata["raw_hits_pre_cap"],
                "pre_cap_hit_qids": adata["pre_cap_hit_qids"],
                "native": nat_m,
                "specuni_dec_spec": rr_dec_m,
                "specuni_right_spec": rr_right_m,
            }
            print(
                f"[diag 2x2] {args.regime:7s} {aname:20s} pre={adata['raw_hits_pre_cap']:2d} "
                f"nat@32={nat_m['hits_32']:2d} (H={nat_m['heavy_hits_32']:2d}) "
                f"su_dec@32={rr_dec_m['hits_32']:2d} (H={rr_dec_m['heavy_hits_32']:2d}) "
                f"su_right@32={rr_right_m['hits_32']:2d} (@25={rr_right_m['hits_25']:2d})",
                flush=True,
            )

        taxonomy: dict[str, Any] = {}
        for pname in ("z_np", "w1_c3np"):
            rr_arm = results_2x2[f"{pname}_Rret_Rdec"]
            pre_set = set(rr_arm["pre_cap_hit_qids"])
            h32_set = set(rr_arm["specuni_dec_spec"]["hit_qids_32"])
            h25_set = set(rr_arm["specuni_dec_spec"]["hit_qids_25"])
            nat32_set = set(rr_arm["native"]["hit_qids_32"])
            mcs_rows = bdata["mcs_per_panel"][pname]
            taxonomy[pname] = {
                "all": _summarize_4bucket(mcs_rows, pre_set, h32_set, h25_set, nat32_set, heavy_only=False),
                "heavy_500": _summarize_4bucket(mcs_rows, pre_set, h32_set, h25_set, nat32_set, heavy_only=True),
            }
            print(f"[taxonomy {args.regime} {pname} ALL] {json.dumps(taxonomy[pname]['all'])}", flush=True)
            print(f"[taxonomy {args.regime} {pname} H500] {json.dumps(taxonomy[pname]['heavy_500'])}", flush=True)

        report = {
            **bdata["meta"],
            "cpu_wall_s": bdata["cpu_wall_s"],
            "rerank_wall_s": round(time.monotonic() - t0, 2),
            "matrix_2x2": results_2x2,
            "taxonomy_4bucket": taxonomy,
        }
        out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[diag rerank DONE] saved {out_json}", flush=True)
    print(f"[scope] {sc.report()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        choices=("gpu_retrieve", "cpu_donors_mcs", "gpu_decode", "cpu_render", "gpu_rerank"),
        required=True,
    )
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=DATA_ROOT / "runs/specworld/gc_real_distill_v3/best.pt")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--regime", choices=("v4clean", "masked"), default="masked")
    ap.add_argument("--cos-gate", type=float, default=0.70)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--draws-empty", type=int, default=32)
    ap.add_argument("--draws-per-donor", type=int, default=8)
    ap.add_argument("--max-donors", type=int, default=12)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    if args.phase == "gpu_retrieve":
        run_phase_gpu_retrieve(args)
    elif args.phase == "cpu_donors_mcs":
        run_phase_cpu_donors_mcs(args)
    elif args.phase == "gpu_decode":
        run_phase_gpu_decode(args)
    elif args.phase == "cpu_render":
        run_phase_cpu_render(args)
    else:
        run_phase_gpu_rerank(args)


if __name__ == "__main__":
    main()
