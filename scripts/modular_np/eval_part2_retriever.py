"""Encode `ModularNPIndex` donors into `DonorEmbeddingBank` on GPU and run strict Part-2 GO-Gate evals.

Measures (ALL strictly blind, tautomer-safe, hydrolysis-parent-safe, ZERO H2/NIST/pc_sids):
  - Gate 1 (Free-Donor Recall@16/@32/@64/@128 + Formula-Constrained Core Recall@1/@4):
      * `z_np` L1 modular free cores (baseline `SpecEmbed-v2` was 0/12!) & L2 modular halves (was 1/36!)
      * `W1 C3/np` L1 modular free cores & L2 modular halves
      * `envnp_250` L1 modular free cores & L2 modular halves
  - Gate 2 (End-to-End Strictly Blind Assembly Hit Rate at <= 32 unique proposals):
      * `envnp_250` (all & >= 500 Da), `W1 C3/np` (all & >= 500 Da), `z_np` (all & >= 500 Da)
      * Both `v4_clean=True` (strictly V4-clean 95,539-key embargo) AND masked-truth `v4_clean=False`
  - Gate 3 (Latency): GPU query encode + GPU bank top-128 + 4-CPU parallel assembly (`min / 400q`).

Run via `mlq submit --priority 2` + `scripts/host/gpuscope --mem 10G --vram 6`.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/corpus/spectra_store").exists() else ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import compile_cache, usage  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.cache import FingerprintCache  # noqa: E402
from casmi.chem import _morgan_chunk, formula_mass, metric_key, pack_morgan, parse_formula  # noqa: E402
from casmi.generate.donor_retriever import (  # noqa: E402
    ConjugateDonorRetriever,
    DonorEmbeddingBank,
    load_donor_retriever,
    pack_query_scans_for_retriever,
)
from casmi.generate.modular_np import (  # noqa: E402
    _DELTA_TO_PATHS,
    ModularNPConfig,
    ModularNPIndex,
    assemble_query,
    compute_role_mask,
    enumerate_tailoring_products,
    finalize_batch_candidates,
    formula_to_vec,
    vec_sub,
    vec_to_hill,
)
from casmi.writer.specgen import DEFAULT_WPACK  # noqa: E402
from scripts.modular_np.eval_part1_baseline import _compute_or_load_fh_preds, _load_panels  # noqa: E402

RDLogger.DisableLog("rdApp.*")

WPACK_DIR = DATA_ROOT / DEFAULT_WPACK


def _featurize_missing_donors(
    args: tuple[list[tuple[int, str, bool]],],
) -> list[tuple[int, bytes | None, int]]:
    """Worker: compute missing Morgan2-2048 packed uint8[256] + role_mask for donors."""
    RDLogger.DisableLog("rdApp.*")
    (items,) = args
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out: list[tuple[int, bytes | None, int]] = []
    for idx, smi, need_fp in items:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append((idx, None, 0))
            continue
        rmask = compute_role_mask(mol)
        fp_b: bytes | None = None
        if need_fp:
            arr = gen.GetFingerprintAsNumPy(mol)
            fp_b = np.packbits(arr.astype(np.uint8)).tobytes()
        out.append((idx, fp_b, rmask))
    return out


def build_donor_embedding_bank(
    index: ModularNPIndex,
    model: ConjugateDonorRetriever,
    device: torch.device,
    *,
    workers: int = 4,
    cache_dir: Path | None = None,
    feat_memo: dict[str, tuple[np.ndarray, int]] | None = None,
) -> DonorEmbeddingBank:
    """Encode every donor in `index.mass_sorted_records` into a mass-sorted FP16 `DonorEmbeddingBank`."""
    if cache_dir is not None and (cache_dir / "embeddings_fp16.npy").is_file():
        return DonorEmbeddingBank.load(cache_dir)

    t0 = time.perf_counter()
    recs = index.mass_sorted_records
    n = len(recs)
    smis = [r.smiles for r in recs]
    keys = [r.metric_key or r.ik14 for r in recs]
    masses = np.asarray([r.mass for r in recs], dtype=np.float64)
    fvs = np.asarray([r.formula_vec for r in recs], dtype=np.int16)

    fp_arr = np.zeros((n, 256), dtype=np.uint8)
    role_arr = np.zeros(n, dtype=np.int32)
    has_fp = np.zeros(n, dtype=np.bool_)
    has_role = np.zeros(n, dtype=np.bool_)

    if feat_memo:
        for i, s in enumerate(smis):
            cached = feat_memo.get(s)
            if cached is not None:
                fp_arr[i] = cached[0]
                role_arr[i] = cached[1]
                has_fp[i] = True
                has_role[i] = True

    # 1. Read precomputed Morgan2-2048 fingerprints from shared cache for uncached rows
    need_fp_smis = list(dict.fromkeys(smis[i] for i in range(n) if not has_fp[i]))
    if need_fp_smis:
        mc = FingerprintCache(DATA_ROOT / "data/cache/rdkit-2026.03.3/morgan2-2048", _morgan_chunk, val_dtype=None)
        idx_arr, _, off_arr = mc.arrays()
        found = mc.found(pl.Series("smiles", need_fp_smis, dtype=pl.String))
        f_rows = found["row"].to_numpy().astype(np.int64)
        f_smis = found["smiles"].to_list()
        smi_to_fp: dict[str, np.ndarray] = {}
        for c0 in range(0, len(f_rows), 32768):
            c1 = min(c0 + 32768, len(f_rows))
            p_u8 = pack_morgan(idx_arr, off_arr, f_rows[c0:c1]).view(np.uint8).copy()
            for j, s in enumerate(f_smis[c0:c1]):
                smi_to_fp[s] = p_u8[j]
        del idx_arr, off_arr, found, f_rows, f_smis, mc
        gc.collect()
        for i, s in enumerate(smis):
            if not has_fp[i]:
                fpv = smi_to_fp.get(s)
                if fpv is not None:
                    fp_arr[i] = fpv
                    has_fp[i] = True
        del smi_to_fp
    n_cached = int(has_fp.sum())

    # 2. Fast role_mask from cache (`role_sites_11c0c43a7547`) + parallel RDKit ONLY for missing FPs/roles
    rs_dir = DATA_ROOT / "data/cache/rdkit-2026.03.3/role_sites_11c0c43a7547"
    rs_files = sorted(rs_dir.glob("*.parquet")) if rs_dir.is_dir() else []
    if rs_files and not bool(has_role.all()):
        rs_df = pl.read_parquet(rs_files[0], columns=["task", "sites"]).filter(pl.col("sites").list.len() > 0)
        role_bit_map = {
            "acid": 1 << 0,
            "amine": 1 << 1,
            "amine_pri": 1 << 1,
            "amine_sec": 1 << 1,
            "oh": 1 << 2,
            "alcohol": 1 << 2,
            "phenol": (1 << 3) | (1 << 2),
            "glycosyl": 1 << 4,
            "hemiacetal": 1 << 4,
            "act_arom": 1 << 5,
            "amide_nh": 1 << 6,
        }
        smi_role_map: dict[str, int] = {}
        for task_str in rs_df["task"].to_list():
            if "\t" not in task_str:
                continue
            rname, smi_r = task_str.split("\t", 1)
            bit = role_bit_map.get(rname, 0)
            if bit:
                smi_role_map[smi_r] = smi_role_map.get(smi_r, 0) | bit
        for i, s in enumerate(smis):
            if not has_role[i]:
                rm = smi_role_map.get(s)
                if rm is not None:
                    role_arr[i] = rm
                    has_role[i] = True
        del rs_df, smi_role_map

    todo = [(i, smis[i], not bool(has_fp[i])) for i in range(n) if (not has_fp[i] or not has_role[i])]
    print(
        f"[Bank] donors={n:,} | fp_cached={n_cached:,} | role_cached={int(has_role.sum()):,} | "
        f"rdkit_todo={len(todo):,} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    if todo:
        chunks = [todo[i : i + 4096] for i in range(0, len(todo), 4096)]
        mp_ctx = multiprocessing.get_context("forkserver")
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
            for res in ex.map(_featurize_missing_donors, [(ch,) for ch in chunks]):
                for idx_r, fp_b, rmask in res:
                    if fp_b is not None:
                        fp_arr[idx_r] = np.frombuffer(fp_b, dtype=np.uint8)
                    role_arr[idx_r] = rmask

    if feat_memo is not None:
        for i, s in enumerate(smis):
            if s not in feat_memo:
                feat_memo[s] = (fp_arr[i].copy(), int(role_arr[i]))

    # 3. GPU batch encode all donors in bf16 -> FP16 (< 2s on 5090!)
    t_gpu = time.perf_counter()
    model.eval()
    emb_fp16 = np.empty((n, model.cfg.d_model), dtype=np.float16)
    bs = 8192
    with torch.inference_mode():
        for s in range(0, n, bs):
            e = min(s + bs, n)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.mol_enc(
                    torch.from_numpy(fp_arr[s:e]).to(device, non_blocking=True),
                    torch.from_numpy(fvs[s:e]).to(device, non_blocking=True),
                    torch.from_numpy(masses[s:e].astype(np.float32)).to(device, non_blocking=True),
                    torch.from_numpy(role_arr[s:e]).to(device, non_blocking=True),
                )
            emb_fp16[s:e] = out.detach().cpu().to(torch.float16).numpy()
    print(
        f"[Bank] GPU encoded {n:,} donors in {time.perf_counter() - t_gpu:.2f}s (total {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    bank = DonorEmbeddingBank(keys=keys, masses=masses, embeddings_fp16=emb_fp16, role_masks=role_arr)
    if cache_dir is not None:
        bank.save(cache_dir)
    return bank


def _hydrolyze_smiles_1cut(smiles: str) -> list[tuple[str, str]]:
    """Return 1-cut amide/ester/acetal hydrolyzed ``(e_smiles, n_smiles)`` pairs for a molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    Chem.RemoveStereochemistry(mol)
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    # Acyclic amide: [CX3](=O)-[NX3;!$([N]C=O)] or imide [CX3](=O)-[NX3]
    p_amide = Chem.MolFromSmarts("[CX3;R0](=[OX1])!@[NX3]")
    p_ester = Chem.MolFromSmarts("[CX3;R0](=[OX1])!@[OX2;H0][#6]")
    p_acetal = Chem.MolFromSmarts("[CX4;R]([OX2;R])!@[OX2;H0][#6]")

    for kind, patt in (("amide", p_amide), ("ester", p_ester), ("acetal", p_acetal)):
        for m in mol.GetSubstructMatches(patt):
            a_c = m[0]
            a_het = m[2] if kind in ("amide", "ester") else m[2]
            bond = mol.GetBondBetweenAtoms(a_c, a_het)
            if bond is None or bond.IsInRing():
                continue
            rw = Chem.RWMol(mol)
            rw.RemoveBond(a_c, a_het)
            # Add -OH to electrophile carbon a_c
            oh_idx = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(a_c, oh_idx, Chem.BondType.SINGLE)
            try:
                frag_mol = rw.GetMol()
                Chem.SanitizeMol(frag_mol)
                frags = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=True)
            except Exception:
                continue
            if len(frags) != 2:
                continue
            # Identify which fragment got the new OH (electrophile) vs nucleophile
            f_atom_sets = Chem.GetMolFrags(frag_mol, asMols=False)
            e_idx = 0 if oh_idx in f_atom_sets[0] else 1
            n_idx = 1 - e_idx
            es = Chem.MolToSmiles(frags[e_idx], isomericSmiles=False, canonical=True)
            ns = Chem.MolToSmiles(frags[n_idx], isomericSmiles=False, canonical=True)
            if (es, ns) not in seen:
                seen.add((es, ns))
                out.append((es, ns))
    return out


def _identify_modular_ground_truth(
    items: list[dict],
    index: ModularNPIndex,
    hyd_map: dict[str, list[tuple[str, str]]],
) -> dict[int, dict]:
    """Identify true present L1 free cores and L2 `(E, N)` pairs for every query in `items`.

    Uses exact substructure pre-filtering (`mol_T.HasSubstructMatch(mol_C)`) before
    `enumerate_tailoring_products` — 100% necessary for attachment and ~1000x faster.
    """
    gt: dict[int, dict] = {}
    for it in items:
        qid = it["qid"]
        tmk = it["metric_key"]
        tf = it["formula"]
        excl = {tmk, it["key"]}
        excl_fms = frozenset({tf}) if tf else None
        t_vec = formula_to_vec(tf)
        mol_t = Chem.MolFromSmiles(it["smiles"]) if it["smiles"] else None
        if mol_t is not None:
            Chem.RemoveStereochemistry(mol_t)
        l1_cores: dict[str, str] = {}  # core_mk -> core_formula
        if t_vec is not None and mol_t is not None:
            for dv, paths in _DELTA_TO_PATHS.items():
                cv = vec_sub(t_vec, dv)
                if cv is None:
                    continue
                cf = vec_to_hill(cv)
                if cf is None:
                    continue
                cands = index.lookup_formula(cf, exclude_ik14s=excl, exclude_formulas=excl_fms, limit=96)
                if not cands:
                    continue
                for rec in cands:
                    if rec.is_hydro_part or rec.mass < 90.0:
                        continue
                    bkey = index.bank_key(rec)
                    if bkey in l1_cores:
                        continue
                    mol_c = Chem.MolFromSmiles(rec.smiles)
                    if mol_c is None:
                        continue
                    Chem.RemoveStereochemistry(mol_c)
                    if not mol_t.HasSubstructMatch(mol_c):
                        continue
                    cmk = index.get_metric_key(rec)
                    if cmk in l1_cores:
                        continue
                    for blks in paths[:2]:
                        prods = enumerate_tailoring_products(
                            rec.smiles, blks, tf, allow_c_glycoside=True, max_products=10
                        )
                        if any(mk == tmk for _, mk, _ in prods):
                            l1_cores[cmk] = cf
                            break

        # L2 pairs
        l2_pairs: list[tuple[str, str, str, str]] = []  # (e_mk, n_mk, e_f, n_f)
        raw_cuts = hyd_map.get(it["smiles"])
        if raw_cuts is None and it["smiles"]:
            raw_cuts = _hydrolyze_smiles_1cut(it["smiles"])
        seen_en: set[tuple[str, str]] = set()
        for es, ns in (raw_cuts or ()):
            emk = metric_key(es)
            nmk = metric_key(ns)
            if not emk or not nmk or (emk, nmk) in seen_en:
                continue
            r_e = index.by_ik14.get(emk)
            r_n = index.by_ik14.get(nmk)
            if r_e is None or r_n is None:
                continue
            if index.is_excluded(r_e, excl) or index.is_excluded(r_n, excl):
                continue
            seen_en.add((emk, nmk))
            l2_pairs.append((emk, nmk, r_e.formula, r_n.formula))

        gt[qid] = {"l1_cores": l1_cores, "l2_pairs": l2_pairs}
    return gt


@torch.inference_mode()
def _batch_encode_and_retrieve_gpu(
    items: list[dict],
    panel_name: str,
    fh_preds: dict[tuple[str, int], list[tuple[str, float]]],
    model: ConjugateDonorRetriever,
    bank: DonorEmbeddingBank,
    index: ModularNPIndex,
    device: torch.device,
    *,
    mode: str = "blind",
    top_k: int = 128,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]], dict[int, list[tuple[str, float]]], dict[int, list[tuple[str, float]]], float]:
    """Batch-encode query bags on GPU and retrieve top-K `(elec, nuc)` donors via GPU matmul (< 0.5s!)."""
    t0 = time.perf_counter()
    n_q = len(items)
    max_p = model.cfg.max_peaks
    p_mz = np.zeros((n_q, max_p), dtype=np.float32)
    p_nl = np.zeros((n_q, max_p), dtype=np.float32)
    p_int = np.zeros((n_q, max_p), dtype=np.float32)
    p_pol = np.zeros((n_q, max_p), dtype=np.int64)
    p_mask = np.zeros((n_q, max_p), dtype=np.bool_)
    nm_arr = np.zeros(n_q, dtype=np.float32)
    max_masses = np.zeros(n_q, dtype=np.float64)

    for i, it in enumerate(items):
        qid = it["qid"]
        if mode == "oracle":
            t_mass = float(it["mass"])
        else:
            preds = fh_preds.get((panel_name, qid), [])
            if preds:
                t_mass = max(float(formula_mass(parse_formula(fm) or {})) for fm, _ in preds[:3])
            else:
                t_mass = max(
                    (float(s.precursor_mz) - 1.007276 if s.polarity > 0 else float(s.precursor_mz) + 1.007276)
                    for s in it["scans"]
                ) if it["scans"] else 0.0
        packed = pack_query_scans_for_retriever(it["scans"], t_mass, max_peaks=max_p)
        p_mz[i] = packed["p_mz"]
        p_nl[i] = packed["p_nl"]
        p_int[i] = packed["p_int"]
        p_pol[i] = packed["p_pol"]
        p_mask[i] = packed["p_mask"]
        nm_arr[i] = packed["neutral_mass"]
        max_masses[i] = max(40.0, t_mass - 10.0)

    model.eval()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        zw_t, ze_t, zn_t = model.spec_enc(
            torch.from_numpy(p_mz).to(device),
            torch.from_numpy(p_nl).to(device),
            torch.from_numpy(p_int).to(device),
            torch.from_numpy(p_pol).to(device),
            torch.from_numpy(p_mask).to(device),
            torch.from_numpy(nm_arr).to(device),
        )
    zw_np = zw_t.detach().cpu().float().numpy()
    ze_np = ze_t.detach().cpu().float().numpy()
    zn_np = zn_t.detach().cpu().float().numpy()

    # Exact GPU top-K retrieval over ALL donors in `bank` (chunked so VRAM stays < 2.5 GiB!)
    n_bank = len(bank.keys)
    k_buf = top_k + 32
    ze_f16 = ze_t.to(torch.float16)
    zn_f16 = zn_t.to(torch.float16)

    best_e_sc = torch.full((n_q, k_buf), -2.0, dtype=torch.float32, device=device)
    best_e_id = torch.zeros((n_q, k_buf), dtype=torch.int64, device=device)
    best_n_sc = torch.full((n_q, k_buf), -2.0, dtype=torch.float32, device=device)
    best_n_id = torch.zeros((n_q, k_buf), dtype=torch.int64, device=device)

    max_m_t = torch.from_numpy(max_masses.astype(np.float32)).to(device)
    chunk_rows = 262144
    for start in range(0, n_bank, chunk_rows):
        end = min(start + chunk_rows, n_bank)
        b_emb = torch.from_numpy(np.asarray(bank.emb[start:end], dtype=np.float16)).to(device, non_blocking=True)
        b_m = torch.from_numpy(bank.masses[start:end].astype(np.float32)).to(device, non_blocking=True)
        valid_m = (b_m[None, :] >= 32.0) & (b_m[None, :] <= max_m_t[:, None])  # (n_q, C)

        for z_q, best_sc, best_id in ((ze_f16, best_e_sc, best_e_id), (zn_f16, best_n_sc, best_n_id)):
            sims = (z_q @ b_emb.T).float().masked_fill(~valid_m, -2.0)
            tk = min(k_buf, end - start)
            c_sc, c_rel = torch.topk(sims, k=tk, dim=-1)
            c_id = c_rel + start
            comb_sc = torch.cat([best_sc, c_sc], dim=-1)
            comb_id = torch.cat([best_id, c_id], dim=-1)
            n_sc, n_pos = torch.topk(comb_sc, k=k_buf, dim=-1)
            n_id = torch.gather(comb_id, -1, n_pos)
            best_sc.copy_(n_sc)
            best_id.copy_(n_id)

    e_sc_cpu = best_e_sc.cpu().numpy()
    e_id_cpu = best_e_id.cpu().numpy()
    n_sc_cpu = best_n_sc.cpu().numpy()
    n_id_cpu = best_n_id.cpu().numpy()

    embs_by_q: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    ret_e_by_q: dict[int, list[tuple[str, float]]] = {}
    ret_n_by_q: dict[int, list[tuple[str, float]]] = {}
    g_excl = index._global_exclude_keys

    for i, it in enumerate(items):
        qid = it["qid"]
        excl = {it["metric_key"], it["key"]}
        embs_by_q[qid] = (zw_np[i], ze_np[i], zn_np[i])

        for sc_row, id_row, dst in ((e_sc_cpu[i], e_id_cpu[i], ret_e_by_q), (n_sc_cpu[i], n_id_cpu[i], ret_n_by_q)):
            hits: list[tuple[str, float]] = []
            for sc_v, row_i in zip(sc_row.tolist(), id_row.tolist(), strict=True):
                if sc_v <= -1.5:
                    break
                k = bank.keys[int(row_i)]
                if k in excl or k in g_excl:
                    continue
                hits.append((k, float(sc_v)))
                if len(hits) >= top_k:
                    break
            dst[qid] = hits

    gpu_s = time.perf_counter() - t0
    return embs_by_q, ret_e_by_q, ret_n_by_q, gpu_s


def _compute_gate1_recall(
    items: list[dict],
    gt: dict[int, dict],
    index: ModularNPIndex,
    bank: DonorEmbeddingBank,
    embs_by_q: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    ret_e_by_q: dict[int, list[tuple[str, float]]],
    ret_n_by_q: dict[int, list[tuple[str, float]]],
) -> dict:
    """Measure Gate-1 global Donor Recall@16/@32/@64/@128 and formula-constrained Core Recall@1/@4."""
    l1_n = l1_r16 = l1_r32 = l1_r64 = l1_r128 = 0
    l1_fc_r1 = l1_fc_r4 = 0
    l2_n = l2_any16 = l2_any32 = l2_any64 = l2_any128 = l2_both64 = l2_both128 = 0
    l2_fc_r1 = l2_fc_r4 = 0

    for it in items:
        qid = it["qid"]
        excl = {it["metric_key"], it["key"]}
        excl_fms = frozenset({it["formula"]}) if it["formula"] else None
        info = gt[qid]
        _, ze, zn = embs_by_q[qid]
        top_n = [k for k, _ in ret_n_by_q[qid]]
        top_e = [k for k, _ in ret_e_by_q[qid]]

        l1_cores: dict[str, str] = info["l1_cores"]
        if l1_cores:
            l1_n += 1
            ckeys = set(l1_cores.keys())
            if any(k in ckeys for k in top_n[:16]):
                l1_r16 += 1
            if any(k in ckeys for k in top_n[:32]):
                l1_r32 += 1
            if any(k in ckeys for k in top_n[:64]):
                l1_r64 += 1
            if any(k in ckeys for k in top_n[:128]):
                l1_r128 += 1
            # Formula-constrained rank among <= 96 formula isomers
            best_fc_rank = 999
            for cmk, cf in l1_cores.items():
                fcands = index.lookup_formula(cf, exclude_ik14s=excl, exclude_formulas=excl_fms, limit=96)
                fkeys = [index.bank_key(r) for r in fcands]
                if cmk not in fkeys:
                    continue
                scs = bank.score_keys(zn, fkeys)
                ord_f = np.argsort(-scs)
                for rk, fi in enumerate(ord_f.tolist(), start=1):
                    if fkeys[fi] == cmk:
                        best_fc_rank = min(best_fc_rank, rk)
                        break
            if best_fc_rank <= 1:
                l1_fc_r1 += 1
            if best_fc_rank <= 4:
                l1_fc_r4 += 1

        l2_pairs = info["l2_pairs"]
        if l2_pairs:
            l2_n += 1
            if any((e in top_e[:16] or n in top_n[:16]) for e, n, _, _ in l2_pairs):
                l2_any16 += 1
            if any((e in top_e[:32] or n in top_n[:32]) for e, n, _, _ in l2_pairs):
                l2_any32 += 1
            if any((e in top_e[:64] or n in top_n[:64]) for e, n, _, _ in l2_pairs):
                l2_any64 += 1
            if any((e in top_e[:128] or n in top_n[:128]) for e, n, _, _ in l2_pairs):
                l2_any128 += 1
            if any((e in top_e[:64] and n in top_n[:64]) for e, n, _, _ in l2_pairs):
                l2_both64 += 1
            if any((e in top_e[:128] and n in top_n[:128]) for e, n, _, _ in l2_pairs):
                l2_both128 += 1
            # Formula-constrained rank of partner N given formula of N
            best_l2_rk = 999
            for _, nmk, _, nf in l2_pairs:
                fcands = index.lookup_formula(nf, exclude_ik14s=excl, exclude_formulas=excl_fms, limit=96)
                fkeys = [index.bank_key(r) for r in fcands]
                if nmk not in fkeys:
                    continue
                scs = bank.score_keys(zn, fkeys)
                ord_f = np.argsort(-scs)
                for rk, fi in enumerate(ord_f.tolist(), start=1):
                    if fkeys[fi] == nmk:
                        best_l2_rk = min(best_l2_rk, rk)
                        break
            if best_l2_rk <= 1:
                l2_fc_r1 += 1
            if best_l2_rk <= 4:
                l2_fc_r4 += 1

    return {
        "l1_modular_n": l1_n,
        "l1_global_r16": l1_r16,
        "l1_global_r32": l1_r32,
        "l1_global_r64": l1_r64,
        "l1_global_r128": l1_r128,
        "l1_fc_r1": l1_fc_r1,
        "l1_fc_r4": l1_fc_r4,
        "l2_modular_n": l2_n,
        "l2_any_r16": l2_any16,
        "l2_any_r32": l2_any32,
        "l2_any_r64": l2_any64,
        "l2_any_r128": l2_any128,
        "l2_both_r64": l2_both64,
        "l2_both_r128": l2_both128,
        "l2_fc_n_r1": l2_fc_r1,
        "l2_fc_n_r4": l2_fc_r4,
    }


def _summarize_rows(panel_name: str, mode: str, rows: list[dict], gpu_s: float, cpu_s: float) -> dict:
    tot_s = gpu_s + cpu_s
    n = len(rows)
    heavy_n = sum(1 for r in rows if r["mass"] >= 500.0)
    h8 = [r for r in rows if 1 <= r["rank"] <= 8]
    h16 = [r for r in rows if 1 <= r["rank"] <= 16]
    h32 = [r for r in rows if 1 <= r["rank"] <= 32]
    heavy_h32 = [r for r in h32 if r["mass"] >= 500.0]
    lanes = Counter(r["lane"] for r in h32)
    return {
        "panel": panel_name,
        "mode": mode,
        "n": n,
        "heavy_n": heavy_n,
        "hits_k8": len(h8),
        "hits_k16": len(h16),
        "hits_k32": len(h32),
        "rate_k32": round(len(h32) / max(n, 1), 4),
        "heavy_hits_k32": len(heavy_h32),
        "heavy_rate_k32": round(len(heavy_h32) / max(heavy_n, 1), 4),
        "lane_hits_k32": dict(lanes),
        "mean_cands": round(float(np.mean([r["n_cands"] for r in rows])), 2),
        "gpu_s": round(gpu_s, 3),
        "cpu_s": round(cpu_s, 2),
        "total_s": round(tot_s, 2),
        "ms_per_q": round(1000.0 * tot_s / max(n, 1), 1),
        "proj_min_400q": round((tot_s / max(n, 1)) * 400.0 / 60.0, 2),
        "hit_qids_k32": sorted(r["qid"] for r in h32),
        "heavy_hit_qids_k32": sorted(r["qid"] for r in heavy_h32),
    }


def _eval_assembly_with_retriever(
    panel_name: str,
    items: list[dict],
    mode: str,
    fh_preds: dict[tuple[str, int], list[tuple[str, float]]],
    index: ModularNPIndex,
    embs_by_q: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    ret_e_by_q: dict[int, list[tuple[str, float]]],
    ret_n_by_q: dict[int, list[tuple[str, float]]],
    gpu_s: float,
    cfg: ModularNPConfig,
    *,
    workers: int,
) -> tuple[dict, list[dict]]:
    t0 = time.perf_counter()
    fast_cfg = replace(cfg, resolve_output_metric_key=False)

    def _run_one_raw(item: dict) -> list:
        qid = item["qid"]
        tmk = item["metric_key"]
        tf = item["formula"]
        targets = [(tf, 1.0)] if mode == "oracle" else fh_preds.get((panel_name, qid), [])
        return assemble_query(
            item["scans"],
            targets,
            index,
            exclude_ik14s={tmk, item["key"]},
            exclude_formulas=frozenset({tf}) if tf else None,
            cfg=fast_cfg,
            query_donor_embs=embs_by_q[qid],
            ret_elec_hits=ret_e_by_q[qid],
            ret_nuc_hits=ret_n_by_q[qid],
        )

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            raw_batches = list(ex.map(_run_one_raw, items))
    else:
        raw_batches = [_run_one_raw(it) for it in items]

    t_mk = time.perf_counter()
    final_batches = finalize_batch_candidates(raw_batches, cfg, workers=workers)
    mk_s = time.perf_counter() - t_mk
    asm_s = t_mk - t0

    rows: list[dict] = []
    for item, cands in zip(items, final_batches, strict=True):
        tmk = item["metric_key"]
        rank = -1
        hit_lane = ""
        for i, c in enumerate(cands, start=1):
            if c.metric_key == tmk:
                rank = i
                hit_lane = c.lane
                break
        rows.append(
            {
                "qid": item["qid"],
                "cls": item["cls"],
                "mass": item["mass"],
                "n_cands": len(cands),
                "rank": rank,
                "lane": hit_lane,
            }
        )

    cpu_s = time.perf_counter() - t0
    summary = _summarize_rows(panel_name, mode, rows, gpu_s, cpu_s)
    summary["asm_s"] = round(asm_s, 2)
    summary["mk_s"] = round(mk_s, 2)
    return summary, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DATA_ROOT / "runs/modular_np/donor_retriever_v1/best.pt")
    ap.add_argument("--out-dir", type=Path, default=DATA_ROOT / "data/tmp/modular_np_v2_20261204")
    ap.add_argument("--workers", type=int, default=min(4, compile_cache.grant()))
    ap.add_argument("--also-masked-truth", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "eval_part2_retriever requires GPU"

    with usage.Scope() as scope:
        pack = WriterPack(WPACK_DIR)
        panels = _load_panels(pack)
        fh_preds = _compute_or_load_fh_preds(pack, panels, args.out_dir / "fh_blind_454q.parquet")
        del pack
        gc.collect()

        model = load_donor_retriever(args.ckpt, device=device, use_ema=True)
        print(f"[Model] Loaded {args.ckpt} (d={model.cfg.d_model})", flush=True)

        # Load hydrolysis lookup for ground-truth L2 identification
        hyd_dir = DATA_ROOT / "data/cache/rdkit-2026.03.3/hydrolysis_11c0c43a7547"
        hyd = pl.read_parquet(sorted(hyd_dir.glob("*.parquet"))[0]).filter(pl.col("kind").list.len() > 0)
        panel_smis = {it["smiles"] for items in panels.values() for it in items if it["smiles"]}
        hyd_sub = hyd.filter(pl.col("smiles").is_in(list(panel_smis)))
        hyd_map: dict[str, list[tuple[str, str]]] = {}
        for psmi, es_l, ns_l in hyd_sub.select(["smiles", "e_smiles", "n_smiles"]).iter_rows():
            hyd_map[psmi] = [(e, n) for e, n in zip(es_l, ns_l, strict=True) if e and n]
        del hyd, hyd_sub

        cfg = ModularNPConfig(max_candidates=32, top_retriever_donors=128)
        results: dict[str, dict] = {"ckpt": str(args.ckpt)}

        eval_regimes = [("v4clean", True)]
        if args.also_masked_truth:
            eval_regimes.append(("masked", False))

        feat_memo: dict[str, tuple[np.ndarray, int]] = {}
        for reg_name, is_v4 in eval_regimes:
            print(f"\n=== Regime: {reg_name} (v4_clean={is_v4}) ===", flush=True)
            idx = ModularNPIndex.load_default(DATA_ROOT / "data", v4_clean=is_v4)
            bank_cache = args.out_dir / f"donor_bank_{reg_name}"
            bank = build_donor_embedding_bank(
                idx, model, device, workers=args.workers, cache_dir=bank_cache, feat_memo=feat_memo
            )
            idx.donor_bank = bank

            # Evaluate z_np (204q) and envnp_250 (250q); slice w1_c3_np (97q) directly from envnp_250!
            for pname in ("z_np", "envnp_250"):
                items = panels[pname]
                gt = _identify_modular_ground_truth(items, idx, hyd_map)
                embs_b, ret_eb, ret_nb, gpu_bs = _batch_encode_and_retrieve_gpu(
                    items, pname, fh_preds, model, bank, idx, device, mode="blind", top_k=cfg.top_retriever_donors
                )
                g1 = _compute_gate1_recall(items, gt, idx, bank, embs_b, ret_eb, ret_nb)
                results[f"{reg_name}_{pname}_gate1_blind"] = g1
                print(
                    f"  [{reg_name}] {pname:10s} GATE-1 BLIND: "
                    f"L1({g1['l1_modular_n']:2d}) R@16/32/64/128={g1['l1_global_r16']}/{g1['l1_global_r32']}/{g1['l1_global_r64']}/{g1['l1_global_r128']} "
                    f"FC@1/4={g1['l1_fc_r1']}/{g1['l1_fc_r4']} | "
                    f"L2({g1['l2_modular_n']:2d}) any@16/32/64/128={g1['l2_any_r16']}/{g1['l2_any_r32']}/{g1['l2_any_r64']}/{g1['l2_any_r128']} "
                    f"both@64={g1['l2_both_r64']} FC_N@1/4={g1['l2_fc_n_r1']}/{g1['l2_fc_n_r4']}",
                    flush=True,
                )

                res_b, rows_b = _eval_assembly_with_retriever(
                    pname, items, "blind", fh_preds, idx, embs_b, ret_eb, ret_nb, gpu_bs, cfg, workers=args.workers
                )
                results[f"{reg_name}_{pname}_blind"] = res_b
                print(
                    f"  [{reg_name}] {pname:10s} BLIND  @32: k8={res_b['hits_k8']:2d} k16={res_b['hits_k16']:2d} "
                    f"k32={res_b['hits_k32']:2d}/{res_b['n']} ({100*res_b['rate_k32']:5.1f}%) "
                    f"heavy={res_b['heavy_hits_k32']:2d}/{res_b['heavy_n']} ({100*res_b['heavy_rate_k32']:5.1f}%) "
                    f"lanes={res_b['lane_hits_k32']} ({res_b['total_s']:.2f}s [gpu={res_b['gpu_s']:.2f}s, asm={res_b['asm_s']:.2f}s, mk={res_b['mk_s']:.2f}s], {res_b['proj_min_400q']:.2f}m/400q)",
                    flush=True,
                )

                embs_o, ret_eo, ret_no, gpu_os = _batch_encode_and_retrieve_gpu(
                    items, pname, fh_preds, model, bank, idx, device, mode="oracle", top_k=cfg.top_retriever_donors
                )
                res_o, rows_o = _eval_assembly_with_retriever(
                    pname, items, "oracle", fh_preds, idx, embs_o, ret_eo, ret_no, gpu_os, cfg, workers=args.workers
                )
                results[f"{reg_name}_{pname}_oracle"] = res_o
                print(
                    f"  [{reg_name}] {pname:10s} ORACLE @32: k8={res_o['hits_k8']:2d} k16={res_o['hits_k16']:2d} "
                    f"k32={res_o['hits_k32']:2d}/{res_o['n']} ({100*res_o['rate_k32']:5.1f}%) "
                    f"heavy={res_o['heavy_hits_k32']:2d}/{res_o['heavy_n']} ({100*res_o['heavy_rate_k32']:5.1f}%) "
                    f"lanes={res_o['lane_hits_k32']} ({res_o['total_s']:.2f}s, {res_o['proj_min_400q']:.2f}m/400q)",
                    flush=True,
                )

                if pname == "envnp_250":
                    c3_items = [it for it in items if it["cls"] == "C3"]
                    g1_c3 = _compute_gate1_recall(c3_items, gt, idx, bank, embs_b, ret_eb, ret_nb)
                    results[f"{reg_name}_w1_c3_np_gate1_blind"] = g1_c3
                    print(
                        f"  [{reg_name}] {'w1_c3_np':10s} GATE-1 BLIND: "
                        f"L1({g1_c3['l1_modular_n']:2d}) R@16/32/64/128={g1_c3['l1_global_r16']}/{g1_c3['l1_global_r32']}/{g1_c3['l1_global_r64']}/{g1_c3['l1_global_r128']} "
                        f"FC@1/4={g1_c3['l1_fc_r1']}/{g1_c3['l1_fc_r4']} | "
                        f"L2({g1_c3['l2_modular_n']:2d}) any@16/32/64/128={g1_c3['l2_any_r16']}/{g1_c3['l2_any_r32']}/{g1_c3['l2_any_r64']}/{g1_c3['l2_any_r128']} "
                        f"both@64={g1_c3['l2_both_r64']} FC_N@1/4={g1_c3['l2_fc_n_r1']}/{g1_c3['l2_fc_n_r4']}",
                        flush=True,
                    )
                    c3_rows_b = [r for r in rows_b if r["cls"] == "C3"]
                    c3_rows_o = [r for r in rows_o if r["cls"] == "C3"]
                    frac = len(c3_rows_b) / max(len(rows_b), 1)
                    res_c3_b = _summarize_rows(
                        "w1_c3_np", "blind", c3_rows_b, res_b["gpu_s"] * frac, res_b["cpu_s"] * frac
                    )
                    res_c3_o = _summarize_rows(
                        "w1_c3_np", "oracle", c3_rows_o, res_o["gpu_s"] * frac, res_o["cpu_s"] * frac
                    )
                    results[f"{reg_name}_w1_c3_np_blind"] = res_c3_b
                    results[f"{reg_name}_w1_c3_np_oracle"] = res_c3_o
                    print(
                        f"  [{reg_name}] {'w1_c3_np':10s} BLIND  @32: k8={res_c3_b['hits_k8']:2d} k16={res_c3_b['hits_k16']:2d} "
                        f"k32={res_c3_b['hits_k32']:2d}/{res_c3_b['n']} ({100*res_c3_b['rate_k32']:5.1f}%) "
                        f"heavy={res_c3_b['heavy_hits_k32']:2d}/{res_c3_b['heavy_n']} ({100*res_c3_b['heavy_rate_k32']:5.1f}%) "
                        f"lanes={res_c3_b['lane_hits_k32']}",
                        flush=True,
                    )
                    print(
                        f"  [{reg_name}] {'w1_c3_np':10s} ORACLE @32: k8={res_c3_o['hits_k8']:2d} k16={res_c3_o['hits_k16']:2d} "
                        f"k32={res_c3_o['hits_k32']:2d}/{res_c3_o['n']} ({100*res_c3_o['rate_k32']:5.1f}%) "
                        f"heavy={res_c3_o['heavy_hits_k32']:2d}/{res_c3_o['heavy_n']} ({100*res_c3_o['heavy_rate_k32']:5.1f}%) "
                        f"lanes={res_c3_o['lane_hits_k32']}",
                        flush=True,
                    )

            out_json = args.out_dir / "part2_retriever_eval.json"
            out_json.write_text(json.dumps(results, indent=2) + "\n")
            del idx, bank
            gc.collect()

    results["scope"] = scope.report()
    results["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    out_json = args.out_dir / "part2_retriever_eval.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_json} | peak_vram={results['peak_vram_gib']} GiB", flush=True)


if __name__ == "__main__":
    main()
