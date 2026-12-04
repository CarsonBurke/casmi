"""Build strictly V4-clean self-supervised Conjugate-MS2 -> Free-Donor training dataset.

Combines:
  1. Real multi-instrument HR spectra from V4-clean `data/library_open_v2` (~130k conjugates + 40k whole NPs)
  2. Simulated dual-polarity 20/40/60 eV `timsTOF` spectra from `data/cache/distill_coconut_lotus_fwd5_v4clean`
     (~200k COCONUT+LOTUS conjugates + 40k whole NPs; zero spectrum copy — memory-mapped by `mol_idx`!)
  3. 1-cut hydrolysis `(M, E, N)` (`amide`, `ester`, `acetal`) + 2-step hydrolysis `(M, E1, N2)`
     (disaccharides & acylated glycosides -> free aglycone core) + fast O-demethylation / desulfation
     `(M, tail, Core)` L1 de-tailoring pairs.
  4. Shared cached `morgan2-2048` packed `uint8[256]` fingerprints, exact `formula_vec [16]`,
     `mass`, `role_mask`, and formula-group IDs for O(1) hard-isomer negative sampling.

Strict V4 zero-exposure: ZERO overlap of parent, electrophile, OR nucleophile canonical `metric_key`
with the full 95,539-key V4 embargo (`load_v4_embargo_keys`). ZERO NIST, ZERO H2, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/corpus/spectra_store").exists() else ROOT.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import compile_cache, usage  # noqa: E402
from casmi.cache import FingerprintCache  # noqa: E402
from casmi.chem import (  # noqa: E402
    ELEMENTS,
    MetricKeys,
    _morgan_chunk,
    pack_morgan,
    parse_formula,
)
from casmi.generate.modular_np import (  # noqa: E402
    compute_role_mask,
    load_v4_embargo_keys,
)
from casmi.spectra import SpectrumStore  # noqa: E402

RDLogger.DisableLog("rdApp.*")

_ELEM_IDX = {e: i for i, e in enumerate(ELEMENTS)}
_PATT_OMETHOXY = None
_PATT_OSULFATE = None


def _featurize_chunk(
    args: tuple[list[tuple[int, str, bool]],],
) -> list[tuple[int, bytes | None, list[int] | None, float, int, str]]:
    """Worker: compute missing Morgan2-2048 FP (only if need_fp), formula_vec, mass, role_mask, ik14."""
    RDLogger.DisableLog("rdApp.*")
    (items,) = args
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out: list[tuple[int, bytes | None, list[int] | None, float, int, str]] = []
    for idx, smi, need_fp in items:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append((idx, None, None, 0.0, 0, ""))
            continue
        Chem.RemoveStereochemistry(mol)
        fm = CalcMolFormula(mol)
        pf = parse_formula(fm)
        if not pf:
            out.append((idx, None, None, 0.0, 0, ""))
            continue
        fv = [0] * len(ELEMENTS)
        ok = True
        for el, cnt in pf.items():
            ei = _ELEM_IDX.get(el)
            if ei is None:
                ok = False
                break
            fv[ei] = int(cnt)
        if not ok:
            out.append((idx, None, None, 0.0, 0, ""))
            continue
        mass = float(ExactMolWt(mol))
        rmask = compute_role_mask(mol)
        ik14 = Chem.MolToInchiKey(mol)[:14]
        fp_bytes: bytes | None = None
        if need_fp:
            arr = gen.GetFingerprintAsNumPy(mol)
            fp_bytes = np.packbits(arr.astype(np.uint8)).tobytes()
        out.append((idx, fp_bytes, fv, mass, rmask, ik14))
    return out


def _detailor_chunk(
    args: tuple[list[tuple[str, str]], set[str]],
) -> list[tuple[str, str, str]]:
    """Worker: generate 1-step O-demethylation and O-desulfation `(parent_smi, tail_smi, core_smi)`
    pairs whose core exists in `allowed_core_smiles` (fast canonical SMILES match)."""
    RDLogger.DisableLog("rdApp.*")
    items, allowed_core_smis = args
    p_me = Chem.MolFromSmarts("[#8;X2;H0]([CH3;X4])[#6;!$([#6]=O)]")
    p_sulf = Chem.MolFromSmarts("[#8;X2;H0]S(=O)(=O)[OX2H1]")
    out: list[tuple[str, str, str]] = []
    for psmi, _ in items:
        mol = Chem.MolFromSmiles(psmi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        seen_c: set[str] = set()
        # O-demethylation: remove CH3 carbon leaving -OH
        for m in mol.GetSubstructMatches(p_me)[:4]:
            me_c = m[1]
            rw = Chem.RWMol(mol)
            rw.RemoveAtom(me_c)
            try:
                cmol = rw.GetMol()
                Chem.SanitizeMol(cmol)
                csmi = Chem.MolToSmiles(cmol, isomericSmiles=False, canonical=True)
            except Exception:
                continue
            if csmi in allowed_core_smis and csmi not in seen_c:
                seen_c.add(csmi)
                out.append((psmi, "CO", csmi))
                break
        # O-desulfation: remove S(=O)(=O)O leaving -OH
        for m in mol.GetSubstructMatches(p_sulf)[:2]:
            drop = sorted(m[1:], reverse=True)
            rw = Chem.RWMol(mol)
            for aidx in drop:
                rw.RemoveAtom(aidx)
            try:
                cmol = rw.GetMol()
                Chem.SanitizeMol(cmol)
                csmi = Chem.MolToSmiles(cmol, isomericSmiles=False, canonical=True)
            except Exception:
                continue
            if csmi in allowed_core_smis and csmi not in seen_c:
                seen_c.add(csmi)
                out.append((psmi, "O=S(=O)(O)O", csmi))
                break
    return out


def _lookup_mk_dict(smiles_list: list[str]) -> dict[str, str]:
    mk_store = MetricKeys()
    uniq = pl.Series("smiles", smiles_list, dtype=pl.String).drop_nulls().unique()
    held = mk_store.held(uniq)
    out: dict[str, str] = {}
    for smi, kb in held.iter_rows():
        if kb:
            out[smi] = kb.decode("ascii") if isinstance(kb, bytes) else str(kb)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DATA_ROOT / "data/tmp/modular_np_v2_20261204/retriever_data")
    ap.add_argument("--workers", type=int, default=min(4, compile_cache.grant()))
    ap.add_argument("--max-scans-per-real", type=int, default=4)
    ap.add_argument("--max-peaks-per-real", type=int, default=48)
    ap.add_argument("--max-real-nonconj", type=int, default=40000)
    ap.add_argument("--max-dist-nonconj", type=int, default=40000)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    with usage.Scope() as scope:
        # 1. Load full verified V4 embargo (95,539 keys, ZERO H2)
        embargo = load_v4_embargo_keys(DATA_ROOT / "data")
        print(f"[1/6] Loaded verified V4 embargo: {len(embargo):,} keys", flush=True)

        # 2. Load strictly V4-clean real (`library_open_v2`) and simulated (`distill`) parents
        dk = pl.read_parquet(
            DATA_ROOT / "data/cache/specgen_v4_donor_store_v4clean/donor_keys.parquet",
            columns=["donor_idx", "key", "mass"],
        )
        lib_st = (
            pl.read_parquet(
                DATA_ROOT / "data/library_open_v2/structures.parquet",
                columns=["mol_id", "key", "smiles", "formula", "mass", "libs"],
            )
            .unique("key", keep="first")
        )
        v4_lib = dk.join(lib_st, on="key", how="inner", suffix="_lib")
        v4_lib = v4_lib.with_columns(
            pl.col("key").str.slice(0, 14).alias("mk_raw"),
            (~pl.col("libs").list.contains("enveda-180")).alias("is_non_e180"),
        )
        # Double-check canonical metric_key for v4_lib
        lib_mk_map = _lookup_mk_dict(v4_lib["smiles"].to_list())
        lib_mks = [lib_mk_map.get(s, k) for s, k in zip(v4_lib["smiles"].to_list(), v4_lib["mk_raw"].to_list(), strict=True)]
        v4_lib = v4_lib.with_columns(pl.Series("mkey", lib_mks)).filter(
            ~pl.col("mkey").is_in(list(embargo)) & ~pl.col("mk_raw").is_in(list(embargo))
        )

        dist = pl.read_parquet(
            DATA_ROOT / "data/cache/distill_coconut_lotus_fwd5_v4clean/meta.parquet",
            columns=["ik14", "smiles", "formula", "mono", "mol_idx"],
        )
        dist_mk_map = _lookup_mk_dict(dist["smiles"].to_list())
        dist_mks = [
            dist_mk_map.get(s, ik)
            for s, ik in zip(dist["smiles"].to_list(), dist["ik14"].to_list(), strict=True)
        ]
        dist = dist.with_columns(pl.Series("mkey", dist_mks)).filter(
            ~pl.col("mkey").is_in(list(embargo)) & ~pl.col("ik14").is_in(list(embargo))
        )
        print(
            f"[2/6] V4-clean parents: real_lib={v4_lib.height:,} | distill_np={dist.height:,} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

        # 3. Extract 1-cut and 2-step hydrolysis pairs + O-demethylation/desulfation pairs
        hyd_dir = DATA_ROOT / "data/cache/rdkit-2026.03.3/hydrolysis_11c0c43a7547"
        hyd = pl.read_parquet(sorted(hyd_dir.glob("*.parquet"))[0]).filter(pl.col("kind").list.len() > 0)

        # Map parent smiles -> list[(e_smi, n_smi, cut_type)]
        all_parent_smis = set(v4_lib["smiles"].to_list()) | set(dist["smiles"].to_list())
        hyd_sub = hyd.filter(pl.col("smiles").is_in(list(all_parent_smis)))

        # Build lookup from intermediate n_smiles -> its own cuts (for 2-step disaccharide/acylated-glycoside cores!)
        hyd_step2_map: dict[str, list[tuple[str, str]]] = {}
        for psmi, es_list, ns_list in hyd.select(["smiles", "e_smiles", "n_smiles"]).iter_rows():
            pairs_2 = []
            for es, ns in zip(es_list, ns_list, strict=True):
                if es and ns:
                    pairs_2.append((es, ns))
            if pairs_2:
                hyd_step2_map[psmi] = pairs_2[:4]

        parent_to_pairs: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
        n_1step = 0
        n_2step = 0
        for psmi, es_list, ns_list in hyd_sub.select(["smiles", "e_smiles", "n_smiles"]).iter_rows():
            seen_en: set[tuple[str, str]] = set()
            for es, ns in zip(es_list, ns_list, strict=True):
                if not es or not ns or es == psmi or ns == psmi:
                    continue
                if (es, ns) not in seen_en:
                    seen_en.add((es, ns))
                    parent_to_pairs[psmi].append((es, ns, 1))
                    n_1step += 1
                # 2-step cascade: if nucleophile ns itself hydrolyzes -> (e1, n2) and (e2, n2)
                sub2 = hyd_step2_map.get(ns)
                if sub2:
                    for _e2, n2 in sub2[:2]:
                        if n2 and n2 != psmi and n2 != ns and (es, n2) not in seen_en:
                            seen_en.add((es, n2))
                            parent_to_pairs[psmi].append((es, n2, 2))
                            n_2step += 1

        # Add 1-step O-demethylation / O-desulfation pairs where core is already in V4-clean pool!
        v4_core_smis = all_parent_smis
        cand_detailor = [
            (s, f)
            for s, f in zip(dist["smiles"].to_list(), dist["formula"].to_list(), strict=True)
            if "OC" in s or "OS(=O)(=O)O" in s
        ]
        # Also include real non-e180 NPs
        real_np_df = v4_lib.filter(pl.col("is_non_e180"))
        cand_detailor.extend(
            (s, f)
            for s, f in zip(real_np_df["smiles"].to_list(), real_np_df["formula"].to_list(), strict=True)
            if "OC" in s or "OS(=O)(=O)O" in s
        )
        # Deduplicate
        cand_detailor = list(dict.fromkeys(cand_detailor))
        n_detailor = 0
        if cand_detailor:
            chunks = [cand_detailor[i : i + 2048] for i in range(0, len(cand_detailor), 2048)]
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for res in ex.map(_detailor_chunk, [(ch, v4_core_smis) for ch in chunks]):
                    for psmi, tsmi, csmi in res:
                        parent_to_pairs[psmi].append((tsmi, csmi, 3))
                        n_detailor += 1

        print(
            f"[3/6] Raw self-supervised pairs: 1-step={n_1step:,} | 2-step={n_2step:,} | "
            f"de-tailor={n_detailor:,} | distinct_conj_parents={len(parent_to_pairs):,} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

        # 4. Select training/val parent molecules (all conjugates + sampled non-conjugate whole NPs)
        rng = np.random.default_rng(20261204)
        real_conj = v4_lib.filter(pl.col("smiles").is_in(list(parent_to_pairs.keys())))
        real_nonconj_all = v4_lib.filter(~pl.col("smiles").is_in(list(parent_to_pairs.keys())))
        # Prioritize non-e180 and heavy real non-conjugates
        real_nc_np = real_nonconj_all.filter(pl.col("is_non_e180") | (pl.col("mass") >= 320.0))
        if real_nc_np.height > args.max_real_nonconj:
            idx_sel = rng.choice(real_nc_np.height, size=args.max_real_nonconj, replace=False)
            real_nc_sel = real_nc_np[np.sort(idx_sel)]
        else:
            real_nc_sel = real_nc_np
        real_keep = pl.concat([real_conj, real_nc_sel]).unique("mkey", keep="first")

        dist_conj = dist.filter(pl.col("smiles").is_in(list(parent_to_pairs.keys())))
        dist_nc_all = dist.filter(~pl.col("smiles").is_in(list(parent_to_pairs.keys())))
        if dist_nc_all.height > args.max_dist_nonconj:
            idx_sel = rng.choice(dist_nc_all.height, size=args.max_dist_nonconj, replace=False)
            dist_nc_sel = dist_nc_all[np.sort(idx_sel)]
        else:
            dist_nc_sel = dist_nc_all
        dist_keep = pl.concat([dist_conj, dist_nc_sel]).unique("mkey", keep="first")

        # Filter out ANY pair whose E or N canonical metric_key hits the V4 embargo!
        all_part_smis: set[str] = set()
        for psmi in set(real_keep["smiles"].to_list()) | set(dist_keep["smiles"].to_list()):
            for es, ns, _ in parent_to_pairs.get(psmi, ()):
                all_part_smis.add(es)
                all_part_smis.add(ns)
        part_mk_map = _lookup_mk_dict(list(all_part_smis))
        # Keep only pairs where neither E nor N is embargoed
        clean_parent_pairs: dict[str, list[tuple[str, str, int]]] = {}
        n_dropped_embargo = 0
        for psmi in set(real_keep["smiles"].to_list()) | set(dist_keep["smiles"].to_list()):
            plist = parent_to_pairs.get(psmi)
            if not plist:
                continue
            kept_p: list[tuple[str, str, int]] = []
            for es, ns, kind_i in plist[:8]:
                emk = part_mk_map.get(es, "")
                nmk = part_mk_map.get(ns, "")
                if (emk and emk in embargo) or (nmk and nmk in embargo):
                    n_dropped_embargo += 1
                    continue
                kept_p.append((es, ns, kind_i))
            if kept_p:
                clean_parent_pairs[psmi] = kept_p

        print(
            f"[4/6] Selected parents: real={real_keep.height:,} (conj={real_conj.height:,}) | "
            f"distill={dist_keep.height:,} (conj={dist_conj.height:,}) | "
            f"dropped_embargo_donor_pairs={n_dropped_embargo:,} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

        # 5. Build unified unique molecule table (all M, E, N) + cached Morgan2-2048 + formula + mass + role
        uniq_smis_set: set[str] = set(real_keep["smiles"].to_list()) | set(dist_keep["smiles"].to_list())
        for plist in clean_parent_pairs.values():
            for es, ns, _ in plist:
                uniq_smis_set.add(es)
                uniq_smis_set.add(ns)
        uniq_smis = sorted(uniq_smis_set)
        n_mols = len(uniq_smis)
        smi_to_id = {s: i for i, s in enumerate(uniq_smis)}

        # Read precomputed Morgan2-2048 fingerprints from shared cache!
        mc = FingerprintCache(DATA_ROOT / "data/cache/rdkit-2026.03.3/morgan2-2048", _morgan_chunk, val_dtype=None)
        idx_arr, _, off_arr = mc.arrays()
        found = mc.found(pl.Series("smiles", uniq_smis, dtype=pl.String))
        f_rows = found["row"].to_numpy().astype(np.int64)
        f_smis = found["smiles"].to_list()
        mols_fp = np.zeros((n_mols, 256), dtype=np.uint8)
        has_fp = np.zeros(n_mols, dtype=np.bool_)
        for c0 in range(0, len(f_rows), 32768):
            c1 = min(c0 + 32768, len(f_rows))
            packed_u64 = pack_morgan(idx_arr, off_arr, f_rows[c0:c1])
            packed_u8 = packed_u64.view(np.uint8)
            for j, smi in enumerate(f_smis[c0:c1]):
                mi = smi_to_id[smi]
                mols_fp[mi] = packed_u8[j]
                has_fp[mi] = True
        n_fp_cached = int(has_fp.sum())
        del idx_arr, off_arr, found, f_rows, f_smis, mc
        gc.collect()

        # Parallel RDKit pass for formula_vec, mass, role_mask, ik14, and any missing Morgan2 FPs
        mols_formula = np.zeros((n_mols, len(ELEMENTS)), dtype=np.int16)
        mols_mass = np.zeros(n_mols, dtype=np.float32)
        mols_role = np.zeros(n_mols, dtype=np.int32)
        mols_valid = np.zeros(n_mols, dtype=np.bool_)
        mols_ik14 = [""] * n_mols

        todo = [(i, uniq_smis[i], not bool(has_fp[i])) for i in range(n_mols)]
        chunks_f = [todo[i : i + 2048] for i in range(0, len(todo), 2048)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_featurize_chunk, [(ch,) for ch in chunks_f]):
                for idx_m, fp_b, fv, mass, rmask, ik14 in res:
                    if fv is None or not ik14:
                        continue
                    if fp_b is not None:
                        mols_fp[idx_m] = np.frombuffer(fp_b, dtype=np.uint8)
                        has_fp[idx_m] = True
                    mols_formula[idx_m] = fv
                    mols_mass[idx_m] = mass
                    mols_role[idx_m] = rmask
                    mols_ik14[idx_m] = ik14
                    mols_valid[idx_m] = True

        # Canonical metric_keys for all unique molecules (cached + ik14 fallback) + final embargo check!
        all_mk_map = _lookup_mk_dict(uniq_smis)
        mols_mkey = [all_mk_map.get(uniq_smis[i], mols_ik14[i]) for i in range(n_mols)]
        for i in range(n_mols):
            if mols_mkey[i] in embargo or mols_ik14[i] in embargo:
                mols_valid[i] = False

        # Assign formula group IDs for fast O(1) same-formula hard negative sampling
        f_bytes_to_gid: dict[bytes, int] = {}
        mols_fgrp = np.full(n_mols, -1, dtype=np.int32)
        for i in range(n_mols):
            if not mols_valid[i]:
                continue
            fb = mols_formula[i].tobytes()
            gid = f_bytes_to_gid.get(fb)
            if gid is None:
                gid = len(f_bytes_to_gid)
                f_bytes_to_gid[fb] = gid
            mols_fgrp[i] = gid

        print(
            f"[5/6] Featurized {n_mols:,} unique mols (valid={int(mols_valid.sum()):,}, "
            f"fp_cached={n_fp_cached:,}/{n_mols:,}, formula_groups={len(f_bytes_to_gid):,}) "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

        # 6. Extract compact real spectra from `library_open_v2/spectra_store` (full 2.58M rows!)
        store = SpectrumStore(DATA_ROOT / "data/library_open_v2/spectra_store")
        real_mol_ids = set(real_keep["mol_id"].to_list())
        sp_meta = (
            store.meta.select(["mol_id", "mode", "precursor_mz", "high_res", "n_peaks"])
            .with_row_index("lib_row")
            .filter(pl.col("high_res") & pl.col("mol_id").is_in(list(real_mol_ids)) & (pl.col("n_peaks") >= 3))
        )
        # Pick up to max_scans_per_real per mol_id (balancing pos & neg)
        mol_to_librows: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
        for lr, mid, mode, pmz in sp_meta.select(["lib_row", "mol_id", "mode", "precursor_mz"]).iter_rows():
            pol = 1 if mode == "positive" else (-1 if mode == "negative" else 0)
            if pol == 0 or pmz is None or pmz <= 0:
                continue
            mol_to_librows[int(mid)].append((int(lr), pol, float(pmz)))

        sel_real_rows: list[tuple[int, int, int, float]] = []  # (owner_idx, lib_row, pol, pmz)
        real_owner_mid: list[int] = []
        real_owner_molid: list[int] = []
        real_owner_non_e180: list[bool] = []
        real_owner_scan_off: list[int] = [0]

        for r in real_keep.iter_rows(named=True):
            mi = smi_to_id[r["smiles"]]
            if not mols_valid[mi]:
                continue
            cand_scans = mol_to_librows.get(int(r["mol_id"]), [])
            if not cand_scans:
                continue
            pos_s = [x for x in cand_scans if x[1] > 0]
            neg_s = [x for x in cand_scans if x[1] < 0]
            picked: list[tuple[int, int, float]] = []
            half = args.max_scans_per_real // 2
            if pos_s and neg_s:
                picked.extend(pos_s[:half])
                picked.extend(neg_s[: args.max_scans_per_real - len(picked)])
                if len(picked) < args.max_scans_per_real:
                    picked.extend(pos_s[half : half + args.max_scans_per_real - len(picked)])
            else:
                picked = cand_scans[: args.max_scans_per_real]
            oidx = len(real_owner_mid)
            real_owner_mid.append(mi)
            real_owner_molid.append(int(r["mol_id"]))
            real_owner_non_e180.append(bool(r["is_non_e180"]))
            for lr, pol, pmz in picked:
                sel_real_rows.append((oidx, lr, pol, pmz))
            real_owner_scan_off.append(len(sel_real_rows))

        n_real_scans = len(sel_real_rows)
        max_p = args.max_peaks_per_real
        real_s_mz = np.zeros((n_real_scans, max_p), dtype=np.float32)
        real_s_int = np.zeros((n_real_scans, max_p), dtype=np.float16)
        real_s_len = np.zeros(n_real_scans, dtype=np.uint8)
        real_s_pmz = np.zeros(n_real_scans, dtype=np.float32)
        real_s_pol = np.zeros(n_real_scans, dtype=np.int8)

        for si, (_, lr, pol, pmz) in enumerate(sel_real_rows):
            mz_a, int_a = store.peaks(lr)
            if len(mz_a) == 0:
                continue
            mx = float(int_a.max())
            if mx <= 0.0:
                continue
            rel = (int_a / mx).astype(np.float32)
            keep_m = (mz_a >= 35.0) & (rel >= 0.002)
            mz_a = mz_a[keep_m]
            rel = rel[keep_m]
            if len(mz_a) == 0:
                continue
            if len(mz_a) > max_p:
                top = np.argpartition(rel, -max_p)[-max_p:]
                top = top[np.argsort(-rel[top])]
                mz_a = mz_a[top]
                rel = rel[top]
            else:
                ord_i = np.argsort(-rel)
                mz_a = mz_a[ord_i]
                rel = rel[ord_i]
            k = len(mz_a)
            real_s_mz[si, :k] = mz_a.astype(np.float32)
            real_s_int[si, :k] = rel.astype(np.float16)
            real_s_len[si] = k
            real_s_pmz[si] = pmz
            real_s_pol[si] = pol

        # Build unified owner & pair tables (source=0 real, source=1 distill)
        # Split into train vs internal val (5,000 conjugate owners, disjoint by mkey!)
        owner_mol_id: list[int] = []
        owner_source: list[int] = []  # 0=real, 1=distill
        owner_src_idx: list[int] = []  # real owner idx or distill mol_idx
        owner_weight: list[float] = []
        owner_is_conj: list[bool] = []
        owner_pair_off: list[int] = [0]
        pair_e_id: list[int] = []
        pair_n_id: list[int] = []
        pair_kind: list[int] = []

        # Real owners
        for ro_i, mi in enumerate(real_owner_mid):
            psmi = uniq_smis[mi]
            plist = clean_parent_pairs.get(psmi, [])
            valid_p = [
                (smi_to_id[es], smi_to_id[ns], ki)
                for es, ns, ki in plist
                if mols_valid[smi_to_id[es]] and mols_valid[smi_to_id[ns]]
            ]
            is_c = len(valid_p) > 0
            # Upweight non-e180 real NPs and heavy molecules
            w = (2.5 if real_owner_non_e180[ro_i] else 0.7) * (1.5 if mols_mass[mi] >= 450.0 else 1.0)
            if not is_c:
                w *= 0.35
            owner_mol_id.append(mi)
            owner_source.append(0)
            owner_src_idx.append(ro_i)
            owner_weight.append(w)
            owner_is_conj.append(is_c)
            for ei, ni, ki in valid_p:
                pair_e_id.append(ei)
                pair_n_id.append(ni)
                pair_kind.append(ki)
            owner_pair_off.append(len(pair_e_id))

        # Distill owners
        for r in dist_keep.iter_rows(named=True):
            mi = smi_to_id[r["smiles"]]
            if not mols_valid[mi]:
                continue
            psmi = r["smiles"]
            plist = clean_parent_pairs.get(psmi, [])
            valid_p = [
                (smi_to_id[es], smi_to_id[ns], ki)
                for es, ns, ki in plist
                if mols_valid[smi_to_id[es]] and mols_valid[smi_to_id[ns]]
            ]
            is_c = len(valid_p) > 0
            w = 1.6 if mols_mass[mi] >= 450.0 else 1.0
            if not is_c:
                w *= 0.30
            owner_mol_id.append(mi)
            owner_source.append(1)
            owner_src_idx.append(int(r["mol_idx"]))
            owner_weight.append(w)
            owner_is_conj.append(is_c)
            for ei, ni, ki in valid_p:
                pair_e_id.append(ei)
                pair_n_id.append(ni)
                pair_kind.append(ki)
            owner_pair_off.append(len(pair_e_id))

        n_owners = len(owner_mol_id)
        owner_mol_arr = np.asarray(owner_mol_id, dtype=np.int32)
        owner_src_arr = np.asarray(owner_source, dtype=np.int8)
        owner_sidx_arr = np.asarray(owner_src_idx, dtype=np.int32)
        owner_w_arr = np.asarray(owner_weight, dtype=np.float32)
        owner_conj_arr = np.asarray(owner_is_conj, dtype=np.bool_)
        owner_poff_arr = np.asarray(owner_pair_off, dtype=np.int64)

        # Deterministic disjoint validation split by mkey (2,500 real conj + 2,500 distill conj)
        real_conj_idx = np.flatnonzero((owner_src_arr == 0) & owner_conj_arr)
        dist_conj_idx = np.flatnonzero((owner_src_arr == 1) & owner_conj_arr)
        val_real = rng.choice(real_conj_idx, size=min(2500, len(real_conj_idx) // 10), replace=False)
        val_dist = rng.choice(dist_conj_idx, size=min(2500, len(dist_conj_idx) // 10), replace=False)
        val_mkeys = {mols_mkey[int(owner_mol_arr[i])] for i in np.concatenate([val_real, val_dist])}
        owner_is_val = np.asarray([mols_mkey[int(m)] in val_mkeys for m in owner_mol_arr], dtype=np.bool_)

        # FINAL HARD ZERO-EXPOSURE ASSERTION across ALL owners and ALL pair targets!
        used_mids = set(owner_mol_arr.tolist()) | set(pair_e_id) | set(pair_n_id)
        for um in used_mids:
            assert mols_valid[um], f"Invalid mol_id {um} in final dataset!"
            assert mols_mkey[um] not in embargo, f"V4 leak: {mols_mkey[um]} in embargo!"
            assert mols_ik14[um] not in embargo, f"V4 leak ik14: {mols_ik14[um]} in embargo!"

        # Save compact binary dataset
        out = args.out_dir
        np.save(out / "mols_fp.npy", mols_fp)
        np.save(out / "mols_formula.npy", mols_formula)
        np.save(out / "mols_mass.npy", mols_mass)
        np.save(out / "mols_role.npy", mols_role)
        np.save(out / "mols_fgrp.npy", mols_fgrp)
        np.save(out / "mols_mkey.npy", np.asarray(mols_mkey, dtype="U14"))

        np.save(out / "real_owner_scan_off.npy", np.asarray(real_owner_scan_off, dtype=np.int64))
        np.save(out / "real_s_mz.npy", real_s_mz)
        np.save(out / "real_s_int.npy", real_s_int)
        np.save(out / "real_s_len.npy", real_s_len)
        np.save(out / "real_s_pmz.npy", real_s_pmz)
        np.save(out / "real_s_pol.npy", real_s_pol)

        np.save(out / "owner_mol_id.npy", owner_mol_arr)
        np.save(out / "owner_source.npy", owner_src_arr)
        np.save(out / "owner_src_idx.npy", owner_sidx_arr)
        np.save(out / "owner_weight.npy", owner_w_arr)
        np.save(out / "owner_is_conj.npy", owner_conj_arr)
        np.save(out / "owner_is_val.npy", owner_is_val)
        np.save(out / "owner_pair_off.npy", owner_poff_arr)
        np.save(out / "pair_e_id.npy", np.asarray(pair_e_id, dtype=np.int32))
        np.save(out / "pair_n_id.npy", np.asarray(pair_n_id, dtype=np.int32))
        np.save(out / "pair_kind.npy", np.asarray(pair_kind, dtype=np.int8))

        manifest = {
            "n_unique_mols": n_mols,
            "n_valid_mols": int(mols_valid.sum()),
            "n_owners_total": n_owners,
            "n_owners_real": int((owner_src_arr == 0).sum()),
            "n_owners_real_conj": int(((owner_src_arr == 0) & owner_conj_arr).sum()),
            "n_owners_distill": int((owner_src_arr == 1).sum()),
            "n_owners_distill_conj": int(((owner_src_arr == 1) & owner_conj_arr).sum()),
            "n_owners_val": int(owner_is_val.sum()),
            "n_real_scans": n_real_scans,
            "n_pairs_total": len(pair_e_id),
            "n_pairs_1step": int(sum(1 for k in pair_kind if k == 1)),
            "n_pairs_2step": int(sum(1 for k in pair_kind if k == 2)),
            "n_pairs_detailor": int(sum(1 for k in pair_kind if k == 3)),
            "v4_embargo_keys": len(embargo),
            "v4_overlap": 0,
            "wall_s": round(time.perf_counter() - t0, 2),
            "scope": scope.report(),
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"[6/6] Done! Saved {out} | {json.dumps(manifest, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
