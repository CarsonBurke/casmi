from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from numpy.lib.format import open_memmap

from casmi.core.chem import formula_vector, metric_keys, morgan_fingerprints, parse_formula
from casmi.pipeline.crossfit import OUT, ROOT, catalogue, roster

CAT_V2 = OUT / "catalogue_v2"
CAT_V4 = OUT / "catalogue_v4"
PROTON = 1.007276466812
_ISO_RE = re.compile(r"\[\d+[A-Za-z]")

LIB_OPEN_V2_ST = ROOT / "data/library_open_v2/structures.parquet"
ENVEDA180_PQ = ROOT / "data/raw/enveda180_zenodo/enveda-180-filtered.parquet"
OPEN_EXT_V4 = OUT / "open_ext_v4_ms2_hr.parquet"
OPEN_EXT_W2 = OUT / "open_ext_wave2_ms2_hr.parquet"
CURATED_CATIONS = OUT / "curated_cations_ext.parquet"
PC_CHARGED_PQ = OUT / "pubchem_charged_v1.parquet"
COCONUT_10_CSV = ROOT / "data/raw/coconut/coconut_csv-10-2026.csv"
COCONUT_11_ZIP = ROOT / "data/raw/coconut/coconut_csv_lite-11-2026.zip"
LOTUS_CSV = ROOT / "data/raw/lotus/260413_frozen_metadata.csv.gz"
CHEBI_TSV = ROOT / "data/raw/chebi/structures.tsv.gz"
HMDB_ZIP = ROOT / "data/raw/hmdb/structures.zip"
LIPIDMAPS_TSV = ROOT / "data/raw/lipidmaps/lipidmaps_ids_cc0-2026-11-24.tsv"
NPATLAS_TSV = ROOT / "data/raw/npatlas/NPAtlas_download.tsv"

STRUCT_PRIORITY: dict[str, int] = {
    "coconut_2026_11": 100,
    "coconut_2026": 99,
    "lotus": 95,
    "npatlas": 90,
    "hmdb": 85,
    "chebi": 80,
    "lipidmaps_2026": 75,
    "pubchem_charged": 70,
    "library_open_v2": 20,
    "enveda180": 15,
    "open_ext_v4": 10,
}

FLAG_NAMES = ("in_pubchem", "in_coconut", "in_lotus", "in_chebi", "in_hmdb", "in_lipidmaps", "in_npatlas")
FLAG_BIT = {name: (1 << i) for i, name in enumerate(FLAG_NAMES)}


def _canon_chunk(smis: list[str]) -> list[tuple[str, str, str, int, float, int]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, str, str, int, float, int]] = []
    for s in smis:
        ss = str(s or "").strip()
        if not ss or "." in ss or _ISO_RE.search(ss):
            out.append(("", "", "", 0, float("nan"), 0))
            continue
        try:
            mol = Chem.MolFromSmiles(ss)
            if mol is None:
                out.append(("", "", "", 0, float("nan"), 0))
                continue
            n_heavy = int(mol.GetNumHeavyAtoms())
            if n_heavy <= 0 or n_heavy > 96:
                out.append(("", "", "", 0, float("nan"), 0))
                continue
            chg = int(Chem.GetFormalCharge(mol))
            mass = float(Descriptors.ExactMolWt(mol)) - float(chg) * PROTON
            if not np.isfinite(mass) or mass < 50.0 or mass > 1650.0:
                out.append(("", "", "", 0, float("nan"), 0))
                continue
            form = rdMolDescriptors.CalcMolFormula(mol)
            can_smi = Chem.MolToSmiles(mol, isomericSmiles=False)
            ik = Chem.MolToInchiKey(mol)
            ik14 = ik[:14] if ik and len(ik) >= 14 else ""
            out.append((can_smi, ik14, form, chg, mass, n_heavy))
        except Exception:
            out.append(("", "", "", 0, float("nan"), 0))
    return out


def _featurize_smiles(smis: list[str], workers: int) -> list[tuple[str, str, str, int, float, int]]:
    if not smis:
        return []
    if workers <= 1 or len(smis) <= 4096:
        return _canon_chunk(smis)
    chunk = 8192
    parts = [smis[i : i + chunk] for i in range(0, len(smis), chunk)]
    with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as ex:
        res: list[tuple[str, str, str, int, float, int]] = []
        for p in ex.map(_canon_chunk, parts):
            res.extend(p)
        return res


def _find_existing_keys(query_keys: set[str], store_dir: Path, cat_v2_dir: Path) -> set[str]:
    if not query_keys:
        return set()
    ext_v2 = pl.read_parquet(cat_v2_dir / "ext.parquet", columns=["metric_key", "ik14"])
    ext_set = set(ext_v2["metric_key"].drop_nulls().to_list()) | set(ext_v2["ik14"].drop_nulls().to_list())
    found = query_keys & ext_set
    rem = query_keys - found
    if not rem:
        return found
    rem_b = np.sort(np.fromiter((k.encode("ascii", "ignore") for k in rem), dtype="S14", count=len(rem)))
    hit_mask = np.zeros(len(rem_b), dtype=np.bool_)
    for fname in ("ik14.npy", "key.npy"):
        fp = store_dir / fname
        if not fp.is_file():
            continue
        arr = np.load(fp, mmap_mode="r")
        step = 4_000_000
        for lo in range(0, len(arr), step):
            chunk = np.asarray(arr[lo : lo + step], dtype="S14")
            idx = np.searchsorted(rem_b, chunk)
            valid = idx < len(rem_b)
            if valid.any():
                vi = idx[valid]
                eq = rem_b[vi] == chunk[valid]
                if eq.any():
                    hit_mask[vi[eq]] = True
            if hit_mask.all():
                break
        if hit_mask.all():
            break
    if hit_mask.any():
        found.update(b.decode("ascii", "ignore") for b in rem_b[hit_mask].tolist())
    return found


def build_catalogue_v4(
    out_dir: Path = CAT_V4,
    *,
    cat_v2_dir: Path = CAT_V2,
    store_dir: Path = catalogue.STORE,
    workers: int = 4,
    pc_charged_all: bool = False,
) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    v2_manifest = json.loads((cat_v2_dir / "manifest.json").read_text())
    n_base = int(v2_manifest["store_rows"])
    x_v2 = int(v2_manifest["extension_rows"])
    prior_cols = list(v2_manifest["prior"])
    col_idx = {name: i for i, name in enumerate(prior_cols)}

    ext_v2_df = pl.read_parquet(cat_v2_dir / "ext.parquet")
    ext_v2_mass = np.load(cat_v2_dir / "ext_mass.npy")
    ext_v2_ok = np.load(cat_v2_dir / "ext_ok.npy").copy()
    ext_v2_fp = np.load(cat_v2_dir / "ext_fp.npy").copy()
    ext_v2_form = np.load(cat_v2_dir / "ext_formula.npy").copy()
    v2_prior = np.load(cat_v2_dir / "prior.npy", mmap_mode="r")
    ext_v2_prior = np.array(v2_prior[n_base : n_base + x_v2], dtype=np.float16, copy=True)

    bad_idx = np.flatnonzero(~ext_v2_ok)
    n_repaired = 0
    if len(bad_idx):
        bad_smis = [str(ext_v2_df["smiles"][int(i)] or "") for i in bad_idx.tolist()]
        rep_feats = _featurize_smiles(bad_smis, workers)
        rep_ok_pos: list[int] = []
        rep_smis_ok: list[str] = []
        rep_heavy_ok: list[int] = []
        for idx_local, (can_smi, _ik14, form, _chg, _m, nh) in enumerate(rep_feats):
            if can_smi and form:
                try:
                    fv = formula_vector(parse_formula(form.split("+")[0].split("-")[0]))
                    rep_ok_pos.append(int(bad_idx[idx_local]))
                    rep_smis_ok.append(can_smi)
                    rep_heavy_ok.append(nh)
                    ext_v2_form[int(bad_idx[idx_local])] = fv
                except Exception:
                    pass
        if rep_ok_pos:
            rep_fp = morgan_fingerprints(rep_smis_ok, workers)
            for j, pos in enumerate(rep_ok_pos):
                if rep_fp[j].any():
                    ext_v2_fp[pos] = rep_fp[j]
                    ext_v2_ok[pos] = True
                    ext_v2_prior[pos, col_idx["atoms"]] = np.float16(rep_heavy_ok[j] / 32.0)
                    n_repaired += 1
    print(f"[catalogue_v4] repaired {n_repaired}/{len(bad_idx)} v2 rows ({time.time() - t0:.1f}s)", flush=True)

    by_raw_k: dict[str, list] = {}

    def _add_raw(k: str, smi: str, src: str, flag_bit: int = 0, pc_counts: tuple[float, float, float, float] | None = None) -> None:
        if not k or len(k) != 14 or not smi or "." in smi or _ISO_RE.search(smi):
            return
        cur = by_raw_k.get(k)
        if cur is None:
            by_raw_k[k] = [smi, src, flag_bit, pc_counts]
        else:
            cur[2] |= flag_bit
            if STRUCT_PRIORITY.get(src, 0) > STRUCT_PRIORITY.get(cur[1], 0):
                cur[1] = src
                cur[0] = smi
            if pc_counts is not None and cur[3] is None:
                cur[3] = pc_counts

    if COCONUT_11_ZIP.is_file():
        with zipfile.ZipFile(COCONUT_11_ZIP) as zf:
            csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
            with zf.open(csv_name) as fh:
                c11 = pl.read_csv(fh, columns=["standard_inchi_key", "canonical_smiles"], infer_schema_length=1000)
        c11 = c11.with_columns(ik14=pl.col("standard_inchi_key").str.slice(0, 14)).drop_nulls().unique("ik14", keep="first")
        for k, s in zip(c11["ik14"].to_list(), c11["canonical_smiles"].to_list(), strict=True):
            _add_raw(str(k), str(s), "coconut_2026_11", FLAG_BIT["in_coconut"])
        del c11

    if COCONUT_10_CSV.is_file():
        c10 = (
            pl.read_csv(COCONUT_10_CSV, columns=["standard_inchi_key", "canonical_smiles", "exact_molecular_weight"], ignore_errors=True)
            .with_columns(ik14=pl.col("standard_inchi_key").str.slice(0, 14), mass=pl.col("exact_molecular_weight").cast(pl.Float64, strict=False))
            .filter(pl.col("ik14").is_not_null() & pl.col("canonical_smiles").is_not_null() & pl.col("mass").is_between(50.0, 1650.0))
            .unique("ik14", keep="first")
        )
        for k, s in zip(c10["ik14"].to_list(), c10["canonical_smiles"].to_list(), strict=True):
            _add_raw(str(k), str(s), "coconut_2026_11", FLAG_BIT["in_coconut"])
        del c10

    if LOTUS_CSV.is_file():
        lot = (
            pl.read_csv(LOTUS_CSV, columns=["structure_inchikey", "structure_smiles_2D", "structure_exact_mass"], ignore_errors=True)
            .with_columns(ik14=pl.col("structure_inchikey").str.slice(0, 14), mass=pl.col("structure_exact_mass").cast(pl.Float64, strict=False))
            .filter(pl.col("ik14").is_not_null() & pl.col("structure_smiles_2D").is_not_null() & pl.col("mass").is_between(50.0, 1650.0))
            .unique("ik14", keep="first")
        )
        for k, s in zip(lot["ik14"].to_list(), lot["structure_smiles_2D"].to_list(), strict=True):
            _add_raw(str(k), str(s), "lotus", FLAG_BIT["in_lotus"])
        del lot

    if NPATLAS_TSV.is_file():
        npa = (
            pl.read_csv(NPATLAS_TSV, separator="\t", columns=["compound_inchikey", "compound_smiles", "compound_accurate_mass"], ignore_errors=True)
            .with_columns(ik14=pl.col("compound_inchikey").str.slice(0, 14), mass=pl.col("compound_accurate_mass").cast(pl.Float64, strict=False))
            .filter(pl.col("ik14").is_not_null() & pl.col("compound_smiles").is_not_null() & pl.col("mass").is_between(50.0, 1650.0))
            .unique("ik14", keep="first")
        )
        for k, s in zip(npa["ik14"].to_list(), npa["compound_smiles"].to_list(), strict=True):
            _add_raw(str(k), str(s), "npatlas", FLAG_BIT["in_npatlas"])
        del npa

    if HMDB_ZIP.is_file():
        with zipfile.ZipFile(HMDB_ZIP) as zf, zf.open("structures.sdf") as raw:
            rec: dict[str, str] = {}
            cur_k: str | None = None
            for line in io.TextIOWrapper(raw, encoding="utf-8", errors="replace"):
                line = line.rstrip("\r\n")
                if line == "$$$$":
                    ik = str(rec.get("INCHI_KEY") or "")[:14]
                    smi = str(rec.get("SMILES") or "")
                    if ik and smi:
                        _add_raw(ik, smi, "hmdb", FLAG_BIT["in_hmdb"])
                    rec, cur_k = {}, None
                elif line.startswith("> <"):
                    tag = line[3 : line.index(">", 3)]
                    cur_k = tag if tag in ("INCHI_KEY", "SMILES") else None
                elif cur_k is not None and line:
                    rec[cur_k] = line
                    cur_k = None

    if CHEBI_TSV.is_file():
        ch = (
            pl.read_csv(CHEBI_TSV, separator="\t", columns=["standard_inchi_key", "smiles"], ignore_errors=True)
            .with_columns(ik14=pl.col("standard_inchi_key").str.slice(0, 14))
            .drop_nulls(["ik14", "smiles"])
            .unique("ik14", keep="first")
        )
        for k, s in zip(ch["ik14"].to_list(), ch["smiles"].to_list(), strict=True):
            _add_raw(str(k), str(s), "chebi", FLAG_BIT["in_chebi"])
        del ch

    if LIPIDMAPS_TSV.is_file():
        lm = (
            pl.read_csv(LIPIDMAPS_TSV, separator="\t", columns=["inchi_key", "smiles"], ignore_errors=True)
            .with_columns(ik14=pl.col("inchi_key").str.slice(0, 14))
            .drop_nulls(["ik14", "smiles"])
            .unique("ik14", keep="first")
        )
        for k, s in zip(lm["ik14"].to_list(), lm["smiles"].to_list(), strict=True):
            _add_raw(str(k), str(s), "lipidmaps_2026", FLAG_BIT["in_lipidmaps"])
        del lm

    if PC_CHARGED_PQ.is_file():
        pc = pl.read_parquet(PC_CHARGED_PQ)
        if not pc_charged_all:
            pc = pc.filter((pl.col("pc_literature") > 0) | (pl.col("pc_patents") > 0) | (pl.col("pc_synonyms") > 0))
        for k, s, nc, lit, pat, syn in zip(
            pc["ik14"].to_list(),
            pc["smiles"].to_list(),
            pc["pc_n_cids"].to_list(),
            pc["pc_literature"].to_list(),
            pc["pc_patents"].to_list(),
            pc["pc_synonyms"].to_list(),
            strict=True,
        ):
            _add_raw(
                str(k),
                str(s),
                "pubchem_charged",
                FLAG_BIT["in_pubchem"],
                (float(nc or 0), float(lit or 0), float(pat or 0), float(syn or 0)),
            )
        del pc

    if LIB_OPEN_V2_ST.is_file():
        st = pl.read_parquet(LIB_OPEN_V2_ST, columns=["key", "smiles"])
        for k, s in zip(st["key"].to_list(), st["smiles"].to_list(), strict=True):
            _add_raw(str(k or ""), str(s or ""), "library_open_v2", 0)
        del st

    if ENVEDA180_PQ.is_file():
        e180 = (
            pl.scan_parquet(ENVEDA180_PQ)
            .select(ik14=pl.col("inchikey").str.slice(0, 14), smiles=pl.col("smiles"))
            .drop_nulls()
            .unique("ik14", keep="first")
            .collect(engine="streaming")
        )
        for k, s in zip(e180["ik14"].to_list(), e180["smiles"].to_list(), strict=True):
            _add_raw(str(k), str(s), "enveda180", 0)
        del e180

    if CURATED_CATIONS.is_file():
        cc = pl.read_parquet(CURATED_CATIONS)
        kc_cc = "metric_key" if "metric_key" in cc.columns else "ik14"
        for r in cc.iter_rows(named=True):
            src_c = str(r.get("primary_source") or "chebi")
            fb_c = 0
            for fn_c in FLAG_NAMES:
                if r.get(fn_c):
                    fb_c |= FLAG_BIT[fn_c]
            _add_raw(str(r.get(kc_cc) or ""), str(r.get("smiles") or ""), src_c, fb_c)
        del cc

    if OPEN_EXT_V4.is_file():
        ex = pl.read_parquet(OPEN_EXT_V4, columns=["metric_key", "normalized_smiles"]).drop_nulls().unique("metric_key", keep="first")
        for k, s in zip(ex["metric_key"].to_list(), ex["normalized_smiles"].to_list(), strict=True):
            _add_raw(str(k), str(s), "open_ext_v4", 0)
        del ex

    if OPEN_EXT_W2.is_file():
        ex2 = pl.read_parquet(OPEN_EXT_W2, columns=["metric_key", "normalized_smiles"]).drop_nulls().unique("metric_key", keep="first")
        for k, s in zip(ex2["metric_key"].to_list(), ex2["normalized_smiles"].to_list(), strict=True):
            _add_raw(str(k), str(s), "open_ext_v4", 0)
        del ex2

    print(f"[catalogue_v4] merged {len(by_raw_k):,} raw candidate keys ({time.time() - t0:.1f}s)", flush=True)
    existing_raw = _find_existing_keys(set(by_raw_k.keys()), store_dir, cat_v2_dir)
    cand_items = [(k, v[0], v[1], v[2], v[3]) for k, v in by_raw_k.items() if k not in existing_raw]
    del by_raw_k, existing_raw
    print(f"[catalogue_v4] {len(cand_items):,} net-new raw candidates after store+v2 filter ({time.time() - t0:.1f}s)", flush=True)

    raw_smis = [c[1] for c in cand_items]
    feats = _featurize_smiles(raw_smis, workers)
    del raw_smis
    valid_smis: list[str] = []
    valid_meta: list[tuple] = []
    for (raw_k, _raw_s, src, fbits, pc_c), (can_smi, ik14, form, chg, mass, nh) in zip(cand_items, feats, strict=True):
        if not can_smi or not form or not np.isfinite(mass) or mass <= 0.0:
            continue
        valid_smis.append(can_smi)
        valid_meta.append((can_smi, ik14 or raw_k, form, chg, mass, nh, src, fbits, pc_c))
    del cand_items, feats
    print(f"[catalogue_v4] RDKit-featurized {len(valid_smis):,} valid candidates ({time.time() - t0:.1f}s)", flush=True)

    mks: list[str] = []
    mk_chunk = 50_000
    for lo in range(0, len(valid_smis), mk_chunk):
        hi = min(lo + mk_chunk, len(valid_smis))
        sub_mk = metric_keys(valid_smis[lo:hi], workers)
        mks.extend(k.decode() if k else "" for k in sub_mk)
        print(f"[catalogue_v4] metric_keys {hi:,}/{len(valid_smis):,} ({time.time() - t0:.1f}s)", flush=True)

    existing_mk = _find_existing_keys({mk for mk in mks if mk}, store_dir, cat_v2_dir)
    new_dedup: dict[str, list] = {}
    for mk, rec in zip(mks, valid_meta, strict=True):
        if not mk or mk in existing_mk:
            continue
        prev = new_dedup.get(mk)
        if prev is None:
            new_dedup[mk] = list(rec)
        else:
            prev[7] |= rec[7]
            if STRUCT_PRIORITY.get(rec[6], 0) > STRUCT_PRIORITY.get(prev[6], 0):
                prev[6] = rec[6]
            if rec[8] is not None:
                if prev[8] is None:
                    prev[8] = rec[8]
                else:
                    prev[8] = (
                        prev[8][0] + rec[8][0],
                        prev[8][1] + rec[8][1],
                        prev[8][2] + rec[8][2],
                        max(prev[8][3], rec[8][3]),
                    )
    del mks, valid_smis, valid_meta, existing_mk

    new_mks = list(new_dedup.keys())
    new_recs = [new_dedup[k] for k in new_mks]
    del new_dedup
    n_new = len(new_mks)
    print(f"[catalogue_v4] canonicalized {n_new:,} net-new unique metric_keys ({time.time() - t0:.1f}s)", flush=True)

    new_smis = [r[0] for r in new_recs]
    new_fp = np.zeros((n_new, 32), dtype=np.uint64)
    fp_chunk = 100_000
    for lo in range(0, n_new, fp_chunk):
        hi = min(lo + fp_chunk, n_new)
        new_fp[lo:hi] = morgan_fingerprints(new_smis[lo:hi], workers)
    new_ok = new_fp.any(axis=1)
    new_form = np.zeros((n_new, 16), dtype=np.int16)
    for i, r in enumerate(new_recs):
        try:
            new_form[i] = formula_vector(parse_formula(r[2].split("+")[0].split("-")[0]))
        except Exception:
            new_ok[i] = False
    new_mass = np.array([r[4] for r in new_recs], dtype=np.float64)
    new_prior = np.zeros((n_new, len(prior_cols)), dtype=np.float16)
    if n_new:
        fbits_arr = np.array([r[7] for r in new_recs], dtype=np.int32)
        for fname in FLAG_NAMES:
            if fname in col_idx:
                new_prior[:, col_idx[fname]] = ((fbits_arr & FLAG_BIT[fname]) != 0).astype(np.float16)
        new_prior[:, col_idx["atoms"]] = np.array([r[5] / 32.0 for r in new_recs], dtype=np.float16)
        nc_a = np.zeros(n_new, dtype=np.float64)
        lit_a = np.zeros(n_new, dtype=np.float64)
        pat_a = np.zeros(n_new, dtype=np.float64)
        syn_a = np.zeros(n_new, dtype=np.float64)
        for i, r in enumerate(new_recs):
            pc_c = r[8]
            if pc_c is not None:
                nc_a[i], lit_a[i], pat_a[i], syn_a[i] = pc_c
        for cname, arr_v in (
            ("log1p_pc_n_cids", nc_a),
            ("log1p_pc_literature", lit_a),
            ("log1p_pc_patents", pat_a),
            ("log1p_pc_synonyms", syn_a),
        ):
            if cname in col_idx:
                new_prior[:, col_idx[cname]] = np.log1p(np.maximum(arr_v, 0.0)).astype(np.float16)
        coco_idx = np.flatnonzero(((fbits_arr & FLAG_BIT["in_coconut"]) != 0) & new_ok)
        if len(coco_idx):
            npl = catalogue.compute_np_likeness([new_smis[i] for i in coco_idx.tolist()], workers)
            fin = np.isfinite(npl)
            new_prior[coco_idx[fin], col_idx["np_likeness"]] = npl[fin].astype(np.float16)
            new_prior[coco_idx[fin], col_idx["has_np_likeness"]] = np.float16(1.0)

    new_ext_df = pl.DataFrame(
        {
            "metric_key": new_mks,
            "ik14": [r[1] for r in new_recs],
            "smiles": new_smis,
            "formula": [r[2] for r in new_recs],
            "charge": pl.Series([r[3] for r in new_recs], dtype=pl.Int32),
            "primary_source": [r[6] for r in new_recs],
        }
    )
    del new_recs, new_smis

    all_ext_df = pl.concat([ext_v2_df, new_ext_df], how="vertical_relaxed")
    all_mass = np.concatenate([ext_v2_mass, new_mass])
    all_fp = np.concatenate([ext_v2_fp, new_fp], axis=0)
    all_form = np.concatenate([ext_v2_form, new_form], axis=0)
    all_ok = np.concatenate([ext_v2_ok, new_ok])
    all_ext_prior = np.concatenate([ext_v2_prior, new_prior], axis=0)
    del ext_v2_df, new_ext_df, ext_v2_fp, new_fp, ext_v2_form, new_form, ext_v2_prior, new_prior

    ord_idx = np.lexsort((np.asarray(all_ext_df["metric_key"].to_list(), dtype=object), all_mass))
    all_ext_df = all_ext_df[ord_idx.tolist()]
    all_mass = np.ascontiguousarray(all_mass[ord_idx], dtype=np.float64)
    all_fp = np.ascontiguousarray(all_fp[ord_idx], dtype=np.uint64)
    all_form = np.ascontiguousarray(all_form[ord_idx], dtype=np.int16)
    all_ok = np.ascontiguousarray(all_ok[ord_idx], dtype=np.bool_)
    all_ext_prior = np.ascontiguousarray(all_ext_prior[ord_idx], dtype=np.float16)

    x_tot = int(all_ext_df.height)
    prior_path = out_dir / "prior.npy"
    prior_tmp = prior_path.with_name(f".{prior_path.name}.{os.getpid()}.tmp")
    out_prior = open_memmap(prior_tmp, mode="w+", dtype=np.float16, shape=(n_base + x_tot, len(prior_cols)))
    chunk_rows = 4_000_000
    for lo in range(0, n_base, chunk_rows):
        hi = min(lo + chunk_rows, n_base)
        out_prior[lo:hi] = v2_prior[lo:hi]
    out_prior[n_base : n_base + x_tot] = all_ext_prior
    out_prior.flush()
    del out_prior, v2_prior
    os.replace(prior_tmp, prior_path)

    catalogue._atomic_save_npy(out_dir / "ext_fp.npy", all_fp)
    catalogue._atomic_save_npy(out_dir / "ext_formula.npy", all_form)
    catalogue._atomic_save_npy(out_dir / "ext_mass.npy", all_mass)
    catalogue._atomic_save_npy(out_dir / "ext_ok.npy", all_ok)
    all_ext_df.write_parquet(out_dir / "ext.parquet")

    r_df = roster.load()
    sd_keys = set(r_df.filter(pl.col("store_dropped"))["key"].drop_nulls().to_list())
    ab_chg_keys = set(r_df.filter((pl.col("absent") | (pl.col("truth_row") < 0)) & (pl.col("charge") != 0))["key"].drop_nulls().to_list())
    ext_mk_set = set(all_ext_df["metric_key"].drop_nulls().to_list())
    src_counts = dict(all_ext_df.group_by("primary_source").len().sort("len", descending=True).iter_rows())
    manifest = {
        "schema": "catalogue-v4",
        "store_build": v2_manifest["store_build"],
        "store_rows": n_base,
        "extension_rows": x_tot,
        "extension_unreadable": int((~all_ok).sum()),
        "extension_repaired_from_v2": n_repaired,
        "extension_net_new_v4": n_new,
        "roster_store_dropped_recovered": len(sd_keys & ext_mk_set),
        "roster_store_dropped_total": len(sd_keys),
        "roster_absent_charged_recovered": len(ab_chg_keys & ext_mk_set),
        "roster_absent_charged_total": len(ab_chg_keys),
        "prior": prior_cols,
        "sources": list(src_counts.keys()),
        "source_counts": src_counts,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[catalogue_v4] done in {time.time() - t0:.1f}s: {json.dumps(manifest, indent=2)}", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=CAT_V4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pc-charged-all", action="store_true")
    args = ap.parse_args()
    build_catalogue_v4(args.out_dir, workers=args.workers, pc_charged_all=args.pc_charged_all)


if __name__ == "__main__":
    main()
