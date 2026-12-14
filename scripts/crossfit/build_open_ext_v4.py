from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.core.chem import metric_keys, normalize_adduct_alias
from casmi.core.data import enveda180, gnps
from casmi.core.data.hmdb import NIST_ORIGIN, VENDOR
from casmi.pipeline.crossfit import OUT, ROOT, c1_gate

PROTON = 1.007276466812
_ISO_RE = re.compile(r"\[\d+[A-Za-z]")

TRAIN_PQ = ROOT / "data/raw/competition/train.parquet"
LIB_OPEN_V2 = ROOT / "data/library_open_v2"
MASSBANK_2026 = ROOT / "data/raw/massbank_2026/massbank_2026_11_netnew_ms2_hr.parquet"
CLEAN_EXT_V1 = ROOT / "data/cache/clean_ext_spectral_lib_v1.parquet"
ENVEDA180_PQ = ROOT / "data/raw/enveda180_zenodo/enveda-180-filtered.parquet"
MSG15_TSV = ROOT / "data/raw/massspecgym/MassSpecGym1.5.tsv"
GNPS_EXT_DIR = ROOT / "data/tmp/public_nb532_ds/casmi26-extlib-gnps-full"
GNPS2_RAW = ROOT / "data/raw/gnps2"
EXT_CANON_CACHE = OUT / "extlib_canon_keys_v1.parquet"

OUT_V4 = OUT / "open_ext_v4_ms2_hr.parquet"

CANONICAL_TIMSTOF_ADDUCTS: frozenset[str] = frozenset(
    {
        "[M+H]+",
        "[M-H]-",
        "[M+CH2O2-H]-",
        "[M+Na]+",
        "[M+NH4]+",
        "[M+Cl]-",
        "[M+K]+",
        "[M+C2H4O2-H]-",
        "[M-H2O+H]+",
        "[M-H2O-H]-",
    }
)

GNPS2_WAVE2_LIBS: tuple[str, ...] = (
    "REFRAME-POSITIVE-LIBRARY",
    "REFRAME-NEGATIVE-LIBRARY",
    "BIRMINGHAM-UHPLC-MS-POS",
    "BIRMINGHAM-UHPLC-MS-NEG",
)

UNIFIED_COLS = (
    "source",
    "metric_key",
    "inchikey14",
    "normalized_smiles",
    "molecular_formula",
    "mass",
    "ionization_mode",
    "instrument_type",
    "adduct",
    "precursor_mz",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "high_res",
    "admissible",
)


def _norm_mode(pol: int) -> str:
    return "positive" if pol > 0 else ("negative" if pol < 0 else "")


def _clean_mol_map(smis: list[str]) -> dict[str, tuple[str, str, float, float]]:
    out: dict[str, tuple[str, str, float, float]] = {}
    for s in smis:
        ss = str(s or "").strip()
        if not ss or "." in ss or _ISO_RE.search(ss):
            continue
        mol = Chem.MolFromSmiles(ss)
        if mol is None:
            continue
        ik = Chem.MolToInchiKey(mol)
        if not ik or len(ik) < 14:
            continue
        raw_em = float(ExactMolWt(mol))
        chg = int(Chem.GetFormalCharge(mol))
        em = raw_em - float(chg) * PROTON
        if not np.isfinite(em) or em <= 0.0 or not np.isfinite(raw_em) or raw_em <= 0.0:
            continue
        out[ss] = (ik[:14], str(CalcMolFormula(mol) or ""), em, raw_em)
    return out


def _pmz_matches_mass(pmz: float, add_s: str, pol: int, em: float, raw_em: float | None = None) -> tuple[bool, float]:
    if not np.isfinite(pmz) or pmz <= 0.0 or not np.isfinite(em) or em <= 0.0:
        return False, em
    add_norm = normalize_adduct_alias(add_s)
    if add_norm in ("[M]+", "[M]-") and raw_em is not None and np.isfinite(raw_em) and raw_em > 0.0:
        if abs(pmz - raw_em) <= max(0.01, 25e-6 * raw_em):
            return True, raw_em
    qnm = c1_gate.query_neutral_mass(pmz, add_s, pol=pol)
    if not np.isfinite(qnm) or qnm <= 0.0:
        return False, em
    return abs(qnm - em) <= max(0.01, 25e-6 * em), em


def _gnps2_adduct(name: str, mode_s: str) -> str:
    s = str(name or "").strip()
    if not s:
        return "[M-H]-" if mode_s == "negative" else "[M+H]+"
    tok = s.split()[-1].strip()
    if tok.startswith("[") and (tok.endswith("+") or tok.endswith("-")):
        return normalize_adduct_alias(tok)
    if tok.startswith("M") and len(tok) <= 20:
        sign = "-" if mode_s == "negative" else "+"
        return normalize_adduct_alias(f"[{tok}]{sign}")
    return "[M-H]-" if mode_s == "negative" else "[M+H]+"


def build_open_ext_v4(workers: int = 4) -> dict:
    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    stats: dict[str, object] = {}

    st_v2 = pl.read_parquet(LIB_OPEN_V2 / "structures.parquet", columns=["key", "train_ik14s"])
    own_map: dict[str, str] = {}
    for k, tiks in zip(st_v2["key"].to_list(), st_v2["train_ik14s"].to_list(), strict=True):
        if k:
            own_map[str(k)] = str(k)
        if tiks:
            for t in tiks:
                if t:
                    own_map[str(t)] = str(k)
    if EXT_CANON_CACHE.is_file():
        ec = pl.read_parquet(EXT_CANON_CACHE)
        for rk, ck in zip(ec["raw_ik14"].to_list(), ec["canon_key"].to_list(), strict=True):
            if rk and ck and str(rk) not in own_map:
                own_map[str(rk)] = str(ck)

    tr_meta = pl.read_parquet(TRAIN_PQ, columns=["inchikey14", "instrument_type", "ionization_mode", "adduct"])
    tr_keys: set[str] = set()
    tr_neg_keys: set[str] = set()
    tims_pos_keys: set[str] = set()
    tims_neg_keys: set[str] = set()
    tims_key_adducts: set[tuple[str, str]] = set()
    for ik, inst, mode, add in zip(
        tr_meta["inchikey14"].fill_null("").to_list(),
        tr_meta["instrument_type"].fill_null("").to_list(),
        tr_meta["ionization_mode"].fill_null("").to_list(),
        tr_meta["adduct"].fill_null("").to_list(),
        strict=True,
    ):
        if not ik:
            continue
        k = own_map.get(ik, ik)
        tr_keys.add(k)
        pol = c1_gate.polarity_code(mode, add)
        if pol < 0:
            tr_neg_keys.add(k)
        if "tims" in inst.lower():
            na = normalize_adduct_alias(str(add or ""))
            if na:
                tims_key_adducts.add((k, na))
            if pol < 0:
                tims_neg_keys.add(k)
            elif pol > 0:
                tims_pos_keys.add(k)
    del tr_meta

    sp_v2 = pl.read_parquet(LIB_OPEN_V2 / "spectra.parquet", columns=["mol_id", "high_res", "mode", "adduct", "instrument"])
    st_m = pl.read_parquet(LIB_OPEN_V2 / "structures.parquet", columns=["mol_id", "key"])
    v2_j = sp_v2.filter(pl.col("high_res").fill_null(False)).join(st_m, on="mol_id", how="inner")
    v2_neg_keys: set[str] = set()
    for vk, vm, va, vi in zip(
        v2_j["key"].fill_null("").to_list(),
        v2_j["mode"].fill_null("").to_list(),
        v2_j["adduct"].fill_null("").to_list(),
        v2_j["instrument"].fill_null("").to_list(),
        strict=True,
    ):
        if not vk:
            continue
        pol = c1_gate.polarity_code(vm, va)
        if pol < 0:
            v2_neg_keys.add(vk)
        if "tims" in vi.lower():
            na = normalize_adduct_alias(str(va or ""))
            if na:
                tims_key_adducts.add((vk, na))
            if pol < 0:
                tims_neg_keys.add(vk)
            elif pol > 0:
                tims_pos_keys.add(vk)

    c1_neg_keys = tr_neg_keys | v2_neg_keys
    c1_existing_keys: set[str] = set(tr_keys) | set(v2_j["key"].drop_nulls().to_list())
    if MASSBANK_2026.is_file():
        mb26 = pl.read_parquet(MASSBANK_2026, columns=["metric_key", "ionization_mode"])
        c1_existing_keys.update(mb26["metric_key"].drop_nulls().to_list())
        c1_neg_keys.update(
            mb26.filter(pl.col("ionization_mode").fill_null("").str.to_lowercase() == "negative")["metric_key"]
            .drop_nulls()
            .to_list()
        )
    print(
        f"[open_ext_v4] base: c1_all={len(c1_existing_keys):,}, c1_neg={len(c1_neg_keys):,}, "
        f"tims_pos={len(tims_pos_keys):,}, tims_neg={len(tims_neg_keys):,} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    parts: list[pl.DataFrame] = []

    if CLEAN_EXT_V1.is_file():
        ce = pl.read_parquet(CLEAN_EXT_V1).filter(pl.col("source") == "lipidmaps_standards")
        if ce.height > 0:
            u_smis = ce["smiles"].drop_nulls().unique().to_list()
            mol_info = _clean_mol_map(u_smis)
            u_mks = [k.decode() if k else "" for k in metric_keys(list(mol_info.keys()), workers)]
            smi_to_mk = dict(zip(mol_info.keys(), u_mks, strict=True))
            rows_lm: list[dict] = []
            for r in ce.iter_rows(named=True):
                smi = str(r["smiles"] or "").strip()
                info = mol_info.get(smi)
                if info is None:
                    continue
                ik, form, em, raw_em = info
                mk = smi_to_mk.get(smi) or str(r["metric_key"] or "") or own_map.get(ik, ik)
                if not mk:
                    continue
                add_s = normalize_adduct_alias(str(r["adduct"] or ""))
                pol = c1_gate.polarity_code(str(r["mode"] or ""), add_s)
                if pol == 0:
                    continue
                pmz = float(r["precursor_mz"]) if r["precursor_mz"] is not None else float("nan")
                pmz_ok, em = _pmz_matches_mass(pmz, add_s, pol, em, raw_em)
                if not pmz_ok:
                    continue
                mzs = r["mz"] or []
                ins = r["intensity"] or []
                k_n = min(len(mzs), len(ins))
                if k_n < 2:
                    continue
                ia = np.asarray(ins[:k_n], dtype=np.float64)
                mx = float(ia.max())
                if not np.isfinite(mx) or mx <= 0.0:
                    continue
                rows_lm.append(
                    {
                        "source": "lipidmaps_standards",
                        "metric_key": mk,
                        "inchikey14": ik,
                        "normalized_smiles": smi,
                        "molecular_formula": form,
                        "mass": float(em),
                        "ionization_mode": _norm_mode(pol),
                        "instrument_type": str(r["instrument"] or "Orbitrap"),
                        "adduct": add_s,
                        "precursor_mz": pmz,
                        "ms2_mzs": [float(x) for x in mzs[:k_n]],
                        "ms2_normalized_intensities": (ia / mx).tolist(),
                        "high_res": True,
                        "admissible": True,
                    }
                )
            if rows_lm:
                lm_df = pl.DataFrame(rows_lm).select(*UNIFIED_COLS)
                parts.append(lm_df)
                stats["lipidmaps_standards"] = {"rows": lm_df.height, "unique_keys": int(lm_df["metric_key"].n_unique())}
                c1_existing_keys.update(lm_df["metric_key"].drop_nulls().to_list())
                c1_neg_keys.update(
                    lm_df.filter(pl.col("ionization_mode") == "negative")["metric_key"].drop_nulls().to_list()
                )
                print(f"[open_ext_v4] lipidmaps_standards: {stats['lipidmaps_standards']}", flush=True)

    if ENVEDA180_PQ.is_file():
        e_scan = (
            pl.scan_parquet(ENVEDA180_PQ)
            .select("pepmass", "adduct", "ionmode", "inchikey", "smiles", "formula", "mzs", "intensities")
            .with_columns(ik14=pl.col("inchikey").str.slice(0, 14))
            .collect(engine="streaming")
        )
        u_raw_add = e_scan["adduct"].drop_nulls().unique().to_list()
        e_add_map = {a: normalize_adduct_alias(enveda180.formula_adduct(str(a))) for a in u_raw_add}
        ik_list = e_scan["ik14"].fill_null("").to_list()
        ion_list = e_scan["ionmode"].fill_null("").to_list()
        add_list = e_scan["adduct"].fill_null("").to_list()
        keep_idx: list[int] = []
        for idx_r, (ik, im, a_raw) in enumerate(zip(ik_list, ion_list, add_list, strict=True)):
            if not ik:
                continue
            k = own_map.get(ik, ik)
            na = e_add_map.get(a_raw, "")
            is_neg = "neg" in im.lower()
            miss_pol = (k not in tims_neg_keys) if is_neg else (k not in tims_pos_keys)
            miss_add = (na in CANONICAL_TIMSTOF_ADDUCTS) and ((k, na) not in tims_key_adducts)
            if (k not in c1_existing_keys) or miss_pol or miss_add:
                keep_idx.append(idx_r)
        if keep_idx:
            sub_e = e_scan[keep_idx]
            u_smis = sub_e["smiles"].drop_nulls().unique().to_list()
            mol_info = _clean_mol_map(u_smis)
            u_mks = [k.decode() if k else "" for k in metric_keys(list(mol_info.keys()), workers)]
            smi_to_mk = dict(zip(mol_info.keys(), u_mks, strict=True))
            rows_e: list[dict] = []
            for r in sub_e.iter_rows(named=True):
                smi = str(r["smiles"] or "").strip()
                info = mol_info.get(smi)
                if info is None:
                    continue
                ik, form, em, raw_em = info
                mk = smi_to_mk.get(smi) or own_map.get(ik, ik)
                if not mk:
                    continue
                pmz = float(r["pepmass"]) if r["pepmass"] is not None else float("nan")
                add_s = e_add_map.get(str(r["adduct"] or ""), "")
                mode_s = enveda180.ION_MODES.get(str(r["ionmode"] or ""), "")
                pol = c1_gate.polarity_code(mode_s, add_s)
                pmz_ok, em = _pmz_matches_mass(pmz, add_s, pol, em, raw_em)
                if pol == 0 or not pmz_ok:
                    continue
                mzs = r["mzs"] or []
                ins = r["intensities"] or []
                k_n = min(len(mzs), len(ins))
                if k_n < 2:
                    continue
                ia = np.asarray(ins[:k_n], dtype=np.float64)
                mx = float(ia.max())
                if not np.isfinite(mx) or mx <= 0.0:
                    continue
                rows_e.append(
                    {
                        "source": "enveda180_tims_gap",
                        "metric_key": mk,
                        "inchikey14": ik,
                        "normalized_smiles": smi,
                        "molecular_formula": form,
                        "mass": float(em),
                        "ionization_mode": _norm_mode(pol),
                        "instrument_type": "timsTOF",
                        "adduct": add_s or ("[M-H]-" if pol < 0 else "[M+H]+"),
                        "precursor_mz": pmz,
                        "ms2_mzs": [float(x) for x in mzs[:k_n]],
                        "ms2_normalized_intensities": (ia / mx).tolist(),
                        "high_res": True,
                        "admissible": True,
                    }
                )
            if rows_e:
                e_df = pl.DataFrame(rows_e).select(*UNIFIED_COLS)
                parts.append(e_df)
                stats["enveda180_tims_gap"] = {
                    "rows": e_df.height,
                    "unique_keys": int(e_df["metric_key"].n_unique()),
                    "neg_rows": int((e_df["ionization_mode"] == "negative").sum()),
                    "netnew_keys_vs_c1": len(set(e_df["metric_key"].to_list()) - c1_existing_keys),
                }
                c1_existing_keys.update(e_df["metric_key"].drop_nulls().to_list())
                c1_neg_keys.update(
                    e_df.filter(pl.col("ionization_mode") == "negative")["metric_key"].drop_nulls().to_list()
                )
                print(f"[open_ext_v4] enveda180_tims_gap: {stats['enveda180_tims_gap']}", flush=True)

    if MSG15_TSV.is_file():
        msg_raw = pl.read_csv(
            MSG15_TSV,
            separator="\t",
            columns=["mzs", "intensities", "smiles", "inchikey", "formula", "precursor_mz", "adduct", "instrument_type"],
            schema_overrides={
                "mzs": pl.String,
                "intensities": pl.String,
                "smiles": pl.String,
                "inchikey": pl.String,
                "formula": pl.String,
                "precursor_mz": pl.Float64,
                "adduct": pl.String,
                "instrument_type": pl.String,
            },
        ).with_columns(ik14=pl.col("inchikey").str.slice(0, 14))
        ik_m = msg_raw["ik14"].fill_null("").to_list()
        keep_m = [i for i, ik in enumerate(ik_m) if ik and own_map.get(ik, ik) not in c1_existing_keys]
        if keep_m:
            sub_m = msg_raw[keep_m]
            u_smis = sub_m["smiles"].drop_nulls().unique().to_list()
            mol_info = _clean_mol_map(u_smis)
            u_mks = [k.decode() if k else "" for k in metric_keys(list(mol_info.keys()), workers)]
            smi_to_mk = dict(zip(mol_info.keys(), u_mks, strict=True))
            rows_m: list[dict] = []
            for r in sub_m.iter_rows(named=True):
                smi = str(r["smiles"] or "").strip()
                info = mol_info.get(smi)
                if info is None:
                    continue
                ik, form, em, raw_em = info
                mk = smi_to_mk.get(smi) or own_map.get(ik, ik)
                if not mk or mk in c1_existing_keys:
                    continue
                pmz = float(r["precursor_mz"]) if r["precursor_mz"] is not None else float("nan")
                add_s = normalize_adduct_alias(str(r["adduct"] or "[M+H]+"))
                pol = c1_gate.polarity_code(None, add_s)
                pmz_ok, em = _pmz_matches_mass(pmz, add_s, pol, em, raw_em)
                if pol == 0 or not pmz_ok:
                    continue
                mzs_s = str(r["mzs"] or "")
                ins_s = str(r["intensities"] or "")
                if not mzs_s or not ins_s:
                    continue
                try:
                    ma = [float(x) for x in mzs_s.split(",") if x]
                    ia = np.asarray([float(x) for x in ins_s.split(",") if x], dtype=np.float64)
                except ValueError:
                    continue
                k_n = min(len(ma), len(ia))
                if k_n < 2:
                    continue
                ia = ia[:k_n]
                mx = float(ia.max())
                if not np.isfinite(mx) or mx <= 0.0:
                    continue
                rows_m.append(
                    {
                        "source": "massspecgym15_netnew",
                        "metric_key": mk,
                        "inchikey14": ik,
                        "normalized_smiles": smi,
                        "molecular_formula": form,
                        "mass": float(em),
                        "ionization_mode": _norm_mode(pol),
                        "instrument_type": str(r["instrument_type"] or "Orbitrap"),
                        "adduct": add_s,
                        "precursor_mz": pmz,
                        "ms2_mzs": ma[:k_n],
                        "ms2_normalized_intensities": (ia / mx).tolist(),
                        "high_res": True,
                        "admissible": True,
                    }
                )
            if rows_m:
                m_df = pl.DataFrame(rows_m).select(*UNIFIED_COLS)
                parts.append(m_df)
                stats["massspecgym15_netnew"] = {"rows": m_df.height, "unique_keys": int(m_df["metric_key"].n_unique())}
                c1_existing_keys.update(m_df["metric_key"].drop_nulls().to_list())
                c1_neg_keys.update(
                    m_df.filter(pl.col("ionization_mode") == "negative")["metric_key"].drop_nulls().to_list()
                )
                print(f"[open_ext_v4] massspecgym15_netnew: {stats['massspecgym15_netnew']}", flush=True)

    if GNPS_EXT_DIR.is_dir() and (GNPS_EXT_DIR / "ext_meta.parquet").is_file():
        gm = pl.read_parquet(GNPS_EXT_DIR / "ext_meta.parquet")
        gmz = np.load(GNPS_EXT_DIR / "ext_mz.npy", mmap_mode="r")
        gin = np.load(GNPS_EXT_DIR / "ext_in.npy", mmap_mode="r")
        iks = gm["inchikey14"].fill_null("").to_list()
        keep_g = [i for i, ik in enumerate(iks) if ik and own_map.get(ik, ik) not in c1_existing_keys]
        if keep_g:
            sub_g = gm[keep_g]
            u_smis = sub_g["normalized_smiles"].drop_nulls().unique().to_list()
            mol_info = _clean_mol_map(u_smis)
            u_mks = [k.decode() if k else "" for k in metric_keys(list(mol_info.keys()), workers)]
            smi_to_mk = dict(zip(mol_info.keys(), u_mks, strict=True))
            rows_g: list[dict] = []
            for local_i, orig_r in enumerate(keep_g):
                smi = str(sub_g["normalized_smiles"][local_i] or "").strip()
                info = mol_info.get(smi)
                if info is None:
                    continue
                ik, form, em, raw_em = info
                mk = smi_to_mk.get(smi) or own_map.get(ik, ik)
                if not mk or mk in c1_existing_keys:
                    continue
                raw_pmz_g = sub_g["precursor_mz"][local_i]
                pmz = float(raw_pmz_g) if raw_pmz_g is not None else float("nan")
                add_s = normalize_adduct_alias(str(sub_g["adduct"][local_i] or "[M+H]+"))
                mode_s = str(sub_g["ionization_mode"][local_i] or "")
                pol = c1_gate.polarity_code(mode_s, add_s)
                pmz_ok, em = _pmz_matches_mass(pmz, add_s, pol, em, raw_em)
                if pol == 0 or not pmz_ok:
                    continue
                ma_raw = np.asarray(gmz[orig_r], dtype=np.float64)
                ia_raw = np.asarray(gin[orig_r], dtype=np.float64)
                valid_p = np.isfinite(ma_raw) & (ma_raw > 0.0) & np.isfinite(ia_raw) & (ia_raw > 0.0)
                if int(valid_p.sum()) < 2:
                    continue
                ma = ma_raw[valid_p]
                ia = ia_raw[valid_p]
                ia = ia * ia
                mx = float(ia.max())
                if not np.isfinite(mx) or mx <= 0.0:
                    continue
                rows_g.append(
                    {
                        "source": "gnps_extlib_netnew",
                        "metric_key": mk,
                        "inchikey14": ik,
                        "normalized_smiles": smi,
                        "molecular_formula": form,
                        "mass": float(em),
                        "ionization_mode": _norm_mode(pol),
                        "instrument_type": "Orbitrap",
                        "adduct": add_s,
                        "precursor_mz": pmz,
                        "ms2_mzs": ma.tolist(),
                        "ms2_normalized_intensities": (ia / mx).tolist(),
                        "high_res": True,
                        "admissible": True,
                    }
                )
            if rows_g:
                g_df = pl.DataFrame(rows_g).select(*UNIFIED_COLS)
                parts.append(g_df)
                stats["gnps_extlib_netnew"] = {"rows": g_df.height, "unique_keys": int(g_df["metric_key"].n_unique())}
                c1_existing_keys.update(g_df["metric_key"].drop_nulls().to_list())
                c1_neg_keys.update(
                    g_df.filter(pl.col("ionization_mode") == "negative")["metric_key"].drop_nulls().to_list()
                )
                print(f"[open_ext_v4] gnps_extlib_netnew: {stats['gnps_extlib_netnew']}", flush=True)

    for lib_name in GNPS2_WAVE2_LIBS:
        mgf = GNPS2_RAW / lib_name / f"{lib_name}.mgf"
        if not mgf.is_file():
            continue
        gdf = gnps.read_library(mgf)
        gdf = gdf.filter(
            (pl.col("ms_level").fill_null("2") == "2")
            & (pl.col("quality").cast(pl.Int64, strict=False) == 1)
            & pl.col("smiles").is_not_null()
            & (pl.col("mz").list.len() >= 2)
        )
        if gdf.is_empty():
            continue
        u_smis = gdf["smiles"].drop_nulls().unique().to_list()
        mol_info = _clean_mol_map(u_smis)
        u_mks = [k.decode() if k else "" for k in metric_keys(list(mol_info.keys()), workers)]
        smi_to_mk = dict(zip(mol_info.keys(), u_mks, strict=True))
        rows_w: list[dict] = []
        for r in gdf.iter_rows(named=True):
            txt = f"{r['name'] or ''} {r['pi'] or ''} {r['collector'] or ''} {r['filename'] or ''}"
            if NIST_ORIGIN.search(txt) or VENDOR.search(txt):
                continue
            smi = str(r["smiles"] or "").strip()
            info = mol_info.get(smi)
            if info is None:
                continue
            ik, form, em, raw_em = info
            mk = smi_to_mk.get(smi) or own_map.get(ik, ik)
            if not mk:
                continue
            mode_raw = str(r["ionization_mode"] or "").strip().lower()
            add_s = _gnps2_adduct(str(r["name"] or ""), mode_raw)
            pol = c1_gate.polarity_code(mode_raw, add_s)
            if pol == 0:
                continue
            is_new_key = mk not in c1_existing_keys
            is_new_neg = (pol < 0) and (mk not in c1_neg_keys)
            if not (is_new_key or is_new_neg):
                continue
            try:
                pmz = float(str(r["precursor"] or "").split()[0])
            except (ValueError, IndexError):
                continue
            pmz_ok, em = _pmz_matches_mass(pmz, add_s, pol, em, raw_em)
            if not pmz_ok:
                continue
            mzs = r["mz"] or []
            ins = r["intensity"] or []
            k_n = min(len(mzs), len(ins))
            if k_n < 2:
                continue
            ia = np.asarray(ins[:k_n], dtype=np.float64)
            mx = float(ia.max())
            if not np.isfinite(mx) or mx <= 0.0:
                continue
            rows_w.append(
                {
                    "source": f"gnps2_{lib_name.lower()}",
                    "metric_key": mk,
                    "inchikey14": ik,
                    "normalized_smiles": smi,
                    "molecular_formula": form,
                    "mass": float(em),
                    "ionization_mode": _norm_mode(pol),
                    "instrument_type": str(r["instrument_type"] or "Orbitrap"),
                    "adduct": add_s,
                    "precursor_mz": pmz,
                    "ms2_mzs": [float(x) for x in mzs[:k_n]],
                    "ms2_normalized_intensities": (ia / mx).tolist(),
                    "high_res": True,
                    "admissible": True,
                }
            )
        if rows_w:
            w_df = pl.DataFrame(rows_w).select(*UNIFIED_COLS)
            parts.append(w_df)
            stats[f"gnps2_{lib_name.lower()}"] = {
                "rows": w_df.height,
                "unique_keys": int(w_df["metric_key"].n_unique()),
                "neg_rows": int((w_df["ionization_mode"] == "negative").sum()),
            }
            c1_existing_keys.update(w_df["metric_key"].drop_nulls().to_list())
            c1_neg_keys.update(
                w_df.filter(pl.col("ionization_mode") == "negative")["metric_key"].drop_nulls().to_list()
            )
            print(f"[open_ext_v4] {lib_name}: {stats[f'gnps2_{lib_name.lower()}']}", flush=True)

    if parts:
        combined = pl.concat(parts, how="vertical_relaxed")
        OUT_V4.parent.mkdir(parents=True, exist_ok=True)
        combined.write_parquet(OUT_V4)
        stats["total_rows"] = combined.height
        stats["total_unique_keys"] = int(combined["metric_key"].n_unique())
        stats["total_neg_rows"] = int((combined["ionization_mode"] == "negative").sum())
        stats["elapsed_s"] = round(time.time() - t0, 2)
        OUT_V4.with_suffix(".meta.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(
            f"[open_ext_v4] wrote {OUT_V4}: {combined.height:,} rows, "
            f"{combined['metric_key'].n_unique():,} keys in {time.time() - t0:.1f}s",
            flush=True,
        )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    print(json.dumps(build_open_ext_v4(workers=args.workers), indent=2))


if __name__ == "__main__":
    main()
