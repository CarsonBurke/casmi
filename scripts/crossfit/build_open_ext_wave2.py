from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

from casmi.core.chem import PROTON, metric_keys, normalize_adduct_alias, parse_adduct
from casmi.core.data import enveda180, gnps
from casmi.core.data.domains import instrument_domain
from casmi.core.data.hmdb import NIST_ORIGIN, VENDOR
from casmi.pipeline.crossfit import OUT, ROOT, c1_gate

RDLogger.DisableLog("rdApp.*")

CORPUS_DIR = ROOT / "data/corpus"
LIB_OPEN_V2_DIR = ROOT / "data/library_open_v2"
MASSBANK_2026_PQ = ROOT / "data/raw/massbank_2026/massbank_2026_11_netnew_ms2_hr.parquet"
OPEN_EXT_V3_PQ = OUT / "open_ext_netnew_ms2_hr.parquet"
OPEN_EXT_V4_PQ = OUT / "open_ext_v4_ms2_hr.parquet"
EXT_CANON_CACHE = OUT / "extlib_canon_keys_v1.parquet"

ENVEDA180_PQ = ROOT / "data/raw/enveda180_zenodo/enveda-180-filtered.parquet"
HMDB_ZIP = ROOT / "data/raw/hmdb/msms_experimental/hmdb_experimental_msms_spectra.zip"
HMDB_DB_PQ = ROOT / "data/db/external/hmdb.parquet"
GNPS2_DIR = ROOT / "data/raw/gnps2"

OUT_WAVE2 = OUT / "open_ext_wave2_ms2_hr.parquet"

GNPS2_TARGETS: tuple[tuple[str, str], ...] = (
    ("RESPECT", "gnps2_respect_hr_netnew"),
    ("BIRMINGHAM-UHPLC-MS-POS", "gnps2_birmingham_pos_netnew"),
    ("BIRMINGHAM-UHPLC-MS-NEG", "gnps2_birmingham_neg_netnew"),
    ("SUMNER", "gnps2_sumner_netnew"),
    ("BMDMS-NP", "gnps2_bmdms_np_netnew"),
)

UNIFIED_COLS: tuple[str, ...] = (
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

WAVE2_COLS: tuple[str, ...] = UNIFIED_COLS + (
    "train_ik14s",
    "collision_energy",
    "is_dimer",
)

WAVE2_SCHEMA = {
    "source": pl.String,
    "metric_key": pl.String,
    "inchikey14": pl.String,
    "normalized_smiles": pl.String,
    "molecular_formula": pl.String,
    "mass": pl.Float64,
    "ionization_mode": pl.String,
    "instrument_type": pl.String,
    "adduct": pl.String,
    "precursor_mz": pl.Float64,
    "ms2_mzs": pl.List(pl.Float64),
    "ms2_normalized_intensities": pl.List(pl.Float64),
    "high_res": pl.Boolean,
    "admissible": pl.Boolean,
    "train_ik14s": pl.List(pl.String),
    "collision_energy": pl.String,
    "is_dimer": pl.Boolean,
}

POS_INFER_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M-H2O+H]+",
    "[M+2H]2+",
    "[M]+",
)
NEG_INFER_ADDUCTS: tuple[str, ...] = (
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+C2H4O2-H]-",
    "[M+Cl]-",
    "[M-H2O-H]-",
    "[M-2H]2-",
    "[M]-",
)

_CE_NAME_RE = re.compile(r"(\d+(?:\.\d+)?)\s*eV", re.IGNORECASE)
_HR_TOKENS = (
    "orbitrap",
    "qtof",
    "q-tof",
    "tof",
    "qft",
    "itft",
    "ft-icr",
    "fticr",
    "ftms",
    "hybrid ft",
    "exactive",
    "impact",
    "synapt",
    "tripletof",
    "maxis",
    "x500",
    "tims",
)
_LOW_RES_TOKENS = (
    "qqq",
    "triple_quad",
    "triple quad",
    "lc-esi-qq",
    "lc-esi-it (",
    "ion trap",
    "in source cid",
    "esi-qit",
    "esi-lit",
)


def _norm_mode(pol: int) -> str:
    return "positive" if pol > 0 else ("negative" if pol < 0 else "")


def is_high_res_instrument(inst: str | None) -> bool:
    if not inst:
        return False
    s = str(inst).strip()
    if not s:
        return False
    low = s.lower()
    if low.startswith("ei-") or low.startswith("gc-ei"):
        return False
    if "qit-tof" in low or "it-tof" in low or "ittof" in low or "itft" in low:
        return True
    if any(tok in low for tok in _LOW_RES_TOKENS):
        return False
    dom = instrument_domain(s)
    if dom in ("orbitrap", "qtof", "timstof"):
        return True
    return any(tok in low for tok in _HR_TOKENS)


def strip_salt_parent(smiles: str | None) -> tuple[str, str, str, int, float, float] | None:
    if not smiles:
        return None
    raw = str(smiles).strip()
    if not raw:
        return None
    if "." in raw:
        parts = [p for p in raw.split(".") if p]
        best_mol = None
        best_rank = (-1, -1, -1.0)
        for p in parts:
            m = Chem.MolFromSmiles(p)
            if m is None:
                continue
            has_c = int(any(a.GetAtomicNum() == 6 for a in m.GetAtoms()))
            nh = int(m.GetNumHeavyAtoms())
            ew = float(Descriptors.ExactMolWt(m))
            rank = (has_c, nh, ew)
            if rank > best_rank:
                best_rank = rank
                best_mol = m
        mol = best_mol
    else:
        mol = Chem.MolFromSmiles(raw)
    if mol is None:
        return None
    if mol.GetNumHeavyAtoms() < 2:
        return None
    if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
        return None
    can_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    if not can_smi or "." in can_smi:
        return None
    ik = Chem.MolToInchiKey(mol)
    if not ik or len(ik) < 14:
        return None
    ik14 = ik[:14]
    chg = int(Chem.GetFormalCharge(mol))
    exact_mass = float(Descriptors.ExactMolWt(mol))
    neutral_mass = exact_mass - float(chg) * PROTON
    if not np.isfinite(neutral_mass) or neutral_mass <= 0.0:
        return None
    formula = rdMolDescriptors.CalcMolFormula(mol)
    return (can_smi, ik14, formula, chg, exact_mass, neutral_mass)


def _strip_salt_chunk(smis: list[str]) -> list[tuple[str, str, str, int, float, float] | None]:
    RDLogger.DisableLog("rdApp.*")
    return [strip_salt_parent(s) for s in smis]


def standardize_smiles_batch(
    smis: Sequence[str],
    workers: int = 4,
) -> dict[str, tuple[str, str, str, int, float, float]]:
    uniq = sorted({s for s in smis if s})
    if not uniq:
        return {}
    if workers <= 1 or len(uniq) <= 2048:
        parsed = _strip_salt_chunk(uniq)
    else:
        step = max(512, (len(uniq) + workers * 4 - 1) // (workers * 4))
        chunks = [uniq[i : i + step] for i in range(0, len(uniq), step)]
        with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as ex:
            parsed = [item for part in ex.map(_strip_salt_chunk, chunks) for item in part]
    out: dict[str, tuple[str, str, str, int, float, float]] = {}
    for s, rec in zip(uniq, parsed, strict=True):
        if rec is not None:
            out[s] = rec
    return out


def clean_peaks(
    mzs_raw: Sequence[object] | None,
    ins_raw: Sequence[object] | None,
) -> tuple[list[float], list[float]] | None:
    if not mzs_raw or not ins_raw:
        return None
    n = min(len(mzs_raw), len(ins_raw))
    if n < 2:
        return None
    mzs_clean: list[float] = []
    ins_clean: list[float] = []
    for i in range(n):
        try:
            mv = float(mzs_raw[i])
            iv = float(ins_raw[i])
        except (TypeError, ValueError):
            continue
        if np.isfinite(mv) and np.isfinite(iv) and mv > 0.0 and iv > 0.0:
            mzs_clean.append(mv)
            ins_clean.append(iv)
    if len(mzs_clean) < 2:
        return None
    ia = np.asarray(ins_clean, dtype=np.float64)
    mx = float(ia.max())
    if not np.isfinite(mx) or mx <= 0.0:
        return None
    ma = np.asarray(mzs_clean, dtype=np.float64)
    if len(ma) > 1 and np.any(np.diff(ma) < 0.0):
        ord_i = np.argsort(ma, kind="stable")
        ma = ma[ord_i]
        ia = ia[ord_i]
    return ma.tolist(), (ia / mx).tolist()


def expected_ion_mz(adduct: str, neutral_mass: float, exact_mass: float, charge: int) -> float:
    pa = parse_adduct(adduct)
    if pa is None:
        return float("nan")
    if charge != 0 and adduct in ("[M]+", "[M]-") and pa.charge == charge:
        return exact_mass / float(abs(charge))
    return float(pa.ion_mz(neutral_mass))


def pmz_consistent(
    pmz: float,
    adduct: str,
    neutral_mass: float,
    exact_mass: float,
    charge: int,
    *,
    ppm_tol: float = 25.0,
    min_da: float = 0.005,
) -> bool:
    if not np.isfinite(pmz) or pmz <= 0.0:
        return False
    pred = expected_ion_mz(adduct, neutral_mass, exact_mass, charge)
    if not np.isfinite(pred) or pred <= 0.0:
        return False
    tol = max(float(min_da), float(ppm_tol) * 1e-6 * pred)
    return abs(pmz - pred) <= tol


def resolve_gnps_adduct(
    name: str | None,
    pol: int,
    pmz: float,
    neutral_mass: float,
    exact_mass: float,
    charge: int,
    *,
    ppm_tol: float = 25.0,
) -> str | None:
    raw_name = str(name or "").strip()
    tok = raw_name.split()[-1] if raw_name else ""
    if tok and tok.lower() not in ("unknown", "n/a", "na"):
        if tok == "M":
            cand = "[M]+" if pol > 0 else "[M]-"
        elif tok.startswith("M") and not tok.startswith("[") and tok[-1] not in ("+", "-"):
            cand = f"[{tok}]+" if pol > 0 else f"[{tok}]-"
        else:
            cand = tok
        norm = normalize_adduct_alias(cand)
        pa = parse_adduct(norm)
        if pa is not None and ((pa.charge > 0) == (pol > 0)):
            if pmz_consistent(pmz, norm, neutral_mass, exact_mass, charge, ppm_tol=ppm_tol):
                return norm
            return None
        if tok.lower() != "m":
            return None
    cands = POS_INFER_ADDUCTS if pol > 0 else NEG_INFER_ADDUCTS
    hits = [
        ca
        for ca in cands
        if pmz_consistent(pmz, ca, neutral_mass, exact_mass, charge, ppm_tol=ppm_tol)
    ]
    if len(hits) == 1:
        return hits[0]
    return None


def _extract_ce_from_name(name: str | None) -> str:
    if not name:
        return ""
    m = _CE_NAME_RE.search(str(name))
    return f"{m.group(1)} eV" if m else ""


def load_baseline_state(
    *,
    corpus_dir: Path = CORPUS_DIR,
    lib_v2_dir: Path = LIB_OPEN_V2_DIR,
    massbank_pq: Path | None = MASSBANK_2026_PQ,
    ext_v3_pq: Path | None = OPEN_EXT_V3_PQ,
    ext_v4_pq: Path | None = OPEN_EXT_V4_PQ,
    canon_cache_pq: Path | None = EXT_CANON_CACHE,
) -> tuple[dict[str, str], set[str], set[tuple[str, int]]]:
    own_map: dict[str, str] = {}
    for st_p in (corpus_dir / "structures.parquet", lib_v2_dir / "structures.parquet"):
        if not st_p.is_file():
            continue
        st = pl.read_parquet(st_p, columns=["key", "train_ik14s"])
        for k, tiks in zip(st["key"].to_list(), st["train_ik14s"].to_list(), strict=True):
            if k:
                ks = str(k)
                own_map[ks] = ks
                if tiks:
                    for t in tiks:
                        if t:
                            own_map[str(t)] = ks
    if canon_cache_pq is not None and canon_cache_pq.is_file():
        ec = pl.read_parquet(canon_cache_pq)
        for rk, ck in zip(ec["raw_ik14"].to_list(), ec["canon_key"].to_list(), strict=True):
            if rk and ck and str(rk) not in own_map:
                own_map[str(rk)] = str(ck)

    exist_keys: set[str] = set()
    exist_kp: set[tuple[str, int]] = set()

    for base_dir in (corpus_dir, lib_v2_dir):
        sp_p = base_dir / "spectra.parquet"
        st_p = base_dir / "structures.parquet"
        if not (sp_p.is_file() and st_p.is_file()):
            continue
        sp = pl.read_parquet(sp_p, columns=["mol_id", "mode", "adduct", "high_res"]).filter(
            pl.col("high_res").fill_null(False)
        )
        st = pl.read_parquet(st_p, columns=["mol_id", "key"])
        joined = sp.join(st, on="mol_id", how="inner")
        for k, mode, add in zip(
            joined["key"].fill_null("").to_list(),
            joined["mode"].fill_null("").to_list(),
            joined["adduct"].fill_null("").to_list(),
            strict=True,
        ):
            if not k:
                continue
            ck = own_map.get(k, k)
            exist_keys.add(ck)
            p = c1_gate.polarity_code(mode, add)
            if p != 0:
                exist_kp.add((ck, p))

    for pq_p in (massbank_pq, ext_v3_pq, ext_v4_pq):
        if pq_p is None or not pq_p.is_file():
            continue
        cols = set(pl.read_parquet_schema(pq_p).names())
        kc = "metric_key" if "metric_key" in cols else ("key" if "key" in cols else "inchikey14")
        mc = "ionization_mode" if "ionization_mode" in cols else ("mode" if "mode" in cols else None)
        sel = [kc] + ([mc] if mc else []) + (["adduct"] if "adduct" in cols else [])
        df = pl.read_parquet(pq_p, columns=sel)
        keys_l = df[kc].cast(pl.String).fill_null("").to_list()
        modes_l = df[mc].cast(pl.String).fill_null("").to_list() if mc else [""] * df.height
        adds_l = df["adduct"].cast(pl.String).fill_null("").to_list() if "adduct" in df.columns else [""] * df.height
        for k, mode, add in zip(keys_l, modes_l, adds_l, strict=True):
            if not k:
                continue
            ck = own_map.get(k, k)
            exist_keys.add(ck)
            p = c1_gate.polarity_code(mode, add)
            if p != 0:
                exist_kp.add((ck, p))

    return own_map, exist_keys, exist_kp


def _canonical_mk_map(
    can_smiles: Sequence[str],
    own_map: dict[str, str],
    workers: int,
) -> dict[str, str]:
    uniq = sorted({s for s in can_smiles if s})
    if not uniq:
        return {}
    mks = [k.decode() if k else "" for k in metric_keys(uniq, workers)]
    out: dict[str, str] = {}
    for s, mk in zip(uniq, mks, strict=True):
        if mk:
            out[s] = own_map.get(mk, mk)
    return out


def _dedup_signature(mk: str, add: str, pmz: float, mzs: list[float], ins: list[float]) -> tuple:
    base_i = int(np.argmax(ins))
    return (mk, add, round(pmz, 4), len(mzs), round(mzs[base_i], 4))


def ingest_hmdb_zip(
    hmdb_zip: Path,
    hmdb_db_pq: Path,
    own_map: dict[str, str],
    exist_kp: set[tuple[str, int]],
    workers: int = 4,
    *,
    ppm_tol: float = 25.0,
) -> tuple[list[dict], dict]:
    if not (hmdb_zip.is_file() and hmdb_db_pq.is_file()):
        return [], {"rows": 0, "unique_keys": 0}
    hmdb_db = pl.read_parquet(hmdb_db_pq, columns=["source_id", "smiles", "ik14", "metric_key"])
    hid_to_row: dict[str, tuple[str, str, str]] = {}
    for sid, smi, ik, mk in zip(
        hmdb_db["source_id"].fill_null("").to_list(),
        hmdb_db["smiles"].fill_null("").to_list(),
        hmdb_db["ik14"].fill_null("").to_list(),
        hmdb_db["metric_key"].fill_null("").to_list(),
        strict=True,
    ):
        if sid and smi:
            hid_to_row[sid] = (smi, ik, mk)

    raw_recs: list[dict] = []
    skipped = {
        "predicted": 0,
        "nist": 0,
        "vendor": 0,
        "low_res": 0,
        "no_pmz": 0,
        "no_db": 0,
        "bad_pol": 0,
        "existing_kp": 0,
        "bad_peaks": 0,
        "pmz_fail": 0,
        "dup_spec": 0,
    }
    with zipfile.ZipFile(hmdb_zip) as zf:
        for info in zf.infolist():
            if not info.filename.endswith(".xml"):
                continue
            data = zf.read(info)
            if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
                continue
            try:
                root = ET.fromstring(data)
            except ET.ParseError:
                continue
            if (root.findtext("predicted") or "").strip().lower() != "false":
                skipped["predicted"] += 1
                continue
            notes = root.findtext("notes") or ""
            src = (root.findtext("data-source") or "").strip()
            src_id = (root.findtext("data-source-id") or "").strip()
            refs = " ".join(
                (r.findtext("database") or "") + " " + (r.findtext("ref-text") or "")
                for r in root.findall("references/reference")
            )
            blob = f"{notes} {refs} {src} {src_id}"
            if NIST_ORIGIN.search(blob):
                skipped["nist"] += 1
                continue
            if VENDOR.search(blob) or src == "iTree":
                skipped["vendor"] += 1
                continue
            inst = (root.findtext("instrument-type") or root.findtext("analyzer-type") or "").strip()
            if not is_high_res_instrument(inst):
                skipped["low_res"] += 1
                continue
            am_txt = (root.findtext("adduct-mass") or "").strip()
            if not am_txt:
                skipped["no_pmz"] += 1
                continue
            try:
                pmz = float(am_txt)
            except ValueError:
                skipped["no_pmz"] += 1
                continue
            if not np.isfinite(pmz) or pmz <= 0.0:
                skipped["no_pmz"] += 1
                continue
            hid = (root.findtext("database-id") or "").strip()
            db_hit = hid_to_row.get(hid)
            if db_hit is None:
                skipped["no_db"] += 1
                continue
            raw_smi, db_ik, db_mk = db_hit
            ad_txt = (root.findtext("adduct") or root.findtext("adduct-type") or "").strip()
            im_txt = (root.findtext("ionization-mode") or "").strip()
            pol = c1_gate.polarity_code(im_txt, ad_txt)
            if pol == 0:
                skipped["bad_pol"] += 1
                continue
            approx_k = own_map.get(db_mk or db_ik, db_mk or db_ik)
            if approx_k and (approx_k, pol) in exist_kp and "." not in raw_smi:
                skipped["existing_kp"] += 1
                continue
            p_nodes = root.findall("ms-ms-peaks/ms-ms-peak")
            if len(p_nodes) < 2:
                skipped["bad_peaks"] += 1
                continue
            raw_mzs = [p.findtext("mass-charge") for p in p_nodes]
            raw_ins = [p.findtext("intensity") for p in p_nodes]
            cleaned = clean_peaks(raw_mzs, raw_ins)
            if cleaned is None:
                skipped["bad_peaks"] += 1
                continue
            ce_v = (root.findtext("collision-energy-voltage") or root.findtext("collision-energy-level") or "").strip()
            raw_recs.append(
                {
                    "raw_smi": raw_smi,
                    "db_ik": db_ik,
                    "pmz": pmz,
                    "adduct_raw": ad_txt,
                    "pol": pol,
                    "inst": inst,
                    "ce": ce_v,
                    "mzs": cleaned[0],
                    "ins": cleaned[1],
                }
            )

    std_map = standardize_smiles_batch([r["raw_smi"] for r in raw_recs], workers=workers)
    mk_map = _canonical_mk_map([v[0] for v in std_map.values()], own_map, workers=workers)
    out_rows: list[dict] = []
    seen_sig: set[tuple] = set()
    kept_kp: set[tuple[str, int]] = set()
    for r in raw_recs:
        std = std_map.get(r["raw_smi"])
        if std is None:
            continue
        can_smi, ik14, form, chg, exact_mass, neutral_mass = std
        mk = mk_map.get(can_smi) or own_map.get(ik14, ik14)
        pol = r["pol"]
        if not mk or (mk, pol) in exist_kp:
            skipped["existing_kp"] += 1
            continue
        add_s = normalize_adduct_alias(r["adduct_raw"]) if r["adduct_raw"] else ("[M+H]+" if pol > 0 else "[M-H]-")
        pa = parse_adduct(add_s)
        if pa is None or ((pa.charge > 0) != (pol > 0)):
            skipped["pmz_fail"] += 1
            continue
        if not pmz_consistent(r["pmz"], add_s, neutral_mass, exact_mass, chg, ppm_tol=ppm_tol):
            skipped["pmz_fail"] += 1
            continue
        sig = _dedup_signature(mk, add_s, r["pmz"], r["mzs"], r["ins"])
        if sig in seen_sig:
            skipped["dup_spec"] += 1
            continue
        seen_sig.add(sig)
        kept_kp.add((mk, pol))
        alts = sorted({x for x in (ik14, r["db_ik"]) if x and x != mk})
        out_rows.append(
            {
                "source": "hmdb_exp_hr_netnew",
                "metric_key": mk,
                "inchikey14": ik14,
                "normalized_smiles": can_smi,
                "molecular_formula": form,
                "mass": float(neutral_mass),
                "ionization_mode": _norm_mode(pol),
                "instrument_type": r["inst"],
                "adduct": add_s,
                "precursor_mz": float(r["pmz"]),
                "ms2_mzs": r["mzs"],
                "ms2_normalized_intensities": r["ins"],
                "high_res": True,
                "admissible": True,
                "train_ik14s": alts,
                "collision_energy": r["ce"],
                "is_dimer": bool(c1_gate.is_dimer_adduct(add_s)),
            }
        )
    stat = {
        "rows": len(out_rows),
        "unique_keys": len({r["metric_key"] for r in out_rows}),
        "unique_kp": len(kept_kp),
        "neg_rows": sum(1 for r in out_rows if r["ionization_mode"] == "negative"),
        "skipped": skipped,
    }
    return out_rows, stat


def ingest_gnps2_library(
    mgf_path: Path,
    source_tag: str,
    own_map: dict[str, str],
    exist_kp: set[tuple[str, int]],
    workers: int = 4,
    *,
    ppm_tol: float = 25.0,
) -> tuple[list[dict], dict]:
    if not mgf_path.is_file():
        return [], {"rows": 0, "unique_keys": 0}
    df = gnps.read_library(mgf_path)
    skipped = {
        "nist": 0,
        "vendor": 0,
        "not_ms2": 0,
        "low_res": 0,
        "no_smi": 0,
        "bad_pol": 0,
        "existing_kp": 0,
        "bad_pmz": 0,
        "pmz_fail": 0,
        "bad_peaks": 0,
        "dup_spec": 0,
    }
    cand_smis = df["smiles"].drop_nulls().unique().to_list()
    std_map = standardize_smiles_batch(cand_smis, workers=workers)
    pre_rows: list[dict] = []
    need_can_smis: set[str] = set()
    for r in df.iter_rows(named=True):
        blob = " ".join(
            str(r.get(k) or "") for k in ("name", "pi", "collector", "filename")
        )
        if NIST_ORIGIN.search(blob):
            skipped["nist"] += 1
            continue
        if VENDOR.search(blob):
            skipped["vendor"] += 1
            continue
        ms_lvl = str(r.get("ms_level") or "2").strip()
        if ms_lvl and ms_lvl != "2":
            skipped["not_ms2"] += 1
            continue
        inst = str(r.get("instrument_type") or "").strip()
        if not is_high_res_instrument(inst):
            skipped["low_res"] += 1
            continue
        smi = r.get("smiles")
        if not smi or smi not in std_map:
            skipped["no_smi"] += 1
            continue
        pol = c1_gate.polarity_code(r.get("ionization_mode"), None)
        if pol == 0:
            skipped["bad_pol"] += 1
            continue
        try:
            pmz = float(r["precursor"])
        except (TypeError, ValueError):
            skipped["bad_pmz"] += 1
            continue
        if not np.isfinite(pmz) or pmz <= 0.0:
            skipped["bad_pmz"] += 1
            continue
        can_smi, ik14, form, chg, exact_mass, neutral_mass = std_map[smi]
        approx_k = own_map.get(ik14, ik14)
        if (approx_k, pol) in exist_kp:
            skipped["existing_kp"] += 1
            continue
        add_s = resolve_gnps_adduct(
            r.get("name"),
            pol,
            pmz,
            neutral_mass,
            exact_mass,
            chg,
            ppm_tol=ppm_tol,
        )
        if add_s is None:
            skipped["pmz_fail"] += 1
            continue
        cleaned = clean_peaks(r.get("mz"), r.get("intensity"))
        if cleaned is None:
            skipped["bad_peaks"] += 1
            continue
        need_can_smis.add(can_smi)
        pre_rows.append(
            {
                "can_smi": can_smi,
                "ik14": ik14,
                "form": form,
                "neutral_mass": neutral_mass,
                "pol": pol,
                "inst": inst,
                "add": add_s,
                "pmz": pmz,
                "mzs": cleaned[0],
                "ins": cleaned[1],
                "ce": _extract_ce_from_name(r.get("name")),
            }
        )

    mk_map = _canonical_mk_map(sorted(need_can_smis), own_map, workers=workers)
    out_rows: list[dict] = []
    seen_sig: set[tuple] = set()
    kept_kp: set[tuple[str, int]] = set()
    for r in pre_rows:
        mk = mk_map.get(r["can_smi"]) or own_map.get(r["ik14"], r["ik14"])
        pol = r["pol"]
        if not mk or (mk, pol) in exist_kp:
            skipped["existing_kp"] += 1
            continue
        sig = _dedup_signature(mk, r["add"], r["pmz"], r["mzs"], r["ins"])
        if sig in seen_sig:
            skipped["dup_spec"] += 1
            continue
        seen_sig.add(sig)
        kept_kp.add((mk, pol))
        alts = [r["ik14"]] if r["ik14"] != mk else []
        out_rows.append(
            {
                "source": source_tag,
                "metric_key": mk,
                "inchikey14": r["ik14"],
                "normalized_smiles": r["can_smi"],
                "molecular_formula": r["form"],
                "mass": float(r["neutral_mass"]),
                "ionization_mode": _norm_mode(pol),
                "instrument_type": r["inst"],
                "adduct": r["add"],
                "precursor_mz": float(r["pmz"]),
                "ms2_mzs": r["mzs"],
                "ms2_normalized_intensities": r["ins"],
                "high_res": True,
                "admissible": True,
                "train_ik14s": alts,
                "collision_energy": r["ce"],
                "is_dimer": bool(c1_gate.is_dimer_adduct(r["add"])),
            }
        )
    stat = {
        "rows": len(out_rows),
        "unique_keys": len({r["metric_key"] for r in out_rows}),
        "unique_kp": len(kept_kp),
        "neg_rows": sum(1 for r in out_rows if r["ionization_mode"] == "negative"),
        "skipped": skipped,
    }
    return out_rows, stat


def ingest_enveda180_neg_timstof(
    enveda_pq: Path,
    own_map: dict[str, str],
    exist_kp: set[tuple[str, int]],
    workers: int = 4,
    *,
    ppm_tol: float = 25.0,
) -> tuple[list[dict], dict]:
    if not enveda_pq.is_file():
        return [], {"rows": 0, "unique_keys": 0}
    exist_neg_keys = {k for k, p in exist_kp if p < 0}
    e_df = (
        pl.scan_parquet(enveda_pq)
        .filter(pl.col("ionmode").str.to_lowercase().str.contains("neg"))
        .select(
            "pepmass",
            "adduct",
            "ionmode",
            "collision_energies",
            "inchikey",
            "smiles",
            "formula",
            "mzs",
            "intensities",
        )
        .with_columns(ik14=pl.col("inchikey").str.slice(0, 14))
        .collect(engine="streaming")
    )
    iks = e_df["ik14"].fill_null("").to_list()
    keep_idx = [i for i, ik in enumerate(iks) if ik and own_map.get(ik, ik) not in exist_neg_keys]
    if not keep_idx:
        return [], {"rows": 0, "unique_keys": 0, "monomer_rows": 0, "dimer_rows": 0}
    sub = e_df[keep_idx]
    std_map = standardize_smiles_batch(sub["smiles"].drop_nulls().unique().to_list(), workers=workers)
    mk_map = _canonical_mk_map([v[0] for v in std_map.values()], own_map, workers=workers)

    out_rows: list[dict] = []
    seen_sig: set[tuple] = set()
    skipped = {"no_smi": 0, "existing_kp": 0, "bad_pmz": 0, "bad_adduct": 0, "pmz_fail": 0, "bad_peaks": 0, "dup_spec": 0}
    monomer_rows = 0
    dimer_rows = 0
    for r in sub.iter_rows(named=True):
        std = std_map.get(r["smiles"] or "")
        if std is None:
            skipped["no_smi"] += 1
            continue
        can_smi, ik14, form, chg, exact_mass, neutral_mass = std
        mk = mk_map.get(can_smi) or own_map.get(ik14, ik14)
        if not mk or (mk, -1) in exist_kp:
            skipped["existing_kp"] += 1
            continue
        try:
            pmz = float(r["pepmass"])
        except (TypeError, ValueError):
            skipped["bad_pmz"] += 1
            continue
        if not np.isfinite(pmz) or pmz <= 0.0:
            skipped["bad_pmz"] += 1
            continue
        add_s = normalize_adduct_alias(enveda180.formula_adduct(str(r["adduct"] or "")))
        pa = parse_adduct(add_s)
        if pa is None or pa.charge >= 0:
            skipped["bad_adduct"] += 1
            continue
        if not pmz_consistent(pmz, add_s, neutral_mass, exact_mass, chg, ppm_tol=ppm_tol):
            skipped["pmz_fail"] += 1
            continue
        cleaned = clean_peaks(r["mzs"], r["intensities"])
        if cleaned is None:
            skipped["bad_peaks"] += 1
            continue
        sig = _dedup_signature(mk, add_s, pmz, cleaned[0], cleaned[1])
        if sig in seen_sig:
            skipped["dup_spec"] += 1
            continue
        seen_sig.add(sig)
        is_dim = bool(c1_gate.is_dimer_adduct(add_s))
        if is_dim:
            dimer_rows += 1
        else:
            monomer_rows += 1
        raw_ik = str(r["ik14"] or "")
        alts = sorted({x for x in (ik14, raw_ik) if x and x != mk})
        out_rows.append(
            {
                "source": "enveda180_neg_timstof_dimer" if is_dim else "enveda180_neg_timstof_monomer",
                "metric_key": mk,
                "inchikey14": ik14,
                "normalized_smiles": can_smi,
                "molecular_formula": form,
                "mass": float(neutral_mass),
                "ionization_mode": "negative",
                "instrument_type": "timsTOF",
                "adduct": add_s,
                "precursor_mz": float(pmz),
                "ms2_mzs": cleaned[0],
                "ms2_normalized_intensities": cleaned[1],
                "high_res": True,
                "admissible": True,
                "train_ik14s": alts,
                "collision_energy": str(r["collision_energies"] or "").strip(),
                "is_dimer": is_dim,
            }
        )
    stat = {
        "rows": len(out_rows),
        "unique_keys": len({r["metric_key"] for r in out_rows}),
        "monomer_rows": monomer_rows,
        "dimer_rows": dimer_rows,
        "skipped": skipped,
    }
    return out_rows, stat


def build_open_ext_wave2(
    *,
    out_path: Path = OUT_WAVE2,
    workers: int = 4,
    corpus_dir: Path = CORPUS_DIR,
    lib_v2_dir: Path = LIB_OPEN_V2_DIR,
    massbank_pq: Path | None = MASSBANK_2026_PQ,
    ext_v3_pq: Path | None = OPEN_EXT_V3_PQ,
    ext_v4_pq: Path | None = OPEN_EXT_V4_PQ,
    enveda_pq: Path = ENVEDA180_PQ,
    hmdb_zip: Path = HMDB_ZIP,
    hmdb_db_pq: Path = HMDB_DB_PQ,
    gnps2_dir: Path = GNPS2_DIR,
    ppm_tol: float = 25.0,
) -> dict:
    t0 = time.time()
    own_map, exist_keys, exist_kp = load_baseline_state(
        corpus_dir=corpus_dir,
        lib_v2_dir=lib_v2_dir,
        massbank_pq=massbank_pq,
        ext_v3_pq=ext_v3_pq,
        ext_v4_pq=ext_v4_pq,
    )
    baseline_keys = set(exist_keys)
    baseline_kp = set(exist_kp)
    print(
        f"[wave2] baseline: keys={len(baseline_keys):,}, (key,pol)={len(baseline_kp):,} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    all_rows: list[dict] = []
    source_stats: dict[str, dict] = {}

    hmdb_rows, hmdb_stat = ingest_hmdb_zip(
        hmdb_zip,
        hmdb_db_pq,
        own_map,
        exist_kp,
        workers=workers,
        ppm_tol=ppm_tol,
    )
    all_rows.extend(hmdb_rows)
    source_stats["hmdb_exp_hr_netnew"] = hmdb_stat
    for r in hmdb_rows:
        exist_kp.add((r["metric_key"], 1 if r["ionization_mode"] == "positive" else -1))
    print(
        f"[wave2] hmdb_exp_hr_netnew: {hmdb_stat['rows']} rows, {hmdb_stat['unique_keys']} keys ({time.time() - t0:.1f}s)",
        flush=True,
    )

    for lib_name, tag in GNPS2_TARGETS:
        mgf_p = gnps2_dir / lib_name / f"{lib_name}.mgf"
        rows_g, stat_g = ingest_gnps2_library(
            mgf_p,
            tag,
            own_map,
            exist_kp,
            workers=workers,
            ppm_tol=ppm_tol,
        )
        all_rows.extend(rows_g)
        source_stats[tag] = stat_g
        for r in rows_g:
            exist_kp.add((r["metric_key"], 1 if r["ionization_mode"] == "positive" else -1))
        print(
            f"[wave2] {tag}: {stat_g['rows']} rows, {stat_g['unique_keys']} keys ({time.time() - t0:.1f}s)",
            flush=True,
        )

    env_rows, env_stat = ingest_enveda180_neg_timstof(
        enveda_pq,
        own_map,
        exist_kp,
        workers=workers,
        ppm_tol=ppm_tol,
    )
    all_rows.extend(env_rows)
    source_stats["enveda180_neg_timstof"] = env_stat
    for r in env_rows:
        exist_kp.add((r["metric_key"], -1))
    print(
        f"[wave2] enveda180_neg_timstof: {env_stat['rows']} rows "
        f"(monomer={env_stat.get('monomer_rows', 0)}, dimer={env_stat.get('dimer_rows', 0)}), "
        f"{env_stat['unique_keys']} keys ({time.time() - t0:.1f}s)",
        flush=True,
    )

    if all_rows:
        df = pl.DataFrame(all_rows, schema=WAVE2_SCHEMA).select(*WAVE2_COLS)
    else:
        df = pl.DataFrame(schema=WAVE2_SCHEMA).select(*WAVE2_COLS)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.parquet")
    df.write_parquet(tmp_path)
    tmp_path.replace(out_path)

    out_keys = set(df["metric_key"].to_list())
    out_kp = {
        (k, 1 if m == "positive" else -1)
        for k, m in zip(df["metric_key"].to_list(), df["ionization_mode"].to_list(), strict=True)
    }
    stats = {
        "out_path": str(out_path),
        "baseline_keys": len(baseline_keys),
        "baseline_kp": len(baseline_kp),
        "total_rows": df.height,
        "total_unique_keys": len(out_keys),
        "brand_new_keys_vs_baseline": len(out_keys - baseline_keys),
        "netnew_kp_vs_baseline": len(out_kp - baseline_kp),
        "overlap_kp_with_baseline": len(out_kp & baseline_kp),
        "pos_rows": int((df["ionization_mode"] == "positive").sum()),
        "neg_rows": int((df["ionization_mode"] == "negative").sum()),
        "monomer_rows": int((~df["is_dimer"]).sum()),
        "dimer_rows": int(df["is_dimer"].sum()),
        "salt_smiles_rows": int(df["normalized_smiles"].str.contains(r"\.").sum()),
        "by_source": source_stats,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_WAVE2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ppm-tol", type=float, default=25.0)
    ap.add_argument("--skip-v4-dedup", action="store_true")
    args = ap.parse_args()
    stats = build_open_ext_wave2(
        out_path=args.out,
        workers=args.workers,
        ext_v4_pq=None if args.skip_v4_dedup else OPEN_EXT_V4_PQ,
        ppm_tol=args.ppm_tol,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
