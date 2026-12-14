from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.chem import metric_keys, normalize_adduct_alias, parse_adduct
from casmi.core.data import enveda180, massspecgym
from casmi.pipeline.crossfit import OUT, ROOT, c1_gate

TRAIN_PQ = ROOT / "data/raw/competition/train.parquet"
LIB_OPEN_V2 = ROOT / "data/library_open_v2"
MASSBANK_2026 = ROOT / "data/raw/massbank_2026/massbank_2026_11_netnew_ms2_hr.parquet"
CLEAN_EXT_V1 = ROOT / "data/cache/clean_ext_spectral_lib_v1.parquet"
ENVEDA180_PQ = ROOT / "data/raw/enveda180_zenodo/enveda-180-filtered.parquet"
MSG15_TSV = ROOT / "data/raw/massspecgym/MassSpecGym1.5.tsv"
GNPS_EXT_DIR = ROOT / "data/tmp/public_nb532_ds/casmi26-extlib-gnps-full"
EXT_CANON_CACHE = OUT / "extlib_canon_keys_v1.parquet"

OUT_LIPIDMAPS = OUT / "lipidmaps_standards_ms2_hr.parquet"
OUT_NETNEW = OUT / "open_ext_netnew_ms2_hr.parquet"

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


def build_open_ext_v3(workers: int = 8) -> dict:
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
    tr_tims_keys: set[str] = set()
    tr_neg_keys: set[str] = set()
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
        if "tims" in inst.lower() or "tof" in inst.lower():
            tr_tims_keys.add(k)
        if c1_gate.polarity_code(mode, add) < 0:
            tr_neg_keys.add(k)
    del tr_meta

    sp_v2 = pl.read_parquet(LIB_OPEN_V2 / "spectra.parquet", columns=["mol_id", "high_res", "mode", "adduct", "instrument"])
    st_m = pl.read_parquet(LIB_OPEN_V2 / "structures.parquet", columns=["mol_id", "key"])
    v2_j = sp_v2.filter(pl.col("high_res").fill_null(False)).join(st_m, on="mol_id", how="inner")
    v2_tof_keys: set[str] = set()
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
        if "tims" in vi.lower() or "tof" in vi.lower():
            v2_tof_keys.add(vk)
        if c1_gate.polarity_code(vm, va) < 0:
            v2_neg_keys.add(vk)
    c1_tof_keys = tr_tims_keys | v2_tof_keys
    c1_neg_keys = tr_neg_keys | v2_neg_keys
    c1_existing_keys: set[str] = set(tr_keys) | set(v2_j["key"].drop_nulls().to_list())
    if MASSBANK_2026.is_file():
        mb26 = pl.read_parquet(MASSBANK_2026, columns=["metric_key"])
        c1_existing_keys.update(mb26["metric_key"].drop_nulls().to_list())
    print(
        f"[open_ext_v3] baseline keys: train={len(tr_keys):,}, c1_all={len(c1_existing_keys):,}, "
        f"train_tof={len(tr_tims_keys):,}, train_neg={len(tr_neg_keys):,} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    parts: list[pl.DataFrame] = []

    if CLEAN_EXT_V1.is_file():
        ce = pl.read_parquet(CLEAN_EXT_V1).filter(pl.col("source") == "lipidmaps_standards")
        if ce.height > 0:
            lm_df = ce.select(
                source=pl.lit("lipidmaps_standards"),
                metric_key=pl.col("metric_key").cast(pl.String),
                inchikey14=pl.col("ik14").cast(pl.String),
                normalized_smiles=pl.col("smiles").cast(pl.String),
                molecular_formula=pl.col("formula").cast(pl.String),
                mass=pl.col("exact_mass").cast(pl.Float64),
                ionization_mode=pl.col("mode").cast(pl.String),
                instrument_type=pl.col("instrument").cast(pl.String),
                adduct=pl.col("adduct").cast(pl.String),
                precursor_mz=pl.col("precursor_mz").cast(pl.Float64),
                ms2_mzs=pl.col("mz").cast(pl.List(pl.Float64)),
                ms2_normalized_intensities=pl.col("intensity").cast(pl.List(pl.Float64)),
                high_res=pl.lit(True),
                admissible=pl.lit(True),
            ).select(*UNIFIED_COLS)
            OUT_LIPIDMAPS.parent.mkdir(parents=True, exist_ok=True)
            lm_df.write_parquet(OUT_LIPIDMAPS)
            parts.append(lm_df)
            stats["lipidmaps_standards"] = {
                "rows": lm_df.height,
                "unique_keys": int(lm_df["metric_key"].n_unique()),
            }
            print(f"[open_ext_v3] lipidmaps_standards: {lm_df.height} rows, {lm_df['metric_key'].n_unique()} keys", flush=True)

    if ENVEDA180_PQ.is_file():
        e_scan = (
            pl.scan_parquet(ENVEDA180_PQ)
            .select("pepmass", "adduct", "ionmode", "inchikey", "smiles", "formula", "mzs", "intensities")
            .with_columns(ik14=pl.col("inchikey").str.slice(0, 14))
            .collect(engine="streaming")
        )
        ik_list = e_scan["ik14"].fill_null("").to_list()
        ion_list = e_scan["ionmode"].fill_null("").to_list()
        keep_idx: list[int] = []
        for idx_r, (ik, im) in enumerate(zip(ik_list, ion_list, strict=True)):
            if not ik:
                continue
            k = own_map.get(ik, ik)
            is_neg = "neg" in im.lower()
            if (k not in c1_existing_keys) or (k not in c1_tof_keys) or (is_neg and k not in c1_neg_keys):
                keep_idx.append(idx_r)
        if keep_idx:
            sub_e = e_scan[keep_idx]
            u_smis = sub_e["smiles"].drop_nulls().unique().to_list()
            u_mks = [k.decode() if k else "" for k in metric_keys(u_smis, workers)]
            smi_to_mk = dict(zip(u_smis, u_mks, strict=True))
            rows_e: list[dict] = []
            for r in sub_e.iter_rows(named=True):
                smi = str(r["smiles"] or "").strip()
                mk = smi_to_mk.get(smi) or own_map.get(str(r["ik14"]), str(r["ik14"]))
                if not mk or not smi:
                    continue
                pmz = float(r["pepmass"]) if r["pepmass"] is not None else float("nan")
                if not np.isfinite(pmz) or pmz <= 0.0:
                    continue
                add_s = normalize_adduct_alias(enveda180.formula_adduct(str(r["adduct"] or "")))
                mode_s = enveda180.ION_MODES.get(str(r["ionmode"] or ""), "")
                pol = c1_gate.polarity_code(mode_s, add_s)
                if pol == 0:
                    continue
                mzs = r["mzs"] or []
                ins = r["intensities"] or []
                if len(mzs) < 2 or len(ins) < 2:
                    continue
                ia = np.asarray(ins[: min(len(mzs), len(ins))], dtype=np.float64)
                mx = float(ia.max()) if len(ia) else 0.0
                if not np.isfinite(mx) or mx <= 0.0:
                    continue
                em = c1_gate.formula_mass(r["formula"])
                if not np.isfinite(em) or em <= 0.0:
                    em = c1_gate.query_neutral_mass(pmz, add_s, pol=pol)
                if not np.isfinite(em) or em <= 0.0:
                    continue
                if abs(c1_gate.query_neutral_mass(pmz, add_s, pol=pol) - em) > max(0.02, 25e-6 * em):
                    continue
                rows_e.append(
                    {
                        "source": "enveda180_tof_neg_netnew",
                        "metric_key": mk,
                        "inchikey14": str(r["ik14"]),
                        "normalized_smiles": smi,
                        "molecular_formula": str(r["formula"] or ""),
                        "mass": float(em),
                        "ionization_mode": _norm_mode(pol),
                        "instrument_type": "timsTOF",
                        "adduct": add_s or ("[M-H]-" if pol < 0 else "[M+H]+"),
                        "precursor_mz": pmz,
                        "ms2_mzs": [float(x) for x in mzs[: len(ia)]],
                        "ms2_normalized_intensities": (ia / mx).tolist(),
                        "high_res": True,
                        "admissible": True,
                    }
                )
            if rows_e:
                e_df = pl.DataFrame(rows_e).select(*UNIFIED_COLS)
                parts.append(e_df)
                stats["enveda180_tof_neg_netnew"] = {
                    "rows": e_df.height,
                    "unique_keys": int(e_df["metric_key"].n_unique()),
                    "netnew_keys_vs_c1": len(set(e_df["metric_key"].to_list()) - c1_existing_keys),
                }
                print(
                    f"[open_ext_v3] enveda180_tof_neg_netnew: {e_df.height} rows, "
                    f"{e_df['metric_key'].n_unique()} keys ({stats['enveda180_tof_neg_netnew']['netnew_keys_vs_c1']} net-new)",
                    flush=True,
                )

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
            u_mks = [k.decode() if k else "" for k in metric_keys(u_smis, workers)]
            smi_to_mk = dict(zip(u_smis, u_mks, strict=True))
            rows_m: list[dict] = []
            for r in sub_m.iter_rows(named=True):
                smi = str(r["smiles"] or "").strip()
                mk = smi_to_mk.get(smi) or own_map.get(str(r["ik14"]), str(r["ik14"]))
                if not mk or mk in c1_existing_keys or not smi:
                    continue
                pmz = float(r["precursor_mz"]) if r["precursor_mz"] is not None else float("nan")
                if not np.isfinite(pmz) or pmz <= 0.0:
                    continue
                add_s = normalize_adduct_alias(str(r["adduct"] or "[M+H]+"))
                pol = c1_gate.polarity_code(None, add_s)
                if pol == 0:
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
                em = c1_gate.formula_mass(r["formula"])
                if not np.isfinite(em) or em <= 0.0:
                    em = c1_gate.query_neutral_mass(pmz, add_s, pol=pol)
                if not np.isfinite(em) or em <= 0.0:
                    continue
                if abs(c1_gate.query_neutral_mass(pmz, add_s, pol=pol) - em) > max(0.02, 25e-6 * em):
                    continue
                rows_m.append(
                    {
                        "source": "massspecgym15_netnew",
                        "metric_key": mk,
                        "inchikey14": str(r["ik14"]),
                        "normalized_smiles": smi,
                        "molecular_formula": str(r["formula"] or ""),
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
                stats["massspecgym15_netnew"] = {
                    "rows": m_df.height,
                    "unique_keys": int(m_df["metric_key"].n_unique()),
                }
                print(
                    f"[open_ext_v3] massspecgym15_netnew: {m_df.height} rows, {m_df['metric_key'].n_unique()} keys",
                    flush=True,
                )

    if GNPS_EXT_DIR.is_dir() and (GNPS_EXT_DIR / "ext_meta.parquet").is_file():
        gm = pl.read_parquet(GNPS_EXT_DIR / "ext_meta.parquet")
        gmz = np.load(GNPS_EXT_DIR / "ext_mz.npy", mmap_mode="r")
        gin = np.load(GNPS_EXT_DIR / "ext_in.npy", mmap_mode="r")
        is_sqrt = True
        iks = gm["inchikey14"].fill_null("").to_list()
        keep_g = [i for i, ik in enumerate(iks) if ik and own_map.get(ik, ik) not in c1_existing_keys]
        if keep_g:
            sub_g = gm[keep_g]
            u_smis = sub_g["normalized_smiles"].drop_nulls().unique().to_list()
            u_mks = [k.decode() if k else "" for k in metric_keys(u_smis, workers)]
            smi_to_mk = dict(zip(u_smis, u_mks, strict=True))
            rows_g: list[dict] = []
            for local_i, orig_r in enumerate(keep_g):
                smi = str(sub_g["normalized_smiles"][local_i] or "").strip()
                ik = str(sub_g["inchikey14"][local_i] or "")
                mk = smi_to_mk.get(smi) or own_map.get(ik, ik)
                if not mk or mk in c1_existing_keys or not smi:
                    continue
                raw_pmz_g = sub_g["precursor_mz"][local_i]
                pmz = float(raw_pmz_g) if raw_pmz_g is not None else float("nan")
                if not np.isfinite(pmz) or pmz <= 0.0:
                    continue
                add_s = normalize_adduct_alias(str(sub_g["adduct"][local_i] or "[M+H]+"))
                mode_s = str(sub_g["ionization_mode"][local_i] or "")
                pol = c1_gate.polarity_code(mode_s, add_s)
                if pol == 0:
                    continue
                ma_raw = np.asarray(gmz[orig_r], dtype=np.float64)
                ia_raw = np.asarray(gin[orig_r], dtype=np.float64)
                valid_p = np.isfinite(ma_raw) & (ma_raw > 0.0) & np.isfinite(ia_raw) & (ia_raw > 0.0)
                if int(valid_p.sum()) < 2:
                    continue
                ma = ma_raw[valid_p]
                ia = ia_raw[valid_p]
                if is_sqrt:
                    ia = ia * ia
                mx = float(ia.max())
                if not np.isfinite(mx) or mx <= 0.0:
                    continue
                em = c1_gate.query_neutral_mass(pmz, add_s, pol=pol)
                if not np.isfinite(em) or em <= 0.0:
                    continue
                rows_g.append(
                    {
                        "source": "gnps_extlib_netnew",
                        "metric_key": mk,
                        "inchikey14": ik,
                        "normalized_smiles": smi,
                        "molecular_formula": "",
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
                stats["gnps_extlib_netnew"] = {
                    "rows": g_df.height,
                    "unique_keys": int(g_df["metric_key"].n_unique()),
                }
                print(
                    f"[open_ext_v3] gnps_extlib_netnew: {g_df.height} rows, {g_df['metric_key'].n_unique()} keys",
                    flush=True,
                )

    if parts:
        combined = pl.concat(parts, how="vertical_relaxed")
        OUT_NETNEW.parent.mkdir(parents=True, exist_ok=True)
        combined.write_parquet(OUT_NETNEW)
        stats["total_rows"] = combined.height
        stats["total_unique_keys"] = int(combined["metric_key"].n_unique())
        stats["elapsed_s"] = round(time.time() - t0, 2)
        OUT_NETNEW.with_suffix(".meta.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(
            f"[open_ext_v3] wrote {OUT_NETNEW}: {combined.height:,} rows, {combined['metric_key'].n_unique():,} keys "
            f"in {time.time() - t0:.1f}s",
            flush=True,
        )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    print(json.dumps(build_open_ext_v3(workers=args.workers), indent=2))


if __name__ == "__main__":
    main()
