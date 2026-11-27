"""Build and cryptographically freeze the 3-stratum H2 zero-exposure holdout suite (`data/splits/h2_frozen_20261127/`).

STRICTLY SEALED / ZERO-SHOT-ONLY HOLDOUT (NEVER tune hyperparameters or select checkpoints on H2):
  1. `H2-EnvedaExt` (110 keys, 450 timsTOF spectra):
     From `data/splits/panel_enveda_ext_frozen.parquet` (officially embargoed 2026-11-20, 100% non-NP, 95% syn<=5,
     both positive & negative modes). Exported in BOTH native-CE and CE-masked competition views.
  2. `H2-ExtZeroCE` (~94 keys):
     Genuine 0%-CE Orbitrap/QTOF external standards with ZERO tautomer-canonical `metric_key` overlap against
     corpus (274,194), library (274,340), wpack (266,527), W1 (2,750), NP500 (500), and H1 (154):
       - `gnps_ext` (CC0-1.0, 0% CE, 52 keys)
       - `MassSpecGym[test+val]` strict metric_key zero-exposure (25 keys, 21 strictly 0% CE)
       - `CASMI-2017` strict metric_key zero-exposure (~21 keys, 0% CE)
  3. `H2-MultiplexHeavy` (300 stratified keys, CE-masked):
     From `data/library_gnps` `gnps-multiplex_ext` (CC0-1.0 Pieter Dorrestein Orbitrap, zero exposure):
     200 PubChem C2 + 100 novel C3, stratified 50% >=550 Da heavy and >=30% [M+Na]+.

Also builds CPU-only DB candidate tables (`candidates_db.parquet` at 10 ppm + `candidates_k128.parquet` with
`curated_flags` and exact `metric_key` truth labels) so GPU engines (`E2E v10.2`, `Forward-v4`, `TreeCross-v7b`,
`Writer v4/v5`) can score H2 in one clean zero-shot pass once ready.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi import chem
from casmi.chem import metric_key, parse_adduct
from casmi.eval.candidates import retrieve
from casmi.eval.report import prior_score

ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = ROOT / "data"
OUT = DATA / "splits/h2_frozen_20261127"

SUPPORTED_ADDUCTS = (
    "[M+H]+",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M-H2O+H]+",
    "[M-H]-",
    "[M+Cl]-",
    "[M+CH2O2-H]-",
    "[M+FA-H]-",
)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_keys(keys: list[str]) -> str:
    payload = ("\n".join(sorted(set(keys))) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _scaffold_family(smi: str | None, fallback_key: str) -> str:
    if not smi:
        return f"key:{fallback_key}"
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return f"key:{fallback_key}"
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        if sc:
            return f"scaf:{hashlib.sha1(sc.encode()).hexdigest()[:12]}"
    except Exception:
        pass
    return f"key:{fallback_key}"


def _exact_mass_and_formula(smi: str) -> tuple[float | None, str | None]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, None
    return float(Descriptors.ExactMolWt(mol)), str(rdMolDescriptors.CalcMolFormula(mol))


def _load_exposed_union() -> tuple[set[str], dict[str, int]]:
    corpus_keys = set(pl.read_parquet(DATA / "corpus/structures.parquet", columns=["key"])["key"].drop_nulls().to_list())
    lib_keys = set(pl.read_parquet(DATA / "library/structures.parquet", columns=["key"])["key"].drop_nulls().to_list())
    wpack_keys = (
        set(pl.read_parquet(DATA / "aligned/wpack/molecules.parquet", columns=["key"])["key"].drop_nulls().to_list())
        if (DATA / "aligned/wpack/molecules.parquet").exists()
        else set()
    )
    wpack2_keys = (
        set(pl.read_parquet(DATA / "aligned/wpack2/molecules.parquet", columns=["key"])["key"].drop_nulls().to_list())
        if (DATA / "aligned/wpack2/molecules.parquet").exists()
        else set()
    )
    w1_q = pl.read_parquet(DATA / "splits/queries.parquet", columns=["key"])
    w1_keys = {str(x)[:14] for x in w1_q["key"].drop_nulls().to_list()}
    qrr = pl.read_parquet(DATA / "tmp/codex_fwd_v45_hybrid_dag_20261127/held-report/query_rr.parquet")
    np500_keys = {str(x)[:14] for x in qrr.filter(pl.col("panel") == "np500-k128")["truth_key"].drop_nulls().to_list()}
    h1_keys = {str(x)[:14] for x in qrr.filter(pl.col("panel") == "h1-k128")["truth_key"].drop_nulls().to_list()}
    w1_eval_keys = {str(x)[:14] for x in qrr.filter(pl.col("panel") == "w1")["truth_key"].drop_nulls().to_list()}
    w1_keys |= w1_eval_keys
    union = corpus_keys | lib_keys | wpack_keys | wpack2_keys | w1_keys | np500_keys | h1_keys
    counts = {
        "corpus": len(corpus_keys),
        "library": len(lib_keys),
        "wpack": len(wpack_keys),
        "wpack2": len(wpack2_keys),
        "w1": len(w1_keys),
        "np500": len(np500_keys),
        "h1": len(h1_keys),
        "union": len(union),
    }
    return union, counts


def _norm_peaks(mzs: list[float], ints: list[float]) -> tuple[list[float], list[float], float]:
    arr_m = np.asarray(mzs, dtype=np.float64)
    arr_i = np.asarray(ints, dtype=np.float64)
    ok = np.isfinite(arr_m) & np.isfinite(arr_i) & (arr_m > 0) & (arr_i > 0)
    arr_m, arr_i = arr_m[ok], arr_i[ok]
    if len(arr_m) == 0:
        return [], [], 0.0
    order = np.argsort(arr_m)
    arr_m, arr_i = arr_m[order], arr_i[order]
    bpi = float(arr_i.max())
    return arr_m.tolist(), (arr_i / bpi).tolist(), bpi


def _build_enveda_ext(exposed: set[str]) -> tuple[list[dict], list[dict]]:
    ef = pl.read_parquet(DATA / "splits/panel_enveda_ext_frozen.parquet")
    # Fetch exact SMILES from raw enveda-180-filtered.parquet via raw_row
    raw_rows = ef["raw_row"].unique().sort().to_list()
    raw_df = (
        pl.scan_parquet(DATA / "raw/enveda180_zenodo/enveda-180-filtered.parquet")
        .with_row_index("raw_row")
        .filter(pl.col("raw_row").is_in(raw_rows))
        .select(["raw_row", "smiles"])
        .collect()
    )
    row_to_smi = dict(zip(raw_df["raw_row"].to_list(), raw_df["smiles"].to_list(), strict=True))

    q_recs, s_recs = [], []
    for (k,), g in ef.group_by(["key"], maintain_order=True):
        assert k not in exposed, f"EnvedaExt key {k} found in exposed union!"
        smi = row_to_smi.get(int(g["raw_row"][0]))
        mk = metric_key(smi) if smi else k
        if mk and mk != k:
            assert mk not in exposed, f"EnvedaExt canonical mkey {mk} found in exposed union!"
        mass, calc_f = _exact_mass_and_formula(smi) if smi else (None, g["formula"][0])
        formula = g["formula"][0] or calc_f
        adducts_list = sorted(set(g["adduct"].to_list()))
        modes_list = sorted(set(g["mode"].to_list()))
        neut_masses = []
        valid_specs = 0
        for r in g.iter_rows(named=True):
            mzs, ints, bpi = _norm_peaks(r["mz"], r["intensity"])
            if len(mzs) < 2:
                continue
            add = r["adduct"]
            pmz = float(r["precursor_mz"])
            with contextlib.suppress(Exception):
                neut_masses.append(float(parse_adduct(add).neutral_mass(pmz)))
            ce_list = [float(x) for x in r["ce"]] if r["ce"] is not None else []
            s_recs.append(
                {
                    "key": k,
                    "stratum": "H2-EnvedaExt",
                    "subsource": "enveda_ext_frozen",
                    "spectrum_id": f"envedaext_{int(r['spec_id'])}",
                    "adduct": add,
                    "ionization_mode": str(r["mode"]),
                    "instrument_type": "timsTOF",
                    "precursor_mz": pmz,
                    "ce": ce_list if ce_list else None,
                    "ce_units": "eV" if ce_list else None,
                    "ms2_mzs": mzs,
                    "ms2_normalized_intensities": ints,
                    "base_peak_intensity": bpi,
                    "n_peaks": len(mzs),
                }
            )
            valid_specs += 1
        assert valid_specs > 0
        q_mass = float(np.median(neut_masses)) if neut_masses else float(mass)
        q_recs.append(
            {
                "key": k,
                "stratum": "H2-EnvedaExt",
                "subsource": "enveda_ext_frozen",
                "smiles": smi,
                "formula": formula,
                "neutral_mass": float(mass) if mass is not None else q_mass,
                "query_mass": q_mass,
                "adducts": adducts_list,
                "modes": modes_list,
                "n_spectra": valid_specs,
                "ce_recorded": True,
                "neg_exp_legacy_decoys": int((g["negative_exposures"] > 0).any()),
            }
        )
    return q_recs, s_recs


def _parse_casmi2017_mgf(text: str) -> list[dict]:
    scans = []
    cur: dict | None = None
    mzs: list[float] = []
    ints: list[float] = []
    inst = "LC-ESI-QTOF"
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("SOURCE_INSTRUMENT="):
            inst = s.split("=", 1)[1].strip() or inst
        elif s.startswith("BEGIN IONS"):
            cur = {"pepmass": None, "charge": None, "inst": inst}
            mzs, ints = [], []
        elif s.startswith("END IONS"):
            if cur is not None:
                cur["mzs"] = mzs
                cur["ints"] = ints
                scans.append(cur)
            cur = None
        elif cur is not None:
            if "=" in s:
                k, v = s.split("=", 1)
                k = k.strip().upper()
                v = v.strip()
                if k == "PEPMASS" and v:
                    with contextlib.suppress(ValueError):
                        cur["pepmass"] = float(v.split()[0])
                elif k == "CHARGE" and v:
                    cur["charge"] = v
            else:
                parts = s.split()
                if len(parts) >= 2:
                    try:
                        mzs.append(float(parts[0]))
                        ints.append(float(parts[1]))
                    except ValueError:
                        pass
    return scans


def _build_ext_zero_ce(exposed: set[str], already_used: set[str]) -> tuple[list[dict], list[dict]]:
    q_recs, s_recs = [], []
    seen = set(already_used)

    # 2A. data/library_gnps gnps_ext no-CE (CC0-1.0)
    lg_st = pl.read_parquet(DATA / "library_gnps/structures.parquet")
    lg_sp = pl.read_parquet(DATA / "library_gnps/spectra.parquet")
    gnps_noce = lg_sp.filter(
        (pl.col("lib") == "gnps_ext")
        & pl.col("high_res")
        & (pl.col("ce").is_null() | (pl.col("ce").list.len() == 0))
    ).join(lg_st.select(["mol_id", "key", "smiles", "formula", "mass"]), on="mol_id", how="inner")
    gnps_noce = gnps_noce.filter(~pl.col("key").is_in(list(exposed | seen)))
    for (k,), g in gnps_noce.group_by(["key"], maintain_order=True):
        smi = g["smiles"][0]
        mk = metric_key(smi) if smi else k
        if not mk or mk in exposed or mk in seen:
            continue
        mass, calc_f = _exact_mass_and_formula(smi) if smi else (float(g["mass"][0]), g["formula"][0])
        neut_masses = []
        valid_specs = 0
        adducts_set, modes_set = set(), set()
        for r in g.iter_rows(named=True):
            add = str(r["adduct"])
            try:
                nm = float(parse_adduct(add).neutral_mass(float(r["precursor_mz"])))
            except Exception:
                continue
            mzs, ints, bpi = _norm_peaks(r["mz"], r["intensity"])
            if len(mzs) < 2:
                continue
            neut_masses.append(nm)
            adducts_set.add(add)
            modes_set.add(str(r["mode"]))
            s_recs.append(
                {
                    "key": mk,
                    "stratum": "H2-ExtZeroCE",
                    "subsource": "gnps_ext_noce",
                    "spectrum_id": f"gnpsext_{int(r['spec_id'])}",
                    "adduct": add,
                    "ionization_mode": str(r["mode"]),
                    "instrument_type": str(r["instrument"] or "Orbitrap"),
                    "precursor_mz": float(r["precursor_mz"]),
                    "ce": None,
                    "ce_units": None,
                    "ms2_mzs": mzs,
                    "ms2_normalized_intensities": ints,
                    "base_peak_intensity": bpi,
                    "n_peaks": len(mzs),
                }
            )
            valid_specs += 1
        if valid_specs > 0:
            seen.add(mk)
            q_recs.append(
                {
                    "key": mk,
                    "stratum": "H2-ExtZeroCE",
                    "subsource": "gnps_ext_noce",
                    "smiles": smi,
                    "formula": g["formula"][0] or calc_f,
                    "neutral_mass": float(mass) if mass is not None else float(np.median(neut_masses)),
                    "query_mass": float(np.median(neut_masses)),
                    "adducts": sorted(adducts_set),
                    "modes": sorted(modes_set),
                    "n_spectra": valid_specs,
                    "ce_recorded": False,
                    "neg_exp_legacy_decoys": 0,
                }
            )

    # 2B. MassSpecGym[test+val] strict metric_key zero-exposure
    msg = pl.read_csv(
        DATA / "raw/massspecgym/MassSpecGym.tsv",
        separator="\t",
        columns=["identifier", "mzs", "intensities", "smiles", "inchikey", "formula", "precursor_mz", "adduct", "instrument_type", "collision_energy", "fold"],
        ignore_errors=True,
    )
    msg = msg.filter(pl.col("fold").is_in(["test", "val"])).with_columns(pl.col("inchikey").str.slice(0, 14).alias("ik14"))
    msg = msg.filter(~pl.col("ik14").is_in(list(exposed | seen)))
    # Group by ik14 and verify tautomer-canonical metric_key!
    for (_ik,), g in msg.group_by(["ik14"], maintain_order=True):
        smi = g["smiles"][0]
        mk = metric_key(smi) if smi else None
        if not mk or mk in exposed or mk in seen:
            continue
        mass, calc_f = _exact_mass_and_formula(smi)
        neut_masses = []
        valid_specs = 0
        adducts_set, modes_set = set(), set()
        any_ce = False
        for r in g.iter_rows(named=True):
            add = str(r["adduct"])
            try:
                ad_obj = parse_adduct(add)
                nm = float(ad_obj.neutral_mass(float(r["precursor_mz"])))
            except Exception:
                continue
            try:
                m_vals = [float(x) for x in str(r["mzs"]).split(",") if x]
                i_vals = [float(x) for x in str(r["intensities"]).split(",") if x]
            except ValueError:
                continue
            mzs, ints, bpi = _norm_peaks(m_vals, i_vals)
            if len(mzs) < 2:
                continue
            ce_s = str(r["collision_energy"]).strip() if r["collision_energy"] is not None else ""
            ce_list = None
            if ce_s and ce_s.lower() not in ("nan", "none", ""):
                try:
                    ce_list = [float(ce_s)]
                    any_ce = True
                except ValueError:
                    pass
            mode = "negative" if add.endswith("-") else "positive"
            neut_masses.append(nm)
            adducts_set.add(add)
            modes_set.add(mode)
            s_recs.append(
                {
                    "key": mk,
                    "stratum": "H2-ExtZeroCE",
                    "subsource": f"massspecgym_{r['fold']}",
                    "spectrum_id": f"msg_{r['identifier']}",
                    "adduct": add,
                    "ionization_mode": mode,
                    "instrument_type": str(r["instrument_type"] or "Orbitrap"),
                    "precursor_mz": float(r["precursor_mz"]),
                    "ce": ce_list,
                    "ce_units": "eV" if ce_list else None,
                    "ms2_mzs": mzs,
                    "ms2_normalized_intensities": ints,
                    "base_peak_intensity": bpi,
                    "n_peaks": len(mzs),
                }
            )
            valid_specs += 1
        if valid_specs > 0:
            seen.add(mk)
            q_recs.append(
                {
                    "key": mk,
                    "stratum": "H2-ExtZeroCE",
                    "subsource": f"massspecgym_{g['fold'][0]}",
                    "smiles": smi,
                    "formula": g["formula"][0] or calc_f,
                    "neutral_mass": float(mass) if mass is not None else float(np.median(neut_masses)),
                    "query_mass": float(np.median(neut_masses)),
                    "adducts": sorted(adducts_set),
                    "modes": sorted(modes_set),
                    "n_spectra": valid_specs,
                    "ce_recorded": any_ce,
                    "neg_exp_legacy_decoys": 0,
                }
            )

    # 2C. CASMI-2017 strict metric_key zero-exposure
    c17 = pl.read_csv(DATA / "raw/casmi_hist/dl/2017_CASMI-solutions.csv", ignore_errors=True)
    chal_summary = pl.read_csv(DATA / "raw/casmi_hist/dl17/Chal1to45Summary.csv", ignore_errors=True)
    c17_mode_1_45 = {
        int(r["ChalNo"]): ("positive" if str(r["ESI Mode"]).strip().lower().startswith("pos") else "negative")
        for r in chal_summary.iter_rows(named=True)
    }
    mgf_map: dict[str, bytes] = {}
    for zn in ("challenges-001-045-msms-mgf-20170908.zip", "challenges-046-243-msms-mgf-20170522.zip"):
        with zipfile.ZipFile(DATA / "raw/casmi_hist/dl17" / zn) as zf:
            for name in zf.namelist():
                m = re.search(r"challenge-(\d+)-msms\.mgf$", name, re.I)
                if m:
                    mgf_map[f"challenge-{int(m.group(1)):03d}"] = zf.read(name)

    for r in c17.iter_rows(named=True):
        smi = r["SMILES"]
        if not smi:
            continue
        mk = metric_key(smi)
        if not mk or mk in exposed or mk in seen:
            continue
        chal = str(r["Challenge"]).strip()
        raw_mgf = mgf_map.get(chal)
        if not raw_mgf:
            continue
        mass, calc_f = _exact_mass_and_formula(smi)
        if mass is None or calc_f is None:
            continue
        scans = _parse_casmi2017_mgf(raw_mgf.decode("utf-8", "replace"))
        chal_no = int(chal.split("-")[1])
        neut_masses = []
        valid_specs = 0
        adducts_set, modes_set = set(), set()
        for si, sc in enumerate(scans):
            mzs, ints, bpi = _norm_peaks(sc["mzs"], sc["ints"])
            if len(mzs) < 2:
                continue
            ch = sc["charge"] or ("1+" if c17_mode_1_45.get(chal_no, "positive") == "positive" else "1-")
            is_neg = "-" in ch
            mode = "negative" if is_neg else "positive"
            pmz = sc["pepmass"]
            # Match adduct against exact mass (or default [M+H]+ / [M-H]- if PEPMASS missing on chal 1-45)
            cand_adducts = ("[M-H]-", "[M+Cl]-", "[M+CH2O2-H]-") if is_neg else ("[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+")
            if pmz is None:
                add = "[M-H]-" if is_neg else "[M+H]+"
                # Compute exact m/z if PEPMASS omitted in MGF (CASMI 1-45)
                ad_obj = parse_adduct(add)
                pmz = float(ad_obj.mz(mass)) if hasattr(ad_obj, "mz") else (mass - 1.007276 if is_neg else mass + 1.007276)
                nm = mass
            else:
                best_add, best_err, best_nm = None, 1e9, None
                for a in cand_adducts:
                    nm_try = float(parse_adduct(a).neutral_mass(pmz))
                    err_ppm = abs(nm_try - mass) / mass * 1e6
                    if err_ppm < best_err:
                        best_err, best_add, best_nm = err_ppm, a, nm_try
                if best_add is None or best_err > 25.0:
                    continue
                add, nm = best_add, best_nm
            neut_masses.append(nm)
            adducts_set.add(add)
            modes_set.add(mode)
            s_recs.append(
                {
                    "key": mk,
                    "stratum": "H2-ExtZeroCE",
                    "subsource": "casmi2017",
                    "spectrum_id": f"casmi17_{chal}_{si}",
                    "adduct": add,
                    "ionization_mode": mode,
                    "instrument_type": sc["inst"],
                    "precursor_mz": float(pmz),
                    "ce": None,
                    "ce_units": None,
                    "ms2_mzs": mzs,
                    "ms2_normalized_intensities": ints,
                    "base_peak_intensity": bpi,
                    "n_peaks": len(mzs),
                }
            )
            valid_specs += 1
        if valid_specs > 0:
            seen.add(mk)
            q_recs.append(
                {
                    "key": mk,
                    "stratum": "H2-ExtZeroCE",
                    "subsource": "casmi2017",
                    "smiles": smi,
                    "formula": calc_f,
                    "neutral_mass": float(mass),
                    "query_mass": float(np.median(neut_masses)),
                    "adducts": sorted(adducts_set),
                    "modes": sorted(modes_set),
                    "n_spectra": valid_specs,
                    "ce_recorded": False,
                    "neg_exp_legacy_decoys": 0,
                }
            )
    return q_recs, s_recs


def _build_multiplex_heavy(exposed: set[str], already_used: set[str]) -> tuple[list[dict], list[dict]]:
    """Stratified 300-key sample from CC0-1.0 gnps-multiplex_ext (200 PubChem C2 + 100 novel C3; 50% >=550 Da, >=30% [M+Na]+)."""
    lg_st = pl.read_parquet(DATA / "library_gnps/structures.parquet")
    lg_sp = pl.read_parquet(DATA / "library_gnps/spectra.parquet")
    ban = exposed | already_used
    fresh_st = lg_st.filter(~pl.col("key").is_in(list(ban)))
    mpx = (
        lg_sp.filter(
            (pl.col("lib") == "gnps-multiplex_ext")
            & pl.col("high_res")
            & (pl.col("n_peaks") >= 2)
            & pl.col("adduct").is_in(list(SUPPORTED_ADDUCTS))
        )
        .join(fresh_st.select(["mol_id", "key", "smiles", "formula", "mass"]), on="mol_id", how="inner")
    )
    # Aggregate per molecule key
    per_k = mpx.group_by("key").agg(
        [
            pl.col("mol_id").first(),
            pl.col("smiles").first(),
            pl.col("formula").first(),
            pl.col("mass").first(),
            pl.col("adduct").unique().alias("adducts"),
            pl.len().alias("n_spec"),
        ]
    ).with_columns(
        has_na=pl.col("adducts").list.contains("[M+Na]+"),
        is_heavy=pl.col("mass") >= 550.0,
    ).sort("key")

    # Determine exact DB membership via db/structures.parquet
    db_iks = (
        pl.scan_parquet(DATA / "db/structures.parquet")
        .filter(pl.col("ik14").is_in(per_k["key"].to_list()))
        .select(["ik14", "in_pubchem"])
        .collect()
    )
    in_db_set = set(db_iks.filter(pl.col("in_pubchem").fill_null(False))["ik14"].to_list())
    per_k = per_k.with_columns(in_pub=pl.col("key").is_in(list(in_db_set)))

    rng = np.random.default_rng(20261127)

    def _pick(df_sub: pl.DataFrame, target_n: int, na_frac: float = 0.35) -> list[str]:
        n_na = int(round(target_n * na_frac))
        na_pool = df_sub.filter(pl.col("has_na"))["key"].to_list()
        non_pool = df_sub.filter(~pl.col("has_na"))["key"].to_list()
        pick_na = rng.choice(na_pool, size=min(n_na, len(na_pool)), replace=False).tolist() if na_pool else []
        rem = target_n - len(pick_na)
        pick_non = rng.choice(non_pool, size=min(rem, len(non_pool)), replace=False).tolist() if non_pool else []
        chosen = pick_na + pick_non
        if len(chosen) < target_n:
            left = [k for k in df_sub["key"].to_list() if k not in set(chosen)]
            chosen += rng.choice(left, size=min(target_n - len(chosen), len(left)), replace=False).tolist()
        return chosen

    # 200 C2 (100 heavy + 100 light) + 100 C3 (50 heavy + 50 light), verifying metric_key zero-exposure
    # Oversample slightly (1.2x) then take exact target after canonical metric_key verification
    targets = [
        ("C2_heavy", per_k.filter(pl.col("in_pub") & pl.col("is_heavy")), 100),
        ("C2_light", per_k.filter(pl.col("in_pub") & ~pl.col("is_heavy")), 100),
        ("C3_heavy", per_k.filter(~pl.col("in_pub") & pl.col("is_heavy")), 50),
        ("C3_light", per_k.filter(~pl.col("in_pub") & ~pl.col("is_heavy")), 50),
    ]
    chosen_keys: list[str] = []
    seen = set(already_used)
    for tag, sub_df, tgt in targets:
        cand = _pick(sub_df, int(tgt * 1.25), na_frac=0.35)
        smi_map = dict(zip(sub_df["key"].to_list(), sub_df["smiles"].to_list(), strict=True))
        kept = []
        for k in cand:
            if len(kept) >= tgt:
                break
            mk = metric_key(smi_map[k]) if smi_map.get(k) else k
            if not mk or mk in exposed or mk in seen:
                continue
            seen.add(mk)
            kept.append(k)
        assert len(kept) == tgt, f"{tag}: only got {len(kept)}/{tgt}"
        chosen_keys.extend(kept)

    sel_sp = mpx.filter(pl.col("key").is_in(chosen_keys)).sort(["key", "spec_id"])
    q_recs, s_recs = [], []
    for (k,), g in sel_sp.group_by(["key"], maintain_order=True):
        smi = g["smiles"][0]
        mk = metric_key(smi) if smi else k
        mass, calc_f = _exact_mass_and_formula(smi) if smi else (float(g["mass"][0]), g["formula"][0])
        neut_masses = []
        valid_specs = 0
        adducts_set, modes_set = set(), set()
        for r in g.iter_rows(named=True):
            add = str(r["adduct"])
            try:
                nm = float(parse_adduct(add).neutral_mass(float(r["precursor_mz"])))
            except Exception:
                continue
            mzs, ints, bpi = _norm_peaks(r["mz"], r["intensity"])
            if len(mzs) < 2:
                continue
            ce_list = [float(x) for x in r["ce"]] if r["ce"] is not None and len(r["ce"]) > 0 else None
            neut_masses.append(nm)
            adducts_set.add(add)
            modes_set.add(str(r["mode"]))
            s_recs.append(
                {
                    "key": mk,
                    "stratum": "H2-MultiplexHeavy",
                    "subsource": "gnps_multiplex_ext",
                    "spectrum_id": f"mpx_{int(r['spec_id'])}",
                    "adduct": add,
                    "ionization_mode": str(r["mode"]),
                    "instrument_type": str(r["instrument"] or "LC-ESI-Orbitrap"),
                    "precursor_mz": float(r["precursor_mz"]),
                    "ce": ce_list,
                    "ce_units": str(r["ce_units"]) if ce_list else None,
                    "ms2_mzs": mzs,
                    "ms2_normalized_intensities": ints,
                    "base_peak_intensity": bpi,
                    "n_peaks": len(mzs),
                }
            )
            valid_specs += 1
        assert valid_specs > 0
        q_recs.append(
            {
                "key": mk,
                "stratum": "H2-MultiplexHeavy",
                "subsource": "gnps_multiplex_ext",
                "smiles": smi,
                "formula": g["formula"][0] or calc_f,
                "neutral_mass": float(mass) if mass is not None else float(np.median(neut_masses)),
                "query_mass": float(np.median(neut_masses)),
                "adducts": sorted(adducts_set),
                "modes": sorted(modes_set),
                "n_spectra": valid_specs,
                "ce_recorded": True,
                "neg_exp_legacy_decoys": 0,
            }
        )
    return q_recs, s_recs


def _to_competition_test(specs_df: pl.DataFrame, *, mask_ce: bool) -> pl.DataFrame:
    schema = pl.read_parquet_schema(DATA / "raw/competition/test.parquet")
    if mask_ce:
        df = specs_df.select(
            molecule_id=pl.col("molecule_id"),
            spectrum_id=pl.col("spectrum_id"),
            ms2_mzs=pl.col("ms2_mzs"),
            ms2_normalized_intensities=pl.col("ms2_normalized_intensities"),
            base_peak_intensity=pl.col("base_peak_intensity"),
            adduct=pl.col("adduct"),
            ionization_mode=pl.col("ionization_mode"),
            instrument_type=pl.col("instrument_type"),
            precursor_mz=pl.col("precursor_mz"),
            collision_energy_orig=pl.lit(None, pl.String),
            collision_energy_ev=pl.lit(None, pl.List(pl.Float64)),
            collision_energy_orig_units=pl.lit(None, pl.String),
        )
    else:
        df = specs_df.select(
            molecule_id=pl.col("molecule_id"),
            spectrum_id=pl.col("spectrum_id"),
            ms2_mzs=pl.col("ms2_mzs"),
            ms2_normalized_intensities=pl.col("ms2_normalized_intensities"),
            base_peak_intensity=pl.col("base_peak_intensity"),
            adduct=pl.col("adduct"),
            ionization_mode=pl.col("ionization_mode"),
            instrument_type=pl.col("instrument_type"),
            precursor_mz=pl.col("precursor_mz"),
            collision_energy_orig=pl.when(pl.col("ce").is_not_null())
            .then(pl.col("ce").list.eval(pl.element().round(1).cast(pl.String)).list.join(","))
            .otherwise(None),
            collision_energy_ev=pl.col("ce"),
            collision_energy_orig_units=pl.col("ce_units"),
        )
    return df.select([pl.col(c).cast(t) for c, t in schema.items()])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    exposed, exp_counts = _load_exposed_union()
    print(f"Loaded strict exposed union: {exp_counts}")

    q1, s1 = _build_enveda_ext(exposed)
    used = {r["key"] for r in q1}
    print(f"Built H2-EnvedaExt: {len(q1)} queries, {len(s1)} spectra")

    q2, s2 = _build_ext_zero_ce(exposed, used)
    used |= {r["key"] for r in q2}
    print(f"Built H2-ExtZeroCE: {len(q2)} queries, {len(s2)} spectra")

    q3, s3 = _build_multiplex_heavy(exposed, used)
    used |= {r["key"] for r in q3}
    print(f"Built H2-MultiplexHeavy: {len(q3)} queries, {len(s3)} spectra")

    all_q = q1 + q2 + q3
    all_s = s1 + s2 + s3

    # Hard zero-exposure & uniqueness invariants!
    all_keys = [r["key"] for r in all_q]
    assert len(all_keys) == len(set(all_keys)), "Duplicate metric_key across H2 strata!"
    overlap = set(all_keys) & exposed
    assert not overlap, f"EXPOSURE VIOLATION: {len(overlap)} keys overlap exposed union!"

    # Assign deterministic qid & molecule_id sorted by (stratum, key)
    all_q.sort(key=lambda r: (r["stratum"], r["key"]))
    key_to_qid = {}
    for i, r in enumerate(all_q):
        r["qid"] = i
        r["molecule_id"] = f"H2_{i:04d}"
        r["family"] = _scaffold_family(r["smiles"], r["key"])
        key_to_qid[r["key"]] = (i, r["molecule_id"])

    for s in all_s:
        qid, mid = key_to_qid[s["key"]]
        s["qid"] = qid
        s["molecule_id"] = mid

    queries_df = pl.DataFrame(all_q).sort("qid")
    spectra_df = pl.DataFrame(all_s).sort(["qid", "spectrum_id"])

    # Build CPU-only 10 ppm DB candidate table across ALL H2 queries!
    print(f"\nRetrieving 10 ppm DB candidates for all {len(queries_df)} H2 queries...")
    empty_lib = pl.DataFrame(
        schema={"smiles": pl.String, "formula": pl.String, "mono": pl.Float64, "lib_mol_id": pl.Int64}
    )
    masses_df = queries_df.select(["qid", "query_mass"])
    cands_db, _ = retrieve(masses_df, ppm=10.0, library=empty_lib, threads=4)
    print(f"Retrieved {len(cands_db):,} raw DB candidate rows across {cands_db['qid'].n_unique()} queries")

    # Join curated_flags (HMDB, ChEBI, LIPID MAPS, NPAtlas) and compute clean prior_score
    cf = pl.read_parquet(DATA / "db/curated_flags.parquet")
    drop_cf = [c for c in cf.columns if c != "ik14" and c in cands_db.columns]
    if drop_cf:
        cands_db = cands_db.drop(drop_cf)
    cands_db = cands_db.join(cf, on="ik14", how="left", validate="m:1").with_columns(
        pl.col("in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas").fill_null(False)
    )

    # Exact tautomer-canonical truth labeling: check ik14 == truth_key OR RDKit metric_key on matching-formula rows!
    q_truth = queries_df.select(["qid", pl.col("key").alias("truth_key"), pl.col("formula").alias("truth_formula")])
    cands_db = cands_db.join(q_truth, on="qid", how="left")
    need_mk = cands_db.filter((pl.col("ik14") != pl.col("truth_key")) & (pl.col("formula") == pl.col("truth_formula")))
    uniq_smis = need_mk["smiles"].drop_nulls().unique().to_list()
    print(f"Computing exact tautomer metric_keys on {len(uniq_smis):,} same-formula candidates...")
    mk_vals = chem.metric_keys(uniq_smis, workers=4)
    mk_df = pl.DataFrame(
        {"smiles": uniq_smis, "mkey": [x.decode() if isinstance(x, bytes) else (x or "") for x in mk_vals]}
    )
    cands_db = cands_db.join(mk_df, on="smiles", how="left").with_columns(
        mkey=pl.when(pl.col("mkey").is_not_null() & (pl.col("mkey") != "")).then("mkey").otherwise("ik14")
    ).with_columns(
        is_true=(pl.col("ik14") == pl.col("truth_key")) | (pl.col("mkey") == pl.col("truth_key")),
        prior_score=prior_score(),
    ).drop(["truth_key", "truth_formula"])

    # Drop disallowed pc_sids from frozen candidate tables for cleanliness!
    if "pc_sids" in cands_db.columns:
        cands_db = cands_db.drop("pc_sids")
    cands_db = cands_db.sort(["qid", "ik14"])

    # Build K=128 prior-ranked shortlist (matching DB top-128 candidate pool)
    cands_k128 = (
        cands_db.sort(["qid", "prior_score", "ik14"], descending=[False, True, False])
        .group_by("qid", maintain_order=True)
        .head(128)
        .sort(["qid", "ik14"])
    )

    # Enrich queries_df with truth DB / NP / popularity / C2 vs C3 / recall stats
    truth_rows = (
        cands_db.filter(pl.col("is_true"))
        .group_by("qid")
        .agg(
            [
                pl.lit(True).alias("in_db_10ppm"),
                pl.col("in_pubchem").any().alias("in_pubchem"),
                (pl.col("in_coconut") | pl.col("in_lotus")).any().alias("in_np_db"),
                pl.col("pc_synonyms").max().fill_null(0).alias("pc_synonyms"),
                pl.col("pc_literature").max().fill_null(0).alias("pc_literature"),
            ]
        )
    )
    k128_hits = cands_k128.filter(pl.col("is_true")).select(["qid", pl.lit(True).alias("in_k128_prior")]).unique()
    cand_cnts = cands_db.group_by("qid").agg(pl.len().alias("n_db_cands_10ppm"))
    queries_df = (
        queries_df.join(truth_rows, on="qid", how="left")
        .join(k128_hits, on="qid", how="left")
        .join(cand_cnts, on="qid", how="left")
        .with_columns(
            in_db_10ppm=pl.col("in_db_10ppm").fill_null(False),
            in_k128_prior=pl.col("in_k128_prior").fill_null(False),
            in_pubchem=pl.col("in_pubchem").fill_null(False),
            in_np_db=pl.col("in_np_db").fill_null(False),
            pc_synonyms=pl.col("pc_synonyms").fill_null(0),
            pc_literature=pl.col("pc_literature").fill_null(0),
            n_db_cands_10ppm=pl.col("n_db_cands_10ppm").fill_null(0),
        )
        .with_columns(cls=pl.when(pl.col("in_db_10ppm")).then(pl.lit("C2")).otherwise(pl.lit("C3")))
        .sort("qid")
    )

    # Write frozen artifacts
    p_q = OUT / "queries.parquet"
    p_s = OUT / "spectra.parquet"
    p_tn = OUT / "test_native.parquet"
    p_tm = OUT / "test_ce_masked.parquet"
    p_db = OUT / "candidates_db.parquet"
    p_k128 = OUT / "candidates_k128.parquet"

    queries_df.write_parquet(p_q)
    spectra_df.write_parquet(p_s)
    _to_competition_test(spectra_df, mask_ce=False).write_parquet(p_tn)
    _to_competition_test(spectra_df, mask_ce=True).write_parquet(p_tm)
    cands_db.write_parquet(p_db)
    cands_k128.write_parquet(p_k128)

    # Compute per-stratum summary & prior-only baseline MRR@25 (expected-ties on K128)
    strata_stats = {}
    print("\n" + "=" * 88)
    print("FROZEN H2 SUMMARY (STRICT ZERO-EXPOSURE HOLDOUT — DO NOT TUNE ON H2!)")
    print("=" * 88)
    for st in ("H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy"):
        qs = queries_df.filter(pl.col("stratum") == st)
        ss = spectra_df.filter(pl.col("stratum") == st)
        ks = qs["key"].to_list()
        c_sub = cands_k128.join(qs.select("qid"), on="qid", how="semi")
        # Compute simple prior_score and pc_synonyms MRR@25 on K128
        mrr_prior, mrr_syn = [], []
        for qid in qs["qid"].to_list():
            g = c_sub.filter(pl.col("qid") == qid)
            if len(g) == 0 or not g["is_true"].any():
                mrr_prior.append(0.0)
                mrr_syn.append(0.0)
                continue
            for arr, col in ((mrr_prior, "prior_score"), (mrr_syn, "pc_synonyms")):
                v = g[col].cast(pl.Float64).fill_null(-1e9).to_numpy()
                tr = g["is_true"].to_numpy()
                best_t = v[tr].max()
                gt = int((v[~tr] > best_t).sum())
                eq = int((v[~tr] == best_t).sum())
                # Expected reciprocal rank under uniform random tie-breaking
                rr = float(np.mean([1.0 / (gt + 1 + k) if (gt + 1 + k) <= 25 else 0.0 for k in range(eq + 1)]))
                arr.append(rr)
        st_info = {
            "n_queries": len(qs),
            "n_spectra": len(ss),
            "n_families": int(qs["family"].n_unique()),
            "subsources": qs["subsource"].value_counts().sort("count", descending=True).to_dicts(),
            "keys_sha256": _sha256_keys(ks),
            "c2_db_10ppm": int(qs["in_db_10ppm"].sum()),
            "c3_novel": int((~qs["in_db_10ppm"]).sum()),
            "in_k128_prior": int(qs["in_k128_prior"].sum()),
            "heavy_550": int((qs["neutral_mass"] >= 550.0).sum()),
            "median_mass": round(float(qs["neutral_mass"].median()), 1),
            "has_neg_queries": int(qs.filter(pl.col("modes").list.contains("negative")).height),
            "has_na_queries": int(qs.filter(pl.col("adducts").list.contains("[M+Na]+")).height),
            "np_db_truths": int(qs["in_np_db"].sum()),
            "lit0_c2": int(qs.filter(pl.col("in_db_10ppm") & (pl.col("pc_literature") == 0)).height),
            "syn_le5_c2": int(qs.filter(pl.col("in_db_10ppm") & (pl.col("pc_synonyms") <= 5)).height),
            "median_db_cands_10ppm": int(qs["n_db_cands_10ppm"].median()),
            "prior_score_mrr25_k128": round(float(np.mean(mrr_prior)), 5),
            "pc_synonyms_mrr25_k128": round(float(np.mean(mrr_syn)), 5),
        }
        strata_stats[st] = st_info
        print(
            f"  {st:<18s}: Q={st_info['n_queries']:>3d} (C2={st_info['c2_db_10ppm']:>3d}, C3={st_info['c3_novel']:>3d}, "
            f"K128_rec={st_info['in_k128_prior']:>3d}), spec={st_info['n_spectra']:>4d}, fam={st_info['n_families']:>3d}, "
            f"hv>=550={st_info['heavy_550']:>3d}, med_mz={st_info['median_mass']:>5.1f}, neg={st_info['has_neg_queries']:>2d}, "
            f"Na+={st_info['has_na_queries']:>3d}, NP={st_info['np_db_truths']:>2d}, syn<=5(C2)={st_info['syn_le5_c2']:>3d}, "
            f"med_cands={st_info['median_db_cands_10ppm']:>4d}, prior_MRR={st_info['prior_score_mrr25_k128']:.4f}, syn_MRR={st_info['pc_synonyms_mrr25_k128']:.4f}"
        )

    manifest = {
        "format": "casmi-h2-frozen-holdout-v1",
        "frozen_date": "2026-11-27",
        "policy": "STRICTLY ZERO-SHOT ONLY. NEVER tune hyperparameters, select checkpoints, or fit rankers on H2.",
        "total_queries": len(queries_df),
        "total_spectra": len(spectra_df),
        "all_keys_sha256": _sha256_keys(all_keys),
        "zero_exposure_proof": {
            "checked_against_counts": exp_counts,
            "overlap_count": 0,
            "tautomer_canonical_metric_key_verified": True,
            "cross_stratum_duplicates": 0,
        },
        "strata": strata_stats,
        "files": {
            p.name: {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}
            for p in (p_q, p_s, p_tn, p_tm, p_db, p_k128)
        },
    }
    p_man = OUT / "manifest.json"
    p_man.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nWrote frozen H2 manifest to {p_man}")
    print(f"All-keys SHA-256: {manifest['all_keys_sha256']}")
    print(f"Manifest SHA-256: {_sha256_file(p_man)}")


if __name__ == "__main__":
    main()
