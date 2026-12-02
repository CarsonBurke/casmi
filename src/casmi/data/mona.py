"""MoNA LC-MS/MS public export (`MoNA-export-LC-MS-MS_Spectra-msp.zip`), read into the competition training file's
columns with strict Zero-NIST and Zero-Proprietary provenance auditing.

Input (data/raw/mona/):
  MoNA-export-LC-MS-MS_Spectra-msp.zip  MSP export of MoNA LC-MS/MS spectra

A record is admissible ONLY when (`REFUSALS`, in order):
  * its spectrum type is MS2 (or unset with >=2 peaks);
  * nothing in its metadata (`Name`, `DB#`, `Comments`, `Instrument_type`, `Instrument`, `Synon`) mentions NIST
    (except the explicitly allowed `GNPS-NIST14-MATCHES`) or any proprietary/vendor library (`Wiley`, `MassFinder`,
    `Metlin`, `mzCloud`, `MetaboBASE`, `Sumner`, `iTree`, `SCIEX library`, `PCDL`, `Waters/Agilent/Bruker proprietary`);
  * its `Comments` carries an explicit open license (`license=...`) in `OPEN_LICENSES` (CC0, CC BY, CC BY-SA,
    CC BY-NC, CC BY-NC-SA; ND and unlicensed records are refused);
  * it has >= 2 peaks, a valid InChIKey (14-char first block), a SMILES string in `Comments`, a positive precursor m/z,
    a parsable adduct, and a valid ion mode (`P`/`N`).

`high_res_only=True` asks `casmi.data.library_build` to retain only high-resolution spectra.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import polars as pl

from casmi.data.domains import instrument_domain
from casmi.data.massbank import canonical_adducts, collision_energy

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data/raw/mona"
ZIP = RAW / "MoNA-export-LC-MS-MS_Spectra-msp.zip"
LIB = "mona_ext"

NIST_RE = re.compile(r"\bnist\d*\b|nist[\s_-]*(?:05|08|11|12|14|17|20|23|24|25)", re.IGNORECASE)
PROPRIETARY_RE = re.compile(
    r"wiley|massfinder|metlin|mzcloud|metabobase|sumner\s+library|bruker\.com|\bitree\b|"
    r"sciex[\s_-]*library|waters[\s_-]*(?:proprietary|commercial|library)|"
    r"agilent[\s_-]*(?:proprietary|commercial|library|pcdl)|"
    r"bruker[\s_-]*(?:proprietary|commercial|library)|"
    r"proprietary|commercial\s+license|all\s+rights\s+reserved",
    re.IGNORECASE,
)
OPEN_LICENSES = frozenset({
    "CC0", "CC0 1.0", "CC0-1.0",
    "CC BY", "CC-BY", "CC BY 4.0", "CC-BY-4.0", "CC BY 3.0",
    "CC BY-SA", "CC-BY-SA", "CC BY SA", "CC BY-SA 4.0", "CC-BY-SA-4.0",
    "CC BY-NC", "CC-BY-NC", "CC BY-NC 4.0", "CC-BY-NC-4.0",
    "CC BY-NC-SA", "CC-BY-NC-SA", "CC BY-SA NC", "CC BY-NC-SA 4.0", "CC-BY-NC-SA-4.0",
    "LICENSE CC-BY-NC-SA 4.0 INTERNATIONAL",
    "DL-DE/BY-2-0",
})
REFUSALS = (
    "not_ms2",
    "nist_origin",
    "vendor_library",
    "unlicensed",
    "license_not_open",
    "too_few_peaks",
    "no_structure",
    "no_precursor",
    "no_mode",
    "no_adduct",
)
COLUMNS = (
    "accession", "contributor", "license", "spectrum_type", "ingest_lib", "normalized_smiles", "inchikey14",
    "molecular_formula", "ionization_mode", "instrument_type", "adduct", "precursor_mz", "collision_energy_ev",
    "collision_energy_orig_units", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity",
    "high_res_only", "admissible", "refusal",
)

_LICENSE_RE = re.compile(r'"license=([^"]*)"')
_SMILES_RE = re.compile(r'"SMILES=([^"]*)"')
_COMPUTED_SMILES_RE = re.compile(r'"computed SMILES=([^"]*)"')
_AUTHOR_RE = re.compile(r'"(?:submitter|author)=([^"]*)"')
_ION_MODES = {"P": "positive", "POSITIVE": "positive", "N": "negative", "NEGATIVE": "negative"}
_WANTED = frozenset({
    "Name", "DB#", "InChIKey", "Precursor_type", "Spectrum_type", "PrecursorMZ",
    "Instrument_type", "Instrument", "Ion_mode", "Collision_energy", "Formula", "Comments",
})


def _parse_peaks(lines: list[str]) -> tuple[list[float], list[float], float]:
    mz: list[float] = []
    inten: list[float] = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 2:
            try:
                m = float(parts[0])
                v = float(parts[1])
            except ValueError:
                continue
            if m > 0 and v > 0:
                mz.append(m)
                inten.append(v)
    if not inten:
        return [], [], 0.0
    top = max(inten)
    return mz, [v / top for v in inten], top


def read_release(path: Path = ZIP, adduct_spellings: list[str] = ()) -> tuple[pl.DataFrame, dict]:
    """Stream `MoNA-export-LC-MS-MS_Spectra-msp.zip`, apply strict Zero-NIST/Zero-Proprietary & open-license filters,
    and return `(admissible_records_df, audit_summary_dict)`.

    Refused records are counted in `audit_summary_dict` (with exact rejection reasons and rejected license values)
    without materialising 1.25M refused peak lists in RAM.
    """
    refused: dict[str, int] = {r: 0 for r in REFUSALS}
    licenses_kept: dict[str, int] = {}
    licenses_rejected: dict[str, int] = {}
    total = 0
    rows: list[dict] = []

    def _emit(meta: dict[str, str], peak_lines: list[str], synons: list[str]) -> None:
        nonlocal total
        total += 1
        spec_type = (meta.get("Spectrum_type") or "").upper()
        if spec_type and spec_type != "MS2":
            refused["not_ms2"] += 1
            return

        comments = meta.get("Comments") or ""
        name = meta.get("Name") or ""
        db = meta.get("DB#") or ""
        inst_type = meta.get("Instrument_type") or ""
        inst_full = meta.get("Instrument") or ""
        syn_text = " ".join(synons)
        full_text = f"{name} {db} {syn_text} {comments} {inst_type} {inst_full}"

        if NIST_RE.search(full_text) and "gnps-nist14-matches" not in full_text.lower():
            refused["nist_origin"] += 1
            return
        if PROPRIETARY_RE.search(full_text):
            refused["vendor_library"] += 1
            return

        m_lic = _LICENSE_RE.search(comments)
        lic = m_lic.group(1).strip() if m_lic else ""
        if not lic:
            refused["unlicensed"] += 1
            return
        if lic.upper() not in OPEN_LICENSES:
            refused["license_not_open"] += 1
            licenses_rejected[lic] = licenses_rejected.get(lic, 0) + 1
            return

        if len(peak_lines) < 2:
            refused["too_few_peaks"] += 1
            return

        ik = (meta.get("InChIKey") or "").strip()
        ik14 = ik[:14] if len(ik) >= 14 else ""
        m_smi = _SMILES_RE.search(comments) or _COMPUTED_SMILES_RE.search(comments)
        smi = m_smi.group(1).strip() if m_smi else ""
        if not ik14 or not smi:
            refused["no_structure"] += 1
            return

        try:
            prec = float(meta.get("PrecursorMZ") or "")
        except ValueError:
            prec = 0.0
        if prec <= 0.0:
            refused["no_precursor"] += 1
            return

        mode = _ION_MODES.get((meta.get("Ion_mode") or "").strip().upper())
        if mode is None:
            refused["no_mode"] += 1
            return

        raw_adduct = (meta.get("Precursor_type") or "").strip()
        if not raw_adduct:
            refused["no_adduct"] += 1
            return

        mz, inten, base_peak = _parse_peaks(peak_lines)
        if len(mz) < 2:
            refused["too_few_peaks"] += 1
            return

        m_auth = _AUTHOR_RE.search(comments)
        contributor = m_auth.group(1).strip() if m_auth else "MoNA"
        inst = inst_type or inst_full or None
        ce_ev, ce_unit = collision_energy(meta.get("Collision_energy"), prec, instrument_domain(inst))
        licenses_kept[lic] = licenses_kept.get(lic, 0) + 1
        rows.append({
            "accession": db or name,
            "contributor": contributor,
            "license": lic,
            "spectrum_type": "MS2",
            "ingest_lib": LIB,
            "normalized_smiles": smi,
            "inchikey14": ik14,
            "molecular_formula": meta.get("Formula") or None,
            "ionization_mode": mode,
            "instrument_type": inst,
            "raw_adduct": raw_adduct,
            "precursor_mz": prec,
            "collision_energy_ev": ce_ev,
            "collision_energy_orig_units": ce_unit,
            "ms2_mzs": mz,
            "ms2_normalized_intensities": inten,
            "base_peak_intensity": base_peak,
            "high_res_only": True,
        })

    meta: dict[str, str] = {}
    peak_lines: list[str] = []
    synons: list[str] = []
    in_peaks = False
    with zipfile.ZipFile(path) as zf, zf.open(zf.infolist()[0]) as raw:
        stream = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
        for line in stream:
            if line in ("\n", "\r\n"):
                if meta:
                    _emit(meta, peak_lines, synons)
                meta, peak_lines, synons, in_peaks = {}, [], [], False
            elif in_peaks:
                peak_lines.append(line)
            else:
                k, sep, v = line.partition(":")
                if not sep:
                    continue
                if k == "Num Peaks":
                    in_peaks = True
                elif k == "Synon":
                    synons.append(v.strip())
                elif k in _WANTED and k not in meta:
                    meta[k] = v.strip()
        if meta:
            _emit(meta, peak_lines, synons)

    if not rows:
        empty = pl.DataFrame(schema={
            "accession": pl.String, "contributor": pl.String, "license": pl.String,
            "spectrum_type": pl.String, "ingest_lib": pl.String, "normalized_smiles": pl.String,
            "inchikey14": pl.String, "molecular_formula": pl.String, "ionization_mode": pl.String,
            "instrument_type": pl.String, "adduct": pl.String, "precursor_mz": pl.Float64,
            "collision_energy_ev": pl.List(pl.Float64), "collision_energy_orig_units": pl.String,
            "ms2_mzs": pl.List(pl.Float64), "ms2_normalized_intensities": pl.List(pl.Float64),
            "base_peak_intensity": pl.Float64, "high_res_only": pl.Boolean,
            "admissible": pl.Boolean, "refusal": pl.String,
        })
        return empty, {"records": total, "admissible": 0, "refused": refused, "licenses_kept": {}, "licenses_rejected": licenses_rejected}

    df = pl.DataFrame(rows, schema_overrides={
        "collision_energy_ev": pl.List(pl.Float64),
        "ms2_mzs": pl.List(pl.Float64),
        "ms2_normalized_intensities": pl.List(pl.Float64),
    })
    raw_adducts = df["raw_adduct"].drop_nulls().unique().to_list()
    canonical = canonical_adducts(raw_adducts, list(adduct_spellings))
    df = df.with_columns(
        adduct=pl.col("raw_adduct").replace_strict(canonical, default=None, return_dtype=pl.String),
    ).with_columns(
        refusal=pl.when(pl.col("adduct").is_null()).then(pl.lit("no_adduct")).otherwise(pl.lit(None, pl.String)),
    ).with_columns(
        admissible=pl.col("refusal").is_null(),
    ).select(*COLUMNS)

    n_bad_adduct = int((df["refusal"] == "no_adduct").sum())
    refused["no_adduct"] += n_bad_adduct
    admissible_df = df.filter(pl.col("admissible"))
    audit = {
        "records": total,
        "admissible": admissible_df.height,
        "refused": refused,
        "licenses_kept": dict(sorted(licenses_kept.items(), key=lambda kv: -kv[1])),
        "licenses_rejected": dict(sorted(licenses_rejected.items(), key=lambda kv: -kv[1])),
    }
    return admissible_df, audit
