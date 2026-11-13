"""Parse downloaded public spectral libraries into one normalized parquet per library.

Inputs are untrusted downloads read as text only. Run with
`uv run python -I scripts/data_survey/parse_spectra.py --raw data/raw --out <dir> --only massspecgym ...`.

Row: lib, spec_id, sublib, name, smiles, inchikey (as given), ik14 (given key block, else RDKit from SMILES),
precursor_mz, adduct, ion_mode, instrument_type, ms_level, mzs, intensities (max-normalized).
"""

from __future__ import annotations

import argparse
import io
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl

COLS = ("spec_id", "sublib", "name", "smiles", "inchikey", "precursor_mz", "adduct", "ion_mode",
        "instrument_type", "ms_level", "mzs", "intensities")


def _peaks(lines: list[str]) -> tuple[list[float], list[float]]:
    mz, it = [], []
    for ln in lines:
        parts = ln.replace(",", " ").replace(";", " ").split()
        if len(parts) >= 2:
            try:
                mz.append(float(parts[0]))
                it.append(float(parts[1]))
            except ValueError:
                continue
    if it:
        top = max(it)
        if top > 0:
            it = [v / top for v in it]
    return mz, it


def _f(x: str | None) -> float | None:
    if x is None:
        return None
    m = re.match(r"\s*([0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)", x)
    return float(m.group(1)) if m else None


def read_mgf(path: Path, lib: str) -> list[dict]:
    rows, meta, peaks, inside = [], {}, [], False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line == "BEGIN IONS":
                meta, peaks, inside = {}, [], True
            elif line == "END IONS":
                mz, it = _peaks(peaks)
                rows.append({
                    "spec_id": meta.get("SPECTRUMID"), "sublib": meta.get("ORGANISM"), "name": meta.get("NAME"),
                    "smiles": meta.get("SMILES") if meta.get("SMILES") not in (None, "N/A", "") else None,
                    "inchikey": None, "precursor_mz": _f(meta.get("PEPMASS")),
                    "adduct": (meta.get("NAME") or "").rsplit(" ", 1)[-1] or None,
                    "ion_mode": (meta.get("IONMODE") or "").lower() or None,
                    "instrument_type": meta.get("SOURCE_INSTRUMENT"), "ms_level": meta.get("MSLEVEL"),
                    "mzs": mz, "intensities": it, "_inchi": meta.get("INCHI"),
                })
                inside = False
            elif inside:
                if "=" in line and not line[0].isdigit():
                    k, v = line.split("=", 1)
                    meta[k.upper()] = v
                elif line:
                    peaks.append(line)
    return rows


def _msp_blocks(stream):
    meta: dict[str, str] = {}
    peaks: list[str] = []
    in_peaks = False
    for line in stream:
        line = line.strip()
        if not line:
            if meta:
                yield meta, peaks
            meta, peaks, in_peaks = {}, [], False
            continue
        if in_peaks:
            peaks.append(line)
        elif ":" in line:
            k, v = line.split(":", 1)
            k = k.strip().lower()
            if k == "num peaks":
                in_peaks = True
            meta[k] = meta[k] + "\n" + v.strip() if k in meta else v.strip()
    if meta:
        yield meta, peaks


def _comment_field(comments: str, key: str) -> str | None:
    m = re.search(r'"' + re.escape(key) + r'=([^"]*)"', comments or "")
    return m.group(1) if m else None


def msp_rows(stream, lib: str, skip=None) -> list[dict]:
    rows = []
    for meta, peaks in _msp_blocks(stream):
        comments = meta.get("comments", "")
        if skip is not None and skip(meta, comments):
            continue
        mz, it = _peaks(peaks)
        smiles = meta.get("smiles") or _comment_field(comments, "SMILES") or _comment_field(comments, "computed SMILES")
        rows.append({
            "spec_id": meta.get("db#") or meta.get("id"),
            "sublib": _comment_field(comments, "submitter") if lib == "mona" else None,
            "name": meta.get("name"), "smiles": smiles or None, "inchikey": meta.get("inchikey") or None,
            "precursor_mz": _f(meta.get("precursormz")), "adduct": meta.get("precursor_type"),
            "ion_mode": (meta.get("ion_mode") or "").lower() or None,
            "instrument_type": meta.get("instrument_type"), "ms_level": meta.get("spectrum_type"),
            "mzs": mz, "intensities": it, "_comments": comments,
        })
    return rows


def read_massbank(raw: Path) -> list[dict]:
    with open(raw / "massbank/MassBank_NISTformat.msp", encoding="utf-8", errors="replace") as f:
        return msp_rows(f, "massbank")


def read_mona(raw: Path) -> list[dict]:
    with zipfile.ZipFile(raw / "mona/MoNA-export-LC-MS-MS_Spectra-msp.zip") as z:
        name = next(n for n in z.namelist() if n.endswith(".msp"))
        with z.open(name) as f:
            # Enveda-180 (1.16M spectra) is already the largest competition train library; skip it here.
            rows = msp_rows(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), "mona",
                            skip=lambda m, c: "(Enveda)" in c)
    for r in rows:
        # MoNA records the originating library in the comments; keep it for NIST/Enveda filtering.
        c = r.pop("_comments")
        sub = (_comment_field(c, "submitter") or "").removeprefix("submitter = ")
        r["sublib"] = sub or r["sublib"]
        r["license"] = _comment_field(c, "license")
    return rows


def read_massspecgym(raw: Path) -> list[dict]:
    df = pl.read_csv(raw / "massspecgym/MassSpecGym1.5.tsv", separator="\t", infer_schema=False)
    rows = []
    for r in df.iter_rows(named=True):
        mz = [float(x) for x in r["mzs"].split(",")]
        it = [float(x) for x in r["intensities"].split(",")]
        top = max(it) if it else 1.0
        rows.append({
            "spec_id": r["identifier"], "sublib": r["fold"], "name": None, "smiles": r["smiles"],
            "inchikey": r["inchikey"], "precursor_mz": float(r["precursor_mz"]), "adduct": r["adduct"],
            "ion_mode": "positive" if r["adduct"].endswith("+") else "negative",
            "instrument_type": r["instrument_type"], "ms_level": "MS2",
            "mzs": mz, "intensities": [v / top for v in it],
        })
    return rows


READERS = {
    "massspecgym": read_massspecgym,
    "gnps_nist14_matches": lambda raw: read_mgf(raw / "gnps_nist14_matches/GNPS-NIST14-MATCHES.mgf", "gnps_nist14"),
    "mona_gnps": lambda raw: read_mgf(raw / "mona_gnps/MONA.mgf", "mona_gnps"),
    "massbank": read_massbank,
    "mona": read_mona,
}


def _ik14(items: list[tuple[str | None, str | None]]) -> list[str | None]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out = []
    for smi, inchi in items:
        key = None
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None and inchi and inchi.startswith("InChI="):
            mol = Chem.MolFromInchi(inchi)
        if mol is not None:
            try:
                key = Chem.MolToInchiKey(mol)[:14] or None
            except Exception:
                key = None
        out.append(key)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=list(READERS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for lib in args.only:
        rows = READERS[lib](args.raw)
        given = [(r["inchikey"] or "")[:14] or None for r in rows]
        todo = [i for i, g in enumerate(given) if not (g and re.fullmatch(r"[A-Z]{14}", g))]
        items = [(rows[i]["smiles"], rows[i].get("_inchi")) for i in todo]
        chunks = [items[i:i + 2000] for i in range(0, len(items), 2000)]
        with ProcessPoolExecutor(args.workers) as ex:
            keys = [k for part in ex.map(_ik14, chunks) for k in part]
        for i, k in zip(todo, keys):
            given[i] = k
        data = {c: [r.get(c) for r in rows] for c in COLS + (("license",) if lib == "mona" else ())}
        data["ik14"] = given
        df = pl.DataFrame(data, schema_overrides={"mzs": pl.List(pl.Float64), "intensities": pl.List(pl.Float64),
                                                  "precursor_mz": pl.Float64})
        df = df.with_columns(lib=pl.lit(lib), n_peaks=pl.col("mzs").list.len())
        df.write_parquet(args.out / f"{lib}.parquet", compression="zstd")
        print(lib, df.height, "with ik14", df["ik14"].is_not_null().sum(), "unique ik14", df["ik14"].n_unique(),
              flush=True)


if __name__ == "__main__":
    main()
