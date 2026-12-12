"""Public plant standards with source-specific acquisition and license checks.

Only the two original, independently collected CC BY 4.0 deposits pinned
below are accepted. No credentials, vendor lookups, or external annotations.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path("data/tmp/discovery_botanical_release_20261212")
LICENSE = "https://creativecommons.org/licenses/by/4.0/"


@dataclass(frozen=True, slots=True)
class Source:
    author: str
    url: str
    path: str
    size: int
    md5: str
    digest: str

    def verify(self) -> Path:
        target = ROOT / self.path
        if target.resolve() != target.absolute() or target.stat().st_size != self.size:
            raise ValueError(f"incorrect source file {target}")
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != self.digest:
                raise ValueError(f"incorrect source digest {target}")
        return target


RY = Source(
    "Rypar et al. (2025), An In-House MS/MS Spectral Library of Flavonoids and Prenylated Flavonoids",
    "https://zenodo.org/records/16762591/files/in-house_MSMS_library.mgf?download=1",
    "flavonoids.mgf",
    18770115,
    "cfd02785d4c7400fdd06f59fb4580112",
    "df568e417c6a2254230b455a39f1eaa1055cc458f478f50602a877eb04179209",
)
LI = Source(
    "Li et al. (2023), Creation of Plant Metabolite Spectral Library for Untargeted and Targeted Metabolomics",
    "https://zenodo.org/records/6916522/files/Creation%20of%20a%20Plant%20Metabolite%20Spectral%20"
    "Library%20for%20Untargeted%20and%20targeted%20Metabolomics.db?download=1",
    "crop.db",
    5898240,
    "993ad3bf4fa6f24b4547b999893f57b2",
    "2f32b743d522c7b19e9bdf0855fd4c996b9acc7ccb0ed9a5d2087bd8e72499cc",
)


@dataclass(slots=True, eq=False)
class Scan:
    source: str
    accession: str
    smiles: str
    key: str
    inchi: str
    formula: str
    pmz: float
    mode: str
    adduct: str
    instrument: str
    energy: str
    mz: np.ndarray
    power: np.ndarray
    qualified: bool


def rypar_scan(meta: dict[str, str], peaks: list[str]) -> Scan:
    """The source reports CHARGE=0- even for positive spectra. Use its two ion labels."""
    if (
        meta["LICENSE"] != "CC BY"
        or not meta["FEATURE_ID"].startswith("MSBNK-BOKU_iBAM-")
        or not meta["AUTHORS"].endswith(", BOKU University")
        or not meta["COMMENT"].startswith(
            ("CONFIDENCE standard compound;", "CONFIDENCE Isolated and confirmed by NMR")
        )
        or meta["MSLEVEL"] != "2"
        or meta["MS_MS_TYPE"] != "MS2"
        or meta["MS_IONIZATION"] != "ESI"
        or meta["INSTRUMENT"].split(" (")[0] not in ("Q-Exactive HF", "Orbitrap IQ-X")
        or meta["FRAGMENTATION_METHOD"] not in ("HCD", "CID")
        or meta["ADDUCT"] != meta["FOCUS_ION_TYPE"]
        or len(peaks) != int(meta["PKNUM"])
    ):
        raise ValueError("unknown Rypar acquisition")
    pairs = np.array([p.split() for p in peaks], dtype=np.float64)
    if pairs.shape != (len(peaks), 2):
        raise ValueError("invalid peak vectors")
    return Scan(
        "Rypar",
        meta["FEATURE_ID"],
        meta["SMILES"],
        meta["INCHIKEY"][:14],
        meta["INCHI"],
        meta["FORMULA"],
        float(meta["PEPMASS"]),
        meta["IONMODE"],
        meta["ADDUCT"],
        meta["INSTRUMENT"],
        meta["COLLISION_ENERGY"],
        pairs[:, 0],
        pairs[:, 1],
        True,
    )


def mgf(lines) -> Iterator[Scan]:
    meta = None
    peaks = []
    for line in lines:
        row = line.strip()
        if not row:
            continue
        if meta is None:
            if row != "BEGIN IONS":
                raise ValueError("expected ion header")
            meta, peaks = {}, []
        elif row == "END IONS":
            yield rypar_scan(meta, peaks)
            meta = None
        else:
            key, sep, val = row.partition(": ")
            if sep:
                if key in meta or peaks:
                    raise ValueError("ambiguous ion metadata")
                meta[key] = val
            else:
                peaks.append(row)
    if meta is not None:
        raise ValueError("incomplete ion record")


def crop(path: Path) -> Iterator[Scan]:
    """Read only original local raw-file acquisitions in the authors' static SQLite export."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        if db.execute("SELECT EXISTS(SELECT 1 FROM SpectrumTable WHERE length(mzCloudURL)>0)").fetchone()[0]:
            raise ValueError("external library pointer")
        if db.execute("SELECT EXISTS(SELECT 1 FROM CompoundTable WHERE mzCloudId<>0)").fetchone()[0]:
            raise ValueError("external compound pointer")
        for r in db.execute(
            """SELECT s.SpectrumId, c.SmilesDescription, c.InChiKey, c.Formula,
                      s.PrecursorMass, s.Polarity, s.InstrumentName, s.CollisionEnergy,
                      s.blobMass, s.blobIntensity, s.ScanFilter, s.MassAnalyzer, s.IonizationMode,
                      s.FragmentationMode, length(s.RawFileURL)>0
               FROM SpectrumTable s LEFT JOIN CompoundTable c USING(CompoundId)
               ORDER BY s.SpectrumId"""
        ):
            idx, smi, ik, formula, pmz, mode, model, ce, mz, power, scan, analyzer, ion, kind, raw = r
            measurement = bool(
                raw
                and "ms2" in scan.lower()
                and analyzer == "FTMS"
                and ion == "ESI"
                and kind == "HCD"
                and model.startswith("Q Exactive")
                and mode in ("+", "-")
            )
            # The release leaves PrecursorIonType blank. Require independent
            # proton-only mass agreement before interpreting these assignments.
            adduct = {"+": "[M+H]+", "-": "[M-H]-"}.get(mode, "")
            yield Scan(
                "Li",
                str(idx),
                smi or "",
                (ik or "")[:14],
                "",
                formula or "",
                float(pmz or 0),
                mode,
                adduct,
                model,
                ce,
                np.frombuffer(mz, "<f8"),
                np.frombuffer(power, "<f8"),
                measurement,
            )


def scans() -> list[Scan]:
    with RY.verify().open(encoding="latin1") as stream:
        entries = list(mgf(stream))
    if len(entries) != 7787:
        raise ValueError("wrong Rypar population")
    entries.extend(crop(LI.verify()))
    if len(entries) != 9684 or len({(s.source, s.accession) for s in entries}) != len(entries):
        raise ValueError("wrong physical population")
    return entries
