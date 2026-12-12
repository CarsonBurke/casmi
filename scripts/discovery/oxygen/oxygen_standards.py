"""Audit the direct LIPID MAPS experimental export against all public chemistry.

Names, structures and measured peaks are never exported. This diagnostic
cannot certify precursor provenance, protected names or acquisition contact.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem, usage
from scripts.discovery import botanical_release as reference
from scripts.discovery import botanical_sources as source
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_oxygen_standards_20261212")
LIPIDS = ROOT / "standards_spectra.mgf"
LMSD = Path("data/raw/lipidmaps/lipidmaps_ids_cc0-2026-11-24.tsv")
PINS = {
    LIPIDS: "9fd7bf64d9a75c8280cc06f079b3c26b3ac9990291f6a020dbf757e4c8994cb5",
    LMSD: "5d3e2fc5e897380bc632d3673021dbe6829ca9e0b9b07cd45425e96ddb5242b4",
    **reference.INPUTS,
}
AUTHORS = {
    "Thermo Scientific Orbitrap Exploris 240": "Fedorova Lab (LMAI) - Gabriele Lombardi Bendoula",
    "Thermo QExactive HF": "N.Kampschulte, M.A.Chromik, R.Kirchhoff, A.Löwen, K.Mosel, "
    "K.Plitzko, L.Scholz, L.Wende, M.Wiebel, N.H.Schebb",
    "Thermo Fisher Orbitrap ID-X Tribrid": "Jean-Marie Galano.Ángel Sánchez Illana.Thierry Durand",
    "Thermo Scientific Q Exactive Focus Orbitrap LC-MS/MS System": (
        "Jean-Marie Galano.Ángel Sánchez Illana.Thierry Durand"
    ),
    "Q Exactive Plus": "Laboratory of Metabolism of Bioactive Lipids",
}


def projection(meta, pairs, register):
    """Only trust the explicit LMSD identifier if the archived literal SMILES agrees."""
    key = re.search(r"\((LM\w+)\)$", meta["NAME"])
    require(key is not None, "missing identifier")
    smiles = meta["SMILES"]
    literal = register.get(key[1])
    if literal is None:
        require(not smiles, "missing structure in CC0 snapshot")
        raw = ""
    else:
        raw, drawing = literal
        require(smiles and smiles == drawing and raw, "different drawing from registry")
    instrument = meta["SOURCE_INSTRUMENT"]
    mode = {"Negative": "-", "Positive": "+"}.get(meta["IONMODE"], "")
    qualified = bool(
        instrument in AUTHORS
        and meta["PI"] == AUTHORS[instrument]
        and meta["ION_SOURCE"] in {"ESI", "HESI"}
        and mode
        and meta["CHARGE"] == ("-1" if mode == "-" else "1")
        and meta["COLLISION_ENERGY"]
        and meta["PEPMASS"]
        and meta["INCHI"].startswith("InChI=1S/")
    )
    data = np.array(pairs, np.float64) if pairs else np.empty((0, 2), np.float64)
    require(data.shape == (int(meta["Num peaks"]), 2), "inconsistent peaks")
    return source.Scan(
        "LIPID MAPS",
        meta["SPECTRUMID"],
        smiles,
        raw[:14],
        meta["INCHI"],
        meta["FORMULA"],
        float(meta["PEPMASS"] or "nan"),
        mode,
        meta["ADDUCT"],
        instrument,
        meta["COLLISION_ENERGY"],
        data[:, 0],
        data[:, 1],
        qualified,
    )


def scans(lines, register):
    meta, pairs = None, []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if meta is None:
            require(s == "BEGIN IONS", "expected header")
            meta, pairs = {}, []
        elif s == "END IONS":
            yield projection(meta, pairs, register)
            meta = None
        elif "=" in s:
            key, value = s.split("=", 1)
            require(key not in meta and not pairs, "ambiguous field")
            meta[key] = value
        else:
            pairs.append(s.split())
    require(meta is None, "truncated acquisition")


def census(rows):
    names = pl.Series("smiles", sorted({s.smiles for s in rows if s.smiles}))
    identities, canonical = reference.keys(names)
    mapping = {s: k.decode() for s, k in zip(names, canonical, strict=True) if k}
    require(len(mapping) == len(names), "unresolved structure")
    failures = [reference.measure(s) or reference.support(s, identities[s.smiles]) for s in rows]
    supported = np.array([not e for e in failures])
    aliases = defaultdict(set)
    bad = set()
    same_mass = Counter()
    for s, reason in zip(rows, failures, strict=True):
        if not s.smiles:
            continue
        aliases[s.smiles].update((s.key, identities[s.smiles][0], mapping[s.smiles]))
        if reason:
            bad.add(s.smiles)
        else:
            expected = chem.parse_adduct(s.adduct).ion_mz(identities[s.smiles][2])
            if abs(expected - s.pmz) <= 0.00005:
                same_mass[s.instrument] += 1
    cert, scaffold, bits = reference.codes(names)
    require((cert > 0).all() and not scaffold.null_count() and bits.any(1).all(), "incomplete chemistry")
    flags, group, work = reference.membership(names, [aliases[s] for s in names], cert, scaffold, bits)
    flags["siblings"] = flags["family_clean"] & ~reference.groups.touches(
        group, np.array([x in bad for x in names])
    )
    masks = {"measured_compatible": np.ones(len(names), bool), **flags}
    return dict(
        observations=len(rows),
        absent_identity=sum(not s.smiles for s in rows),
        zero_peaks=sum(not len(s.mz) for s in rows),
        reasons=Counter(v or "compatible" for v in failures),
        candidate_instruments=Counter(s.instrument for s in rows if s.qualified),
        passing_instruments=Counter(s.instrument for s, e in zip(rows, failures, strict=True) if not e),
        within_half_last_mass_digit=same_mass,
        populations={
            key: reference.census(rows, mapping, dict(zip(names, mask, strict=True)), supported)
            for key, mask in masks.items()
        },
        comparison=work,
    )


def registry(table):
    """Several retired synonyms can point to one identical current LMSD drawing."""
    distinct = table.select("lm_id", "inchi_key", "smiles").unique()
    archive = {k: (v, s) for k, v, s in distinct.iter_rows()}
    require(len(distinct) == len(archive), "ambiguous LMSD id")
    return archive


def main():
    with usage.Scope() as scope:
        for f, pin in PINS.items():
            require(f.resolve() == f.absolute() and sha(f) == pin, "unknown source")
        table = pl.read_csv(LMSD, separator="\t", columns=["lm_id", "inchi_key", "smiles"], quote_char=None)
        archive = registry(table)
        with LIPIDS.open() as f:
            rows = list(scans(f, archive))
        require(len(rows) == len({s.accession for s in rows}) == 1991, "incomplete spectrum inventory")
        report = dict(
            producer="LIPID MAPS Standards Spectra DB",
            download="https://lipidmaps.org/index.php/download/files/standards_spectra.mgf",
            license=source.LICENSE,
            authors=AUTHORS,
            inputs={str(k): v for k, v in PINS.items()},
            issuer=sha(__file__),
            dependency=sha(reference.__file__),
            role="inventory_only",
            **reference.DENY,
            **census(rows),
            usage=usage.process(),
        )
        with (ROOT / "summary.json").open("x") as out:
            json.dump(report, out, allow_nan=False, indent=2)
            out.write("\n")
        print(
            report["reasons"], report["populations"], report["within_half_last_mass_digit"], report["usage"]
        )
    print(scope.report())


if __name__ == "__main__":
    main()
