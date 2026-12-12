"""Early upper bound on independent oxygen-rich standards, public chemistry only."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import polars as pl

from casmi import chem, usage
from scripts.discovery import panel_allowlist

SOURCE = Path("data/tmp/discovery_standard_formulas_20261212/UU_QE.mgf")
PUBLIC = Path("data/library_open_v2/structures.parquet")
PIN = "c8494b950b7b94a34ec740183d2735aa7c49d59144c677da015e3d02aad9c019"
META = {
    "MSLEVEL": "2",
    "INSTRUMENT_TYPE": "Orbitrap",
    "FRAGMENTATION_METHOD": "HCD",
    "ION_SOURCE": "LC-ESI",
    "AFFILIATION": "Utrecht University",
    "PI": "Prof. dr. Celia R. Berkers (Utrecht University)",
    "DATACOLLECTOR": "dr. Larissa Della Vedova",
}


def rows(lines):
    meta = None
    count = 0
    for line in lines:
        row = line.strip()
        if not row:
            continue
        if meta is None:
            if row != "BEGIN IONS":
                raise ValueError("expected ion block")
            meta, count = {}, 0
        elif row == "END IONS":
            if not META.items() <= meta.items() or count != int(meta["Num peaks"]):
                raise ValueError("changed source or count")
            yield meta
            meta = None
        elif "=" in row:
            key, value = row.split("=", 1)
            if key in meta or count:
                raise ValueError("ambiguous metadata")
            meta[key] = value
        else:
            if len(row.split()) != 2:
                raise ValueError("malformed peaks")
            count += 1
    if meta is not None:
        raise ValueError("truncated file")


def assess(row):
    # Retain the indicated charge magnitude on non-grammar labels for the audit only.
    expected = re.fullmatch(r"\[.*\]([+-])(\d*)", row["ADDUCT"])
    if expected is None:
        raise ValueError("unrecognised charge")
    sign, magnitude = expected[1], expected[2] or "1"
    if row["CHARGE"] != magnitude + sign or row["IONMODE"] != ("Positive" if sign == "+" else "Negative"):
        return "charge_conflict"
    ion = chem.parse_adduct(row["ADDUCT"])
    if ion is None or ion.n_mol != 1 or abs(ion.charge) != 1:
        return "unsupported"
    if not row.get("SMILES") or not re.fullmatch("[A-Z]{14}-[A-Z]{10}-[A-Z]", row.get("INCHIKEY", "")):
        return "missing_identity"
    if not re.fullmatch(r"([A-Z][a-z]?\d*)+", row["FORMULA"]):
        return "non_neutral"
    mass = chem.formula_mass(chem.parse_formula(row["FORMULA"]))
    pmz = float(row["PEPMASS"])
    if not abs(float(row["EXACTMASS"]) - mass) < 20e-6 * mass:
        return "neutral_mass"
    if not abs(pmz - ion.ion_mz(mass)) < 20e-6 * pmz:
        return "ion_mass"
    if int(row["Num peaks"]) == 0:
        return "empty"
    return "compatible"


def audit(records, known_keys, known_formulas):
    counts = Counter()
    all_ids, observations, hits, rejected, nd_groups = set(), set(), set(), set(), set()
    for row in records:
        accession = row["SPECTRUMID"]
        if accession in observations:
            raise ValueError("duplicate observation")
        observations.add(accession)
        key = row.get("INCHIKEY", "")[:14]
        if key:
            all_ids.add(key)
        status = assess(row)
        counts[status] += 1
        if status != "compatible":
            rejected.add(key)
            continue
        formula = chem.parse_formula(row["FORMULA"])
        if "N" not in formula and formula.get("O", 0) >= 4:
            nd_groups.add(key)
        hits.add((key, chem.hill(formula)))
    multiplicity = Counter(k for k, _ in hits)
    ambiguous = {k for k, n in multiplicity.items() if n > 1}
    rejected.update(ambiguous)
    independent = {k for k, formula in hits if k not in known_keys and formula not in known_formulas}
    novel = {k for k, _ in hits if k not in known_keys}
    return dict(
        metadata=counts,
        assignments=len(observations),
        all_keys=len(all_ids),
        compatible_keys=len(multiplicity),
        ambiguous_formula=len(ambiguous),
        no_n_ge4o_compatible=len(nd_groups),
        unknown_keys=len(novel),
        unknown_no_n_ge4o=len(novel & nd_groups),
        unknown_formula_and_key=len(independent),
        unknown_formula_and_key_no_n_ge4o=len(independent & nd_groups),
        unknown_formula_and_key_all_siblings=len(independent - rejected),
    )


def main():
    with usage.Scope() as scope:
        for path, sha in ((PUBLIC, panel_allowlist.STRUCTURES_SHA), (SOURCE, PIN)):
            with path.open("rb") as inp:
                if hashlib.file_digest(inp, "sha256").hexdigest() != sha:
                    raise ValueError("source changed")
        table = pl.read_parquet(PUBLIC, columns=["key", "train_ik14s", "formula"])
        keys = set(table["key"])
        keys.update(table["train_ik14s"].explode(empty_as_null=False).drop_nulls())
        formulas = set(table["formula"].str.replace(r"[+-]\d*$", "").unique())
        with SOURCE.open() as inp:
            result = audit(rows(inp), keys, formulas)
        print(json.dumps(result), usage.process())
    print(scope.report())


if __name__ == "__main__":
    main()
