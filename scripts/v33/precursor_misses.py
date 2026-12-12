"""External chemical and acquisition checks for unsupported signed development members.

No measurements from this judge may enter candidate generation. All source
lookups are limited to the acquisitions already assigned to the roster.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import ELECTRON, formula_mass, metric_keys, parse_adduct, parse_formula
from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.retrieval.precursor_hypotheses import ISO_C13_SHIFT, ISO_HAL_SHIFT
from casmi.usage import process
from scripts.v33.precursor_support import contains_any, db_union, issue_registered

PRIOR = "8dc35cc80b15cba10d4f5ad5b42e827ed3498cf03690ea538b70ae3c70c1c626"
LOSSES = ("H2O", "H4O2", "NH3", "CH4O", "CO", "CO2", "CH2O2", "C6H10O5", "H3PO4", "SO3", "C2H4O2")
SALTS = ("HCl", "HBr", "NaCl", "KCl", "H2SO4", "C2HF3O2")


def half_grid(mz: float) -> float:
    """Upper bound on rounding displacement if the last nonzero digit was the reporting grid."""
    for digits in range(3):
        if mz == round(mz, digits):
            return 0.5 * 10.0**-digits
    return 0.0


def compatibility(mz: float, adduct: str, atoms: dict, mass: float) -> set[str]:
    """Consistency flags under registered mass-only alternatives, allowing overlapping explanations."""
    carrier = parse_adduct(adduct)
    require(carrier is not None, "unknown carrier")
    expected = carrier.ion_mz(mass)
    tolerance = max(0.004, carrier.neutral_mass(mz) * 20e-6) * carrier.n_mol / abs(carrier.charge)
    delta = mz - expected
    possibilities = set()
    half = half_grid(mz)
    if abs(delta) <= tolerance:
        possibilities.add("nominal")
    if half and abs(delta) <= half:
        possibilities.add("decimal")
    if half and abs(delta) <= half + tolerance:
        possibilities.add("decimal_plus_noise")
    if any(abs(abs(delta) - d) <= tolerance for d in (1.0, 10.0, 100.0, 1000.0)):
        possibilities.add("power_of_ten")
    if any(
        abs(delta - k * ISO_C13_SHIFT / abs(carrier.charge)) <= tolerance
        for k in range(1, min(3, atoms.get("C", 0)) + 1)
    ) or (
        (atoms.get("Cl") or atoms.get("Br")) and abs(delta - ISO_HAL_SHIFT / abs(carrier.charge)) <= tolerance
    ):
        possibilities.add("isotope")
    menu = (
        ("[M+2H]2+", "[M+3H]3+", "[2M+H]+", "[2M+Na]+", "[M]+")
        if carrier.charge > 0
        else ("[M-2H]2-", "[M-3H]3-", "[2M-H]-", "[M]-")
    )
    for name in menu:
        alt = parse_adduct(name)
        if name == adduct or any(atoms.get(el, 0) * alt.n_mol + count < 0 for el, count in alt.delta):
            continue
        if abs(mass - alt.neutral_mass(mz)) <= max(0.004, alt.neutral_mass(mz) * 20e-6):
            possibilities.add("multimer" if alt.n_mol > 1 else "charge" if abs(alt.charge) > 1 else "radical")
    for label in LOSSES:
        loss = parse_formula(label)
        if (
            all(atoms.get(el, 0) >= n for el, n in loss.items())
            and abs(delta + formula_mass(loss) / abs(carrier.charge)) <= tolerance
        ):
            possibilities.add("loss_" + label)
    for label in SALTS:
        salt = parse_formula(label)
        shift = formula_mass(salt) / abs(carrier.charge)
        removed = all(atoms.get(el, 0) >= n for el, n in salt.items()) and abs(delta + shift) <= tolerance
        if removed or abs(delta - shift) <= tolerance:
            possibilities.add("salt_" + label)
    return possibilities


def unsupported(issued=None):
    """Reproduce preselection coverage before opening any provenance metadata."""
    from casmi.structure.digests import skeletons
    from scripts.v33.masked_policy import population, skeleton_candidates

    store, pairs, banned = issued if issued is not None else issue_registered()
    panel = population(Path("data"))
    require([p.uid for p in pairs] == panel["id"].to_list(), "changed roster")
    members = panel.filter(~pl.col("masked_c3"))
    near = skeleton_candidates(store.skel, skeletons(members["smiles"].to_list(), workers=grant()))
    near = near[~np.isin(near, banned)]
    exact = store.metric_keys(near, workers=grant())
    require((exact != b"").all(), "unresolved key")
    by_key = defaultdict(list)
    for row, key in zip(near.tolist(), exact.tolist(), strict=True):
        by_key[key].append(row)
    literals = sorted({s for p in pairs for w in p.old + p.ion for s in w.missing + w.refs})
    mk = dict(zip(literals, metric_keys(literals, workers=grant()).tolist(), strict=True))
    require(all(mk.values()), "unresolved literal")
    absent = []
    for p, owner in zip(pairs, panel.iter_rows(named=True), strict=True):
        if owner["masked_c3"]:
            continue
        key = owner["truth_key"].encode()
        rows = by_key[key]
        hits = [
            contains_any(db_union(arm), rows) or any(mk[s] == key for w in arm for s in w.missing + w.refs)
            for arm in (p.old, p.ion)
        ]
        require(hits[0] == hits[1], "support changed")
        if not hits[0]:
            source = int(owner["uid"].split(":")[1])
            centers = [
                (store.formula(g), float(store.group_mass[g]))
                for g in np.unique(store.group_of(np.array(rows, dtype=int)))
            ]
            absent.append(
                dict(
                    mol_id=source,
                    uid=owner["uid"],
                    pool=owner["pool"],
                    id=p.uid,
                    truth_key=owner["truth_key"],
                    centers=centers,
                    db_rows=rows,
                )
            )
    require(
        len(members) == 607 and len(absent) == 16 and sum(bool(r["centers"]) for r in absent) == 14,
        "changed misses",
    )
    return absent


def provenance(owners):
    """Fetch exact acquisition and formula fields by corpus and split row ordinals."""
    from scripts.v33.masked_replay import INPUTS, PINS

    def subset(path, column, values, fields, *, ordinal=False):
        return (
            pl.scan_parquet(path, row_index_name=column if ordinal else None)
            .filter(pl.col(column).is_in(values))
            .select(column, *fields)
            .collect(engine="streaming")
        )

    ids = [o["mol_id"] for o in owners]
    rows = subset("data/splits/queries.parquet", "mol_id", ids, ["spectra"])
    structs = subset(
        "data/corpus/structures.parquet", "mol_id", ids, ["formula", "charge", "smiles", "key", "mass"]
    )
    meta = subset(
        "data/corpus/spectra_store/meta.parquet",
        "idx",
        rows["spectra"].explode(empty_as_null=False).to_list(),
        ["spec_id", "mol_id", "high_res", "domain"],
        ordinal=True,
    )
    raw = subset(
        "data/raw/competition/train.parquet",
        "spec_id",
        meta["spec_id"].to_list(),
        [
            "precursor_mz",
            "adduct",
            "adduct_orig",
            "ionization_mode",
            "molecular_formula",
            "ingest_lib",
            "normalized_smiles",
        ],
        ordinal=True,
    )
    scans = meta.join(raw, on="spec_id", validate="1:1").sort("idx")
    require(len(scans) == len(meta) == sum(rows["spectra"].list.len()), "lost source scan")
    measurements = pl.read_parquet(
        checked(INPUTS / "test.parquet", PINS["test_sha256"]),
        columns=["molecule_id", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"],
    )
    for owner in owners:
        subset_owner = scans.filter(pl.col("mol_id") == owner["mol_id"])
        signed = measurements.filter(pl.col("molecule_id") == owner["id"])
        columns = ["precursor_mz", "adduct"]
        require(
            subset_owner.select(columns).sort(columns).equals(signed.select(columns).sort(columns)),
            "changed acquisitions",
        )
        struct = structs.row(by_predicate=pl.col("mol_id") == owner["mol_id"], named=True)
        require(owner["truth_key"] == struct["key"], "changed source identity")
        yield owner, struct, subset_owner.iter_rows(named=True), signed.iter_rows(named=True)


def source_atoms(value):
    if not value:
        return None
    try:
        return parse_formula(value)
    except ValueError:
        return None


def describe(owner, struct, metadata, scans, earlier):
    metadata, scans = list(metadata), list(scans)
    corpus_atoms = parse_formula(struct["formula"])
    corpus_mass = formula_mass(corpus_atoms)
    require(abs(corpus_mass - struct["charge"] * ELECTRON - struct["mass"]) < 1e-6, "changed mass definition")
    matches = set()
    error = []
    observed_parent = expected_parent = 0.0
    for sc in scans:
        mz, adduct = sc["precursor_mz"], sc["adduct"]
        carrier = parse_adduct(adduct)
        peaks = np.asarray(sc["ms2_mzs"])
        intensities = np.asarray(sc["ms2_normalized_intensities"])
        intensities = intensities / max(float(intensities.max()), 1e-15)
        tol = max(0.004, mz * 20e-6)
        observed_parent = max(observed_parent, intensities[np.abs(peaks - mz) <= tol].max(initial=0.0))
        for formula, mass in owner["centers"]:
            atoms = parse_formula(formula)
            target = carrier.ion_mz(mass)
            error.append(mz - target)
            expected_parent = max(
                expected_parent, intensities[np.abs(peaks - target) <= tol].max(initial=0.0)
            )
            matches.update(compatibility(mz, adduct, atoms, mass))
        if abs(mz - carrier.ion_mz(corpus_mass)) <= tol:
            matches.add("corpus_formula")
        if struct["charge"] and abs(mz - struct["mass"] / abs(struct["charge"])) <= tol:
            matches.add("fixed_charge")
    return dict(
        uid=owner["uid"],
        pool=owner["pool"],
        indexed=bool(error),
        delta_da=round(min(error, key=abs), 6) if error else None,
        compatible=sorted(matches),
        charge=struct["charge"],
        charged_forms=(
            dict(
                corpus=struct["formula"],
                database=[f for f, _ in owner["centers"]],
                acquires=[
                    (r["molecular_formula"], r["ionization_mode"], r["adduct"], r["precursor_mz"])
                    for r in metadata
                ],
            )
            if struct["charge"]
            else None
        ),
        same_formula=any(parse_formula(f) == corpus_atoms for f, _ in owner["centers"]),
        source_formula_changed=any(
            source_atoms(r["molecular_formula"]) not in (corpus_atoms, None) for r in metadata
        ),
        source_formula_unknown=any(not source_atoms(r["molecular_formula"]) for r in metadata),
        disconnected=any("." in r["normalized_smiles"] for r in metadata),
        carrier_changed=any(r["adduct_orig"] != r["adduct"] for r in metadata),
        carriers=sorted({r["adduct"] for r in metadata}),
        source=sorted({r["ingest_lib"] for r in metadata}),
        instrument=sorted({r["domain"] for r in metadata}),
        high_res=any(r["high_res"] for r in metadata),
        scans=len(scans),
        observed_parent=round(float(observed_parent), 4),
        expected_parent=round(float(expected_parent), 4),
        previous=earlier.get(owner["uid"]),
    )


def main():
    from scripts.discovery.precursor_rescue import OUT

    owners = unsupported()
    controls = json.loads(checked(OUT / "controls.json", PRIOR).read_bytes())
    prior = {r["uid"]: r["evidence"] for r in controls if not r["final_hit"]}
    indexed = {o["uid"] for o in owners if o["centers"]}
    evidence = [describe(*args, prior) for args in provenance(owners)]
    return {
        "overlap": len(indexed.intersection(prior)),
        "prior_only": len(set(prior).difference(indexed)),
        "mechanisms": dict(Counter(x for row in evidence if row["indexed"] for x in row["compatible"])),
        "cases": evidence,
        "allow_promotion": False,
        "usage": process(),
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False))
