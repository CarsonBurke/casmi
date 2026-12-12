"""Count additional plant standards behind a strict, public-only chemistry screen.

Written rows are candidates for a separate custodian audit. Nothing here
authorizes an entry for training, evaluation, release or retrieval.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.cache import CACHE, ValueStore, cached_values
from casmi.data import corpus
from casmi.generate import pipeline
from scripts.discovery import (
    botanical_sources as sources,
)
from scripts.discovery import (
    external_prior as public,
)
from scripts.discovery import (
    external_prior_family as family,
)
from scripts.discovery import (
    external_prior_scaffolds,
    external_prior_skeleton,
)
from scripts.discovery import (
    panel_capacity_cohort as cohort,
)
from scripts.discovery import (
    prospective_families as groups,
)
from scripts.discovery.prospective_frame import require, sha

INPUTS = {
    public.panel_spectra.STRUCTURES: public.panel_allowlist.STRUCTURES_SHA,
    public.c.SCAFFOLDS: public.c.PINS[public.c.SCAFFOLDS],
}
DENY = dict(allow_training=False, allow_evaluation=False, allow_promotion=False)
ROOT = sources.ROOT / "admission"


def measure(s: sources.Scan) -> str:
    """Distinguish missing evidence from genuine absent signal. Never impute failed peaks."""
    if not s.qualified:
        return "unassigned"
    if not s.smiles or not re.fullmatch("[A-Z]{14}", s.key):
        return "no_identity"
    if len(s.power) == 0 or s.mz.shape != s.power.shape:
        return "empty"
    if not (np.isfinite(s.power).all() and np.isfinite(s.mz).all() and np.isfinite(s.pmz) and s.pmz > 0):
        return "nonfinite"
    if (s.power < 0).any() or ((s.mz <= 0) & (s.power > 0)).any():
        return "malformed_peak"
    x = s.mz[s.power > 0]
    if not len(x) or (np.diff(x) <= 0).any():
        return "empty_or_unordered"
    if not corpus.precise_mz(np.array([0, len(x)]), x)[0]:
        return "low_res"
    return ""


def support(s: sources.Scan, identity: tuple[str, str, float]) -> str:
    """Only physical single-charge, single-parent assignments at the panel's precision."""
    ik, formula, mass = identity
    if not ik or not formula or not mass or ik != s.key or "." in s.smiles:
        return "unverified_key"
    if "+" in formula or "-" in formula:
        return "charged"
    try:
        if chem.parse_formula(formula) != chem.parse_formula(s.formula):
            return "formula"
    except ValueError:
        return "formula"
    ion = chem.parse_adduct(s.adduct)
    if ion is None or ion.n_mol != 1 or abs(ion.charge) != 1 or s.mode != ("+" if ion.charge > 0 else "-"):
        return "unsupported"
    expected = ion.ion_mz(mass)
    if abs(s.pmz - expected) > 20e-6 * expected:
        return "mass"
    return ""


def keys(names):
    known = cached_values(
        pipeline.IDENTITY_CACHE,
        names.to_list(),
        pipeline._identities,
        {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64},
        1,
    )
    identities = {
        row["smiles"]: (row["ik14"], row["formula"], row["mono"]) for row in known.iter_rows(named=True)
    }
    require(len(identities) == len(names), "undocumented drawing")
    canonical = chem.metric_keys(names, workers=1)
    return identities, canonical


def codes(names):
    """Extend only missing structures in the same caches as the exposed reference arm."""
    cert, absent = external_prior_skeleton.certificates(names)
    if len(absent):
        cert[absent] = chem.Skeletons().values(names.gather(absent), workers=1, chunk=256)
    source = ValueStore(
        CACHE / "murcko_stereo_free_v1", {"parsed_scaffold": pl.String, "parsed_hill": pl.String}
    )
    first = source.get(names).select("smiles", scaffold="parsed_scaffold")
    missing = names.to_frame().join(first, on="smiles", how="anti")
    second = cached_values(
        CACHE / "murcko_scaffolds_stereo_free",
        missing["smiles"].to_list(),
        external_prior_scaffolds.murcko,
        {"scaffold": pl.String},
        1,
    )
    core = names.to_frame().join(
        pl.concat([first, second]), on="smiles", how="left", maintain_order="left", validate="1:1"
    )["scaffold"]
    cache = chem.morgan_cache()
    rows = cache.rows(names, workers=1)
    idx, _, off = cache.arrays()
    return cert, core, chem.pack_morgan(idx, off, rows)


def linked(aliases):
    """Retain every spelling and transitive path through them before vetoing components."""
    index = defaultdict(list)
    for i, options in enumerate(aliases):
        for key in options:
            if key:
                index[key].append(i)
    same = [(ids[0], j) for ids in index.values() for j in ids[1:]]
    return np.array(same, dtype=np.int64).reshape(-1, 2).T


def membership(names, aliases, cert, core, bits):
    """Whole-library exclusions. Only live external rows need Morgan cross-comparisons."""
    table = public.owners()
    existing = table["smiles"]
    primary = chem._held_keys(existing)
    old_core = public.scaffolds(existing)
    old_cert, absent = external_prior_skeleton.certificates(existing)
    require(
        (primary != b"").all() and not old_core.null_count() and (old_cert > 0).all() and not len(absent),
        "unresolved public chemistry",
    )
    all_keys = (
        pl.concat(
            [
                table["key"],
                table["train_ik14s"].explode(empty_as_null=False),
                pl.Series(primary, dtype=pl.Binary).cast(pl.String),
            ]
        )
        .drop_nulls()
        .unique()
    )
    owned = set(all_keys)
    direct = np.array([not owned.isdisjoint(values) for values in aliases])
    heavy = direct | np.isin(cert, old_cert)
    scaffold = core.to_numpy()
    previous = old_core.unique()
    core_match = core.is_in(previous.implode()).to_numpy() & (scaffold != "")
    static = heavy | core_match
    components = groups.closure(
        len(names),
        [
            linked(aliases),
            groups.links(np.arange(len(names)), cert),
            groups.links(np.flatnonzero(scaffold != ""), scaffold[scaffold != ""]),
        ],
    )
    blocked = groups.touches(components, static)
    current = np.flatnonzero(~blocked)
    work = {}
    if len(current):
        closed, within = cohort.connected(components[current], cert[current], bits[current])
        old = cohort._bits(existing)
        require(old.any(1).all(), "missing public fingerprints")
        match, between = family.hits(bits[current], np.concatenate((old, bits[blocked])))
        blocked[current] = groups.touches(closed, match)
        components[current] = closed + len(names)
        work = dict(within=within, between=between)
    return (
        dict(no_alias=~direct, no_skeleton=~heavy, no_scaffold=~static, family_clean=~blocked),
        components,
        work,
    )


def census(scans, mapping, mask, eligible):
    """Distinct canonical identities with at least one measurement at each nested stage."""
    observed = {
        mapping[s.smiles]: s
        for i, s in enumerate(scans)
        if eligible[i] and s.smiles in mapping and mask[s.smiles]
    }
    formulas = [chem.parse_formula(s.formula) for s in observed.values()]
    return dict(
        owners=len(observed),
        scans=sum(bool(eligible[i] and mask.get(s.smiles, False)) for i, s in enumerate(scans)),
        formulas=len({s.formula for s in observed.values()}),
        no_n_ge4o=sum("N" not in formula and formula.get("O", 0) >= 4 for formula in formulas),
    )


def pending(rows, name, mapping, stage):
    """Private to the admission check. Preserve all scans of each surviving owner in original order."""
    if not rows:
        return None
    owner = {}
    structures, measurements = [], []
    for s in rows:
        if s.smiles not in owner:
            owner[s.smiles] = len(owner)
            structures.append(
                dict(
                    mol_id=owner[s.smiles],
                    smiles=s.smiles,
                    key=s.key,
                    inchi=s.inchi,
                    formula=s.formula,
                    train_ik14s=[s.key],
                    metric_key=mapping[s.smiles],
                )
            )
        take = s.power > 0
        measurements.append(
            dict(
                mol_id=owner[s.smiles],
                pmz=s.pmz,
                adduct=s.adduct,
                polarity="positive" if s.mode == "+" else "negative",
                mz=s.mz[take].tolist(),
                intensity=s.power[take].tolist(),
                accession=s.accession,
                energy=s.energy,
                instrument=s.instrument,
                mode_evidence="proton_hypothesis" if s.source == "Li" else "declared",
            )
        )
    folder = stage / name
    folder.mkdir()
    receipt = {"role": "pending_contact", **DENY, "source": name}
    for file, data in (("structures", structures), ("spectra", measurements)):
        data = pl.DataFrame(data).with_columns(pl.col("mol_id").cast(pl.UInt32))
        if file == "spectra":
            data = data.with_row_index("scan_id")
        path = folder / (file + ".parquet")
        data.write_parquet(path)
        receipt[file] = dict(count=len(data), sha256=sha(path))
    return receipt


def build(stage):
    for path, pin in INPUTS.items():
        require(sha(path) == pin, "different public reference")
    scans = sources.scans()
    names = pl.Series("smiles", sorted({s.smiles for s in scans if s.smiles}))
    identities, canonical = keys(names)
    mapping = {s: k.decode() for s, k in zip(names, canonical, strict=True) if k}
    alias = defaultdict(set)
    labels = defaultdict(set)
    for s in scans:
        if s.smiles:
            labels[s.smiles].add(s.key)
            alias[s.smiles].update((s.key, identities[s.smiles][0], mapping.get(s.smiles)))
    issue = [measure(s) or support(s, identities[s.smiles]) for s in scans]
    supported = np.array([not v for v in issue])
    invalid = {s.smiles for s, e in zip(scans, issue, strict=True) if e}
    require(len(mapping) == len(names), "unresolved structure alias")
    cert, core, bits = codes(names)
    require((cert > 0).all() and not core.null_count() and bits.any(1).all(), "unresolved chemical component")
    flags, group, work = membership(names, [alias[s] for s in names], cert, core, bits)
    # A malformed or ambiguous sibling cannot be pruned away to rescue its identity.
    conflicts = np.array([s in invalid or len(labels[s]) != 1 for s in names])
    available = flags["family_clean"] & ~groups.touches(group, conflicts)
    names_to_keep = dict(zip(names, available, strict=True))
    flags = dict(identified=np.ones(len(names), bool), **flags, all_siblings=available)
    report = {"morgan": work, "populations": {}, "contacts": {}}
    for source in ("Rypar", "Li", "combined"):
        selected = np.array([source == "combined" or s.source == source for s in scans])
        row = dict(
            scans=int(selected.sum()),
            reasons=Counter(v or "ok" for v, x in zip(issue, selected, strict=True) if x),
        )
        for k, f in flags.items():
            row[k] = census(scans, mapping, dict(zip(names, f, strict=True)), selected & supported)
        if source != "combined":
            retained = [
                s for s, x in zip(scans, selected, strict=True) if x and names_to_keep.get(s.smiles, False)
            ]
            report["contacts"][source] = pending(retained, source, mapping, stage)
        report["populations"][source] = row
    return report


def main():
    require(not ROOT.exists(), "already counted")
    with usage.Scope() as scope, TemporaryDirectory(dir=sources.ROOT) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        receipt = dict(
            sources=[asdict(sources.RY), asdict(sources.LI)],
            license=sources.LICENSE,
            **DENY,
            code={
                m.__name__: sha(m.__file__)
                for m in (
                    sources,
                    public,
                    family,
                    cohort,
                    external_prior_skeleton,
                    external_prior_scaffolds,
                    groups,
                    chem,
                    pipeline,
                    corpus,
                )
            },
            issuer=sha(__file__),
            inputs={str(path): v for path, v in INPUTS.items()},
            **build(stage),
            process=usage.process(),
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
        print(sha(ROOT / "receipt.json"), receipt["populations"], receipt["process"])
    print(scope.report())


if __name__ == "__main__":
    main()
