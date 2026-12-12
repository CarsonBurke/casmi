"""Count orientation disagreements without ever changing a measured carrier."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from casmi import chem, usage
from scripts.discovery import external_prior as physical
from scripts.discovery import external_prior_family as family
from scripts.discovery import fit_projection as fit
from scripts.discovery import nitrogen_coverage as chemistry
from scripts.discovery.prospective_frame import require, sha

OUTPUT = chemistry.base.ROOT.parent / "discovery_deployment_measurements_20261212/polarity.json"
META = physical.LIB / "meta.parquet"
ADDUCTS = physical.LIB / "adducts.txt"
B4 = family.B4 / "scan_meta.parquet"


def mismatch(mode, adduct):
    up = mode == "positive"
    down = mode == "negative"
    cation = adduct.str.ends_with("+")
    anion = adduct.str.ends_with("-")
    require(
        not mode.null_count() and not adduct.null_count() and (up | down).all() and (cation | anion).all(),
        "unresolved polarity",
    )
    return ((up & anion) | (down & cation)).to_numpy()


def support(neutral, reported, measured, adduct, options):
    """Physical agreement with recorded carrier or a reported-mode alternative."""
    direct = np.zeros(len(neutral), bool)
    other = np.zeros(len(neutral), bool)
    tolerance = np.maximum(0.002, 1e-5 * measured)
    for word in set(adduct) | set(options):
        species = chem.parse_adduct(word)
        if species is None:
            continue
        match = np.abs(species.ion_mz(neutral) - measured) <= tolerance
        direct |= match & (adduct == word)
        if word in options:
            other |= match & (species.mode == reported)
    return direct, other


def count(meta, rows, table, free, rich, active, conflicts, options):
    part = rows[conflicts[rows]]
    bad = meta[part]
    ids = bad["mol_id"].to_numpy()
    owners = meta["mol_id"].to_numpy()[rows]
    direct, other = support(
        table["mass"].to_numpy()[ids],
        bad["mode"].to_numpy(),
        bad["precursor_mz"].to_numpy(),
        bad["adduct"].to_numpy(),
        options,
    )
    return dict(
        total=chemistry.metrics(owners, free, rich),
        conflict=chemistry.metrics(ids, free, rich),
        owners_with_conflict_anywhere=int(active[np.unique(owners)].sum()),
        counts=dict(bad.group_by("lib").len().sort("lib").iter_rows()),
        high_resolution=int(bad["high_res"].sum()),
        unsupported=int((bad["adduct_id"] < 0).sum()),
        reported_positive=int((bad["mode"] == "positive").sum()),
        carrier_only=int((direct & ~other).sum()),
        reported_only=int((other & ~direct).sum()),
        both=int((direct & other).sum()),
        neither=int((~direct & ~other).sum()),
    )


def report(scope):
    require(not OUTPUT.exists(), "already audited")
    pins = {p: physical.PINS[p] for p in (physical.panel_spectra.STRUCTURES, META, ADDUCTS)}
    pins[B4] = family.EXTRA[B4]
    for path, pin in pins.items():
        require(path.resolve() == path.absolute() and sha(path) == pin, "wrong public metadata")
    options = set(ADDUCTS.read_text().splitlines())
    require(len(options) == 22, "wrong adduct axis")
    table = pl.read_parquet(physical.panel_spectra.STRUCTURES, columns=["mol_id", "formula", "mass"]).sort(
        "mol_id"
    )
    require(np.array_equal(table["mol_id"].to_numpy(), np.arange(physical.SIZE)), "wrong chemistry axis")
    words, inv = np.unique(table["formula"].to_numpy(), return_inverse=True)
    n, o = np.array([chemistry.no_formula(text) for text in words]).T
    free = n[inv] == 0
    rich = free & (o[inv] >= 4)
    meta = pl.read_parquet(
        META,
        columns=["mol_id", "lib", "mode", "adduct", "adduct_id", "precursor_mz", "high_res"],
    )
    require(len(meta) == physical.N, "wrong physical axis")
    conflicts = mismatch(meta["mode"], meta["adduct"])
    active = np.zeros(physical.SIZE, bool)
    owner = meta["mol_id"].to_numpy()
    active[owner[conflicts]] = True
    data = {}
    pairs = {
        "fit": fit.fit_rows(),
        "b4": pl.read_parquet(B4, columns=["scan_id", "mol_id"]).select("scan_id", "mol_id").to_numpy(),
        "physical": np.column_stack((np.arange(len(owner), dtype=np.uint32), owner)),
    }
    for name, pair in pairs.items():
        require(np.array_equal(owner[pair[:, 0]], pair[:, 1]), "misaligned " + name)
        data[name] = count(meta, pair[:, 0], table, free, rich, active, conflicts, options)
    require(
        data["physical"]["conflict"]["scans"] == 6086
        and data["physical"]["conflict"]["owners"] == 1886
        and data["fit"]["total"]["no_n"] == 326,
        "metadata count drift",
    )
    doc = dict(
        role="aggregate only",
        allow_training=False,
        allow_evaluation=False,
        allow_promotion=False,
        sources={str(p): v for p, v in pins.items()},
        fit=fit.PAIRS_SHA,
        implementation={x.__name__: sha(x.__file__) for x in (chem, fit, chemistry)},
        code=sha(__file__),
        counts=data,
        process=usage.process(),
        scope=scope.report(),
    )
    with OUTPUT.open("x") as out:
        out.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print(sha(OUTPUT), data, usage.process())


if __name__ == "__main__":
    with usage.Scope() as budget:
        report(budget)
    print(budget.report())
