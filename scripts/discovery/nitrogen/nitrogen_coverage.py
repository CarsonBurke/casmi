"""Aggregate chemistry opportunity across the certified open input inventories."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem, usage
from scripts.discovery import external_prior as base
from scripts.discovery import external_prior_family as family
from scripts.discovery import fit_projection
from scripts.discovery.prospective_frame import require, sha

OUT = base.ROOT / "nitrogen.json"
RAW = Path("data/tmp/iso_rag_20261124")
UPDATE = Path("data/raw/massbank_2026/massbank_2026_11_netnew_ms2_hr.parquet")
PINS = {
    RAW
    / "source-spectra-fast/manifest.json": "e7ba3ea87bb3c7d217b99d25358c11b15bb6d6733834301b5157e20452b56cad",
    RAW
    / "source-spectra-hmdb/manifest.json": "3cdf0f1f8ff66a341c28dce7ec41ca70c1c96960ab8ff655049190a405952cca",
    UPDATE: "f1eea35ad52ac2574effa0848014872e5d969e89ea94cb3b5c83bcc65414e5ff",
}
SOURCES = ("enveda180", "gnps_nist14_matches", "lipidmaps_standards", "hmdb_experimental")
BRACKET = re.compile(r"\[(?:\d+)?([A-Z][a-z]?|[a-z]{1,2})[^\]]*\]")


def count_no(s):
    # Only count N and O. Treat bracketed aromatic nH as one atom, and
    # preserve distinctions between N, Na and Ni or O, Os. Cl and Br
    # cannot contribute n or o outside brackets in a valid literal.
    def atom(m):
        x = m[1].upper()
        return x if x in ("N", "O") else "X"

    x = BRACKET.sub(atom, s).upper()
    require("[" not in x and "]" not in x and "*" not in x, "unsupported public structure spelling")
    return x.count("N"), x.count("O")


def no_formula(text):
    f = chem.parse_formula(text)
    return f.get("N", 0), f.get("O", 0)


def metrics(labels, no_n, rich, rows=None):
    if rows is None:
        rows = np.ones(len(labels), bool)
    ids = labels[rows]
    owner = np.unique(ids)
    return dict(
        owners=len(owner),
        scans=len(ids),
        no_n=int(no_n[owner].sum()),
        no_n_ge4o=int(rich[owner].sum()),
        no_n_scans=int(no_n[ids].sum()),
        no_n_ge4o_scans=int(rich[ids].sum()),
    )


def stages(table):
    unique, ix = np.unique(table["formula"].to_numpy(), return_inverse=True)
    n, o = np.array([no_formula(v) for v in unique]).T
    free = n[ix] == 0
    rich = free & (o[ix] >= 4)
    meta = pl.read_parquet(base.LIB / "meta.parquet", columns=["mol_id", "lib", "high_res"])
    peak = meta["mol_id"].to_numpy()
    fit = fit_projection.fit_rows()
    require(np.array_equal(peak[fit[:, 0]], fit[:, 1]), "misaligned FIT rows")

    def subset(folder):
        pairs = pl.read_parquet(folder / "scan_meta.parquet", columns=["scan_id", "mol_id"])
        rows = pairs["scan_id"].to_numpy()
        require(np.array_equal(peak[rows], pairs["mol_id"].to_numpy()), "changed clean source")
        return rows

    allrows = np.arange(len(peak))
    roles = dict(
        open=allrows,
        high_res=allrows[meta["high_res"].to_numpy()],
        v4=subset(base.V4),
        b4=subset(family.B4),
        fit=fit[:, 0],
    )
    census = {}
    for role, rows in roles.items():
        owner = peak[rows]
        census[role] = dict(
            total=metrics(owner, free, rich),
            prefix=metrics(owner, free, rich, owner < base.PREFIX),
            suffix=metrics(owner, free, rich, owner >= base.PREFIX),
            by_source={
                k[0]: metrics(part["mol_id"].to_numpy(), free, rich)
                for k, part in meta[rows].group_by("lib", maintain_order=True)
            },
        )
    require(
        census["fit"]["total"]["no_n"] == 326 and census["fit"]["total"]["no_n_ge4o"] == 175,
        "FIT inventory did not reproduce",
    )
    return census


def candidates():
    for p, pin in PINS.items():
        require(sha(p) == pin, "unknown source")
    for k in SOURCES:
        path = RAW / ("source-spectra-hmdb" if k == "hmdb_experimental" else "source-spectra-fast")
        manifest = json.loads((path / "manifest.json").read_text())
        source = path / (k + ".parquet")
        require(sha(source) == manifest["outputs"][source.name]["sha256"], "changed physical source")
        rows = (
            pl.scan_parquet(source)
            .filter(pl.col("admissible_ms2"))
            .select("ik14", "smiles", "copy_of_corpus")
            .collect()
        )
        yield k, rows
    # Select only the approved public high-resolution source projection.
    # Do not open any downstream split or other private annotations.
    rows = (
        pl.scan_parquet(UPDATE)
        .filter(pl.col("admissible"), pl.col("high_res"))
        .select(ik14="raw_ik14", smiles="normalized_smiles", copy_of_corpus=pl.lit(None, dtype=pl.Boolean))
        .collect()
    )
    yield "massbank_2026", rows


def additional(table):
    spellings = table["smiles"]
    aliases = set(table["key"].to_list()) | set(
        table["train_ik14s"].explode(empty_as_null=False).drop_nulls().to_list()
    )
    aliases.update(v.decode() for v in chem._held_keys(spellings))
    available = []
    out = {}
    for source, rows in candidates():
        src = rows["smiles"]
        literals, inverse = np.unique(src.to_numpy(), return_inverse=True)
        key = chem._held_keys(pl.Series("smiles", literals))
        n, o = np.array([count_no(s) for s in literals]).T
        data = rows.with_columns(
            metric=pl.Series(key[inverse], dtype=pl.Binary).cast(pl.String),
            no_n=pl.Series(n[inverse] == 0),
            rich=pl.Series((n[inverse] == 0) & (o[inverse] >= 4)),
        )
        clean = data.filter(
            ~pl.col("copy_of_corpus").fill_null(False),
            pl.col("ik14").is_not_null(),
            ~pl.col("ik14").is_in(aliases),
        )
        accepted = clean.filter(pl.col("metric") != "", ~pl.col("metric").is_in(aliases))
        potential = accepted.filter("no_n")
        available.append(potential)
        out[source] = dict(
            admissible=len(data),
            unverified_copy=data["copy_of_corpus"].null_count(),
            raw_keys=data["ik14"].n_unique(),
            novel_standard=clean["ik14"].n_unique(),
            missing_metric=clean.filter(pl.col("metric") == "")["ik14"].n_unique(),
            novel_metric=accepted["metric"].n_unique(),
            no_n=potential["metric"].n_unique(),
            no_n_ge4o=potential.filter("rich")["metric"].n_unique(),
            no_n_scans=len(potential),
        )
    all_rows = pl.concat(available, how="vertical_relaxed")
    out["union"] = dict(
        no_n=all_rows["metric"].n_unique(), no_n_ge4o=all_rows.filter("rich")["metric"].n_unique()
    )
    return out


def run(scope):
    require(not OUT.exists(), "coverage already recorded")
    family.verify()
    table = base.owners()
    counts = stages(table)
    print({k: v["total"] for k, v in counts.items()}, flush=True)
    added = additional(table)
    doc = dict(
        census=counts,
        external=added,
        sources={str(k): v for k, v in PINS.items()},
        primary=family.sources(),
        fit=fit_projection.RECEIPT_SHA,
        producer=sha(__file__),
        allow_training=False,
        process=usage.process(),
        scope=scope.report(),
    )
    with OUT.open("x") as f:
        f.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print(sha(OUT), added, usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(scope.report())
