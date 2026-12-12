"""Authenticate the production donor namespace before opening any spectral records."""

from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem, usage
from scripts.discovery import external_prior as clean
from scripts.discovery import external_prior_family as contradiction
from scripts.discovery import prospective_c1_cover as cover
from scripts.discovery import prospective_families as families
from scripts.discovery import raw_references_library as source
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_reference_portable_20261212")
MARK = "7ebaa3e973ac62241dffe2da38fa42eef7f1abce7fc06df40167aa02d24fa111"


def strict_mask():
    contradiction.verify()
    require(clean.PINS[clean.BLOCK] == MARK, "inference-only or transfer-only mask")
    denied = clean.blocked()
    # Only identifier strings are consulted in alias closure. Do not open any
    # held spectra, pilot identities, or selected transfer/query memberships.
    tab, corrected = cover.identities()
    st = clean.owners()
    require(tab["key"].equals(st["key"]), "changed standardization")
    cached = chem.MetricKeys().held(st["smiles"])
    lookup = st.select("mol_id", "smiles").join(
        cached, on="smiles", how="left", validate="m:1", maintain_order="left"
    )
    canon = lookup.select("mol_id", metric_key=pl.col("key").cast(pl.String))
    valid = canon["metric_key"].is_not_null().to_numpy() & (
        canon["metric_key"].str.len_bytes().fill_null(0).to_numpy() == 14
    )
    joined = pl.concat(
        [corrected.select("mol_id", "metric_key"), canon.filter(valid)], how="vertical_relaxed"
    )
    for values in (
        tab["key"],
        tab["train_ik14s"].explode(empty_as_null=False).drop_nulls(),
        joined["metric_key"],
    ):
        require(not values.null_count() and values.str.contains(r"^[A-Z]{14}$").all(), "malformed donor key")
    aliases = cover.aliases(tab, joined)
    direct = int(denied.sum())
    denied |= ~valid
    blocked = families.touches(aliases, denied)
    require(len(blocked) == clean.SIZE and blocked[denied].all(), "alias closure")
    corrected_only = corrected["metric_key"].fill_null("").to_numpy()
    m = canon["metric_key"].fill_null("").to_numpy()
    mismatches = int(((corrected_only != m[: len(corrected_only)]) & valid[: len(corrected_only)]).sum())
    require(mismatches == 0 and valid.all(), "unresolved canonical aliases")
    stats = dict(
        direct=direct,
        closed=int(blocked.sum()),
        missing=int((~valid).sum()),
        corrected_mismatch=mismatches,
        namespace=sha(blocked),
        raw_keys=sha(tab["key"].to_numpy().astype("S14")),
    )
    return blocked, canon["metric_key"].fill_null("").to_numpy().astype("S14"), stats


def roster():
    denied, canonical, stats = strict_mask()
    meta = pl.scan_parquet(clean.LIB / "meta.parquet").with_row_index("scan_id")
    vetted = pl.scan_parquet(clean.V4 / "scan_meta.parquet").drop("mass")
    records = meta.join(
        vetted, on=["scan_id", "mol_id", "lib", "domain", "adduct"], how="inner", validate="1:1"
    ).collect()
    require(
        len(records) == 1766222
        and records["scan_id"].n_unique() == len(records)
        and records["high_res"].all(),
        "V4/H2 source alignment",
    )
    clean_b4 = pl.read_parquet(
        contradiction.B4 / "scan_meta.parquet", columns=["scan_id", "mol_id", "lib", "domain", "adduct"]
    )
    records = records.join(clean_b4, on=clean_b4.columns, how="inner", validate="1:1")
    require(len(records) == len(clean_b4) == 1547387, "B4 contradictory measurement mask")
    permitted = (~denied[records["mol_id"].to_numpy()]) & (records["adduct_id"].to_numpy() >= 0)
    scans = records.filter(permitted).sort("precursor_mz", "scan_id")
    names = scans["lib"].unique().sort().to_list()
    require(
        not any(any(s in nm.lower() for s in ("nist", "proprietary")) for nm in names), "closed source name"
    )
    keys = canonical[scans["mol_id"].to_numpy()]
    require(np.all(keys != b"") and not np.isin(keys, canonical[denied]).any(), "denied metric alias")
    populations = scans.group_by("lib").len().sort("lib")
    stats.update(
        vetted=len(records),
        scans=len(scans),
        owners=scans["mol_id"].n_unique(),
        keys=len(np.unique(keys)),
        n_peaks=int(scans["n_peaks"].sum()),
        measurements=sha(scans["scan_id"].to_numpy()),
        sources=dict(populations.iter_rows()),
    )
    return scans, keys, stats


def binding():
    return dict(
        issuer=digest(__file__),
        embargo=MARK,
        physical=source.PHYSICAL,
        metadata={str(p): v for p, v in (clean.PINS | contradiction.EXTRA).items()},
        sources={
            mod.__name__: digest(mod.__file__)
            for mod in (source, clean, contradiction, cover, families, chem)
        },
        corrected=clean.c.PINS[clean.c.CORRECTED],
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        scans, keys, info = roster()
        print(info, usage.process(), flush=True)
    print(scope.report())
