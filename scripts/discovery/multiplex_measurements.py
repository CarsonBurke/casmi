"""Emit only acquisition-control coordinates for an isolated source transfer experiment."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from numba import njit

from casmi import chem, usage
from scripts.discovery import external_prior as base
from scripts.discovery import external_prior_attribution as attr
from scripts.discovery import external_prior_copy as guard
from scripts.discovery import external_prior_family as family
from scripts.discovery import multiplex_custody as custody
from scripts.discovery import prospective_families as graph
from scripts.discovery.prospective_frame import require, sha

ROOT = custody.ROOT / "events"
HARD = "cab12dfa3a7eb7553ca3bb01706f5f540308b4b97777b28e373e985270ef55d2"
ADDED = base.LIB.parent / "spectra.parquet"
CENSUS = Path("data/tmp/gnps_ext_20261120/census/records.parquet")
PINS = {
    ADDED: "58a1358fb50b1bbdd9a74253ffdc74f006dd7a7b15a31c67b8aa04b2e20ba51c",
    CENSUS: "1e488e5054fa6581a358ff68499628d85efd7be1554b341bb26e5c2b15c1e935",
    attr.INDEX: attr.INDEX_SHA,
}
LIB = "gnps-multiplex_ext"
SOURCE = "MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-"


def file(path, pin):
    require(path.resolve() == path.absolute() and sha(path) == pin, "wrong " + str(path))
    return path


def hard():
    family.verify()
    for path, pin in PINS.items():
        file(path, pin)
    root = custody.HARD
    doc = json.loads(file(root / "receipt.json", HARD).read_text())
    require(doc["scope"] == custody.schema(), "changed chemistry authority")
    group = np.load(file(root / "group.npy", doc["group"]), allow_pickle=False)
    veto = np.load(file(root / "veto.npy", doc["veto"]), allow_pickle=False)
    require(
        group.dtype == np.int32
        and veto.dtype == bool
        and group.shape == veto.shape == (base.SIZE - base.PREFIX,)
        and np.array_equal(group < 0, veto),
        "wrong owner axis",
    )
    return np.r_[np.full(base.PREFIX, -1, np.int32), group]


def propagate(groups, extra, collisions):
    n = len(groups)
    current = graph.closure(
        n,
        [
            graph.links(np.arange(n), groups),
            graph.links(collisions["mol_id"].to_numpy(), collisions["cluster_id"].to_numpy()),
        ],
    )
    lost = graph.touches(current, extra | (groups < 0))
    return np.where(lost, -1, current)


def provenance():
    deposit = (
        pl.scan_parquet(ADDED)
        .filter(pl.col("lib") == LIB)
        .select(
            pl.col("store_row").cast(pl.UInt32).alias("scan"), "accession", "mol_id", "contributor", "license"
        )
        .collect()
    )
    # Project only public, eligible ALL accession metadata.
    source = (
        pl.scan_parquet(CENSUS)
        .filter(pl.col("library").str.starts_with(SOURCE), pl.col("admissible"), pl.col("ingest_lib") == LIB)
        .select("accession", "isomers", "isobaric", "contributor", "license")
        .collect()
    )
    return (
        deposit.filter(pl.col("license") == "CC0-1.0")
        .join(source, on=["accession", "contributor", "license"], how="inner", validate="1:1")
        .select("scan", "mol_id", "isomers", "isobaric")
    )


@njit(cache=True)
def _exact(scans, representative, off, mz, power):
    answer = np.ones(len(scans), np.bool_)
    for i, scan in enumerate(scans):
        if scan == representative[i]:
            continue
        a, b = off[scan], off[scan + 1]
        c, d = off[representative[i]], off[representative[i] + 1]
        if b - a != d - c:
            answer[i] = False
            continue
        for k in range(b - a):
            if mz[a + k] != mz[c + k] or power[a + k] != power[c + k]:
                answer[i] = False
                break
    return answer


def events(frame, peaks):
    scan = frame["scan"].to_numpy()
    offset = peaks.peak_off
    first = offset[scan]
    last = offset[scan + 1] - 1
    require(
        (last >= first).all() and np.array_equal(last - first + 1, frame["n_peaks"].to_numpy()),
        "misaligned measurements",
    )
    # Compare native lists directly after grouping by four necessary keys.
    # A signature bucket containing any unequal lists contributes no targets.
    slot = frame.select("scan", "n_peaks").with_columns(
        m1=pl.Series(peaks.mz[first]),
        m2=pl.Series(peaks.mz[last]),
        y1=pl.Series(peaks.intensity[first]),
        y2=pl.Series(peaks.intensity[last]),
    )
    origin = slot.select(pl.col("scan").min().over("n_peaks", "m1", "m2", "y1", "y2"))["scan"].to_numpy()
    check = _exact(scan, origin, offset, peaks.mz, peaks.intensity)
    unequal = np.isin(origin, np.unique(origin[~check]))
    # Split even same-owner rows in a collision bucket for the copy screen.
    return frame.with_columns(event=pl.Series(np.where(unequal, scan, origin)), exact=pl.Series(~unequal))


def source_events(rows):
    summary = rows.group_by("event").agg(
        complete=pl.col("authorized").all(),
        exact=pl.col("exact").all(),
        n=pl.len(),
        identities=pl.col("metric").n_unique(),
        groups=pl.col("group").n_unique(),
        one_carrier=(pl.col("adduct_id").n_unique() == 1) & (pl.col("precursor_mz").n_unique() == 1),
        one_formula=pl.col("formula").n_unique() == 1,
        one_label_count=pl.col("isomers").n_unique() == 1,
        count=pl.col("isomers").first().fill_null(-1),
        isobaric=pl.col("isobaric").max().fill_null(-1),
    )
    summary = summary.with_columns(
        initial=pl.all_horizontal(
            "complete",
            "exact",
            "one_carrier",
            "one_formula",
            "one_label_count",
            pl.col("identities") == pl.col("n"),
            pl.col("groups") == 1,
        )
    )
    summary = summary.with_columns(
        verified=pl.col("initial") & (pl.col("n").cast(pl.Int64) == pl.col("count").cast(pl.Int64) + 1)
    )
    return summary


def gather(groups):
    v4 = base.roster()
    eligible = v4.filter(pl.col("lib") == LIB, pl.Series(groups[v4["mol_id"].to_numpy()] >= 0))
    eligible = eligible.select(pl.col("scan_id").alias("scan"), "mol_id").join(
        provenance(), on=["scan", "mol_id"], how="inner", validate="1:1"
    )
    require(len(eligible) > 0, "no declared accession")
    complete = graph.touches(groups, np.isin(np.arange(len(groups)), eligible["mol_id"].to_numpy()))
    formation = np.flatnonzero(complete).astype(np.uint32)
    table = (
        pl.scan_parquet(base.panel_spectra.STRUCTURES)
        .filter(pl.col("mol_id").is_in(pl.Series(formation).implode()))
        .select("mol_id", "smiles", "formula")
        .collect()
        .sort("mol_id")
    )
    metric = chem._held_keys(table["smiles"])
    require(
        np.array_equal(table["mol_id"].to_numpy(), formation) and (metric != b"").all(), "unresolved drawing"
    )
    table = table.drop("smiles").with_columns(
        metric=pl.Series(metric, dtype=pl.Binary), group=pl.Series(groups[formation])
    )
    metadata = (
        pl.scan_parquet(base.LIB / "meta.parquet")
        .with_row_index("scan")
        .filter(pl.col("mol_id").is_in(table["mol_id"].implode()))
        .select("scan", "mol_id", "n_peaks", "precursor_mz", "adduct_id")
        .collect()
    )
    require(metadata["scan"].min() >= base.ROW, "wrong physical side")
    rows = (
        metadata.join(table, on="mol_id", how="left", validate="m:1")
        .join(eligible, on=["scan", "mol_id"], how="left", validate="1:1", maintain_order="left")
        .with_columns(authorized=pl.col("isomers").is_not_null())
    )
    x = guard.physical._arrays(base.LIB, guard.physical.PHYSICAL)
    rows = events(rows, x)
    info = source_events(rows)
    marked = rows.join(
        info.select("event", "verified", "groups", "one_carrier"), on="event", how="left", validate="m:1"
    )
    # Never allow an unverified coincidence between distinct custody groups to
    # bypass the subsequent full copy screen.
    marked = marked.with_columns(
        event=pl.when((pl.col("groups") > 1) | ~pl.col("one_carrier"))
        .then(pl.col("scan"))
        .otherwise(pl.col("event"))
    )
    accepted = marked.filter(pl.col("verified"))
    keep = marked.filter(pl.col("group").is_in(accepted["group"].unique().implode()))
    require(not keep["verified"].null_count(), "unclassified event")
    # Repeated spectra with unmatched controls are never allowed to disappear
    # just because one of their names was not issued.
    summary = dict(
        scans=len(eligible),
        siblings=len(rows),
        native=len(info),
        checked=info.filter(pl.col("initial")).height,
        candidates=info.filter(pl.col("verified")).height,
        multiplicity=info.group_by("initial", "verified", pl.col("n") > 1).len().rows(),
        declared_multi_missing=int(info.filter((pl.col("n") == 1) & (pl.col("count") > 0)).height),
        chromatographic_multiple=int(info.filter(pl.col("verified") & (pl.col("isobaric") > 1)).height),
        components=keep["group"].n_unique(),
        screen=keep["event"].n_unique(),
        screen_scans=len(keep),
        naming=accepted["mol_id"].n_unique(),
    )
    return keep.select("event", "group", "scan", "mol_id", "verified", "isobaric").sort("scan"), summary


CONTROL = Path("data/tmp/discovery_prospective_transfer_guard_20261212/combined")
PIN = "5b8a4014dd8a6bae98f4957ff7c7219cb1deb91408f44c152be58a5f7ea86a40"


def census():
    groups = hard()
    permission = json.loads(file(CONTROL / "receipt.json", PIN).read_text())
    policy = permission["inputs"]
    require(
        policy["role"] == "transfer_custody_only"
        and policy["needs_physical_veto"]
        and not any(policy[k] for k in ("allow_training", "allow_promotion", "allow_evaluation")),
        "wrong transfer scope",
    )
    veto = np.load(file(CONTROL / "veto.npy", permission["veto"]), allow_pickle=False)
    require(
        veto.dtype == bool and veto.shape == (base.SIZE - base.PREFIX,) and veto.sum() == 124480,
        "wrong transfer control",
    )
    full = np.r_[np.ones(base.PREFIX, bool), veto]
    require(full[groups < 0].all(), "custodian widened role")
    index = pl.read_parquet(attr.INDEX, columns=["mol_id", "cluster_id"])
    joined = propagate(groups, full, index)
    require((joined[full] < 0).all(), "blocked owner survived")
    rows = base.roster()
    placed = rows["mol_id"].to_numpy()
    state = joined[placed] >= 0
    return joined, dict(owners=len(np.unique(placed[state])), scans=int(state.sum()))


def manifest():
    return dict(
        role="transfer_custody_only",
        needs_physical_veto=True,
        allow_training=False,
        allow_promotion=False,
        allow_evaluation=False,
        hard=HARD,
        control=PIN,
        producer=sha(__file__),
        pins={str(k): v for k, v in PINS.items()},
        measurements=guard.physical.PHYSICAL,
    )


def publish(scope):
    require(not ROOT.exists(), "measurement roster exists")
    proof = manifest()
    groups, counts = census()
    rows, details = gather(groups)
    require(
        rows.height > 0 and (groups[rows["mol_id"].to_numpy()] >= 0).all() and manifest() == proof,
        "untrusted measurements",
    )
    with TemporaryDirectory(dir=ROOT.parent) as d:
        p = Path(d) / "out"
        p.mkdir()
        rows.write_parquet(p / "positions.parquet")
        doc = dict(
            scope=proof,
            rows=sha(p / "positions.parquet"),
            after_contradictions=counts,
            inventory=details,
            cost=scope.report(),
            process=usage.process(),
        )
        (p / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        p.rename(ROOT)
    print(sha(ROOT / "receipt.json"), counts, details, usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(scope.report())
