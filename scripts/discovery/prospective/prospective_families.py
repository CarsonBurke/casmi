"""Build the private chemistry and acquisition firewall once, upstream of any score."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import usage
from casmi.data.mirrors import groups
from scripts.discovery import panel_capacity_cohort as cohort
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_frame as frame
from scripts.discovery.prospective_frame import require, sha

ROOT = frame.ROOT / "private"
LIB = Path("data/library_open_v2/structures.parquet")


def links(rows, values):
    """Join equal values without enumerating all pairs in repeated groups."""
    order = np.argsort(values, kind="stable")
    same = values[order[1:]] == values[order[:-1]]
    a = rows[order[:-1][same]]
    b = rows[order[1:][same]]
    return np.stack((a[a != b], b[a != b]))


def closure(n, pairs):
    a, b = np.concatenate(pairs, axis=1)
    require(a.size == 0 or (min(a.min(), b.min()) >= 0 and max(a.max(), b.max()) < n), "bad edge endpoint")
    return groups(n, a, b)


def touches(components, blocked):
    return np.isin(components, np.unique(components[blocked]))


def relations(owners):
    # Include all alias links between corpus and pretrain parents even where the
    # parent's structure only appears in the external suffix of library_open_v2.
    require(sha(LIB) == custody.panel_allowlist.STRUCTURES_SHA, "changed library source")
    n = len(owners)
    pre = pl.read_parquet(custody.PRETRAIN, columns=["mol_id"])["mol_id"]
    suffix = (
        pl.scan_parquet(LIB)
        .filter(pl.col("mol_id") >= n, pl.col("mol_id").is_in(pre.cast(pl.UInt32).implode()))
        .select("key", "train_ik14s")
        .collect()
    )
    aliases = pl.concat([owners.select("key", "train_ik14s"), suffix]).with_row_index("node")
    index = pl.concat(
        [
            aliases.select("node", alias="key"),
            aliases.select("node", alias="train_ik14s").explode("alias", empty_as_null=False),
        ]
    )
    index = index.drop_nulls().with_columns(pl.col("alias").cast(pl.Categorical).to_physical())
    alias = closure(len(aliases), [links(index["node"].to_numpy(), index["alias"].to_numpy())])
    denied = np.isin(alias[:n], alias[n:])
    aliased = links(np.arange(n), alias[:n])
    meta = pl.read_parquet(custody.META, columns=["mol_id", "spec_id"])
    molecules = meta["mol_id"].to_numpy()
    roots = np.load(custody.MIRRORS, mmap_mode="r")
    with np.load(custody.COPIES) as rows:
        processed = links(molecules[rows["scan"]], rows["root"])
    exact = links(molecules, roots[: len(molecules)])
    copy = closure(n, [aliased, processed, exact])
    # No-scaffold drawings have distinct families unless connected otherwise.
    scaffold = owners["scaffold"]
    structured = scaffold.to_numpy() != ""
    codes = scaffold.cast(pl.Categorical).to_physical().to_numpy()
    scaffold_links = links(np.flatnonzero(structured), codes[structured])
    initial = closure(n, [aliased, processed, exact, scaffold_links])
    return initial, copy, denied, meta


def family(owners, masks):
    initial, copy, external, meta = relations(owners)
    skeleton, fp, scores = custody.present(owners)
    require(fp.all() and np.isfinite(scores).all(), "uncovered fingerprints")
    bits = cohort._bits(owners["smiles"])
    resolved = (skeleton > 0) & (bits.any(1))
    require(resolved[masks["fit"]].all(), "unresolved FIT member")
    print("Preclosure", len(owners), int(resolved.sum()), usage.process(), flush=True)
    # Unresolved roots never enter the reader. Retain their proven alias,
    # recording and scaffold links even when a graph certificate is missing.
    unresolved = touches(initial, ~resolved)
    population, audit = cohort.connected(initial[resolved], skeleton[resolved], bits[resolved])
    combined = np.full(len(owners), -1, np.int64)
    combined[resolved] = np.flatnonzero(resolved)[population]
    protected = masks["fit"] | masks["development"] | masks["protected"]
    forbidden = masks["h2"] | masks["pretrain"] | external
    flags = {
        **masks,
        "external": external,
        "copy": touches(copy, protected | forbidden),
        "unresolved": unresolved,
        "fit_family": touches(combined, masks["fit"]),
        "development_family": touches(combined, masks["development"]),
        "protected_family": touches(combined, masks["protected"]),
        "restricted_family": touches(combined, forbidden),
    }
    exclude = (
        flags["unresolved"]
        | flags["copy"]
        | flags["fit_family"]
        | flags["development_family"]
        | flags["protected_family"]
        | flags["restricted_family"]
    )
    flags["eligible"] = ~exclude
    flags["historical_family"] = touches(combined, masks["historical"])
    require(not np.any(flags["eligible"] & (protected | forbidden)), "exposure in raw roster")
    return flags, combined, scores, meta, audit


def census(mapped, origin, families, flags):
    report = {}
    for i, name in enumerate(custody.NAMES):
        ids = mapped[origin == i]
        known = ids[ids >= 0]
        members, counts = np.unique(known, return_counts=True)
        keep = flags["eligible"][members]
        report[name] = dict(
            total_scans=len(ids),
            unresolved_scans=int((ids < 0).sum()),
            owners=len(members),
            eligible_scans=int(counts[keep].sum()),
            eligible_families=len(np.unique(families[members[keep]])),
            historical=int(flags["historical"][members[keep]].sum()),
            historical_family=int(flags["historical_family"][members[keep]].sum()),
            exposures={k: int(v[members].sum()) for k, v in flags.items()},
        )
    return report


def build(scope):
    require(not ROOT.exists(), "existing custody")
    registry = sha(__file__)
    upstream = sha(custody.__file__)
    rows, origin = custody.frame()
    owners = custody.metadata()
    mapped = custody.labels(rows, owners)
    masks = custody.masks(owners)
    require(
        (owners["key"] == owners["metric_key"]).all() and owners["key"].n_unique() == len(owners),
        "ambiguous canonical key",
    )
    flags, families, np_score, meta, audit = family(owners, masks)
    retained = flags["eligible"][mapped] & (mapped >= 0)
    require(not np.any(families[mapped[retained]] < 0), "incomplete family certification")
    scans = np.full(int(max(rows[-1], meta["spec_id"].max())) + 1, -1, np.int32)
    scans[meta["spec_id"].to_numpy()] = meta["mol_id"].to_numpy()
    mapped_corpus = scans[rows]
    conflicts = (mapped_corpus >= 0) & (mapped != mapped_corpus)
    require(not np.any(conflicts & retained), "conflicting corpus identity")
    report = census(mapped, origin, families, flags)
    private = dict(
        family=families.astype("<i4"),
        eligible=flags["eligible"],
        np_score=np_score.astype("<f4"),
        historical=flags["historical"],
        historical_family=flags["historical_family"],
        acquisition_index=np.flatnonzero(retained).astype("<u4"),
        owner=mapped[retained].astype("<u4"),
    )
    with TemporaryDirectory(dir=ROOT.parent) as temp:
        stage = Path(temp) / "private"
        stage.mkdir()
        np.savez(stage / "roster.npz", **private)
        summary = dict(
            schema="casmi.raw.families.v1",
            frame=custody.FRAME_SHA,
            producer=registry,
            custody=upstream,
            binding={str(path): value for path, value in custody.PINS.items()},
            families=sha(cohort.__file__),
            roster=sha(stage / "roster.npz"),
            audit=audit,
            counts=report,
            alias_conflicts=int(conflicts.sum()),
            authorized_keys=int(flags["eligible"].sum()),
            process=usage.process(),
            scope=scope.report(),
            allow_promotion=False,
        )
        require(
            registry == sha(__file__) and upstream == sha(custody.__file__),
            "changed source during construction",
        )
        (stage / "roles.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print("Roles", sha(ROOT / "roles.json"), json.dumps(report), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        build(scope)
    print(usage.process(), scope.report())
