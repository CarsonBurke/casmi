"""Acquisition domains of the existing far panel. Private custody. No source is a scoring feature."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from numba import config, set_num_threads

from casmi import receipt, usage
from casmi.compile_cache import grant
from scripts.discovery.far_panel_replay import RELEASE, bound, inputs, load
from scripts.discovery.far_panel_scope import META, provenance
from scripts.discovery.far_proposer_grammar import BASE, require, sha
from scripts.discovery.far_proposer_judge import ISSUED, lock
from scripts.discovery.lineage import cached_bits
from scripts.discovery.lineage_core import nearest

SOURCE = BASE / "sources"


def family(lib):
    name = lib.lower()
    for token in ("gnps", "massbank", "mona", "massspecgym", "enveda", "spectraverse", "hmdb"):
        if token in name:
            return token
    return name


def project(q, panel):
    """Check every acquisition and identity again. All other owners disappear before scoring."""
    owners = load("fit/owners.parquet")
    eligible = q.filter(pl.col("opaque").is_in(owners["molecule_id"].implode())).sort("opaque")
    require(
        eligible["opaque"].equals(owners["molecule_id"])
        and eligible["truth_key"].equals(owners["truth_key"]),
        "owner order",
    )
    n = len(panel)
    rows = pl.concat([panel, eligible])
    raw = pl.concat([load("query/test.parquet"), load("fit/scans.parquet")])
    meta = provenance(rows, raw)
    query_table = meta.with_columns(raw["molecule_id"], raw["instrument_type"])
    require(not query_table["lib"].null_count(), "unresolved library")
    profile = query_table.group_by("molecule_id", maintain_order=True).agg(
        pl.col("lib").unique().sort(), pl.col("instrument_type").unique().sort()
    )
    require(profile["molecule_id"].equals(rows["opaque"]), "projection changed roster order")
    labels = [sorted({family(name) for name in libs}) for libs in profile["lib"].to_list()]
    require(all(labels), "unknown source")
    profile = profile.with_columns(pl.Series("source", labels))
    bits = cached_bits(rows["smiles"])
    levels = sorted(set(tuple(names) for names in labels[:n]))
    targets = np.array([levels.index(tuple(names)) for names in labels[:n]])
    roles = np.array([[set(domain).isdisjoint(record) for record in labels[n:]] for domain in levels])
    distances, near = nearest(bits[:n], bits[n:], np.vstack([np.ones((1, len(eligible)), bool), roles]))
    require(not near.any() and distances.max() < 0.65, "admitted near neighbour")
    result = {
        "targets": targets,
        "roles": roles,
        "levels": [list(d) for d in levels],
        "closest": distances[0],
        "outside": distances[targets + 1, np.arange(n)],
    }
    return profile, result


def main():
    scope = usage.Scope()
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    lock()
    meta = bound(RELEASE)
    q, panel, _ = inputs(meta["population"])
    profile, values = project(q, panel)
    refs = profile.slice(len(panel))
    query = profile.head(len(panel))
    natural = query.filter(panel["naturally_absent"])
    print("source fit", Counter(refs["lib"].explode(empty_as_null=False).to_list()).most_common(30))
    print("source targets", Counter(query["lib"].explode(empty_as_null=False).to_list()).most_common(30))
    print("natural labels", Counter(natural["lib"].explode(empty_as_null=False).to_list()).most_common(30))
    print(
        "natural instruments",
        Counter(natural["instrument_type"].explode(empty_as_null=False).to_list()).most_common(30),
    )
    print("maxT", np.quantile(values["closest"], [0, 0.25, 0.5, 0.75, 1]))
    print(
        "groups",
        list(
            zip(
                values["levels"],
                np.bincount(values["targets"]).tolist(),
                values["roles"].sum(axis=1).tolist(),
                strict=True,
            )
        ),
    )
    SOURCE.mkdir()
    profile.write_parquet(SOURCE / "domains.parquet")
    levels = values.pop("levels")
    np.savez(SOURCE / "roles.npz", **values)
    audit = {
        "source": sha(Path(__file__)),
        "release": RELEASE,
        "issued": ISSUED,
        "meta": META,
        "levels": levels,
        "masks": sha(SOURCE / "roles.npz"),
        "labels": sha(SOURCE / "domains.parquet"),
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(SOURCE / "roles.json", audit)
    print(sha(SOURCE / "roles.json"), audit["usage"], audit["process"])


if __name__ == "__main__":
    main()
