"""Chemistry and support census for GNPS/MassBank controls. No ranking or receiver-role assignment."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import usage
from scripts.discovery import prospective_capacity as capacity
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_export as export
from scripts.discovery import prospective_inventory as inventory
from scripts.discovery import prospective_judge as judge
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery.prospective_frame import require, sha
from scripts.v33.masked_policy import skeleton_candidates

SOURCE = "1e7715beb3dbf76c08ca14dcf283f275df2612e3fe825358086cbcdd82fa474a"
ROOT = capacity.ROOT
OUT = ROOT / "transport.json"
AXIS = ROOT / "transport.npz"
DB = Path("data/db/structures.parquet")
STRATA = ("absent", "weaker", "stronger", "other_listed")


def population():
    doc = json.loads(custody.bound(inventory.OUT, SOURCE))
    require(doc["producer"] == sha(inventory.__file__), "different membership audit")
    data = inventory.remaining()
    with np.load(BytesIO(custody.bound(inventory.PROJECTION, doc["physical"]))) as x:
        chemistry = dict(x)
    fields = {k: v for k, v in chemistry.items() if k != "formula"}
    return {**data, **fields, "formula_available": chemistry["formula"]}


def neutral_eligible(parent):
    """Require no seen elemental composition even via a charge suffix."""
    require(sha(custody.STRUCTURES) == custody.PINS[custody.STRUCTURES], "unknown formula source")
    raw = pl.read_parquet(custody.STRUCTURES, columns=["mol_id", "formula", "key", "train_ik14s"]).sort(
        "mol_id"
    )
    status = export.roles()
    families = status["family"]
    a = custody.panel_inner_folds.Allocation()
    issued, _ = judge.private(judge.PIN)
    historical = capacity.history(raw)
    deny = (
        status["historical_family"]
        | np.isin(families, families[historical])
        | np.isin(families, issued["family"].to_numpy())
    )
    deny[a.owners] = True
    natural = raw["formula"].str.replace(r"[+-]\d*$", "").cast(pl.Categorical).to_physical().to_numpy()
    _, codes = np.unique(natural, return_inverse=True)
    return ~np.isin(codes[parent], codes[deny]), codes[parent].astype(np.int32)


def literature(rows):
    """Use only physical row correspondence, with an inverse-address equality check."""
    physical = catalogue._read("db_row")[rows]
    inverse = catalogue._read("db_to_row")
    require(np.array_equal(inverse[physical], rows), "mismatched public rows")
    del inverse
    meta = catalogue.ISO / "meta.json"
    require(
        sha(meta) == catalogue.META and sha(DB) == json.loads(meta.read_bytes())["database"]["sha256"],
        "unregistered database",
    )
    source = pq.ParquetFile(DB)
    order = np.argsort(physical)
    targets = physical[order]
    observed = np.full(len(rows), -1, np.int64)
    start = 0
    for i in range(source.num_row_groups):
        end = start + source.metadata.row_group(i).num_rows
        a, b = targets.searchsorted([start, end])
        if a < b:
            count = (
                source.read_row_group(i, columns=["pc_literature"], use_threads=False)["pc_literature"]
                .fill_null(0)
                .to_numpy()
            )
            observed[order[a:b]] = count[targets[a:b] - start]
        start = end
    require((observed >= 0).all(), "unknown literature attribution")
    return observed


def lookup(data):
    owners, skeleton, rev = inventory.identity(data)
    exact = owners["key"].to_numpy().astype("S14")
    positions = np.argsort(exact)
    sk = catalogue._read("skel")
    rows = skeleton_candidates(sk, np.unique(skeleton))
    del sk
    require(sha(catalogue.ISO / "flags.npy") == inventory.PINS["flags"], "changed public flags")
    flags = catalogue._read("flags")[rows]
    np_rows = rows[(flags & 6) != 0]
    values, _, _ = catalogue._keys(np_rows)
    ids = positions[np.minimum(np.searchsorted(exact[positions], values), len(exact) - 1)]
    matched = values == exact[ids]
    hits = ids[matched]
    print("NP witness profile", len(values), int(matched.sum()), usage.process(), flush=True)
    counts = literature(np_rows[matched])
    result = np.full(len(exact), -1, np.int64)
    np.maximum.at(result, hits, counts)
    require(np.array_equal(result[rev] >= 0, data["np_member"]), "different confirmed NP membership")
    return result[rev]


def assignment(lit, absent, unknown, alternative):
    """Candidate chemistry stratum. No assignment to a score or repeat condition."""
    strata = np.select([absent, lit > 10, lit >= 0], [0, 2, 1], default=3)
    unresolved = unknown | (alternative & (lit <= 10))
    return np.where(unresolved, -1, strata).astype(np.int8)


def frame():
    data = population()
    source = np.isin(data["source"], [custody.NAMES.index("gnps"), custody.NAMES.index("massbank")])
    chemistry = (data["np_score"] > 0) | data["np_member"]
    neutral, formula = neutral_eligible(data["parent"])
    require(not (neutral & ~data["novel_exposed"]).any(), "neutral composition broadened admit rule")
    base = source & chemistry
    keep = base & neutral
    counts = dict(
        raw=int(base.sum()),
        novel_string=int((base & data["novel_exposed"]).sum()),
        novel_composition=int(keep.sum()),
    )
    for k in list(data):
        data[k] = data[k][keep]
    data["formula"] = formula[keep]
    lit = lookup(data)
    data["stratum"] = assignment(lit, data["absent"], data["unresolved"], data["unknown_alias"])
    data["zero_lit"] = lit == 0
    return data, counts


def strata(data, eligible):
    for name, mask in (
        ("all", eligible),
        ("gnps", eligible & (data["source"] == 2)),
        ("massbank", eligible & (data["source"] == 3)),
    ):
        yield name, "all", mask
        for i, stratum in enumerate(STRATA):
            yield name, stratum, mask & (data["stratum"] == i)


def summarize(data, eligible):
    summary = {}
    for source, stratum, ix in strata(data, eligible):
        summary.setdefault(source, {})[stratum] = dict(
            groups=int(ix.sum()),
            formula=len(np.unique(data["formula"][ix])),
            family=len(np.unique(data["family"][ix])),
            independent=capacity.matching(data["family"][ix], data["formula"][ix]),
            zero_literature=int((ix & data["zero_lit"]).sum()),
            unsupported_only=int((ix & (data["supported"] == 0)).sum()),
            not_available=int((ix & ~data["formula_available"]).sum()),
            high_mass=int((ix & (data["mass"] >= 550)).sum()),
            donor_upper=int((ix & data["supported_extra"]).sum()),
        )
    return summary


def run(scope):
    require(not OUT.exists() and not AXIS.exists(), "existing chemistry custody")
    data, counts = frame()
    valid = data["stratum"] >= 0
    counts["uncertain"] = int((~valid).sum())
    summary = summarize(data, valid)
    np.savez(AXIS, **data)
    doc = dict(
        schema="casmi.raw.transport.v1",
        producer=sha(__file__),
        source=SOURCE,
        axis=sha(AXIS),
        counts=counts,
        summary=summary,
        process=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    OUT.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
    print("Transport", sha(OUT), counts, summary["all"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(usage.process(), scope.report())
