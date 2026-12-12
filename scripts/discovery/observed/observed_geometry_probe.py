"""Verify live transforms against retained acquisition, primary and directed transition columns."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import (
    observed_geometry,
    observed_issue_release,
    observed_physical_resolve,
    observed_search,
    observed_search_acquisition,
    path_archive,
    path_ladder_issue,
    path_ladder_release,
    path_ladder_virtual,
    path_primary_issue,
    path_scan_table,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_geometry_20261212")
COMPACT = "29c5248bb2bdf5f1d227d3b4e138f7c627b7bc0cc497e0cba6c45525444eadb7"


def primary(role):
    module = path_primary_issue
    doc = path_archive._receipt(module.ROOT, path_ladder_virtual.PRIMARY, module.binding())
    spec = {k: ("u1", (v["cuts"],)) for k, v in doc["roles"].items()}
    cols = path_archive._columns("primary", module.ROOT, spec, doc["files"])
    return next(x for x in cols if x.path.name == role).read()[0]


def probe(role, scope):
    require(role in ("history", "prospective"), "development panel only")
    path = ROOT / (role + ".json")
    require(not path.exists(), "already released")
    t = perf_counter()
    projection = observed_search.load(role, observed_issue_release.PINS[role][0])
    observed, original = projection.observed, projection.ions.values
    batch = projection.batch
    owners = data.sha(projection.ids)
    del projection
    v = observed_physical_resolve.load(role)["products"]
    require(
        np.array_equal(original, v.source.values) and data.sha(v.source.owners) == owners,
        "crossed acquisition support",
    )
    doc, fields = path_scan_table.columns(role)
    scan = fields["features"].read()[0]
    require(doc["values"] == data.sha(original) and owners == doc["roster"], "changed acquisition axis")
    count = primary(role)
    columns = path_ladder_issue.columns(role, "products", getattr(path_ladder_release, role.upper()), v)
    alias, moments = (x.read()[0] for x in columns)
    receipt = observed_search_acquisition.ROOT / "receipt.json"
    require(data.digest(receipt) == COMPACT, "wrong chemistry receipt")
    chemistry = json.loads(receipt.read_bytes())["roles"][role]
    require(
        chemistry["owners"] == owners
        and chemistry["sid"] == data.sha(v.sid[v.source.index])
        and chemistry["groups"] == data.sha(v.source.groups),
        "different precursor support",
    )
    weights = observed_search_acquisition.fit.load(observed_search_acquisition.COMPACT)[0]
    grid = observed_search.catalogue()
    loaded = perf_counter()
    print(role, "ready", loaded - t, len(v.index), len(alias), flush=True)
    with ThreadPoolExecutor(grant()) as pool:
        context = observed_geometry.scans(batch, observed, original, pool=pool)
        scanned = perf_counter()
        require(np.array_equal(context, scan), "scan marks drift")
        live = observed_geometry.transitions(v, pool=pool)
        projected = perf_counter()
    require(len(live.alias) == len(alias) and np.array_equal(live.count, count), "count drift")
    for a in range(0, len(alias), 32768):
        loc = slice(a, a + 32768)
        require(
            np.array_equal(moments[alias[loc]], live.moments[live.alias[loc]]),
            "neutral transition drift",
        )
    checked = perf_counter()
    price = observed_geometry.precursor(
        np.zeros_like(v.source.scores), v.source.groups, batch, observed, grid, weights
    )
    require(data.sha(price) == chemistry["shifts"]["compact"], "incorrect precursor correction")
    report = dict(
        driver=data.digest(__file__),
        portable=data.digest(observed_geometry.__file__),
        role=role,
        owners=len(observed),
        profiles=len(v.index),
        support=v.sha256,
        scan_words=context.size,
        readings=int(observed.sum()),
        slots=int(np.count_nonzero(v.index)),
        primary=len(count),
        incidence=len(alias),
        signatures=len(live.moments),
        bytes=context.nbytes + live.count.nbytes + live.alias.nbytes + live.moments.nbytes,
        compact=COMPACT,
        seconds=dict(
            read=loaded - t,
            scans=scanned - loaded,
            directed=projected - scanned,
            check=checked - projected,
            precursor=perf_counter() - checked,
        ),
        usage=usage.process(),
        scope=scope.report(),
    )
    ROOT.mkdir(exist_ok=True)
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(data.digest(path), report, flush=True)


if __name__ == "__main__":
    with usage.Scope() as account:
        probe(sys.argv[1], account)
