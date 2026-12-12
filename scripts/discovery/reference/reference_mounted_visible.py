"""Cold replay and identity-level veto audit on the visible placeholder acquisitions."""

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

ROOT = Path("data/tmp/discovery_reference_mounted_20261212").resolve()
PUBLIC = ROOT / "portable"
PIN = "5e1d02b45cad9f65cecd6b6849f55015c85cdb5d0d149b7372ff8bcea5ef8d61"
BASE = runpy.run_path("scripts/discovery/reference/reference_production_visible.py")
MOUNT = BASE["MOUNT"]
require = MOUNT["require"]
PREVIOUS = "4019b133c471189864c6778163bc3ae98b4b09c9dcc12937f34ceb0bc0aafd30"


def counts(assets, table):
    import numpy as np

    source = assets.index
    n = assets.nominations
    t = table.measurements
    allowed = t.owner * len(source.key) + t.key
    nominated = n.owner * len(source.key) + n.key
    removed = ~np.isin(nominated, allowed)
    count = np.bincount(n.full_link, minlength=len(removed))
    proposed = np.bincount(n.link, minlength=len(removed))
    channels = np.unique(n.full_link * len(source.names) + source.source[n.all_rows])
    sources = np.bincount(channels // len(source.names), minlength=len(removed))
    require(
        np.array_equal(np.bincount(n.owner[removed], minlength=len(t.ids)), t.removed)
        and np.array_equal(allowed, nominated[~removed]),
        "wrong veto axis",
    )
    hits = {}
    for j in (0.70, 0.80, 0.90, 0.94):
        strong = t.x[:, 33] >= j
        owners = t.owner[strong]
        hits[str(j)] = dict(
            keys=int(strong.sum()),
            owners=len(np.unique(owners)),
            multiple=int((np.bincount(owners) > 1).sum()),
            also_vetoed=len(np.unique(owners[t.removed[owners] > 0])),
        )
    return dict(
        scans=len(assets.selected),
        extensions=int((source.provenance[assets.selected] >= 2184776).sum()),
        peaks=len(source.mz),
        nominations=len(n.owner),
        direct=int(t.direct.sum()),
        entropy=int(t.entropy.sum()),
        multi_veto=int((t.removed > 1).sum()),
        multisource=int((removed & (sources > 1)).sum()),
        other_scan=int((removed & (count > 1)).sum()),
        proposed_pairs=int(proposed[removed].sum()),
        full_key_scans=int(count[removed].sum()),
        strong=hits,
    )


def profile(work):
    os.environ["NUMBA_CACHE_DIR"] = str(work / "jit")
    base, pins, _, tape, expected = MOUNT["install"](work)
    import numpy as np

    from scripts.discovery import observed_product_runtime as service

    previous = json.loads(MOUNT["checked"](BASE["ROOT"] / "visible.json", PREVIOUS))
    test = MOUNT["RAW"] / "test.parquet"
    _, bank = service.catalog.measurements(base, pins, test)
    m = SimpleNamespace(**{k: tape[k] for k in ("sid", "positions", "groups")})
    require(np.array_equal(bank.ids, tape["ids"]), "wrong owners")
    z = expected["prices"]
    old = service.catalog.submission.select(m, z)
    require(np.array_equal(old, expected["selected"]), "changed control order")
    t0 = perf_counter()
    sys.path.insert(0, str(PUBLIC))
    import measured
    from measured import merge

    require(Path(measured.__file__).parent == PUBLIC / "measured", "wrong package")
    data = measured.prepare(PUBLIC, PIN, test)
    t1 = perf_counter()
    table = measured.attach(data, bank)
    t2 = perf_counter()
    menu = merge.union(m, z, table.edges)
    movements = {}
    diagnostics = {}
    for arm, prior, weight in (("raw", 0.04, 1.0), ("safe", 0.04, 0.0), ("half", 0.01, 0.5)):
        link = table.raw.link * weight + table.safe.link * (1.0 - weight)
        score = merge.price(menu, link, prior)
        full = service.catalog.submission.select(menu, np.where(menu.sid >= 0, score, 0.0))
        late = service.catalog.submission.select(m, score[:, :128])
        moved = old[:, 0] != late[:, 0]
        movements[arm] = dict(
            full_first=int((old[:, 0] != full[:, 0]).sum()),
            late_first=int(moved.sum()),
            moved=int((full != old).sum()),
            new=int((full[:, :, None] != old[:, None, :]).all(-1).sum()),
            outside=int((full[:, :, None] != m.sid[:, None, :]).all(-1).sum()),
        )
        evidence = np.full(len(old), -np.inf)
        np.logaddexp.at(evidence, table.measurements.owner, link)
        high = evidence > np.log((1.0 - prior) / prior)
        veto = table.measurements.removed > 0
        diagnostics[arm] = dict(
            above_half=int(high.sum()),
            also_vetoed=int((high & veto).sum()),
            changed_and_vetoed=int((moved & veto).sum()),
        )
    q = table.measurements
    result = dict(
        used_owners=len(bank.ids),
        pairs=int(q.pairs.sum()),
        removed=int(q.removed.sum()),
        owners_vetoed=int((q.removed > 0).sum()),
        retained=int(q.measurements.sum()),
        keys=len(q.key),
        edges=len(table.edges.sid),
        movements=movements,
    )
    require(all(previous[k] == v for k, v in result.items()), "changed full B4 result")
    result.update(
        previous=PREVIOUS,
        pin=PIN,
        author=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        audit=counts(data, table),
        diagnostics=diagnostics,
        timings=dict(hydrate=t1 - t0, match=t2 - t1, audit=perf_counter() - t2),
        allow_evaluation=False,
    )
    return result


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        result = profile(Path(tmp))
        result.update(scope=scope.report(), process=usage["process"]())
    path = ROOT / "visible.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), result)
