"""Rehearse the independent public index in the exact scalar reader's offline mount."""

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

ROOT = Path("data/tmp/discovery_reference_production_20261212").resolve()
PUBLIC = ROOT / "portable"
PIN = "62703aa72e33650068ccef2af7841e7ee471e89569471625e24ba04b86eb3f6e"
MOUNT = runpy.run_path("scripts/discovery/observed/observed_scalar_mount.py")
require = MOUNT["require"]


def profile(work):
    os.environ["NUMBA_CACHE_DIR"] = str(work / "jit")
    base, pins, _, tape, expected = MOUNT["install"](work)
    import numpy as np

    from scripts.discovery import observed_product_runtime as service

    test = MOUNT["RAW"] / "test.parquet"
    _, bank = service.catalog.measurements(base, pins, test)
    m = SimpleNamespace(**{k: tape[k] for k in ("sid", "positions", "groups")})
    require(np.array_equal(bank.ids, tape["ids"]), "misaligned owner axes")
    z = expected["prices"]
    old = service.catalog.submission.select(m, z)
    require(np.array_equal(old, expected["selected"]), "different physical support")
    t0 = perf_counter()
    sys.path.insert(0, str(PUBLIC))
    import measured
    from measured import merge

    require(Path(measured.__file__).parent == PUBLIC / "measured", "wrong package")
    data = measured.load(PUBLIC, PIN)
    t1 = perf_counter()
    table = measured.attach(data, measured.inspect(data, test), bank)
    t2 = perf_counter()
    menu = merge.union(m, z, table.edges)
    stats = {}
    for arm, prior, likelihood in (
        ("raw", 0.04, table.raw.link),
        ("safe", 0.04, table.safe.link),
        ("half", 0.01, 0.5 * (table.raw.link + table.safe.link)),
    ):
        score = merge.price(menu, likelihood, prior)
        if arm != "half":
            baseline = z + measured.apply(table, m, z, prior=prior, calibrated=arm == "safe")
            require(np.allclose(score[:, :128], baseline, rtol=0, atol=1e-10), "disagreement on fixed prefix")
        full = service.catalog.submission.select(menu, np.where(menu.sid >= 0, score, 0.0))
        late = service.catalog.submission.select(m, score[:, :128])
        require((np.diff(np.sort(full, axis=1), axis=1) > 0).all() and (full >= 0).all(), "invalid insertion")
        stats[arm] = dict(
            full_first=int((old[:, 0] != full[:, 0]).sum()),
            late_first=int((old[:, 0] != late[:, 0]).sum()),
            moved=int((full != old).sum()),
            new=int((full[:, :, None] != old[:, None, :]).all(-1).sum()),
            outside=int((full[:, :, None] != m.sid[:, None, :]).all(-1).sum()),
        )
    q = table.measurements
    return dict(
        used_owners=len(bank.ids),
        pairs=int(q.pairs.sum()),
        removed=int(q.removed.sum()),
        owners_vetoed=int((q.removed > 0).sum()),
        retained=int(q.measurements.sum()),
        keys=len(q.key),
        edges=len(table.edges.sid),
        timings=dict(load=t1 - t0, matching=t2 - t1, merge_and_audit=perf_counter() - t2),
        movements=stats,
        release=MOUNT["LOCK"],
        index=PIN,
        visible_only=True,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as scratch:
        result = profile(Path(scratch))
        result.update(process=usage["process"](), scope=scope.report())
    path = ROOT / "visible.json"
    with path.open("x") as out:
        json.dump(result, out, indent=2)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), result)
