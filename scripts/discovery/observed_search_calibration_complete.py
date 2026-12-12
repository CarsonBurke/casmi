"""Read the exact v1 calibration payloads and issue standard v2 NPY axes."""

from __future__ import annotations

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import observed_search_calibration_response as pilot
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PROFILE = "37a4fc424f85c9bcb1783d9d5d0c1b03f892352d23bb99f624119bdc37838542"
ROOT = pilot.ROOT


def proof():
    return dict(
        schema="casmi.discovery.calibration.complete.v2",
        producer=data.digest(__file__),
        profile=PROFILE,
        contract=pilot.proof(),
    )


def legacy(path, sha, shape, dtype):
    """The v1 NPY writer emitted an np.int64() wrapper around the leading size."""
    require(path.absolute() == path.resolve() and data.digest(path) == sha, "wrong signed profile")
    expected = np.lib.format.header_data_from_array_1_0(np.empty((0, *shape[1:]), dtype))
    expected["shape"] = (np.int64(shape[0]), *shape[1:])
    with path.open("rb") as f:
        header = f.read(128)
    require(
        header[:10] == b"\x93NUMPY\x01\x00v\x00"
        and header[10:].strip().decode("ascii")
        == "{" + ", ".join(f"{k!r}: {expected[k]!r}" for k in sorted(expected)) + ", }"
        and path.stat().st_size == 128 + int(np.prod(shape)) * np.dtype(dtype).itemsize,
        "unsupported profile layout",
    )
    return np.memmap(path, offset=128, mode="r", dtype=dtype, shape=shape)


def stage(role, x, grid, ref, folder):
    started = perf_counter()
    small = pilot.sample(role, x)
    remaining = x.active[~np.isin(x.active, small)]
    old = pilot.receipt(PROFILE)["roles"][role]
    require(data.sha(small) == old["selected"] and x.axes() == old["axes"], "changed profile axes")
    cuts = np.r_[0, x.counts.cumsum()]
    scans = np.r_[0, x.scans.cumsum()]

    def allocate(axis, suffix, tail, dtype):
        filename = role + suffix + ".npy"
        path = folder / filename
        offsets = np.r_[0, np.diff(axis)[small].cumsum()]
        archived = legacy(ROOT / PROFILE / filename, old["files"][filename], (int(offsets[-1]), *tail), dtype)
        result = np.lib.format.open_memmap(path, mode="w+", shape=(int(axis[-1]), *tail), dtype=dtype)
        for k, r in enumerate(small):
            result[axis[r] : axis[r + 1]] = archived[offsets[k] : offsets[k + 1]]
        return result

    response = allocate(cuts, "", (2, pilot.model.WIDTH), np.float32)
    diagnostics = allocate(scans, "-diagnostics", (len(pilot.model.CALIBRATION),), np.float64)

    def calculate(rows, batch):
        t = perf_counter()
        a, b = rows[0], rows[-1] + 1
        selected = slice(cuts[a], cuts[b])
        exposures = slice(scans[a], scans[b])
        counts = x.counts[rows]
        require(
            selected.stop - selected.start == counts.sum()
            and exposures.stop - exposures.start == len(batch)
            and np.array_equal(x.scans[rows], np.diff(batch.owner_offsets)),
            "missing physical measurements",
        )
        out, diag = pilot.model.project(batch, grid, counts, x.groups[selected], ref, x.folds[rows])
        response[selected] = out.transpose(1, 0, 2)
        diagnostics[exposures] = diag
        peaks = np.diff(batch.peak_off[batch.owner_offsets])
        return np.array(
            [len(rows), len(batch), len(batch.mz), len(out[0]), counts @ peaks, perf_counter() - t]
        )

    totals = np.zeros(6)
    queue = deque()
    workers = grant()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for block, (sl, batch) in enumerate(pilot.blocks(role, x, remaining)):
            rows = remaining[sl]
            for ix in np.split(np.arange(len(rows)), 1 + np.flatnonzero(np.diff(rows) > 1)):
                window = pilot.incremental.take(batch, ix[0], ix[-1] + 1)
                for left, right in pilot.features.split_batches(window, x.counts[rows[ix]], work=7_000_000):
                    job = pilot.incremental.take(window, left, right)
                    queue.append(pool.submit(calculate, rows[ix[left:right]], job))
                    if len(queue) >= 5 * workers:
                        totals += queue.popleft().result()
            if block % 48 == 47:
                print(role, int(totals[3]), int(totals[4]), round(perf_counter() - started, 3), flush=True)
        while queue:
            totals += queue.popleft().result()
    require(
        totals[0] == len(remaining)
        and totals[1] == x.scans[remaining].sum()
        and totals[3] == x.counts[remaining].sum(),
        "incomplete response",
    )
    stats = dict(
        zip(("n", "scans", "peaks", "edges", "peak_root", "workers_s"), totals.tolist(), strict=True)
    )
    stats["elapsed"] = perf_counter() - started
    files = {}
    for array in (response, diagnostics):
        array.flush()
        path = Path(array.filename)
        check = np.load(path, mmap_mode="r", allow_pickle=False)
        require(array.shape == check.shape and array.dtype == check.dtype, "unreadable response")
        files[path.name] = data.digest(path)
    print(role, stats, flush=True)
    return dict(axes=x.axes(), stats=stats, files=files)


def issue(scope):
    binding = proof()
    grid = pilot.obs.catalogue()
    ref = pilot.model.references(pilot.index.load(pilot.ATLAS))
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "complete"
        folder.mkdir()
        roles = {role: stage(role, pilot.layout(role), grid, ref, folder) for role in pilot.ROLES}
        require(binding == proof(), "changed producer")
        doc = dict(proof=binding, roles=roles, usage=usage.process(), scope=scope.report())
        path = folder / "receipt.json"
        path.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        pin = data.digest(path)
        folder.rename(ROOT / pin)
    print(pin, doc["usage"], doc["scope"], flush=True)


def load(pin, role):
    require(
        len(pin) == 64 and all(c in "0123456789abcdef" for c in pin) and role in pilot.ROLES,
        "bad response pin or role",
    )
    folder = ROOT / pin
    path = folder / "receipt.json"
    require(path.resolve() == path.absolute() and data.digest(path) == pin, "wrong response")
    doc = json.loads(path.read_bytes())
    require(doc["proof"] == proof(), "different code")
    info = doc["roles"][role]
    out = []
    for name in (role + ".npy", role + "-diagnostics.npy"):
        p = folder / name
        require(not p.is_symlink() and data.digest(p) == info["files"][name], "changed response")
        out.append(np.load(p, mmap_mode="c", allow_pickle=False))
    return (*out, info)


if __name__ == "__main__":
    with usage.Scope() as job:
        issue(job)
