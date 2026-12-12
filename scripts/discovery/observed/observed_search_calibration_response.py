"""Issue calibrated measurements on precisely the signed observed root axes."""

from __future__ import annotations

import argparse
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import observed_calibration as model
from scripts.discovery import fit_routes
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_calibration_index as index
from scripts.discovery import observed_search_chemistry as chemistry
from scripts.discovery import observed_search_crossfit_extend as incremental
from scripts.discovery import observed_search_crossfit_routes as control
from scripts.discovery import observed_search_features as features
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = index.profile.ROOT / "responses"
ATLAS = "1f83e9d5201458c633d3369e66e9555edf263ddec3f693d8fcc5dc9a260eed5c"
ROLES = ("fit", *chemistry.PINS)


def proof():
    return dict(
        schema="casmi.discovery.calibration.response.v1",
        atlas=ATLAS,
        index=index.proof(),
        control=control.binding(),
        inputs=chemistry.PINS,
        coordinates=incremental.binding(),
        model=data.digest(model.__file__),
        issuer=data.digest(__file__),
        channels=list(model.CHANNELS),
        diagnostics=list(model.CALIBRATION),
        allow_promotion=False,
    )


@dataclass(frozen=True)
class Layout:
    counts: np.ndarray
    groups: np.ndarray
    scans: np.ndarray
    folds: np.ndarray
    active: np.ndarray
    batch: object | None

    def axes(self):
        return {k: data.sha(getattr(self, k)) for k in ("counts", "groups", "scans", "folds", "active")}


def layout(role):
    if role == "fit":
        public = control.columns()
        scans = public.context[:, 0].astype(np.int32)
        return Layout(
            public.counts,
            public.group,
            scans,
            control.cf.assignments(),
            np.arange(len(scans), dtype=np.int32),
            None,
        )
    x = obs.load(role, chemistry.PINS[role])
    active = np.flatnonzero(x.observed).astype(np.int32)
    counts = np.bincount(x.routes.owner, minlength=len(x.ids)).astype(np.int32)
    batch = x.batch
    require(
        np.array_equal(np.diff(batch.owner_offsets), x.observed[active])
        and not np.any(counts[x.observed == 0]),
        "different acquisition axis",
    )
    return Layout(counts, x.routes.group, x.observed, np.zeros(len(x.ids), np.uint8), active, batch)


def sample(role, x):
    if role == "fit":
        return np.concatenate([x.active[q : q + 164] for q in index.profile.SAMPLE])
    return x.active[:48]


def blocks(role, x, selected):
    if role == "fit":
        yield from fit_routes.blocks(selected)
        return
    compact = np.searchsorted(x.active, selected)
    require(
        np.array_equal(compact, np.arange(compact[0], compact[0] + len(selected))), "noncontiguous raw order"
    )
    yield slice(0, len(selected)), incremental.take(x.batch, compact[0], compact[-1] + 1)


def receipt(pin):
    require(len(pin) == 64 and all(c in "0123456789abcdef" for c in pin), "invalid calibration pin")
    path = ROOT / pin / "receipt.json"
    require(path.resolve() == path.absolute() and data.digest(path) == pin, "wrong calibration pin")
    doc = json.loads(path.read_bytes())
    require(doc["proof"] == proof(), "changed calibration issuer")
    return doc


def load(pin, role, require_complete=True):
    doc = receipt(pin)
    require(role in ROLES and (not require_complete or doc["profile"] is not None), "wrong issuance scope")
    result = []
    for name in (role + ".npy", role + "-diagnostics.npy"):
        p = ROOT / pin / name
        require(
            not p.is_symlink() and data.digest(p) == doc["roles"][role]["files"][name],
            "changed calibrated prices",
        )
        result.append(np.load(p, mmap_mode="c", allow_pickle=False))
    return (*result, doc["roles"][role])


def generate(role, x, grid, ref, stage, pin):
    start = perf_counter()
    profile_rows = sample(role, x)
    if pin:
        selected = x.active[~np.isin(x.active, profile_rows)]
        counts = x.counts
        scans = x.scans
    else:
        selected = profile_rows
        counts = x.counts[selected]
        scans = x.scans[selected]
    source = np.r_[0, x.counts.cumsum()]
    dest = np.r_[0, counts.cumsum()]
    observations = np.r_[0, scans.cumsum()]
    path = stage / (role + ".npy")
    dpath = stage / (role + "-diagnostics.npy")
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(dest[-1], 2, model.WIDTH))
    aux = np.lib.format.open_memmap(
        dpath, mode="w+", dtype=np.float64, shape=(observations[-1], len(model.CALIBRATION))
    )
    if pin:
        values, diag, old = load(pin, role, False)
        require(
            old["axes"] == x.axes() and data.sha(profile_rows) == old["selected"], "different profile axis"
        )
        for at, array, indexes in ((out, values, dest), (aux, diag, observations)):
            offsets = np.r_[0, np.diff(indexes)[profile_rows].cumsum()]
            require(len(array) == offsets[-1], "wrong cache length")
            for i, row in enumerate(profile_rows):
                at[indexes[row] : indexes[row + 1]] = array[offsets[i] : offsets[i + 1]]
    totals = np.zeros(6)

    def task(i, j, batch):
        t = perf_counter()
        rows = selected[i:j]
        n = x.counts[rows]
        exposures = np.diff(batch.peak_off[batch.owner_offsets])
        require(np.array_equal(np.diff(batch.owner_offsets), x.scans[rows]), "different scan counts")
        # Raw acquisitions can include empty owners between supported rows. The
        # intervening physical and scan segments must be empty in both columns.
        a, b = source[rows[0]], source[rows[-1] + 1]
        left, right = (rows[0], rows[-1] + 1) if pin else (i, j)
        require(
            b - a == int(n.sum()) == dest[right] - dest[left]
            and observations[right] - observations[left] == len(batch),
            "nonempty gap",
        )
        values, diag = model.project(batch, grid, n, x.groups[a:b], ref, x.folds[rows])
        out[dest[left] : dest[right]] = values.transpose(1, 0, 2)
        aux[observations[left] : observations[right]] = diag
        return np.array(
            [len(rows), len(batch), len(batch.mz), len(values[0]), exposures @ n, perf_counter() - t]
        )

    workers = grant()
    queue = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for block, (sl, batch) in enumerate(blocks(role, x, selected)):
            # Break at a profile gap even if both runs occupy a single on-disk block.
            boundaries = [0, len(batch.owners)]
            if role == "fit":
                boundaries[1:1] = list(1 + np.flatnonzero(np.diff(selected[sl]) > 1))
            for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
                sub = incremental.take(batch, a, b)
                local = sl.start + a
                for left, right in features.split_batches(
                    sub, x.counts[selected[local : sl.start + b]], work=9_000_000
                ):
                    window = incremental.take(sub, left, right)
                    queue.append(pool.submit(task, local + left, local + right, window))
                    if len(queue) >= 4 * workers:
                        totals += queue.popleft().result()
            if block % 60 == 59:
                print(
                    role,
                    block + 1,
                    int(totals[3]),
                    int(totals[4]),
                    round(perf_counter() - start, 3),
                    flush=True,
                )
        while queue:
            totals += queue.popleft().result()
    elapsed = perf_counter() - start
    require(
        totals[0] == len(selected)
        and totals[1] == x.scans[selected].sum()
        and totals[3] == x.counts[selected].sum(),
        "incomplete computed rows",
    )
    stats = dict(
        zip(("n", "scans", "peaks", "edges", "peak_root", "workers_s"), totals.tolist(), strict=True)
    )
    stats["elapsed"] = elapsed
    out.flush()
    aux.flush()
    del out, aux
    result = dict(
        selected=data.sha(selected),
        axes=x.axes(),
        stats=stats,
        files={p.name: data.digest(p) for p in (path, dpath)},
    )
    print(role, stats, flush=True)
    return result


def issue(scope, pin):
    binding = proof()
    grid = obs.catalogue()
    refs = model.references(index.load(ATLAS))
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "response"
        folder.mkdir()
        roles = {role: generate(role, layout(role), grid, refs, folder, pin) for role in ROLES}
        require(binding == proof(), "changed producer")
        doc = dict(proof=binding, roles=roles, profile=pin, usage=usage.process(), scope=scope.report())
        path = folder / "receipt.json"
        path.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        digest = data.digest(path)
        folder.rename(ROOT / digest)
    print(digest, doc["usage"], doc["scope"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile")
    args = parser.parse_args()
    with usage.Scope() as job:
        issue(job, args.profile)
