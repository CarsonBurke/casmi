"""Split signed Structure observations by the origins of their physical occurrences."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import (
    deployment_inverse_restore,
    observed_bank_release,
    observed_ion_tail,
    observed_ion_tail_issue,
    observed_ion_tail_release,
    observed_issue_release,
    observed_search,
)
from scripts.discovery import deployment_inverse_stream as stream
from scripts.discovery import prospective_regate_issue as control
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_spectra_features as features
from scripts.discovery.refit_model_data import require
from scripts.discovery.refit_spectra_features import BASE, WIDTH, _fine

ROOT = Path("data/tmp/discovery_inverse_view_20261212")
STAGE = ROOT / "stage"
CONTROL = "8378c12466740a5e84a10d6f59429505fd57aaeadff28d5ab259a62efae9ee1f"
ROLES = ("history", "prospective")
ORDER = ("full", "anchor", "tail", "context")


def fixed():
    path = control.ROOT / "issue.json"
    require(data.digest(path) == CONTROL, "changed 40486 price release")
    receipt = json.loads(path.read_bytes())
    require(control.ROLES == ROLES and receipt["binding"] == control.binding(), "wrong price scope")
    return receipt


def parents():
    doc = fixed()
    arrays = control.inputs()
    result = {}
    for role in ROLES:
        m, base, physical = control.components(arrays, role, "balanced", "like", "D")
        for policy in ("unchanged", "half"):
            z = control.portable.price(m.groups, m.native, base, physical, policy)
            require(
                doc["reports"][role][f"balanced.like.D.{policy}"]
                == dict(prices=control.reader.sha(z), slots=control.support(m)),
                "changed 40486 baseline",
            )
        result[role] = (m, base, physical)
    return result


def binding():
    return dict(
        schema="casmi.inverse.view-support.v1",
        code=data.digest(__file__),
        production=deployment_inverse_restore.PIN,
        occurrence=observed_ion_tail_release.PIN,
        projections={r: observed_issue_release.PINS[r][0] for r in ROLES},
        bank=observed_bank_release.SHA,
        controls=CONTROL,
        roles=list(ROLES),
        order=list(ORDER),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (control, observed_search, observed_ion_tail_issue, features, stream)
        },
        **control.BOUNDS,
    )


@njit(cache=True)
def _shares(scans, offsets, mz, power, pmz, charge, total, kept, ptr, idx):
    """Partition spectral channels before the nonlinear encoder.

    Rows 0 and 1 collect retained and residual weights, respectively.
    For an isotope spacing the two original endpoints must both be present
    to count as retained, even if a later retained endpoint is nearby.
    """
    address = np.full(WIDTH, -1, np.int32)
    weights = np.zeros((2, len(idx)), np.float64)
    for q in range(len(scans) - 1):
        for t in range(ptr[q], ptr[q + 1]):
            address[idx[t]] = t
        for s in range(scans[q], scans[q + 1]):
            z = abs(charge[s])
            scale = 1.0 / np.sqrt(total[s])
            start, stop = offsets[s], offsets[s + 1]
            j = k = start
            for i in range(start, stop):
                x = mz[i]
                w = np.sqrt(float(power[i])) * scale
                if z == 1 and x > pmz[s] - 0.55:
                    w *= 0.2
                row = 0 if kept[i] else 1
                nominal = min(2047, int(x + 0.5))
                col = address[_fine(x, 500, 1200, 32768)]
                if col >= 0:
                    weights[row, col] += w
                col = address[BASE[2] + nominal]
                if col >= 0:
                    weights[row, col] += 0.55 * w
                col = address[BASE[6] + min(895, nominal) + (896 if charge[s] > 0 else 0)]
                if col >= 0:
                    weights[row, col] += 0.45 * w
                loss = (pmz[s] - x) * z
                if loss > 0.55:
                    col = address[BASE[1] + _fine(loss, 250, 600, 16384)]
                    if col >= 0:
                        weights[row, col] += 0.85 * w
                    col = address[BASE[3] + min(2047, int(loss + 0.5))]
                    if col >= 0:
                        weights[row, col] += 0.45 * w
                tol = max(0.003, 0.00001 * x)
                while j < stop and mz[j] < x + 1.003355 - tol:
                    j += 1
                while k < stop and mz[k] < x + 1.99705 - tol:
                    k += 1
                if j < stop and mz[j] <= x + 1.003355 + tol:
                    col = address[BASE[5] + min(nominal, 1023)]
                    if col >= 0:
                        y = min(w, np.sqrt(float(power[j])) * scale)
                        weights[0 if kept[i] and kept[j] else 1, col] += 0.5 * y
                if k < stop and mz[k] <= x + 1.99705 + tol:
                    col = address[BASE[5] + 1024 + min(nominal, 1023)]
                    if col >= 0:
                        y = min(w, np.sqrt(float(power[k])) * scale)
                        weights[0 if kept[i] and kept[k] else 1, col] += 0.7 * y
        for t in range(ptr[q], ptr[q + 1]):
            address[idx[t]] = -1
    return weights


@njit(cache=True)
def _split(ptr, idx, val, weights):
    """Keep the exact signed CSR support, including zero-contribution coordinates."""
    values = np.zeros((4, len(idx)), np.float32)
    values[0] = val
    omitted = np.zeros(len(ptr) - 1, np.float64)
    worst = 0.0
    for q in range(len(omitted)):
        if ptr[q] == ptr[q + 1]:
            continue
        power = shared = raw = 0.0
        for t in range(ptr[q], ptr[q + 1]):
            a, b = weights[:, t]
            v = np.float64(val[t])
            if BASE[4] <= idx[t] < BASE[5] or idx[t] >= BASE[7]:
                if a + b != 0:
                    raise ValueError("measurement on context channel")
                values[1:, t] = val[t]
                shared += v * v
            else:
                if a + b <= 0:
                    raise ValueError("unattributed signed bin")
                values[1, t] = v * (a / (a + b))
                values[2, t] = v * (b / (a + b))
                raw += (a + b) ** 2
                power += v * v
                omitted[q] += v * v * (b / (a + b))
        if power <= 0 or shared <= 0 or abs(shared + power - 1) > 1e-6:
            raise ValueError("invalid signed input norm")
        omitted[q] /= power
        scale = np.sqrt(power / raw)
        for t in range(ptr[q], ptr[q + 1]):
            w = weights[0, t] + weights[1, t]
            if w > 0:
                worst = max(worst, abs(w * scale / val[t] - 1.0))
        for i in range(1, 4):
            norm = 0.0
            same = True
            for t in range(ptr[q], ptr[q + 1]):
                norm += np.float64(values[i, t]) ** 2
                same = same and values[i, t] == val[t]
            if not same:
                for t in range(ptr[q], ptr[q + 1]):
                    values[i, t] /= np.sqrt(norm)
    return values, omitted, worst


def views(batch, occurrence, sparse):
    ptr, idx, val = sparse
    kept = (occurrence.flags & observed_ion_tail.RETAINED) != 0
    picked = np.sort(occurrence.retained[occurrence.retained >= 0])
    require(
        np.array_equal(occurrence.peaks, batch.peak_off)
        and np.array_equal(picked, np.flatnonzero(kept))
        and len(occurrence.scans) == len(ptr)
        and occurrence.scans[-1] == len(occurrence.total)
        and occurrence.peaks[-1] == len(batch.mz) == len(kept)
        and np.array_equal(np.diff(occurrence.scans) > 0, np.diff(ptr) > 0)
        and np.all(np.isfinite(val) & (val > 0))
        and np.all(occurrence.total > 0),
        "changed ownership, support or acquisition power",
    )
    charge = features._adducts(batch._vocab)[batch.adduct_id, 0].astype(np.int64)
    weights = _shares(
        occurrence.scans,
        occurrence.peaks,
        batch.mz,
        batch.intensity,
        batch.precursor_mz,
        charge,
        occurrence.total,
        kept,
        ptr,
        idx,
    )
    values, omitted, error = _split(ptr, idx, val, weights)
    peaks = np.diff(occurrence.peaks[occurrence.scans])
    anchors = (occurrence.retained >= 0).sum(1)
    require(
        error < 5e-7
        and not omitted[peaks == anchors].any()
        and np.array_equal(values[0], val)
        and np.isfinite(values).all(),
        "partial input shares do not recover measured bins",
    )
    return dict(ptr=ptr, idx=idx, values=values, peaks=peaks, anchors=anchors, tail_power=omitted), error


def addresses(menu, panel, grid):
    """Verify owner, raw position, active group and physical row without enumerating the bank."""
    routes = panel.routes
    keep = routes.active & (routes.visible > 0)
    right = routes.visible[keep].cumsum(dtype=np.int64)
    r, c = np.nonzero(menu.valid)
    pos = menu.positions[r, c]
    where = np.searchsorted(right, pos, side="right")
    group = menu.groups[r, c]
    sid = menu.sid[r, c].astype(np.int64)
    banned = panel.banned
    require(
        len(panel) == len(menu.valid)
        and np.array_equal(menu.valid, menu.positions >= 0)
        and np.all((pos >= 0) & (where < len(right)))
        and np.array_equal(routes.owner[keep][where], r)
        and np.array_equal(routes.group[keep][where], group)
        and np.array_equal(routes.start[keep][where], grid.off[group])
        and not np.isin(sid, banned).any(),
        "shifted raw positions or excluded chemistry",
    )
    local = sid - grid.off[group]
    removed = np.searchsorted(banned, sid) - np.searchsorted(banned, grid.off[group])
    require(
        np.all((local >= 0) & (local < grid.reps[group]))
        and np.array_equal(local - removed + np.r_[0, right[:-1]][where], pos),
        "shifted physical representative",
    )
    start = np.cumsum(grid.reps, dtype=np.int64) - grid.reps
    return (start[group] + local).astype(np.int32)


def measure(role, m, grid):
    pin = observed_issue_release.PINS[role][0]
    panel = observed_search.load(role, pin)
    x = observed_ion_tail_issue.load(role)
    batch = panel.batch
    require(
        np.array_equal(panel.observed, np.diff(x.scans))
        and np.array_equal(
            observed_ion_tail.decode(batch, x, x.retained, np.arange(len(panel))), panel.ions.values
        ),
        "wrong signed measurement order",
    )
    z, error = views(batch, x, panel.sparse)
    logical = addresses(m, panel, grid)
    z.update(native=m.native, valid=m.valid)
    return (
        z,
        logical,
        dict(
            slots=control.support(m),
            owners=data.sha(panel.ids),
            logical=data.sha(logical),
            queries=len(panel),
            prices=len(logical),
            peaks=int(z["peaks"].sum()),
            anchors=int(z["anchors"].sum()),
            shared=int(np.sum(z["peaks"] == z["anchors"])),
            power=float(z["tail_power"].mean()),
            share_error=error,
        ),
    )


def gather(logical, path):
    """Stage transient rows in physical order. Adjacent draws share one authenticated block."""
    index = stream.source()
    work = stream.windows(index, logical)
    amount = sum(int(index.off[i + 1] - index.off[i]) for i, _, _ in work)
    print("projection", len(logical), "drawings", len(work), "blocks", amount, "bytes", flush=True)
    dest = np.lib.format.open_memmap(path, "w+", np.uint8, shape=(len(logical), stream.WIDTH))
    start = perf_counter()
    with index.file.open("rb", buffering=0) as handle, ThreadPoolExecutor(grant()) as pool:
        fd = handle.fileno()

        def read(j):
            _, a, b = work[j]
            stream.fill(fd, index, logical, work[j], dest[a:b], reference=j % 251 == 0)

        read(0)
        for _ in pool.map(read, range(1, len(work))):
            pass
    dest.flush()
    return dict(drawings=len(logical), blocks=len(work), compressed=amount, seconds=perf_counter() - start)


def save(doc, path):
    with path.open("x") as stream:
        stream.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    path.chmod(0o444)
    return data.digest(path)


def stage():
    ROOT.mkdir(exist_ok=True)
    require(not STAGE.exists(), "already staged")
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as directory:
        start = perf_counter()
        arrays = parents()
        grid = observed_search.catalogue()
        proof, positions = {}, []
        stage = Path(directory)
        for role in ROLES:
            columns, addresses, info = measure(role, arrays[role][0], grid)
            np.savez(stage / f"{role}.npz", **columns)
            proof[role] = info
            positions.append(addresses)
            print(role, info, flush=True)
        del arrays, columns
        logical, inverse = np.unique(np.concatenate(positions), return_inverse=True)
        np.save(stage / "take.npy", inverse.astype(np.int32), allow_pickle=False)
        blocks = gather(logical, stage / "rows.npy")
        verified = deployment_inverse_restore.verify(deployment_inverse_restore.PIN)
        files = {}
        for path in stage.iterdir():
            path.chmod(0o444)
            files[path.name] = data.digest(path)
        doc = dict(
            binding=binding(),
            reports=proof,
            blocks=blocks,
            files=files,
            weights=verified["models"]["balanced"],
            seconds=perf_counter() - start,
        )
        stage.rename(STAGE)
    doc.update(process=usage.process(), scope=scope.report())
    print(save(doc, ROOT / "support.json"), doc["seconds"], doc["blocks"], doc["process"], doc["scope"])


if __name__ == "__main__":
    stage()
