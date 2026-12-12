"""Find information lost by pooled mass bins in the signed 96-ion FIT panel."""

import json

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import fit_projection, refit_spectra_features, rel_ions
from scripts.discovery.refit_model_data import require

fine = refit_spectra_features._fine


@njit(cache=True)
def audit(values, indptr, indices, peer):
    # Every measured m/z carries a single fine cell. Compare the geometry of
    # the 96-vectors inside the very same coarse coordinate before binning.
    n = len(values)
    outcome = np.zeros((n, 8), dtype=np.int32)
    seen = np.full(32768, -1)
    mark = np.full(32768, -1)
    lo = np.empty(32768)
    hi = np.empty(32768)
    for i in range(n):
        for cell in indices[indptr[i] : indptr[i + 1]]:
            if cell < 32768:
                seen[cell] = i
        for row in values[i]:
            mz = float(row[0])
            if mz <= 0:
                continue
            cell = fine(mz, 500, 1200, 32768)
            outcome[i, 0] += 1
            outcome[i, 1] += int(seen[cell] != i)
            outcome[i, 2] += int(mz >= 500)
            if mark[cell] != i:
                mark[cell] = i
                lo[cell] = hi[cell] = mz
            else:
                previous = hi[cell] - lo[cell]
                lo[cell] = min(mz, lo[cell])
                hi[cell] = max(mz, hi[cell])
                if previous < 0.010 and hi[cell] - lo[cell] >= 0.010:
                    outcome[i, 3] += 1
                    outcome[i, 4] += int(mz >= 500)
        if peer[i] == i:
            continue
        # Within formula, require two owners to share a non-intact m/z cell.
        for row in values[peer[i]]:
            mz = float(row[0])
            if mz <= 0 or abs(float(row[1])) < 0.55:
                continue
            cell = fine(mz, 500, 1200, 32768)
            if mark[cell] != i:
                continue
            outcome[i, 5] += 1
            if mz < lo[cell] - 0.010 or mz > hi[cell] + 0.010:
                outcome[i, 6] += 1
                outcome[i, 7] += int(mz >= 500)
    return outcome


def compare(x, ions):
    require(np.array_equal(x.spectra.owners, ions.owners), "owner order")
    u = np.argsort(x.groups, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(x.groups[u])) + 1]
    nxt = np.roll(u, -1)
    nxt[np.r_[starts[1:], len(u)] - 1] = u[starts]
    peer = np.empty_like(u)
    peer[u] = nxt
    require(np.array_equal(x.groups[peer], x.groups), "wrong formula")
    a = audit(ions.values, x.spectra.indptr, x.spectra.indices, peer)
    require(a[:, 0].sum() == ions.valid.sum() and (a[:, 6] <= a[:, 5]).all(), "bad scan counts")
    report = dict(
        n=len(a),
        totals=a.sum(0).tolist(),
        owners=(a > 0).sum(0).tolist(),
        missing_or_collision=int(((a[:, 1] + a[:, 3]) > 0).sum()),
        peer_owners=int((peer != np.arange(len(a))).sum()),
    )
    # Compare directed measurements in overlapping cells. Drawings may repeat
    # as another receiver's peer. Rates are descriptive only.
    bits = x.bits.view("<u8")
    size = np.bitwise_count(bits).sum(1)
    overlap = np.empty(len(bits), dtype=np.float64)
    for start in range(0, len(bits), 4096):
        sl = slice(start, start + 4096)
        overlap[sl] = np.bitwise_count(bits[sl] & bits[peer[sl]]).sum(1)
    tan = overlap / (size + size[peer] - overlap)
    reports = {}
    for lo, hi in ((1, 4), (4, 16), (16, 40), (40, 97)):
        active = (a[:, 5] >= lo) & (a[:, 5] < hi)
        reports[lo] = {}
        for key, m in (("aligned", a[:, 6] == 0), ("different", a[:, 6] > 0)):
            selected = active & m
            if selected.any():
                reports[lo][key] = dict(n=int(selected.sum()), tan=float(tan[selected].mean()))
    report.update(same_formula=reports)
    return report


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = compare(fit_projection.load(), rel_ions.load_fit())
    print(json.dumps(report, allow_nan=False), usage.process(), scope.report())
