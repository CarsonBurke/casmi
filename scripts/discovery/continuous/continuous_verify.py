"""Read-only check of the two TRAIN roles against the original pooled measurements."""

import json

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import continuous_spectra, energy_moments_issue, refit_spectra
from scripts.discovery.refit_spectra import _require
from scripts.discovery.refit_spectra_features import BASE


def _energy(ptr, cols, values):
    result = []
    for i in range(2):
        v = values.astype(np.float64)
        v[(cols < BASE[i]) | (cols >= BASE[i + 1])] = 0.0
        result.append(np.add.reduceat(v * v, ptr[:-1]))
    return np.stack(result)


@njit(cache=True)
def _retention(op, oi, ov, nptr, ni):
    """Match sorted supports only within each owner and each fine channel."""
    stats = np.zeros((len(op) - 1, 2, 5), np.float64)
    for r in range(len(op) - 1):
        left, right = op[r], nptr[r]
        for c in range(2):
            end = BASE[c + 1]
            start = right
            while left < op[r + 1] and oi[left] < end:
                while right < nptr[r + 1] and ni[right] < oi[left]:
                    right += 1
                sq = np.float64(ov[left]) ** 2
                stats[r, c, 0] += 1
                stats[r, c, 1] += sq
                if right == nptr[r + 1] or ni[right] != oi[left]:
                    stats[r, c, 2] += 1
                    stats[r, c, 3] += sq
                left += 1
            while right < nptr[r + 1] and ni[right] < end:
                right += 1
            stats[r, c, 4] = right - start
    return stats


def retention(old, new):
    rows = _retention(old.indptr, old.indices, old.values, new.indptr, new.indices)
    out = {}
    for c, name in enumerate(("fragments", "losses")):
        active = rows[:, c, 0] > 0
        count, power, lost, displaced, current = rows[active, c].T
        if not len(count):
            continue
        out[name] = dict(
            n=len(count),
            old=int(count.sum()),
            new=int(current.sum()),
            median=[float(np.median(x)) for x in (count, current)],
            disappeared=int(lost.sum()),
            displaced_fraction=float(lost.sum() / count.sum()),
            power_fraction=float(displaced.sum() / power.sum()),
            mean_displaced=float((lost / count).mean()),
            mean_displaced_power=float((displaced / power).mean()),
            p90_displaced=float(np.quantile(lost / count, 0.90)),
        )
    return out


def compare(new, old):
    _require(
        all(np.array_equal(getattr(new, k), getattr(old, k)) for k in ("owners", "owner_offsets", "scan")),
        "inconsistent physical rows",
    )
    worst = 0.0
    unchanged = 0
    for start in range(0, len(new), 2048):
        fields = []
        for x in (new, old):
            part = x.indptr[start : start + 2049]
            s = slice(part[0], part[-1])
            ptr = part - part[0]
            cols = x.indices[s]
            w = x.values[s]
            mask = cols >= BASE[2]
            fields.append((_energy(ptr, cols, w), np.add.reduceat(mask, ptr[:-1]), cols[mask], w[mask]))
        a, b = fields
        _require(
            all(np.array_equal(left, right) for left, right in zip(a[1:], b[1:], strict=True)),
            "changed nonfine entries",
        )
        worst = max(float(np.max(np.abs(a[0] - b[0]))), worst)
        unchanged += len(a[2])
    _require(worst < 2.0e-6, "fine power mismatch")
    return dict(
        max_abs_channel_error=worst,
        unchanged=unchanged,
        n=len(new),
        scans=len(new.scan),
        nnz=len(new.indices),
        pin=new.sha256,
        support=retention(old, new),
    )


def verify():
    reference = refit_spectra.load()
    pairs = energy_moments_issue.roles()
    return {
        role: compare(reader(), reference.for_fit(pairs[role]))
        for role, reader in (
            ("fit", continuous_spectra.load_fit),
            ("receiver", continuous_spectra.load_receiver),
        )
    }


if __name__ == "__main__":
    with usage.Scope() as scope:
        results = verify()
    print(json.dumps(dict(results=results, process=usage.process(), scope=scope.report())))
