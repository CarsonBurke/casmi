"""Compare signed sparse and ion features on matched raw owner projections."""

from __future__ import annotations

from time import process_time

import numpy as np
from numba import njit

from scripts.discovery import raw_measurement_views as views
from scripts.discovery import refit_spectra_features as sparse
from scripts.discovery import rel_ions_encode as ions
from scripts.discovery.prospective_frame import require


@njit(cache=True)
def _tuples(values):
    # Exact scan identity plus exact positive float32 mass. Preserve
    # multiplicity for equal masses and exclude padding without tolerance.
    n = len(values)
    keys = np.empty(n, np.int64)
    for i in range(n):
        if values[i, 0] <= 0:
            n = i
            break
        keys[i] = np.int64(values[i, 5]) * 4294967296 + np.float32(values[i, 0]).view(np.uint32)
    return np.sort(keys[:n])


@njit(cache=True)
def overlap(old, new, controls, issued, owners):
    a, v, z = controls
    b, w, t = issued
    counts = np.empty((len(owners), 8), np.float64)
    for j, i in enumerate(owners):
        original = _tuples(old[i])
        updated = _tuples(new[j])
        x = y = common = 0
        while x < len(original) and y < len(updated):
            if original[x] < updated[y]:
                x += 1
            elif updated[y] < original[x]:
                y += 1
            else:
                x += 1
                y += 1
                common += 1
        p = a[i]
        q = b[j]
        dot = 0.0
        hits = 0
        while p < a[i + 1] and q < b[j + 1]:
            if v[p] < w[q]:
                p += 1
            elif w[q] < v[p]:
                q += 1
            else:
                dot += np.float64(z[p]) * np.float64(t[q])
                hits += 1
                p += 1
                q += 1
        norm_a = norm_b = 0.0
        for k in range(a[i], a[i + 1]):
            norm_a += np.float64(z[k]) ** 2
        for k in range(b[j], b[j + 1]):
            norm_b += np.float64(t[k]) ** 2
        counts[j, 0] = len(original)
        counts[j, 1] = len(updated)
        counts[j, 2] = common
        counts[j, 3] = a[i + 1] - a[i]
        counts[j, 4] = b[j + 1] - b[j]
        counts[j, 5] = hits
        counts[j, 6] = dot / np.sqrt(norm_a * norm_b)
        counts[j, 7] = old[i, 0, 0] != new[j, 0, 0] or old[i, 0, 5] != new[j, 0, 5]
    return counts


def compare(batch, overlay, original):
    require(np.array_equal(original.owners, batch.owners), "unmatched acquisition axis")
    controls = original.indptr, original.indices, original.values
    n = len(original.owners)
    counts = np.ones((n, 8), np.float64)
    counts[:, :3] = (original.peaks[:, :, 0] > 0).sum(1)[:, None]
    counts[:, 3:6] = np.diff(original.indptr)[:, None]
    counts[:, 7] = 0
    changed = np.flatnonzero(np.logical_or.reduceat(overlay.location >= 0, batch.owner_offsets[:-1]))
    stats = {}
    since = process_time()
    first = None
    for lo in range(0, len(changed), 512):
        current = changed[lo : lo + 512]
        raw = views.gather(batch, overlay, current)
        measured = sparse.encode(raw)
        peaks = ions.encode(raw)
        require(np.array_equal(peaks.owners, original.owners[current]), "changed owner ordering")
        counts[current] = overlap(original.peaks, peaks.values, controls, measured, current)
        if lo == 0:
            first = process_time()
            stats.update(first_cpu=first - since)
        elif lo + 512 >= len(changed) // 32 and "sample" not in stats:
            stats.update(sample=lo, sample_cpu=process_time() - first)
            print("Support profile", stats, flush=True)
    require(
        np.isfinite(counts).all()
        and (counts[:, 6] <= 1.0000001).all()
        and (counts[:, 0] <= counts[:, 1]).all(),
        "inconsistent support readings",
    )
    return counts, dict(**stats, cpu=process_time() - since, edited_owners=len(changed))


def summarize(counts):
    if not len(counts):
        return {"owners": 0}
    old, new, common, left, right, both, cosine, lead = counts.T
    lost = old - common
    added = new - common
    drop = left - both
    return dict(
        owners=len(old),
        lost_tokens=int(lost.sum()),
        new_tokens=int(added.sum()),
        token_positions=int(old.sum()),
        changed_leading=int(lead.sum()),
        token_identity_changed=int(((lost + added) > 0).sum()),
        token_loss_above_quarter=int((lost > old / 4).sum()),
        new_tokens_above_quarter=int((added > new / 4).sum()),
        sparse_retention=float(both.sum() / left.sum()),
        sparse_jaccard=float((both / (left + right - both)).mean()),
        sparse_support_changed=int(((drop > 0) | (right > both)).sum()),
        sparse_cosine_mean=float(cosine.mean()),
        sparse_cosine_05_50_95=np.quantile(cosine, [0.05, 0.50, 0.95]).tolist(),
        sparse_cosine_below95=int((cosine < 0.95).sum()),
    )
