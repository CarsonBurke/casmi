"""Recover low-amplitude repeated ions and signed changes without weakening the raw input."""

import json
from contextlib import ExitStack
from heapq import heappush, heapreplace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import continuous_spectra_issue, energy_moments_issue, panel_spectra, refit_spectra
from scripts.discovery import recurrence_spectra as release
from scripts.discovery.recurrence_spectra import _require, _sha
from scripts.discovery.refit_spectra_features import BASE, _adducts, _fine

FINE = int(BASE[2])
NOM = 1024
EXTRA = 4 * NOM
RAW = refit_spectra.WIDTH


def coefficients(batch, ions):
    """Equal adduct probability, then equal scan probability for that adduct."""
    ce, _, _ = energy_moments_issue.coefficients(batch)
    order = np.lexsort((batch.adduct_id, batch.mol_id))
    a = batch.adduct_id[order]
    m = batch.mol_id[order]
    begin = np.flatnonzero(np.r_[True, (a[1:] != a[:-1]) | (m[1:] != m[:-1])])
    size = np.diff(np.r_[begin, len(order)])
    group = np.flatnonzero(np.r_[True, np.diff(m[begin]) != 0])
    count = np.diff(np.r_[group, len(begin)])
    shift = -ions[a[begin], 1]
    center = shift - np.repeat(np.add.reduceat(shift, group) / count, count)
    norm = np.repeat(np.add.reduceat(abs(center), group), count)
    p = np.empty(len(a))
    delta = np.empty(len(a))
    p[order] = np.repeat(1.0 / (np.repeat(count, count) * size), size)
    delta[order] = np.repeat(center / np.where(norm == 0, 1, norm) / size, size)
    return p, ce, delta


@njit(inline="always")
def _keep(heap, limit, token, w):
    if w == 0 or not limit:
        return
    item = (abs(w), -np.int64(token), w)
    if len(heap) < limit:
        heappush(heap, item)
    elif item > heap[0]:
        heapreplace(heap, item)


@njit(inline="always")
def _accumulate(state, n, s, p, c, d, token, nom, w):
    touched, last, seen, mass, repeat, frequency, moment, total = state
    if last[token] != s:
        if not seen[token]:
            touched[n] = token
            n += 1
        last[token] = s
        seen[token] += 1
        frequency[token] += p
    mass[token] += p * w
    repeat[token] += p * p * w
    moment[nom] += c * w
    moment[nom + 2 * NOM] += d * w
    total[nom] += abs(c) * w
    total[nom + 2 * NOM] += abs(d) * w
    return n


@njit(cache=True)
def _encode(scans, off, mz, intensity, pmz, charge, prob, energy, delta, old_ptr, old_idx, old_val):
    rows = len(scans) - 1
    ptr = np.zeros(rows + 1, np.int64)
    idx = np.empty(rows * release.MAX_TOKENS, np.int32)
    values = np.empty(len(idx), np.float32)
    stats = np.zeros((rows, 8), np.float64)
    seen = np.zeros(FINE, np.int32)
    last = np.full(FINE, -1, np.int64)
    used = np.empty(FINE, np.int32)
    existing = np.zeros(FINE, np.bool_)
    mass = np.zeros(FINE)
    repeat = np.zeros(FINE)
    frequency = np.zeros(FINE)
    moment = np.zeros(EXTRA)
    total = np.zeros(EXTRA)
    state = used, last, seen, mass, repeat, frequency, moment, total
    size = 0
    for i in range(rows):
        lo, hi = old_ptr[i], old_ptr[i + 1]
        room = release.MAX_TOKENS - (hi - lo)
        keep = [(0.0, np.int64(-1), 0.0) for _ in range(0)]
        n = 0
        power = np.zeros(4)
        for j in range(lo, hi):
            token = old_idx[j]
            if token < FINE:
                existing[token] = True
            if token < BASE[4]:
                k = int(token >= BASE[1]) + int(token >= BASE[2]) + int(token >= BASE[3])
                power[k] += np.float64(old_val[j]) ** 2
        pair = 1.0
        for s in range(scans[i], scans[i + 1]):
            p, c, d = prob[s], energy[s], delta[s]
            pair -= p * p
            z = abs(charge[s])
            a, b = off[s], off[s + 1]
            tic = 0.0
            for r in range(a, b):
                tic += np.float64(intensity[r])
            scale = 1.0 / np.sqrt(tic)
            for r in range(a, b):
                x = mz[r]
                w = np.sqrt(np.float64(intensity[r])) * scale
                if z == 1 and x > pmz[s] - 0.55:
                    w *= 0.2
                token = _fine(x, 500, 1200, 32768)
                n = _accumulate(state, n, s, p, c, d, token, min(NOM - 1, int(x + 0.5)), w)
                y = (pmz[s] - x) * z
                if y > 0.55:
                    token = BASE[1] + _fine(y, 250, 600, 16384)
                    n = _accumulate(state, n, s, p, c, d, token, NOM + min(NOM - 1, int(y + 0.5)), 0.85 * w)
        # Use total expected abundance as a scale. The expectation against
        # a different scan cannot exceed its marginal under the same draw.
        norm = np.zeros(2)
        for k in range(n):
            t = used[k]
            norm[int(t >= BASE[1])] += mass[t] - repeat[t]
        for k in range(n):
            t = used[k]
            g = int(t >= BASE[1])
            if seen[t] >= 2 and not existing[t] and pair > 0:
                # Divide two conditional expectations. The common probability
                # of sampling distinct scans cancels.
                cross = mass[t] * frequency[t] - repeat[t]
                w = np.sqrt(power[g] * cross / norm[g])
                stats[i, 0] += 1
                _keep(keep, room, t, w)
            seen[t] = 0
            existing[t] = False
            mass[t] = 0
            repeat[t] = 0
            frequency[t] = 0
        for k in range(4):
            sq = 0.0
            for t in range(k * NOM, (k + 1) * NOM):
                sq += total[t] * total[t]
            if sq:
                factor = np.sqrt(power[2 + k % 2] / sq)
                for t in range(k * NOM, (k + 1) * NOM):
                    w = moment[t] * factor
                    if w:
                        stats[i, 1 + k // 2] += 1
                        _keep(keep, room, RAW + t, w)
                    moment[t] = total[t] = 0.0
        order = [(-neg, w) for _, neg, w in keep]
        order.sort()
        end = lo
        for t, w in order:
            while end < hi and old_idx[end] < t:
                idx[size], values[size] = old_idx[end], old_val[end]
                end += 1
                size += 1
            if end < hi and old_idx[end] == t:
                raise ValueError("overwriting a retained coordinate")
            k = 0 if t < RAW else 1 + int(t >= RAW + 2 * NOM)
            stats[i, 3 + k] += 1
            stats[i, 6] += w * w
            idx[size], values[size] = t, w
            size += 1
        while end < hi:
            idx[size], values[size] = old_idx[end], old_val[end]
            end += 1
            size += 1
        stats[i, 7] = size - ptr[i]
        ptr[i + 1] = size
    return ptr, idx[:size], values[:size], stats


def encode(batch, original, start):
    n = len(batch.owners)
    end = start + n
    offsets = original.owner_offsets[start : end + 1]
    ions = _adducts(batch._vocab)
    _require(
        n
        and len(offsets) == n + 1
        and np.array_equal(batch.owners, original.owners[start:end])
        and np.array_equal(offsets - offsets[0], batch.owner_offsets)
        and np.array_equal(batch.scan, original.scan[offsets[0] : offsets[-1]])
        and np.array_equal(batch.mol_id, np.repeat(batch.owners, np.diff(batch.owner_offsets)))
        and batch.peak_off[0] == 0
        and batch.peak_off[-1] == len(batch.mz) == len(batch.intensity)
        and len(batch.peak_off) == len(batch) + 1
        and (np.diff(batch.peak_off) > 0).all()
        and batch.adduct_id.min() >= 0
        and batch.adduct_id.max() < len(ions)
        and batch.adduct_id.shape == batch.precursor_mz.shape == (len(batch),)
        and batch.ce.shape == (len(batch), 6)
        and not np.isinf(batch.ce).any()
        and all(
            (x > 0).all() and np.isfinite(x).all() for x in (batch.intensity, batch.mz, batch.precursor_mz)
        ),
        "changed measurement or role",
    )
    return _encode(
        batch.owner_offsets,
        batch.peak_off,
        batch.mz,
        batch.intensity,
        batch.precursor_mz,
        ions[batch.adduct_id, 0].astype(np.int32),
        *coefficients(batch, ions),
        original.indptr[start : end + 1],
        original.indices,
        original.values,
    )


class Writer(continuous_spectra_issue.Writer):
    def __init__(self, stack, stage, role, rows):
        super().__init__(stack, stage, role, rows)
        self.stats = np.empty((len(self.owners), 8))

    def append(self, owners, take, encoded):
        p, idx, val, stats = encoded
        end = self.start + int(take.sum())
        self.stats[self.start : end] = stats[take]
        self.push(owners, take, (p, idx, val, stats[:, :2], stats[:, 3:5]))

    def freeze(self, code):
        _require(self.start == len(self.owners), "incomplete role")
        files = {}
        for k, f in self.files.items():
            f.flush()
            files[k] = dict(bytes=f.tell(), sha256=_sha(np.memmap(self.root / k, mode="r", dtype=np.uint8)))
        receipt = dict(**release.header(self.role, code), files=files)
        payload = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
        (self.root / "receipt.json").write_bytes(payload)
        return dict(
            sha256=_sha(payload),
            bytes=len(payload) + sum(f["bytes"] for f in files.values()),
            n=self.start,
            nnz=self.size,
            counts=self.stats[:, :6].sum(0).astype(int).tolist(),
            owners=(self.stats[:, :6] > 0).sum(0).tolist(),
            power=self.stats[:, 6].mean(),
            max_tokens=int(self.stats[:, 7].max()),
        )


def build(stage, groups, batches, old):
    code = _sha(release.ISSUER.read_bytes())
    with ExitStack() as stack:
        fit, receiver = (Writer(stack, stage, k, groups[k]) for k in ("fit", "receiver"))
        _require(
            not np.intersect1d(fit.owners, receiver.owners).size
            and len(fit.owners) + len(receiver.owners) == len(old),
            "overlap between roles",
        )
        start = 0
        t = process_time()
        for i, batch in enumerate(batches):
            result = encode(batch, old, start)
            take = np.isin(batch.owners, fit.owners, assume_unique=True, kind="sort")
            fit.append(batch.owners, take, result)
            receiver.append(batch.owners, ~take, result)
            start += len(take)
            if i in (0, 8):
                print(dict(owners=start, cpu_s=process_time() - t, usage=usage.process()), flush=True)
        _require(start == len(old) and code == _sha(release.ISSUER.read_bytes()), "incomplete publication")
        return {w.role: w.freeze(code) for w in (fit, receiver)}


def issue():
    root = release.ROOT
    _require(not root.exists() and not root.is_symlink(), "existing release")
    groups = energy_moments_issue.roles()
    with TemporaryDirectory(dir=root.parent, prefix=".recurrence-") as path:
        stage = Path(path)
        result = build(stage, groups, panel_spectra.TrainingSpectra(), refit_spectra.load())
        for role, pairs in groups.items():
            x = release._open(stage / role, result[role]["sha256"], role)
            _require(len(x.row_ids(pairs)) == len(x), "incomplete scans")
            del x
        for f in stage.glob("*/*"):
            f.chmod(0o444)
        stage.rename(root)
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    print(json.dumps(dict(result=result, usage=usage.process(), scope=scope.report())))
