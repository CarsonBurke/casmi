"""Issue two immutable TRAIN views. Share six channels with the original pooled encoder."""

from __future__ import annotations

import json
from contextlib import ExitStack
from heapq import heappush, heapreplace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import continuous_spectra as release
from scripts.discovery import energy_moments_issue, panel_spectra, refit_spectra
from scripts.discovery.continuous_spectra import _require, _sha
from scripts.discovery.refit_spectra_features import BASE, BUDGET, _adducts

END = int(BASE[2])


@njit(inline="always")
def _position(x, first, second, width):
    if x < first:
        return x * 50.0
    if x < second:
        return first * 50.0 + (x - first) * 10.0
    return min(width - 1.0, first * 50.0 + (second - first) * 10.0 + x - second)


@njit(inline="always")
def _add(mass, first, second, c, value, values, ids, count):
    pos = _position(mass, first, second, BASE[c + 1] - BASE[c])
    left = int(pos)
    right_weight = pos - left
    i = BASE[c] + left
    if values[i] == 0:
        ids[BASE[c] + count[c]] = i
        count[c] += 1
    values[i] += value * (1.0 - right_weight)
    if right_weight > 0:
        if values[i + 1] == 0:
            ids[BASE[c] + count[c]] = i + 1
            count[c] += 1
        values[i + 1] += value * right_weight


@njit(cache=True)
def _encode(scans, off, mz, power, precursor, charge, old_ptr, old_idx, old_val):
    n = len(scans) - 1
    p = np.zeros(n + 1, np.int64)
    idx = np.empty(n * release.MAX_TOKENS, np.int32)
    val = np.empty(len(idx), np.float32)
    retained = np.ones((n, 2), np.float64)
    occupied = np.zeros((n, 2), np.int64)
    count = np.zeros(2, np.int64)
    ids = np.empty(END, np.int32)
    values = np.zeros(END, np.float64)
    size = 0
    for i in range(n):
        for s in range(scans[i], scans[i + 1]):
            start, end = off[s], off[s + 1]
            total = 0.0
            for k in range(start, end):
                total += power[k]
            scale = 1.0 / np.sqrt(total)
            z = abs(charge[s])
            pmz = precursor[s]
            for k in range(start, end):
                x = mz[k]
                w = np.sqrt(float(power[k])) * scale
                if z == 1 and x > pmz - 0.55:
                    w *= 0.2
                _add(x, 500, 1200, 0, w, values, ids, count)
                loss = (pmz - x) * z
                if loss > 0.55:
                    _add(loss, 250, 600, 1, 0.85 * w, values, ids, count)

        old = old_ptr[i]
        for c in range(2):
            target = 0.0
            while old < old_ptr[i + 1] and old_idx[old] < BASE[c + 1]:
                v = np.float64(old_val[old])
                target += v * v
                old += 1
            if (target > 0) != (count[c] > 0):
                raise ValueError("changed channel support")
            occupied[i, c] = count[c]
            if not count[c]:
                continue
            # Same physical channel budget and lower-bin tie choice as the release.
            keep = [(0.0, np.int64(-1)) for _ in range(0)]
            full = 0.0
            for j in range(count[c]):
                token = ids[BASE[c] + j]
                w = values[token]
                full += w * w
                values[token] = 0
                item = (w, -np.int64(token))
                if len(keep) < BUDGET[c]:
                    heappush(keep, item)
                elif item > keep[0]:
                    heapreplace(keep, item)
            count[c] = 0
            order = [(-neg, w) for w, neg in keep]
            order.sort()
            kept = 0.0
            for _, w in order:
                kept += w * w
            retained[i, c] = kept / full
            factor = np.sqrt(target / kept)
            for token, w in order:
                idx[size] = token
                val[size] = w * factor
                size += 1
        # Copy the other six channels byte-for-byte, preserving the global norm.
        end = size + old_ptr[i + 1] - old
        idx[size:end] = old_idx[old : old_ptr[i + 1]]
        val[size:end] = old_val[old : old_ptr[i + 1]]
        size = end
        p[i + 1] = size
    return p, idx[:size], val[:size], occupied, retained


def encode(batch, original, start):
    n = len(batch.owner_offsets) - 1
    stop = start + n
    offset = original.owner_offsets[start : stop + 1]
    _require(
        n > 0
        and len(offset) == n + 1
        and np.array_equal(original.owners[start:stop], batch.owners)
        and np.array_equal(offset - offset[0], batch.owner_offsets)
        and np.array_equal(original.scan[offset[0] : offset[-1]], batch.scan)
        and np.array_equal(batch.mol_id, np.repeat(batch.owners, np.diff(batch.owner_offsets))),
        "changed physical scan binding",
    )
    charges = _adducts(batch._vocab)[:, 0].astype(np.int32)
    _require(
        batch.adduct_id.min() >= 0
        and batch.adduct_id.max() < len(charges)
        and batch.peak_off.shape == (len(batch) + 1,)
        and batch.peak_off[0] == 0
        and batch.peak_off[-1] == len(batch.mz) == len(batch.intensity)
        and (np.diff(batch.peak_off) > 0).all()
        and batch.precursor_mz.shape == batch.adduct_id.shape == (len(batch),)
        and all(
            np.isfinite(a).all() and (a > 0).all() for a in (batch.mz, batch.precursor_mz, batch.intensity)
        ),
        "invalid physical peaks",
    )
    return _encode(
        batch.owner_offsets,
        batch.peak_off,
        batch.mz,
        batch.intensity,
        batch.precursor_mz,
        charges[batch.adduct_id],
        original.indptr[start : stop + 1],
        original.indices,
        original.values,
    )


class Writer:
    def __init__(self, stack, stage, role, pairs):
        self.role = role
        self.pairs = pairs
        self.root = stage / role
        self.root.mkdir()
        self.files = {k: stack.enter_context((self.root / k).open("xb")) for k in release.TYPES}
        owners, counts = np.unique(pairs[:, 1], return_counts=True)
        self.owners = owners
        self.put("owners", owners)
        self.put("owner_offsets", refit_spectra._offsets(counts))
        self.put("scan", pairs[np.argsort(pairs[:, 1], kind="stable"), 0])
        self.put("indptr", [0])
        self.size = 0
        self.start = 0
        self.occupied = np.empty((len(owners), 2), np.int64)
        self.power = np.empty((len(owners), 2), np.float64)

    def put(self, key, column):
        self.files[key].write(np.ascontiguousarray(column, dtype=release.TYPES[key]))

    def push(self, owners, take, encoded):
        ptr, idx, val, occupied, power = encoded
        stop = self.start + int(np.count_nonzero(take))
        span = slice(self.start, stop)
        _require(np.array_equal(self.owners[span], owners[take]), "unexpected owner")
        lengths = np.diff(ptr)
        keep = np.repeat(take, lengths)
        self.put("indptr", self.size + np.cumsum(lengths[take]))
        self.put("indices", idx[keep])
        self.put("values", val[keep])
        self.occupied[span] = occupied[take]
        self.power[span] = power[take]
        self.size += int(lengths[take].sum())
        self.start = stop

    def seal(self, code):
        _require(self.start == len(self.owners), "incomplete role projection")
        files = {}
        for name, stream in self.files.items():
            stream.flush()
            files[name] = dict(
                bytes=stream.tell(), sha256=_sha(np.memmap(self.root / name, dtype=np.uint8, mode="r"))
            )
        meta = release._header(self.role, _sha(self.pairs), code)
        payload = (json.dumps(dict(**meta, files=files), indent=2, sort_keys=True) + "\n").encode()
        (self.root / "receipt.json").write_bytes(payload)
        return dict(
            sha256=_sha(payload),
            n=self.start,
            scans=len(self.pairs),
            nnz=self.size,
            total_bytes=len(payload) + sum(x["bytes"] for x in files.values()),
            full=(self.occupied >= BUDGET[:2]).mean(0).tolist(),
            truncated=(self.occupied > BUDGET[:2]).mean(0).tolist(),
            retained_power=self.power.mean(0).tolist(),
            retained_power_p10=np.quantile(self.power, 0.1, axis=0).tolist(),
        )


def build(stage, groups, physical, old):
    code = _sha(release.ISSUER.read_bytes())
    with ExitStack() as stack:
        fit, receiver = (Writer(stack, stage, r, groups[r]) for r in ("fit", "receiver"))
        _require(
            not np.intersect1d(fit.owners, receiver.owners).size
            and len(old) == len(fit.owners) + len(receiver.owners),
            "overlapping projections",
        )
        start = 0
        t = process_time()
        for k, batch in enumerate(physical):
            encoded = encode(batch, old, start)
            take = np.isin(batch.owners, fit.owners, assume_unique=True, kind="sort")
            fit.push(batch.owners, take, encoded)
            receiver.push(batch.owners, ~take, encoded)
            start += len(batch.owners)
            if k in (0, 8):
                print(
                    "profile",
                    dict(owners=start, cpu_s=process_time() - t, process=usage.process()),
                    flush=True,
                )
        _require(start == len(old) and code == _sha(release.ISSUER.read_bytes()), "incomplete projection")
        return {w.role: w.seal(code) for w in (fit, receiver)}


def issue():
    root = release.ROOT
    _require(not root.exists() and not root.is_symlink(), "existing release")
    roles = energy_moments_issue.roles()
    with TemporaryDirectory(dir=root.parent, prefix=".continuous-spectra-") as d:
        stage = Path(d)
        result = build(stage, roles, panel_spectra.TrainingSpectra(), refit_spectra.load())
        for role, pairs in roles.items():
            x = release._open(stage / role, result[role]["sha256"], role, release.EXPOSURE[role])
            _require(len(x.row_ids(pairs)) == len(x), "invalid owner assignment")
            del x
        for path in stage.glob("*/*"):
            path.chmod(0o444)
        stage.rename(root)
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    print(json.dumps(dict(result=result, process=usage.process(), scope=scope.report())))
