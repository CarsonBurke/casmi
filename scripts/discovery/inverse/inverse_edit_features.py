"""Move the observed contributions to Structure's signed bins through a neutral edit."""

from __future__ import annotations

import numpy as np
from numba import njit

from scripts.discovery.refit_spectra_features import BASE, WIDTH, _fine

ARMS = ("identity", "precursor", "product", "loss", "transport", "phase")
VIEWS = len(ARMS) - 1
# Records keep the measured m/z and charge instead of using the bin midpoint.
EVENT = np.dtype([("slot", "<i4"), ("charge", "<i4"), ("x", "<f8"), ("parent", "<f8"), ("weight", "<f8")])


@njit(inline="always")
def _add(events, total, n, mapping, token, z, x, p, w):
    t = mapping[token]
    if t < 0:
        return n
    events[n]["slot"] = t
    events[n]["charge"] = z
    events[n]["x"] = x
    events[n]["parent"] = p
    events[n]["weight"] = w
    total[t] += w
    return n + 1


@njit(inline="always")
def _mass(x):
    key = int(x * 10 + 0.5) if x < 700 else 7000 + int((x - 700) * 2 + 0.5)
    return BASE[4] + min(8191, max(0, key))


@njit(cache=True, nogil=True)
def occurrences(scans, offsets, pmz, adduct, ions, mz, power, ptr, idx, val):
    """Recover the exact relative contribution of each occurrence to each admitted bin."""
    events = np.empty(7 * len(mz) + len(pmz), EVENT)
    out = np.zeros(len(scans), np.int64)
    mapping = np.full(WIDTH, -1, np.int32)
    total = np.zeros(len(idx), np.float64)
    n = 0
    error = 0.0
    for q in range(len(scans) - 1):
        for i in range(ptr[q], ptr[q + 1]):
            mapping[idx[i]] = i
        for s in range(scans[q], scans[q + 1]):
            p = pmz[s]
            ion = adduct[s]
            z = abs(int(ions[ion, 0]))
            polarity = 896 if ions[ion, 0] > 0 else 0
            mol = p * z + ions[ion, 1]
            n = _add(events, total, n, mapping, _mass(mol), z, mol, p, 0.32)
            lo, hi = offsets[s], offsets[s + 1]
            energy = 0.0
            for i in range(lo, hi):
                energy += power[i]
            scale = 1.0 / np.sqrt(energy)
            j = k = lo
            for i in range(lo, hi):
                x = mz[i]
                w = np.sqrt(float(power[i])) * scale
                if z == 1 and x > p - 0.55:
                    w *= 0.2
                nominal = min(2047, int(x + 0.5))
                n = _add(events, total, n, mapping, _fine(x, 500, 1200, 32768), z, x, p, w)
                n = _add(events, total, n, mapping, BASE[2] + nominal, z, x, p, 0.55 * w)
                n = _add(events, total, n, mapping, BASE[6] + polarity + min(895, nominal), z, x, p, 0.45 * w)
                loss = (p - x) * z
                if loss > 0.55:
                    n = _add(
                        events, total, n, mapping, BASE[1] + _fine(loss, 250, 600, 16384), z, x, p, 0.85 * w
                    )
                    n = _add(
                        events, total, n, mapping, BASE[3] + min(2047, int(loss + 0.5)), z, x, p, 0.45 * w
                    )
                tol = max(0.003, 0.00001 * x)
                while j < hi and mz[j] < x + 1.003355 - tol:
                    j += 1
                while k < hi and mz[k] < x + 1.99705 - tol:
                    k += 1
                if j < hi and mz[j] <= x + 1.003355 + tol:
                    y = min(w, np.sqrt(float(power[j])) * scale)
                    n = _add(events, total, n, mapping, BASE[5] + min(nominal, 1023), z, x, p, 0.5 * y)
                if k < hi and mz[k] <= x + 1.99705 + tol:
                    y = min(w, np.sqrt(float(power[k])) * scale)
                    n = _add(events, total, n, mapping, BASE[5] + 1024 + min(nominal, 1023), z, x, p, 0.7 * y)
        out[q + 1] = n
        raw = signed = 0.0
        for t in range(ptr[q], ptr[q + 1]):
            mapping[idx[t]] = -1
            if idx[t] < BASE[7]:
                if total[t] <= 0:
                    raise ValueError("unattributed measurement")
                signed += np.float64(val[t]) ** 2
                raw += total[t] ** 2
        if raw <= 0:
            raise ValueError("empty measurement")
        ratio = np.sqrt(signed / raw)
        for t in range(ptr[q], ptr[q + 1]):
            if idx[t] < BASE[7]:
                error = max(error, abs(total[t] * ratio / val[t] - 1.0))
        for t in range(out[q], n):
            j = events[t]["slot"]
            events[t]["weight"] *= val[j] / total[j]
    if error >= 5e-7:
        raise ValueError("different measured or signed feature")
    return out, events[:n], error


@njit(inline="always")
def _loss(token):
    return BASE[1] <= token < BASE[2] or BASE[3] <= token < BASE[4]


@njit(inline="always")
def _address(token, product, loss):
    if _loss(token):
        if loss <= 0.55:
            return -1
        if token < BASE[2]:
            return BASE[1] + _fine(loss, 250, 600, 16384)
        return BASE[3] + min(2047, int(loss + 0.5))
    if product <= 0:
        return -1
    if token < BASE[1]:
        return _fine(product, 500, 1200, 32768)
    nominal = int(product + 0.5)
    if token < BASE[3]:
        return BASE[2] + min(nominal, 2047)
    if token < BASE[6]:
        return BASE[5] + (1024 if token >= BASE[5] + 1024 else 0) + min(1023, nominal)
    return BASE[6] + (896 if token >= BASE[6] + 896 else 0) + min(895, nominal)


@njit(inline="always")
def _split(x, p, z, d):
    """Probability the edited atom is in the product under the two-branch approximation."""
    if x - d / z <= 0:
        return 0.0
    if (p - x) * z - d <= 0.55:
        return 1.0
    return min(x / p, 1.0)


@njit(inline="always")
def _visit(seen, active, used, j):
    if not seen[j]:
        active[used] = j
        seen[j] = True
        used += 1
    return used


@njit(inline="always")
def _pack(token, w):
    """A 16-bit address and the original gather's round-to-nearest-even BF16."""
    u = np.float32(w).view(np.uint32)
    return np.uint32(((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000) | token)


@njit(cache=True, nogil=True)
def _allocate(coeff, active, seen, events, ids, values, ptr, q, d):
    used = 0
    for i in range(ptr[q], ptr[q + 1]):
        original = ids[i]
        if BASE[4] <= original < BASE[5]:
            continue
        v = values[i]
        used = _visit(seen, active, used, original)
        if original >= BASE[7]:
            for k in range(VIEWS):
                coeff[original, k] = v
        else:
            coeff[original, 0] = v
            coeff[original, 2 if _loss(original) else 1] = v
    for i in range(len(events)):
        event = events[i]
        key = ids[event["slot"]]
        w = event["weight"]
        x = event["x"]
        if BASE[4] <= key < BASE[5]:
            pos = _mass(x - d)
            used = _visit(seen, active, used, pos)
            for k in range(VIEWS):
                coeff[pos, k] += w
            continue
        p = event["parent"]
        z = event["charge"]
        loss = (p - x) * z
        prob = _split(x, p, z, d)
        if _loss(key):
            prob = 1.0 - prob
        dest = _address(key, x - d / z, loss - d)
        null = _address(key, x + d / z, loss + d)
        if dest >= 0:
            used = _visit(seen, active, used, dest)
            coeff[dest, 1 if _loss(key) else 2] += w
            coeff[dest, 3] += w * prob
        elif prob != 0:
            raise ValueError("impossible edit mass")
        if null < 0:
            null = key
        used = _visit(seen, active, used, null)
        coeff[null, 4] += w * prob
        coeff[key, 3] += w * (1 - prob)
        coeff[key, 4] += w * (1 - prob)
    return used


@njit(cache=True, nogil=True)
def transport(begin, end, keyptr, shift, owner, events, ptr, idx, val, limit):
    """Emit each owner once, followed by five views for each requested signed displacement."""
    rows = end - begin + VIEWS * (keyptr[end] - keyptr[begin])
    output = np.empty(rows * limit, np.uint32)
    active = np.empty(WIDTH, np.int32)
    seen = np.zeros(WIDTH, np.bool_)
    coeff = np.zeros((WIDTH, VIEWS), np.float64)
    norm = np.empty(VIEWS, np.float64)
    result = np.zeros(rows + 1, np.int64)
    m = t = 0
    for q in range(begin, end):
        if t + ptr[q + 1] - ptr[q] > len(output):
            raise BufferError("short identity workspace")
        for i in range(ptr[q], ptr[q + 1]):
            output[t] = _pack(idx[i], val[i])
            t += 1
        m += 1
        result[m] = t
        for j in range(keyptr[q], keyptr[q + 1]):
            used = _allocate(coeff, active, seen, events[owner[q] : owner[q + 1]], idx, val, ptr, q, shift[j])
            if t + used * VIEWS > len(output):
                raise BufferError("short edit workspace")
            for k in range(VIEWS):
                norm[k] = 0.0
            for i in range(used):
                item = active[i]
                for k in range(VIEWS):
                    norm[k] += coeff[item, k] ** 2
            for k in range(VIEWS):
                if norm[k] <= 0:
                    raise ValueError("empty operator input")
                scale = 1 / np.sqrt(norm[k])
                for i in range(used):
                    item = active[i]
                    if coeff[item, k] > 0:
                        output[t] = _pack(item, coeff[item, k] * scale)
                        t += 1
                m += 1
                result[m] = t
            for i in range(used):
                item = active[i]
                seen[item] = False
                for k in range(VIEWS):
                    coeff[item, k] = 0.0
    if m != rows or not t:
        raise ValueError("incomplete activation")
    return result, output[:t]
