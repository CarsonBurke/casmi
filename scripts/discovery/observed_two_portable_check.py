"""One pass across both complete products panels, checking every acquired isotope route."""

from __future__ import annotations

import json

import numpy as np

from casmi import chem, usage
from scripts.discovery import observed_two_channel as channel
from scripts.discovery import observed_two_channel_issue as issue
from scripts.discovery import observed_two_portable as portable
from scripts.discovery.refit_model_data import digest, require


def _axis(off, positions):
    lengths = np.diff(off)[positions]
    output = np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)]
    return np.repeat(off[positions] - output[:-1], lengths) + np.arange(output[-1], dtype=np.int32)


def _geometry(reference, old, actual, new):
    ids = np.unique(np.r_[np.int32(-1), reference.sid[reference.source.index].ravel()])
    for begin in range(0, len(ids), 16384):
        names = ids[begin : begin + 16384]
        a, b = np.searchsorted(reference.sid, names), np.searchsorted(actual.sid, names)
        for x, y in (
            (reference.sid, actual.sid),
            (reference.sites, actual.sites),
            (reference.whole, actual.whole),
            (old.exposure, new.exposure),
        ):
            require(np.array_equal(x[a], y[b]), "changed native inventory")
        for x, y, cols in (
            (
                reference.cut_off,
                actual.cut_off,
                ((reference.cuts, actual.cuts), (reference.mask, actual.mask)),
            ),
            (old.ring_off, new.ring_off, ((old.ring, new.ring), (old.group, new.group))),
        ):
            require(np.array_equal(np.diff(x)[a], np.diff(y)[b]), "different physical partition")
            u, v = _axis(x, a), _axis(y, b)
            for left, right in cols:
                require(np.array_equal(left[u], right[v]), "different physical boundary")
    return len(ids) - 1


def _bytes(ref, observed, a, b):
    old = slice(ref.off[0], ref.off[-1])
    got = slice(observed.off[a], observed.off[b])
    require(np.array_equal(observed.off[a : b + 1] - observed.off[a], ref.off), "different event CSR")
    require(
        np.array_equal(observed.hits[got], ref.hits[old])
        and np.array_equal(observed.isotope[got], ref.isotope[old]),
        "changed K2 event bytes",
    )


def _isotopes(v, x):
    """Independent dense recomposition after selecting rows with isotope carriers."""
    count, worst = 0, 0
    offset, profiles, _ = channel.modal.channels()
    width = v.index.shape[1]
    carriers = channel.bridge.carriers().astype(np.int32)
    for q in np.flatnonzero(v.heavy.any(axis=1)):
        off = x.off[q * width : (q + 1) * width + 1]
        records = x.hits[off[0] : off[-1]]
        marked = v.heavy[q, records[:, 0]] > 0
        if not marked.any():
            continue
        events = records[marked]
        mol = np.repeat(v.index[q], np.diff(off))[marked]
        isotope = x.isotope[off[0] : off[-1]][marked].astype(np.int32)
        peak = events[:, 0]
        point = v.values[q, peak]
        parent = v.source.values[v.owner[q], peak, 6].astype(np.int32)
        selected = offset[parent] + (v.channel[q, peak] & 15) - 1
        channels = profiles[selected]
        element = channels[:, 4].astype(np.int32)
        total_label = channels[:, 5].astype(np.int32)
        whole = v.whole[mol, 8:].astype(np.int32)
        code = events[:, 1].astype(np.int32)
        mode = code >> 5
        fragment = np.empty_like(whole)
        for side, starts, bonds in ((mode < 2, v.cut_off, v.cuts), (mode >= 2, x.ring_off, x.ring)):
            first = starts[mol[side]]
            left = bonds[first + events[side, 2], 8:].astype(np.int32)
            right = bonds[first + events[side, 3], 8:].astype(np.int32)
            d = mode[side, None]
            fragment[side] = np.where(
                d == 1, whole[side] - left - right, np.where(d == 3, whole[side] - left + right, left - right)
            )
        adduct = carriers[point[:, 6].astype(np.int32)]
        charge = adduct[:, 16]
        k = (code & 16) != 0
        fragment[k] += adduct[k, :16]
        fragment[:, 1] += (code & 15) - 6 + np.where(k, 0, charge)
        lost = whole + adduct[:, :16] - fragment
        idx = np.arange(len(mol))
        require(
            np.all(fragment >= 0)
            and np.all(lost >= 0)
            and np.all(fragment[idx, element] >= isotope)
            and np.all(lost[idx, element] >= total_label - isotope),
            "infeasible marked atom split",
        )
        delta = channels[:, 2]
        part = delta * isotope / total_label
        # Preserve the declared precision boundary. Composition and residual
        # arithmetic are otherwise independent of the sparse matcher.
        observed = (point[:, 0] - part).astype(np.float32)
        complement = (point[:, 1] - (delta - part)).astype(np.float32)
        errors = np.stack(
            (
                observed - (fragment @ chem.ELEMENT_MASSES - charge * chem.ELECTRON),
                complement - lost @ chem.ELEMENT_MASSES,
            ),
            axis=1,
        )
        expected = np.rint(errors * 1e5).clip(-32768, 32767).astype(np.int32)
        actual = events[:, 4:].copy().view("<i2")
        worst = max(worst, int(np.abs(expected - actual).max()))
        count += len(events)
    require(count > 0 and worst <= 1, "inconsistent physical mass ticks")
    return count, worst


def check():
    sources = [issue.resolve.load(role)["products"] for role in issue.ROLES]
    sid = np.concatenate([v.sid[v.source.index] for v in sources])
    values = np.concatenate([v.source.values for v in sources])
    stats = {}
    got, marks = portable.build(channel.raw.ROOT, sid, channel.raw.PIN, values, stats=stats)
    stats.update(
        builder=digest(portable.__file__),
        verifier=digest(__file__),
        owners=len(sid),
        positions=int(np.count_nonzero(sid >= 0)),
    )
    print("built", stats, flush=True)
    q = raw = 0
    for role, v in zip(issue.ROLES, sources, strict=True):
        out = channel.load(role, "products", v)
        part = slice(q, q + len(v.index))
        old = got.position[part]
        require(
            np.array_equal(got.owner[part] - raw, v.owner)
            and np.array_equal(np.where(old >= 0, old - raw * sid.shape[1], -1), v.position)
            and np.array_equal(got.sid[got.index[part]], v.sid[v.index]),
            "different virtual order",
        )
        for name in ("channel", "heavy", "values"):
            require(np.array_equal(getattr(got, name)[part], getattr(v, name)), "different acquisition")
        a, b = q * sid.shape[1], (q + len(v.index)) * sid.shape[1]
        start = got.hit_off[a]
        end = got.hit_off[b]
        require(
            np.array_equal(got.hit_off[a : b + 1] - start, v.hit_off)
            and np.array_equal(got.hits[start:end], v.hits)
            and np.array_equal(got.isotope[start:end], v.isotope),
            "different K1 witnesses",
        )
        _bytes(out, marks, a, b)
        n = _geometry(v, out, got, marks)
        count, error = _isotopes(v, out)
        stats[role] = dict(
            pin=out.sha256,
            physical=n,
            isotope_events=count,
            max_ticks=error,
            k1=len(v.hits),
            k2=len(out.hits),
        )
        print("verified", role, stats[role], flush=True)
        q += len(v.index)
        raw += len(v.source.index)
        del out
    require(q == len(got.index) and raw == len(sid), "unexpected trailing owners")
    return stats


if __name__ == "__main__":
    with usage.Scope() as scope:
        info = check()
    print(json.dumps(dict(**info, process=usage.process(), scope=scope.report()), allow_nan=False))
