"""Sign sparse products-menu increments without reissuing either physical inventory."""

from __future__ import annotations

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import observed_ion_pages as pages
from scripts.discovery import observed_ion_pages_profile as profile
from scripts.discovery import observed_ion_tail as tail
from scripts.discovery import observed_ion_tail_issue as observations
from scripts.discovery import observed_ion_tail_release as release
from scripts.discovery import observed_two_channel_issue as physical
from scripts.discovery import observed_two_channel_release
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = observations.ROOT.parent / "increment"
BLOCK = 64


def binding():
    return dict(
        schema="casmi.observed.products.tail.1",
        occurrences=release.PIN,
        physical=observed_two_channel_release.PIN,
        menu=physical.MENUS["products"],
        roles=list(observations.RAW),
        issuer=data.digest(__file__),
        sources={m.__name__: data.digest(m.__file__) for m in (tail, observations, profile, pages, physical)},
        allow_promotion=False,
    )


def axes(v, two, role):
    require(
        two.bridge == v.sha256 and two.menu == v.menu and two.sha256 == observed_two_channel_release.PIN,
        "mismatched products graph",
    )
    return dict(
        first=physical._axes(v, role, "products"),
        second={k: data.sha(getattr(two, k)) for k in physical.GEOMETRY},
    )


def records(v, x, axis):
    """Represent partner direction by (original occurrence, absolute local mark)."""
    flat = np.full(len(x.flags), -1, np.int32)
    owner, peak = np.nonzero(x.retained >= 0)
    flat[x.retained[owner, peak]] = peak
    flat[x.extra] = (
        96 + np.arange(len(x.extra), dtype=np.int32) - np.repeat(x.offsets[:-1], np.diff(x.offsets))
    )
    require(np.all(flat >= 0), "unmapped physical occurrence")
    h = axis.occurrences[axis.page]
    out = dict(index=axis.index, origin=axis.origin, ordinal=axis.ordinal, channel=axis.channel)
    for name, ids in (("", h), ("base_", x.retained[v.owner])):
        active = ids >= 0
        out[name + "occurrences"] = ids
        out[name + "flags"] = np.where(active, x.flags[ids], 0)
        partner = np.where(active, x.partner[ids], -1)
        out[name + "partner"] = partner
        out[name + "peer"] = np.where(partner >= 0, flat[partner], -1)
    return out


@njit(cache=True, nogil=True)
def _coverage(index, flags, off, first, spans, second):
    # For each page, count measured slot-peaks once at the union of all
    # assignments, stratified by recurrence and retained counterparts.
    stats = np.zeros((len(index), 4, 4), np.int64)
    mode = np.zeros(96, np.uint8)
    for slot, mol in enumerate(index.ravel()):
        if not mol:
            if off[slot + 1] != off[slot] or spans[slot + 1] != spans[slot]:
                raise ValueError("events on padded candidate")
            continue
        q = slot // index.shape[1]
        mode[:] = 0
        for i in range(off[slot], off[slot + 1]):
            mode[first[i, 0]] |= 1
        for i in range(spans[slot], spans[slot + 1]):
            mode[second[i, 0]] |= 2
        for i in range(96):
            kind = mode[i]
            tag = flags[q, i]
            stats[q, 0, kind] += 1
            stats[q, 1, kind] += bool(tag & tail.REPEAT)
            stats[q, 2, kind] += bool(tag & tail.RETAINED_PARTNER)
            stats[q, 3, kind] += bool(tag & tail.CE_REPEAT)
    return stats


def _parts(v, two, axis, metadata):
    def block(s):
        first, second = pages.events(v, two, axis, s)
        for span, hits, label in (first, second):
            require(
                span[0] == 0
                and span[-1] == len(hits) == len(label)
                and np.all(span[1:] >= span[:-1])
                and np.all(hits[:, 0] < 96),
                "invalid event shape",
            )
        counts = _coverage(axis.index[s], metadata["flags"][s], first[0], first[1], second[0], second[1])
        seen = (metadata["occurrences"][s] >= 0).sum(1)
        valid = (axis.index[s] > 0).sum(1)
        counts[:, 0, 0] -= (96 - seen) * valid
        require(np.all(counts >= 0) and np.array_equal(counts[:, 0].sum(1), seen * valid), "invalid coverage")
        return s, first, second, counts

    workers = min(4, grant())
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for a in range(0, len(axis.origin), BLOCK):
            s = slice(a, min(a + BLOCK, len(axis.origin)))
            pending.append(pool.submit(block, s))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        for task in pending:
            yield task.result()


def layout(v, n, k, a, b):
    out = dict(
        index=("<i4", (n, k)),
        origin=("<i4", (n,)),
        ordinal=("<i4", (n,)),
        channel=("u1", (n, 96)),
        values=("<f4", (n, 96, 16)),
        support=("<i8", (n, 4, 4)),
    )
    for prefix, c in (("", n), ("base_", v)):
        for key in ("occurrences", "partner", "peer", "flags"):
            out[prefix + key] = ("u1" if key == "flags" else "<i4", (c, 96))
    for prefix, count in (("k1", a), ("k2", b)):
        out[prefix + "_off"] = ("<i4", (n * k + 1,))
        out[prefix + "_hits"] = ("u1", (count, 8))
        out[prefix + "_isotope"] = ("u1", (count,))
    return out


def _save(root, role):
    v, two, x, axis = profile.open_pages(role)
    source = axes(v, two, role)
    metadata = records(v, x, axis)
    root.mkdir()
    print(role, "prepared", len(axis.origin), flush=True)
    for key, col in metadata.items():
        col.tofile(root / key)
    summary = np.zeros((2, 4, 4), np.int64)
    extent = {"k1": 0, "k2": 0}

    def append(name, values):
        with (root / name).open("ab") as f:
            values.tofile(f)

    for s, first, second, counts in _parts(v, two, axis, metadata):
        values = pages.interpret(axis.measured[axis.page[s]], axis.channel[s])[0]
        append("values", values)
        append("support", counts)
        summary[0] += counts.sum(0)
        summary[1] += counts[axis.ordinal[s] == 1].sum(0)
        for name, (span, hits, labels) in (("k1", first), ("k2", second)):
            begin = extent[name]
            end = begin + len(hits)
            require(end < 2**31, "increment too large")
            append(name + "_off", span[int(s.start > 0) :] + np.int32(begin))
            append(name + "_hits", hits)
            append(name + "_isotope", labels)
            extent[name] = end
    size = dict(v=len(v.index), n=len(axis.origin), k=v.index.shape[1], a=extent["k1"], b=extent["k2"])
    files = {}
    volume = 0
    for name, (dtype, shape) in layout(**size).items():
        path = root / name
        require(
            path.stat().st_size == np.prod(shape) * np.dtype(dtype).itemsize, "unexpected extent for " + name
        )
        files[name] = data.digest(path)
        volume += path.stat().st_size
        path.chmod(0o444)
    print(role, size, volume, summary.tolist(), flush=True)
    return dict(axes=source, size=size, files=files, bytes=volume, support=summary.tolist())


def publish(scope):
    require(
        not ROOT.exists() and not ROOT.is_symlink() and ROOT.parent.resolve() == ROOT.parent.absolute(),
        "unexpected destination",
    )
    proof = binding()
    with TemporaryDirectory(dir=ROOT.parent) as temp:
        stage = Path(temp) / "increment"
        stage.mkdir()
        reports = {role: _save(stage / role, role) for role in observations.RAW}
        require(binding() == proof, "producer changed")
        path = stage / "receipt.json"
        path.write_text(
            json.dumps(
                dict(binding=proof, reports=reports, usage=usage.process(), scope=scope.report()),
                allow_nan=False,
                indent=2,
            )
        )
        path.chmod(0o444)
        stage.rename(ROOT)
    print("issued", data.digest(ROOT / "receipt.json"), usage.process(), scope.report(), flush=True)


def load(role, virtual, inventory):
    from scripts.discovery import observed_ion_pages_read

    return observed_ion_pages_read.load(role, virtual, inventory)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
