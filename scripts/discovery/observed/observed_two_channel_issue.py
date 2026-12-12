"""Authenticate both observed K2 projections while storing shared witnesses once."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import ion_two_cut as k2
from scripts.discovery import ion_two_cut_reuse as reuse
from scripts.discovery import observed_physical_resolve as resolve
from scripts.discovery import observed_two_channel as channel
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_two_channel_20261212/issue")
ROLES = ("history", "prospective")
MENUS = {"full": resolve.ext.EARLY, "products": resolve.products.PRODUCTS}
GEOMETRY = ("ring_off", "ring", "group", "exposure")
AXES = ("owner", "position", "channel", "heavy", "index", "values", "hit_off", "hits", "isotope")
SOURCE = ("sid", "whole", "cut_off", "cuts", "mask", "sites", "index", "values", "owners", "groups", "native")


def binding():
    producers = (
        resolve,
        reuse,
        k2,
        channel,
        channel.raw,
        channel.match,
        channel.modal,
        channel.bridge,
        reuse.ion_two_cut_build,
        reuse.ion_two_cut_release,
    )
    return dict(
        schema="casmi.observed.k2.isotope.1",
        roles=list(ROLES),
        menus=MENUS,
        k1=resolve.PIN,
        graphs=channel.raw.PIN,
        sources={m.__name__: data.digest(m.__file__) for m in producers},
        issuer=data.digest(__file__),
        carriers=[data.sha(x) for x in channel.modal.channels()],
        allow_promotion=False,
    )


def _axes(v, role, policy):
    s = v.source
    require(
        s.role == role
        and s.policy == policy
        and s.sha256 == resolve.PIN
        and s.menu == MENUS[policy]
        and s.index.shape == (len(s.owners), 128)
        and np.array_equal(v.restore(v.index), s.index),
        "crossed raw K1 role or placement",
    )

    def fingerprint(obj, columns):
        return {k: data.sha(getattr(obj, k)) for k in columns}

    return dict(virtual=fingerprint(v, AXES), physical=fingerprint(s, SOURCE))


def _union(groups):
    """One native inventory across roles. Every role keeps its own sid addresses."""
    sid = np.unique(np.concatenate([v.sid for v in groups]))
    whole = np.zeros((len(sid), 24), np.uint8)
    sizes = np.zeros(len(sid), np.int32)
    seen = np.zeros(len(sid), bool)
    places = []
    for v in groups:
        pos = np.searchsorted(sid, v.sid)
        both = seen[pos]
        lengths = np.diff(v.cut_off)
        require(
            np.array_equal(whole[pos[both]], v.whole[both])
            and np.array_equal(sizes[pos[both]], lengths[both]),
            "inconsistent shared K1 drawing",
        )
        whole[pos] = v.whole
        sizes[pos] = lengths
        seen[pos] = True
        places.append(pos)
    return SimpleNamespace(
        sid=sid, whole=whole, cut_off=np.r_[np.int32(0), sizes.cumsum(dtype=np.int32)], role="observed"
    ), places


def _join(full, product):
    """Map products virtual slots to an identical existing K1 interpretation, else -1."""
    require(
        np.array_equal(full.sid, product.sid)
        and np.array_equal(full.source.values, product.source.values)
        and np.array_equal(full.source.owners, product.source.owners),
        "crossed physical owners",
    )

    def keys(v):
        pair = v.owner.astype(np.int64)[:, None] * len(v.sid) + v.index
        valid = np.flatnonzero(v.index)
        return pair.ravel()[valid], valid

    a, ai = keys(full)
    b, bi = keys(product)
    old = np.full(product.index.size, -1, np.int32)
    if not len(a) or not len(b):
        return old
    order = np.argsort(a, kind="stable")
    require(np.all(np.diff(a[order]) > 0), "ambiguous full-menu physical placement")
    loc = order[np.searchsorted(a[order], b).clip(max=len(order) - 1)]
    shared = a[loc] == b
    target = bi[shared]
    old[target] = ai[loc[shared]]
    pairs = np.unique(
        old[target].astype(np.int64) // full.index.shape[1] * len(product.owner)
        + target // product.index.shape[1]
    )
    i, j = np.divmod(pairs, len(product.owner))
    for field in ("owner", "channel", "heavy", "values"):
        require(
            np.array_equal(getattr(full, field)[i], getattr(product, field)[j]), "changed shared precursor"
        )
    return old


@njit(cache=True, nogil=True)
def _stitch(shared, old, added):
    """Regroup in products order. No new observation assignment here."""
    spans = np.zeros(len(shared) + 1, np.int32)
    total = 0
    for slot, source in enumerate(shared):
        if source >= 0:
            if source + 1 >= len(old[0]) or added[0][slot + 1] != added[0][slot]:
                raise ValueError("invalid shared K2 placement")
            total += old[0][source + 1] - old[0][source]
        else:
            total += added[0][slot + 1] - added[0][slot]
        if total >= 2**31:
            raise ValueError("K2 products offset overflow")
        spans[slot + 1] = total
    records = np.empty((total, 8), np.uint8)
    labels = np.empty(total, np.uint8)
    for slot, source in enumerate(shared):
        if source >= 0:
            first = old[0][source]
            hits, iso = old[1], old[2]
        else:
            first = added[0][slot]
            hits, iso = added[1], added[2]
        for p in range(spans[slot], spans[slot + 1]):
            src = first + p - spans[slot]
            for d in range(8):
                records[p, d] = hits[src, d]
            labels[p] = iso[src]
    return spans, records, labels


@njit(cache=True, nogil=True)
def _audit(index, heavy, off, hits, retained, previous, k1):
    modes = np.zeros(4, np.int64)
    labels = np.zeros(3, np.int64)
    # One measured tuple per physical slot, including assignment-free peaks.
    mask = np.zeros(96, np.int8)
    support = np.zeros(4, np.int64)
    clipped = 0
    for s, draw in enumerate(index.ravel()):
        if not draw:
            if off[s + 1] > off[s]:
                raise ValueError("K2 event on a padded offer")
            continue
        mask[:] = 0
        for p in range(previous[s], previous[s + 1]):
            mask[k1[p, 0]] = 1
        last = -1
        for p in range(off[s], off[s + 1]):
            h = hits[p]
            ion = h[0]
            mode = h[1] >> 5
            key = channel._pair(h)
            if ion >= 96 or mode > 3 or key < last or retained[p] > heavy[s // index.shape[1], ion]:
                raise ValueError("invalid K2 pair order, peak or isotope")
            last = key
            mask[ion] |= 2
            modes[mode] += 1
            labels[retained[p]] += 1
            d, c = h[4] + 256 * h[5], h[6] + 256 * h[7]
            clipped += d == 32767 or d == 32768 or c == 32767 or c == 32768
        for value in mask:
            support[value] += 1
    return modes, labels, support, clipped


def _report(v, records):
    off, hits, labels = records
    modes, retained, support, clips = _audit(v.index, v.heavy, off, hits, labels, v.hit_off, v.hits)
    return dict(
        live=int(np.count_nonzero(v.index)),
        assigned=int(np.count_nonzero(np.diff(off))),
        events=len(hits),
        modes=modes.tolist(),
        isotope=retained.tolist(),
        clips=clips,
        k1_only=int(support[1]),
        k2_only=int(support[2]),
        shared_peaks=int(support[3]),
        hashes=[data.sha(x) for x in records],
    )


def _layout(n, rows, full_slots, product_slots, total, extra):
    spec = {
        "ring_off": ("<i4", (n + 1,)),
        "ring": ("u1", (rows, 24)),
        "group": ("u1", (rows,)),
        "exposure": ("<i4", (n, 2)),
        "join": ("<i4", (product_slots,)),
    }
    for name, count, slots in (("full", total, full_slots), ("added", extra, product_slots)):
        spec[name + "_off"] = ("<i4", (slots + 1,))
        spec[name + "_hits"] = ("u1", (count, 8))
        spec[name + "_labels"] = ("u1", (count,))
    return spec


def _issue(root, role, menus, inv):
    root.mkdir()
    axes = {p: _axes(v, role, p) for p, v in menus.items()}
    first, second = menus["full"], menus["products"]
    keys = _join(first, second)
    delta = np.where(keys.reshape(second.index.shape) >= 0, 0, second.index)
    base = channel._events(first, inv, first.index)
    added = channel._events(second, inv, delta)
    arrays = {k: getattr(inv, k) for k in GEOMETRY}
    arrays["join"] = keys
    for name, value in (("full", base), ("added", added)):
        for tag, x in zip(("off", "hits", "labels"), value, strict=True):
            arrays[name + "_" + tag] = x
    size = dict(
        n=len(first.sid),
        rows=len(inv.ring),
        full_slots=first.index.size,
        product_slots=second.index.size,
        total=len(base[1]),
        extra=len(added[1]),
    )
    spec = _layout(**size)
    files = {}
    for name, (dtype, shape) in spec.items():
        x = arrays[name]
        require(x.shape == shape and x.dtype == dtype and x.flags.c_contiguous, "bad K2 layout")
        x.tofile(root / name)
        (root / name).chmod(0o444)
        files[name] = data.sha(x)
    stats = {
        "full": _report(first, base),
        "products": _report(second, _stitch(keys, base, added)),
    }
    del arrays
    return dict(axes=axes, files=files, size=size, shared=int(np.count_nonzero(keys >= 0)), policies=stats)


def publish(scope):
    require(
        not ROOT.exists() and not ROOT.is_symlink() and ROOT.parent.absolute() == ROOT.parent.resolve(),
        "unexpected output path",
    )
    proof = binding()
    inputs = {role: resolve.load(role) for role in ROLES}
    joint, positions = _union([v["full"] for v in inputs.values()])
    costs = {}
    inventory = reuse.inventory(joint, stats=costs)
    print("union", len(joint.sid), costs, flush=True)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        reports = {}
        for role, pos in zip(ROLES, positions, strict=True):
            inv = k2.Inventory(*reuse._take(inventory, pos))
            reports[role] = _issue(stage / role, role, inputs.pop(role), inv)
            print(role, reports[role]["policies"], flush=True)
            del inv
        require(binding() == proof, "K2 producer changed")
        receipt = stage / "receipt.json"
        receipt.write_text(
            json.dumps(
                dict(
                    binding=proof,
                    reports=reports,
                    costs=costs,
                    usage=usage.process(),
                    scope=scope.report(),
                ),
                allow_nan=False,
                indent=2,
            )
        )
        receipt.chmod(0o444)
        stage.rename(ROOT)
    print("issued", data.digest(ROOT / "receipt.json"), usage.process(), scope.report(), flush=True)


def _open(path, dtype, shape, expected):
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_nlink == 1
        and not path.stat().st_mode & 0o222,
        "unsafe K2 array",
    )
    require(path.stat().st_size == np.dtype(dtype).itemsize * np.prod(shape), "wrong K2 extent")
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, "unverified K2 array")
        if not np.prod(shape):
            return np.empty(shape, dtype)
        return np.memmap(stream, dtype, mode="r", shape=shape)


def load(role, policy, bridge=None):
    from scripts.discovery.observed_two_channel_release import PIN

    require(role in ROLES and policy in MENUS and ROOT.resolve() == ROOT.absolute(), "unknown K2 role")
    receipt = ROOT / "receipt.json"
    require(not receipt.is_symlink() and data.digest(receipt) == PIN, "wrong raw K2 pin")
    doc = json.loads(receipt.read_bytes())
    require(doc["binding"] == binding(), "changed K2 projection")
    v = resolve.load(role)[policy] if bridge is None else bridge
    info = doc["reports"][role]
    require(info["axes"][policy] == _axes(v, role, policy), "different K1 input axes")
    spec = _layout(**info["size"])
    root = ROOT / role
    require(
        root.resolve() == root.absolute() and set(spec) == {p.name for p in root.iterdir()},
        "unexpected K2 files",
    )

    def read(name):
        return _open(root / name, *spec[name], info["files"][name])

    def measurements(name):
        return tuple(read(name + "_" + tag) for tag in ("off", "hits", "labels"))

    inv = k2.Inventory(*(read(k) for k in GEOMETRY))
    records = measurements("full")
    if policy == "products":
        records = _stitch(read("join"), records, measurements("added"))
        for x in records:
            x.setflags(write=False)
        require(
            info["policies"][policy]["hashes"] == [data.sha(x) for x in records],
            "incorrect K2 product assembly",
        )
    return channel._wrap(v, inv, *records, pin=PIN)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
