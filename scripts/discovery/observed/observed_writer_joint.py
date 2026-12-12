"""Joint physical placement, shared spelling and metric identity for C and W."""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi import chem
from casmi.inverse import analog_memory_scalar, completion_raw_prefix, local_contacts
from casmi.structure import certify
from scripts.discovery import observed_writer_drawings as drawings
from scripts.discovery.observed_bundle import require

__all__ = ["aliases", "drawings", "merge", "posterior", "select", "skeleton", "skeletons"]


@njit(cache=True, nogil=True)
def skeletons(ao, atom, bo, bond):
    """One necessary equality check, including metal disconnection, for all three sources."""
    out = np.zeros(len(ao) - 1, np.uint64)
    for i in range(len(out)):
        elements = local_contacts.Z[atom[ao[i] : ao[i + 1], 0].astype(np.int64)]
        if not len(elements) or (elements < 2).any():
            continue
        code = certify.skeleton_certificate(elements, bond[bo[i] : bo[i + 1]].astype(np.int64))
        if len(code):
            out[i] = certify.digest(code)
    return out


def skeleton(cols):
    return skeletons(cols["atom_off"], cols["atom"], cols["bond_off"], cols["bond"])


def merge(c, w):
    """Merge only selected certificates. Bytes equality protects against every digest collision."""
    require(c.index.shape == w.index.shape and c.index.ndim == 2, "unaligned writer sources")
    keys = {}
    indices = []
    for part in (c, w):
        raw, off = part.raw, part.off
        require(
            raw.dtype == np.int32
            and raw.ndim == 1
            and off.dtype == np.int64
            and off.ndim == 1
            and len(off)
            and off[0] == 0
            and off[-1] == len(raw)
            and (np.diff(off) > 0).all()
            and part.index.dtype.kind in "iu"
            and part.index.min() >= 0
            and part.index.max() < len(off),
            "bad proposal certificate addresses",
        )
        selected, inverse = np.unique(part.index.ravel(), return_inverse=True)
        remap = np.zeros(len(selected), np.int32)
        view = memoryview(raw)
        for j, i in enumerate(selected.tolist()):
            if i:
                block = bytes(view[off[i - 1] : off[i]])
                remap[j] = keys.setdefault(block, len(keys) + 1)
        indices.append(remap[inverse].reshape(part.index.shape))
    off = np.zeros(len(keys) + 1, np.int64)
    np.cumsum(np.fromiter((len(k) // 4 for k in keys), np.int64, count=len(keys)), out=off[1:])
    return np.frombuffer(b"".join(keys), np.int32), off, np.column_stack(indices)


def aliases(sid, shared, result, resolve, workers, *, novel=None):
    """Prefer active catalogue keys. Resolve only candidate collisions, independently per query."""
    index = result.index
    require(shared.shape == sid.shape and len(sid) == len(index), "incompatible catalogue coverage")
    if novel is None:
        novel = np.r_[np.uint64(0), skeleton(result.columns)]
    require(
        novel.dtype == np.uint64 and novel.ndim == 1 and novel[0] == 0 and index.max() < len(novel),
        "bad skeleton projection",
    )
    pairs = []
    old, new = set(), set()
    for ids, sk, idx in zip(sid, shared, index, strict=True):
        live = ids >= 0
        offered = np.unique(idx[idx > 0])
        db, gen = completion_raw_prefix.ambiguous(ids[live], sk[live], offered, novel[offered])
        old.update(db)
        new.update(gen)
        pairs.append((db, gen))
    requested = np.asarray(sorted(old), np.int32)
    known = dict(zip(requested, resolve(requested), strict=True)) if old else {}
    words = np.empty(len(novel), object)
    words[index] = result.names
    selected = np.asarray(sorted(new), np.int32)
    fresh = (
        dict(zip(selected, chem.metric_keys(words[selected].tolist(), workers=workers), strict=True))
        if new
        else {}
    )
    out = np.where(index > 0, index, -1)
    for i, (db, gen) in enumerate(pairs):
        reserved = {known[s] for s in db}
        members = {}
        for p in gen:
            key = fresh[p]
            out[i, index[i] == p] = -1 if not key or key in reserved else members.setdefault(key, p)
    return out, dict(
        catalogue=len(old),
        generated=len(new),
        blocked=int(((index > 0) & (out < 0)).sum()),
        merged=int(((index != out) & (out > 0)).sum()),
    )


def posterior(grid, menu, base, absolute, c, w, drawn, alias, effects, settings):
    """Map formulas by full elemental vectors, including those outside the catalogue."""
    db = menu.sid >= 0
    require(np.array_equal(menu.groups >= 0, db), "wrong catalogue groups")
    valid = np.column_stack((db, drawn.index > 0))
    formulas = np.concatenate((grid.formula[menu.groups], c.formula, w.formula), axis=1).astype(np.int32)
    require(formulas.shape == (*valid.shape, 16), "expected full formula")
    keys = np.ascontiguousarray(formulas[valid]).view("V64").ravel()
    group = np.full(valid.shape, -1, np.int32)
    group[valid] = np.unique(keys, return_inverse=True)[1].ravel()
    count = int(group.max()) + 1
    code = np.arange(len(db), dtype=np.int64)[:, None] * count + group
    seen = np.isin(code[:, -w.index.shape[1] :], code[:, : db.shape[1]][db], kind="sort")
    gain = np.where(seen & (drawn.index[:, c.index.shape[1] :] > 0), w.gain, 0.0)
    native = np.column_stack((menu.native, c.native, w.native))
    prior = np.column_stack((base, c.before, w.before))
    physics = np.column_stack((absolute, effects))
    return analog_memory_scalar.Posterior(
        group,
        np.where(valid, native, 0),
        np.where(valid, prior, 0.0),
        np.where(valid, physics, 0),
        alias,
        gain,
        settings,
    )


def select(price, menu, names, fill, read):
    """Stable order. Fill genuinely short lists only after scoring, excluding generated literals."""
    n, width = menu.sid.shape
    require(
        price.shape == (n, width + names.shape[1])
        and not np.isnan(price).any()
        and not np.isposinf(price).any(),
        "invalid price",
    )
    order = np.argsort(-price, axis=1, kind="stable")[:, :25]
    valid = np.isfinite(np.take_along_axis(price, order, axis=1))
    if order.shape[1] < 25:
        pad = ((0, 0), (0, 25 - order.shape[1]))
        order, valid = np.pad(order, pad), np.pad(valid, pad)
    generated = valid & (order >= width)
    rows, cols = np.nonzero(generated)
    text = np.empty(order.shape, object)
    text[rows, cols] = names[rows, order[rows, cols] - width]
    cat = valid & ~generated
    i, j = np.nonzero(cat)
    ids = menu.sid[i, order[i, j]]
    short = np.flatnonzero(~valid.all(1))
    # Request a disjoint skeleton suffix from the established fallback. Up to 25
    # generated names can collide with it when the catalogue has no measured row.
    extra = np.full((n, 50), -1, np.int32) if len(short) else None
    if len(short):
        for r in short:
            active = menu.sid[r, order[r, cat[r]]]
            extra[r, : len(active)] = active
        fill(extra, short)
        data = read(np.r_[ids, extra[short].ravel()])
        text[i, j] = data[: len(ids)]
        for r, options in zip(short, data[len(ids) :].reshape(-1, 50), strict=True):
            used = set(text[r, valid[r]])
            suffix = [word for word in dict.fromkeys(options) if word not in used]
            text[r, ~valid[r]] = suffix[: int((~valid[r]).sum())]
    else:
        text[i, j] = read(ids)
    return text, order, dict(owners=len(short), positions=int((~valid).sum()), offline_credit=0)
