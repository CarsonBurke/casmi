"""Second-pass parent proposals guided by active hypotheses. Uses no target addresses."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.e2s import isomers
from casmi.fingerprint_bits import _bits, _popcount
from casmi.inverse import analog_parent_graphs as graphs
from scripts.discovery import analog_parent_assets as assets
from scripts.discovery import analog_parent_routes as routes
from scripts.discovery import novel_full_sources as full
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery import valence_global as stage
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_valence_guided_20261212")
PARENT = dict(
    history="2e725faf8c9384803cc0d34f37ec3df80f073fe1b14c2eda0d549dd02790ff9d",
    prospective="df0234ddad51dce8dc3eb3fb132e9495fa7bcbc2bb8f4a8a114c13d7b594277b",
)
io = stage.io
WIDTH = routes.law.WIDTH
REFS = (6, 3, 3)
KEEP = (32, 32, 16, 24)


def binding():
    return dict(
        program=digest(__file__),
        prices=routes.NATIVE,
        parent=PARENT,
        raw=routes.proof.ISSUE,
        fp=catalogue.PINS["fp"],
        control=stage.SETS["balanced"],
        refs=list(REFS),
        width=list(KEEP),
        flags=assets.FLAGS,
    )


def packed(path, sid, checksum):
    """Authenticate while streaming in physical order. Never map the cold 23 GB working set."""
    start = np.load(path, allow_pickle=False, mmap_mode="r")
    require(
        start.shape[1:] == (32,)
        and start.dtype == np.uint64
        and sid[0] >= 0
        and sid[-1] < len(start)
        and (np.diff(sid) > 0).all(),
        "unbound rows",
    )
    out = np.empty((len(sid), 32), np.uint64)
    h = hashlib.sha256()
    buf = np.empty((1 << 17, 32), np.uint64)
    with path.open("rb") as stream:
        h.update(stream.read(start.offset))
        begin = 0
        for left in range(0, len(start), len(buf)):
            block = buf[: len(start) - left]
            require(stream.readinto(block) == block.nbytes, "short projection")
            h.update(block)
            end = np.searchsorted(sid, left + len(block))
            out[begin:end] = block[sid[begin:end] - left]
            begin = end
        require(
            not stream.read(1) and h.hexdigest() == checksum and begin == len(sid), "unsigned packed bits"
        )
    return out


@njit(cache=True, nogil=True)
def generated(ids, native):
    out = np.zeros((len(ids), 1152), np.uint8)
    scratch = np.zeros(graphs.pickled.FP_DIM, np.int64)
    touched = np.empty_like(scratch)
    for k, j in enumerate(ids):
        atom, bond, kind = graphs._native(j, *native)
        graphs.features.encode(atom, bond, kind, out[k], scratch, touched)
    return out[:, :256].copy().view(np.uint64)


def references(role):
    db, x, p = stage.exposure("balanced", role)
    cols = stage.columns("balanced", role)
    n = len(db.owners)
    idx = []
    for k, w in enumerate(REFS):
        z = p.paths[:, k * 128 : (k + 1) * 128]
        a = np.argsort(-z, kind="stable")[:, :w]
        slot = np.where(np.isfinite(np.take_along_axis(z, a, axis=1)), a + k * 128, -1)
        idx.append(slot)
    first = np.where(idx[0] >= 0, np.take_along_axis(db.sid, idx[0], axis=1), -1)
    second = np.column_stack(idx[1:])
    parent = np.where(second >= 0, np.take_along_axis(x.index, second - 128, axis=1), 0)
    pos, inv = np.unique(parent, return_inverse=True)
    present = pos > 0
    native = graphs.compact(*(cols[k] for k in stage.FIELDS))
    tags = np.zeros((len(pos), 32), np.uint64)
    tags[present] = generated(pos[present] - 1, native)
    return db.owners, first, tags[inv.reshape(n, -1)]


@njit(cache=True, nogil=True)
def similarity(fp, ix, ref):
    bits = np.empty(len(ref), np.uint64)
    for j in range(len(ref)):
        bits[j] = _bits(ref[j])
    sim = np.zeros(len(ix), np.float32)
    for i, r in enumerate(ix):
        a = fp[r]
        size = _bits(a)
        value = 0.0
        for j in range(len(ref)):
            if bits[j] == 0:
                continue
            inter = np.uint64(0)
            for w in range(32):
                inter += _popcount(a[w] & ref[j, w])
            value = max(value, inter / (size + bits[j] - inter))
        sim[i] = value
    return sim


def choose(base, sim, np_parent):
    r = np.arange(len(sim))
    direct = routes.law._top(base, r, KEEP[0])
    value = base + 12 * sim
    guided = routes.law._top(value, r, KEEP[1])
    used = np_parent.copy()
    used[guided] = False
    extra = routes.law._top(value, np.flatnonzero(used), KEEP[2])
    mask = np.zeros(len(r), np.uint8)
    mask[direct] |= 1
    mask[guided] |= 2
    mask[extra] |= 4
    selected = np.flatnonzero(mask)
    return selected, mask[selected]


def nominate(role, meta, plan, scores, sids, fp, flags, refs):
    owners, db, gen = refs
    roster = meta["roles"][role]
    _, other = full.load(PARENT[role], role)
    require(
        sha(owners) == roster["roster"]
        and np.array_equal(other["identities"], owners)
        and np.array_equal(other["who"], np.arange(len(owners))),
        "different observed owners",
    )
    card = np.searchsorted(sids, plan.sid)
    require(np.array_equal(sids[card], plan.sid), "unpriced")
    bits = np.concatenate([np.where((db >= 0)[:, :, None], fp[np.searchsorted(sids, db)], 0), gen], axis=1)
    spans = np.r_[0, plan.width.cumsum()]
    require(len(scores) == spans[-1] == roster["cost"], "changed spectrum costs")
    eligible = other["eligible"][:, 1] & (
        (flags[other["sid"]] & (isomers.COCONUT | isomers.LOTUS | isomers.LITERATURE)) == 0
    )
    y = np.flatnonzero(eligible)
    where = np.searchsorted(other["owner"][y], np.arange(len(owners) + 1))
    require((np.diff(other["owner"]) >= 0).all(), "unsorted")
    natural = (flags[plan.sid] & (isomers.COCONUT | isomers.LOTUS)) != 0

    def one(i):
        a, b = plan.ptr[i : i + 2]
        row = np.repeat(np.arange(a, b), plan.width[a:b])
        pos = np.arange(len(row)) + plan.first[row] - spans[row] + spans[a]
        sim = similarity(fp, card[pos], bits[i])
        evidence = plan.evidence[row]
        v = scores[spans[a] : spans[b]]
        use, mask = choose(v + evidence, sim, natural[pos])
        c = y[where[i] : where[i + 1]]
        j = c[routes.law._top(other["native"][c] + other["evidence"][c, 1], np.arange(len(c)), KEEP[-1])]
        return (
            np.r_[plan.sid[pos[use]], other["sid"][j]],
            np.r_[plan.shift[row[use]], other["shift"][j]],
            np.r_[mask, np.full(len(j), 8, np.uint8)],
            np.r_[v[use], other["native"][j]],
            np.r_[evidence[use], other["evidence"][j, 1]],
            np.r_[sim[use], np.zeros(len(j), np.float32)],
        )

    begin = perf_counter()
    with ThreadPoolExecutor(grant()) as pool:
        out = list(pool.map(one, range(32)))
        print("profile", role, perf_counter() - begin, spans[plan.ptr[32]], flush=True)
        require(perf_counter() - begin < 19, "profile high")
        out.extend(pool.map(one, range(32, len(owners))))
    ptr = np.r_[0, np.cumsum([len(x[0]) for x in out])]
    sid, shift, mask, native, evidence, sim = [np.concatenate(x) for x in zip(*out, strict=True)]
    code = sid.astype(np.int64) * WIDTH + shift
    uid = np.repeat(np.arange(len(owners), dtype=np.int64), np.diff(ptr))
    require(
        len(np.unique(uid * (len(flags) * WIDTH) + code)) == len(code)
        and not np.isin(sid, routes.observed_search.exclusions(role)).any(),
        "duplicate or banned parent",
    )
    return dict(
        owners=owners, ptr=ptr, sid=sid, shift=shift, mask=mask, native=native, evidence=evidence, sim=sim
    ), code


def run():
    start = perf_counter()
    meta = routes.proof.record("issue", routes.proof.ISSUE)
    doc = routes.proof.record("price", routes.NATIVE)
    path = routes.audit.SOURCE / "price.f32"
    require(digest(path) == doc["sha"], "changed price file")
    scores = np.memmap(path, mode="r", dtype="<f4")
    inputs = {role: (routes.archived(role), references(role)) for role in io.ROLES}
    sids = np.unique(np.concatenate([np.r_[p.sid, x[1].ravel()] for p, x in inputs.values()]))
    sids = sids[sids >= 0]
    print("references", len(sids), perf_counter() - start, flush=True)
    flags = assets._column("flags", assets.FLAGS)
    fp = packed(catalogue.ISO / "fp.npy", sids, catalogue.PINS["fp"])
    print("packed", perf_counter() - start, flush=True)
    reports = {}
    codes = []
    offset = 0
    for role, (plan, refs) in inputs.items():
        end = offset + int(plan.width.sum())
        data, code = nominate(role, meta, plan, scores[offset:end], sids, fp, flags, refs)
        payload = io.save(ROOT / (role + ".npz"), **data)
        codes.append(code)
        reports[role] = dict(
            payload=payload,
            n=len(code),
            counts=np.bincount(data["mask"]).tolist(),
            owners=sha(data["owners"]),
        )
        offset = end
        print(role, reports[role], perf_counter() - start, flush=True)
    require(offset == len(scores), "price tail")
    unique = len(np.unique(np.concatenate(codes)))
    print("equations", unique, flush=True)
    return dict(binding=binding(), reports=reports, unique=unique)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        io.publish(ROOT / "receipt.json", scope, **run())
