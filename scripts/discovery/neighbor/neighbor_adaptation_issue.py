"""Transfer one local log-posterior gradient across a typed molecular environment kernel."""

import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from numba import njit
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_siblings_release as siblings
from scripts.discovery import neighbor_adaptation as retrieval
from scripts.discovery.masked_partners_build import _mix
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "8f3ed52ba50fc3e2eaf642ff6d3452fdf0ac46a5fb2ec3650349a96ba237eac9"
ROOT = retrieval.ROOT
archive = retrieval.archive
axes = retrieval.axes
contest = axes.contest
build = axes.build
NAME = "neighbor_adaptation"
CHALLENGE_CONTROLS = ("correct", "unscreened", "distant", "generated", "nearest", "reverse", "flat")
ARMS = contest.names(sys.modules[__name__])


@njit(cache=True)
def collect(atom, bonds, out):
    n = len(atom)
    state = out[:n]
    for j in range(n):
        state[j] = _mix(np.uint64(atom[j]) + np.uint64(1))
    for step in range(1, 4):
        nxt = out[n * step : n * (step + 1)]
        for j in range(n):
            nxt[j] = _mix(state[j])
        for w in bonds:
            a, b, code = w & 255, (w >> 8) & 255, np.uint64(w >> 16)
            nxt[a] += _mix(state[b] + code)
            nxt[b] += _mix(state[a] + code)
        for j in range(n):
            nxt[j] = _mix(nxt[j])
        state = nxt
    out.sort()
    size = 0
    for j in range(len(out)):
        if j == 0 or out[j] != out[j - 1]:
            out[size] = out[j]
            size += 1
    return size


@njit(cache=True, nogil=True)
def sketch(uid, graph, off, tokens, length, start, stop):
    ao, bo, atom, bond = graph
    for i in range(start, stop):
        q = uid[i]
        length[i] = collect(atom[ao[q] : ao[q + 1]], bond[bo[q] : bo[q + 1]], tokens[off[i] : off[i + 1]])


def encode(pool, graph, address):
    uid, index = np.unique(address.ravel(), return_inverse=True)
    off = np.r_[0, 4 * np.cumsum(graph[0][uid + 1] - graph[0][uid])]
    tokens = np.empty(off[-1], np.uint64)
    length = np.empty(len(uid), np.int32)

    def block(start):
        sketch(uid, graph, off, tokens, length, start, min(start + 1024, len(uid)))

    list(pool.map(block, range(0, len(uid), 1024)))
    ids = index.reshape(address.shape)
    require(np.array_equal(length[ids] > 0, address > 0), "invalid drawing")
    return ids, off, tokens, length


@njit(cache=True, inline="always")
def cell(keys, masks, token):
    pos = np.int64(token & np.uint64(len(keys) - 1))
    while masks[pos] != 0 and keys[pos] != token:
        pos = (pos + 1) & (len(keys) - 1)
    return pos


@njit(cache=True, nogil=True)
def intersection(query, donors, neighbor, start, end, output):
    q, qo, qt, ql = query
    d, do, dt, dl = donors
    w = q.shape[1]
    counts = np.empty(w, np.int32)
    for i in range(start, end):
        size = 64
        limit = 2 * np.sum(ql[q[i]])
        while size < limit:
            size *= 2
        keys = np.empty(size, np.uint64)
        masks = np.zeros(size, np.int32)
        for k in range(w):
            uid = q[i, k]
            for token in qt[qo[uid] : qo[uid] + ql[uid]]:
                j = cell(keys, masks, token)
                keys[j] = token
                masks[j] |= 1 << k
        for rank in range(neighbor.shape[1]):
            donor = neighbor[i, rank]
            if donor < 0:
                continue
            for m in range(d.shape[1]):
                uid = d[donor, m]
                if dl[uid] == 0:
                    continue
                counts.fill(0)
                for token in dt[do[uid] : do[uid] + dl[uid]]:
                    mask = masks[cell(keys, masks, token)]
                    k = 0
                    while mask:
                        counts[k] += mask & 1
                        mask >>= 1
                        k += 1
                for k in range(w):
                    output[i, rank, m, k] = counts[k] / (dl[uid] + ql[q[i, k]] - counts[k])


def kernel(pool, q, d, ids):
    values = np.zeros((*ids.shape, d[0].shape[1], q[0].shape[1]), np.float32)

    def block(i):
        intersection(q, d, ids, i, min(i + 64, len(ids)), values)

    list(pool.map(block, range(0, len(ids), 64)))
    return values


def donors(pool, manifest):
    menu, y = retrieval.inputs.fit()
    train = np.flatnonzero(y.train)
    require(
        sha(train) == manifest["training"] and sha(menu.owners) == manifest["owners"], "changed donor roster"
    )
    t = y.target[train]
    group = menu.groups[train, t]
    eligible = menu.groups[train] == group[:, None]
    eligible[np.arange(len(train)), t] = False
    top = np.argsort(~eligible, axis=1, kind="stable")[:, :3]
    live = eligible[np.arange(len(train))[:, None], top]
    rivals = np.where(live, top, -1)
    z = menu.price[train[:, None], rivals]
    probs = softmax(np.column_stack((menu.price[train, t], np.where(live, z, -np.inf))).astype(float), axis=1)
    wrong = live[:, 0] & (z[:, 0] > menu.price[train, t])
    root = build.graphs.ROOT / "fit"
    doc = read_receipt(root / "receipt.json", build.graphs.PINS["fit"])
    require(doc["menu"] == menu.identity(), "FIT drawings drifted")
    index = build.read(root, doc, "index", "<i4", (doc["counts"]["index"],)).reshape(menu.sid.shape)
    ids = np.column_stack((index[train, t], np.where(live, index[train[:, None], rivals], 0)))
    require((ids[:, 0] > 0).all() and np.array_equal(ids[:, 1:] > 0, live), "missing teacher alternatives")
    positions = np.full(len(menu.owners), -1, np.int32)
    positions[train] = np.arange(len(train))
    del menu, y, index, eligible
    data = encode(pool, build.native(pool, root, doc), ids)
    aux = siblings.load()
    extra = read_receipt(siblings.ROOT / "graphs.json", siblings.PIN)
    table = archive.load(siblings.ROOT / "graphs.npz", extra["sha256"])
    match = aux.group[train] == group[:, None]
    which = match.argmax(1)
    have = match.any(1)
    raw = table.index.reshape(aux.group.shape)
    require(np.array_equal(raw > 0, aux.group >= 0), "generated mismatch")
    tail = encode(
        pool,
        (table.atom_off, table.bond_off, table.atom, table.bond),
        np.where(have, raw[train, which], 0)[:, None],
    )
    return SimpleNamespace(
        data=data, tail=tail, live=live, have=have, positions=positions, wrong=wrong, probs=probs
    )


def mistake(probs, similarity):
    target = similarity[:, :, 0]
    merit = probs[:, :, 1:]
    grad = ((target[:, :, None, :] - similarity[:, :, 1:]) * merit[:, :, :, None]).sum(2)
    return grad, merit.sum(2)


def update(pool, q, d, raw, features):
    refs = np.where(raw >= 0, d.positions[raw], -1)
    require(np.array_equal(refs >= 0, raw >= 0), "non-training neighbor")
    noise = np.where(refs >= 0, (refs + 17431) % len(d.probs), -1)
    sim = kernel(pool, q, d.data, refs)
    alt = kernel(pool, q, d.data, noise)
    generated = kernel(pool, q, d.tail, refs)[:, :, 0]
    target = sim[:, :, 0]
    affinity = features[:, :, 0] + features[:, :, 1]
    mass = affinity.astype(float) ** 2 * np.minimum(1.0, features[:, :, 3] / 5.0)
    maxsim = target.max(2)
    good = (refs >= 0) & (maxsim < 0.999999)
    w = mass * good
    grad, error = mistake(d.probs[refs], sim)
    nonlocal_grad, _ = mistake(d.probs[noise], alt)
    rank = d.wrong[refs]
    flat = target - sim[:, :, 1:].sum(2) / np.maximum(1, d.live[refs].sum(2))[:, :, None]
    flat *= error[:, :, None]
    forced = grad / np.maximum(error[:, :, None], 1.0e-12)
    eq = good * w.sum(1, keepdims=True) / np.maximum(1, good.sum(1, keepdims=True))
    first = good & (np.cumsum(good, axis=1) == 1)

    def vote(v, weight=w, scale=w):
        return 8 * np.einsum("ijk,ij->ik", v, weight) / np.sqrt(1.0 + (scale**2).sum(1, keepdims=True))

    joint = vote(grad)
    arms = dict(
        graph=vote(target * error[:, :, None]),
        **{"global": vote(nonlocal_grad, mass * (alt[:, :, 0].max(2) < 0.999999), mass)},
        joint=joint,
        independent=vote(target),
        uniform=vote(grad, eq),
        isolated=vote(grad, w * rank),
        blind=vote(forced),
        correct=vote(grad, w * ~rank),
        unscreened=vote(grad, mass, mass),
        distant=vote(grad, w * (maxsim < 0.60)),
        generated=vote(target - generated, w * d.have[refs]),
        nearest=vote(grad, w * first),
        reverse=-joint,
        flat=vote(flat),
    )
    require(tuple(arms) == ARMS and np.allclose(arms["correct"] + arms["isolated"], joint), "invalid arm")
    stats = dict(
        contacts=int((maxsim >= 0.999999).any(1).sum()),
        near=int((maxsim >= 0.60).any(1).sum()),
        mass=float(w.sum(1).mean()),
        wrong=float((w * rank).sum(1).mean()),
        eligible=int((w > 0).any(1).sum()),
        active=int((np.ptp(joint, axis=1) > 1.0e-8).sum()),
    )
    return (
        np.stack(list(arms.values())),
        stats,
        np.stack((affinity.max(1), maxsim.max(1), w.sum(1), (w * rank).sum(1))),
    )


def binding():
    return dict(
        retrieval=PIN,
        matcher=retrieval.binding(),
        axes=axes.contract(),
        program=digest(__file__),
        siblings=siblings.PIN,
        names=list(ARMS),
    )


def run(pool):
    doc = read_receipt(ROOT / "neighbors.json", PIN)
    require(
        doc["binding"] == retrieval.binding() and not doc["allow_evaluation"] and not doc["allow_promotion"],
        "invalid role",
    )
    inputs = vars(archive.load(ROOT / "neighbors.npz", doc["payload"]))
    d = donors(pool, doc)
    print("donors", len(d.data[-1]), len(d.tail[-1]), usage.process(), flush=True)
    outputs = {}
    panels = {}
    for role, rows, pos, anchor, raw, geometry in axes.axes(pool):
        src = "history" if role == "w1" else role
        require(doc["panels"][src]["owners"] == sha(raw.owners[rows]), "wrong receiver")
        addr, graph, _ = geometry
        q = encode(pool, graph, addr)
        tape, stats, fields = update(pool, q, d, inputs[src + "_neighbors"], inputs[src + "_features"])
        require(np.isfinite(tape).all() and not tape[:, pos < 0].any(), "invalid price")
        outputs[role] = tape
        outputs[role + "_fields"] = fields
        panels[role] = dict(identity=contest.panel_identity(pos, anchor), **stats)
        print(role, stats, usage.process(), flush=True)
        del geometry, raw, addr, graph, q
    require(set(panels) == set(contest.PANELS) | {"validation"}, "missing panel")
    return outputs, panels


if __name__ == "__main__":
    spec = binding()
    with (
        usage.Scope() as scope,
        ThreadPoolExecutor(max_workers=min(4, grant())) as pool,
        threadpool_limits(limits=1),
    ):
        outputs, panels = run(pool)
        require(spec == binding(), "changed issuer")
        payload = archive.save(ROOT / "issue.npz", **outputs)
    archive.publish(
        ROOT / "issue.json",
        scope,
        binding=spec,
        payload=payload,
        panels=panels,
        allow_promotion=False,
        allow_evaluation=False,
    )
