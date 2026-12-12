"""Transfer only intact K2 teacher contests through matched bidirectional edits."""

import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from numba import njit
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_apprentice as teacher
from scripts.discovery import neighbor_adaptation_issue as base
from scripts.discovery import rival_mask_physical as physical
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

NAME = "neighbor_edits"
CHALLENGE_CONTROLS = ("weak", "margin", "correct", "generated", "gained", "reverse")
ARMS = base.contest.names(sys.modules[__name__])
ROOT = base.ROOT
read = teacher.read
mixed = read.mixed
priced = read.teacher.priced


def choices(spec):
    menu, y = base.retrieval.inputs.fit()
    bank = mixed.bank.load(mixed.PIN)
    role, owner, t, position, native = mixed.examples(bank)
    require(
        np.array_equal(y.held, bank.held)
        and np.array_equal(menu.owners, bank.owners)
        and sha(menu.owners) == spec["owners"]
        and sha(np.flatnonzero(y.train)) == spec["training"],
        "different training roles",
    )
    prior = priced.offset.load(priced.PIN, role, owner, t, position, native)
    axis = dict(priced.offset.AXIS, conditional=sha(prior))
    full, weak = read.read(teacher.PINS, axis, owner, bank.family, bank.held[owner], position >= 0)
    ok = (role == 0) & y.train[owner] & (t < 15) & (t == y.target[owner])
    a = owner[ok]
    j = t[ok]
    p = position[ok]
    z = full[ok]
    i = np.arange(len(a))
    require(
        len(np.unique(a)) == len(a)
        and not bank.held[a].any()
        and np.array_equal(p[i, j], 144 * a + j)
        and np.all((p < 0) | (p // 144 == a[:, None])),
        "intervention leakage",
    )
    eligible = (p >= 0) & (bank.view().groups[a] == menu.groups[a, j, None])
    eligible[i, j] = False
    valid = eligible.any(1)
    r = np.where(eligible, z, -np.inf).argmax(1)
    delta = np.stack([v[i, r] - v[i, j] for v in (z, prior[ok], weak[ok])], axis=1)[valid]
    donors = a[valid]
    cols = np.column_stack((j[valid], p[i, r][valid] % 144))
    generated = cols[:, 1] >= 128
    require(np.array_equal(generated, r[valid] >= 15) and (cols[:, 0] != cols[:, 1]).all(), "wrong drawing")
    pos = np.full(len(menu.owners), -1, np.int32)
    pos[donors] = np.arange(len(donors))
    d = SimpleNamespace(
        delta=delta,
        generated=generated,
        position=pos,
        stats=dict(
            intact=len(a),
            n=len(donors),
            wrong=int((delta[:, 0] > 0).sum()),
            generated=int(generated.sum()),
            generated_wrong=int((generated & (delta[:, 0] > 0)).sum()),
        ),
    )
    return donors, cols, d, menu.identity()


def inputs(pool, spec):
    owners, cols, d, identity = choices(spec)
    build = base.build
    root = build.graphs.ROOT / "fit"
    doc = read_receipt(root / "receipt.json", build.graphs.PINS["fit"])
    require(doc["menu"] == identity, "wrong base graphs")
    idx = build.read(root, doc, "index", "<i4", tuple(doc["shape"]))
    gid = np.where(cols < 128, idx[owners[:, None], cols % 128], 0)
    first = base.encode(pool, build.native(pool, root, doc), gid)
    del idx
    spec = mixed.bank.receipt(mixed.PIN)
    index = mixed.bank.blind.io.load(mixed.bank.ROOT / "graphs.npz", spec["graphs"]).index
    add = physical.table(physical.render.read(spec["render"], "render"), index)
    gids = np.where(d.generated, index[owners, cols[:, 1] % 16], 0)
    extra = base.encode(pool, (add.atom_off, add.bond_off, add.atom, add.bond), gids)
    a, b, c, e = first
    a[d.generated, 1] = len(b) - 1 + extra[0][d.generated]
    d.data = a, np.r_[b, len(c) + extra[1][1:]], np.r_[c, extra[2]], np.r_[e, extra[3]]
    require((d.data[3][a] > 0).all(), "missing physical drawing")
    return d


@njit(cache=True)
def count(mask, v):
    """All ordered receiver changes that gain this token."""
    for i in range(len(v)):
        if mask & (1 << i):
            for j in range(len(v)):
                if not (mask & (1 << j)):
                    v[i, j] += 1


@njit(cache=True)
def compare(keys, masks, s, x, c):
    """Count additions s minus x in an ordered donor comparison."""
    j = n = 0
    for token in s:
        while j < len(x) and x[j] < token:
            j += 1
        if j < len(x) and x[j] == token:
            continue
        n += 1
        match = masks[base.cell(keys, masks, token)]
        if match:
            count(match, c)
    return n


@njit(cache=True)
def overlap(a, b, n):
    return n / (a + b - n) if n else 0.0


@njit(cache=True, nogil=True)
def align(qtable, dtable, refs, prob, uniform, start, stop, out, maximum):
    q, qo, qt, ql = qtable
    d, do, dt, dl = dtable
    w = q.shape[1]
    for row in range(start, stop):
        size = 64
        while size < 2 * np.sum(ql[q[row]]):
            size *= 2
        keys = np.empty(size, np.uint64)
        masks = np.zeros(size, np.int32)
        changes = np.zeros((w, w), np.int32)
        gain = np.empty_like(changes)
        loss = np.empty_like(changes)
        for i in range(w):
            uid = q[row, i]
            for token in qt[qo[uid] : qo[uid] + ql[uid]]:
                p = base.cell(keys, masks, token)
                keys[p] = token
                masks[p] |= 1 << i
        for m in masks:
            if m:
                count(m, changes)
        for r in range(refs.shape[1]):
            ix = refs[row, r]
            if ix < 0:
                continue
            a, b = d[ix]
            s = dt[do[a] : do[a] + dl[a]]
            x = dt[do[b] : do[b] + dl[b]]
            gain.fill(0)
            loss.fill(0)
            plus = compare(keys, masks, s, x, gain)
            minus = compare(keys, masks, x, s, loss)
            for i in range(w):
                for j in range(i):
                    if not changes[i, j] or not changes[j, i] or not uniform[row, i] or not uniform[row, j]:
                        continue
                    f = overlap(changes[i, j], plus, gain[i, j])
                    g = overlap(changes[j, i], minus, loss[j, i])
                    h = overlap(changes[j, i], plus, gain[j, i])
                    lost = overlap(changes[i, j], minus, loss[i, j])
                    direct = np.sqrt(f * g)
                    reverse = np.sqrt(h * lost)
                    maximum[row, r] = max(maximum[row, r], direct, reverse)
                    for channel in range(3):
                        weight = uniform if channel == 1 else prob
                        score = f - h if channel == 2 else direct - reverse
                        out[row, r, channel, i] += weight[row, j] * score
                        out[row, r, channel, j] -= weight[row, i] * score


def estimate(pool, q, d, raw, features, pos, anchor):
    live = pos >= 0
    prob = np.where(live, softmax(np.where(live, anchor, -1e30), axis=1), 0.0)
    uniform = live / np.maximum(1, live.sum(1, keepdims=True))
    refs = np.where(raw >= 0, d.position[raw], -1)
    sim = base.kernel(pool, q, d.data, refs)
    hit = sim[:, :, 0].max(2)
    refs = np.where(hit < 0.999999, refs, -1)
    target = sim[:, :, 0]
    margin = target - sim[:, :, 1]
    affinity = (features[:, :, 0] + features[:, :, 1]).astype(float)
    weight = (refs >= 0) * affinity**2 * np.minimum(1.0, features[:, :, 3] / 5.0)
    delta = d.delta[refs].astype(float)
    err = delta[:, :, 0] > 0
    posterior = expit(delta)
    n = len(pos)
    out = np.zeros((*refs.shape, 3, pos.shape[1]))
    maximum = np.zeros_like(weight)

    def block(i):
        align(q, d.data, refs, prob, uniform, i, min(i + 64, n), out, maximum)

    list(pool.map(block, range(0, n, 64)))
    scales = 8.0 / np.sqrt(1.0 + (weight**2).sum(1, keepdims=True))

    def vote(v, w=1.0):
        return scales * np.einsum("ijk,ij->ik", v, weight * w)

    contrast = out[:, :, 0]
    p = posterior[:, :, 0]
    joint = vote(contrast, p)
    arms = dict(
        graph=vote(target, p),
        **{"global": vote(contrast, posterior[:, :, 1])},
        joint=joint,
        independent=vote(target),
        uniform=vote(out[:, :, 1], p),
        isolated=vote(contrast, p * err),
        blind=vote(contrast),
        weak=vote(contrast, posterior[:, :, 2]),
        margin=vote(margin, p),
        correct=vote(contrast, p * ~err),
        generated=vote(contrast, p * d.generated[refs]),
        gained=vote(out[:, :, 2], p),
        reverse=-joint,
    )
    tape = np.stack(list(arms.values()))
    require(
        tuple(arms) == ARMS
        and np.allclose(joint, arms["isolated"] + arms["correct"])
        and np.allclose((joint * prob).sum(1), 0)
        and np.isfinite(tape).all()
        and not tape[:, ~live].any(),
        "bad projection",
    )
    stats = dict(
        active=int((np.ptp(joint, axis=1) > 1e-8).sum()),
        usable=int((weight > 0).any(1).sum()),
        common=int(((maximum >= 0.3) & (weight > 0)).any(1).sum()),
        errors=int(((maximum >= 0.3) & (weight > 0) & err).any(1).sum()),
        high_error=int(((maximum >= 0.3) & (weight > 0) & (p > 0.9)).any(1).sum()),
        generated=int(((maximum >= 0.3) & (weight > 0) & d.generated[refs]).any(1).sum()),
    )
    fields = np.stack(
        (
            np.where(weight > 0, maximum, 0.0).max(1),
            np.where((weight > 0) & err, maximum, 0.0).max(1),
            affinity.max(1),
            weight.sum(1),
        )
    )
    return tape, stats, fields


def binding():
    return dict(
        retrieval=base.PIN,
        parent=base.binding(),
        code=digest(__file__),
        teacher=list(teacher.PINS),
        bank=mixed.PIN,
        prior=priced.PIN,
        reader=digest(read.__file__),
        names=list(ARMS),
    )


def run(pool):
    doc = read_receipt(ROOT / "neighbors.json", base.PIN)
    require(
        doc["binding"] == base.retrieval.binding()
        and not doc["allow_evaluation"]
        and not doc["allow_promotion"],
        "stale inputs",
    )
    src = base.archive.load(ROOT / "neighbors.npz", doc["payload"])
    d = inputs(pool, doc)
    print("donors", d.stats, usage.process(), flush=True)
    outputs = {}
    panels = {}
    for role, rows, pos, anchor, raw, geometry in base.axes.axes(pool):
        key = "history" if role == "w1" else role
        require(doc["panels"][key]["owners"] == sha(raw.owners[rows]), "wrong receivers")
        q = base.encode(pool, geometry[1], geometry[0])
        tape, stats, fields = estimate(
            pool, q, d, getattr(src, key + "_neighbors"), getattr(src, key + "_features"), pos, anchor
        )
        outputs[role] = tape
        outputs[role + "_fields"] = fields
        panels[role] = dict(identity=base.contest.panel_identity(pos, anchor), **stats)
        print(role, stats, usage.process(), flush=True)
        del geometry, raw, q
    require(set(panels) == set(base.contest.PANELS) | {"validation"}, "wrong panels")
    return outputs, panels, d.stats


if __name__ == "__main__":
    spec = binding()
    with (
        usage.Scope() as scope,
        ThreadPoolExecutor(max_workers=min(3, grant())) as pool,
        threadpool_limits(limits=1),
    ):
        outputs, panels, training = run(pool)
        require(binding() == spec, "issuer drift")
        payload = base.archive.save(ROOT / "edits.npz", **outputs)
    base.archive.publish(
        ROOT / "edits.json",
        scope,
        binding=spec,
        payload=payload,
        panels=panels,
        training=training,
        allow_evaluation=False,
        allow_promotion=False,
    )
