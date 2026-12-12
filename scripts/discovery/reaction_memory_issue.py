"""Frozen empirical reaction likelihood against independently issued top-15 opponents."""

import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from numba import njit
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_challenge_issue as contest
from scripts.discovery import atom_local_issue as literal
from scripts.discovery import reaction_memory_score as prior
from scripts.discovery.refit_model_data import digest, require

events = prior.events
ROOT = events.ROOT
NAME = "reaction_memory"
CHALLENGE_CONTROLS = ("swap", "collapsed", "strong", "centered")
ARMS = contest.names(sys.modules[__name__])
build = events.inventory.native
bridges = events.bridges
local = literal.data


def key(mode, hashes):
    """Salt the environmental fingerprint with a deterministic exposure code."""
    return hashes ^ ((mode.astype(np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15))


def fit():
    x = prior.load()
    tab = {}
    for r in range(4):
        ids = x.mode if r == 0 else key(x.mode, x.hashes[x.site, r - 1])
        keys, inverse = np.unique(ids, return_inverse=True)
        if r:
            require(
                len(np.unique(np.stack([x.mode.astype(np.uint64), x.hashes[x.site, r - 1]], axis=1), axis=0))
                == len(keys),
                "salt collision",
            )
        _, grp, names = np.unique(
            inverse.astype(np.int64) * len(x.rows) + x.owner, return_inverse=True, return_counts=True
        )
        weights = 1.0 / names[grp]
        freq = np.stack(
            [
                np.bincount(4 * inverse.astype(np.int64) + v, weights, minlength=len(keys) * 4).reshape(-1, 4)
                for v in (x.marked, x.reliable)
            ],
            axis=1,
        )
        tab[f"key{r}"] = keys
        tab[f"count{r}"] = freq.astype(np.float32)
    return tab


def estimates(tables, hashes, mode):
    parent = np.full((len(mode), 2, 4), 0.25)
    for r in range(4):
        idx = mode if r == 0 else key(mode, hashes[:, r - 1])
        keys = tables[f"key{r}"]
        address = np.minimum(np.searchsorted(keys, idx), len(keys) - 1)
        counts = tables[f"count{r}"][address]
        counts[keys[address] != idx] = 0
        parent = (counts + 12 * parent) / (counts.sum(2, keepdims=True) + 12.0)
        yield parent


def standard(pool, role, menu, pos):
    root = build.graphs.ROOT / role
    pin = build.graphs.PINS[role]
    doc = build.read_receipt(root / "receipt.json", pin)
    require(doc["menu"] == menu.identity() and doc["shape"] == list(menu.sid.shape), "menus changed")
    index = build.read(root, doc, "index", "<i4", (doc["counts"]["index"],))
    address = np.where(pos >= 0, index[pos], 0)
    require(np.array_equal(pos >= 0, address > 0), "graph addresses")
    graph = build.native(pool, root, doc)
    d = bridges._read(role, bridges.PINS[role], pin)
    n = d["drawings"]
    e = d["bridges"]
    layout = {
        "offsets": ("<i4", (n + 1,)),
        "u": ("u1", (e,)),
        "v": ("u1", (e,)),
        "mass": ("<f4", (e, 2)),
        "total": ("<f4", (n,)),
    }

    def column(k):
        return build.read(bridges.ROOT / role, d, k, *layout[k])

    b = tuple(pool.map(column, layout))
    return address, graph, b


def validation():
    m, y = events.inventory.inputs.fit()
    rows = np.flatnonzero(y.validation)
    require(len(rows) == 4008 and not np.isin(y.family[rows], y.family[y.train]).any(), "invalid held roles")
    pos = np.where(m.valid[rows, :15], rows[:, None] * m.valid.shape[1] + np.arange(15), -1)
    anchor = np.where(pos >= 0, m.price.ravel()[pos], 0.0).astype(float)
    return m, y, rows, pos, anchor


def axes(pool):
    m, _, rows, pos, anchor = validation()
    x = events.physical.load("fit")
    require(np.array_equal(m.owners, x.owners), "held measurement mismatch")
    yield "validation", rows, pos, anchor, x, standard(pool, "fit", m, pos)
    del x, m
    menus = contest.axes()
    for src, roles in (("history", ("history", "w1")), ("prospective", ("prospective",))):
        x = events.physical.load(src)
        for role in roles:
            m = menus[role]
            require(np.array_equal(m.owners, x.owners), "mismatched measurements")
            pos, scores = contest.layout.data.axes(m)
            contest.shared.validate_positions(m.valid, pos)
            anchor = np.where(pos >= 0, scores.ravel()[pos], 0.0)
            yield role, np.arange(len(pos)), pos, anchor, x, standard(pool, role, m, pos)
    del menus, m, x
    spec = build.read_receipt(literal.ROOT / "bridges.json", literal.BRIDGES)
    require(
        spec["inputs"] == literal.literal.INPUT
        and not spec["allow_evaluation"]
        and not spec["allow_promotion"],
        "literal bridge scope",
    )
    proof = build.read_receipt(local.ROOT / "inputs.json", literal.literal.INPUT)
    require(
        proof["archive"] == local.PREPARED and not proof["allow_evaluation"] and not proof["allow_promotion"],
        "literal scope",
    )
    files = proof["files"]
    z = events.archive.load(local.ROOT / "graphs.npz", files["graphs"])
    b = events.archive.load(literal.ROOT / "bridges.npz", spec["sha256"])
    g = (z.atom_off, z.bond_off, z.atom, z.bond)
    geom = (b.offsets, b.u, b.v, b.mass, b.total)
    for role in local.PANELS:
        x = events.archive.load(local.ROOT / f"{role}.npz", files[role])
        a = contest.literal.incumbent(role)
        col, shape = literal.literal.emit.menus.addresses(x.owner, len(x.owners))
        require(
            np.array_equal(a.qid, x.owners)
            and np.array_equal(a.owner, x.owner)
            and np.array_equal(a.positions, np.ravel_multi_index((x.owner, col), shape)[a.top]),
            "literal address mismatch",
        )
        yield role, np.arange(len(a.qid)), a.positions, a.score[a.top], x, (x.index[a.top], g, geom)


def observations(rows, raw, inputs):
    address, graph, geom = inputs
    uid, restore = np.unique(address.ravel(), return_inverse=True)
    off = geom[0]
    lengths = off[uid + 1] - off[uid]
    base = np.r_[0, np.cumsum(lengths)]
    hashes = np.zeros((base[-1], 3), np.uint64)
    split = np.zeros((base[-1], 2), np.float32)
    events.project(0, len(uid), uid, base, graph, geom[:4], hashes, split)
    # Different queries can contain the same drawing. Expand only K1 addresses.
    width = lengths[restore]
    edges = np.r_[0, 0, np.cumsum(width)]
    active = np.repeat(base[restore] - edges[1:-1], width) + np.arange(edges[-1])
    n = 2 * len(active)
    owner = np.full(n, -1, np.int32)
    site, rival = np.empty((2, n), np.int32)
    rival.fill(-1)
    mode, y, reliable = np.zeros((3, n), np.uint8)
    ids = np.zeros((len(restore), 2), np.int32)
    ids[:, 0] = np.arange(1, len(restore) + 1)
    total = np.r_[np.float32(0.0), geom[-1][address.ravel()]]
    events.observe(
        0,
        len(ids),
        np.repeat(rows, address.shape[1]),
        ids,
        edges,
        split[active],
        total,
        (raw.owner_offsets, raw.adduct),
        (raw.peak_off, raw.mz, raw.intensity, raw.pmz),
        owner,
        site,
        rival,
        mode,
        y,
        reliable,
    )
    good = owner >= 0
    index = active[site[good]]
    return SimpleNamespace(
        slot=owner[good],
        mass=split[index],
        hashes=hashes[index],
        mode=mode[good],
        outcome=y[good],
        strong=reliable[good],
    )


@njit(cache=True)
def contest_values(offset, slot, mass, mode, outcome, strong, base, endpoint, final, prob, uniform):
    n, w = prob.shape
    score = np.zeros((11, n, w))
    pairs = diff = 0
    for i in range(n):
        for a in range(offset[i], offset[i + 1]):
            k = slot[a] % w
            y = outcome[a]
            score[3, i, k] += final[a, 0, y] - np.log(base[a, 0, y])
            for b in range(a + 1, offset[i + 1]):
                j = slot[b] % w
                if (
                    j == k
                    or mode[a] != mode[b]
                    or abs(mass[a, 0] - mass[b, 0]) > 0.0002
                    or abs(mass[a, 1] - mass[b, 1]) > 0.0002
                ):
                    continue
                pairs += 1
                diff += int(y != outcome[b])
                null = 0.0
                for r in range(4):
                    null += base[a, 0, r] * (final[a, 0, r] - final[b, 0, r])
                low = raw = direction = flipped = robust = 0.0
                for s in (a, b):
                    t = outcome[s]
                    margin = final[a, 0, t] - final[b, 0, t]
                    raw += 0.5 * margin
                    low += 0.5 * (endpoint[a, 0, t] - endpoint[b, 0, t])
                    if t == 1 or t == 2:
                        left = np.logaddexp(final[a, 0, 1], final[a, 0, 2])
                        right = np.logaddexp(final[b, 0, 1], final[b, 0, 2])
                        direction += 0.5 * (margin - left + right)
                        t = 3 - t
                    flipped += 0.5 * (final[a, 0, t] - final[b, 0, t])
                    robust += 0.5 * (final[a, 1, strong[s]] - final[b, 1, strong[s]])
                margins = (
                    null,
                    low,
                    raw,
                    0.0,
                    raw,
                    direction,
                    raw - null,
                    flipped,
                    raw - direction,
                    robust,
                    raw - null,
                )
                for arm in range(11):
                    weight = uniform if arm == 4 or arm == 6 else prob
                    score[arm, i, k] += margins[arm] * weight[i, j]
                    score[arm, i, j] -= margins[arm] * weight[i, k]
    return score, pairs, diff


def price(z, pos, anchor, tables):
    require(
        ARMS
        == (
            "graph",
            "global",
            "joint",
            "independent",
            "uniform",
            "isolated",
            "blind",
            "swap",
            "collapsed",
            "strong",
            "centered",
        ),
        "arm drift",
    )
    base, e, _, p = estimates(tables, z.hashes, z.mode)
    live = pos >= 0
    prob = np.where(live, softmax(np.where(live, anchor, -1.0e30), axis=1), 0.0)
    uniform = live / np.maximum(1, live.sum(1, keepdims=True))
    offsets = np.r_[0, np.bincount(z.slot // pos.shape[1], minlength=len(pos)).cumsum()]
    tape, pairs, diff = contest_values(
        offsets, z.slot, z.mass, z.mode, z.outcome, z.strong, base, np.log(e), np.log(p), prob, uniform
    )
    require(
        (np.abs((tape[2] * prob).sum(1)) < 1.0e-9).all()
        and not tape[:, ~live].any()
        and np.isfinite(tape).all(),
        "posterior imbalance",
    )
    return tape, dict(
        events=len(z.slot), pairs=pairs, mismatches=diff, active=int((np.ptp(tape[2], axis=1) > 1.0e-8).sum())
    )


def contract():
    return dict(
        events=prior.PIN,
        source=digest(__file__),
        estimator=digest(prior.__file__),
        names=list(ARMS),
        anchors=digest(contest.__file__),
        graph=build.graphs.PINS,
        bridges=bridges.PINS,
        acquisitions=events.physical.PINS,
        literal=literal.literal.INPUT,
        local=literal.BRIDGES,
        incumbent=contest.literal.PINS,
    )


def run(pool, scope):
    spec = contract()
    counts = fit()
    outputs = {}
    panels = {}
    for role, rows, pos, anchor, raw, geometry in axes(pool):
        ident = contest.panel_identity(pos, anchor)
        z = observations(rows, raw, geometry)
        tape, stats = price(z, pos, anchor, counts)
        panels[role] = dict(identity=ident, **stats)
        outputs[role] = tape
        print(role, stats, usage.process(), flush=True)
        del geometry, raw, z
    require(set(panels) == set(contest.PANELS) | {"validation"} and contract() == spec, "panel drift")
    table = events.archive.save(ROOT / "library.npz", **counts)
    payload = events.archive.save(ROOT / "challenge.npz", **outputs)
    events.archive.publish(
        ROOT / "challenge.json",
        scope,
        binding=spec,
        table=table,
        payload=payload,
        panels=panels,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with (
        usage.Scope() as scope,
        ThreadPoolExecutor(max_workers=min(3, grant())) as pool,
        threadpool_limits(limits=1),
    ):
        run(pool, scope)
