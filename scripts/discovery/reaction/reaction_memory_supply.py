"""Production supplement training statistics only. Never expose per-owner prices."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from casmi.compile_cache import grant
from scripts.discovery import atom_deployment_graphs as graphs
from scripts.discovery import atom_deployment_release as extra
from scripts.discovery import atom_measurement_deployment as physical
from scripts.discovery import atom_measurement_deployment_release as measurement
from scripts.discovery import atom_menu_deployment as inputs
from scripts.discovery import reaction_memory_issue as issue
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

TABLE = "6cc2a9555e2bd1009dba166e38205e02adcc441ddf6aff1f69be854e14e68972"
events = issue.events
build = issue.build
bridges = events.bridges


def drawings(pool, doc, root, role, ids):
    tail = role == "deployment"
    pin = extra.PIN if tail else graphs.FIT
    d = bridges._read(role, bridges.DEPLOYMENT if tail else bridges.PINS["fit"], pin)
    require(not tail or d["prior"]["deployment_only"], "not a training supplement")
    graph = build.native(pool, root, doc, tail=tail)
    n, e = d["drawings"], d["bridges"]
    layout = dict(
        offsets=("<i4", (n + 1,)), u=("u1", (e,)), v=("u1", (e,)), mass=("<f4", (e, 2)), total=("<f4", (n,))
    )

    def get(k):
        return build.read(bridges.ROOT / role, d, k, *layout[k])

    off, u, v, mass, total = pool.map(get, layout)
    require(
        len(off) == len(graph[0]) and off[-1] == e and (ids >= 0).all() and (ids < n).all(), "bad geometry"
    )
    widths = off[ids + 1] - off[ids]
    offset = np.r_[0, np.cumsum(widths)]
    hashes = np.zeros((offset[-1], 3), np.uint64)
    split = np.zeros((offset[-1], 2), np.float32)
    events.project(0, len(ids), ids, offset, graph, (off, u, v, mass), hashes, split)
    return widths, hashes, split, total[ids]


def source(pool, *, enrichment=None):
    menu, y = inputs.load()
    doc = read_receipt(inputs.ROOT / "receipt.json", extra.PIN)
    require(
        doc["binding"] == graphs.binding()
        and doc["menu"] == menu.identity()
        and not inputs.POLICY["allow_inference"]
        and not inputs.POLICY["allow_promotion"]
        and not inputs.POLICY["allow_evaluation"]
        and inputs.POLICY["deployment_only"],
        "untrusted projection",
    )
    index = build.read(inputs.ROOT, doc, "index", "<i4", menu.sid.shape)
    rows = np.arange(len(menu.owners))
    eligible = menu.valid.copy()
    eligible[rows, y.target] = False
    rival = np.where(eligible, menu.price, -np.inf).argmax(1)
    gids = np.column_stack((index[rows, y.target], np.where(y.has_rival, index[rows, rival], 0)))
    require(
        (gids[:, 0] > 0).all()
        and (gids[:, 0] != gids[:, 1]).all()
        and np.array_equal(y.has_rival, gids[:, 1] > 0),
        "bad pair",
    )
    uid, inverse = np.unique(gids.ravel(), return_inverse=True)
    require(uid[0] == 0, "no sentinel")
    ids = inverse.reshape(gids.shape)
    f = graphs.base()
    boundary = f["counts"]["atom_off"] - 1
    mask = uid < boundary
    owners = menu.owners
    del index, menu, eligible
    first = drawings(pool, f, graphs.store.ROOT / "fit", "fit", uid[mask])
    last = drawings(pool, doc, inputs.ROOT, "deployment", uid[~mask] - boundary)
    width, hashes, split, total = (np.concatenate(pair) for pair in zip(first, last, strict=True))
    del first, last
    offset = np.r_[0, np.cumsum(width)]
    proof = physical.receipt(physical.ROOT, measurement.PIN)
    require(proof["binding"] == physical.binding(), "untrusted supplement")
    files = physical.authority()
    acquired = physical.deployment_release.load()
    x = physical.physical(acquired)
    require(files["owners"] == proof["owners"] and np.array_equal(owners, x.owners), "changed measurements")
    vocab = acquired.batch._vocab
    mapped = np.full(len(vocab), -1, np.int32)
    mapped[vocab.index("[M+H]+")] = 6
    mapped[vocab.index("[M-H]-")] = 19
    o4 = y.n_free & (acquired.formula[:, chem.ELEMENT_INDEX["O"]] >= 4)
    require(o4.sum() == 2614 and (y.n_free & y.has_rival).sum() == 3068, "wrong chemical population")
    n = 2 * len(split)
    owner = np.full(n, -1, np.int32)
    site = np.empty(n, np.int32)
    rival = np.full(n, -1, np.int32)
    mode, marked, reliable = np.zeros((3, n), np.uint8)
    events.observe(
        0,
        len(rows),
        rows,
        ids,
        offset,
        split,
        total,
        (x.owner_offsets, mapped[x.adduct]),
        (x.peak_off, x.mz, x.intensity, x.pmz),
        owner,
        site,
        rival,
        mode,
        marked,
        reliable,
    )
    keep = owner >= 0
    fold = (y.family.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) >> 62).astype(np.int32)
    require(sum(len(np.unique(y.family[fold == k])) for k in range(4)) == 68491, "split family")
    return SimpleNamespace(
        **(enrichment(x, acquired.formula, split, mapped[x.adduct]) if enrichment else {}),
        owner=owner[keep],
        site=site[keep],
        rival=rival[keep],
        mode=mode[keep],
        marked=marked[keep],
        hashes=hashes,
        fold=fold,
        family=y.family,
        groups=dict(o4=o4, nfree=y.n_free, nitrogen=~y.n_free, forced=o4 & y.forced, retained=o4 & ~y.forced),
    )


def cross_counts(key, owner, fold, y):
    """One vote per donor and key. Subtract the entire receiving component fold."""
    _, idx = np.unique(key, return_inverse=True)
    n = len(owner)
    cell = idx[:n]
    _, group, count = np.unique(
        cell * (int(owner.max()) + 1) + owner, return_inverse=True, return_counts=True
    )
    size = 4 * (int(idx.max()) + 1)
    word = cell * 4 + y
    w = 1.0 / count[group]
    all_donors = np.bincount(word, w, minlength=size).reshape(-1, 4)
    result = all_donors[idx]
    for held in range(4):
        mask = fold[:n] == held
        sub = np.bincount(word[mask], w[mask], minlength=size).reshape(-1, 4)
        where = fold == held
        result[where] -= sub[idx[where]]
    return np.maximum(result, 0)


def smooth(cnt, parent):
    return (cnt + 12 * parent) / (cnt.sum(1, keepdims=True) + 12)


def summarize(x, margin, nll, coverage, mask):
    n = len(x.owner)
    rows = mask[x.owner]
    changed = (x.rival >= 0) & (x.hashes[x.site, 2] != x.hashes[x.rival, 2])
    rivals = rows & changed
    ids = np.unique(x.owner[rivals])
    use = np.unique(x.owner[rows])

    def stats(v):
        loss = np.bincount(x.owner[rows], v[rows], minlength=len(mask))
        freq = np.bincount(x.owner[rows], minlength=len(mask))
        return issue.prior.summary(loss[use] / freq[use], x.family[use])

    def pairs(diff):
        z = np.bincount(x.owner[rivals], diff[rivals], minlength=len(mask))[ids]
        return issue.prior.accuracy(z, x.family[ids])

    def avg(v):
        return float(v[rows].mean()) if rows.any() else None

    return dict(
        owners=int(mask.sum()),
        usable=len(use),
        sites=int(rows.sum()),
        changed=len(ids),
        activated=avg(x.marked != 0),
        support={k: avg(a[:n] > 1e-7) for k, a in coverage.items()},
        nll={k: avg(v) for k, v in nll.items()},
        change={k: stats(v - nll["fit"]) for k, v in nll.items()},
        matched={k: pairs(v) for k, v in margin.items()},
    )


def estimate(x):
    tables = vars(events.archive.load(events.ROOT / "library.npz", TABLE))
    good = x.rival >= 0
    n = len(x.owner)
    which = np.r_[x.site, x.rival[good]]
    mode = np.r_[x.mode, x.mode[good]]
    fold = x.fold[np.r_[x.owner, x.owner[good]]]
    predictions = {}
    support = {}
    nll, margin = {}, {}

    def log(tag, p):
        loss = -np.log(p[np.arange(n), x.marked])
        nll[tag] = loss
        d = np.zeros(n)
        d[good] = -np.log(p[n + np.arange(good.sum()), x.marked[good]]) - loss[good]
        margin[tag] = d

    for level in range(4):
        tree = x.hashes[which, level - 1] if level else None
        key = issue.key(mode, tree) if level else mode
        keys = tables[f"key{level}"]
        idx = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
        fit = tables[f"count{level}"][idx, 0].astype(float)
        fit[keys[idx] != key] = 0

        def counts(ids):
            return cross_counts(ids, x.owner, fold, x.marked)

        b4 = counts(key)
        if not level:
            rules = dict(
                fit=fit, supply=b4, combined=fit + b4, exposure=fit + b4, local=fit, pooled=fit, mismatch=fit
            )
        else:
            pooled = counts(issue.key(mode & np.uint8(25), tree))
            require((pooled >= b4 - 1e-6).all(), "inconsistent donor stratum")
            rules = dict(
                fit=fit,
                supply=b4,
                combined=fit + b4,
                exposure=fit,
                local=fit + b4,
                pooled=fit + pooled,
                mismatch=fit + np.maximum(0, pooled - b4),
            )
            for name, values in (
                ("fit", fit),
                ("supply", b4),
                ("combined", fit + b4),
                ("pooled", pooled),
                ("mismatch", pooled - b4),
            ):
                support[f"{name}{level - 1}"] = values.sum(1)
            if level == 2:
                seen = fit[:n].sum(1) > 0
                match = b4[:n].sum(1) > 0
                strata = {"fit_seen": seen, "new": ~seen & match, "no_donors": ~seen & ~match}
        for tag, c in rules.items():
            predictions[tag] = smooth(c, predictions.get(tag, 0.25))
            if tag in ("fit", "supply", "combined"):
                log(tag + str(level - 1), predictions[tag])
    for tag, p in predictions.items():
        log(tag, p)
    owner = x.owner
    detail = {}
    for tag, mask in dict(
        **strata,
        rich=(x.mode & 4) != 0,
        sparse=(x.mode & 4) == 0,
        positive=(x.mode & 1) == 0,
        negative=(x.mode & 1) != 0,
    ).items():
        rows = x.groups["o4"][owner] & mask
        detail[tag] = dict(
            n=int(rows.sum()),
            owners=len(np.unique(owner[rows])),
            nll={k: float(v[rows].mean()) for k, v in nll.items()} if rows.any() else {},
        )
    return dict(
        summary={k: summarize(x, margin, nll, support, mask) for k, mask in x.groups.items()}, o4=detail
    )


if __name__ == "__main__":
    code = digest(__file__)
    with (
        usage.Scope() as scope,
        ThreadPoolExecutor(max_workers=min(3, grant())) as pool,
        threadpool_limits(limits=1),
    ):
        x = source(pool)
        print("sites", len(x.owner), usage.process(), flush=True)
        result = estimate(x)
        print(result["summary"]["o4"]["nll"], flush=True)
    require(code == digest(__file__), "source changed")
    events.archive.publish(
        events.ROOT / "supplement.json",
        scope,
        code=code,
        table=TABLE,
        graph=extra.PIN,
        geometry=bridges.DEPLOYMENT,
        measurement=measurement.PIN,
        allow_protected_comparison=False,
        reports=result,
        **inputs.POLICY,
    )
