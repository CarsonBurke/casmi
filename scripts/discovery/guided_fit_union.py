"""Probe the strongest direct K1 competition within the joint visible support, including aliases."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import guided_fit_challenge as test
from scripts.discovery import guided_fit_materialize as source
from scripts.discovery.refit_model_data import digest, require

ROOT = test.ROOT
BANK = "290c79681591da0b7216b650db72cbbef2cff6b7a55cf7404dcc8f44e3575524"
REPORT = "fb3e9eaff51e276f4e3af7444cd134c3f3dffbcddabee8b1868858b9a2043dd6"
issue = test.issue


def inventory(rows):
    h = test.store.original.load(test.H)
    g = test.store.load(BANK)
    require(
        np.array_equal(h.owners, g.owners)
        and np.array_equal(h.original, g.original)
        and np.array_equal(h.indexed, g.indexed),
        "shifted outcomes",
    )
    withdraw = h.original < 15
    k = np.where(withdraw, h.original + 1, 0)
    a = h.target(k) < 23
    b = g.target(k) < 23
    stats = {}
    for name, mask in dict(withdrawn=withdraw, miss=h.indexed & ~withdraw, natural=~h.indexed).items():
        for suffix, take in (("", mask), ("_held", mask & h.held)):
            stats[name + suffix] = dict(
                n=int(take.sum()),
                h=int((a & take).sum()),
                guided=int((b & take).sum()),
                both=int((take & a & b).sum()),
                union=int((take & (a | b)).sum()),
            )
    print(stats, flush=True)

    def compact(bank, d):
        v = bank.view()
        p = np.where(v.valid[rows, 15:], v.position[rows, 15:] % 144 - 128, 0)
        index = np.where(v.valid[rows, 15:], d.index[rows[:, None], p], 0)
        return index, np.r_[np.uint64(0), d.sk][index]

    first = source.render.draw.load(source.render.PIN)
    x, u = compact(h, first)
    del first
    ref = test.store.receipt(BANK)
    doc = source.read("render", ref["render"])
    second, _ = source.draw.load(doc["draw"])
    y, v = compact(g, second)
    del second
    same = (u[:, :, None] == v[:, None, :]) & (u[:, :, None] != 0)

    def keys(index, mask, graph):
        ids = np.unique(index[mask])
        words = np.zeros(len(graph.off), "S14")
        if len(ids):
            words[ids] = chem.MetricKeys().keys(source.alias.names(graph, ids), workers=grant(), chunk=16)
            require((words[ids] != b"").all(), "unknown metric")
        return words[index]

    a = keys(x, same.any(2), source.render.read(test.store.original.receipt(test.H)["render"], "render"))
    b = keys(y, same.any(1), source.io.load(ROOT / "render.npz", doc["payload"]))
    duplicate = same & (a[:, :, None] == b[:, None, :])
    require((duplicate.sum(1) <= 1).all() and (duplicate.sum(2) <= 1).all(), "ambiguous active aliases")
    stats["overlap"] = int(duplicate.sum())
    return duplicate, stats


def run(scope):
    raw = issue.events.physical.load("fit")
    menu, labels, i, pos, _ = issue.validation()
    keep = (labels.target[i] >= 0) & (labels.target[i] < 7)
    rows = i[keep]
    y = labels.target[rows]
    pos = pos[keep]
    dup, stats = inventory(rows)
    spec = test.probe.read_receipt(issue.ROOT / "challenge.json", test.probe.grade.PIN)
    require(
        spec["binding"] == issue.contract() and np.array_equal(raw.owners, menu.owners), "invalid exposure"
    )
    table = vars(test.probe.archive.load(issue.ROOT / "library.npz", spec["table"]))
    prior = json.loads(checked(ROOT / "challenge.json", REPORT).read_bytes())
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        base = test.describe(issue.standard(pool, "fit", menu, pos), rows, raw, table)
    tails = []
    valid = []
    fair = test.probe.grade.fair
    for name, src, pin in (("H", test.store.original, test.H), ("guided", test.store, BANK)):
        geom, mask = test.local(src, pin, rows)
        z = test.describe(geom, rows, raw, table)
        del geom
        score = np.column_stack((base["score"][:, :7], z["score"]))
        rr = fair(score, np.column_stack((pos[:, :7] >= 0, mask)), y)
        require(abs(rr.mean() - prior["stats"][name]["rr"]) < 1e-10, "different population")
        tails.append(z)
        valid.append(mask)
    h, g = tails
    a, b, c = np.nonzero(dup)
    better = g["score"][a, c] > h["score"][a, b]
    valid[0][a[better], b[better]] = False
    valid[1][a[~better], c[~better]] = False
    z = {k: np.column_stack((base[k], h[k], g[k])) for k in base}
    active = np.column_stack((pos >= 0, *valid))
    scores = np.where(active, z["score"], -np.inf)
    choice = np.argsort(-scores[:, 7:], kind="stable")[:, :8] + 7
    order = np.column_stack((np.broadcast_to(np.arange(7), choice[:, :7].shape), choice))
    picked = {k: np.take_along_axis(v, order, axis=1) for k, v in z.items()}
    live = np.take_along_axis(active, order, axis=1)
    require(live.all(), "short control")
    summary, rr = test.compare(picked, live, y, labels.family[rows])
    summary["sources"] = np.bincount(((choice - 7) // 8).ravel(), minlength=3).tolist()
    fixed = fair(base["score"], pos >= 0, y)
    summary["delta_db"] = test.frontier.interval(rr - fixed, labels.family[rows])
    print(summary, flush=True)
    source.io.publish(
        ROOT / "union.json",
        scope,
        release=BANK,
        prior=REPORT,
        h=test.H,
        program=digest(__file__),
        coverage=stats,
        hard=summary,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
