"""Compete on actual available positions of the same capped substrate."""

import json

import numpy as np
from numba import njit

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse.completion import graph
from scripts.discovery import atom_literal_council as external
from scripts.discovery import challenger_stress as archive
from scripts.discovery import series_placement_index as law

io, ROOT, corpus, site = law.io, law.ROOT, law.corpus, law.site
PIN = "ac00030a89865cc92c6a39761a999e9a0d70880e1b7ed6a52d308c3eca31978e"


def index():
    d = json.loads(checked(ROOT / "placement.json", PIN).read_bytes())
    io.require(d["program"] == io.digest(law.__file__) and d["bank"] == law.pack.links.PIN, "wrong training")
    x = io.load(ROOT / "placement.npz", d["payload"])
    by = np.bincount((x.k0 & 1023).astype(np.int32), np.diff(x.p0), minlength=1024).reshape(32, 32)
    other = by.sum(1, keepdims=True) - by
    return x.tokens, d["control"], other, ((x.k0, x.p0), (x.k1, x.p1), (x.k2, x.p2))


@njit(cache=True)
def hits(tables, env, token, exclude):
    k, p = tables
    start = env | np.uint64(token << 5)
    a = np.searchsorted(k, start)
    b = np.searchsorted(k, start | np.uint64(31), "right")
    i = np.searchsorted(k, start | np.uint64(exclude))
    seen = 0
    if i < b and k[i] == (start | np.uint64(exclude)):
        seen = p[i + 1] - p[i]
    return p[b] - p[a] - seen


@njit(cache=True)
def odds(env, f, t, h, counts, tables):
    p = counts[t, f] / (counts[t, f] + counts[h, f])
    for i in range(3):
        good = hits(tables[i], env[i], t, f)
        reference = hits(tables[i], env[i], h, f)
        p = (good + 16 * p) / (good + reference + 16)
    return p / (1 - p)


@njit(cache=True)
def evaluate(z, e, o, tokens, h, counts, tables):
    f = law.fold(z)
    seen = set()
    out = []
    for a, b, _, _, cut in corpus.pairs(z, e, o):
        if cut < 0:
            continue
        hb = corpus.digest(b)
        t = np.searchsorted(tokens, hb)
        if t == len(tokens) or tokens[t] != hb:
            continue
        pair = corpus.digest(a), hb
        if pair in seen:
            continue
        seen.add(pair)
        y, g, s, r = graph(a)
        y[r] += corpus.H
        reference = corpus.law.code(y, g, s)
        if not len(reference):
            continue
        off, nbr, bond = law.csr_of(len(y), g, s)
        total = 0.0
        current = 0.0
        n = 0
        for v in range(len(y)):
            if y[v] & 255 != y[r] & 255 or (y[v] >> 13) == 0:
                continue
            y[v] -= corpus.H
            context = law.contexts(y, off, nbr, bond, v, -1)
            y[v] += corpus.H
            value = odds(context, f, t, h, counts, tables)
            total += value
            n += 1
            if v == r:
                current = value
        if n > 1:
            out.append((corpus.digest(reference), t, len(y), np.log(n * current / total)))
    return out


def addresses(contacts):
    owners, rows, _, loc, _ = site.archive.menu.literal(("score", "mk"))
    key = rows["mk"].to_numpy().astype("S14")
    tie = rows["ik14"].to_numpy().astype("S14")
    z = rows["score"].to_numpy()
    order = archive.ordered(loc[0], key, tie, z)
    size = np.bincount(loc[0][order], minlength=len(owners))
    valid = size[:, None] > np.arange(15)
    top = order[np.where(valid, (size.cumsum() - size)[:, None] + np.arange(15), 0)]
    io.require(len(contacts[0]) == len(z), "lost W1 slots")
    yield "w1", 0, top, z[top], valid
    for i, name in enumerate(("h1", "np500")):
        base = external.incumbent(name)
        top = base.top[base.qid.argsort()]
        io.require(len(contacts[i + 1]) == len(base.score) and top.min() >= 0, "lost external slots")
        yield name, i + 1, top, base.score[top], top >= 0


def differential(parts):
    lookup = [{(k, t): (n, v) for k, t, n, v in a} for a in parts]
    scores = np.array([sum(u[-1] for u in a) for a in parts])
    exact = np.full(len(parts), np.nan)
    for i, curr in enumerate(lookup):
        shared = curr.keys() & lookup[0].keys()
        if shared:
            largest = max(curr[key][0] for key in shared)
            exact[i] = np.mean(
                [curr[key][1] - lookup[0][key][1] for key in shared if curr[key][0] == largest]
            )
    return scores, exact


def run(scope):
    graphs, contacts, _ = site.inputs()
    bank = index()
    results = {}
    cache = {}
    for name, i, top, z, valid in addresses(contacts):
        offers = contacts[i]["index"].to_numpy()[top]
        for j in np.unique(offers):
            address = (i > 0, int(j))
            if address not in cache:
                cache[address] = evaluate(*site.unpack(j, *graphs[int(i > 0)]), *bank)
        effects = [differential([cache[i > 0, int(j)] for j in row]) for row in offers]
        total, exact = (np.stack(v) for v in zip(*effects, strict=True))
        results.update(
            {name + "_total": total, name + "_exact": exact, name + "_v13": z, name + "_valid": valid}
        )
        print(name, int((total != 0).sum()), int(np.isfinite(exact[:, 1:]).sum()), flush=True)
    payload = io.save(ROOT / "placement_score.npz", **results)
    io.publish(
        ROOT / "placement_score.json",
        scope,
        payload=payload,
        index=PIN,
        program=io.digest(__file__),
        axes=external.PINS,
        n=len(cache),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
