"""Fixed hypothesis slots under literal shared graph agreement, without held outcome access."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import local_transduction as law
from casmi.structure import certify, pickled
from scripts.discovery import atom_context_store as store
from scripts.discovery import atom_menu_inputs as menu
from scripts.discovery import valence_guided_align as guided
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = guided.source.ROOT / "v13"
IO = guided.io
PIN = "62d2877905ea37fda8fe3495c9d99c0334b3c09535a444bdce3ff7aeb2cf2471"
SCORES = ("native", "measured", "both_measured")
SCALES = (0.125, 0.25, 0.5)


def inputs():
    receipt = read_receipt(guided.ROOT / "receipt.json", PIN)
    require(
        receipt["program"] == digest(guided.__file__) and receipt["arms"] == list(guided.ARMS),
        "foreign guided arm",
    )
    scores = IO.load(guided.ROOT / "prices.npz", receipt["payload"]).scores
    x, raw, _ = guided.first.inputs()
    return x, raw, scores


@njit(cache=True, nogil=True)
def materialize(i, ao, bo, atom, bond):
    z = np.empty(ao[i + 1] - ao[i], np.int64)
    for j in range(len(z)):
        v = atom[ao[i] + j]
        z[j] = pickled.ATOMIC_NUMBERS[v & 15] | (((v >> 11) & 31) << 8) | (((v >> 7) & 15) << 13)
    b = bond[bo[i] : bo[i + 1]]
    e = np.empty((len(b), 2), np.int64)
    o = np.empty(len(b), np.int64)
    for j, v in enumerate(b):
        e[j, 0] = v & 255
        e[j, 1] = (v >> 8) & 255
        o[j] = (((v >> 16) - 1) & 3) + 1
    return law.code(z, e, o)


@njit(cache=True, nogil=True)
def search(rows, columns, lookup, keys, off, raw):
    out = np.full(len(rows), -1, np.int32)
    for j, i in enumerate(rows):
        word = materialize(i, *columns)
        if not len(word):
            out[j] = -2
            continue
        h = certify.digest(word)
        k = np.searchsorted(lookup, h)
        if k < len(lookup) and lookup[k] == h:
            pos = keys[k]
            if not np.array_equal(word, raw[off[pos] : off[pos + 1]]):
                raise ValueError("digest collision")
            out[j] = pos
    return out


def resolve(table, indices, tag, x, raw):
    n = np.searchsorted(x.owner, len(table.owners))
    live = np.unique(x.slots[:n])
    order = live[np.argsort(x.digest[live])]
    lookup = x.digest[order]
    require(np.all(lookup[1:] > lookup[:-1]), "ambiguous products")
    g = store.load("w1", store.PINS["w1"], table, device="cpu")
    columns = tuple(getattr(g, k).numpy() for k in ("atom_off", "bond_off", "atom", "bond"))
    ids = g.index.numpy().reshape(table.sid.shape)[indices]
    require((ids > 0).all(), "missing physical row")
    unique, back = np.unique(ids[tag], return_inverse=True)

    def task(ix):
        return search(ix, columns, lookup, order, x.off, raw)

    with ThreadPoolExecutor(grant()) as pool:
        matched = np.concatenate(list(pool.map(task, np.array_split(unique, 128))))
    graph = np.full(len(tag), -1, np.int32)
    graph[tag] = matched[back.ravel()]
    owner = indices[0].astype(np.int64)
    key = (x.owner[:n].astype(np.int64) << 32) + x.slots[:n]
    require(np.all(key[1:] > key[:-1]), "nonmonotone graph ledger")
    target = (owner << 32) + graph
    slot = np.minimum(np.searchsorted(key, target), n - 1)
    index = np.where((graph >= 0) & (key[slot] == target), slot, -1)
    require((index[~tag] == -1).all(), "member contact")
    return index, dict(
        drawings=len(unique),
        hypotheses=int(tag.sum()),
        refused=int((matched == -2).sum()),
        agreements=int((index >= 0).sum()),
    )


def rankings(owner, tie, base, hyp, idx, scores, top):
    before = np.lexsort((tie, -base, owner))
    yield "v13", before
    hit = idx >= 0

    def permute(use, value):
        eligible = before[use[before]]
        changed = before.copy()
        changed[use[before]] = eligible[np.lexsort((-value[eligible], owner[eligible]))]
        return changed

    for key in SCORES:
        z = scores[idx, guided.ARMS.index(key)]
        if key == "both_measured":
            yield "standalone", permute(hit, z)
        for scale in SCALES:
            yield f"{key}_{scale}", permute(hit, base + scale * z)
    yield "support_first", permute(hyp, hit.astype(np.int32))
    for scale in (0.5, 1.0):
        yield f"support_{scale}", permute(hyp, base + scale * hit)
    for scale in (1.0, 2.0):
        yield f"top25_{scale}", permute(hyp, base + scale * (hit & top[idx]))


def run():
    start = perf_counter()
    x, raw, scores = inputs()
    m = menu.w1()
    owners, part, drawings, loc, _ = menu.literal(("member", "written", "score"))
    header = read_receipt(guided.source.ROOT / "receipt.json", guided.source.PIN)
    require(
        np.array_equal(owners, m.owners)
        and sha(owners) == header["reports"]["history"]["owners"]
        and np.array_equal(m.sid[loc], drawings),
        "index mismatch",
    )
    hyp = ~(part["member"] & ~part["written"]).to_numpy()
    idx, report = resolve(m, loc, hyp, x, raw)
    print(report, perf_counter() - start, flush=True)
    owner = loc[0]
    n = np.searchsorted(x.owner, len(owners))
    order = np.lexsort((-scores[:n, guided.ARMS.index("both_measured")], x.owner[:n]))
    top = np.zeros(n, bool)
    top[order] = np.arange(n) - np.searchsorted(x.owner[:n], x.owner[order]) < 25
    base = part["score"].to_numpy().astype(np.float64)
    tie = part["ik14"].to_numpy().astype("S14")
    out = {}
    for name, positions in rankings(owner, tie, base, hyp, idx, scores[:n], top):
        if name != "v13":
            previous = out["v13"]
            require(
                np.array_equal(owner[positions], owner[previous])
                and np.array_equal(hyp[positions], hyp[previous])
                and np.array_equal(positions[~hyp[positions]], previous[~hyp[previous]]),
                "slot changed",
            )
        out[name] = positions.astype(np.int32)
    return dict(
        control=PIN,
        graph=store.PINS["w1"],
        program=digest(__file__),
        menu=m.identity(),
        owner=sha(owner),
        tie=sha(tie),
        base=sha(base),
        report=report,
        arms=list(out),
        payload=IO.save(ROOT / "orders.npz", index=idx, hyp=hyp, **out),
        elapsed=perf_counter() - start,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        IO.publish(ROOT / "receipt.json", scope, **run())
