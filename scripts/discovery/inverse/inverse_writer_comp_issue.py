"""Incremental exact menu. Reuse old physical candidates across formulas, never query choices."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as wide
from scripts.discovery import inverse_writer_absent_bits as pack
from scripts.discovery import inverse_writer_absent_issue as search
from scripts.discovery import inverse_writer_bits as bits
from scripts.discovery.frontier_real import require

ROOT = wide.ROOT
PROXY = "8b31bdd44bd05c945e5b2122e4536422b0305b662df97d793030c3426cf95899"
SUPPORT = "5271681c63462eeaa84667225a1679cfd046810e70f5c5eab1c9837068e8e805"


def previous():
    data = (ROOT / "release.json").read_bytes()
    require(grammar.sha(data) == SUPPORT, "unknown release")
    meta = json.loads(data)
    path = ROOT / "menus.npz"
    exact = ROOT / "exact.i32"
    require(
        grammar.digest(path) == meta["menu"]
        and grammar.digest(exact) == meta["exact"]
        and meta["code"] == grammar.digest(search.__file__)
        and meta["role"] == wide.ROLE
        and meta["allow_promotion"] is False,
        "changed physical support",
    )
    with np.load(path, allow_pickle=False) as f:
        menu = dict(f)
    menu["exact"] = np.memmap(exact, dtype="<i4", mode="r", shape=(menu["off"][-1], meta["width"]))
    return menu


def proxy(n, count):
    raw = (ROOT / "proxy7.json").read_bytes()
    require(grammar.sha(raw) == PROXY, "unexpected fragment release")
    meta = json.loads(raw)
    path = ROOT / "proxy7.f32"
    require(
        meta["original"] == search.PROXY
        and meta["shape"] == [n, count]
        and meta["projection"] == grammar.digest(path)
        and meta["allow_promotion"] is False,
        "score order",
    )
    return np.memmap(path, dtype="<f4", mode="r", shape=(n, count))


def merge(old, drawn):
    """Both inputs are integer certificates. Use bytewise order from the previous publisher."""
    dtype = f"V{old.shape[1] * 4}"
    view = old.view(dtype).ravel()
    rows = drawn.view(dtype).ravel()
    pos = np.searchsorted(view, rows)
    seen = pos < len(view)
    seen[seen] = view[pos[seen]] == rows[seen]
    return seen, pos


def expand(old, lex, prices, k, index, options):
    owners = np.flatnonzero(old["group"] == k)
    args = (np.asarray(options, dtype=np.int64).reshape(-1, 2), *index[1:], lex["source"], lex["freq"])
    menus = [search.best(*args, prices[owner], False, search.K) for owner in owners]
    pool = np.unique(np.concatenate(menus))
    a, b = old["off"][k : k + 2]
    oldcode = old["first"][a:b].astype(np.int64) * search.BASE + old["last"][a:b]
    _, hit, prior = np.intersect1d(pool, oldcode, assume_unique=True, return_indices=True)
    mapped = np.full(len(pool), -1, np.int64)
    mapped[hit] = a + prior
    need = np.flatnonzero(mapped < 0)
    left = (pool[need] // search.BASE).astype(np.int32)
    right = (pool[need] % search.BASE).astype(np.int32)
    fresh = search.certify(lex["key"], lex["length"], left, right)
    take, rev = bits.unique(fresh)
    exact = fresh[take]
    seen, where = merge(old["exact"][a:b], exact)
    # Negative ids are placeholders, replaced after each threaded task returns.
    rel = np.where(seen, a + where, -np.cumsum(~seen))
    mapped[need] = rel[rev]
    slots = {
        owner: np.unique(mapped[np.searchsorted(pool, menu)])
        for owner, menu in zip(owners, menus, strict=True)
    }
    return slots, exact[~seen], left[take[~seen]], right[take[~seen]]


def incremental(old, lex, prices):
    index = wide.shape_index(lex["inventory"])
    choices = list(wide.pairs(index, lex["formula"]))
    physical = int(old["off"][-1])
    extra, exact, left, right, owners = [0], [], [], [], [None] * len(old["owners"])
    projected, off = [], [0]

    def task(k):
        return expand(old, lex, prices, k, index, choices[k])

    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for assigned, keys, x, y in pool.map(task, range(len(choices))):
            waiting = []
            for i, ids in assigned.items():
                slot = np.sort(np.where(ids < 0, physical + extra[-1] - ids - 1, ids))
                a, b = old["ptr"][i : i + 2]
                waiting.append(np.setdiff1d(slot, old["slots"][a:b], assume_unique=True))
                owners[i] = slot
            missing = np.unique(np.concatenate(waiting))
            projected.append(missing)
            off.append(off[-1] + len(missing))
            exact.append(keys)
            left.append(x)
            right.append(y)
            extra.append(extra[-1] + len(keys))
    data = dict(
        ptr=np.r_[0, np.cumsum(list(map(len, owners)))],
        slots=np.concatenate(owners),
        off=np.array(off),
        projection=np.concatenate(projected),
        extra=np.array(extra),
        first=np.concatenate(left),
        last=np.concatenate(right),
    )
    with (ROOT / "exact7.i32").open("xb") as f:
        for x in exact:
            f.write(x)
    with (ROOT / "menus7.npz").open("xb") as f:
        np.savez(f, **data)
    return data


def run():
    role, lex, old = wide.load(), pack.load(), previous()
    require(
        np.array_equal(old["owners"], role["owners"]) and np.array_equal(old["group"], lex["group"]),
        "owner mismatch",
    )
    prices = proxy(len(old["owners"]), len(lex["key"]))
    data = incremental(old, lex, prices)
    del prices
    drawn = pack.parallel(ROOT / "bits7.u8", lex["key"], lex["length"], data["first"], data["last"])
    return dict(
        code=grammar.digest(__file__),
        role=wide.ROLE,
        previous=SUPPORT,
        proxy=PROXY,
        exact=grammar.digest(ROOT / "exact7.i32"),
        menu=grammar.digest(ROOT / "menus7.npz"),
        bits=drawn,
        physical=len(data["first"]),
        queries=len(data["slots"]),
        reprice=len(data["projection"]),
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(process=usage.process(), scope=scope.report())
    grammar.stamp(ROOT / "release7.json", doc)
    print(doc)
