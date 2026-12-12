"""Recover posterior action coverage on old offers and construct formula-disjoint controls."""

import argparse
import mmap
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_search as measure
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_rewire as rewire
from scripts.discovery import rel_completion_search as search
from scripts.discovery import unified_graphs as graphs
from scripts.discovery.frontier_real import require

CAPS = "543d151b61296875b0efff8ac327da360654444fc213466fa6dbfbd37b0bb99b"
REWIRE = "864f7221cb1e887569c8f7506de94a8d82d061a0f8b6e4160e2b6ebeafe5a831"
ROOT = search.ROOT / "menus"


def binding():
    return dict(
        generator=search.caps.PRICES,
        caps=CAPS,
        rewire=REWIRE,
        vocab=graphs.pack.LEX,
        old=graphs.reuse.SUPPORT,
        measure=grammar.digest(measure.__file__),
        search=grammar.digest(graphs.search.__file__),
        issuer=grammar.digest(__file__),
        allow_promotion=False,
        oracle_inventory=True,
    )


def private(args, scores, nsource):
    ids = graphs.search.best(*args, scores, False, graphs.search.K)
    z, count = measure.partition(*args, scores, nsource)
    require(len(ids) == min(count, graphs.search.K), "inconsistent support")
    a, b = np.divmod(ids, graphs.search.BASE)
    prob = np.exp(scores[a].astype(np.float64) + scores[b]) / z if count else np.empty(0, np.float64)
    return ids, prob, (z, count)


def code(lex, pool, coords, known):
    """Canonicalize only unknown route handles. Use archived physical rows where available."""
    mapping = np.full(len(pool), -1, np.int64)
    if known:
        old, prior, group = known
        start, end = old["off"][group : group + 2]
        idx = old["old"][start:end]
        cached = np.flatnonzero(idx >= 0)
        ref = idx[cached]
        code = prior["first"][ref].astype(np.int64) * graphs.search.BASE + prior["last"][ref]
        _, here, there = np.intersect1d(pool, code, assume_unique=True, return_indices=True)
        mapping[here] = cached[there]
    need = np.flatnonzero(mapping < 0)
    exact = graphs.search.certify(lex["key"], lex["length"], *(v[need] for v in coords))
    take, rev = graphs.pack.bits.unique(exact)
    if known:
        seen, pos = graphs.reuse.merge(old["exact"][start:end], exact[take])
        require(seen.all(), "route absent from archived products")
        mapping[need] = pos[rev]
        return mapping, None, None
    return rev, exact[take], take


def project(lex, index, nsource, owners, options, scores, tables, known):
    args = np.asarray(options, np.int64).reshape(-1, 2), *index[1:], lex["source"], lex["freq"]
    proposals = [private(args, scores[i], nsource) for i in owners]
    pool = np.unique(np.concatenate([p[0] for p in proposals]))
    coords = tuple(a.astype(np.int32) for a in np.divmod(pool, graphs.search.BASE))
    address, exact, take = code(lex, pool, coords, known)
    rows = {}
    for i, (route, prob, stats) in zip(owners, proposals, strict=True):
        local = address[np.searchsorted(pool, route)]
        slots, mass = measure.consolidate(route, local, prob)
        if known:
            old, _, group = known
            selectors = old["slots"][slice(*old["ptr"][i : i + 2])]
            require(np.array_equal(slots + old["off"][group], selectors), "different old private slots")
        rows[i] = slots, mass, stats, np.column_stack((route, local))
    if known:
        return rows, None, None, None
    bits = graphs.pack.encode(lex["key"], lex["length"], *(v[take] for v in coords))
    geometry = rewire.calc.scores(exact, tables)
    require(np.isfinite(geometry).all(), "invalid chemistry")
    return rows, exact, bits, geometry


def issue(profile, root):
    start = perf_counter()
    owners, formula, scores = search.prices(CAPS)
    old, _ = source.issued("structure", search.caps.PRICES)
    data = rewire.load(REWIRE)
    tables = tuple(data[k] for k in ("base", "rich", "broad", "detail"))
    del data
    prior = graphs.reuse.previous()
    prior = {k: prior[k] for k in ("first", "last")}
    lex = graphs.pack.load()
    index = graphs.wide.shape_index(lex["inventory"])
    nsource = 1 + int(lex["source"].max())
    require(lex["source"].min() >= 0, "unlisted donor")
    ready = perf_counter()
    total, anchors = len(scores), len(old["owners"])
    slots, mass, stats, routes = ([None] * total for _ in range(4))
    geometry = []
    off = [0]
    freshform, freshgrp = np.unique(formula, axis=0, return_inverse=True)
    oldform, oldgrp = np.unique(old["formula"], axis=0, return_inverse=True)
    require(np.array_equal(oldgrp.ravel(), old["group"]), "unmatched old groups")

    def tasks():
        for base, inventory, groups in ((0, oldform, oldgrp), (anchors, freshform, freshgrp)):
            active = np.arange(len(inventory))
            if profile:
                active = active[np.linspace(0, len(active) - 1, 18, dtype=int)]
            for k, options in zip(active, graphs.wide.pairs(index, inventory[active]), strict=True):
                indices = base + np.flatnonzero(groups.ravel() == k)
                known = None if base else (old, prior, k)
                yield lex, index, nsource, indices, options, scores, tables, known

    workers = grant()
    pending = 0
    with (
        (root / "bits.u8").open("xb") as b,
        (root / "exact.i32").open("xb") as x,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for rows, exact, bits, chem in graphs.bounded(pool, tasks(), project, 3 * workers):
            for i, (local, values, info, pairs) in rows.items():
                mass[i], stats[i], routes[i] = values, info, pairs
                if i >= anchors:
                    slots[i] = off[-1] + local
            if exact is not None:
                b.write(bits)
                x.write(exact)
                geometry.append(chem)
                off.append(off[-1] + len(bits))
            pending += len(rows)
            if pending >= 64:
                scores._mmap.madvise(mmap.MADV_DONTNEED)
                old["exact"]._mmap.madvise(mmap.MADV_DONTNEED)
                pending = 0

    def reduce(values):
        return np.concatenate([x for x in values if x is not None])

    oldmass, novel = reduce(mass[:anchors]), reduce(mass[anchors:])
    stats = np.array([v for v in stats if v is not None])
    finished = perf_counter()
    report = dict(
        binding=binding(),
        old_slots=len(oldmass),
        slots=len(novel),
        unique=off[-1],
        physical_actions=int(stats[:, 1].sum()),
        n=len(stats),
        load_s=ready - start,
        issue_s=finished - ready,
    )
    if not profile:
        require(len(oldmass) == len(old["slots"]) and len(stats) == total, "partial projection")
        with (root / "menu.npz").open("xb") as f:
            np.savez(
                f,
                owners=owners,
                formula=formula,
                group=freshgrp.ravel(),
                off=off,
                slots=reduce(slots),
                geometry=np.concatenate(geometry),
                stats=stats,
                oldmass=oldmass,
                mass=novel,
                ptr=np.r_[0, np.cumsum(list(map(len, slots[anchors:])))],
            )
        # Preserve each private action-to-drawing map so further studies can reuse it.
        with (root / "routes.npz").open("xb") as f:
            np.savez(f, ptr=np.r_[0, np.cumsum(list(map(len, routes)))], mapping=reduce(routes))
        report.update(
            menu=grammar.digest(root / "menu.npz"),
            exact=grammar.digest(root / "exact.i32"),
            packed=grammar.digest(root / "bits.u8"),
            routes=grammar.digest(root / "routes.npz"),
            seal_s=perf_counter() - finished,
        )
    return report


def load(pin):
    doc = source.read_receipt(ROOT / "receipt.json", pin)
    require(doc["binding"] == binding(), "different proposal code")
    _, owners, formula = search.release(CAPS)
    with np.load(checked(ROOT / "menu.npz", doc["menu"]), allow_pickle=False) as data:
        menu = dict(data)
    require(
        np.array_equal(menu["owners"], owners)
        and np.array_equal(menu["formula"], formula)
        and len(menu["slots"]) == len(menu["mass"]) == menu["ptr"][-1] == doc["slots"]
        and len(menu["geometry"]) == menu["off"][-1] == doc["unique"]
        and len(menu["oldmass"]) == doc["old_slots"],
        "changed private projection",
    )
    return menu, doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "issue"))
    profile = parser.parse_args().mode == "profile"
    with usage.Scope() as scope, TemporaryDirectory(dir=search.ROOT) as tmp:
        from pathlib import Path

        stage = Path(tmp) / "stage"
        stage.mkdir()
        report = issue(profile, stage)
        if not profile:
            stage.rename(ROOT)
    report.update(usage=usage.process(), scope=scope.report())
    print(report)
    if not profile:
        grammar.stamp(ROOT / "receipt.json", report)
