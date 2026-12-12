"""Emit private complete structures under raw measured formula evidence; no answer access."""

import argparse
import mmap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion, completion_rewire, completion_search
from casmi.structure.digests import DigestStore
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_compete as membership
from scripts.discovery import join_proposals as source
from scripts.discovery import observed_transfer_inputs, observed_transfer_issue
from scripts.discovery import rel_completion_raw_caps as caps
from scripts.discovery import rel_completion_raw_edits as edits
from scripts.discovery import rel_completion_raw_lex as supply
from scripts.discovery import rel_completion_rewire as rw
from scripts.discovery import rel_completion_search_issue as calibration
from scripts.discovery import unified_graphs as graphs
from scripts.discovery.frontier_real import require

PIN = "06576294dfcf98b7c8f04e54859621850eda7452d4458797ce1216d02a213ff5"
ROOT = supply.ROOT / "products"


def binding():
    return dict(
        raw=PIN,
        controls=supply.JOINT,
        chemistry=calibration.REWIRE,
        code=grammar.digest(__file__),
        edits=grammar.digest(edits.__file__),
        transfer=grammar.digest(observed_transfer_issue.__file__),
        changes=grammar.digest(completion.__file__),
        membership=grammar.digest(membership.__file__),
        law=grammar.digest(completion_search.__file__),
        origin=list(supply.ROLES),
        allow_promotion=False,
        oracle_inventory=False,
    )


def references(role, joint):
    panel = supply.raw(role)
    arrays, menus = observed_transfer_inputs.load(role, observed_transfer_issue.INPUTS[role])
    m = menus["evidence"]
    require(
        np.array_equal(panel.ids, arrays["ids"])
        and not np.isin(m.sid[m.sid >= 0], panel.banned, kind="sort").any()
        and joint.arms[2] == "joint"
        and joint.cross[2].shape == m.sid.shape,
        "incorrect raw reference",
    )
    return panel, m, joint.cross[2]


def seeds(sid, groups, score, route):
    """Best joint and strongest distinct native-evidence survivor among supported formulas."""
    valid = (sid >= 0) & np.isin(groups, route)
    out = np.full((len(route), 2), -1, np.int64)
    if valid.any():
        top = int(np.where(valid, score, -np.inf).argmax())
        valid[top] = False
        for col, idx in enumerate([top, *np.flatnonzero(valid)[:1]]):
            out[np.flatnonzero(route == groups[idx])[0], col] = sid[idx]
    return out


def requests(meta, profile=False):
    transfer, _ = observed_transfer_issue.load(supply.JOINT)
    parts = []
    blocked = []
    offset = 0
    for i, role in enumerate(supply.ROLES):
        panel, menu, joint = references(role, transfer[role]["evidence"])
        require(meta["roles"][role]["owners"] == grammar.sha(panel.ids), "different receiver")
        blocked.append(panel.banned)
        x = supply.policy.select(panel.routes)
        keep = np.arange(len(x.owner))
        if profile:
            keep = keep[np.isin(x.owner, np.linspace(0, len(panel) - 1, 18, dtype=int))]
        group = x.group[keep]
        owner = x.owner[keep]
        off = np.r_[0, np.bincount(owner, minlength=len(panel)).cumsum()]
        chosen = np.full((len(group), 2), -1, np.int64)
        for j in np.unique(owner):
            sl = slice(*off[j : j + 2])
            chosen[sl] = seeds(menu.sid[j], menu.groups[j], joint[j], group[sl])
        parts.append(
            dict(
                owner=offset + owner,
                role=np.full(len(owner), i, np.int8),
                group=group,
                seed=chosen,
                prior=x.prior[keep],
                budget=x.budget[keep],
                route=x.route[keep],
            )
        )
        offset += len(panel)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, blocked


@njit(cache=True, nogil=True)
def flatten(codes):
    sizes = codes[:, -1].astype(np.int32)
    packed = np.empty(sizes.sum(), np.int32)
    offset = 0
    for i, n in enumerate(sizes):
        packed[offset : offset + n] = codes[i, :n]
        offset += n
    return sizes, packed


def arrange(req):
    order = np.argsort(req["group"], kind="stable")
    groups, start = np.unique(req["group"][order], return_index=True)
    return groups, np.split(order, start[1:])


def private(args, values, limit, ns):
    route = graphs.search.best(*args, values, False, limit)
    z, count = completion_search.partition(*args, values, ns)
    require(len(route) == min(count, limit), "incorrect prefix size")
    a, b = np.divmod(route, graphs.search.BASE)
    w = np.exp(values[a].astype(np.float64) + values[b]) / z if count else np.empty(0, np.float64)
    return route, w, count


def cached():
    """Optional physical features only. No prior score, receiver or choice enters proposal selection."""
    from scripts.discovery import rel_completion_issue

    old, meta, _ = source.support("structure", rel_completion_issue.STRUCTURE)
    fresh, published = calibration.load("1248575cf1d4d1bd6a62211932cad4681b29a58e39fdc467e8881c4d11164bfa")
    lookup = {}
    mappings = []
    for store, root, doc, field in (
        (old, source.ROOT / "structure", meta, "bits"),
        (fresh, calibration.ROOT, published, "packed"),
    ):
        n = doc["unique"]
        codes = np.memmap(
            checked(root / "exact.i32", doc["exact"]), mode="r", dtype="<i4", shape=(n, source.menus.WIDTH)
        )
        bits = np.memmap(
            checked(root / "bits.u8", doc[field]), mode="r", dtype="u1", shape=(n, graphs.pack.bits.WIDTH)
        )
        mappings.extend([codes, bits])
        for k, formula in enumerate(np.unique(store["formula"], axis=0)):
            a, b = store["off"][k : k + 2]
            lookup[formula.astype(np.int32).tobytes()] = (codes[a:b], bits[a:b])
    return lookup, mappings


def reuse(archived, exact, packed):
    hit = np.zeros(len(exact), bool)
    if archived is not None:
        old, data = archived
        width = old.shape[1]
        keep = np.flatnonzero(exact[:, -1] < width)
        reduced = exact[keep, :width].copy()
        reduced[:, -1] = exact[keep, -1]
        live, pos = graphs.reuse.merge(old, reduced)
        hit[keep[live]] = True
        packed[hit] = data[pos[live]]
    return hit


def produce(lex, index, ns, columns, archived, ids, pairs, req, prices):
    """Pool only physical work after owner-specific choices; coalesce exact products."""
    options = np.asarray(pairs, np.int64).reshape(-1, 2)
    args = options, *index[1:], lex["source"], lex["freq"]
    choices = [private(args, prices[req["owner"][j]], req["budget"][j], ns) for j in ids]
    pool = np.unique(np.concatenate([c[0] for c in choices]))
    a, b = (v.astype(np.int32) for v in np.divmod(pool, graphs.search.BASE))
    direct = graphs.search.certify(lex["key"], lex["length"], a, b)
    blocks = [direct]
    position = len(direct)
    mutations = {}
    for sid in np.unique(req["seed"][ids]):
        if sid < 0:
            continue
        require(columns["status"][sid] == 0, "invalid catalogue seed")
        graph = edits.inputs(grammar.graph_arrays(columns, sid))
        proposals, action = edits.candidates(*graph, direct.shape[1])
        span = slice(position, position + len(proposals))
        mutations[sid] = (span, graph, action)
        blocks.append(proposals)
        position = span.stop
    union = np.concatenate(blocks, axis=0)
    take, back = graphs.pack.bits.unique(union)
    exact = union[take]
    owner = {}
    for j, (routes, probability, count) in zip(ids, choices, strict=True):
        left = back[np.searchsorted(pool, routes)]
        changed = [back[mutations[s][0]] for s in req["seed"][j] if s >= 0]
        changed = [np.unique(v) for v in changed if len(v)]
        symbols = np.unique(np.concatenate([left, *changed]))
        mass = np.zeros((len(symbols), 6), np.float64)
        if len(left):
            loc = np.searchsorted(symbols, left)
            np.maximum.at(mass[:, 0], loc, probability)
            np.add.at(mass[:, 1], loc, probability)
            np.add.at(mass[:, 2], loc, 1)
        for v in changed:
            loc = np.searchsorted(symbols, v)
            value = 1 / (len(changed) * len(v))
            mass[loc, 3] = np.maximum(mass[loc, 3], value)
            mass[loc, 4] += value
            mass[loc, 5] += 1
        owner[j] = (symbols, mass, count)
    packed = np.empty((len(take), graphs.pack.bits.WIDTH), np.uint8)
    hit = reuse(archived, exact, packed)
    direct_rows = np.flatnonzero((take < len(direct)) & ~hit)
    chosen = take[direct_rows]
    packed[direct_rows] = graphs.pack.encode(lex["key"], lex["length"], a[chosen], b[chosen])
    for span, graph, action in mutations.values():
        rows = np.flatnonzero((take >= span.start) & (take < span.stop) & ~hit)
        if len(rows):
            packed[rows] = edits.encode(*graph, action[take[rows] - span.start])
    return owner, exact, packed, int(hit.sum())


def build(root, profile):
    started = perf_counter()
    _, meta, prices = caps.load(PIN)
    req, blocked = requests(meta, profile)
    lex, _ = supply.load(caps.VOCAB)
    width = lex["key"].shape[1] * 2 + 1
    groups, indices = arrange(req)
    grid = supply.observed_search.catalogue()
    index = graphs.wide.shape_index(lex["inventory"])
    ns = int(lex["source"].max()) + 1
    columns = grammar.model.store_columns()
    d = DigestStore()
    d.check()
    identities = d.identity
    weights = rw.load(calibration.REWIRE)
    tables = tuple(weights[k] for k in ("base", "rich", "broad", "detail"))
    del weights
    lookup, mappings = cached()
    ready = perf_counter()

    def work(g, ids, pairs):
        archived = lookup.get(grid.formula[g].astype(np.int32).tobytes())
        owner, exact, packed, reused = produce(lex, index, ns, columns, archived, ids, pairs, req, prices)
        geometry = completion_rewire.scores(exact, tables)
        which = {}
        for role in np.unique(req["role"][ids]):
            start = grid.off[g]
            n = grid.reps[g]
            physical = np.arange(start, start + n)
            skip = blocked[role]
            removed = skip[np.searchsorted(skip, start) : np.searchsorted(skip, start + n)]
            if len(removed):
                physical = np.setdiff1d(physical, removed, assume_unique=True)
            which[role] = membership.duplicates(exact, physical, identities, columns)
        rows = {}
        for j, (idx, weights, count) in owner.items():
            rows[j] = (idx, weights, count, which[req["role"][j]][idx])
        return rows, packed, geometry, flatten(exact), reused

    pairs = graphs.wide.pairs(index, grid.formula[groups].astype(np.int32))
    tasks = zip(groups, indices, pairs, strict=True)
    workers = grant()
    private_rows = [None] * len(req["owner"])
    off = [0]
    sizes = []
    physical = []
    pending = 0
    reused = 0
    with (
        (root / "exact.i32").open("xb") as x,
        (root / "bits.u8").open("xb") as b,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for rows, bits, geometry, (lengths, codes), hits in graphs.bounded(pool, tasks, work, 3 * workers):
            reused += hits
            for j, (idx, weight, count, duplicate) in rows.items():
                private_rows[j] = (off[-1] + idx, weight, count, duplicate)
            off.append(off[-1] + len(bits))
            sizes.append(lengths)
            physical.append(geometry)
            b.write(bits)
            x.write(codes)
            pending += len(rows)
            if pending >= 128:
                for table in (prices, *mappings):
                    table._mmap.madvise(mmap.MADV_DONTNEED)
                cache.release_random()
                pending = 0
    cache.release_random()
    issued = perf_counter()
    slots, masses, counts, duplicates = zip(*private_rows, strict=True)
    mass = np.concatenate(masses)
    ptr = np.r_[0, np.cumsum(list(map(len, slots)))]
    length = np.concatenate(sizes)
    duplicate = np.concatenate(duplicates)
    require((mass[:, 2::3].sum(1) > 0).all() and ptr[-1] == len(mass) == len(duplicate), "unknown proposal")
    report = dict(
        binding=binding(),
        roles=meta["roles"],
        groups=len(groups),
        requests=len(req["owner"]),
        reused=reused,
        users=len(np.unique(req["owner"])),
        physical=off[-1],
        width=width,
        values=int(length.sum()),
        slots=len(mass),
        direct=int((mass[:, 2] > 0).sum()),
        edits=int((mass[:, 5] > 0).sum()),
        both=int(((mass[:, 2] > 0) & (mass[:, 5] > 0)).sum()),
        duplicates=int(duplicate.sum()),
        actions=int(sum(counts)),
        load_s=ready - started,
        issue_s=issued - ready,
    )
    if not profile:
        with (root / "menu.npz").open("xb") as f:
            np.savez(
                f,
                **req,
                ptr=ptr,
                slots=np.concatenate(slots),
                mass=mass,
                counts=counts,
                duplicate=duplicate,
                groups=groups,
                off=off,
                length=length,
                geometry=np.concatenate(physical),
            )
        report.update(
            menu=grammar.digest(root / "menu.npz"),
            exact=grammar.digest(root / "exact.i32"),
            bits=grammar.digest(root / "bits.u8"),
            save_s=perf_counter() - issued,
        )
    return report


def load(pin):
    doc = source.read_receipt(ROOT / "receipt.json", pin)
    require(doc["binding"] == binding(), "changed product policy")
    with np.load(checked(ROOT / "menu.npz", doc["menu"]), allow_pickle=False) as data:
        menu = dict(data)
    require(
        len(menu["slots"]) == doc["slots"] == len(menu["mass"]) == menu["ptr"][-1]
        and len(menu["length"]) == doc["physical"] == menu["off"][-1] == len(menu["geometry"])
        and menu["length"].sum() == doc["values"]
        and menu["ptr"][0] == 0
        and np.all(np.diff(menu["owner"]) >= 0),
        "changed product ledgers",
    )
    return menu, doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "issue"))
    profile = parser.parse_args().mode == "profile"
    with usage.Scope() as scope, TemporaryDirectory(dir=supply.ROOT) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        doc = build(stage, profile)
        if not profile:
            stage.rename(ROOT)
    doc.update(usage=usage.process(), scope=scope.report())
    print(doc)
    if not profile:
        grammar.stamp(ROOT / "receipt.json", doc)
