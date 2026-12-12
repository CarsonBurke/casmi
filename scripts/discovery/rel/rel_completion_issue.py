"""Issue separate equal-cost conditional menus, then materialize each new graph once."""

from __future__ import annotations

import argparse
import json
import mmap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion, terminal_start
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_graphs
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion as policy
from scripts.discovery import rel_completion_caps as caps
from scripts.discovery import unified_graphs as graphs
from scripts.discovery import unified_writer as writer
from scripts.discovery.frontier_real import require

STRUCTURE = "ebf8fbcd5ea96e66048653b2af0c6222cf837520de23c6d56e91e23885fe10b8"
OTHER = "ffc730999277a8d58dc38c8780a207aed7fb7a62384501ff49c0b3841f6adb49"
ROOT = caps.ROOT
WIDTH = source.menus.WIDTH


def binding():
    return dict(
        allow_promotion=False,
        oracle_inventory=True,
        source=caps.PRICES,
        headers=caps.FRAGMENTS,
        projection=graphs.pack.LEX,
        caches=[STRUCTURE, OTHER, graphs.reuse.SUPPORT, writer.MENU],
        proposal=grammar.digest(policy.__file__),
        messages=grammar.digest(completion.__file__),
        selector=grammar.digest(terminal_start.__file__),
        restore=grammar.digest(caps.__file__),
        code=grammar.digest(__file__),
        arms=list(completion.ARMS),
        count=[policy.SEEDS, policy.ENDS, policy.RETRIEVE, policy.REWRITE],
    )


def cached(menu, lex):
    """Only physical features are reused across releases. No labels or other models' scores."""
    inventory, base = graphs.align(menu["formula"], lex, graphs.reuse.previous())
    require(np.array_equal(menu["group"], base["group"]), "different formula axis")
    meta = json.loads(checked(graphs.reuse.ROOT / "release.json", graphs.reuse.SUPPORT).read_bytes())
    base["packed"] = np.memmap(
        checked(graphs.reuse.ROOT / "bits.u8", meta["projection"]["sha"]),
        dtype="u1",
        mode="r",
        shape=(len(base["exact"]), join_graphs.WIDTH),
    )
    physical = [base, join_graphs.physical(writer.ROOT, *writer.support(), menu["group"])]
    for name, pin in zip(("structure", "both"), (STRUCTURE, OTHER), strict=True):
        data, meta, _ = source.support(name, pin)
        physical.append(join_graphs.physical(source.ROOT / name, data, meta, menu["group"]))
    return inventory, physical


def project(k, physical, extra):
    if not extra:
        return (
            np.empty((0, WIDTH), np.int32),
            np.empty((0, join_graphs.WIDTH), np.uint8),
            np.empty(0, np.int32),
            np.zeros(len(physical) + 1, dtype=np.int64),
        )
    raw = np.frombuffer(b"".join(row[0] for row in extra), "<i4").reshape(-1, WIDTH)
    take, inverse = graphs.pack.bits.unique(raw)
    exact = raw[take]
    output = np.empty((len(exact), join_graphs.WIDTH), np.uint8)
    waiting = np.ones(len(exact), bool)
    counts = []
    for table in physical:
        found = join_graphs.aligned_rows(table, k, exact)
        used = (found >= 0) & waiting
        output[used] = table["packed"][found[used]]
        counts.append(used.sum())
        waiting[used] = False
    counts.append(waiting.sum())
    if waiting.any():
        parts = [item for i in take[waiting] for item in extra[i][1:]]
        lengths = np.fromiter(map(len, parts), dtype=np.int32)
        keys = np.zeros((len(parts), lengths.max()), np.int32)
        for j, key in enumerate(parts):
            keys[j, : len(key)] = key
        ids = np.arange(0, len(keys), 2, dtype=np.int32)
        output[waiting] = graphs.pack.encode(keys, lengths, ids, ids + 1)
    return exact, output, inverse, np.array(counts)


def check(handle, ptr, limit):
    require(handle.shape == (len(completion.ARMS), ptr[-1]), "invalid ablation shape")
    chosen = handle[handle < 0]
    require(
        len(np.unique(chosen)) == limit[-1] and (chosen >= -limit[-1]).all(),
        "unpriced trial",
    )
    for i in range(len(ptr) - 1):
        start, stop = ptr[i : i + 2]
        a, b = limit[i : i + 2]
        rows = handle[:, start:stop]
        require(
            (((rows >= start) & (rows < stop)) | ((rows >= -b) & (rows < -a))).all(),
            "foreign scored slot",
        )
        require((np.diff(np.sort(rows, 1), axis=1) != 0).all(), "repeated slot")


def route_map(decisions, control, extra):
    """Positive indices address original slots. Negative indices use -(novel slot + 1)."""
    return np.where(decisions >= 0, decisions + control, decisions - extra)


def build(root, profile):
    start = perf_counter()
    base, costs = source.issued("structure", caps.PRICES)
    require(len(costs) == 1378003 and len(base["owners"]) == 1470, "different challenge")
    lex = graphs.pack.load()
    index = graphs.wide.shape_index(lex["inventory"])
    postings = policy.Postings.build(lex, index)
    prices, query = caps.scores(), caps.queries()
    inventory, physical = cached(base, lex)
    mappings = [base["exact"], prices]
    for table in physical:
        mappings.extend((table["packed"], table["exact"]))
    active = np.arange(len(inventory))
    if profile:
        nonempty = np.flatnonzero(np.diff(base["off"]))
        active = nonempty[np.linspace(0, len(nonempty) - 1, 48, dtype=int)]
    tasks = zip(active, graphs.wide.pairs(index, inventory[active]), strict=True)

    def task(k, candidate_pairs):
        ids = np.flatnonzero(base["group"] == k)
        proposals, extra, counts = [], [], []
        pairs = np.asarray(candidate_pairs, np.int64).reshape(-1, 2)
        for i in ids:
            lo, hi = base["ptr"][i : i + 2]
            table = base["exact"][base["slots"][lo:hi]]

            # Keep all inaccessible whole prices out of the policy's inputs.
            def prefix(order, lo=lo, hi=hi):
                require(len(order) == hi - lo - (hi - lo) // 4, "unauthorized graph calls")
                return costs[lo + order]

            decisions, added, stats = policy.search_owner(
                lex,
                index,
                postings,
                pairs,
                table,
                base["formula"][i],
                prices[i],
                prefix,
                query[i],
            )
            counts.append(stats)
            proposals.append((decisions, len(added)))
            extra.extend(added)
        return ids, counts, proposals, *project(k, physical, extra)

    offsets = [0]
    totals = np.zeros(len(physical) + 1, np.int64)
    choices = np.zeros((len(completion.ARMS), len(costs)), np.int32)
    addresses = [None] * len(query)
    stats = np.zeros((len(query), 7), np.int64)
    workers = grant()
    first = ready = perf_counter()
    count = carried = 0
    with (
        (root / "exact.i32").open("xb") as names,
        (root / "bits.u8").open("xb") as packed,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for ids, queries, proposal, keys, bits, labels, uses in graphs.bounded(
            pool, tasks, task, workers * 3
        ):
            if count == 0:
                first = perf_counter()
            count += len(ids)
            totals += uses
            names.write(keys)
            packed.write(bits)
            stats[ids] = queries
            end = 0
            for i, (actions, n) in zip(ids, proposal, strict=True):
                a, b = base["ptr"][i : i + 2]
                choices[:, a:b] = actions
                addresses[i] = offsets[-1] + labels[end : end + n]
                end += n
            require(end == len(labels), "graph handle count")
            offsets.append(offsets[-1] + len(keys))
            carried += len(ids)
            if carried >= 96:
                for mapping in mappings:
                    mapping._mmap.madvise(mmap.MADV_DONTNEED)
                carried = 0
    end = perf_counter()
    report = dict(
        owners=count,
        calls=int(np.diff(base["ptr"])[np.isin(base["group"], active)].sum()),
        totals=stats.sum(0).tolist(),
        sources=totals.tolist(),
        added=int(offsets[-1]),
        auth_s=ready - start,
        first_s=first - ready,
        issue_s=end - ready,
    )
    if profile:
        return report
    require(count == 1470 and len(offsets) == len(inventory) + 1, "incomplete owner group")
    limits = np.r_[0, np.cumsum(list(map(len, addresses)))]
    for i, addr in enumerate(addresses):
        a, b = base["ptr"][i : i + 2]
        choices[:, a:b] = route_map(choices[:, a:b], a, limits[i])
        require(len(np.unique(addr)) == len(addr), "duplicate novel graph")
    check(choices, base["ptr"], limits)
    with (root / "menu.npz").open("xb") as f:
        np.savez(
            f,
            novel_ptr=limits,
            novel_slots=np.concatenate(addresses),
            off=np.array(offsets),
            choices=choices,
            stats=stats,
            owners=base["owners"],
            formula=base["formula"],
            group=base["group"],
            ptr=base["ptr"],
        )
    return dict(
        report,
        binding=binding(),
        menu=grammar.digest(root / "menu.npz"),
        exact=grammar.digest(root / "exact.i32"),
        bits=grammar.digest(root / "bits.u8"),
        novel_calls=int(limits[-1]),
        save_s=perf_counter() - end,
    )


def load(pin):
    root = ROOT / "menus"
    doc = source.read_receipt(root / "menus.json", pin)
    require(doc["binding"] == binding(), "changed issuer")
    with np.load(checked(root / "menu.npz", doc["menu"]), allow_pickle=False) as f:
        menu = dict(f)
    check(menu["choices"], menu["ptr"], menu["novel_ptr"])
    require(menu["novel_ptr"][-1] == len(menu["novel_slots"]) == doc["novel_calls"], "different novelty")
    for i, group in enumerate(menu["group"]):
        slots = menu["novel_slots"][slice(*menu["novel_ptr"][i : i + 2])]
        a, b = menu["off"][group : group + 2]
        require(((slots >= a) & (slots < b)).all() and len(np.unique(slots)) == len(slots), "private slots")
    require(doc["added"] == menu["off"][-1], "changed number of unique graphs")
    return menu, doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "issue"))
    profile = parser.parse_args().command == "profile"
    with TemporaryDirectory(dir=ROOT, prefix=".menus-") as tmp, usage.Scope() as scope:
        root = Path(tmp)
        doc = build(root, profile)
        doc.update(usage=usage.process(), scope=scope.report())
        print(doc, flush=True)
        if not profile:
            grammar.stamp(root / "menus.json", doc)
            root.rename(ROOT / "menus")


if __name__ == "__main__":
    main()
