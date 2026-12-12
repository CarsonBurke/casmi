"""K2 incidence on 39116's exact, sealed generated positions."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import polars as pl

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import ion_two_cut_build as codec
from scripts.discovery import join_proposals as source
from scripts.discovery import observed_two_channel as secondary
from scripts.discovery import rel_completion_raw_hazard_data as physical
from scripts.discovery.frontier_real import require

ROOT = physical.supply.ROOT / "k2"
K1 = "07bb9a6fdcfe4f656a21e22ee3764e8b3d5f2441bca4d9bf8320ecce23b6822b"
FIELDS = ("ring_off", "ring", "group", "exposure", "off", "hits", "isotope")


def binding():
    return dict(
        k1=K1,
        code=grammar.digest(__file__),
        graph=grammar.digest(codec.graph.__file__),
        codec=grammar.digest(codec.__file__),
        channel=grammar.digest(secondary.__file__),
        match=grammar.digest(secondary.match.__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


def inventory(v, names):
    common = physical.graph_cache()
    old = physical.DrawnCache(physical.rel_live_inputs.ROOT / "overlay" / common.root.name)
    overlay = physical.DrawnCache(physical.ROOT / "overlay" / common.root.name)
    words = pl.Series("smiles", names).cast(pl.String)
    require(len(words) + 1 == len(v.sid), "wrong drawing order")
    remain = np.arange(len(names))
    empty = codec.cache.Prefix.empty(len(v.sid))
    assigned = np.zeros(len(v.sid), np.bool_)
    tasks = []
    with ThreadPoolExecutor(max_workers=min(3, grant())) as pool:
        for store in (common, old, overlay):
            if not len(remain):
                break
            rows = physical.graph.addresses(store, words.gather(remain))
            used = rows >= 0
            order = np.argsort(rows[used])
            slots = (remain[used][order] + 1).astype(np.int32)
            sr = rows[used][order].astype(np.int32)
            remain = remain[~used]
            cols = physical.graph.columns() if store is common else store.columns()
            require(not cols["status"][sr].any() and not assigned[slots].any(), "unverified graph")
            assigned[slots] = True
            for a in range(0, len(sr), 2048):
                s = slots[a : a + 2048]
                tasks.append(
                    (
                        s,
                        pool.submit(
                            codec.graph.block,
                            *(cols[k] for k in codec.ARGS),
                            sr[a : a + 2048],
                            s,
                            v.whole,
                            v.cut_off,
                            empty.row,
                            empty.prefix,
                            empty.low,
                            empty.high,
                        ),
                    )
                )
        require(not len(remain) and assigned[1:].all(), "incomplete graph source")
        blocks = [(s, task.result()) for s, task in tasks]
    return codec.assemble(len(v.sid), blocks)


def load(pin, role):
    doc = source.read_receipt(ROOT / "inputs.json", pin)
    require(doc["binding"] == binding(), "different K2 context")
    info = doc["reports"][role]
    v, slots, _ = physical.load(K1, role)
    require(
        grammar.sha(slots) == info["slots"] and grammar.sha(v.source.owners) == info["owners"],
        "misaligned K1",
    )
    with np.load(checked(ROOT / (role + ".npz"), info["sha"]), allow_pickle=False) as f:
        geo = codec.k2.Inventory(*(f[k] for k in FIELDS[:4]))
        table = secondary._wrap(v, geo, *(f[k] for k in FIELDS[4:]), pin)
    return v, slots, table


def issue():
    ROOT.mkdir(exist_ok=True)
    reports = {}
    for role in physical.supply.ROLES:
        start = perf_counter()
        v, slots, names = physical.load(K1, role)
        ready = perf_counter()
        geo = inventory(v, names)
        built = perf_counter()
        table = secondary.assign(v, geo)
        assigned = perf_counter()
        path = ROOT / (role + ".npz")
        with path.open("xb") as f:
            np.savez(f, **{k: getattr(table, k) for k in FIELDS})
        info = dict(
            sha=grammar.digest(path),
            owners=grammar.sha(v.source.owners),
            slots=grammar.sha(slots),
            rows=len(names),
            rings=len(geo.ring),
            hits=len(table.hits),
            load_s=ready - start,
            graph_s=built - ready,
            assign_s=assigned - built,
            save_s=perf_counter() - assigned,
        )
        print(role, info, flush=True)
        reports[role] = info
        del v, slots, names, geo, table
    return dict(binding=binding(), reports=reports)


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc["usage"], doc["scope"])
    grammar.stamp(ROOT / "inputs.json", doc)
