"""Project novel structures into the identical carrier-aware physical reader as catalogue rows."""

import argparse
from time import perf_counter

import numpy as np
import polars as pl

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure.graph import DrawnCache, graph_cache
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import ion_bridge_graph as graph
from scripts.discovery import ion_bridge_live, rel_live_inputs, rel_sites
from scripts.discovery import join_proposals as source
from scripts.discovery import observed_bridge as bridge
from scripts.discovery import observed_bridge_channel as channel
from scripts.discovery import observed_physical_products as products
from scripts.discovery import rel_completion_raw_emit as prior
from scripts.discovery import rel_completion_raw_lex as supply
from scripts.discovery.frontier_real import require

ROOT = supply.ROOT / "hazard"
WIDTH = 128
RAW = ("sid", "sites", "whole", "cut_off", "cuts", "mask", "index", "values", "owners")
VIRTUAL = ("owner", "position", "index", "values", "channel", "heavy", "isotope", "hit_off", "hits")


def binding():
    return dict(
        order=prior.RANKED,
        controls=products.PRODUCTS,
        code=grammar.digest(__file__),
        width=WIDTH,
        reader=grammar.digest(bridge.__file__),
        channel=grammar.digest(channel.__file__),
        graph=grammar.digest(graph.__file__),
        site=grammar.digest(rel_sites.__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


def selected(rows, ptr, owner):
    """A fixed physical budget. Invalid literals, if any, cost their acquired position."""
    slots = np.full((len(owner), WIDTH), -1, np.int64)
    for i, k in enumerate(owner):
        sl = slice(*ptr[k : k + 2])
        z = rows["scores"][7, sl]
        live = np.flatnonzero(np.isfinite(z))
        top = live[np.argsort(-z[live], kind="stable")[:WIDTH]]
        slots[i, : len(top)] = sl.start + top
    return slots


def drawings(words):
    """Reuse frozen drawn-graph records, with a distinct append-only cache for new spellings."""
    common = graph_cache()
    old = DrawnCache(rel_live_inputs.ROOT / "overlay" / common.root.name)
    overlay = DrawnCache(ROOT / "overlay" / common.root.name)
    n = len(words)
    sites = np.zeros((n + 1, rel_sites.SITES, rel_sites.WIDTH), np.uint8)
    names = pl.Series("smiles", words)
    remain = np.arange(n)
    segments = []
    stats = {}
    for key, store in (("common", common), ("previous", old), ("extension", overlay)):
        if not len(remain):
            break
        source_names = names.gather(remain)
        if store is overlay:
            row = store.rows(source_names, workers=grant())
        else:
            row = graph.addresses(store, source_names)
        used = row >= 0
        keep = remain[used]
        remain = remain[~used]
        stats[key] = len(keep)
        if not len(keep):
            continue
        order = np.argsort(row[used])
        sr = row[used][order].astype(np.int32)
        dest = keep[order]
        columns = graph.columns() if store is common else store.columns()
        require(not columns["status"][sr].any(), "unrepresented novel graph")
        sites[dest + 1] = rel_sites.encode(columns, sr)
        part, _ = graph._part(sr, np.full(len(sr), -1, np.int32), columns, None, store is common)
        segments.append((dest, part))
    require(not len(remain), "uncovered physical rows")
    return sites, ion_bridge_live._reorder(segments, n), stats


def table(role, raw, slots, menu, data, off):
    start = perf_counter()
    pos = np.where(slots >= 0, menu["slots"][slots], -1)
    physical = np.unique(pos[pos >= 0])
    texts = prior.emit.literals(data, off, physical, grant())
    valid = np.array([bool(s) for s in texts])
    live = physical[valid]
    lookup = np.r_[-1, live].astype(np.int32)
    index = np.searchsorted(lookup, pos).astype(np.int32)
    bad = lookup[np.minimum(index, len(lookup) - 1)] != pos
    index[bad] = 0
    slots[bad] = -1
    names = [s for s in texts if s]
    require(len(set(names)) == len(names), "two certificates emitted one spelling")
    projected = perf_counter()
    sites, inv, stats = drawings(names)
    graphed = perf_counter()
    values = raw.ions.values
    hit_off, hits = bridge.incidence(index, values, inv)
    base = bridge.Inputs(
        lookup,
        sites,
        values,
        inv.whole,
        inv.cut_off,
        inv.cuts,
        inv.mask,
        index,
        hit_off,
        hits,
        role=role,
        menu=prior.RANKED,
        policy="generated",
        owners=raw.ids,
    )
    v = channel.condition(base)
    require(np.array_equal(v.restore(v.index), index), "wrong physical restoration")
    report = dict(
        physical=len(physical),
        excluded=int(bad.sum()),
        spelling_s=projected - start,
        graph_s=graphed - projected,
        project_s=perf_counter() - graphed,
        sources=stats,
        channels=len(v.index),
        candidates=int((index > 0).sum()),
        cuts=len(inv.cuts),
        hits=len(v.hits),
        owners=grammar.sha(raw.ids),
        slots=grammar.sha(slots),
    )
    arrays = dict(slots=slots, names=np.asarray(names, dtype="S"))
    arrays.update({k: getattr(base, k) for k in RAW})
    arrays.update({"v_" + k: getattr(v, k) for k in VIRTUAL})
    return arrays, report


def load(pin, role):
    require(role in supply.ROLES, "wrong role")
    doc = source.read_receipt(ROOT / "inputs.json", pin)
    info = doc["reports"][role]
    require(doc["binding"] == binding(), "changed projection")
    with np.load(checked(ROOT / (role + ".npz"), info["sha"]), allow_pickle=False) as f:
        base = bridge.Inputs(
            **{k: f[k] for k in RAW},
            role=role,
            menu=prior.RANKED,
            policy="generated",
            hit_off=None,
            hits=None,
        )
        v = channel.Conditional(base, **{k: f["v_" + k] for k in VIRTUAL})
        slots = f["slots"]
        names = f["names"]
    require(
        np.array_equal(v.restore(v.index), base.index)
        and grammar.sha(slots) == info["slots"]
        and grammar.sha(base.owners) == info["owners"]
        and np.array_equal(slots >= 0, base.index > 0),
        "physical axis mismatch",
    )
    return v, slots, names


def issue(profile):
    from types import SimpleNamespace

    ROOT.mkdir(exist_ok=True)
    rows = prior.order.load(prior.RANKED)
    menu, _, doc, ptr = prior.order.prices.load(prior.order.COSTS)
    data, off = prior.ids.drawings(menu, doc)
    reports = {}
    begin = 0
    for role in supply.ROLES:
        raw = supply.raw(role)
        require(grammar.sha(raw.ids) == doc["roles"][role]["owners"], "different projection")
        owner = np.arange(begin, begin + len(raw))
        begin += len(raw)
        if profile:
            selected_ids = np.linspace(1, len(raw) - 2, 26, dtype=int)
            owner = owner[selected_ids]
            raw = SimpleNamespace(
                ids=raw.ids[selected_ids], ions=SimpleNamespace(values=raw.ions.values[selected_ids])
            )
        slots = selected(rows, ptr, owner)
        arrays, report = table(role, raw, slots, menu, data, off)
        valid = slots >= 0
        require(
            np.array_equal(menu["slots"][slots[valid]], arrays["sid"][arrays["index"][valid]]),
            "changed owner address",
        )
        if not profile:
            path = ROOT / (role + ".npz")
            with path.open("xb") as f:
                np.savez(f, **arrays)
            report["sha"] = grammar.digest(path)
        reports[role] = report
        print(role, report, flush=True)
        del arrays
    return dict(binding=binding(), reports=reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("profile", "issue"))
    profile = p.parse_args().stage == "profile"
    with usage.Scope() as scope:
        doc = issue(profile)
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc["usage"], doc["scope"])
    if not profile:
        grammar.stamp(ROOT / "inputs.json", doc)
