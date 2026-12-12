"""Assemble exact W1 literal graph names. Only fill missing or clipped drawings."""

from contextlib import ExitStack

import numpy as np

from casmi import graph_records, usage
from casmi.structure import graph
from casmi.structure.featurise import _rows
from scripts.discovery import atom_context_build as build
from scripts.discovery import atom_menu_inputs as menus
from scripts.discovery import retrieval_v13 as axis
from scripts.discovery.refit_model_data import require, sha


def fallback(names, drawn, rows):
    missing = np.flatnonzero(rows < 0)
    inverse = graph_records.graph_cache()
    wanted = names.gather(missing)
    mapped = _rows(wanted, inverse.found(wanted))
    data, _, off = inverse.arrays()
    unique = []
    fill = []
    for i, row in zip(missing, mapped, strict=True):
        record = None if row < 0 else graph._molgraph_record(data, off, row)
        if record is None:
            fill.append(i)
        else:
            unique.append(record)
    print("fallback", len(unique), "fill", len(fill), flush=True)
    if fill:
        rows[fill] = drawn.rows(names.gather(np.array(fill)), workers=1)
    if unique:
        cols, sizes = graph._columns(unique)
        for key, lens in sizes.items():
            cols[key] = np.r_[0, np.cumsum(lens)]
        return cols
    return None


def stage():
    menu = menus.w1()
    names = axis.axes()[2]
    require(
        sha(names.to_numpy().astype("S"))
        == axis.read_receipt(axis.PACK / "receipt.json", menus.PACK)["binding"]["names"],
        "name drift",
    )
    cache = graph.graph_cache()
    rows = _rows(names, cache.found(names)).copy()
    old = fallback(names, cache, rows)
    live = np.flatnonzero(rows >= 0)
    order = live[np.argsort(rows[live])]
    p = np.searchsorted(rows[order], build.native.PHYSICAL)
    prefix = build.native.ordered(build.graph.mount.CATALOGUE / "graph", rows[order[:p]], build.graph.GRAPH)
    cols = cache.columns()

    def blocks():
        yield from prefix
        for s in range(p, len(order), 8192):
            yield None, build.drawings.gather(cols, rows[order[s : s + 8192]])
        if old is not None:
            yield None, old

    joined = build.graph.reader.join(blocks())
    restore = np.argsort(np.r_[order, np.flatnonzero(rows < 0)])
    require(
        len(names) == len(restore) == len(joined["status"]) and not joined["status"].any(), "missing W1 graph"
    )
    with ExitStack() as stack:
        output = build.Output(
            stack,
            menu,
            dict(
                archive=menus.PACK,
                native=build.graph.GRAPH,
                drawn=cache.generation(),
                program=build.digest(__file__),
            ),
        )
        require(np.array_equal(output.sid, np.arange(len(names))), "changed literal IDs")
        for s in range(0, len(restore), 8192):
            output.append(build.drawings.gather(joined, restore[s : s + 8192]))
        output.close()


if __name__ == "__main__":
    with usage.Scope() as scope:
        stage()
    print(usage.process(), scope.report())
