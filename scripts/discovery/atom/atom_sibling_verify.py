"""Compare the joined GPU tables to the complete original and local signed axes."""

import argparse
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_menu_inputs as menus
from scripts.discovery import atom_sibling_store as store
from scripts.discovery import fit_routes_menu as fit
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt


def base():
    m = fit.load(menus.MENU)
    menu = menus.Menu("fit", m.owners, m.sid, m.groups, m.valid, m.scores.astype(np.float32), m.native)
    graph = store.graphs.load("fit", store.graphs.PINS["fit"], menu)
    return store.segment.inputs(graph, "fit")


def verify(pin):
    t = perf_counter()
    initial = base()
    ready = perf_counter()
    joint = store.append(initial, pin)
    merged = perf_counter()
    doc = read_receipt(store.ROOT / "receipt.json", pin)
    g, a, b = store._local(doc, "cuda")
    adj = len(initial.table.atom_off) - 2
    index = joint.table.index.view(store.ROWS, -1)
    suffix = index[:, 128:].flatten()
    require(
        torch.equal(index[:, :128].flatten(), initial.table.index)
        and torch.equal(torch.where(suffix > 0, suffix - adj, 0), g.index)
        and int(suffix.count_nonzero()) == doc["places"]
        and int(suffix.max()) == len(joint.table.atom_off) - 2,
        "changed menu positions",
    )
    old1, old2, _ = initial.physical
    new1, new2, _ = joint.physical
    for before, after, local, keys in (
        (initial.table, joint.table, g, ("atom", "bond", "atom_off", "bond_off")),
        (old1, new1, a, old1._fields),
        (old2, new2, b, old2._fields),
    ):
        for key in keys:
            x, y, z = (getattr(tab, key) for tab in (before, after, local))
            require(torch.equal(x, y[: len(x)]), "changed prefix " + key)
            if key in ("atom_off", "bond_off", "offsets"):
                z = z[2:] + x[-1]
            elif key == "layout":
                z = z[1:].clone()
                z[:, 0] += len(old2.pairs)
            elif key == "total":
                z = z[1:]
            require(torch.equal(z, y[len(x) :]), "changed supplemental " + key)
    nonzero = g.index.nonzero().flatten()
    selected = nonzero[:: max(1, len(nonzero) // 256)]
    physical = selected // 16 * 144 + 128 + selected % 16
    width = int(doc["max_atoms"])
    native = g.gather(selected, width)
    combined, ids, _ = joint.gather(physical, width)
    require(
        torch.equal(ids, g._ids(selected) + adj)
        and all(
            torch.equal(getattr(native, k), getattr(combined, k))
            for k in ("atom", "valid", "src", "dst", "bond")
        ),
        "changed gathered graph",
    )
    print(
        dict(
            baseline=ready - t,
            append=merged - ready,
            full=perf_counter() - t,
            reserve=torch.cuda.max_memory_reserved() / 2**30,
            drawings=len(new1.total),
            positions=len(nonzero),
            gathered=len(selected),
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        verify(parser.parse_args().pin)
    print(usage.process(), scope.report())
