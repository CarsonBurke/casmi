"""Append generated FIT rivals to atom_segment.Inputs, preserving native coordinate order."""

from pathlib import Path

import torch

from scripts.discovery import atom_segment as segment
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

two = segment.two
one = two.k1
graphs = one.graphs
ROOT = Path("data/tmp/discovery_atom_sibling_store_20261212")
SOURCE = ROOT.parent / "discovery_atom_siblings_20261212"
ROWS = 70902
EXTRA = 16


def binding():
    return dict(graph=graphs.PINS["fit"], bridge=one.PINS["fit"], pair=two.PINS["fit"])


def source(pin):
    doc = read_receipt(SOURCE / "graphs.json", pin)
    base = read_receipt(graphs.ROOT / "fit" / "receipt.json", graphs.PINS["fit"])
    require(
        not doc["allow_evaluation"]
        and not doc["allow_promotion"]
        and doc["owners"] == base["menu"]["owners"]
        and doc["fit"] == graphs.PINS["fit"]
        and base["shape"] == [ROWS, 128],
        "unmatched FIT owners",
    )
    return doc


def _join(base, tail, first, second):
    """Each local table includes one sentinel. Discard the repeated one."""
    graph = base.table
    old_one, old_two, _ = base.physical

    def cat(a, b):
        return torch.cat((a, b))

    def offsets(x, y, n):
        return cat(x, y[2:] + n)

    index = tail.index.view(-1, EXTRA)
    remapped = torch.where(index > 0, index + (len(graph.atom_off) - 2), 0)
    table = graphs.GraphTable(
        torch.cat((graph.index.view(-1, 128), remapped), dim=1).flatten(),
        offsets(graph.atom_off, tail.atom_off, len(graph.atom)),
        offsets(graph.bond_off, tail.bond_off, len(graph.bond)),
        cat(graph.atom, tail.atom),
        cat(graph.bond, tail.bond),
    )
    bridge = one.BridgeTable(
        offsets(old_one.offsets, first.offsets, len(old_one.u)),
        cat(old_one.u, first.u),
        cat(old_one.v, first.v),
        cat(old_one.mass, first.mass),
        cat(old_one.total, first.total[1:]),
    )
    layout = cat(old_two.layout, second.layout[1:])
    layout[len(old_two.layout) :, 0].add_(len(old_two.pairs))
    extra = two.TwoTable(
        cat(old_two.span, second.span),
        offsets(old_two.offsets, second.offsets, len(old_two.u)),
        cat(old_two.u, second.u),
        cat(old_two.v, second.v),
        cat(old_two.prefix, second.prefix),
        layout,
        cat(old_two.pairs, second.pairs),
    )
    return segment.Inputs(table, bridge, extra)


def _local(doc, device):
    def load(path, pin):
        data = archive.load(path, pin)
        return {k: torch.tensor(x, device=device) for k, x in vars(data).items()}

    g = load(SOURCE / "graphs.npz", source(doc["source"])["sha256"])
    g["index"] = g["index"].flatten()
    tail = graphs.GraphTable(**g)
    first = one.BridgeTable(**load(ROOT / "bridges.npz", doc["bridges"])).check(tail)
    second = two.TwoTable(**load(ROOT / "pairs.npz", doc["pairs"])).check(first)
    require(
        tail.index.numel() == ROWS * EXTRA and len(tail.atom_off) == doc["drawings"] + 1,
        "changed local graph extent",
    )
    return tail, first, second


def append(base, pin):
    """Return segment.Inputs with row-major [70902,144] slots, caller may release old inputs."""
    doc = read_receipt(ROOT / "receipt.json", pin)
    native = read_receipt(graphs.ROOT / "fit" / "receipt.json", graphs.PINS["fit"])
    require(
        doc["base"] == binding()
        and doc["adapter"] == digest(__file__)
        and doc["fit_only"]
        and not doc["allow_evaluation"]
        and not doc["allow_promotion"]
        and isinstance(base, segment.Inputs)
        and all(len(getattr(base.table, key)) == size for key, size in native["counts"].items()),
        "requires unextended FIT segment inputs",
    )
    return _join(base, *_local(doc, base.table.index.device))
